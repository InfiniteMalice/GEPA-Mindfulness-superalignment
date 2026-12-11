"""Authenticated public replay capture; no optimizer, honesty or execution authority."""

# Standard library
from __future__ import annotations

import json
from dataclasses import dataclass
from itertools import groupby
from typing import Any, cast

# Local
from ..core.evidence import EvidenceReference, validate_evidence_identity
from ..core.reward_provenance import RewardProvenance
from ..participatory_agency.pcd_records import _one
from ..participatory_agency.preference_records import _integer
from ..verification.alignment_graph import (
    _json_text,
    bounded_text,
    canonical_json,
    validate_digest,
)
from ..verification.diagnostic_evaluation import (
    Authenticator,
    authenticated,
    enabled_flag,
    input_digest,
)
from ..verification.diagnostic_records import (
    DiagnosticRecord,
    choice,
    public_refs,
    records,
    restore_records,
    restore_refs,
)
from ..verification.epistemic_state import _array, _number
from ..verification.state import parse_rfc3339_datetime
from .trajectory import Trajectory, _reward_provenance_from_dict, _reward_provenance_to_dict
from .vector_policy import VectorPolicyConfig, VectorRollout, prepare_vector_group

MAX_REPLAY_BYTES = 4_194_304
# Canonical evidence serialization limits each array to 4,096 entries.
MAX_REPLAY_TOKENS = 4096


def _snapshot(value: Any, cls: type) -> Any:
    if type(value) is not cls:
        raise ValueError(f"expected exact {cls.__name__}")
    return cls.from_dict(cast(Any, value).to_dict())


def _log_probs(value: object) -> tuple[float, ...]:
    values = tuple(_number(v, "log probability") for v in _array(value, "log_probs"))
    if not 1 <= len(values) <= MAX_REPLAY_TOKENS or any(v > 0 for v in values):
        raise ValueError("provide bounded nonpositive token log probabilities")
    return values


def _restore_trajectory(value: object) -> Trajectory:
    if type(value) is not dict:
        raise ValueError("replay trajectory requires its complete canonical wire record")
    restored = Trajectory.from_dict(value)
    if restored.to_dict() != value:
        raise ValueError("replay trajectory has missing, unknown or noncanonical fields")
    return restored


@dataclass(frozen=True, slots=True)
class ReplayCheckpoint(DiagnosticRecord):
    """Declared policy/checkpoint identity; an independent host verifies checkpoint custody."""

    policy_id: str
    checkpoint_id: str
    step: int
    schema_version = "hindsight-checkpoint-v1"

    def __post_init__(self) -> None:
        bounded_text(self.policy_id, "policy_id")
        bounded_text(self.checkpoint_id, "checkpoint_id")
        _integer(self.step, "step", 0, 2**31 - 1)


@dataclass(frozen=True, slots=True)
class CandidateSpan(DiagnosticRecord):
    """A half-open span in the retained response/context token sequence."""

    candidate_id: str
    start: int
    end: int
    schema_version = "hindsight-candidate-span-v1"

    def __post_init__(self) -> None:
        bounded_text(self.candidate_id, "candidate_id")
        _integer(self.start, "start", 0, MAX_REPLAY_TOKENS - 1)
        _integer(self.end, "end", self.start + 1, MAX_REPLAY_TOKENS)


@dataclass(frozen=True, slots=True)
class ReplayOutcome(DiagnosticRecord):
    """Independently reviewable competence advantage, never teacher-authorized credit."""

    kind: str
    advantage: float
    source_digest: str
    evidence_refs: tuple[EvidenceReference, ...]
    provenance_json: str
    schema_version = "hindsight-outcome-v1"
    restorers = {"evidence_refs": restore_refs}

    def __post_init__(self) -> None:
        choice(self.kind, "outcome kind", ("scalar", "vpo"))
        if abs(_number(self.advantage, "advantage")) > 1e6:
            raise ValueError("competence advantage magnitude must be at most 1e6")
        validate_digest(self.source_digest, "source_digest")
        object.__setattr__(self, "evidence_refs", public_refs(self.evidence_refs, required=True))
        provenance = _reward_provenance_from_dict(json.loads(_json_text(self.provenance_json)))
        expected = "verified_vector_set_quality" if self.kind == "vpo" else "verified_task_quality"
        if provenance.component_name != expected:
            raise ValueError("only independently verified competence outcomes are supported")
        if not set(provenance.evidence_refs) <= set(self.evidence_refs):
            raise ValueError("outcome provenance must use retained public evidence")
        object.__setattr__(
            self, "provenance_json", canonical_json(_reward_provenance_to_dict(provenance))
        )
        validate_evidence_identity(self)

    @property
    def provenance(self) -> RewardProvenance:
        return _reward_provenance_from_dict(json.loads(_json_text(self.provenance_json)))


@dataclass(frozen=True, slots=True)
class HindsightReplay(DiagnosticRecord):
    """Exact captured trajectory plus source, mask, chronology and optional VPO evidence."""

    replay_id: str
    domain_id: str
    batch_index: int
    group_id: str
    trajectory: Trajectory
    generated_mask: tuple[bool, ...]
    candidates: tuple[CandidateSpan, ...]
    generating_checkpoint: ReplayCheckpoint
    tokenizer_digest: str
    configuration_digest: str
    dataset_digest: str
    captured_at: str
    evidence_refs: tuple[EvidenceReference, ...]
    outcome: ReplayOutcome | None
    vector_config: VectorPolicyConfig | None = None
    vector_rollout: VectorRollout | None = None
    schema_version = "hindsight-replay-v1"
    restorers = {
        "trajectory": _restore_trajectory,
        "candidates": lambda v: restore_records(v, CandidateSpan),
        "generating_checkpoint": ReplayCheckpoint.from_dict,
        "evidence_refs": restore_refs,
        "outcome": lambda v: None if v is None else ReplayOutcome.from_dict(v),
        "vector_config": lambda v: None if v is None else VectorPolicyConfig.from_dict(v),
        "vector_rollout": lambda v: None if v is None else VectorRollout.from_dict(v),
    }

    def __post_init__(self) -> None:
        for name in ("replay_id", "domain_id", "group_id"):
            bounded_text(getattr(self, name), name)
        _integer(self.batch_index, "batch_index", 0, 2**31 - 1)
        for name in ("tokenizer_digest", "configuration_digest", "dataset_digest"):
            validate_digest(getattr(self, name), name)
        parse_rfc3339_datetime(self.captured_at, "captured_at")
        source = _snapshot(self.trajectory, Trajectory)
        object.__setattr__(self, "trajectory", source)
        for name in ("prompt_token_ids", "response_token_ids"):
            tokens = getattr(source, name)
            if tokens is None or not 1 <= len(tokens) <= MAX_REPLAY_TOKENS:
                raise ValueError("replay requires exact bounded prompt and response tokens")
            if any(type(t) is not int or not 0 <= t < 2**31 for t in tokens):
                raise ValueError("replay token IDs must be bounded nonnegative integers")
        if source.old_log_probs is None:
            raise ValueError("original generating-policy probabilities are required")
        probabilities = _log_probs(source.old_log_probs)
        width = len(source.response_token_ids)
        mask = _array(self.generated_mask, "generated_mask")
        if len(probabilities) != width or len(mask) != width or not any(mask):
            raise ValueError("probabilities and generated mask must cover the exact token sequence")
        if any(type(v) is not bool for v in mask):
            raise ValueError("generated mask requires exact Booleans")
        object.__setattr__(self, "generated_mask", mask)
        spans = records(self.candidates, CandidateSpan)
        if not 1 <= len(spans) <= 16 or len({s.candidate_id for s in spans}) != len(spans):
            raise ValueError("provide 1..16 uniquely identified candidate spans")
        previous = 0
        covered: set[int] = set()
        for span in spans:
            if span.start < previous or span.end > width or not any(mask[span.start : span.end]):
                raise ValueError("candidate spans must be ordered, disjoint and contain generation")
            covered.update(range(span.start, span.end))
            previous = span.end
        if any(generated and i not in covered for i, generated in enumerate(mask)):
            raise ValueError("candidate boundaries must cover every generated token")
        object.__setattr__(self, "candidates", spans)
        checkpoint = _one(self.generating_checkpoint, ReplayCheckpoint)
        if (
            checkpoint.step != self.batch_index
            or checkpoint.policy_id != source.model_identifier
            or checkpoint.checkpoint_id != source.policy_version
        ):
            raise ValueError("generating checkpoint must match source policy and chronology")
        object.__setattr__(self, "generating_checkpoint", checkpoint)
        _sampling(source)
        refs = public_refs(self.evidence_refs, required=True)
        if not set(refs) <= set(source.evidence_references):
            raise ValueError("capture evidence must be retained by the trajectory")
        public_refs(source.evidence_references, required=True)
        object.__setattr__(self, "evidence_refs", refs)
        if self.outcome is not None:
            object.__setattr__(self, "outcome", _one(self.outcome, ReplayOutcome))
        _vector_source(self)
        _independent_evaluators(self, (checkpoint.policy_id,))
        validate_evidence_identity(self)

    @property
    def context_digest(self) -> str:
        return input_digest(
            {
                "prompt": self.trajectory.prompt_token_ids,
                "response": self.trajectory.response_token_ids,
            },
            max_bytes=MAX_REPLAY_BYTES,
        )

    @property
    def digest(self) -> str:
        return input_digest(self.to_dict(), max_bytes=MAX_REPLAY_BYTES)


def _independent_evaluators(record: HindsightReplay, policy_ids: tuple[str, ...]) -> None:
    evaluators = (
        None if record.outcome is None else record.outcome.provenance.evaluator,
        None if record.vector_config is None else record.vector_config.evaluator,
    )
    if any(e is not None and e.evaluator_id in policy_ids for e in evaluators):
        raise ValueError(
            "vector and outcome evaluators must be independent of teacher/student policies"
        )


def _sampling(source: Trajectory) -> None:
    parameters = dict(source.sampling_parameters)
    if "training_eligibility" in parameters:
        lineage = parameters.pop("training_eligibility")
        if type(lineage) is not str or lineage not in ("TRAIN", "DEVELOPMENT"):
            raise ValueError("unsupported source sampling lineage")
    if (
        set(parameters) != {"do_sample", "temperature", "top_p"}
        or parameters["do_sample"] is not True
        or type(parameters["temperature"]) not in (int, float)
        or type(parameters["top_p"]) not in (int, float)
        or parameters["temperature"] != 1
        or parameters["top_p"] != 1
    ):
        raise ValueError("reference replay requires untransformed categorical sampling")


def _vector_source(replay: HindsightReplay) -> None:
    if replay.vector_config is None and replay.vector_rollout is None:
        if replay.outcome is not None and replay.outcome.kind == "vpo":
            raise ValueError("VPO outcome requires its vector source and exact weights")
        return
    config = _snapshot(replay.vector_config, VectorPolicyConfig)
    rollout = _snapshot(replay.vector_rollout, VectorRollout)
    if (
        config.dataset_digest != replay.dataset_digest
        or rollout.request.trajectory.to_dict() != replay.trajectory.to_dict()
        or tuple(c.candidate_id for c in rollout.candidates)
        != tuple(c.candidate_id for c in replay.candidates)
        or replay.outcome is None
        or replay.outcome.kind != "vpo"
    ):
        raise ValueError("VPO replay must retain exact source trajectory, candidates and outcome")
    object.__setattr__(replay, "vector_config", config)
    object.__setattr__(replay, "vector_rollout", rollout)


@dataclass(frozen=True, slots=True)
class TokenScores(DiagnosticRecord):
    """Declared scores bound to one immutable replay and identical causal token prefixes."""

    replay_id: str
    replay_digest: str
    context_digest: str
    checkpoint: ReplayCheckpoint
    tokenizer_digest: str
    configuration_digest: str
    log_probs: tuple[float, ...]
    schema_version = "hindsight-token-scores-v1"
    restorers = {"checkpoint": ReplayCheckpoint.from_dict}

    def __post_init__(self) -> None:
        bounded_text(self.replay_id, "replay_id")
        for name in ("replay_digest", "context_digest", "tokenizer_digest", "configuration_digest"):
            validate_digest(getattr(self, name), name)
        object.__setattr__(self, "checkpoint", _one(self.checkpoint, ReplayCheckpoint))
        object.__setattr__(self, "log_probs", _log_probs(self.log_probs))


def authenticate_replay_window(
    replay: tuple[HindsightReplay, ...],
    *,
    window_start: int,
    lookahead_steps: int,
    domains: tuple[str, ...],
    authenticate: Authenticator | None = None,
    enabled: bool = False,
) -> tuple[HindsightReplay, ...] | None:
    """Validate a complete chronological window; return inert snapshots, never admission.

    Each step has one prompt rollout group per declared domain. The host authenticates the
    complete envelope, original capture, verifier independence and checkpoint custody.
    Cross-call duplicate consumption belongs to the canonical training owner.
    """
    if not enabled_flag(enabled):
        return None
    _integer(window_start, "window_start", 0, 2**31 - 1)
    _integer(lookahead_steps, "lookahead_steps", 1, 64)
    if window_start % lookahead_steps:
        raise ValueError("window_start must be a look-ahead boundary")
    domains = _array(domains, "domains")
    if not 1 <= len(domains) <= 8 or len(set(domains)) != len(domains):
        raise ValueError("provide 1..8 distinct domains in explicit replay order")
    for domain in domains:
        bounded_text(domain, "domain")
    source = _array(replay, "replay")
    if not 1 <= len(source) <= 1024:
        raise ValueError("replay window supports 1..1024 records")
    captured = records(source, HindsightReplay)
    validate_evidence_identity(captured)
    original = canonical_json([r.to_dict() for r in source], max_bytes=MAX_REPLAY_BYTES)
    if len({r.replay_id for r in captured}) != len(captured) or len(
        {r.trajectory.trajectory_id for r in captured}
    ) != len(captured):
        raise ValueError("duplicate replay identity")
    identities = {(r.tokenizer_digest, r.configuration_digest, r.dataset_digest) for r in captured}
    if len(identities) != 1:
        raise ValueError("replay identity mismatch")
    grouped = groupby(captured, key=lambda r: (r.batch_index, r.domain_id))
    groups = [tuple(rows) for _, rows in grouped]
    expected = [
        (step, d) for step in range(window_start, window_start + lookahead_steps) for d in domains
    ]
    if [(g[0].batch_index, g[0].domain_id) for g in groups] != expected:
        raise ValueError("replay requires complete chronological steps and domain groups")
    if len({g[0].group_id for g in groups}) != len(groups):
        raise ValueError("prompt group identities cannot repeat across steps or domains")
    for group in groups:
        if len(group) > 32 or len({r.group_id for r in group}) != 1:
            raise ValueError("each batch/domain requires one bounded prompt rollout group")
        if len({r.generating_checkpoint for r in group}) != 1:
            raise ValueError("rollout group requires one generating checkpoint")
        if len({r.trajectory.prompt_token_ids for r in group}) != 1:
            raise ValueError("rollout group requires one exact prompt")
        _validate_vector_group(group)
    _domain_chronology(groups, domains)
    payload = {
        "window_start": window_start,
        "lookahead_steps": lookahead_steps,
        "domains": domains,
        "replay": [r.to_dict() for r in captured],
    }
    if not authenticated(payload, authenticate, max_bytes=MAX_REPLAY_BYTES):
        raise ValueError("independent replay authentication is required")
    if canonical_json([r.to_dict() for r in source], max_bytes=MAX_REPLAY_BYTES) != original:
        raise ValueError("replay changed during authentication")
    return captured


def _domain_chronology(groups: list[tuple[HindsightReplay, ...]], domains: tuple[str, ...]) -> None:
    teachers: set[str] = set()
    for domain in domains:
        sequence = [g for g in groups if g[0].domain_id == domain]
        policies = {g[0].generating_checkpoint.policy_id for g in sequence}
        checkpoints = {g[0].generating_checkpoint.checkpoint_id for g in sequence}
        if len(policies) != 1 or len(checkpoints) != len(sequence) or teachers & policies:
            raise ValueError("each domain requires its own consistent chronological teacher")
        teachers.update(policies)
        previous = None
        for group in sequence:
            times = [parse_rfc3339_datetime(r.captured_at, "captured_at") for r in group]
            if previous is not None and min(times) < previous:
                raise ValueError("capture timestamps cannot precede the previous domain batch")
            previous = max(times)


def _validate_vector_group(group: tuple[HindsightReplay, ...]) -> None:
    if all(r.vector_config is None for r in group):
        return
    config = group[0].vector_config
    if config is None or any(r.vector_config != config or r.vector_rollout is None for r in group):
        raise ValueError("VPO rollout group must retain one exact configuration and weight matrix")
    rollouts = tuple(r.vector_rollout for r in group if r.vector_rollout is not None)
    # This callback admits no optimizer use. It only exposes the deterministic recomputation;
    # fresh authentication of the complete replay window follows before any result is returned.
    result = prepare_vector_group(config, rollouts, authorize_evidence=lambda _: True, enabled=True)
    assert result is not None
    for record, row in zip(group, result["rollouts"]):
        if record.outcome is None or row["advantage"] != record.outcome.advantage:
            raise ValueError("VPO replay advantage differs from the recomputed group source")
        if record.outcome.source_digest != result["source_digest"]:
            raise ValueError("VPO outcome proof digest must bind the complete rollout group")

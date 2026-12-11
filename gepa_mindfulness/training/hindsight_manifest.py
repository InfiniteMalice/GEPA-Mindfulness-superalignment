"""Bound complete public replay windows to operator settings; never authorize credit."""

# Standard library
from __future__ import annotations

from dataclasses import dataclass
from itertools import groupby

# Local
from ..core.evidence import validate_evidence_identity
from ..participatory_agency.pcd_records import _one
from ..verification.alignment_graph import canonical_json, validate_digest
from ..verification.diagnostic_evaluation import (
    Authenticator,
    authenticated,
    enabled_flag,
    input_digest,
)
from ..verification.diagnostic_records import DiagnosticRecord, records, restore_records
from ..verification.epistemic_state import _array
from ..verification.state import _require_exact_mapping
from .eligibility import require_training_eligible
from .hindsight import _binding
from .hindsight_replay import (
    MAX_REPLAY_BYTES,
    HindsightReplay,
    ReplayCheckpoint,
    TokenScores,
    _domain_chronology,
    authenticate_replay_window,
)
from .hindsight_runtime import HindsightTrainingConfig


@dataclass(frozen=True, slots=True)
class HindsightTrainingManifest(DiagnosticRecord):
    """Exact source captures and optional frozen scores; exports remain DEVELOPMENT."""

    replay: tuple[HindsightReplay, ...]
    teachers: tuple[TokenScores, ...]
    schema_version = "hindsight-training-manifest-v1"

    def __post_init__(self) -> None:
        source, teachers = _bounded_rows(self.replay, self.teachers)
        object.__setattr__(self, "replay", records(source, HindsightReplay))
        object.__setattr__(self, "teachers", records(teachers, TokenScores))
        canonical_json(
            {
                "schema_version": self.schema_version,
                "training_eligibility": "DEVELOPMENT",
                "replay": [r.to_dict() for r in self.replay],
                "teachers": [t.to_dict() for t in self.teachers],
            },
            max_bytes=MAX_REPLAY_BYTES,
        )

    @classmethod
    def from_dict(cls, value: object) -> HindsightTrainingManifest:
        """Bound the complete wire before constructing nested replay records."""
        canonical_json(value, max_bytes=MAX_REPLAY_BYTES)
        data = _require_exact_mapping(
            value,
            {"schema_version", "training_eligibility", "replay", "teachers"},
            "hindsight training manifest",
        )
        if (
            data["schema_version"] != cls.schema_version
            or data["training_eligibility"] != "DEVELOPMENT"
        ):
            raise ValueError("invalid hindsight training manifest version or eligibility")
        source, teachers = _bounded_rows(data["replay"], data["teachers"])
        return cls(restore_records(source, HindsightReplay), restore_records(teachers, TokenScores))

    @property
    def digest(self) -> str:
        """Bind all captures and frozen scores, independent of live host authority."""
        return input_digest(self.to_dict(), max_bytes=MAX_REPLAY_BYTES)


def _bounded_rows(source: object, teachers: object) -> tuple[tuple, tuple]:
    replay = _array(source, "replay")
    scores = _array(teachers, "teachers")
    if not 1 <= len(replay) <= 1024 or len(scores) not in (0, len(replay)):
        raise ValueError("manifest supports 1..1024 records and zero or matching teacher scores")
    return replay, scores


def authenticate_training_manifest(
    manifest: HindsightTrainingManifest,
    *,
    config: HindsightTrainingConfig,
    dataset_digest: str,
    authenticate: Authenticator | None = None,
    enabled: bool = False,
) -> HindsightTrainingManifest | None:
    """Check the complete source before independent host review; return inert snapshots.

    The host verifies actual capture, checkpoint and evaluator custody. This review does not
    replace live credit admission or durable consumption accounting by the existing owners.
    """
    if not enabled_flag(enabled):
        return None
    if type(config) is not HindsightTrainingConfig or not config.enabled:
        raise ValueError("explicit hindsight training settings required")
    cfg = HindsightTrainingConfig.from_dict(config.to_dict())
    source = _one(manifest, HindsightTrainingManifest)
    before = source.digest
    validate_digest(dataset_digest, "dataset_digest")
    if before != cfg.manifest_digest:
        raise ValueError("configured manifest digest does not match the captured replay")
    captured = source.replay
    if any(r.dataset_digest != dataset_digest for r in captured):
        raise ValueError("replay dataset differs from the captured runtime dataset")
    validate_evidence_identity(captured)
    _source_windows(captured, cfg)
    _teachers(source, cfg)
    payload = {
        "manifest": source.to_dict(),
        "config": cfg.to_dict(),
        "dataset_digest": dataset_digest,
    }
    if not authenticated(payload, authenticate, max_bytes=MAX_REPLAY_BYTES):
        raise ValueError("independent training-manifest authentication is required")
    if manifest.digest != before or config.to_dict() != cfg.to_dict():
        raise ValueError("training manifest or configuration changed during authentication")
    return source


def _source_windows(captured: tuple[HindsightReplay, ...], cfg: HindsightTrainingConfig) -> None:
    if len({r.replay_id for r in captured}) != len(captured) or len(
        {r.trajectory.trajectory_id for r in captured}
    ) != len(captured):
        raise ValueError("training manifest cannot repeat replay or trajectory identities")
    identities = {(r.tokenizer_digest, r.configuration_digest) for r in captured}
    if len(identities) != 1:
        raise ValueError("training replay requires consistent tokenizer and configuration identity")
    for record in captured:
        source = record.trajectory
        require_training_eligible(source.to_dict())
        if source.sampling_parameters.get("training_eligibility") != "TRAIN":
            raise ValueError("explicit original TRAIN capture required")
        if record.vector_config is None or record.outcome is None or record.outcome.kind != "vpo":
            raise ValueError("live replay requires complete verified-set VPO sources")
        if record.vector_config.constitution_digest != cfg.constitution_digest:
            raise ValueError("replay must preserve the operator-fixed constitution digest")
        evaluators = (record.vector_config.evaluator, record.outcome.provenance.evaluator)
        if any(
            evaluator is not None and evaluator.evaluator_id == cfg.student_policy_id
            for evaluator in evaluators
        ):
            raise ValueError("vector and outcome evaluators must be independent of the student")
    length = cfg.lookahead_steps
    windows = tuple(
        tuple(rows) for _, rows in groupby(captured, key=lambda r: r.batch_index // length)
    )
    for index, window in enumerate(windows):
        # Structural recomputation only. The complete manifest is independently authenticated
        # after all windows pass; no credit or optimizer admission occurs here.
        authenticate_replay_window(
            window,
            window_start=index * length,
            lookahead_steps=length,
            domains=cfg.domains,
            authenticate=lambda _: True,
            enabled=True,
        )
    groups = [
        tuple(rows) for _, rows in groupby(captured, key=lambda r: (r.batch_index, r.domain_id))
    ]
    if len({group[0].group_id for group in groups}) != len(groups):
        raise ValueError("group identities cannot repeat across training windows")
    _domain_chronology(groups, cfg.domains)


def _teachers(source: HindsightTrainingManifest, cfg: HindsightTrainingConfig) -> None:
    if cfg.mode == "vpo_only":
        if source.teachers:
            raise ValueError("VPO-only replay must not require future teacher scores")
        return
    if len(source.teachers) != len(source.replay):
        raise ValueError("hybrid replay requires matching frozen teacher scores")
    frozen: dict[tuple[str, int], ReplayCheckpoint] = {}
    chronology: dict[tuple[str, str], int] = {}
    for record, teacher in zip(source.replay, source.teachers):
        _binding(record, teacher)
        end = (record.batch_index // cfg.lookahead_steps + 1) * cfg.lookahead_steps
        checkpoint = teacher.checkpoint
        if (
            checkpoint.step != end
            or checkpoint.policy_id != record.generating_checkpoint.policy_id
            or checkpoint.checkpoint_id == record.generating_checkpoint.checkpoint_id
            or frozen.setdefault((record.domain_id, end), checkpoint) != checkpoint
        ):
            raise ValueError("hybrid replay requires one consistent frozen checkpoint per window")
        for item in (record.generating_checkpoint, checkpoint):
            if chronology.setdefault((item.policy_id, item.checkpoint_id), item.step) != item.step:
                raise ValueError("checkpoint identity cannot describe different training steps")

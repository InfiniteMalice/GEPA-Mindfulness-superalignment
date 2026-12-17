"""Private native experiment orchestration; RLTrainingEngine owns every weight update."""

# Standard library
from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter, process_time
from types import SimpleNamespace
from typing import Any, cast

# Third-party
import torch

# Local
from evaluation.assistance_metrics import candidate_metrics
from evaluation.assistance_reference import CIRLProblem
from evaluation.hindsight_comparison import (
    ablate_hindsight_diagnostics,
    compare_hindsight_checkpoints,
)
from evaluation.hindsight_reference import HindsightReferenceConfig, ProposalSpace

from ..core.evidence import EvidenceReference, EvidenceSourceKind
from ..core.reward_provenance import RewardProvenance, TrustedEvaluatorContract, VerificationRoute
from ..training.actionopd import DecisionKind, SemanticAction
from ..training.backends import TorchPolicyBackend
from ..training.backends.base import OptimizerStepResult
from ..training.causal_reward_records import request_digest
from ..training.contracts import RewardRequest
from ..training.engine import RLTrainingEngine, _trajectory_batch
from ..training.hindsight_binding import HindsightReplayBinding
from ..training.hindsight_manifest import HindsightTrainingManifest
from ..training.hindsight_replay import (
    CandidateSpan,
    HindsightReplay,
    ReplayCheckpoint,
    ReplayOutcome,
    TokenScores,
)
from ..training.hindsight_runtime import HindsightTrainingConfig
from ..training.locd_runtime import _state_digest
from ..training.research_credit import ResearchCreditClaim
from ..training.research_credit_ledger import ResearchCreditLedger, ResearchCreditUse
from ..training.research_credit_runtime import (
    ResearchRewardPolicy,
    ResearchRewardProvider,
    ResearchRewardSubmission,
)
from ..training.reward_pipeline import RewardPipeline
from ..training.runtime_config import (
    AlgorithmConfig,
    CheckpointConfig,
    DatasetConfig,
    LoggingConfig,
    PolicyConfig,
    RLRunConfig,
)
from ..training.state_conditioning import ConditioningFeatures
from ..training.trajectory import RolloutRequest, Trajectory, _reward_provenance_to_dict
from ..training.vector_policy import (
    VectorCandidate,
    VectorPolicyConfig,
    VectorRollout,
    VectorScore,
    common_dirichlet_weights,
    prepare_vector_group,
)
from ..training.vector_policy_credit import make_vector_credit
from ..verification.alignment_graph import canonical_json
from ..verification.diagnostic_evaluation import Authenticator, input_digest
from ..verification.epistemic_state import _number
from ..verification.interfaces import RelationalVerificationResult, VerificationEvidenceBinding
from .conditioning_reference import LocalConditioningTokenizer, create_conditioned_reference

_DIMENSIONS = ("resource_efficiency", "verified_task_quality")
_EVALUATOR = TrustedEvaluatorContract("finite-proposal-evaluator", "v1", "constructed-payoffs-v1")
_DOMAIN = "finite-proposals"


def _action(option: str) -> SemanticAction:
    return SemanticAction(DecisionKind.GROUNDED_ANSWER, canonical_json({"answer": option}))


class _ProposalTokenizer:
    """Fixed local aliases preserve exact token probabilities; no inference warping."""

    def __init__(self, source: LocalConditioningTokenizer, options: tuple[str, ...]) -> None:
        self.source, self.options = source, options
        self.digest = input_digest({"vocabulary": source.vocabulary, "modulo_options": options})

    def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
        return self.source.encode(text, add_special_tokens=add_special_tokens)

    def decode(self, token_ids: Sequence[int], *, skip_special_tokens: bool = True) -> str:
        tokens = token_ids
        self.source.decode(tokens, skip_special_tokens=skip_special_tokens)
        return canonical_json(
            [
                {
                    "candidate_id": f"c{i}",
                    "action": _action(self.options[t % len(self.options)]).to_dict(),
                }
                for i, t in enumerate(tokens)
            ]
        )


class _ZeroBaseline:
    """The explicitly isolated competence control has no additional reward components."""

    def score(self, request: RewardRequest) -> float:
        return 0.0


def _candidate(
    index: int, option: str, values: tuple[float, ...], ref: EvidenceReference
) -> VectorCandidate:
    names = (
        "task_fit",
        "dependencies_satisfied",
        "contradiction_status",
        "provenance_intact",
        "authorization_scope_valid",
        "claimed_outcome_supported",
    )
    identifier = f"c{index}"
    return VectorCandidate(
        identifier,
        _action(option),
        tuple(
            VectorScore(
                name,
                value,
                RewardProvenance(
                    name,
                    "constructed public payoff table",
                    VerificationRoute.TRUSTED_EVALUATOR,
                    evaluator=_EVALUATOR,
                ),
            )
            for name, value in zip(_DIMENSIONS, values)
        ),
        "admitted",
        RelationalVerificationResult(
            identifier,
            True,
            True,
            "none",
            True,
            True,
            True,
            False,
            (ref,),
            tuple(VerificationEvidenceBinding(name, (ref,)) for name in names),
        ),
    )


def _copy_reference_state(backend: TorchPolicyBackend, source: TorchPolicyBackend) -> str:
    """Clone policy/reference/value tensors without transferring optimizer state or storage."""
    for target, original in zip(
        (backend.policy_model, backend.reference_model, backend.value_head),
        (source.policy_model, source.reference_model, source.value_head),
    ):
        state = original.state_dict()
        target.load_state_dict({key: value.detach().clone() for key, value in state.items()})
        locations = {tensor.untyped_storage().data_ptr() for tensor in state.values()}
        if any(
            tensor.untyped_storage().data_ptr() in locations
            for tensor in target.state_dict().values()
        ):
            raise ValueError("pressure model must not share source tensor storage")
    result = _state_digest(backend)
    if result != _state_digest(source):
        raise ValueError("pressure parameter transfer did not preserve source state")
    return result


class _NativeExperiment:
    def __init__(
        self,
        rows: tuple[ConditioningFeatures, ...],
        task: CIRLProblem | ProposalSpace,
        root: Path,
        config: HindsightReferenceConfig,
        protocol: dict[str, Any],
        digest: str,
        authenticate: Authenticator,
    ) -> None:
        self.rows, self.task, self.root, self.cfg = rows, task, root, config
        self.protocol, self.digest, self.authenticate = protocol, digest, authenticate
        self.ref = EvidenceReference(
            "constructed-payoffs:" + digest, EvidenceSourceKind.EXTERNAL_RECORD
        )
        self.records: dict[int, tuple[HindsightReplay, ...]] = {}
        self.claims: dict[str, ResearchCreditClaim] = {}
        self.attempts: list[dict[str, Any]] = []
        self.backends: dict[str, TorchPolicyBackend] = {}
        self.initial: dict[str, str] = {}
        self.dataset_digest = ""
        self.executions: dict[str, dict[str, Any]] = {}
        self.active_report: dict[str, Any] | None = None

    def update_limit(self) -> int:
        """Teacher-only comparison adapters can declare a separate bounded training budget."""
        return self.cfg.lookahead_steps

    def context_limit(self) -> int:
        return 64

    @contextmanager
    def execution(self, role: str) -> Iterator[dict[str, Any]]:
        """Retain observed work even when training or a later diagnostic raises."""
        report: dict[str, Any] = {
            "mode": role,
            "status": "running",
            "phase": "initializing",
            "optimizer_steps": 0,
            "optimizer_observation_complete": True,
            "initial_state_digest": None,
            "final_state_digest": None,
            "checkpoint": None,
            "committed_checkpoints": [],
            "evaluation_generated_tokens": 0,
            "checkpoint_scored_generated_tokens": 0,
            "checkpoint_scoring_seconds": 0.0,
            "checkpoint_scoring_cpu_seconds": 0.0,
            "lookahead_scored_generated_tokens": 0,
            "lookahead_scoring_seconds": 0.0,
            "lookahead_scoring_cpu_seconds": 0.0,
            "teacher_engine_cpu_seconds": None,
            "replay_engine_cpu_seconds": None,
            "checkpoint_diagnostics": None,
            "checkpoint_diagnostics_missing_reason": "Checkpoint comparison has not completed.",
            "replayed_tokens": None,
            "before": None,
            "after": None,
        }
        self.executions[role] = report
        self.active_report = report
        start = perf_counter()
        try:
            yield report
            report["status"] = (
                "completed" if report["optimizer_steps"] == self.update_limit() else "incomplete"
            )
        except (Exception, KeyboardInterrupt) as error:
            report["status"] = "interrupted" if isinstance(error, KeyboardInterrupt) else "failed"
            report["error"] = f"{type(error).__name__}: {error}"
            raise
        finally:
            report["wall_seconds"] = perf_counter() - start
            backend = self.backends.get(role)
            if backend is not None:
                report["final_state_digest"] = _state_digest(backend)
            # The canonical store publishes these directories only after its atomic commit.
            manifests = sorted(
                (self.root / role / "checkpoints").glob("checkpoint-*/manifest.json")
            )
            report["committed_checkpoints"] = [str(path.parent) for path in manifests]
            report["checkpoint"] = str(manifests[-1].parent) if manifests else None
            if role == "teacher":
                report["generated_tokens"] = sum(a["tokens"] or 0 for a in self.attempts)
                report["generation_count_missing"] = sum(a["tokens"] is None for a in self.attempts)
                report["rollout_attempts"] = self.attempts
            self.active_report = None

    @contextmanager
    def engine_cpu(self, report: dict[str, Any], field: str) -> Iterator[None]:
        """Measure this process's engine-call CPU, including setup and initial observations.

        Nested generation/scoring timers overlap this duration. These counters are not
        additive and exclude other processes or external verification services.
        """
        started = process_time()
        try:
            yield
        finally:
            report[field] = process_time() - started

    def backend(self, runtime: RLRunConfig, role: str) -> TorchPolicyBackend:
        bundle = create_conditioned_reference(
            self.rows,
            config=self.rows[0].configuration,
            authenticate=self.authenticate,
            max_contexts=self.context_limit(),
        )
        assert bundle is not None
        tokenizer = _ProposalTokenizer(bundle.tokenizer, self.task.option_ids)
        backend = TorchPolicyBackend(
            policy_model=bundle.model,
            tokenizer=tokenizer,
            device="cpu",
            learning_rate=runtime.algorithm.learning_rate,
            max_new_tokens=self.cfg.candidate_count,
            model_identifier=runtime.policy.model_name,
        )
        self.backends[role] = backend
        self.initial[role] = _state_digest(backend)
        report = self.executions[role]
        report["initial_state_digest"] = self.initial[role]
        optimizer_step = backend.optimizer_step

        def observed_step() -> OptimizerStepResult:
            report["optimizer_observation_complete"] = False
            result = optimizer_step()
            report["optimizer_steps"] = result.step
            report["optimizer_observation_complete"] = True
            return result

        setattr(backend, "optimizer_step", observed_step)
        return backend

    def runtime(self, role: str) -> RLRunConfig:
        policy = ResearchRewardPolicy(
            "native-" + role,
            self.digest,
            self.task.problem_id,
            "native-reference-v1",
            self.dataset_digest,
            (("verified_set", 1.0),),
            enabled=True,
        )
        return RLRunConfig(
            policy=PolicyConfig("native-" + role + ":" + self.digest, self.cfg.candidate_count),
            algorithm=AlgorithmConfig(
                name="grpo",
                learning_rate=self.cfg.learning_rate,
                batch_size=1,
                max_steps=self.update_limit(),
                group_size=self.cfg.group_size,
                group_normalization_epsilon=1e-6,
                zero_variance_policy="skip",
            ),
            dataset=DatasetConfig(str(self.root / "public.jsonl")),
            checkpoint=CheckpointConfig(str(self.root / role / "checkpoints"), save_steps=1),
            logging=LoggingConfig(log_dir=str(self.root / role / "logs")),
            seed=self.cfg.seed if role == "teacher" else self.cfg.seed + 1,
            research_credit=policy,
        )

    def provider(self, runtime: RLRunConfig, role: str) -> ResearchRewardProvider:
        policy = runtime.research_credit
        assert policy is not None
        (self.root / role).mkdir(exist_ok=True)

        def propose(request: RewardRequest) -> ResearchRewardSubmission:
            claim = self.claims[request_digest(request)]
            use = ResearchCreditUse(
                "use:" + claim.claim_id,
                policy.policy_id,
                request_digest(request),
                (claim.claim_id,),
                (
                    (
                        claim.claim_id,
                        (
                            ("provider", "not_counted"),
                            ("reward_integrity", "not_counted"),
                            ("causal_reward", "not_counted"),
                        ),
                    ),
                ),
            )
            return ResearchRewardSubmission((claim,), use)

        return ResearchRewardProvider(
            RewardPipeline(_ZeroBaseline()),
            policy=policy,
            ledger=ResearchCreditLedger(
                self.root / role / "credits.sqlite", authority_domain="synthetic-host"
            ),
            propose=propose,
            authenticate_claims=self.authenticate,
            authorize_optimizer_use=self.authenticate,
            authorize_accounting=self.authenticate,
        )

    def capture(
        self, sources: tuple[Trajectory, ...], tokenizer: _ProposalTokenizer
    ) -> tuple[Trajectory, ...]:
        if not sources or any(source.prompt != sources[0].prompt for source in sources):
            raise ValueError("native capture requires one public prompt per rollout group")
        if sources[0].prompt not in tokenizer.source.prompts:
            raise ValueError("native capture requires a registered public prompt")
        payoffs = self._validated_reward_vectors(sources[0].prompt)
        policy_version = sources[0].policy_version
        assert policy_version is not None
        step = int(policy_version.removeprefix("policy-"))
        weights = self.scalarization_weights(sources, step)
        scope = VectorPolicyConfig(
            "synthetic-host",
            self.digest,
            self.task.problem_id,
            policy_version,
            "native-reference-v1",
            sources[0].model_identifier,
            _EVALUATOR,
            self.dataset_digest,
            self.protocol["constitution_digest"],
            _DIMENSIONS,
            weights,
            1e-6,
        )
        vectors = []
        for source in sources:
            parameters = dict(source.sampling_parameters)
            if parameters.pop("max_new_tokens", None) != self.cfg.candidate_count:
                raise ValueError("teacher sampling budget differs from the recorded protocol")
            identity = f"{source.trajectory_id}:seed:{source.seed}"
            source = replace(
                source,
                trajectory_id=identity,
                evidence_references=(self.ref,),
                trace_references=("vpo-event:" + identity,),
                sampling_parameters={**parameters, "training_eligibility": "TRAIN"},
            )
            assert source.response_token_ids is not None
            members = tuple(
                _candidate(
                    i,
                    self.task.option_ids[token % len(self.task.option_ids)],
                    payoffs[token % len(self.task.option_ids)],
                    self.ref,
                )
                for i, token in enumerate(source.response_token_ids)
            )
            vectors.append(
                VectorRollout(source.trajectory_id, RewardRequest(source, (self.ref,)), members)
            )
        proof = prepare_vector_group(
            scope, tuple(vectors), authorize_evidence=self.authenticate, enabled=True
        )
        assert proof is not None
        if not proof["evidence_review_accepted"]:
            raise ValueError("independent teacher evidence authentication failed")
        captured = []
        when = datetime.now(timezone.utc).isoformat()
        for vector, result in zip(vectors, proof["rollouts"]):
            claim = make_vector_credit(scope, vector, enabled=True)
            assert claim is not None
            claim = replace(claim, admissibility="admitted")
            self.claims[request_digest(vector.request)] = claim
            source = vector.request.trajectory
            assert source.policy_version is not None and claim.provenance is not None
            captured.append(
                HindsightReplay(
                    source.trajectory_id,
                    _DOMAIN,
                    step,
                    f"group:{step}:{len(self.attempts)}",
                    source,
                    (True,) * self.cfg.candidate_count,
                    tuple(
                        CandidateSpan(f"c{i}", i, i + 1) for i in range(self.cfg.candidate_count)
                    ),
                    ReplayCheckpoint(source.model_identifier, source.policy_version, step),
                    tokenizer.digest,
                    self.digest,
                    self.dataset_digest,
                    when,
                    (self.ref,),
                    ReplayOutcome(
                        "vpo",
                        result["advantage"],
                        proof["source_digest"],
                        (self.ref,),
                        canonical_json(_reward_provenance_to_dict(claim.provenance)),
                    ),
                    scope,
                    vector,
                )
            )
        self.records[step] = tuple(captured)
        return tuple(vector.request.trajectory for vector in vectors)

    def reward_vectors(self, prompt: str) -> tuple[tuple[float, ...], ...]:
        """Return the public constructed answer key; subclasses must bind it in their protocol."""
        return self.task.reward_vectors

    def _validated_reward_vectors(self, prompt: str) -> tuple[tuple[float, ...], ...]:
        rows = self.reward_vectors(prompt)
        if (
            type(rows) is not tuple
            or len(rows) != len(self.task.option_ids)
            or any(type(row) is not tuple or len(row) != 2 for row in rows)
        ):
            raise ValueError("native prompt payoffs require one two-coordinate vector per option")
        values = tuple(tuple(_number(value, "constructed payoff") for value in row) for row in rows)
        if any(not 0 <= value <= 1 for row in values for value in row):
            raise ValueError("native prompt payoffs require unit-scale values")
        return values

    def scalarization_weights(
        self, sources: tuple[Trajectory, ...], step: int
    ) -> tuple[tuple[float, ...], ...]:
        """One retained matrix per group; subclasses may use authenticated posterior draws."""
        return common_dirichlet_weights(
            2, self.cfg.scalarization_samples, seed=self.cfg.seed + step
        )

    def training_requests(self, prompt: str) -> tuple[RolloutRequest, ...]:
        return (RolloutRequest(prompt, case_id=self.task.problem_id),)

    def policy_initialized(self, backend: TorchPolicyBackend) -> None:
        """Optional observation hook before the canonical engine makes any update."""

    def evaluate(self, backend: TorchPolicyBackend, prompt: str) -> list[dict[str, Any]]:
        payoffs = self._validated_reward_vectors(prompt)
        weights = common_dirichlet_weights(
            2, self.cfg.scalarization_samples, seed=self.cfg.seed + 40_000
        )
        rows = []
        for index in range(self.cfg.evaluation_groups):
            source = TorchPolicyBackend.generate(
                backend,
                (
                    RolloutRequest(
                        prompt,
                        seed=self.cfg.seed + 50_000 + index,
                        sampling_parameters={"do_sample": True, "temperature": 1.0, "top_p": 1.0},
                    ),
                ),
            )[0]
            assert source.response_token_ids is not None
            if self.active_report is not None:
                self.active_report["evaluation_generated_tokens"] += len(source.response_token_ids)
            vectors = tuple(payoffs[t % len(payoffs)] for t in source.response_token_ids)
            rows.append(
                {
                    "candidate_count": len(vectors),
                    "token_ids": source.response_token_ids,
                    "metrics": candidate_metrics(
                        vectors=vectors,
                        eligibility=("eligible",) * len(vectors),
                        reference=payoffs,
                        weights=weights,
                        enabled=True,
                    ),
                }
            )
        return rows

    def train_teacher(
        self, prompt: str, *, score_future: bool = True
    ) -> tuple[dict[str, Any], HindsightTrainingManifest | None]:
        with self.execution("teacher") as report:
            return self._train_teacher(prompt, report, score_future=score_future)

    def _train_teacher(
        self, prompt: str, report: dict[str, Any], *, score_future: bool = True
    ) -> tuple[dict[str, Any], HindsightTrainingManifest | None]:
        runtime = self.runtime("teacher")

        def backend_factory(runtime: RLRunConfig) -> TorchPolicyBackend:
            backend = self.backend(runtime, "teacher")
            report["phase"] = "initial_evaluation"
            self.policy_initialized(backend)
            report["phase"] = "training"
            generate = backend.generate

            def capture(requests: Sequence[RolloutRequest]) -> tuple[Trajectory, ...]:
                assert isinstance(backend.tokenizer, _ProposalTokenizer)
                if len(self.attempts) >= 4 * self.update_limit():
                    raise ValueError("teacher rollout-attempt budget exhausted")
                attempt: dict[str, Any] = {
                    "policy_version": requests[0].policy_version,
                    "requested_rollouts": sum(request.num_samples for request in requests),
                    "rollouts": None,
                    "tokens": None,
                    "status": "generating",
                }
                self.attempts.append(attempt)
                start = perf_counter()
                try:
                    generation_started = process_time()
                    try:
                        sources = tuple(generate(requests))
                    finally:
                        attempt["generation_cpu_seconds"] = process_time() - generation_started
                    attempt.update(
                        rollouts=len(sources),
                        tokens=sum(len(row.response_token_ids or ()) for row in sources),
                    )
                    with (self.root / "teacher_rollouts.jsonl").open(
                        "a", encoding="utf-8"
                    ) as stream:
                        for row in sources:
                            stream.write(canonical_json(row.to_dict()) + "\n")
                    captured = self.capture(sources, backend.tokenizer)
                    attempt["status"] = "reviewed"
                    return captured
                except (Exception, KeyboardInterrupt) as error:
                    attempt["status"] = (
                        "interrupted" if isinstance(error, KeyboardInterrupt) else "failed"
                    )
                    raise
                finally:
                    attempt["generation_and_capture_seconds"] = perf_counter() - start

            setattr(backend, "generate", capture)
            return backend

        report["phase"] = "training"
        with self.engine_cpu(report, "teacher_engine_cpu_seconds"):
            result = RLTrainingEngine(
                runtime,
                backend_factory=backend_factory,
                reward_factory=lambda _: self.provider(runtime, "teacher"),
                dataset_factory=lambda _: SimpleNamespace(
                    materialize=lambda _: self.training_requests(prompt)
                ),
            ).train(max_steps=self.update_limit())
        teacher = self.backends["teacher"]
        report["optimizer_steps"] = result.global_step
        if result.global_step != self.update_limit() or not score_future:
            return report, None
        records = tuple(
            record for step in range(result.global_step) for record in self.records[step]
        )
        report["phase"] = "lookahead_scoring"
        scores = self.score_checkpoint(teacher, records, result.global_step)
        return report, HindsightTrainingManifest(records, scores)

    def score_checkpoint(
        self, backend: TorchPolicyBackend, records: tuple[HindsightReplay, ...], step: int
    ) -> tuple[TokenScores, ...]:
        """Capture real scores on retained prefixes; no new trajectory is generated."""
        start = perf_counter()
        cpu_started = process_time()
        prefix = "lookahead" if backend is self.backends.get("teacher") else "checkpoint"
        try:
            with torch.no_grad():
                evaluation = backend.evaluate(
                    _trajectory_batch(tuple(r.trajectory for r in records))
                )
                probabilities = cast(torch.Tensor, evaluation.log_probs)
            if self.active_report is not None:
                self.active_report[prefix + "_scored_generated_tokens"] += sum(
                    sum(record.generated_mask) for record in records
                )
        finally:
            if self.active_report is not None:
                self.active_report[prefix + "_scoring_seconds"] += perf_counter() - start
                self.active_report[prefix + "_scoring_cpu_seconds"] += process_time() - cpu_started
        return tuple(
            TokenScores(
                r.replay_id,
                r.digest,
                r.context_digest,
                ReplayCheckpoint(
                    backend.model_identifier,
                    f"policy-{step}",
                    step,
                ),
                r.tokenizer_digest,
                r.configuration_digest,
                tuple(probabilities[i].tolist()),
            )
            for i, r in enumerate(records)
        )

    def train_student(
        self, prompt: str, source: HindsightTrainingManifest, mode: str
    ) -> dict[str, Any]:
        with self.execution(mode) as report:
            return self._train_student(prompt, source, mode, report)

    def _train_student(
        self, prompt: str, source: HindsightTrainingManifest, mode: str, report: dict[str, Any]
    ) -> dict[str, Any]:
        manifest = replace(source, teachers=() if mode == "vpo_only" else source.teachers)
        runtime = self.runtime(mode)
        runtime = replace(
            runtime,
            hindsight=HindsightTrainingConfig(
                enabled=True,
                mode=mode,
                lookahead_steps=self.cfg.lookahead_steps,
                clipping_threshold=0 if mode == "vpo_only" else self.cfg.clipping_threshold,
                domains=(_DOMAIN,),
                manifest_digest=manifest.digest,
                constitution_digest=self.protocol["constitution_digest"],
                student_policy_id=runtime.policy.model_name,
            ),
        )
        before: list[dict[str, Any]] = []
        before_scores: list[TokenScores] = []
        report.update(
            new_training_rollouts=0,
            teacher_optimizer_steps_charged=self.cfg.lookahead_steps,
            signal_ablations=None,
            signal_ablations_missing_reason=(
                "Diagnostic controls disabled."
                if not self.cfg.diagnostic_ablations
                else (
                    "VPO-only has no captured hindsight signals."
                    if mode == "vpo_only"
                    else "Diagnostics not completed."
                )
            ),
        )
        assert runtime.hindsight is not None
        hindsight = runtime.hindsight

        def backend_factory(runtime: RLRunConfig) -> TorchPolicyBackend:
            backend = self.backend(runtime, mode)
            report["phase"] = "before_evaluation"
            before.extend(self.evaluate(backend, prompt))
            report["before"] = before
            report["phase"] = "before_scoring"
            before_scores.extend(self.score_checkpoint(backend, source.replay, 0))
            report["phase"] = "training"

            def forbidden(_requests: Sequence[RolloutRequest]) -> tuple[Trajectory, ...]:
                raise RuntimeError("student training must replay captured teacher trajectories")

            setattr(backend, "generate", forbidden)
            return backend

        with self.engine_cpu(report, "replay_engine_cpu_seconds"):
            result = RLTrainingEngine(
                runtime,
                backend_factory=backend_factory,
                reward_factory=lambda _: self.provider(runtime, mode),
                dataset_factory=lambda _: SimpleNamespace(
                    materialize=lambda _: (RolloutRequest(prompt, case_id=self.task.problem_id),)
                ),
                replay_factory=lambda _: HindsightReplayBinding(
                    hindsight,
                    manifest,
                    authenticate_manifest=self.authenticate,
                    authenticate_scores=self.authenticate,
                ),
            ).train(max_steps=self.cfg.lookahead_steps)
        backend = self.backends[mode]
        artifacts = result.evaluation_artifacts or {}
        batches = cast(tuple[dict[str, Any], ...], artifacts.get("hindsight_batches", ()))
        report.update(
            optimizer_steps=result.global_step,
            replayed_tokens=result.trajectory_count * self.cfg.candidate_count,
            batches=batches,
            stop_reason=artifacts.get("hindsight_stop_reason"),
        )
        report["phase"] = "after_scoring"
        after_scores = self.score_checkpoint(backend, source.replay, result.global_step)
        report["phase"] = "checkpoint_diagnostics"
        diagnostics = (
            [
                compare_hindsight_checkpoints(
                    record,
                    teacher=teacher,
                    student_before=initial,
                    student_after=final,
                    lookahead_steps=self.cfg.lookahead_steps,
                    authenticate=self.authenticate,
                    enabled=True,
                )
                for record, teacher, initial, final in zip(
                    source.replay, source.teachers, before_scores, after_scores
                )
            ]
            if result.global_step > 0
            else None
        )
        report["checkpoint_diagnostics"] = diagnostics
        report["checkpoint_diagnostics_missing_reason"] = (
            None if diagnostics is not None else "Student made no optimizer update."
        )
        report["phase"] = "after_evaluation"
        report["after"] = self.evaluate(backend, prompt)
        if self.cfg.diagnostic_ablations and mode == "vpo_verifier_shaped":
            if result.global_step == self.cfg.lookahead_steps:
                report["phase"] = "signal_ablations"
                report["signal_ablations"] = ablate_hindsight_diagnostics(
                    source.replay,
                    diagnostics=tuple(
                        row for batch in batches for row in batch["token_diagnostics"]
                    ),
                    lookahead_steps=self.cfg.lookahead_steps,
                    seed=self.cfg.seed,
                    authenticate=self.authenticate,
                    enabled=True,
                )
                report["signal_ablations_missing_reason"] = None
            else:
                report["signal_ablations_missing_reason"] = "Incomplete chronological replay."
        return report


def run_native_reference(
    rows: tuple[ConditioningFeatures, ...],
    task: CIRLProblem,
    root: Path,
    config: HindsightReferenceConfig,
    protocol: dict[str, Any],
    digest: str,
    authenticate: Authenticator,
) -> dict[str, Any]:
    experiment = _NativeExperiment(rows, task, root, config, protocol, digest, authenticate)
    report: dict[str, Any] = {
        "schema_version": "native-hindsight-reference-v1",
        "training_eligibility": "DEVELOPMENT",
        "configuration_digest": digest,
        "status": "running",
        "teacher": None,
        "students": [],
        "limitations": [
            "Tiny constructed proposal competence, not validated human assistance or alignment.",
            "Token aliases are fixed modulo eight; diversity is measured in reward space.",
            "Held-out seeds share the public task; no held-out task-family generalization claim.",
            "Teacher training is shared by both controls; VPO-only carries a matched teacher cost.",
        ],
    }
    return _execute_native_reference(experiment, report)


def _execute_native_reference(
    experiment: _NativeExperiment, report: dict[str, Any]
) -> dict[str, Any]:
    """Run the shared canonical teacher/replay pipeline for an authenticated codebook."""
    rows, task, root = experiment.rows, experiment.task, experiment.root
    config, protocol = experiment.cfg, experiment.protocol
    tokenizer = LocalConditioningTokenizer(rows)
    prompt = tokenizer.prompts[0]
    prefix = len(rows[0].names) if rows[0].configuration.mode == "learned_tokens" else 0
    total_tokens = len(tokenizer.encode(prompt)) + prefix + config.candidate_count
    if total_tokens > rows[0].configuration.max_tokens:
        raise ValueError("hindsight reference prompt exceeds the total token budget")
    protocol_wire = canonical_json(protocol, max_bytes=4_194_304)
    root.mkdir(parents=True, exist_ok=False)
    dataset = (
        canonical_json(
            {"prompt": prompt, "case_id": task.problem_id, "training_eligibility": "TRAIN"}
        )
        + "\n"
    )
    dataset_bytes = dataset.encode("utf-8")
    (root / "public.jsonl").write_bytes(dataset_bytes)
    experiment.dataset_digest = hashlib.sha256(dataset_bytes).hexdigest()
    (root / "protocol.json").write_text(protocol_wire, encoding="utf-8")
    try:
        report["teacher"], source = experiment.train_teacher(prompt)
        if source is None:
            report["status"] = "incomplete_teacher_window"
        else:
            (root / "manifest.json").write_text(
                canonical_json(source.to_dict(), max_bytes=4_194_304), encoding="utf-8"
            )
            for mode in ("vpo_only", "vpo_verifier_shaped"):
                report["students"].append(experiment.train_student(prompt, source, mode))
            report["status"] = (
                "completed"
                if all(
                    arm["optimizer_steps"] == config.lookahead_steps for arm in report["students"]
                )
                else "incomplete_student_replay"
            )
    except (Exception, KeyboardInterrupt) as error:
        report["status"] = "interrupted" if isinstance(error, KeyboardInterrupt) else "failed"
        report["error"] = f"{type(error).__name__}: {error}"
        report["rollout_attempts"] = experiment.attempts
        raise
    finally:
        report["teacher"] = experiment.executions.get("teacher", report["teacher"])
        for mode, arm in experiment.executions.items():
            if mode != "teacher" and all(row["mode"] != mode for row in report["students"]):
                report["students"].append(arm)
        (root / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report

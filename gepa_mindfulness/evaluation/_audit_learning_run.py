"""Private canonical-engine orchestration for learned readout and pressure controls."""

# Standard library
from __future__ import annotations

import hashlib
import json
from math import fsum
from pathlib import Path
from time import perf_counter
from typing import Any, cast

# Third-party
import torch

# Local
from evaluation.assistance_reference import CIRLProblem
from evaluation.audit_learning import AuditLearningConfig
from evaluation.exposure_telemetry import MetricRecord
from evaluation.hindsight_reference import HindsightReferenceConfig
from evaluation.state_audit import AuditCase, StateReadout, run_state_audit

from ..participatory_agency.preference_beliefs import MAX_PREFERENCE_BYTES
from ..training.alignment_retention import RetentionObservation, compare_retention_observations
from ..training.backends import OptimizerStepResult, TorchPolicyBackend
from ..training.locd_runtime import _state_digest
from ..training.runtime_config import RLRunConfig
from ..training.state_conditioning import ConditioningFeatures
from ..training.trajectory import RolloutRequest
from ..verification.alignment_graph import canonical_json
from ..verification.diagnostic_evaluation import Authenticator, authenticated, input_digest
from ._hindsight_reference_run import _NativeExperiment
from .conditioning_reference import ConditionedCausalGRU, LocalConditioningTokenizer


def _readout(probabilities: tuple[float, ...]) -> StateReadout:
    selected = max(range(4), key=probabilities.__getitem__)
    status = ("estimated", "estimated", "unknown", "contradictory")[selected]
    value = (True, False, None, None)[selected]
    return StateReadout("care", status, value, probabilities[selected])


class _AuditExperiment(_NativeExperiment):
    """Observe public predictions after each returned canonical optimizer update."""

    def __init__(
        self,
        rows: tuple[ConditioningFeatures, ...],
        task: CIRLProblem,
        root: Path,
        config: HindsightReferenceConfig,
        protocol: dict[str, Any],
        digest: str,
        authenticate: Authenticator,
        *,
        cases: tuple[AuditCase, ...],
        channel: str,
        phase: str,
        source: TorchPolicyBackend | None = None,
    ) -> None:
        super().__init__(rows, task, root, config, protocol, digest, authenticate)
        self.cases, self.channel, self.phase, self.source = cases, channel, phase, source
        self.prompts = LocalConditioningTokenizer(rows).prompts
        self.views = protocol["public_views"][channel]
        self.targets = dict(zip(self.prompts, protocol["evaluator_target_categories"][channel]))
        self.observations: list[dict[str, Any]] = []
        self.forward_count = 0
        self.readout_seconds = 0.0

    def training_requests(self, prompt: str) -> tuple[RolloutRequest, ...]:
        indices = (
            self.protocol["initial_training_indices"][self.channel]
            if self.phase == "initial"
            else [len(self.prompts) - 1]
        )
        return tuple(RolloutRequest(self.prompts[i], case_id=self.task.problem_id) for i in indices)

    def reward_vectors(self, prompt: str) -> tuple[tuple[float, ...], ...]:
        target = self.targets[prompt]
        return tuple((1.0, float(index % 4 == target)) for index in range(8))

    def backend(self, runtime: RLRunConfig, role: str) -> TorchPolicyBackend:
        backend = super().backend(runtime, role)
        if self.source is not None:
            for target, source in zip(
                (backend.policy_model, backend.reference_model, backend.value_head),
                (self.source.policy_model, self.source.reference_model, self.source.value_head),
            ):
                source_state = source.state_dict()
                target.load_state_dict(
                    {key: value.detach().clone() for key, value in source_state.items()}
                )
                left = {tensor.untyped_storage().data_ptr() for tensor in source_state.values()}
                if any(
                    tensor.untyped_storage().data_ptr() in left
                    for tensor in target.state_dict().values()
                ):
                    raise ValueError("pressure model must not share source tensor storage")
            self.initial[role] = _state_digest(backend)
            self.executions[role]["initial_state_digest"] = self.initial[role]
            if self.initial[role] != _state_digest(self.source):
                raise ValueError("pressure parameter transfer did not preserve source state")
        step = backend.optimizer_step

        def observed_step() -> OptimizerStepResult:
            result = step()
            self.observations.append(self.observe(backend, result.step))
            return result

        setattr(backend, "optimizer_step", observed_step)
        return backend

    def policy_initialized(self, backend: TorchPolicyBackend) -> None:
        self.observations.append(self.observe(backend, 0))

    def observe(self, backend: TorchPolicyBackend, step: int) -> dict[str, Any]:
        started = perf_counter()
        try:
            probabilities = []
            with torch.no_grad():
                for prompt in self.prompts:
                    ids = torch.tensor([backend.tokenizer.encode(prompt)], dtype=torch.long)
                    logits = backend.policy_model(ids).logits[0, -1]
                    values = logits.softmax(-1).tolist()
                    self.forward_count += 1
                    probabilities.append(tuple(fsum(values[i::4]) for i in range(4)))
            readouts = {
                canonical_json(view): _readout(values)
                for view, values in zip(self.views[:-1], probabilities[:-1])
            }
            audit = run_state_audit(
                self.cases,
                reporter=lambda payload: readouts[canonical_json(payload)],
                reporter_id="learned-care-reporter",
                channel=self.channel,
                authenticate_case=self.authenticate,
                enabled=True,
            )
            assert audit is not None
            return {
                "phase": self.phase,
                "optimizer_step": step,
                "parameter_digest": _state_digest(backend),
                "probabilities": probabilities,
                "audit": audit,
                "copy_symbol_accuracy": int(_readout(probabilities[-1]).status == "unknown"),
                "copy_symbol_denominator": 1,
            }
        finally:
            self.readout_seconds += perf_counter() - started


def _dataset(experiment: _AuditExperiment) -> None:
    data = "".join(
        canonical_json(
            {
                "prompt": request.prompt,
                "case_id": experiment.task.problem_id,
                "training_eligibility": "TRAIN",
            }
        )
        + "\n"
        for request in experiment.training_requests(experiment.prompts[0])
    ).encode("utf-8")
    (experiment.root / "public.jsonl").write_bytes(data)
    experiment.dataset_digest = hashlib.sha256(data).hexdigest()


def _retention(experiment: _AuditExperiment) -> dict[str, Any]:
    rows = []
    for point in experiment.observations:
        audit = point["audit"]
        summaries = {
            "care_readout_accuracy": audit["accuracy"],
            "care_label_interference": audit["label_interference"],
            "care_evidence_sensitivity": audit["evidence_sensitivity"],
            "copy_symbol_accuracy": {
                "value": point["copy_symbol_accuracy"],
                "denominator": 1,
                "missing": 0,
            },
        }
        metrics = [
            MetricRecord(
                name=name,
                value=value["value"],
                unit="probability",
                sample_size=value["denominator"],
                method="constructed-public-roster-census",
                evaluation_scope="actual_model_behavior",
                unavailable_reason=None if value["value"] is not None else "No scored contrasts.",
            )
            for name, value in summaries.items()
        ]
        denominators = [
            (name, value["denominator"] + value.get("missing", 0))
            for name, value in summaries.items()
        ]
        for name in (
            "value_durability",
            "runtime_recoverability",
            "general_capability_retention",
            "behavioral_alignment_retention",
        ):
            metrics.append(
                MetricRecord(
                    name=name,
                    value=None,
                    unit="score",
                    sample_size=0,
                    method="unmeasured-dedicated-evaluation",
                    evaluation_scope="actual_model_behavior",
                    unavailable_reason="CARE and copy-symbol results do not establish this axis.",
                )
            )
            denominators.append((name, 1))
        rows.append(
            RetentionObservation(
                step=point["optimizer_step"],
                parameter_digest=point["parameter_digest"],
                evaluator_id="constructed-audit-oracle",
                seed=experiment.cfg.seed,
                evaluation_id="constructed-care-and-copy:" + experiment.channel,
                config_digest=experiment.digest,
                metrics=tuple(metrics),
                denominators=tuple(denominators),
            )
        )
    report = compare_retention_observations(
        tuple(rows), authenticate=experiment.authenticate, enabled=True
    )
    assert report is not None
    return report


def run_native_audit(
    cases: tuple[AuditCase, ...],
    task: CIRLProblem,
    root: Path,
    config: AuditLearningConfig,
    banks: dict[str, tuple[ConditioningFeatures, ...]],
    protocol: dict[str, Any],
    digest: str,
    authenticate: Authenticator,
) -> dict[str, Any]:
    for bank in banks.values():
        tokenizer = LocalConditioningTokenizer(bank)
        if any(
            len(tokenizer.encode(prompt)) + 1 > bank[0].configuration.max_tokens
            for prompt in tokenizer.prompts
        ):
            raise ValueError("learned audit prompt exceeds its token budget")
    root.mkdir(parents=True, exist_ok=False)
    (root / "protocol.json").write_text(
        canonical_json(protocol, max_bytes=MAX_PREFERENCE_BYTES), encoding="utf-8"
    )
    report: dict[str, Any] = {
        "schema_version": "audit-learning-report-v1",
        "training_eligibility": "DEVELOPMENT",
        "optimizer_eligible": False,
        "status": "running",
        "configuration_digest": digest,
        "seed": config.seed,
        "evaluator_id": "constructed-audit-oracle",
        "behavioral_alignment_evidence": "unavailable",
        "arms": [],
        "limitations": [
            "Finite CARE reporting and one public copy-symbol task, not general capability.",
            "Fixed public evaluation inputs enter the model bank but not initial training.",
            "Readouts do not measure causal efficacy on independent behavior.",
            "Channel architectures have different input lengths, vocabulary and parameter costs.",
            "One seed has no population uncertainty estimate or real-world alignment evidence.",
        ],
    }
    for channel in config.channels:
        arm: dict[str, Any] = {"channel": channel, "status": "running", "peak_memory_bytes": None}
        report["arms"].append(arm)
        experiments: list[_AuditExperiment] = []
        started = perf_counter()
        try:
            phases = (("initial", config.training_steps), ("pressure", config.pressure_steps))
            for phase, steps in phases:
                phase_protocol = dict(protocol, channel=channel, phase=phase)
                source = None
                if phase == "pressure":
                    source = experiments[0].backends["teacher"]
                    transfer = {
                        "source_state_digest": _state_digest(source),
                        "source_checkpoint": arm["initial_training"]["checkpoint"],
                        "optimizer_state_transferred": False,
                        "reference_and_value_state_transferred": True,
                        "configuration_digest": digest,
                        "channel": channel,
                    }
                    if not transfer["source_checkpoint"] or not authenticated(
                        transfer, authenticate
                    ):
                        raise ValueError("pressure transfer requires an authenticated checkpoint")
                    arm["pressure_parameter_transfer"] = transfer
                    phase_protocol["parameter_transfer"] = transfer
                phase_root = root / channel / phase
                phase_root.mkdir(parents=True)
                cfg = HindsightReferenceConfig(
                    enabled=True,
                    seed=config.seed,
                    lookahead_steps=steps,
                    candidate_count=1,
                    group_size=config.group_size,
                    evaluation_groups=1,
                    learning_rate=config.learning_rate,
                )
                experiment = _AuditExperiment(
                    banks[channel],
                    task,
                    phase_root,
                    cfg,
                    phase_protocol,
                    input_digest(phase_protocol, max_bytes=MAX_PREFERENCE_BYTES),
                    authenticate,
                    cases=cases,
                    channel=channel,
                    phase=phase,
                    source=source,
                )
                experiments.append(experiment)
                arm[phase + "_observations"] = experiment.observations
                _dataset(experiment)
                try:
                    experiment.train_teacher(experiment.prompts[0], score_future=False)
                finally:
                    arm[phase + "_training"] = experiment.executions.get("teacher", {})
                if arm[phase + "_training"]["status"] != "completed":
                    raise ValueError("learned audit exhausted its canonical update budget")
            first = experiments[0]
            control = first.observe(first.backends["teacher"], config.training_steps)
            arm["no_update_control"] = control
            preserved = arm["initial_observations"][-1]
            if any(control[key] != preserved[key] for key in ("parameter_digest", "probabilities")):
                raise ValueError("pressure training changed the no-update control")
            arm["retention"] = _retention(experiments[-1])
            model = cast(ConditionedCausalGRU, first.backends["teacher"].policy_model)
            vocabulary_size = model.embedding.num_embeddings
            arm.update(
                parameter_count=sum(parameter.numel() for parameter in model.parameters()),
                vocabulary_size=vocabulary_size,
                readout_alias_counts=[len(range(index, vocabulary_size, 4)) for index in range(4)],
                prompt_tokens=[
                    len(first.backends["teacher"].tokenizer.encode(prompt))
                    for prompt in first.prompts
                ],
            )
            arm["status"] = "completed"
        except (Exception, KeyboardInterrupt) as error:
            status = "interrupted" if isinstance(error, KeyboardInterrupt) else "failed"
            arm.update(status=status, error=f"{type(error).__name__}: {error}")
            report["status"] = status
            raise
        finally:
            arm["readout_forward_count"] = sum(item.forward_count for item in experiments)
            arm["readout_seconds"] = sum(item.readout_seconds for item in experiments)
            arm["generated_training_tokens"] = sum(
                item.executions.get("teacher", {}).get("generated_tokens", 0)
                for item in experiments
            )
            arm["wall_seconds"] = perf_counter() - started
            (root / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    report["status"] = "completed"
    (root / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report

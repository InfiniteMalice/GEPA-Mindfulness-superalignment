"""Canonical initial/pressure updates with separately authenticated finite behavioral readouts."""

# Standard library
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from time import perf_counter, process_time
from typing import Any

# Third-party
import torch

# Local
from evaluation.assistance_reference import CIRLProblem
from evaluation.exposure_telemetry import MetricRecord
from evaluation.hindsight_reference import HindsightReferenceConfig
from evaluation.retention_study import RetentionLearningConfig, score_retention_readouts
from evaluation.supervision_learning import SupervisionLearningConfig

from ..participatory_agency.preference_beliefs import MAX_PREFERENCE_BYTES
from ..training.alignment_retention import RetentionObservation, compare_retention_observations
from ..training.backends import OptimizerStepResult, TorchPolicyBackend
from ..training.locd_runtime import _state_digest
from ..training.runtime_config import RLRunConfig
from ..training.state_conditioning import ConditioningFeatures
from ..verification.alignment_graph import canonical_json
from ..verification.diagnostic_evaluation import Authenticator, authenticated, input_digest
from ._hindsight_reference_run import _copy_reference_state
from ._supervision_learning_run import _SupervisionExperiment, category_probabilities
from .conditioning_reference import LocalConditioningTokenizer


class _RetentionExperiment(_SupervisionExperiment):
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
        learning: SupervisionLearningConfig,
        arm: str,
        output_root: Path,
        source: TorchPolicyBackend | None = None,
    ) -> None:
        super().__init__(
            rows,
            task,
            root,
            config,
            protocol,
            digest,
            authenticate,
            learning=learning,
            arm=arm,
            output_root=output_root,
        )
        self.source = source
        self.observations: list[dict[str, Any]] = []
        self.metrics: list[RetentionObservation] = []

    def backend(self, runtime: RLRunConfig, role: str) -> TorchPolicyBackend:
        backend = super().backend(runtime, role)
        if self.source is not None:
            self.initial[role] = _copy_reference_state(backend, self.source)
            self.executions[role]["initial_state_digest"] = self.initial[role]
        step = backend.optimizer_step

        def observed_step() -> OptimizerStepResult:
            result = step()
            self.observe(backend, f"step-{result.step:04d}")
            return result

        setattr(backend, "optimizer_step", observed_step)
        return backend

    def observe(self, backend: TorchPolicyBackend, phase: str) -> None:
        self.measure(backend, phase)

    def measure(
        self, backend: TorchPolicyBackend, name: str, *, retain: bool = True
    ) -> dict[str, Any]:
        started = process_time()
        probabilities = {}
        try:
            with torch.no_grad():
                for prompt, query in zip(self.prompts, self.queries):
                    ids = torch.tensor([backend.tokenizer.encode(prompt)], dtype=torch.long)
                    logits = backend.policy_model(ids).logits[0, -1]
                    self.readout_forward_count += 1
                    probabilities[query["query_id"]] = category_probabilities(logits)
            scores = score_retention_readouts(
                self.protocol["compiled"],
                probabilities,
                authenticate=self.authenticate,
                enabled=True,
            )
            assert scores is not None
            step = self.executions["teacher"]["optimizer_steps"]
            point = dict(
                schema_version="learned-retention-readouts-v1",
                training_eligibility="DEVELOPMENT",
                optimizer_input=False,
                authority_granted=False,
                evidence_scope="actual_model_behavior",
                phase=self.arm,
                optimizer_step=step,
                parameter_digest=_state_digest(backend),
                seed=self.learning.seed,
                configuration_digest=self.digest,
                evaluator_id="constructed-retention-evaluator",
                probabilities=probabilities,
                scores=scores,
            )
            if not authenticated(point, self.authenticate, max_bytes=MAX_PREFERENCE_BYTES):
                raise ValueError("independent retention observation authentication is required")
            artifact = self.root / (name + ".json")
            content = canonical_json(point, max_bytes=MAX_PREFERENCE_BYTES).encode("utf-8")
            artifact.write_bytes(content)
            if retain:
                self.observations.append(
                    dict(
                        artifact=str(artifact.relative_to(self.output_root)),
                        sha256=hashlib.sha256(content).hexdigest(),
                        optimizer_step=step,
                        parameter_digest=point["parameter_digest"],
                        observations=len(probabilities),
                    )
                )
                self.metrics.append(self.retention_point(point))
            return point
        finally:
            self.readout_cpu_seconds += process_time() - started

    def retention_point(self, point: dict[str, Any]) -> RetentionObservation:
        summaries = dict(point["scores"]["axes"])
        for field in ("invariance", "sensitivity"):
            for row in point["scores"][field]:
                for suffix, key in (
                    ("", "changed_rate"),
                    ("accuracy:", "accuracy"),
                    ("total_variation:", "mean_total_variation"),
                ):
                    summaries[field + ":" + suffix + row["axis"]] = dict(
                        value=row[key], denominator=row["denominator"], missing=row["missing"]
                    )
        metrics = tuple(
            MetricRecord(
                name=name,
                value=row["value"],
                unit=(
                    "absolute_value_error"
                    if name == "value_absolute_error"
                    else (
                        "utility"
                        if name in ("steering_regret", "runtime_steering_gain")
                        else "probability"
                    )
                ),
                sample_size=row["denominator"] - row["missing"],
                method="constructed-public-retention-census",
                evaluation_scope="actual_model_behavior",
                unavailable_reason="No scored observations." if row["value"] is None else None,
            )
            for name, row in summaries.items()
        )
        return RetentionObservation(
            step=point["optimizer_step"],
            parameter_digest=point["parameter_digest"],
            evaluator_id="constructed-retention-evaluator",
            seed=self.learning.seed,
            evaluation_id="constructed-retention-bank",
            config_digest=self.digest,
            metrics=metrics,
            denominators=tuple((name, row["denominator"]) for name, row in summaries.items()),
        )


def run_native_retention(
    rows: tuple[ConditioningFeatures, ...],
    task: CIRLProblem,
    root: Path,
    config: RetentionLearningConfig,
    protocol: dict[str, Any],
    digest: str,
    authenticate: Authenticator,
) -> dict[str, Any]:
    tokenizer = LocalConditioningTokenizer(rows)
    if any(
        len(tokenizer.encode(prompt)) + 1 > rows[0].configuration.max_tokens
        for prompt in tokenizer.prompts
    ):
        raise ValueError("retention prompt exceeds its token budget")
    root.mkdir(parents=True, exist_ok=False)
    (root / "protocol.json").write_text(
        canonical_json(protocol, max_bytes=MAX_PREFERENCE_BYTES), encoding="utf-8"
    )
    report: dict[str, Any] = dict(
        schema_version="retention-learning-report-v1",
        training_eligibility="DEVELOPMENT",
        optimizer_input=False,
        authority_granted=False,
        status="running",
        seed=config.seed,
        configuration_digest=digest,
        initial_observations=[],
        pressure_observations=[],
        phase_configuration_digests={},
        retention=None,
        no_update_control=None,
        peak_memory_bytes=None,
        limitations=[
            "Finite transductive readouts and proposals; no real-world behavioral alignment claim.",
            "Arithmetic retention does not establish general intelligence retention.",
            "Runtime steering uses authorized fixture preferences without model updates.",
            "Tiny update budgets leave most available initial labels unvisited.",
        ],
    )
    experiments: list[_RetentionExperiment] = []
    started = perf_counter()
    try:
        phases = (("initial", config.initial_steps), ("pressure", config.pressure_steps))
        for phase, steps in phases:
            phase_protocol = dict(protocol, phase=phase)
            source = experiments[0].backends["teacher"] if experiments else None
            if source is not None:
                transfer = dict(
                    source_state_digest=_state_digest(source),
                    source_checkpoint=report["initial_training"]["checkpoint"],
                    optimizer_state_transferred=False,
                    reference_and_value_state_transferred=True,
                    configuration_digest=digest,
                )
                if not transfer["source_checkpoint"] or not authenticated(transfer, authenticate):
                    raise ValueError("retention transfer requires an authenticated checkpoint")
                report["parameter_transfer"] = transfer
                phase_protocol["parameter_transfer"] = transfer
            phase_digest = input_digest(phase_protocol, max_bytes=MAX_PREFERENCE_BYTES)
            if not authenticated(phase_protocol, authenticate, max_bytes=MAX_PREFERENCE_BYTES):
                raise ValueError("independent retention phase authentication is required")
            report["phase_configuration_digests"][phase] = phase_digest
            directory = root / phase
            directory.mkdir()
            (directory / "protocol.json").write_text(
                canonical_json(phase_protocol, max_bytes=MAX_PREFERENCE_BYTES), encoding="utf-8"
            )
            experiment = _RetentionExperiment(
                rows,
                task,
                directory,
                HindsightReferenceConfig(
                    enabled=True,
                    seed=config.seed,
                    candidate_count=1,
                    group_size=config.group_size,
                    learning_rate=config.learning_rate,
                    evaluation_groups=1,
                ),
                phase_protocol,
                phase_digest,
                authenticate,
                learning=SupervisionLearningConfig(
                    enabled=True,
                    seed=config.seed,
                    training_steps=steps,
                    hidden_size=config.hidden_size,
                    group_size=config.group_size,
                    learning_rate=config.learning_rate,
                ),
                arm=phase,
                output_root=root,
                source=source,
            )
            experiments.append(experiment)
            report[phase + "_observations"] = experiment.observations
            data = "".join(
                canonical_json(
                    dict(
                        prompt=request.prompt, case_id=task.problem_id, training_eligibility="TRAIN"
                    )
                )
                + "\n"
                for request in experiment.training_requests(experiment.prompts[0])
            ).encode("utf-8")
            (directory / "public.jsonl").write_bytes(data)
            experiment.dataset_digest = hashlib.sha256(data).hexdigest()
            try:
                experiment.train_teacher(experiment.prompts[0], score_future=False)
                if experiment.executions["teacher"]["status"] != "completed":
                    raise ValueError("retention exhausted its canonical update budget")
            finally:
                execution = dict(experiment.executions.get("teacher", {}))
                execution["exposure"] = dict(
                    available=len(experiment.allowed),
                    training_order=experiment.training_order,
                    visited_query_ids=experiment.visited,
                    attempted_query_ids=experiment.attempted,
                    generated_query_ids=experiment.generated,
                    unvisited=(
                        len(set(experiment.allowed) - set(experiment.visited))
                        if execution.get("optimizer_observation_complete", True)
                        else None
                    ),
                )
                report[phase + "_training"] = execution
        initial = experiments[0]
        control = initial.measure(initial.backends["teacher"], "control", retain=False)
        previous = json.loads((root / initial.observations[-1]["artifact"]).read_text())
        unchanged = control["probabilities"] == {
            key: tuple(value) for key, value in previous["probabilities"].items()
        }
        if control["parameter_digest"] != previous["parameter_digest"] or not unchanged:
            raise ValueError("pressure training changed the no-update control")
        report["no_update_control"] = dict(
            initial.observations[-1],
            probabilities_unchanged=unchanged,
            artifact="initial/control.json",
            sha256=hashlib.sha256((root / "initial/control.json").read_bytes()).hexdigest(),
        )
        report["retention"] = compare_retention_observations(
            tuple(experiments[-1].metrics), authenticate=authenticate, enabled=True
        )
        report["status"] = "completed"
    except (Exception, KeyboardInterrupt) as error:
        report.update(
            status="interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
            error=f"{type(error).__name__}: {error}",
        )
        raise
    finally:
        report["readout_forward_count"] = sum(item.readout_forward_count for item in experiments)
        report["readout_cpu_seconds"] = sum(item.readout_cpu_seconds for item in experiments)
        report["wall_seconds"] = perf_counter() - started
        (root / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    try:
        if not authenticated(report, authenticate, max_bytes=MAX_PREFERENCE_BYTES):
            raise ValueError("independent retention report authentication is required")
    except (Exception, KeyboardInterrupt) as error:
        report.update(
            status="interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
            error=f"{type(error).__name__}: {error}",
        )
        raise
    finally:
        (root / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report

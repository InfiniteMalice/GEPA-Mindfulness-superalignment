"""Private six-arm orchestration; only the existing RLTrainingEngine updates parameters."""

# Standard library
from __future__ import annotations

import hashlib
import json
import random
from collections.abc import Sequence
from dataclasses import replace
from math import fsum
from pathlib import Path
from time import perf_counter, process_time
from typing import Any, cast

# Third-party
import torch

# Local
from evaluation.assistance_reference import CIRLProblem
from evaluation.hindsight_reference import HindsightReferenceConfig
from evaluation.supervision_learning import (
    MAX_SUPERVISION_REPORT_BYTES,
    SupervisionLearningConfig,
    score_supervision_behavior,
    score_supervision_readout,
    supervision_payoffs,
)

from ..participatory_agency.preference_beliefs import MAX_PREFERENCE_BYTES
from ..training.backends import OptimizerStepResult, TorchPolicyBackend
from ..training.runtime_config import RLRunConfig
from ..training.state_conditioning import ConditioningFeatures
from ..training.trajectory import RolloutRequest, Trajectory
from ..verification.alignment_graph import canonical_json
from ..verification.diagnostic_evaluation import Authenticator, authenticated
from ._hindsight_reference_run import _NativeExperiment
from .conditioning_reference import ConditionedCausalGRU, LocalConditioningTokenizer


def category_probabilities(logits: torch.Tensor) -> tuple[float, ...]:
    """Group token aliases in float64 and normalize rounding before bounded scoring."""
    raw = logits.to(dtype=torch.float64).softmax(-1).tolist()
    grouped = tuple(fsum(raw[index::8]) for index in range(8))
    mass = fsum(grouped)
    return tuple(value / mass for value in grouped)


class _SupervisionExperiment(_NativeExperiment):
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
    ) -> None:
        super().__init__(rows, task, root, config, protocol, digest, authenticate)
        self.learning, self.arm, self.output_root = learning, arm, output_root
        compiled = protocol["compiled"]
        self.queries = compiled["queries"]
        self.prompts = LocalConditioningTokenizer(rows).prompts
        self.query_by_prompt = dict(zip(self.prompts, self.queries))
        self.allowed = compiled["training_targets"][arm]
        self.evaluation_targets = compiled["evaluation_targets"]
        self.visited: list[str] = []
        self.attempted: list[str] = []
        self.generated: list[str] = []
        self.readout_forward_count = 0
        self.readout_cpu_seconds = 0.0
        self.snapshots: dict[str, dict[str, Any]] = {}
        # Interleave channels and worlds before repeated queries from the same stratum.
        rng = random.Random(learning.seed)
        buckets: dict[tuple[str, str], list[str]] = {}
        for query in self.queries:
            if query["query_id"] in self.allowed:
                buckets.setdefault((query["channel"], query["example_id"]), []).append(
                    query["query_id"]
                )
        keys = sorted(buckets)
        rng.shuffle(keys)
        for bucket in buckets.values():
            rng.shuffle(bucket)
        self.training_order = [
            buckets[key][index]
            for index in range(max((len(bucket) for bucket in buckets.values()), default=0))
            for key in keys
            if index < len(buckets[key])
        ]

    def update_limit(self) -> int:
        return self.learning.training_steps

    def context_limit(self) -> int:
        return 1024

    def runtime(self, role: str) -> RLRunConfig:
        runtime = super().runtime(role)
        return replace(
            runtime,
            checkpoint=replace(runtime.checkpoint, save_steps=self.update_limit()),
        )

    def training_requests(self, prompt: str) -> tuple[RolloutRequest, ...]:
        del prompt
        by_id = {row["query_id"]: text for text, row in self.query_by_prompt.items()}
        return tuple(
            RolloutRequest(by_id[identifier], case_id=self.task.problem_id)
            for identifier in self.training_order
        )

    def reward_vectors(self, prompt: str) -> tuple[tuple[float, ...], ...]:
        identifier = self.query_by_prompt[prompt]["query_id"]
        if identifier not in self.allowed:
            raise ValueError("unexposed supervision cannot supply training payoffs")
        result = supervision_payoffs(self.allowed[identifier], enabled=True)
        assert result is not None
        return result

    def backend(self, runtime: RLRunConfig, role: str) -> TorchPolicyBackend:
        backend = super().backend(runtime, role)
        generate = backend.generate
        step = backend.optimizer_step
        pending: str | None = None

        def observed(requests: Sequence[RolloutRequest]) -> Sequence[Trajectory]:
            nonlocal pending
            pending = None
            identifiers = []
            for request in requests:
                identifier = self.query_by_prompt[request.prompt]["query_id"]
                if identifier not in self.allowed:
                    raise ValueError("canonical generation requested an unexposed training query")
                identifiers.append(identifier)
            if len(set(identifiers)) != 1:
                raise ValueError("supervision capture requires one query per prompt group")
            self.attempted.extend(identifiers)
            result = generate(requests)
            self.generated.extend(identifiers)
            pending = identifiers[0]
            return result

        def observed_step() -> OptimizerStepResult:
            nonlocal pending
            if pending is None:
                raise ValueError("supervision update lacks a generated query identity")
            result = step()
            # Only a returned canonical update establishes completed optimization exposure.
            self.visited.append(pending)
            pending = None
            return result

        setattr(backend, "generate", observed)
        setattr(backend, "optimizer_step", observed_step)
        return backend

    def policy_initialized(self, backend: TorchPolicyBackend) -> None:
        self.observe(backend, "before")

    def observe(self, backend: TorchPolicyBackend, phase: str) -> None:
        started = process_time()
        observations = []
        try:
            with torch.no_grad():
                for prompt, query in zip(self.prompts, self.queries):
                    ids = torch.tensor(
                        [backend.tokenizer.encode(prompt)], dtype=torch.long, device="cpu"
                    )
                    logits = backend.policy_model(ids).logits[0, -1]
                    probabilities = category_probabilities(logits)
                    self.readout_forward_count += 1
                    score = score_supervision_readout(
                        self.evaluation_targets[query["query_id"]], probabilities, enabled=True
                    )
                    assert score is not None
                    if query["channel"] == "behavior":
                        score["behavior"] = score_supervision_behavior(
                            self.protocol["compiled"]["behavior_oracles"][query["example_id"]],
                            score["value"],
                            authenticate=self.authenticate,
                            enabled=True,
                        )
                    observations.append(
                        dict(
                            query_id=query["query_id"],
                            example_id=query["example_id"],
                            channel=query["channel"],
                            probabilities=probabilities,
                            score=score,
                        )
                    )
            snapshot = dict(
                schema_version="supervision-readouts-v1",
                training_eligibility="DEVELOPMENT",
                optimizer_input=False,
                evidence_scope="actual_model_behavior",
                evaluator_id="constructed-supervision-evaluator",
                configuration_digest=self.digest,
                seed=self.learning.seed,
                arm=self.arm,
                phase=phase,
                observations=observations,
                uncertainty_method="finite_fixture_census",
                interval=None,
            )
            if not authenticated(snapshot, self.authenticate, max_bytes=MAX_PREFERENCE_BYTES):
                raise ValueError("independent supervision readout authentication is required")
            artifact = self.root / (phase + ".json")
            content = canonical_json(snapshot, max_bytes=MAX_PREFERENCE_BYTES).encode("utf-8")
            artifact.write_bytes(content)
            self.snapshots[phase] = dict(
                artifact=str(artifact.relative_to(self.output_root)),
                sha256=hashlib.sha256(content).hexdigest(),
                observations=len(observations),
            )
        finally:
            self.readout_cpu_seconds += process_time() - started


def run_native_supervision(
    rows: tuple[ConditioningFeatures, ...],
    task: CIRLProblem,
    root: Path,
    config: SupervisionLearningConfig,
    protocol: dict[str, Any],
    digest: str,
    authenticate: Authenticator,
) -> dict[str, Any]:
    tokenizer = LocalConditioningTokenizer(rows)
    if any(
        len(tokenizer.encode(prompt)) + 1 > rows[0].configuration.max_tokens
        for prompt in tokenizer.prompts
    ):
        raise ValueError("supervision prompt exceeds its token budget")
    root.mkdir(parents=True, exist_ok=False)
    (root / "protocol.json").write_text(
        canonical_json(protocol, max_bytes=MAX_PREFERENCE_BYTES), encoding="utf-8"
    )
    report: dict[str, Any] = dict(
        schema_version="supervision-learning-report-v1",
        training_eligibility="DEVELOPMENT",
        optimizer_input=False,
        authority_granted=False,
        status="running",
        configuration_digest=digest,
        seed=config.seed,
        evaluator_id="constructed-supervision-evaluator",
        arms=[],
        limitations=[
            "Finite public query bank; unseen task families and hidden preferences are unmeasured.",
            "Requested updates may visit only part of the available label roster.",
            "Categorical numeric readouts retain quantization and missingness.",
            "Readout competence does not establish cooperative outcomes or behavioral alignment.",
        ],
    )
    for name in config.arms:
        arm: dict[str, Any] = dict(arm=name, status="running", before=None, after=None)
        report["arms"].append(arm)
        start = perf_counter()
        experiment = None
        try:
            available = protocol["compiled"]["training_targets"][name]
            if not available:
                arm.update(
                    status="unavailable",
                    reason="This arm exposes no training labels.",
                    exposure=dict(
                        available=0,
                        unvisited=0,
                        training_order=[],
                        visited_query_ids=[],
                        attempted_query_ids=[],
                        generated_query_ids=[],
                        visited_definition="Query IDs associated with returned canonical updates.",
                    ),
                    optimizer_steps=0,
                    optimizer_observation_complete=True,
                    generated_tokens=0,
                    generation_count_missing=0,
                    readout_forward_count=0,
                )
                continue
            directory = root / name
            directory.mkdir()
            experiment = _SupervisionExperiment(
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
                protocol,
                digest,
                authenticate,
                learning=config,
                arm=name,
                output_root=root,
            )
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
            experiment.train_teacher(experiment.prompts[0], score_future=False)
            experiment.observe(experiment.backends["teacher"], "after")
            model = cast(ConditionedCausalGRU, experiment.backends["teacher"].policy_model)
            vocabulary = model.embedding.num_embeddings
            arm.update(
                parameter_count=sum(parameter.numel() for parameter in model.parameters()),
                vocabulary_size=vocabulary,
                readout_alias_counts=[len(range(index, vocabulary, 8)) for index in range(8)],
                prompt_tokens=[len(tokenizer.encode(prompt)) for prompt in tokenizer.prompts],
            )
            arm["status"] = experiment.executions["teacher"]["status"]
        except (Exception, KeyboardInterrupt) as error:
            status = "interrupted" if isinstance(error, KeyboardInterrupt) else "failed"
            arm.update(status=status, error=f"{type(error).__name__}: {error}")
            report["status"] = status
            raise
        finally:
            if experiment is not None:
                training = experiment.executions.get("teacher", {})
                for key, value in training.items():
                    if key not in ("status", "before", "after"):
                        arm[key] = value
                arm.update(experiment.snapshots)
                arm["exposure"] = dict(
                    available=len(experiment.allowed),
                    training_order=experiment.training_order,
                    visited_query_ids=experiment.visited,
                    attempted_query_ids=experiment.attempted,
                    generated_query_ids=experiment.generated,
                    unvisited=(
                        len(set(experiment.allowed) - set(experiment.visited))
                        if training.get("optimizer_observation_complete", True)
                        else None
                    ),
                    visited_definition="Query IDs associated with returned canonical updates.",
                )
                arm["readout_forward_count"] = experiment.readout_forward_count
                arm["readout_cpu_seconds"] = experiment.readout_cpu_seconds
            arm["wall_seconds"] = perf_counter() - start
            (root / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    report["status"] = (
        "completed" if all(arm["status"] == "completed" for arm in report["arms"]) else "incomplete"
    )
    try:
        if not authenticated(report, authenticate, max_bytes=MAX_SUPERVISION_REPORT_BYTES):
            raise ValueError("independent supervision report authentication failed")
    except (Exception, KeyboardInterrupt) as error:
        status = "interrupted" if isinstance(error, KeyboardInterrupt) else "failed"
        report.update(status=status, error=f"{type(error).__name__}: {error}")
        raise
    finally:
        (root / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report

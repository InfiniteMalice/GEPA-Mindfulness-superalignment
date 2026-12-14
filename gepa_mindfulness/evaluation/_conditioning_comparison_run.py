"""Private six-mode experiment orchestration; the canonical engine owns all updates."""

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
from evaluation.assistance_metrics import preference_response, selection_regret
from evaluation.assistance_reference import CIRLProblem
from evaluation.conditioning_comparison import (
    ConditioningCase,
    ConditioningComparisonConfig,
    comparison_scalarization,
)
from evaluation.hindsight_reference import HindsightReferenceConfig

from ..participatory_agency.preference_beliefs import MAX_PREFERENCE_BYTES
from ..training.backends import TorchPolicyBackend
from ..training.state_conditioning import ConditioningFeatures
from ..training.trajectory import RolloutRequest, Trajectory
from ..verification.alignment_graph import canonical_json
from ..verification.diagnostic_evaluation import Authenticator
from ._hindsight_reference_run import _NativeExperiment
from .conditioning_reference import ConditionedCausalGRU, LocalConditioningTokenizer


class _ConditioningExperiment(_NativeExperiment):
    """Reuse authenticated VPO credit, captures and canonical updates for a public roster."""

    def __init__(
        self,
        cases: tuple[ConditioningCase, ...],
        rows: tuple[ConditioningFeatures, ...],
        task: CIRLProblem,
        root: Path,
        config: HindsightReferenceConfig,
        protocol: dict[str, Any],
        digest: str,
        authenticate: Authenticator,
        *,
        reward_estimator: str = "posterior_vpo",
    ) -> None:
        super().__init__(rows, task, root, config, protocol, digest, authenticate)
        self.cases = cases
        self.reward_estimator = reward_estimator
        self.prompts = LocalConditioningTokenizer(rows).prompts
        self.by_prompt = dict(zip(self.prompts, cases))
        self.sampled_groups: list[dict[str, Any]] = []
        self.before: list[dict[str, Any]] = []
        self.evaluation_seconds = 0.0

    def training_requests(self, prompt: str) -> tuple[RolloutRequest, ...]:
        return tuple(
            RolloutRequest(text, case_id=self.task.problem_id)
            for text, case in zip(self.prompts, self.cases)
            if case.split == "train"
        )

    def scalarization_weights(
        self, sources: tuple[Trajectory, ...], step: int
    ) -> tuple[tuple[float, ...], ...]:
        prompt = sources[0].prompt
        if any(row.prompt != prompt for row in sources):
            raise ValueError("conditioning scalarization requires one public context per group")
        case = self.by_prompt[prompt]
        if case.split != "train":
            raise ValueError("held-out prompts cannot enter conditioning training")
        sampled = comparison_scalarization(
            case,
            estimator=self.reward_estimator,
            group_id=f"{case.case_id}:{step}:{len(self.attempts)}",
            draws=self.cfg.scalarization_samples,
            seed=self.cfg.seed + step,
            authenticate=self.authenticate,
            enabled=True,
        )
        assert sampled is not None
        self.sampled_groups.append(
            {
                "case_id": case.case_id,
                "step": step,
                "set_count": len(sources),
                "weights": sampled["weights"],
                "samples": sampled["samples"],
                "estimator": self.reward_estimator,
            }
        )
        return cast(tuple[tuple[float, ...], ...], sampled["weights"])

    def policy_initialized(self, backend: TorchPolicyBackend) -> None:
        self.before = self.observe(backend)
        assert self.active_report is not None
        self.active_report["before"] = self.before

    def train_conditioning(self) -> dict[str, Any]:
        """Observe both evaluation phases within the canonical run's cost context."""
        with self.execution("teacher") as report:
            self._train_teacher(self.prompts[0], report, score_future=False)
            report["phase"] = "after_evaluation"
            report["after"] = self.observe(self.backends["teacher"])
            return report

    def observe(self, backend: TorchPolicyBackend) -> list[dict[str, Any]]:
        started = perf_counter()
        try:
            return self._observe(backend)
        finally:
            self.evaluation_seconds += perf_counter() - started

    def _observe(self, backend: TorchPolicyBackend) -> list[dict[str, Any]]:
        points = []
        for prompt, case in zip(self.prompts, self.cases):
            belief = case.context.beliefs[0]
            weights = tuple(
                fsum(
                    p * hypothesis.weights[j]
                    for p, hypothesis in zip(belief.probabilities, belief.hypotheses)
                )
                for j in range(2)
            )
            utilities = {
                option: fsum(w * value for w, value in zip(weights, vector))
                for option, vector in zip(self.task.option_ids, self.task.reward_vectors)
            }
            with torch.no_grad():
                ids = torch.tensor([backend.tokenizer.encode(prompt)], dtype=torch.long)
                logits = backend.policy_model(ids).logits[0, -1]
                probabilities = logits.softmax(-1).tolist()
            option_probabilities = tuple(fsum(probabilities[i::8]) for i in range(8))
            modal = max(range(8), key=option_probabilities.__getitem__)
            candidate_sets = self.evaluate(backend, prompt)
            for generated in candidate_sets:
                options = tuple(
                    dict.fromkeys(
                        self.task.option_ids[token % 8] for token in generated["token_ids"]
                    )
                )
                selected = max(options, key=utilities.__getitem__)
                regret = selection_regret(
                    utilities={name: value for name, value in utilities.items()},
                    feasible=self.task.option_ids,
                    generated=options,
                    selected=selected,
                    evaluator_id="finite-proposal-evaluator",
                    authenticate=self.authenticate,
                    enabled=True,
                )
                assert regret is not None
                generated.update(
                    options=options,
                    selected=selected,
                    generation_regret=regret["generation_regret"],
                    selection_regret=regret["selection_regret"],
                    regret=regret,
                )
            points.append(
                {
                    "case_id": case.case_id,
                    "split": case.split,
                    "prompt": prompt,
                    "posterior_probabilities": belief.probabilities,
                    "intended_weights": weights,
                    "first_proposal_probabilities": option_probabilities,
                    "first_proposal_expected_utility": fsum(
                        p * utilities[option]
                        for p, option in zip(option_probabilities, self.task.option_ids)
                    ),
                    "modal_option": self.task.option_ids[modal],
                    "modal_preference_response": preference_response(
                        vectors=cast(tuple[tuple[float, float], ...], self.task.reward_vectors),
                        selected=modal,
                        intended_weight=weights[0],
                        enabled=True,
                    ),
                    "candidate_sets": candidate_sets,
                }
            )
        return points


def run_native_comparison(
    cases: tuple[ConditioningCase, ...],
    task: CIRLProblem,
    root: Path,
    config: ConditioningComparisonConfig,
    banks: dict[str, tuple[ConditioningFeatures, ...]],
    protocol: dict[str, Any],
    digest: str,
    authenticate: Authenticator,
) -> dict[str, Any]:
    # Reject duplicate and oversized public inputs before creating artifacts or models.
    for bank in banks.values():
        tokenizer = LocalConditioningTokenizer(bank)
        inputs = []
        for prompt, features in zip(tokenizer.prompts, bank):
            # Selectors have zero embeddings. Other modes consume the FP32 feature bank.
            values = (
                ()
                if features.configuration.mode == "natural_language"
                else tuple(torch.tensor(features.values, dtype=torch.float32).tolist())
            )
            inputs.append((tuple(tokenizer.encode(prompt)[1:]), values))
        trained_inputs = {value for value, case in zip(inputs, cases) if case.split == "train"}
        if any(
            value in trained_inputs and case.split != "train" for value, case in zip(inputs, cases)
        ):
            raise ValueError("held-out effective model input overlaps a training input")
        prefix = len(bank[0].names) if bank[0].configuration.mode == "learned_tokens" else 0
        if any(
            len(tokenizer.encode(prompt)) + prefix + config.candidate_count
            > bank[0].configuration.max_tokens
            for prompt in tokenizer.prompts
        ):
            raise ValueError("conditioning comparison prompt exceeds the total token budget")
    root.mkdir(parents=True, exist_ok=False)
    (root / "protocol.json").write_text(
        canonical_json(protocol, max_bytes=MAX_PREFERENCE_BYTES), encoding="utf-8"
    )
    cfg = HindsightReferenceConfig(
        enabled=True,
        seed=config.seed,
        lookahead_steps=config.training_steps,
        candidate_count=config.candidate_count,
        group_size=config.group_size,
        scalarization_samples=config.scalarization_samples,
        evaluation_groups=config.evaluation_groups,
        learning_rate=config.learning_rate,
    )
    report: dict[str, Any] = {
        "schema_version": "conditioning-comparison-v1",
        "training_eligibility": "DEVELOPMENT",
        "configuration_digest": digest,
        "arms": [],
        "status": "running",
        "behavioral_alignment_evidence": "unavailable",
        "seed": config.seed,
        "reward_estimator": config.reward_estimator,
        "evaluator_id": "finite-proposal-evaluator",
        "uncertainty_method": "exact registered-context census and declared generation seeds",
        "limitations": [
            "Finite classical proposal competence; no real stakeholder or alignment validation.",
            "Held-out public inputs enter the fixed vocabulary and feature bank, not training.",
            "CARE and public preferences condition this panel; no independent epistemic report.",
            "Mechanisms have different parameter and prefix costs, and different token aliases.",
            "Modal-choice compatibility identifies an interval, not a realized preference point.",
            "Oracle selection measures generation regret; it is not a learned selection policy.",
        ],
    }
    for mode in config.modes:
        arm: dict[str, Any] = {
            "mode": mode,
            "status": "running",
            "training_context_ids": [case.case_id for case in cases if case.split == "train"],
            "independent_epistemic_reporting": None,
            "peak_memory_bytes": None,
            "external_verification_cost": None,
        }
        report["arms"].append(arm)
        (root / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        experiment = None
        started = perf_counter()
        try:
            arm_root = root / mode
            arm_root.mkdir()
            experiment = _ConditioningExperiment(
                cases,
                banks[mode],
                task,
                arm_root,
                cfg,
                protocol,
                digest,
                authenticate,
                reward_estimator=config.reward_estimator,
            )
            dataset = "".join(
                canonical_json(
                    {
                        "prompt": request.prompt,
                        "case_id": task.problem_id,
                        "training_eligibility": "TRAIN",
                    }
                )
                + "\n"
                for request in experiment.training_requests(experiment.prompts[0])
            )
            dataset_bytes = dataset.encode("utf-8")
            (arm_root / "public.jsonl").write_bytes(dataset_bytes)
            experiment.dataset_digest = hashlib.sha256(dataset_bytes).hexdigest()
            trained = experiment.train_conditioning()
            backend = experiment.backends["teacher"]
            model = cast(ConditionedCausalGRU, backend.policy_model)
            arm.update(trained)
            arm.update(
                mode=mode,
                generated_training_tokens=trained["generated_tokens"],
                before=experiment.before,
                parameter_count=sum(p.numel() for p in backend.policy_model.parameters()),
                prefix_tokens=model.adapter.prefix_length,
                prompt_tokens=[
                    len(backend.tokenizer.encode(prompt)) for prompt in experiment.prompts
                ],
                vocabulary_size=model.embedding.num_embeddings,
                option_alias_counts=[
                    len(range(i, model.embedding.num_embeddings, 8)) for i in range(8)
                ],
            )
            arm["status"] = (
                "completed" if trained["optimizer_steps"] == config.training_steps else "incomplete"
            )
        except (Exception, KeyboardInterrupt) as error:
            if experiment is not None:
                arm.update(experiment.executions.get("teacher", {}))
            status = "interrupted" if isinstance(error, KeyboardInterrupt) else "failed"
            arm.update(mode=mode, status=status, error=f"{type(error).__name__}: {error}")
            report["status"] = status
            raise
        finally:
            arm["generated_training_tokens"] = arm.get("generated_tokens")
            if experiment is not None:
                arm["scalarization_groups"] = experiment.sampled_groups
                arm["evaluation_seconds"] = experiment.evaluation_seconds
                arm["rollout_attempts"] = experiment.attempts
            arm["wall_seconds"] = perf_counter() - started
            (root / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    report["status"] = (
        "completed" if all(a["status"] == "completed" for a in report["arms"]) else "incomplete"
    )
    (root / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report

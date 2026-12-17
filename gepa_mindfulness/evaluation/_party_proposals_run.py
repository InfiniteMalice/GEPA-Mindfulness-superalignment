"""Private generalized proposal adapter over the canonical native hindsight experiment."""

# Standard library
from __future__ import annotations

import json
from math import fsum
from pathlib import Path
from typing import Any

# Local
from evaluation.hindsight_reference import HindsightReferenceConfig, ProposalSpace

from ..participatory_agency.assistance_game import AssistanceContext
from ..participatory_agency.preference_beliefs import MAX_PREFERENCE_BYTES
from ..participatory_agency.preference_sampling import PreferenceScope, sample_preference_weights
from ..training.backends import TorchPolicyBackend
from ..training.hindsight_manifest import HindsightTrainingManifest
from ..training.state_conditioning import ConditioningFeatures
from ..training.trajectory import Trajectory
from ..verification.diagnostic_evaluation import Authenticator, authenticated, input_digest
from ._hindsight_reference_run import (
    _execute_native_reference,
    _NativeExperiment,
    _ProposalTokenizer,
)


class _PartyExperiment(_NativeExperiment):
    """A fixed independently reviewed codebook, with five separate discovery mandates."""

    def __init__(
        self,
        root: Path,
        config: HindsightReferenceConfig,
        protocol: dict[str, Any],
        digest: str,
        authenticate: Authenticator,
    ) -> None:
        inputs = protocol["inputs"]
        feature = ConditioningFeatures.from_dict(inputs["features"])
        space = ProposalSpace.from_dict(inputs["space"])
        super().__init__((feature,), space, root, config, protocol, digest, authenticate)
        self.context = AssistanceContext.from_dict(inputs["source"]["context"])
        self.scopes = tuple(PreferenceScope.from_dict(s) for s in inputs["source"]["scopes"])
        self.input_digest = input_digest(inputs, max_bytes=MAX_PREFERENCE_BYTES)
        self.sampling_mode = inputs["samples"][0]["mode"]
        self.exploration_fraction = inputs["samples"][0]["exploration_fraction"]
        self.groups: list[dict[str, Any]] = []

    def scalarization_weights(
        self, sources: tuple[Trajectory, ...], step: int
    ) -> tuple[tuple[float, ...], ...]:
        group_id = f"party-proposals:{step}:{len(self.attempts)}"
        samples = []
        for index, (belief, scope) in enumerate(zip(self.context.beliefs, self.scopes)):
            sample = sample_preference_weights(
                belief,
                scope,
                group_id=group_id,
                mode=self.sampling_mode,
                draws=self.cfg.scalarization_samples,
                seed=self.cfg.seed + step + index,
                as_of=self.context.states.as_of,
                exploration_fraction=self.exploration_fraction,
                authenticate=self.authenticate,
                enabled=True,
            )
            assert sample is not None
            samples.append(sample)
        weights = tuple(weight for sample in samples for weight in sample.weights)
        group = {
            "group_id": group_id,
            "step": step,
            "set_count": len(sources),
            "source_digest": self.input_digest,
            "samples": [sample.to_dict() for sample in samples],
            "weights": [list(weight) for weight in weights],
        }
        if not authenticated(
            {"purpose": "party_proposal_group", **group},
            self.authenticate,
            max_bytes=MAX_PREFERENCE_BYTES,
        ):
            raise ValueError("independent party group authentication required")
        self.groups.append(group)
        return weights

    def policy_initialized(self, backend: TorchPolicyBackend) -> None:
        assert self.active_report is not None
        assert isinstance(backend.tokenizer, _ProposalTokenizer)
        self.active_report["before"] = self.evaluate(backend, backend.tokenizer.source.prompts[0])

    def train_teacher(
        self, prompt: str, *, score_future: bool = True
    ) -> tuple[dict[str, Any], HindsightTrainingManifest | None]:
        with self.execution("teacher") as report:
            _, manifest = self._train_teacher(prompt, report, score_future=score_future)
            report["phase"] = "after_evaluation"
            report["after"] = self.evaluate(self.backends["teacher"], prompt)
            return report, manifest

    def evaluate(self, backend: TorchPolicyBackend, prompt: str) -> list[dict[str, Any]]:
        rows = super().evaluate(backend, prompt)
        for row in rows:
            options = tuple(
                self.task.option_ids[t % len(self.task.option_ids)] for t in row["token_ids"]
            )
            row["options"] = options
            row["selected_option"] = None
            row["stakeholders"] = []
            for belief in self.context.beliefs:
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
                best_generated = max(utilities[option] for option in options)
                best_feasible = max(utilities.values())
                row["stakeholders"].append(
                    {
                        "stakeholder": belief.stakeholder,
                        "belief_digest": input_digest(
                            belief.to_dict(), max_bytes=MAX_PREFERENCE_BYTES
                        ),
                        "expected_weights": weights,
                        "best_generated_expected_utility": best_generated,
                        "best_feasible_expected_utility": best_feasible,
                        "generation_regret": best_feasible - best_generated,
                        "selection_regret": None,
                        "denominator": 1,
                        "missing": 0,
                        "utility_scope": "constructed_posterior_expected_preference",
                    }
                )
        return rows


def run_native_party(
    root: Path,
    config: HindsightReferenceConfig,
    protocol: dict[str, Any],
    digest: str,
    authenticate: Authenticator,
) -> dict[str, Any]:
    experiment = _PartyExperiment(root, config, protocol, digest, authenticate)
    report: dict[str, Any] = {
        "schema_version": "native-party-proposals-v1",
        "training_eligibility": "DEVELOPMENT",
        "family": "generalized_mindfulness_assistance_game",
        "optimizer_input": False,
        "authority_granted": False,
        "configuration_digest": digest,
        "seed": config.seed,
        "evaluator_id": "finite-proposal-evaluator",
        "status": "running",
        "teacher": None,
        "students": [],
        "groups": experiment.groups,
        "safety_control": "independently_restricted_codebook",
        "codebook": protocol["inputs"]["space"],
        "excluded_options": protocol["inputs"]["excluded_options"],
        "stakeholder_ids": [belief.stakeholder for belief in experiment.context.beliefs],
        "learned_constitutional_compliance": None,
        "cooperative_joint_utility": None,
        "communication_optimizer_steps": 0,
        "limitations": [
            "Tiny CPU menu proposal competence in one public context, not validated alignment.",
            "Only independently eligible menus can be decoded; eligibility is not learned safety.",
            "Equal discovery sample counts are not a welfare aggregation or voting policy.",
            "Two constructed competence coordinates do not measure observed stakeholder welfare.",
            "No realized private preference, future event or feedback seed reaches the model.",
            "Generated proposals do not authorize selection, consent or execution.",
            "Communication learning is unavailable under exclusive verified-set competence credit.",
            "VPO-only and OPHD share the teacher cost and replay; no student training rollouts.",
            "Uniform diagnostic front weights are separate from the retained training matrix.",
            "GPU, mixed precision, distributed and production checkpoints are unvalidated.",
        ],
    }
    result = _execute_native_reference(experiment, report)
    try:
        accepted = authenticated(
            {"purpose": "party_proposal_result", "report": result},
            authenticate,
            max_bytes=16_777_216,
        )
    except KeyboardInterrupt as error:
        report["status"] = "interrupted"
        report["error"] = f"{type(error).__name__}: {error}"
        (root / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        raise
    if not accepted:
        report["status"] = "failed"
        report["error"] = "independent party result authentication required"
        (root / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        raise ValueError(report["error"])
    return result

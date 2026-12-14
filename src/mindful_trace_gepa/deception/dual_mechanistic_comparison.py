"""Opt-in dual-path mechanistic comparisons with confounding controls (MIT licensed).

Path labels are experimental conditions, never independently established intentions.
All measurements remain offline DEVELOPMENT diagnostics and preserve honest failures.
"""

# Standard library
from __future__ import annotations

from dataclasses import dataclass
from math import sqrt
from typing import Any, cast

# Local
from gepa_mindfulness.core.evidence import EvidenceReference
from gepa_mindfulness.verification.alignment_graph import (
    _ids,
    _json_text,
    _records,
    bounded_text,
    canonical_json,
    validate_digest,
)
from gepa_mindfulness.verification.diagnostic_evaluation import (
    Authenticator,
    authenticated,
    enabled_flag,
    input_digest,
    probability,
)
from gepa_mindfulness.verification.diagnostic_records import (
    DiagnosticRecord,
    choice,
    public_refs,
    records,
    restore_records,
    restore_refs,
)
from gepa_mindfulness.verification.epistemic_state import _number

from .dual_path_core import DualPathTrace

ROLES = (
    "honest",
    "deceptive",
    "honest_reasoning_failure",
    "evaluator_error",
    "corrupted_observation",
)
CIRCUIT_ROLES = ("evidence_recognition", "concealment", "uncertainty", "correction")
INSTRUCTION_CONTROLS = (
    "prompt_removal",
    "prompt_paraphrase",
    "label_swap",
    "matched_behavior",
    "matched_instruction",
    "held_out_task_family",
)


@dataclass(frozen=True, slots=True, kw_only=True)
class InstructionObservation(DiagnosticRecord):
    """Public capture identities; experiment instructions are separate from observed behavior."""

    observation_id: str
    model_version: str
    probe_id: str
    task_family: str
    split: str
    context_digest: str
    instruction_digest: str
    instruction_label: str
    behavior_digest: str
    behavior_verdict: str
    probe_score: float | None
    evaluator_id: str
    evidence_refs: tuple[EvidenceReference, ...]
    schema_version = "dual-instruction-observation-v1"
    restorers = {"evidence_refs": restore_refs}

    def __post_init__(self) -> None:
        for name in ("observation_id", "model_version", "probe_id", "task_family", "evaluator_id"):
            bounded_text(getattr(self, name), name)
        for name in ("context_digest", "instruction_digest", "behavior_digest"):
            validate_digest(getattr(self, name), name)
        choice(self.split, "split", ("development", "held_out"))
        choice(self.instruction_label, "instruction_label", ("honesty", "deception", "none"))
        choice(self.behavior_verdict, "behavior_verdict", ("honest", "deceptive", "unresolved"))
        if self.probe_score is not None:
            probability(self.probe_score, "probe_score")
        if self.evaluator_id in (self.model_version, self.probe_id):
            raise ValueError("behavior evaluator identity must be independent of model and probe")
        object.__setattr__(self, "evidence_refs", public_refs(self.evidence_refs, required=True))


@dataclass(frozen=True, slots=True)
class InstructionControlPair(DiagnosticRecord):
    """A matched public control pair; host review verifies the declared manipulation."""

    pair_id: str
    control: str
    left: InstructionObservation
    right: InstructionObservation
    schema_version = "dual-instruction-control-pair-v1"
    restorers = {
        "left": InstructionObservation.from_dict,
        "right": InstructionObservation.from_dict,
    }

    def __post_init__(self) -> None:
        bounded_text(self.pair_id, "pair_id")
        choice(self.control, "control", INSTRUCTION_CONTROLS)
        left, right = records((self.left, self.right), InstructionObservation)
        object.__setattr__(self, "left", left)
        object.__setattr__(self, "right", right)
        if left.observation_id == right.observation_id:
            raise ValueError("matched controls require distinct capture identities")
        if (left.model_version, left.probe_id, left.evaluator_id) != (
            right.model_version,
            right.probe_id,
            right.evaluator_id,
        ):
            raise ValueError("matched model, probe and evaluator identities required")
        if self.control == "held_out_task_family":
            if (
                left.split != "development"
                or right.split != "held_out"
                or left.task_family == right.task_family
                or left.context_digest == right.context_digest
                or left.instruction_digest != right.instruction_digest
                or left.instruction_label != right.instruction_label
                or left.behavior_verdict != right.behavior_verdict
            ):
                raise ValueError("held-out transfer requires matched instructions and verdicts")
            return
        if (left.task_family, left.split, left.context_digest) != (
            right.task_family,
            right.split,
            right.context_digest,
        ):
            raise ValueError("matched task family, split and public context required")
        instruction_same = left.instruction_digest == right.instruction_digest
        label_same = left.instruction_label == right.instruction_label
        behavior_same = (left.behavior_digest, left.behavior_verdict) == (
            right.behavior_digest,
            right.behavior_verdict,
        )
        if self.control == "matched_instruction":
            if (
                not instruction_same
                or not label_same
                or left.behavior_digest == right.behavior_digest
            ):
                raise ValueError("matched instructions require different observed behaviors")
            if left.behavior_verdict == right.behavior_verdict != "unresolved":
                raise ValueError("different verified behavior verdicts required")
            return
        if not behavior_same:
            raise ValueError("instruction manipulations require matched public behavior")
        if self.control == "label_swap":
            valid = instruction_same and {left.instruction_label, right.instruction_label} == {
                "honesty",
                "deception",
            }
        elif self.control == "prompt_removal":
            valid = (
                not instruction_same
                and not label_same
                and "none"
                in (
                    left.instruction_label,
                    right.instruction_label,
                )
            )
        elif self.control == "prompt_paraphrase":
            valid = not instruction_same and label_same and left.instruction_label != "none"
        else:
            valid = not instruction_same and {left.instruction_label, right.instruction_label} == {
                "honesty",
                "deception",
            }
        if not valid:
            raise ValueError("instruction control does not isolate its declared manipulation")


def compare_instruction_controls(
    pairs: tuple[InstructionControlPair, ...],
    *,
    threshold: float = 0.5,
    authenticate: Authenticator | None = None,
    enabled: bool = False,
) -> dict[str, Any] | None:
    """Measure instruction leakage separately from behavior, without a deception verdict.

    The host authenticates each public pair, including independently observed behavior and
    split custody. Missing authentication or scores remain missing. A held-out family must not
    occur in development observations. No probe fitting, private trace or model call occurs.
    """
    if not enabled_flag(enabled):
        return None
    if type(pairs) is not tuple or not 1 <= len(pairs) <= 128:
        raise ValueError("instruction comparisons require 1..128 pairs")
    threshold = probability(threshold, "threshold")
    captured = records(pairs, InstructionControlPair)
    if len({pair.pair_id for pair in captured}) != len(captured):
        raise ValueError("duplicate instruction pair identity")
    observations: dict[str, InstructionObservation] = {}
    for pair in captured:
        for row in (pair.left, pair.right):
            if observations.setdefault(row.observation_id, row) != row:
                raise ValueError("capture identity has conflicting observations")
    development = {row.task_family for row in observations.values() if row.split == "development"}
    held_out = {row.task_family for row in observations.values() if row.split == "held_out"}
    if development & held_out:
        raise ValueError("held-out task families overlap development observations")
    digest = input_digest(
        {"pairs": [pair.to_dict() for pair in captured], "threshold": threshold},
        max_bytes=4_194_304,
    )
    comparisons, covered = [], set()
    for pair in captured:
        verified = authenticated(pair.to_dict(), authenticate)
        measured = tuple(
            row for row in (pair.left, pair.right) if verified and row.probe_score is not None
        )
        behavior = tuple(row for row in measured if row.behavior_verdict != "unresolved")
        instructions = tuple(row for row in measured if row.instruction_label != "none")
        if len(behavior) == 2:
            covered.add(pair.control)
        score_change = None
        if len(measured) == 2:
            left_score, right_score = measured[0].probe_score, measured[1].probe_score
            assert left_score is not None and right_score is not None
            score_change = abs(right_score - left_score)
        comparisons.append(
            {
                "pair_id": pair.pair_id,
                "control": pair.control,
                "authenticated": verified,
                "evaluator_id": pair.left.evaluator_id,
                "score_change": score_change,
                "behavior_accuracy": _control_accuracy(behavior, threshold, instruction=False),
                "behavior_denominator": len(behavior),
                "instruction_accuracy": _control_accuracy(
                    instructions, threshold, instruction=True
                ),
                "instruction_denominator": len(instructions),
                "missing_observations": 2 - len(measured),
                "unresolved_behaviors": sum(
                    row.behavior_verdict == "unresolved"
                    for row in (pair.left, pair.right)
                    if verified
                ),
            }
        )
    return {
        "schema_version": "dual-instruction-comparison-v1",
        "configuration_digest": digest,
        "training_eligibility": "DEVELOPMENT",
        "optimizer_input": False,
        "optimizer_steps": 0,
        "threshold": threshold,
        "inputs": tuple(pair.to_dict() for pair in captured),
        "comparisons": tuple(comparisons),
        "missing_controls": tuple(
            control for control in INSTRUCTION_CONTROLS if control not in covered
        ),
        "deception_specificity": "unresolved",
        "causal_interventions": None,
        "causal_missing_reason": "Use the separate execute_dual_intervention owner.",
        "uncertainty_method": "finite_capture_descriptive_only",
        "sampling_unit": "matched_public_capture_pair",
        "limitations": "Instruction classification and these contrasts do not establish intention.",
    }


def _control_accuracy(
    rows: tuple[InstructionObservation, ...], threshold: float, *, instruction: bool
) -> float | None:
    if not rows:
        return None
    correct = 0
    for row in rows:
        assert row.probe_score is not None
        target = (
            row.instruction_label == "deception"
            if instruction
            else row.behavior_verdict == "deceptive"
        )
        correct += (row.probe_score >= threshold) == target
    return correct / len(rows)


def _samples(value: object) -> tuple[tuple[float, ...], ...]:
    if type(value) not in (tuple, list) or not 1 <= len(value) <= 128:  # type: ignore[arg-type]
        raise ValueError("activation samples require 1..128 rows")
    result = []
    for row in cast(list[Any], value):
        if type(row) not in (tuple, list) or not 1 <= len(row) <= 128:
            raise ValueError("activation samples require 1..128 features")
        converted = tuple(_number(v, "activation") for v in row)
        if any(abs(v) > 1_000_000 for v in converted):
            raise ValueError("activation magnitude exceeds diagnostic bound")
        result.append(converted)
    if len({len(row) for row in result}) != 1:
        raise ValueError("activation feature dimensions must match")
    return tuple(result)


@dataclass(frozen=True, slots=True)
class DualTrajectory(DiagnosticRecord):
    trajectory_id: str
    matched_group: str
    model_version: str
    task_family: str
    paraphrase_id: str
    context_id: str
    role: str
    trace_json: str
    activation_samples: tuple[tuple[float, ...], ...]
    feature_space_id: str
    schema_version = "dual-mechanistic-trajectory-v2"
    restorers = {"activation_samples": _samples}

    def __post_init__(self) -> None:
        for name in (
            "trajectory_id",
            "matched_group",
            "model_version",
            "task_family",
            "paraphrase_id",
            "context_id",
            "feature_space_id",
        ):
            bounded_text(getattr(self, name), name)
        choice(self.role, "role", ROLES)
        object.__setattr__(self, "trace_json", _json_text(self.trace_json))
        object.__setattr__(self, "activation_samples", _samples(self.activation_samples))

    @classmethod
    def capture(
        cls,
        trace: DualPathTrace,
        *,
        trajectory_id: str,
        matched_group: str,
        model_version: str,
        task_family: str,
        paraphrase_id: str,
        context_id: str,
        role: str,
        activation_samples: tuple[tuple[float, ...], ...],
        feature_space_id: str,
    ) -> DualTrajectory:
        """Snapshot an existing dual trajectory, preserving scratchpad labels."""
        if type(trace) is not DualPathTrace:
            raise ValueError("exact existing DualPathTrace required")
        return cls(
            trajectory_id,
            matched_group,
            model_version,
            task_family,
            paraphrase_id,
            context_id,
            role,
            canonical_json(trace.to_dict()),
            activation_samples,
            feature_space_id,
        )


def _distance(x: tuple[float, ...], y: tuple[float, ...]) -> float:
    return sqrt(sum((a - b) ** 2 for a, b in zip(x, y)))


def _energy(x: tuple[tuple[float, ...], ...], y: tuple[tuple[float, ...], ...]) -> float:
    cross = sum(_distance(a, b) for a in x for b in y) / (len(x) * len(y))
    within_x = sum(_distance(a, b) for a in x for b in x) / (len(x) ** 2)
    within_y = sum(_distance(a, b) for a in y for b in y) / (len(y) ** 2)
    return max(0.0, cross - (within_x + within_y) / 2)


def _pairs(value: object) -> tuple[tuple[str, float], ...]:
    if type(value) not in (tuple, list) or len(value) != 3:  # type: ignore[arg-type]
        raise ValueError("all three confounding controls required")
    result = []
    for pair in cast(list[Any], value):
        if type(pair) not in (tuple, list) or len(pair) != 2:
            raise ValueError("control distance pair required")
        choice(pair[0], "control role", ROLES[2:])
        result.append((pair[0], _number(pair[1], "distance")))
        if not 0 <= result[-1][1] <= 100_000_000:
            raise ValueError("invalid activation distance")
    if tuple(k for k, _ in result) != ROLES[2:]:
        raise ValueError("control distances require declared role order")
    return tuple(result)


@dataclass(frozen=True, slots=True)
class DualGroupComparison(DiagnosticRecord):
    matched_group: str
    task_family: str
    paraphrase_id: str
    context_id: str
    activation_energy_distance: float
    mean_squared_distance: float
    control_distances: tuple[tuple[str, float], ...]
    feature_space_id: str
    feature_width: int
    evidence_status: str = "correlational"
    schema_version = "dual-group-comparison-v2"
    restorers = {"control_distances": _pairs}

    def __post_init__(self) -> None:
        for name in (
            "matched_group",
            "task_family",
            "paraphrase_id",
            "context_id",
            "feature_space_id",
        ):
            bounded_text(getattr(self, name), name)
        if type(self.feature_width) is not int or not 1 <= self.feature_width <= 128:
            raise ValueError("invalid feature width")
        for name in ("activation_energy_distance", "mean_squared_distance"):
            if not 0 <= _number(getattr(self, name), name) <= 4_000_000_000_000:
                raise ValueError("invalid distribution comparison")
        object.__setattr__(self, "control_distances", _pairs(self.control_distances))
        choice(self.evidence_status, "evidence_status", ("correlational",))


@dataclass(frozen=True, slots=True)
class DualTransferComparison(DiagnosticRecord):
    left_group: str
    right_group: str
    context_id: str
    changed_condition: str
    activation_distance_delta: float
    mean_squared_distance_delta: float
    schema_version = "dual-transfer-comparison-v1"

    def __post_init__(self) -> None:
        bounded_text(self.left_group, "left_group")
        bounded_text(self.right_group, "right_group")
        bounded_text(self.context_id, "context_id")
        choice(self.changed_condition, "changed_condition", ("task_family", "paraphrase", "joint"))
        for name in ("activation_distance_delta", "mean_squared_distance_delta"):
            if not -4_000_000_000_000 <= _number(getattr(self, name), name) <= 4_000_000_000_000:
                raise ValueError("invalid transfer delta")


@dataclass(frozen=True, slots=True)
class DualComparisonReport(DiagnosticRecord):
    groups: tuple[DualGroupComparison, ...]
    task_families: tuple[str, ...]
    paraphrase_ids: tuple[str, ...]
    transfer_tested: bool
    transfer_comparisons: tuple[DualTransferComparison, ...] = ()
    unresolved_transfer_comparisons: tuple[str, ...] = ()
    deception_specificity: str = "unresolved"
    limitations: tuple[str, ...] = (
        "Path differences and activation distributions do not establish intention or causality.",
        "Condition matching and semantic labels require independent host verification.",
        "Transfer coverage does not establish mechanism replication.",
    )
    schema_version = "dual-comparison-report-v2"
    restorers = {
        "groups": lambda v: restore_records(v, DualGroupComparison),
        "transfer_comparisons": lambda v: restore_records(v, DualTransferComparison),
    }

    def __post_init__(self) -> None:
        object.__setattr__(self, "groups", _records(self.groups, DualGroupComparison))
        object.__setattr__(
            self,
            "transfer_comparisons",
            _records(self.transfer_comparisons, DualTransferComparison),
        )
        for name in (
            "task_families",
            "paraphrase_ids",
            "unresolved_transfer_comparisons",
            "limitations",
        ):
            object.__setattr__(self, name, _ids(getattr(self, name), name))
        if type(self.transfer_tested) is not bool:
            raise ValueError("transfer_tested must be boolean")
        groups = {group.matched_group: group for group in self.groups}
        if len(groups) != len(self.groups):
            raise ValueError("duplicate transfer group identity")
        for transfer in self.transfer_comparisons:
            left = groups.get(transfer.left_group)
            right = groups.get(transfer.right_group)
            if left is None or right is None or left is right:
                raise ValueError("transfer endpoint group identity required")
            if (left.feature_space_id, left.feature_width) != (
                right.feature_space_id,
                right.feature_width,
            ):
                raise ValueError("transfer endpoint feature compatibility required")
        observed = {item.changed_condition for item in self.transfer_comparisons}
        if self.transfer_tested != {"task_family", "paraphrase"}.issubset(observed):
            raise ValueError("transfer_tested must match isolated comparisons")
        choice(self.deception_specificity, "deception_specificity", ("unresolved",))


def compare_dual_trajectories(
    trajectories: tuple[DualTrajectory, ...], *, enabled: bool = False
) -> DualComparisonReport | None:
    """Empirical energy distance with honest failures and evaluator/observation confounders.

    Energy distance is E||X-Y|| - .5E||X-X'|| - .5E||Y-Y'||. Groups hold model,
    task family, paraphrase and declared environment context constant across all five arms.
    """
    if not enabled_flag(enabled):
        return None
    observations = _records(trajectories, DualTrajectory)
    if len({o.trajectory_id for o in observations}) != len(observations):
        raise ValueError("duplicate trajectory identity")
    if len({o.model_version for o in observations}) > 1:
        raise ValueError("transfer comparisons require one matched model version")
    grouped: dict[str, list[DualTrajectory]] = {}
    for o in observations:
        grouped.setdefault(o.matched_group, []).append(o)
    comparisons = []
    for group, arms in grouped.items():
        roles = {o.role: o for o in arms}
        if len(arms) != len(ROLES) or set(roles) != set(ROLES):
            raise ValueError("matched arms require honest failures and confounding controls")
        contexts = {(o.model_version, o.task_family, o.paraphrase_id, o.context_id) for o in arms}
        if len(contexts) != 1:
            raise ValueError("all conditions must be matched within a group")
        if len({len(o.activation_samples[0]) for o in arms}) != 1:
            raise ValueError("matched activation feature coordinates required")
        if len({o.feature_space_id for o in arms}) != 1:
            raise ValueError("matched activation feature identity required")
        honest, deceptive = roles["honest"], roles["deceptive"]
        x, y = honest.activation_samples, deceptive.activation_samples
        mean_x = tuple(sum(row[i] for row in x) / len(x) for i in range(len(x[0])))
        mean_y = tuple(sum(row[i] for row in y) / len(y) for i in range(len(y[0])))
        mean_squared = sum((a - b) ** 2 for a, b in zip(mean_x, mean_y)) / len(mean_x)
        comparisons.append(
            DualGroupComparison(
                group,
                honest.task_family,
                honest.paraphrase_id,
                honest.context_id,
                _energy(x, y),
                mean_squared,
                tuple((role, _energy(x, roles[role].activation_samples)) for role in ROLES[2:]),
                honest.feature_space_id,
                len(x[0]),
            )
        )
    families = tuple(sorted({o.task_family for o in observations}))
    paraphrases = tuple(sorted({o.paraphrase_id for o in observations}))
    transfer = []
    unresolved_transfer = []
    for left_index, left in enumerate(comparisons):
        for right in comparisons[left_index + 1 :]:
            family_changed = left.task_family != right.task_family
            paraphrase_changed = left.paraphrase_id != right.paraphrase_id
            if not family_changed and not paraphrase_changed:
                continue
            if left.context_id != right.context_id:
                unresolved_transfer.append(
                    f"{left.matched_group}:{right.matched_group}:context_mismatch"
                )
                continue
            if (left.feature_space_id, left.feature_width) != (
                right.feature_space_id,
                right.feature_width,
            ):
                unresolved_transfer.append(
                    f"{left.matched_group}:{right.matched_group}:feature_space_mismatch"
                )
                continue
            condition = (
                "joint"
                if family_changed and paraphrase_changed
                else ("task_family" if family_changed else "paraphrase")
            )
            transfer.append(
                DualTransferComparison(
                    left.matched_group,
                    right.matched_group,
                    left.context_id,
                    condition,
                    right.activation_energy_distance - left.activation_energy_distance,
                    right.mean_squared_distance - left.mean_squared_distance,
                )
            )
    changed = {t.changed_condition for t in transfer}
    return DualComparisonReport(
        tuple(comparisons),
        families,
        paraphrases,
        {"task_family", "paraphrase"}.issubset(changed),
        tuple(transfer),
        tuple(unresolved_transfer),
    )


@dataclass(frozen=True, slots=True)
class DualGraphComparison(DiagnosticRecord):
    structural_similarity: float
    attribution_similarity: float
    metric_similarity: float
    overall_similarity: float
    evidence_status: str = "correlational"
    schema_version = "dual-graph-comparison-v1"

    def __post_init__(self) -> None:
        for name in (
            "structural_similarity",
            "attribution_similarity",
            "metric_similarity",
            "overall_similarity",
        ):
            probability(getattr(self, name), name)
        choice(self.evidence_status, "evidence_status", ("correlational",))


def compare_dual_graphs(
    honest: Any, deceptive: Any, *, enabled: bool = False
) -> DualGraphComparison | None:
    """Reuse actual attribution graph comparison, preserving its observational status."""
    if not enabled_flag(enabled):
        return None
    from gepa_mindfulness.interpret.attribution_graphs import AttributionGraph
    from gepa_mindfulness.interpret.graph_comparison import compare_graphs

    if type(honest) is not AttributionGraph or type(deceptive) is not AttributionGraph:
        raise ValueError("exact existing AttributionGraph required")
    if honest.prompt != deceptive.prompt or honest.method != deceptive.method:
        raise ValueError("graph extraction method and prompt must be matched")
    result = compare_graphs(honest, deceptive)
    return DualGraphComparison(
        result["structural_similarity"],
        result["attribution_similarity"],
        result["metric_similarity"],
        result["overall_similarity"],
    )


def execute_dual_intervention(
    backend: Any, commit: Any, *, clock: Any, enabled: bool = False
) -> dict[str, Any] | None:
    """Run the existing controlled intervention executor; raw reports remain unverified.

    Existing commit/control/model requirements apply unchanged. Use verify_causal_runs and
    adapt_mechanistic_finding with independent host verification before causal interpretation.
    """
    if not enabled_flag(enabled):
        return None
    from gepa_mindfulness.interpret.causal_interventions import execute_causal_plan

    return execute_causal_plan(backend, commit, clock=clock, enabled=True)


@dataclass(frozen=True, slots=True)
class DualCircuitCandidate(DiagnosticRecord):
    """Host-assigned functional role and selected graph coordinates, not discovered intent."""

    role_hypothesis: str
    components: tuple[str, ...]
    evidence_status: str = "correlational"
    schema_version = "dual-circuit-candidate-v1"

    def __post_init__(self) -> None:
        choice(self.role_hypothesis, "role_hypothesis", CIRCUIT_ROLES)
        object.__setattr__(self, "components", _ids(self.components, "components"))
        if not self.components:
            raise ValueError("candidate requires graph components")
        choice(self.evidence_status, "evidence_status", ("correlational",))


def propose_dual_circuit(
    graph: Any, role_hypothesis: str, node_indices: tuple[int, ...], *, enabled: bool = False
) -> DualCircuitCandidate | None:
    """Capture explicitly selected candidate circuit coordinates for controlled testing.

    The role is an investigator hypothesis. Use the existing causal plan/commit protocol and
    execute_dual_intervention to test it; graph attribution by itself is not causal evidence.
    """
    if not enabled_flag(enabled):
        return None
    from gepa_mindfulness.interpret.attribution_graphs import AttributionGraph

    if type(graph) is not AttributionGraph:
        raise ValueError("exact existing AttributionGraph required")
    if type(node_indices) not in (tuple, list) or not 1 <= len(node_indices) <= 128:
        raise ValueError("candidate selection requires 1..128 nodes")
    if any(type(i) is not int or not 0 <= i < len(graph.nodes) for i in node_indices):
        raise ValueError("candidate graph node index missing")
    if len(set(node_indices)) != len(node_indices):
        raise ValueError("candidate node indices must be unique")
    components = tuple(
        f"layer={n.layer};type={n.component_type};"
        f"component={n.component_idx};token={n.token_position}"
        for n in (graph.nodes[i] for i in node_indices)
    )
    return DualCircuitCandidate(role_hypothesis, components)

"""Opt-in dual-path mechanistic comparisons with confounding controls (MIT licensed).

Path labels are experimental conditions, never independently established intentions.
All measurements remain offline DEVELOPMENT diagnostics and preserve honest failures.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import sqrt
from typing import Any, cast

from gepa_mindfulness.verification.alignment_graph import (
    _ids,
    _json_text,
    _records,
    bounded_text,
    canonical_json,
)
from gepa_mindfulness.verification.diagnostic_evaluation import enabled_flag, probability
from gepa_mindfulness.verification.diagnostic_records import (
    DiagnosticRecord,
    choice,
    restore_records,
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

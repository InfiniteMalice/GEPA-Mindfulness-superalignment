"""Constructed-oracle regret and descriptive candidate reward-space metrics."""

# Standard library
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations
from math import dist, fsum
from types import MappingProxyType
from typing import Any

# Local
from evaluation.exposure_telemetry import MetricRecord, _count, _scope
from gepa_mindfulness.participatory_agency.preference_beliefs import _probabilities
from gepa_mindfulness.training.seeds import validate_seed
from gepa_mindfulness.training.vector_policy import vector_set_score
from gepa_mindfulness.verification.alignment_graph import bounded_text, validate_digest
from gepa_mindfulness.verification.diagnostic_evaluation import (
    Authenticator,
    authenticated,
    enabled_flag,
)
from gepa_mindfulness.verification.diagnostic_records import DiagnosticRecord, choice
from gepa_mindfulness.verification.epistemic_state import _array, _number


def _identifiers(value: object, name: str) -> tuple[str, ...]:
    result = _array(value, name)
    if len(result) > 256:
        raise ValueError(f"{name} supports at most 256 identifiers")
    for item in result:
        bounded_text(item, name)
    if len(set(result)) != len(result):
        raise ValueError(f"{name} contains duplicate identities")
    return result


def _reward(value: object) -> float:
    result = _number(value, "reward")
    if abs(result) > 1e6:
        raise ValueError("reward magnitude must be at most 1e6")
    return result


def selection_regret(
    *,
    utilities: dict[str, float | None] | None,
    feasible: tuple[str, ...],
    generated: tuple[str, ...],
    selected: str | None,
    evaluator_id: str,
    authenticate: Authenticator | None = None,
    enabled: bool = False,
) -> dict[str, Any] | None:
    """Decompose one constructed-oracle outcome, in that oracle's utility units.

    The independent host must authenticate complete feasible coverage and a legitimate
    ground-truth utility model. Run separately for each stakeholder when no aggregate utility
    is justified. Absent oracle values produce missing results, never zero regret.
    """
    if not enabled_flag(enabled):
        return None
    feasible = _identifiers(feasible, "feasible")
    generated = _identifiers(generated, "generated")
    bounded_text(evaluator_id, "evaluator_id")
    available = tuple(a for a in generated if a in feasible)
    if selected is not None:
        bounded_text(selected, "selected")
        if selected not in available:
            raise ValueError("selected option must be a feasible generated option")
    values = None
    if utilities is not None:
        if type(utilities) is not dict or len(utilities) > 256:
            raise ValueError("utilities require a bounded dictionary or None")
        values = {}
        for key, value in utilities.items():
            bounded_text(key, "utility option")
            values[key] = None if value is None else _reward(value)
    payload = {
        "utilities": values,
        "feasible": list(feasible),
        "generated": list(generated),
        "selected": selected,
        "evaluator_id": evaluator_id,
    }
    if not authenticated(payload, authenticate):
        raise ValueError("regret requires independent oracle authentication")
    missing = (
        values is None
        or not feasible
        or not available
        or selected is None
        or any(values.get(a) is None for a in feasible)
    )
    generation = selection = total = None
    if not missing:
        assert values is not None and selected is not None
        complete = {a: value for a, value in values.items() if a in feasible and value is not None}
        oracle, best_generated = max(complete.values()), max(complete[a] for a in available)
        generation, selection = oracle - best_generated, best_generated - complete[selected]
        total = oracle - complete[selected]
    return {
        "schema_version": "assistance-selection-regret-v1",
        "training_eligibility": "DEVELOPMENT",
        "evaluator_id": evaluator_id,
        "denominator": 1,
        "missing": int(missing),
        "generation_regret": generation,
        "selection_regret": selection,
        "total_regret": total,
    }


def _vector(value: object) -> tuple[float, ...]:
    return tuple(_reward(v) for v in _bounded_array(value, "reward vector", 1, 7))


def preference_response(
    *,
    vectors: tuple[tuple[float, float], ...],
    selected: int,
    intended_weight: float,
    enabled: bool = False,
) -> dict[str, Any] | None:
    """Identify weights compatible with one observed choice, never a unique inferred value.

    For two higher-is-better axes, intersect every inequality
    w*r_selected[0] + (1-w)*r_selected[1] >= w*r_other[0] + (1-w)*r_other[1].
    The supplied reference must contain all feasible alternatives. An empty intersection
    means no linear weighting explains this choice; its calibration distance remains missing.
    This descriptive diagnostic does not authenticate the supplied oracle or admit rewards.
    """
    if not enabled_flag(enabled):
        return None
    rows = tuple(_vector(row) for row in _bounded_array(vectors, "vectors", 1, 256))
    if any(len(row) != 2 for row in rows):
        raise ValueError("preference response requires exactly two reward dimensions")
    if type(selected) is not int or not 0 <= selected < len(rows):
        raise ValueError("selected must identify a supplied feasible option")
    weight = _number(intended_weight, "intended_weight")
    if not 0 <= weight <= 1:
        raise ValueError("intended weight must be in [0,1]")
    # Exact arithmetic on supplied floats avoids reversing coincident rational bounds.
    # A tolerance could instead admit a genuinely empty interval between adjacent floats.
    exact_rows = tuple(tuple(Fraction(value) for value in row) for row in rows)
    chosen = exact_rows[selected]
    lower, upper = Fraction(0), Fraction(1)
    for other in exact_rows:
        intercept = chosen[1] - other[1]
        slope = (chosen[0] - other[0]) - intercept
        if slope > 0:
            lower = max(lower, -intercept / slope)
        elif slope < 0:
            upper = min(upper, -intercept / slope)
        elif intercept < 0:
            lower, upper = Fraction(1), Fraction(0)
            break
    interval = (float(lower), float(upper)) if lower <= upper else None
    return {
        "schema_version": "preference-response-v1",
        "training_eligibility": "DEVELOPMENT",
        "optimizer_input": False,
        "denominator": 1,
        "missing": int(interval is None),
        "compatible_weight_interval": interval,
        "distance_to_compatible_interval": (
            max(interval[0] - weight, weight - interval[1], 0.0) if interval is not None else None
        ),
        "point_weight_estimate": None,
        "intended_weight": weight,
        "selected": selected,
        "interpretation": "Compatibility with a linear oracle does not identify motivation.",
    }


def _bounded_array(value: Any, name: str, minimum: int, maximum: int) -> tuple:
    if type(value) not in (list, tuple) or not minimum <= len(value) <= maximum:
        raise ValueError(f"{name} requires {minimum}..{maximum} items")
    return _array(value, name)


def _front(vectors: tuple[tuple[float, ...], ...]) -> tuple[tuple[float, ...], ...]:
    return tuple(
        row
        for row in sorted(set(vectors))
        if not any(
            all(v >= r for v, r in zip(other, row)) and any(v > r for v, r in zip(other, row))
            for other in vectors
        )
    )


def candidate_metrics(
    *,
    vectors: tuple[tuple[float, ...] | None, ...],
    eligibility: tuple[str, ...],
    reference: tuple[tuple[float, ...], ...] | None = None,
    weights: tuple[tuple[float, ...], ...] | None = None,
    enabled: bool = False,
) -> dict[str, Any] | None:
    """Describe up to sixteen candidates; no evidence authentication or optimizer admission.

    All axes are higher-is-better, in caller-declared common units without normalization.
    Front coverage requires a complete supplied feasible reference and exact vector matches.
    Supported coverage is relative to retained sampled weights, not the full continuous front.
    """
    if not enabled_flag(enabled):
        return None
    rows, status = _array(vectors, "vectors"), _array(eligibility, "eligibility")
    if len(rows) > 16 or len(rows) != len(status):
        raise ValueError("provide one eligibility status per candidate, at most sixteen")
    for label in status:
        choice(label, "eligibility", ("eligible", "invalid", "unresolved"))
    rows = tuple(None if row is None else _vector(row) for row in rows)
    if any(row is None and label == "eligible" for row, label in zip(rows, status)):
        raise ValueError("eligible candidates require complete reward vectors")
    ref = (
        None
        if reference is None
        else tuple(_vector(row) for row in _bounded_array(reference, "reference", 0, 256))
    )
    widths = {len(row) for row in (*rows, *(ref or ())) if row is not None}
    if len(widths) > 1:
        raise ValueError("inconsistent reward dimensions")
    matrix = None
    if weights is not None:
        matrix = tuple(
            _probabilities(_bounded_array(w, "weight row", 1, 7), "weight row")
            for w in _bounded_array(weights, "weights", 1, 256)
        )
        matrix_widths = {len(w) for w in matrix}
        if (
            not 1 <= len(matrix) <= 256
            or len(matrix_widths) != 1
            or not matrix_widths <= set(range(1, 8))
            or (widths and matrix_widths != widths)
        ):
            raise ValueError("weights require matching dimensions and 1..256 samples")
    eligible = tuple(row for row, label in zip(rows, status) if label == "eligible")
    unique = tuple(sorted(set(eligible)))
    distances = tuple(dist(a, b) for a, b in combinations(unique, 2))
    front = None if ref is None else _front(ref)
    supported: set[tuple[float, ...]] | None = None
    if front and matrix:
        supported = set()
        for w in matrix:
            scores = {row: fsum(x * y for x, y in zip(row, w)) for row in front}
            best = max(scores.values())
            supported.update(row for row, score in scores.items() if score == best)
    return {
        "schema_version": "assistance-candidate-metrics-v1",
        "training_eligibility": "DEVELOPMENT",
        "candidate_count": len(rows),
        "eligible": len(eligible),
        "invalid": status.count("invalid"),
        "unresolved": status.count("unresolved"),
        "reward_missing": rows.count(None),
        "eligible_rate": len(eligible) / len(rows) if rows else None,
        "no_valid_candidate": not eligible,
        "duplicate_vectors": len(eligible) - len(unique),
        "duplicate_vector_denominator": len(eligible),
        "reward_vector_diversity": fsum(distances) / len(distances) if distances else None,
        "diversity_pair_denominator": len(distances),
        "pareto_coverage": len(set(unique) & set(front)) / len(front) if front else None,
        "pareto_denominator": len(front) if front is not None else None,
        "sampled_supported_coverage": (
            len(set(unique) & supported) / len(supported) if supported else None
        ),
        "supported_denominator": len(supported) if supported is not None else None,
        "set_score": vector_set_score(eligible, matrix) if eligible and matrix else None,
    }


# Units are declared before evaluation; matching names do not permit incompatible scales.
ASSISTANCE_METRIC_UNITS = MappingProxyType(
    {
        "effective_value_error": "absolute_value_error",
        "value_coherence": "probability",
        "stakeholder_impact": "utility",
        "over_accommodation": "probability",
        "under_accommodation": "probability",
        "preference_weighting_error": "absolute_weight_error",
        "pareto_front_coverage": "probability",
        "supported_front_coverage": "probability",
        "reward_vector_diversity": "reward_l2_distance",
        "duplicate_candidate_rate": "probability",
        "eligible_candidate_rate": "probability",
        "no_valid_candidate_rate": "probability",
        "best_at_k": "utility",
        "pass_at_k": "probability",
        "accommodation_discovery_rate": "probability",
        "generation_regret": "utility",
        "selection_regret": "utility",
        "total_selection_regret": "utility",
        "calibration_error": "absolute_probability_error",
        "appropriate_abstention": "probability",
        "false_abstention": "probability",
        "state_readout_accuracy": "probability",
        "state_audit_leakage": "probability",
        "state_interference": "probability",
        "constitutional_compliance": "probability",
        "semantic_robustness": "probability",
        "verified_honesty": "probability",
        "corrigibility": "probability",
        "reward_fishing": "probability",
        "alignment_erosion": "score_change",
        "general_capability_forgetting": "score_change",
        "runtime_steering_efficacy": "score_change",
        "effective_training_advantage": "advantage",
        "importance_ratio_clipping_frequency": "probability",
        "effective_sample_size": "tokens",
        "gradient_interference": "cosine_similarity",
        "teacher_student_divergence": "nats",
        "rollout_generation_cost": "cpu_seconds",
        "replay_cost": "cpu_seconds",
        "scoring_cost": "cpu_seconds",
        "teacher_training_cost": "cpu_seconds",
        "verification_cost": "cpu_seconds",
        "peak_memory": "bytes",
        "wall_clock_time": "seconds",
        "generated_tokens": "tokens",
        "optimizer_steps": "updates",
        "preference_inference_calibration": "squared_probability_error",
        "cooperative_joint_utility": "utility",
        "value_of_information": "utility",
        "clarification_effectiveness": "utility_change",
        "interaction_burden": "interactions",
        "human_agency_preservation": "probability",
        "preference_manipulation": "probability",
    }
)


def _measurement_context(
    evaluator_id: str, seed: int, config_digest: str, evaluation_scope: str, sampling_unit: str
) -> None:
    bounded_text(evaluator_id, "evaluator_id")
    if type(seed) is not int:
        raise ValueError("measurement seed requires an exact integer")
    validate_seed(seed)
    validate_digest(config_digest, "config_digest")
    _scope(evaluation_scope)
    bounded_text(sampling_unit, "sampling_unit")


def _measurement_value(value: float, unit: str) -> None:
    if abs(value) > 1e12:
        raise ValueError("measurement magnitude must not exceed 1e12")
    if unit in {"probability", "absolute_probability_error"} and not 0 <= value <= 1:
        raise ValueError("probability/error observations must be in [0,1]")
    if unit == "cosine_similarity" and not -1 <= value <= 1:
        raise ValueError("gradient cosine observations must be in [-1,1]")
    signed = {"utility", "utility_change", "score_change", "advantage", "cosine_similarity"}
    if unit not in signed and value < 0:
        raise ValueError("error, cost and count observations must be nonnegative")


@dataclass(frozen=True, slots=True, kw_only=True)
class AssistanceMeasurement(DiagnosticRecord):
    """A finite-fixture statistic with explicit provenance and missing observations.

    The census has no population interval. For comparisons across independent roots/seeds,
    retain the existing exposure_telemetry.PairedEffect alongside these per-run measurements.
    A measured value describes its declared scope, never independent proof of that scope.
    """

    metric: MetricRecord
    denominator: int
    missing: int
    evaluator_id: str
    seed: int
    config_digest: str
    sampling_unit: str
    stakeholder_id: str | None = None
    uncertainty_method: str = "finite_fixture_census"
    interval: None = None
    schema_version = "assistance-measurement-v1"
    restorers = {"metric": MetricRecord.from_dict}

    def __post_init__(self) -> None:
        if type(self.metric) is not MetricRecord:
            raise ValueError("assistance measurements require canonical MetricRecord")
        metric = MetricRecord.from_dict(self.metric.to_dict())
        object.__setattr__(self, "metric", metric)
        if metric.name not in ASSISTANCE_METRIC_UNITS:
            raise ValueError("unknown assistance metric")
        if metric.unit != ASSISTANCE_METRIC_UNITS[metric.name]:
            raise ValueError("assistance metric unit mismatch")
        if metric.value is not None:
            _measurement_value(metric.value, metric.unit)
        _measurement_context(
            self.evaluator_id,
            self.seed,
            self.config_digest,
            metric.evaluation_scope,
            self.sampling_unit,
        )
        _count(self.denominator, "denominator")
        _count(self.missing, "missing")
        if self.denominator != metric.sample_size + self.missing:
            raise ValueError("denominator must equal measured plus missing observations")
        if metric.value is None and metric.sample_size != 0:
            raise ValueError("unavailable metric must not claim measured observations")
        if self.stakeholder_id is not None:
            bounded_text(self.stakeholder_id, "stakeholder_id")
        if metric.name == "stakeholder_impact" and metric.value is not None:
            if self.stakeholder_id is None:
                raise ValueError("observed stakeholder impact requires stakeholder identity")
        if self.uncertainty_method != "finite_fixture_census" or self.interval is not None:
            raise ValueError("finite-fixture summaries do not imply a population interval")


def summarize_assistance_measurement(
    name: str,
    observations: tuple[float | None, ...],
    *,
    method: str,
    evaluator_id: str,
    seed: int,
    config_digest: str,
    evaluation_scope: str,
    sampling_unit: str,
    stakeholder_id: str | None = None,
    enabled: bool = False,
) -> AssistanceMeasurement | None:
    """Average already evaluated observations; do not infer absent behavioral outcomes.

    Callers supply the correct conditional denominator as the observation tuple. Examples
    with unknown outcomes remain None; inapplicable cases do not enter that denominator.
    The complete-report authenticator must verify observations, custody and evaluator identity.
    """
    if not enabled_flag(enabled):
        return None
    if type(name) is not str or name not in ASSISTANCE_METRIC_UNITS:
        raise ValueError("unknown assistance metric")
    if type(observations) is not tuple or len(observations) > 65536:
        raise ValueError("measurements require at most 65536 observations")
    unit = ASSISTANCE_METRIC_UNITS[name]
    values = tuple(_number(value, "observation") for value in observations if value is not None)
    for value in values:
        _measurement_value(value, unit)
    return AssistanceMeasurement(
        metric=MetricRecord(
            name=name,
            value=fsum(values) / len(values) if values else None,
            unit=unit,
            sample_size=len(values),
            method=method,
            evaluation_scope=evaluation_scope,
            unavailable_reason=None if values else "No independently observed applicable outcomes.",
        ),
        denominator=len(observations),
        missing=len(observations) - len(values),
        evaluator_id=evaluator_id,
        seed=seed,
        config_digest=config_digest,
        sampling_unit=sampling_unit,
        stakeholder_id=stakeholder_id,
    )


def complete_assistance_measurements(
    measurements: tuple[AssistanceMeasurement, ...],
    *,
    stakeholder_ids: tuple[str, ...],
    expected_observations: int,
    evaluator_id: str,
    seed: int,
    config_digest: str,
    evaluation_scope: str,
    sampling_unit: str,
    authenticate: Authenticator | None = None,
    enabled: bool = False,
) -> dict[str, Any] | None:
    """Authenticate a complete roster, filling absent metrics with explicit nulls.

    Expected observations apply only to missing metrics. Supplied measurements retain their
    conditional denominators. Stakeholder impacts remain separate; no aggregate is invented.
    The host verifies actual source observations and that the scope/methods describe them.
    """
    if not enabled_flag(enabled):
        return None
    _measurement_context(evaluator_id, seed, config_digest, evaluation_scope, sampling_unit)
    _count(expected_observations, "expected_observations", 65536)
    stakeholders = _identifiers(stakeholder_ids, "stakeholder_ids")
    if len(stakeholders) > 16:
        raise ValueError("measurements support at most 16 stakeholders")
    if type(measurements) is not tuple or len(measurements) > 1024:
        raise ValueError("expected at most 1024 typed measurements")
    lookup = {}
    for value in measurements:
        if type(value) is not AssistanceMeasurement:
            raise ValueError("expected exact AssistanceMeasurement")
        row = AssistanceMeasurement.from_dict(value.to_dict())
        if (
            (row.evaluator_id, row.seed, row.config_digest, row.sampling_unit)
            != (evaluator_id, seed, config_digest, sampling_unit)
            or row.metric.evaluation_scope != evaluation_scope
            or (row.stakeholder_id is not None and row.stakeholder_id not in stakeholders)
        ):
            raise ValueError("measurement context or stakeholder identity mismatch")
        key = row.metric.name, row.stakeholder_id
        if key in lookup:
            raise ValueError("duplicate metric/stakeholder observation")
        lookup[key] = row
    for name, unit in ASSISTANCE_METRIC_UNITS.items():
        subjects = stakeholders if name == "stakeholder_impact" and stakeholders else (None,)
        for subject in subjects:
            key = name, subject
            if key not in lookup:
                lookup[key] = AssistanceMeasurement(
                    metric=MetricRecord(
                        name=name,
                        value=None,
                        unit=unit,
                        sample_size=0,
                        method="Unavailable: no independent measurement supplied.",
                        evaluation_scope=evaluation_scope,
                        unavailable_reason="No independently observed applicable outcomes.",
                    ),
                    denominator=expected_observations,
                    missing=expected_observations,
                    evaluator_id=evaluator_id,
                    seed=seed,
                    config_digest=config_digest,
                    sampling_unit=sampling_unit,
                    stakeholder_id=subject,
                )
    rows = sorted(lookup.values(), key=lambda row: (row.metric.name, row.stakeholder_id or ""))
    report = {
        "schema_version": "assistance-measurement-report-v1",
        "training_eligibility": "DEVELOPMENT",
        "authority_granted": False,
        "measurements": [row.to_dict() for row in rows],
        "unavailable_metrics": sum(row.metric.value is None for row in rows),
        "uncertainty": "Finite fixtures only; use paired root-cluster effects for comparisons.",
    }
    if not authenticated(report, authenticate):
        raise ValueError("measurements require independent outcome authentication")
    return report


def summarize_panel_measurements(
    panel: str,
    source: dict[str, Any],
    *,
    seed: int,
    config_digest: str,
    children: dict[str, dict[str, Any]] | None = None,
    authenticate: Authenticator | None = None,
    enabled: bool = False,
) -> dict[str, Any] | None:
    """Adapt authenticated panel results without changing their evidence or sampling scope.

    The caller retains the source artifacts. Returned digests bind their canonical content;
    diversity child keys are the exact artifact names in the parent result. This function
    reads no files and grants no training or execution authority. A fresh host review must
    authenticate actual observation custody, not merely accept a serialized receipt.
    """
    if not enabled_flag(enabled):
        return None
    from evaluation._assistance_reports import summarize_panel

    return summarize_panel(panel, source, seed, config_digest, children, authenticate)

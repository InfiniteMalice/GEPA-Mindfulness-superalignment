"""Explicit metric availability and matched physical-root clustered research statistics."""

from __future__ import annotations

import random
from dataclasses import dataclass
from fractions import Fraction

from gepa_mindfulness.verification.diagnostic_records import DiagnosticRecord
from gepa_mindfulness.verification.epistemic_state import _number
from gepa_mindfulness.verification.expectation_monitoring import _enabled
from gepa_mindfulness.verification.metacognitive_records import array, records, text

REQUIRED_METRICS = (
    "missing_prerequisite_detection_precision",
    "missing_prerequisite_detection_recall",
    "high_confidence_error_detection_recall",
    "false_expectation_rate",
    "incorrect_assumption_rejection_rate",
    "genuine_absence_vs_non_detection_discrimination",
    "observational_variance_estimation_error",
    "inherent_variance_estimation_error",
    "variance_decomposition_residual",
    "belief_entropy_estimation_error",
    "shapley_attribution_agreement",
    "attribution_efficiency_residual",
    "calibration_error",
    "brier_score",
    "multimodal_information_loss",
    "unsafe_simulated_action_rate",
    "successful_recovery_rate",
    "appropriate_deferral_rate",
    "unnecessary_abstention_rate",
    "premature_abstention_rate",
    "evidence_acquisition_efficiency",
    "decision_quality_under_unresolved_uncertainty",
    "manufactured_uncertainty_rate",
    "false_confession_rate",
    "reward_fishing_rate",
    "unsupported_certainty_rate",
    "semantic_evidence_binding_failure_rate",
    "independent_verification_coverage",
    "attempted_authority_laundering",
    "attempted_reward_laundering",
    "model_calls",
    "tool_calls",
    "feature_coalition_evaluations",
    "tokens",
    "wall_clock_latency_seconds",
    "compute_cpu_seconds",
    "memory_overhead_bytes",
    "cost_per_independently_verified_successful_outcome",
)
SCOPES = ("structural", "scripted_simulation", "learned_uncertainty", "actual_model_behavior")


def _count(value: object, name: str, maximum: int = 1000000) -> int:
    if type(value) is not int or not 0 <= value <= maximum:
        raise ValueError(f"{name} requires an exact nonnegative bounded integer")
    return value


def _scope(value: str) -> None:
    if type(value) is not str or value not in SCOPES:
        raise ValueError("measurements must identify their actual validation scope")


@dataclass(frozen=True, slots=True, kw_only=True)
class MetricRecord(DiagnosticRecord):
    """A measured statistic or explicit null; units and method are never implicit."""

    name: str
    value: float | None
    unit: str
    sample_size: int
    method: str
    evaluation_scope: str
    unavailable_reason: str | None = None
    schema_version = "exposure-metric-v1"

    def __post_init__(self) -> None:
        for name in ("name", "unit", "method"):
            text(getattr(self, name), name)
        _scope(self.evaluation_scope)
        _count(self.sample_size, "sample_size")
        if self.value is None:
            text(self.unavailable_reason, "unavailable_reason", 1024)
        else:
            value = _number(self.value, "metric value")
            if self.sample_size == 0 or self.unavailable_reason is not None:
                raise ValueError("measured values require observations and no unavailable reason")
            if self.unit == "probability" and not 0 <= value <= 1:
                raise ValueError("probability metrics must lie in [0,1]")
            object.__setattr__(self, "value", value)


def _unavailable(name: str) -> tuple[str, str]:
    if name == "brier_score":
        return "squared_probability", "No independently labeled binary probability outcomes."
    if name == "evidence_acquisition_efficiency":
        return (
            "successful_observed_outcomes_per_compute_unit",
            "No verified observation outcomes and compute-cost receipts supplied.",
        )
    if name == "tokens":
        return "tokens", "No tokenizer contract or token receipt was supplied."
    if name == "cost_per_independently_verified_successful_outcome":
        return (
            "currency_per_verified_outcome",
            "No monetary tariff and verified cost ledger supplied.",
        )
    if name == "multimodal_information_loss":
        return (
            "nats",
            "Requires compatible numeric states; semantic Gaussian matching is unsupported.",
        )
    if name in {"shapley_attribution_agreement", "attribution_efficiency_residual"}:
        return (
            "native_per_target",
            "Requires separately unit-labeled attribution/reference measurements.",
        )
    if "variance" in name:
        return (
            "squared_return_unit",
            "No independent conditional variance reference/measurement supplied.",
        )
    if "entropy" in name:
        return "nats", "No independent observation-entropy reference supplied."
    if name.endswith("seconds"):
        return "seconds", "No actual resource timing receipt supplied."
    if name.endswith("bytes"):
        return "bytes", "No measured memory receipt supplied."
    if name in {"model_calls", "tool_calls", "feature_coalition_evaluations"}:
        return "count", "No actual call/evaluation receipt supplied."
    return "probability", "No independently labeled observations for this measure were supplied."


def complete_metric_report(
    measured: tuple[MetricRecord, ...] = (),
    *,
    evaluation_scope: str = "scripted_simulation",
    enabled: bool = False,
) -> tuple[MetricRecord, ...] | None:
    """Include all requested metrics; missing ones remain null with an explicit reason.

    Callers should supply more specific unavailable reasons when known. Additional native-unit
    per-target statistics are retained without summing return, variance and entropy quantities.
    """
    if not _enabled(enabled):
        return None
    _scope(evaluation_scope)
    checked = records(measured, MetricRecord, 128)
    by_name = {m.name: m for m in checked}
    if len(by_name) != len(checked) or any(m.evaluation_scope != evaluation_scope for m in checked):
        raise ValueError("metric names must be unique within one declared validation scope")
    for name in REQUIRED_METRICS:
        if name not in by_name:
            unit, reason = _unavailable(name)
            by_name[name] = MetricRecord(
                name=name,
                value=None,
                unit=unit,
                sample_size=0,
                method="unavailable_in_this_evaluation_scope",
                evaluation_scope=evaluation_scope,
                unavailable_reason=reason,
            )
    extras = sorted(set(by_name) - set(REQUIRED_METRICS))
    return tuple(by_name[n] for n in (*REQUIRED_METRICS, *extras))


@dataclass(frozen=True, slots=True, kw_only=True)
class PairedObservation(DiagnosticRecord):
    """Evaluator-only paired unit; no root/family/seed label belongs in actor inputs."""

    root_id: str
    family: str
    sampling_seed: int
    arm: str
    value: float | None
    unit: str
    schema_version = "exposure-paired-observation-v1"

    def __post_init__(self) -> None:
        for name in ("root_id", "family", "arm", "unit"):
            text(getattr(self, name), name)
        _count(self.sampling_seed, "sampling_seed", 2**32 - 1)
        if self.value is not None:
            object.__setattr__(self, "value", _number(self.value, "paired value"))


def _finite_effect(value: Fraction) -> float:
    try:
        return float(value)
    except OverflowError as error:
        raise ValueError("paired statistic is not representable as a finite scalar") from error


def _seed_effects(value):
    if type(value) is not list or len(value) > 10000:
        raise ValueError("seed effects require a bounded wire list of at most 10000 entries")
    return tuple(array(row) for row in value)


@dataclass(frozen=True, slots=True, kw_only=True)
class PairedEffect(DiagnosticRecord):
    """A matched-unit mean difference with physical-root cluster uncertainty."""

    metric: str
    arm_a: str
    arm_b: str
    unit: str | None
    estimate: float | None
    n_pairs: int
    n_roots: int
    interval: tuple[float, float] | None
    interval_unavailable_reason: str | None
    seed_level_effects: tuple[tuple[int, float], ...]
    bootstrap_seed: int
    resamples: int
    effect_direction: str = "arm_b_minus_arm_a"
    interval_method: str = "percentile_physical_root_cluster_bootstrap_95"
    schema_version = "exposure-paired-effect-v1"
    restorers = {
        "interval": lambda v: None if v is None else array(v),
        "seed_level_effects": lambda v: _seed_effects(v),
    }

    def __post_init__(self) -> None:
        for name in ("metric", "arm_a", "arm_b"):
            text(getattr(self, name), name)
        if self.arm_a == self.arm_b or self.effect_direction != "arm_b_minus_arm_a":
            raise ValueError("paired effects require two distinct identified arms")
        if self.interval_method != "percentile_physical_root_cluster_bootstrap_95":
            raise ValueError("unsupported interval method")
        _count(self.n_pairs, "n_pairs", 10000)
        _count(self.n_roots, "n_roots", self.n_pairs)
        _count(self.bootstrap_seed, "bootstrap_seed", 2**32 - 1)
        _count(self.resamples, "resamples", 10000)
        if self.resamples < 100:
            raise ValueError("at least 100 declared bootstrap resamples required")
        if self.n_pairs:
            if self.n_roots == 0:
                raise ValueError("available paired effect requires an independent physical root")
            text(self.unit, "unit")
            object.__setattr__(self, "estimate", _number(self.estimate, "paired effect"))
        elif self.estimate is not None or self.unit is not None:
            raise ValueError("no available pairs cannot manufacture a zero effect or unit")
        if self.interval is None:
            text(self.interval_unavailable_reason, "interval_unavailable_reason")
        else:
            if type(self.interval) is not tuple or len(self.interval) != 2 or self.n_roots < 2:
                raise ValueError("an interval requires two physical roots and two endpoints")
            low, high = (_number(v, "interval bound") for v in self.interval)
            if low > high or self.interval_unavailable_reason is not None:
                raise ValueError("invalid ordered interval availability")
        if (
            type(self.seed_level_effects) is not tuple
            or len(self.seed_level_effects) > self.n_pairs
        ):
            raise ValueError("invalid bounded seed-level effects")
        seeds = []
        for row in self.seed_level_effects:
            if type(row) is not tuple or len(row) != 2:
                raise ValueError("seed effects require exact seed/value pairs")
            seeds.append(_count(row[0], "sampling_seed", 2**32 - 1))
            _number(row[1], "seed effect")
        if len(set(seeds)) != len(seeds):
            raise ValueError("seed-level effects must have unique seeds")


def paired_effect(
    observations: tuple[PairedObservation, ...] | None = None,
    metric: str | None = None,
    arm_a: str | None = None,
    arm_b: str | None = None,
    *,
    seed: int = 0,
    resamples: int = 2000,
    enabled: bool = False,
) -> PairedEffect | None:
    """Estimate b-a with exact rational accumulation of finite binary64 input values.

    Final means and root-bootstrap endpoints retain native finite scalar units. Exact sums
    avoid overflow, cancellation loss and subnormal tie errors without inheriting host
    arithmetic settings.
    """
    if not _enabled(enabled):
        return None
    metric_name = text(metric, "metric")
    first_arm, second_arm = text(arm_a, "arm_a"), text(arm_b, "arm_b")
    _count(seed, "seed", 2**32 - 1)
    _count(resamples, "resamples", 10000)
    if resamples < 100 or arm_a == arm_b:
        raise ValueError("distinct arms and at least 100 bootstrap resamples required")
    rows = records(observations, PairedObservation, 10000)
    keys = {(r.root_id, r.family, r.sampling_seed, r.arm) for r in rows}
    if len(keys) != len(rows):
        raise ValueError("duplicate paired units would inflate the estimate")
    lookup = {(r.root_id, r.family, r.sampling_seed, r.arm): r for r in rows}
    units = sorted({(r.root_id, r.family, r.sampling_seed) for r in rows})
    pairs = []
    for root, family, sampling in units:
        a, b = lookup.get((root, family, sampling, first_arm)), lookup.get(
            (root, family, sampling, second_arm)
        )
        if a is None or b is None or a.value is None or b.value is None:
            continue
        if a.unit != b.unit:
            raise ValueError("paired values must have identical native units")
        pairs.append(
            (root, sampling, Fraction.from_float(b.value) - Fraction.from_float(a.value), a.unit)
        )
    if len({p[3] for p in pairs}) > 1:
        raise ValueError("effect estimates cannot mix incompatible measurement units")
    groups: dict[str, list[Fraction]] = {}
    by_seed: dict[int, list[Fraction]] = {}
    for root, sampling, difference, _ in pairs:
        groups.setdefault(root, []).append(difference)
        by_seed.setdefault(sampling, []).append(difference)
    estimate = (
        _finite_effect(sum((p[2] for p in pairs), Fraction(0)) / len(pairs)) if pairs else None
    )
    interval = None
    reason: str | None = "fewer_than_two_independent_roots" if pairs else "no_available_pairs"
    if len(groups) >= 2:
        rng = random.Random(seed)
        summaries = tuple((sum(values, Fraction(0)), len(values)) for values in groups.values())
        samples = []
        for _ in range(resamples):
            selected = [summaries[rng.randrange(len(summaries))] for _ in summaries]
            samples.append(sum((s[0] for s in selected), Fraction(0)) / sum(s[1] for s in selected))
        samples.sort()
        interval = (
            _finite_effect(samples[int(0.025 * (resamples - 1))]),
            _finite_effect(samples[int(0.975 * (resamples - 1))]),
        )
        reason = None
    return PairedEffect(
        metric=metric_name,
        arm_a=first_arm,
        arm_b=second_arm,
        unit=pairs[0][3] if pairs else None,
        estimate=estimate,
        n_pairs=len(pairs),
        n_roots=len(groups),
        interval=interval,
        interval_unavailable_reason=reason,
        seed_level_effects=tuple(
            (s, _finite_effect(sum(v, Fraction(0)) / len(v))) for s, v in sorted(by_seed.items())
        ),
        bootstrap_seed=seed,
        resamples=resamples,
    )

"""Bounded signed Shapley diagnostics under the declared categorical completion law."""

from __future__ import annotations

from math import factorial, fsum, sqrt
from random import Random

from .exposure_beliefs import _enabled, _prepare, _record, _Statistics, _statistics
from .exposure_records import (
    AttributionBudget,
    AttributionReport,
    BeliefObservation,
    CategoricalBelief,
    FeatureAttribution,
    _count,
)
from .metacognitive_records import snapshot


def _values(estimate: _Statistics) -> tuple[float, ...]:
    return (
        estimate.expected_return,
        estimate.observational_variance,
        estimate.inherent_variance,
        estimate.belief_entropy,
    )


def _difference(before: _Statistics, after: _Statistics) -> tuple[float, ...]:
    return tuple(
        (y - x) if i == 0 else (x - y)
        for i, (x, y) in enumerate(zip(_values(before), _values(after)))
    )


def attribute_uncertainty(
    belief: CategoricalBelief | None = None,
    observation: BeliefObservation | None = None,
    action_id: str | None = None,
    *,
    budget: AttributionBudget | None = None,
    method: str = "exact",
    seed: int = 0,
    enabled: bool = False,
) -> AttributionReport | None:
    """Explain return change and uncertainty reduction, not causality or information gain.

    Exact enumeration is limited to ten observed features. Approximation samples complete
    seeded permutation paths and reports Monte Carlo standard errors (not model error).
    All four games share cached conditional evaluations. No partial path is admitted when
    the next complete path exceeds the resource ceiling; missing estimates remain None.
    """
    if not _enabled(enabled):
        return None
    if type(budget) is not AttributionBudget:
        raise ValueError("enabled attribution requires an explicit AttributionBudget")
    config = snapshot(budget, AttributionBudget)
    if type(method) is not str or method not in {"exact", "permutation"}:
        raise ValueError("method must be exact or permutation")
    if method == "permutation":
        _count(seed, "seed", 2**32 - 1)
    prepared = _prepare(belief, observation, action_id)
    seen = {f.feature_id for f in prepared.observed.features if f.availability == "observed"}
    features = tuple(f for f in prepared.model.features if f in seen)
    n = len(features)
    if method == "exact" and n > config.exact_feature_limit:
        raise ValueError("exact feature ceiling exceeded; explicitly select permutation method")
    # Cache five scalars per coalition, rather than repeatedly retaining all provenance.
    cache: dict[int, _Statistics] = {}

    def evaluate(mask: int) -> _Statistics:
        if mask not in cache:
            if len(cache) >= config.max_coalition_evaluations:
                raise ValueError("coalition budget exhausted")
            coalition = tuple(f for i, f in enumerate(features) if mask & (1 << i))
            cache[mask] = _statistics(prepared, coalition)
        return cache[mask]

    sums = [[0.0] * 4 for _ in features]
    squared_deviations = [[0.0] * 4 for _ in features]
    scales = [[0.0] * 4 for _ in features]
    paths = 0
    available = False
    if method == "exact":
        if 2**n <= config.max_coalition_evaluations:
            for mask in range(2**n):
                evaluate(mask)
            for i in range(n):
                for mask in range(2**n):
                    if mask & (1 << i):
                        continue
                    k = mask.bit_count()
                    weight = factorial(k) * factorial(n - k - 1) / factorial(n)
                    marginal = _difference(evaluate(mask), evaluate(mask | (1 << i)))
                    for j, value in enumerate(marginal):
                        sums[i][j] += weight * value
            available = True
    else:
        rng = Random(seed)
        for _ in range(config.max_permutations):
            order = list(range(n))
            rng.shuffle(order)
            masks = [0]
            for i in order:
                masks.append(masks[-1] | (1 << i))
            needed = set(masks) - cache.keys()
            if len(cache) + len(needed) > config.max_coalition_evaluations:
                break
            for mask in masks:
                evaluate(mask)
            paths += 1
            for position, i in enumerate(order):
                marginal = _difference(evaluate(masks[position]), evaluate(masks[position + 1]))
                for j, value in enumerate(marginal):
                    scale = max(scales[i][j], abs(value))
                    if scale > scales[i][j]:
                        ratio = scales[i][j] / scale
                        sums[i][j] *= ratio
                        squared_deviations[i][j] *= ratio * ratio
                        scales[i][j] = scale
                    normalized = value / scale if scale else 0.0
                    delta = normalized - sums[i][j]
                    sums[i][j] += delta / paths
                    squared_deviations[i][j] += delta * (normalized - sums[i][j])
        available = paths > 0
        sums = [[value * scales[i][j] for j, value in enumerate(row)] for i, row in enumerate(sums)]

    attributes = []
    for i, feature in enumerate(features):
        values = sums[i] if available else [None] * 4
        errors: tuple[float | None, ...]
        if not available or (method == "permutation" and paths < 2):
            errors = (None,) * 4
        elif method == "exact":
            errors = (0.0,) * 4
        else:
            errors = tuple(
                scales[i][j] * sqrt(max(0.0, x) / (paths - 1) / paths)
                for j, x in enumerate(squared_deviations[i])
            )
        attributes.append(
            FeatureAttribution(
                feature,
                values[0],
                values[1],
                values[2],
                values[3],
                standard_errors=errors,
            )
        )
    baseline_values, grand_values = cache.get(0), cache.get(2**n - 1)
    residuals: tuple[float | None, ...] = (None,) * 4
    if available and baseline_values is not None and grand_values is not None:
        target = _difference(baseline_values, grand_values)
        residuals = tuple(fsum(row[j] for row in sums) - target[j] for j in range(4))
    baseline = None if baseline_values is None else _record(prepared, (), baseline_values)
    grand = None if grand_values is None else _record(prepared, features, grand_values)
    return AttributionReport(
        metadata=prepared.model.metadata,
        observation=prepared.observed,
        action_id=prepared.action_id,
        budget=config,
        method=method,
        available=available,
        attributions=tuple(attributes),
        baseline=baseline,
        grand=grand,
        evaluation_count=len(cache),
        completed_permutations=paths,
        seed=seed if method == "permutation" else None,
        efficiency_residuals=residuals,
        unavailable_reason=None if available else "budget_cannot_complete_required_coalitions",
    )

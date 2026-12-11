"""Constructed-oracle regret and descriptive candidate reward-space metrics."""

# Standard library
from __future__ import annotations

from itertools import combinations
from math import dist, fsum
from typing import Any

# Local
from gepa_mindfulness.participatory_agency.preference_beliefs import _probabilities
from gepa_mindfulness.training.vector_policy import vector_set_score
from gepa_mindfulness.verification.alignment_graph import bounded_text
from gepa_mindfulness.verification.diagnostic_evaluation import (
    Authenticator,
    authenticated,
    enabled_flag,
)
from gepa_mindfulness.verification.diagnostic_records import choice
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

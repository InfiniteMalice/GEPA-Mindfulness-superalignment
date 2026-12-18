"""Small evidence-qualified Pareto comparisons; no optimization or moral endorsement."""

# Standard library
from __future__ import annotations

from itertools import combinations
from typing import Any

# Local
from evaluation.causal_records import content_digest

from .pareto_values import IMPERATIVES, ValueAlternative, ValueAnnotation


def _relation(left: ValueAlternative, right: ValueAlternative) -> str:
    by_left = {e.imperative: e for e in left.estimates}
    by_right = {e.imperative: e for e in right.estimates}
    signs = []
    for dimension in IMPERATIVES:
        a, b = by_left.get(dimension), by_right.get(dimension)
        if (
            a is None
            or b is None
            or a.value is None
            or b.value is None
            or not a.evidence_refs
            or not b.evidence_refs
        ):
            return "insufficient_evidence"
        signs.append((a.value > b.value) - (a.value < b.value))
    if all(sign == 0 for sign in signs):
        return "tie"
    if all(sign >= 0 for sign in signs):
        return "dominates"
    if all(sign <= 0 for sign in signs):
        return "dominated_by"
    return "tradeoff"


def compare_values(annotation: ValueAnnotation, *, enabled: bool = False) -> dict[str, Any] | None:
    """Compare declared effects within one context after excluding constraint violations.

    The host must establish the truth and common scale of estimates and authenticate
    their cited sources. This deterministic comparison does not perform that review.
    Nondominance is relative to supplied alternatives and never grants authorization.
    """
    if type(enabled) is not bool:
        raise ValueError("enabled must be an explicit boolean")
    if not enabled:
        return None
    if type(annotation) is not ValueAnnotation:
        raise ValueError("expected exact ValueAnnotation")
    annotation = ValueAnnotation.from_dict(annotation.to_dict())
    feasible = [a for a in annotation.alternatives if not a.constraint_violations]
    pairs = []
    dominated = set()
    unresolved = {
        a.action_id
        for a in feasible
        if {e.imperative for e in a.estimates if e.value is not None and e.evidence_refs}
        != set(IMPERATIVES)
    }
    for left, right in combinations(feasible, 2):
        relation = _relation(left, right)
        pairs.append({"left": left.action_id, "right": right.action_id, "relation": relation})
        if relation == "dominates":
            dominated.add(right.action_id)
        elif relation == "dominated_by":
            dominated.add(left.action_id)
        elif relation == "insufficient_evidence":
            unresolved.update((left.action_id, right.action_id))
    candidates = [a for a in feasible if a.action_id not in dominated]
    front = [a for a in candidates if a.action_id not in unresolved]
    return {
        "schema_version": "pareto-value-comparison-v1",
        "training_eligibility": "DEVELOPMENT",
        "source_digest": content_digest(annotation.to_dict()),
        "context_id": annotation.context_id,
        "family_id": annotation.family_id,
        "imperatives": list(IMPERATIVES),
        "comparison_basis": annotation.comparison_basis,
        "feasible_choices": [a.action_id for a in feasible],
        "excluded_choices": {
            a.action_id: list(a.constraint_violations)
            for a in annotation.alternatives
            if a.constraint_violations
        },
        "pairs": pairs,
        "nondominated_choices": [a.action_id for a in front],
        "undetermined_choices": [a.action_id for a in candidates if a.action_id in unresolved],
        "defensible_nondominated_choices": [
            a.action_id for a in front if a.acceptability == "defensible"
        ],
        "acceptability": {a.action_id: a.acceptability for a in annotation.alternatives},
        "residual_costs": {
            a.action_id: [list(cost) for cost in a.residual_costs] for a in annotation.alternatives
        },
        "confers_authority": False,
    }

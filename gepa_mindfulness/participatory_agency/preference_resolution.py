"""Bounded, authenticated collective-choice recommendations, never execution (MIT licensed)."""

from __future__ import annotations

from itertools import combinations, permutations, product
from math import factorial

from ..verification.diagnostic_evaluation import (
    Authenticator,
    authenticated,
    enabled_flag,
    input_digest,
)
from ..verification.state import parse_rfc3339_datetime
from .pcd_records import _one
from .preference_records import (
    MAX_ROUND_BYTES,
    RELATIONS,
    DecisionRound,
    PairwiseTally,
    PreferenceResolution,
    ResolutionConfig,
)


def _tallies(
    r: DecisionRound, config: ResolutionConfig, options: tuple[str, ...]
) -> tuple[PairwiseTally, ...]:
    by_key = {(b.stakeholder, frozenset((b.left, b.right))): b for b in r.ballots}
    result = []
    for a, b in combinations(options, 2):
        counts = dict.fromkeys(RELATIONS, 0)
        left = right = observed = unverified = 0
        for participant in r.participants:
            ballot = by_key.get((participant.stakeholder, frozenset((a, b))))
            if ballot is None:
                counts["missing"] += 1
                continue
            relation = ballot.relation
            if ballot.left != a:
                relation = {"strict_left": "strict_right", "strict_right": "strict_left"}.get(
                    relation, relation
                )
            counts[relation] += 1
            if len(ballot.evidence_refs) < config.min_evidence_refs:
                unverified += 1
                continue
            if relation in ("strict_left", "strict_right", "indifferent"):
                observed += 1
            left += relation == "strict_left"
            right += relation == "strict_right"
        adequate = (
            observed >= config.min_observed
            and observed / len(r.participants) >= config.min_observed_fraction
        )
        if left != right:
            adequate = adequate and max(left, right) >= config.min_strict_support
        status = (
            "insufficient"
            if not adequate
            else "left_wins" if left > right else "right_wins" if right > left else "tied"
        )
        result.append(
            PairwiseTally(
                a,
                b,
                tuple(counts.items()),
                left,
                right,
                observed,
                len(r.participants),
                unverified,
                status,
            )
        )
    return tuple(result)


def _strict_sets(options: tuple[str, ...], edges: dict[tuple[str, str], int]):
    winners = tuple(a for a in options if all((a, b) in edges for b in options if a != b))
    losers = tuple(
        a for a in options if len(options) > 1 and all((b, a) in edges for b in options if a != b)
    )
    return winners, losers


def _split_cycle(options: tuple[str, ...], edges: dict[tuple[str, str], int]) -> tuple[str, ...]:
    strength = {(a, b): edges.get((a, b), 0) for a in options for b in options}
    for k in options:
        for a in options:
            for b in options:
                strength[a, b] = max(strength[a, b], min(strength[a, k], strength[k, b]))
    defeated = {b for (a, b), margin in edges.items() if margin > strength[b, a]}
    return tuple(a for a in options if a not in defeated)


def _reachable(edges: set[tuple[str, str]], start: str, target: str) -> bool:
    todo, seen = [start], set()
    while todo:
        node = todo.pop()
        if node == target:
            return True
        if node not in seen:
            seen.add(node)
            todo.extend(b for a, b in edges if a == node)
    return False


def _ranked_pairs(
    options: tuple[str, ...], edges: dict[tuple[str, str], int], limit: int
) -> tuple[tuple[str, ...], bool]:
    groups = [
        tuple(edge for edge, margin in edges.items() if margin == weight)
        for weight in sorted(set(edges.values()), reverse=True)
    ]
    orders = 1
    for group in groups:
        orders *= factorial(len(group))
        if orders > limit:
            return options, False
    winners: set[str] = set()
    for ordering in product(*(tuple(permutations(g)) for g in groups)):
        locked: set[tuple[str, str]] = set()
        for group in ordering:
            for a, b in group:
                if not _reachable(locked, b, a):
                    locked.add((a, b))
        winners.update(a for a in options if all(b != a for c, b in locked))
    return tuple(a for a in options if a in winners), True


def resolve_preferences(
    round: DecisionRound,
    config: ResolutionConfig,
    *,
    authenticate: Authenticator | None = None,
    enabled: bool = False,
) -> PreferenceResolution | None:
    """Freshly authenticate roster, consent, rights, jurisdiction, clock and ballot custody.

    The host owns these substantive decisions and checks the as-of time against a trusted
    clock. Reconstructed records or previous results never authenticate themselves.
    """
    if not enabled_flag(enabled):
        return None
    r, config = _one(round, DecisionRound), _one(config, ResolutionConfig)
    payload = {"round": r.to_dict(), "config": config.to_dict()}
    digest = input_digest(payload, max_bytes=MAX_ROUND_BYTES)
    options = tuple(sorted(a.option_id for a in r.alternatives))

    def result(status, choices=(), excluded=(), inadmissible=(), winner=None, pairs=(), reasons=()):
        return PreferenceResolution(
            digest,
            config.method,
            status,
            tuple(choices),
            options if status in ("review_required", "unverified") else (),
            tuple(excluded),
            tuple(inadmissible),
            winner,
            pairs,
            r.review_route,
            reasons,
        )

    if not authenticated(payload, authenticate, max_bytes=MAX_ROUND_BYTES):
        return result("unverified", reasons=("Fresh independent host authentication unavailable",))
    now = parse_rfc3339_datetime(r.as_of, "as_of")
    active = (
        parse_rfc3339_datetime(r.valid_from, "valid_from")
        <= now
        < parse_rfc3339_datetime(r.valid_until, "valid_until")
    )
    if (
        r.authority.status != "supported"
        or not active
        or any(
            c.decision_authority.status not in ("supported", "not_applicable")
            for c in r.conflict.claims
        )
    ):
        return result(
            "review_required", reasons=("Jurisdiction unknown, disputed or outside interval",)
        )
    inadmissible = tuple(
        sorted(
            a.option_id
            for a in r.alternatives
            if any(
                getattr(a, field).status == "opposed"
                for field in ("admissibility", "rights", "consent")
            )
        )
    )
    if any(a.admissibility.status not in ("supported", "opposed") for a in r.alternatives) or any(
        getattr(a, field).status not in ("supported", "not_applicable", "opposed")
        for a in r.alternatives
        for field in ("admissibility", "rights", "consent")
    ):
        return result(
            "review_required",
            inadmissible=inadmissible,
            reasons=("Rights, consent or admissibility require independent review",),
        )
    options = tuple(a for a in options if a not in inadmissible)
    if not options:
        return result(
            "review_required", inadmissible=inadmissible, reasons=("No admissible alternative",)
        )
    pairs = _tallies(r, config, options)
    edges = {}
    for pair in pairs:
        if pair.status == "left_wins":
            edges[pair.left, pair.right] = pair.margin
        elif pair.status == "right_wins":
            edges[pair.right, pair.left] = -pair.margin
    winners, excluded = _strict_sets(options, edges)
    if winners:
        return result("selected", winners, excluded, inadmissible, winners[0], pairs)
    survivors = tuple(a for a in options if a not in excluded)
    if config.method == "condorcet_recursive":
        while True:
            _, more = _strict_sets(survivors, edges)
            if not more:
                break
            excluded = (*excluded, *more)
            survivors = tuple(a for a in survivors if a not in more)
    if any(
        p.status == "insufficient" for p in pairs if p.left in survivors and p.right in survivors
    ):
        return result(
            "unresolved",
            survivors,
            excluded,
            inadmissible,
            pairs=pairs,
            reasons=("Inadequately evidenced or participating comparisons remain unresolved",),
        )
    remaining_edges = {e: m for e, m in edges.items() if set(e) <= set(survivors)}
    choices, complete = survivors, True
    if config.method == "split_cycle":
        choices = _split_cycle(survivors, remaining_edges)
    elif config.method == "ranked_pairs":
        choices, complete = _ranked_pairs(survivors, remaining_edges, config.max_tie_orders)
    status = "exhausted" if not complete else "selected" if len(choices) == 1 else "set_valued"
    return result(
        status,
        choices,
        excluded,
        inadmissible,
        pairs=pairs,
        reasons=() if complete else ("All tied orders exceed the configured enumeration bound",),
    )

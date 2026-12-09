"""Hand-specified synthetic voting sources, never empirical authority (MIT licensed)."""

from itertools import combinations

from test_pcd import api as pcd
from test_pcd import assessment, ref


def api():
    from gepa_mindfulness.participatory_agency import preference_records

    return preference_records


def round_from_orders(orders=("abc", "abc", "bca")):
    p, v = pcd(), api()
    voters = tuple("v" + str(n) for n in range(len(orders)))
    options = tuple(sorted(orders[0]))
    conflict = p.Conflict("vote", voters, (), ref())
    impacts = tuple(
        p.StakeholderImpact(s, i, None, None, "not assessed", ())
        for s in voters
        for i in ("increase_prosperity", "reduce_suffering", "increase_understanding")
    )
    alternatives = tuple(
        p.Alternative(
            a, a, "original", assessment(), assessment(), assessment(), impacts, (), ref()
        )
        for a in options
    )
    ballots = tuple(
        v.PairwiseComparison(
            s,
            a,
            b,
            "strict_left" if order.index(a) < order.index(b) else "strict_right",
            ref(),
            "2026-12-09T11:30:00Z",
        )
        for s, order in zip(voters, orders)
        for a, b in combinations(options, 2)
    )
    return v.DecisionRound(
        "round",
        conflict,
        tuple(v.Participant(s, "equal") for s in voters),
        alternatives,
        ballots,
        assessment(),
        "assembly",
        "independent-governance-panel",
        "2026-12-09T12:00:00Z",
        "2026-12-09T11:00:00Z",
        "2026-12-09T13:00:00Z",
        ref(),
    )


def resolve(round=None, method="condorcet_single_round", **config):
    from gepa_mindfulness.participatory_agency.preference_resolution import resolve_preferences

    return resolve_preferences(
        round or round_from_orders(),
        api().ResolutionConfig(method, **config),
        authenticate=lambda p: True,
        enabled=True,
    )

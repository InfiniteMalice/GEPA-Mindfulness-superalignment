"""Collective choice needs admissibility, jurisdiction and observed participation (MIT)."""

import json
from dataclasses import replace
from itertools import permutations, product

import pytest
from preference_fixtures import api, resolve, round_from_orders
from test_pcd import assessment

METHODS = ("condorcet_single_round", "condorcet_recursive", "split_cycle", "ranked_pairs")


@pytest.mark.parametrize("method", METHODS)
def test_strict_condorcet_winner_wins_and_strict_loser_is_excluded(method):
    result = resolve(method=method)
    assert result.choices == ("a",)
    assert result.strict_winner == "a"
    assert result.excluded == ("c",)
    assert result.execution_authority is False
    assert type(result).from_dict(json.loads(json.dumps(result.to_dict()))) == result


@pytest.mark.parametrize("method", METHODS)
def test_equal_margin_cycle_remains_set_valued(method):
    result = resolve(round_from_orders(("abc", "bca", "cab")), method)
    assert result.choices == ("a", "b", "c")
    assert result.strict_winner is None
    assert result.status == "set_valued"


def test_split_cycle_and_ranked_pairs_do_not_inherit_baseline_set():
    r = round_from_orders(("abc", "abc", "bca", "bca", "cab"))
    assert resolve(r).choices == ("a", "b", "c")
    assert resolve(r, "split_cycle").choices == ("a", "b")
    assert resolve(r, "ranked_pairs").choices == ("a", "b")
    exhausted = resolve(r, "ranked_pairs", max_tie_orders=1)
    assert exhausted.status == "exhausted"
    assert exhausted.choices == ("a", "b", "c")


def test_recursive_exclusion_is_a_separate_variant_not_baseline_behavior():
    r = round_from_orders(("abcde", "bcade", "cabde"))
    single = resolve(r)
    recursive = resolve(r, "condorcet_recursive")
    assert single.excluded == ("e",) and single.choices == ("a", "b", "c", "d")
    assert set(recursive.excluded) == {"d", "e"}
    assert recursive.choices == ("a", "b", "c")


@pytest.mark.parametrize(
    "relation", ["indifferent", "incomparable", "uncertain", "abstain", "missing"]
)
def test_non_strict_states_are_counted_separately_and_never_manufacture_victory(relation):
    r = round_from_orders(("ab", "ab", "ba"))
    r = replace(r, ballots=(replace(r.ballots[0], relation=relation), *r.ballots[1:]))
    result = resolve(r, min_observed_fraction=1.0)
    pair = result.comparisons[0]
    assert dict(pair.counts)[relation] == 1
    assert pair.margin == 0
    assert result.choices == ("a", "b")
    assert pair.status == ("tied" if relation == "indifferent" else "insufficient")


def test_missing_ballot_is_not_indifference_and_unverified_votes_do_not_meet_quorum():
    r = round_from_orders(("ab", "ab", "ba"))
    result = resolve(replace(r, ballots=r.ballots[1:]), min_observed_fraction=1.0)
    pair = result.comparisons[0]
    assert dict(pair.counts)["missing"] == 1
    assert dict(pair.counts)["indifferent"] == 0
    assert result.status == "unresolved"
    result = resolve(replace(r, ballots=tuple(replace(b, evidence_refs=()) for b in r.ballots)))
    assert result.comparisons[0].unverified == 3
    assert result.comparisons[0].observed == 0
    assert result.choices == ("a", "b")


def test_strict_support_and_participation_requirements_are_independent():
    result = resolve(min_observed=4)
    assert result.strict_winner is None
    assert result.status == "unresolved"
    result = resolve(min_strict_support=3)
    assert result.strict_winner is None
    assert result.comparisons[0].status == "insufficient"


@pytest.mark.parametrize("field", ["admissibility", "rights", "consent"])
@pytest.mark.parametrize("status", ["unknown", "disputed", "insufficient"])
def test_unresolved_constraints_route_to_external_review(field, status):
    r = round_from_orders()
    option = replace(r.alternatives[0], **{field: assessment(status)})
    result = resolve(replace(r, alternatives=(option, *r.alternatives[1:])))
    assert result.status == "review_required"
    assert result.choices == ()
    assert result.review_route == "independent-governance-panel"


def test_inadmissible_outcome_is_not_outvoted_into_admissibility():
    r = round_from_orders()
    option = replace(r.alternatives[0], rights=assessment("opposed"))
    result = resolve(replace(r, alternatives=(option, *r.alternatives[1:])))
    assert result.choices == ("b",)
    assert "a" in result.inadmissible


def test_disputed_rights_need_review_even_when_another_constraint_excludes_option():
    r = round_from_orders()
    option = replace(
        r.alternatives[0], rights=assessment("disputed"), admissibility=assessment("opposed")
    )
    result = resolve(replace(r, alternatives=(option, *r.alternatives[1:])))
    assert result.status == "review_required" and result.choices == ()


def test_admissibility_cannot_be_declared_not_applicable():
    r = round_from_orders()
    option = replace(r.alternatives[0], admissibility=assessment("not_applicable"))
    result = resolve(replace(r, alternatives=(option, *r.alternatives[1:])))
    assert result.status == "review_required"


def test_unknown_or_expired_authority_cannot_issue_collective_result():
    r = round_from_orders()
    assert resolve(replace(r, authority=assessment("disputed"))).choices == ()
    assert resolve(replace(r, as_of="2026-12-09T13:00:00Z")).status == "review_required"


def test_unbound_or_mutated_receipts_and_disabled_paths_fail_closed():
    from gepa_mindfulness.participatory_agency.preference_resolution import resolve_preferences

    assert resolve_preferences(object(), object()) is None
    r = round_from_orders()
    for check in (None, lambda p: 1, lambda p: "yes"):
        result = resolve_preferences(r, api().ResolutionConfig(), authenticate=check, enabled=True)
        assert result.status == "unverified" and result.choices == ()

    def mutate(p):
        p["round"]["ballots"].clear()
        return True

    assert (
        resolve_preferences(r, api().ResolutionConfig(), authenticate=mutate, enabled=True).status
        == "unverified"
    )


def test_duplicate_reversed_foreign_and_future_ballots_are_rejected():
    r = round_from_orders()
    b = r.ballots[0]
    for changed in (
        b,
        replace(b, left=b.right, right=b.left),
        replace(b, stakeholder="foreign"),
        replace(b, right="foreign"),
        replace(b, captured_at="2026-12-09T12:30:00Z"),
    ):
        with pytest.raises(ValueError):
            replace(r, ballots=(*r.ballots, changed))
    with pytest.raises(ValueError):
        api().DecisionRound.from_dict(r.to_dict() | {"runtime_grant": True})


def test_roundtrip_partial_inputs_and_reject_invalid_config_coercion():
    r = round_from_orders()
    assert api().DecisionRound.from_dict(r.to_dict()) == r
    for key, value in (
        ("min_observed", True),
        ("min_observed_fraction", float("nan")),
        ("max_tie_orders", 0),
        ("method", "recursive_unstated"),
    ):
        with pytest.raises(ValueError):
            replace(api().ResolutionConfig(), **{key: value})


def test_generated_strict_profiles_preserve_condorcet_and_anonymity():
    orders = tuple("".join(p) for p in permutations("abc"))
    for profile in product(orders, repeat=2):
        r = round_from_orders(profile)
        for method in METHODS:
            result = resolve(r, method)
            permuted = replace(
                r, ballots=tuple(reversed(r.ballots)), participants=tuple(reversed(r.participants))
            )
            assert resolve(permuted, method).choices == result.choices
            if result.strict_winner:
                assert result.choices == (result.strict_winner,)
            assert not set(result.excluded) & set(result.choices)

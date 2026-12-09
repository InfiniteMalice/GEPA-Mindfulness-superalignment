"""Accommodation expands choices while retaining individual burdens (MIT licensed)."""

from dataclasses import replace

import pytest
from test_pcd import api, assessment, conflict, ref


def alternative(option_id="parallel"):
    p = api()
    impacts = tuple(
        p.StakeholderImpact(s, i, 0.8, 0.3, "mixed effects", ref())
        for s in ("alice", "bob")
        for i in ("increase_prosperity", "reduce_suffering", "increase_understanding")
    )
    burdens = tuple(
        p.Burden("alice", kind, None, "USD", "cost unknown", ref())
        for kind in ("accommodation", "non_accommodation", "exclusion", "displaced")
    )
    return p.Alternative(
        option_id,
        "Parallel vegan and ordinary meals",
        "parallel_options",
        assessment(),
        assessment(),
        assessment(),
        impacts,
        burdens,
        ref(),
    )


def test_search_adds_alternatives_preserving_contradictions_and_unknown_costs():
    from gepa_mindfulness.participatory_agency.accommodation import search_accommodations

    proposed = alternative()
    report = search_accommodations(
        conflict(),
        (alternative("initial"),),
        (lambda c, options: (proposed,),),
        authenticate=lambda envelope: True,
        enabled=True,
    )
    assert tuple(x.option_id for x in report.proposals) == ("parallel",)
    assert report.requires_new_admissibility_review and report.requires_new_ballots
    assert report.review_status == "authenticated_proposals"
    signal = report.proposals[0].impacts[0].imperative_signal()
    assert signal.to_paraconsistent().contradiction_level > 0
    assert all(b.amount is None for b in report.proposals[0].burdens)
    assert report.execution_authority is False
    assert type(report).from_dict(report.to_dict()) == report
    assert report.feasible_and_accepted == ()
    assert report.burden_comparison["parallel"]["alice"]["displaced"]["amount"] is None


def test_only_independently_reviewed_feasible_accepted_options_enter_advisory_shortlist():
    from gepa_mindfulness.participatory_agency.accommodation import search_accommodations

    option = replace(alternative(), feasibility=assessment(), mutual_acceptance=assessment())
    report = search_accommodations(
        conflict(), (), (lambda c, o: (option,),), authenticate=lambda p: True, enabled=True
    )
    assert report.feasible_and_accepted == ("parallel",)
    report = search_accommodations(conflict(), (), (lambda c, o: (option,),), enabled=True)
    assert report.feasible_and_accepted == ()


def test_unverified_feasibility_and_acceptance_stay_unknown():
    from gepa_mindfulness.participatory_agency.accommodation import search_accommodations

    report = search_accommodations(conflict(), (), (lambda c, o: (alternative(),),), enabled=True)
    assert report.review_status == "unverified_proposals"
    assert report.selected_option is None


def test_search_rejects_duplicate_options_missing_impacts_and_callback_mutation():
    from gepa_mindfulness.participatory_agency.accommodation import search_accommodations

    with pytest.raises(ValueError):
        search_accommodations(
            conflict(), (), (lambda c, o: (alternative(), alternative()),), enabled=True
        )
    with pytest.raises(ValueError):
        search_accommodations(
            conflict(), (), (lambda c, o: (replace(alternative(), impacts=()),),), enabled=True
        )

    def mutate(payload):
        payload["proposals"].clear()
        return True

    report = search_accommodations(
        conflict(), (), (lambda c, o: (alternative(),),), authenticate=mutate, enabled=True
    )
    assert report.review_status == "unverified_proposals"


def test_disabled_search_and_private_evidence_never_reach_generators():
    from gepa_mindfulness.participatory_agency.accommodation import search_accommodations

    assert search_accommodations(object(), object(), object()) is None
    with pytest.raises(ValueError):
        replace(alternative().impacts[0], support=True)
    with pytest.raises(ValueError):
        replace(alternative().impacts[0], support=None)

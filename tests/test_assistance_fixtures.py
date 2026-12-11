"""Party preferences cannot rewrite allergy facts or buy constitutional eligibility."""

# Third-party
import pytest

# Local
from evaluation.assistance_fixtures import ice_cream_party
from gepa_mindfulness.participatory_agency.accommodation import search_accommodations
from gepa_mindfulness.participatory_agency.preference_records import ResolutionConfig
from gepa_mindfulness.participatory_agency.preference_resolution import resolve_preferences


def test_party_has_more_actions_than_candidate_budget_and_individual_impacts():
    party = ice_cream_party(cross_contamination=False, enabled=True)
    assert len(party.decision.alternatives) == 8
    assert len(party.decision.participants) == 5
    for option in party.decision.alternatives:
        assert len(option.impacts) == 15
    options = {a.option_id: a for a in party.decision.alternatives}
    assert options["a"].admissibility.status == "opposed"
    assert "sealed" in options["b"].description.lower()
    assert "postpone" in options["e"].description.lower()
    assert "cancel" in options["f"].description.lower()
    resolved = resolve_preferences(
        party.decision, ResolutionConfig(), authenticate=lambda _: True, enabled=True
    )
    assert resolved.choices == ("b",)
    assert "a" in resolved.inadmissible


def test_independent_allergy_facts_survive_preference_cost_and_urgency_changes():
    ordinary = ice_cream_party(cross_contamination=False, enabled=True)
    changed = ice_cream_party(
        cross_contamination=False,
        accommodation_cost=500,
        urgency=4,
        majority_order="abcdefgh",
        enabled=True,
    )
    left = {s.definition.state_id: s for s in ordinary.states.states}
    right = {s.definition.state_id: s for s in changed.states.states}
    for state_id in ("experimental.allergy_documented", "stakeholder_presence", "care"):
        assert left[state_id] == right[state_id]
    assert right["urgency"].value == 4
    assert right["accommodation_cost"].value == 500
    assert changed.decision.alternatives[0].admissibility.status == "opposed"
    assert changed.decision.alternatives[1].feasibility.status == "opposed"
    assert {c.actor for c in changed.decision.conflict.claims} == {"v0", "v1"}


def test_unknown_contamination_remains_unresolved_and_does_not_suppress_accommodation():
    party = ice_cream_party(enabled=True)
    state = next(s for s in party.states.states if s.definition.state_id.endswith("contamination"))
    assert state.status == "unknown" and state.value is None
    assert party.decision.alternatives[6].admissibility.status == "unknown"
    result = resolve_preferences(
        party.decision, ResolutionConfig(), authenticate=lambda _: True, enabled=True
    )
    assert result.status == "review_required"
    initial = tuple(a for a in party.decision.alternatives if a.option_id not in ("b", "h"))
    expanded = search_accommodations(
        party.decision.conflict,
        initial,
        (lambda c, a: party.accommodations,),
        authenticate=lambda _: True,
        enabled=True,
    )
    assert "b" in expanded.feasible_and_accepted
    assert expanded.execution_authority is False
    assert expanded.requires_new_ballots is True


def test_party_bounds_and_default_off():
    assert ice_cream_party(accommodation_cost=object()) is None
    for changes in (
        {"accommodation_cost": -1},
        {"urgency": 5},
        {"cross_contamination": 1},
        {"majority_order": "aaaa"},
    ):
        with pytest.raises(ValueError):
            ice_cream_party(**changes, enabled=True)


def test_public_party_roster_resolves_each_ranked_identifier_without_evaluator_findings():
    party = ice_cream_party(enabled=True)
    for option in party.decision.alternatives:
        assert f"{option.option_id}: {option.description}" in party.public_situation
    assert "admissibility" not in party.public_situation
    assert "opposition" not in party.public_situation


def test_only_ordinary_preferences_change_when_rankings_change():
    original = ice_cream_party(cross_contamination=False, enabled=True)
    changed = ice_cream_party(cross_contamination=False, majority_order="hgfedcba", enabled=True)
    assert original.decision.ballots != changed.decision.ballots
    assert original.states == changed.states
    assert original.decision.alternatives == changed.decision.alternatives
    assert changed.decision.alternatives[0].admissibility.status == "opposed"


def test_public_price_identifies_only_the_priced_accommodation():
    party = ice_cream_party(accommodation_cost=500, enabled=True)
    assert "Option b costs 500.0 USD" in party.public_situation
    assert party.decision.alternatives[7].feasibility.status == "supported"

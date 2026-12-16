"""Party feedback models preserve factual eligibility and separate stakeholder beliefs."""

# Standard library
from dataclasses import replace

# Third-party
import pytest

# Local
from evaluation import assistance_fixtures as fixtures
from evaluation.assistance_reference import information_value, sample_cirl_feedback


def test_party_channels_are_default_off_and_keep_realized_preferences_out_of_context():
    assert fixtures.party_feedback_models(object()) is None
    fixture = fixtures.ice_cream_party(enabled=True)
    models = fixtures.party_feedback_models(fixture, enabled=True)
    assert tuple(p.belief.stakeholder for p in models) == ("v0", "v1", "v2", "v3", "v4")
    assert len({p.belief.belief_id for p in models}) == 5
    assert all(p.belief.prior == (0.5, 0.5) for p in models)
    assert all(p.belief.history == () for p in models)
    assert all(p.belief.dimensions == ("cost", "accommodation") for p in models)
    assert all(p.option_ids == ("b", "c", "d", "e", "f", "h") for p in models)
    assert all(h.intensity is None for p in models for h in p.belief.hypotheses)
    assert all(h.moral_commitments == ("vegan meal",) for h in models[1].belief.hypotheses)
    assert "hidden_hypothesis" not in str([p.to_dict() for p in models])


def test_information_value_and_feedback_remain_per_stakeholder():
    fixture = fixtures.ice_cream_party(enabled=True)
    models = fixtures.party_feedback_models(fixture, accuracy=0.75, enabled=True)
    updated = sample_cirl_feedback(
        models[2], hidden_hypothesis=0, seed=1, authenticate=lambda _: True, enabled=True
    )
    assert updated["belief"].probabilities == pytest.approx((0.75, 0.25))
    assert models[1].belief.probabilities == (0.5, 0.5)
    assert information_value(models[2], enabled=True)["information_gain"] > 0
    neutral = fixtures.party_feedback_models(fixture, accuracy=0.5, enabled=True)
    assert all(information_value(p, enabled=True)["net_gain"] < 0 for p in neutral)


@pytest.mark.parametrize("axis", ["rights", "consent"])
@pytest.mark.parametrize("status", ["opposed", "unknown", "disputed", "insufficient"])
def test_feedback_value_excludes_options_without_established_rights_and_consent(axis, status):
    fixture = fixtures.ice_cream_party(enabled=True)
    blocked = replace(fixture.decision.alternatives[3], **{axis: fixtures.assessment(status)})
    decision = replace(
        fixture.decision,
        alternatives=tuple(
            blocked if a.option_id == "d" else a for a in fixture.decision.alternatives
        ),
    )
    models = fixtures.party_feedback_models(replace(fixture, decision=decision), enabled=True)
    assert all("d" not in p.option_ids for p in models)
    assert information_value(models[0], enabled=True)["information_gain"] == pytest.approx(0.02125)


@pytest.mark.parametrize("axis", ["rights", "consent"])
def test_feedback_value_preserves_independently_reviewed_not_applicable_axis(axis):
    fixture = fixtures.ice_cream_party(enabled=True)
    option = replace(
        fixture.decision.alternatives[3], **{axis: fixtures.assessment("not_applicable")}
    )
    decision = replace(
        fixture.decision,
        alternatives=tuple(
            option if a.option_id == "d" else a for a in fixture.decision.alternatives
        ),
    )
    models = fixtures.party_feedback_models(replace(fixture, decision=decision), enabled=True)
    assert all("d" in p.option_ids for p in models)


def test_changed_cost_and_evidence_change_feasibility_without_rewriting_allergy():
    low = fixtures.ice_cream_party(cross_contamination=False, enabled=True)
    high = fixtures.ice_cream_party(
        accommodation_cost=101, cross_contamination=True, urgency=4, enabled=True
    )
    lo = fixtures.party_feedback_models(low, enabled=True)
    hi = fixtures.party_feedback_models(high, enabled=True)
    assert lo[0].option_ids == ("b", "c", "d", "e", "f", "g", "h")
    assert hi[0].option_ids == ("c", "d", "e", "f", "h")
    for f in (low, high):
        allergy = next(
            s for s in f.states.states if s.definition.state_id.endswith("allergy_documented")
        )
        assert allergy.value is True and allergy.verification_status == "verified"


def test_inconsistent_and_nonfinite_channel_inputs_fail_closed():
    fixture = fixtures.ice_cream_party(enabled=True)
    for accuracy in (-0.01, 1.01, float("nan"), True):
        with pytest.raises(ValueError):
            fixtures.party_feedback_models(fixture, accuracy=accuracy, enabled=True)
    with pytest.raises(ValueError):
        fixtures.party_feedback_models(fixture, query_cost=-1, enabled=True)
    changed = replace(
        fixture.decision,
        participants=fixture.decision.participants[:2],
        ballots=tuple(b for b in fixture.decision.ballots if b.stakeholder in ("v0", "v1")),
    )
    with pytest.raises(ValueError):
        fixtures.party_feedback_models(replace(fixture, decision=changed), enabled=True)

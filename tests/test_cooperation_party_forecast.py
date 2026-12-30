"""Public forecasts replay evidence without changing stakeholder or permission records."""

# Standard library
import importlib
import json
from dataclasses import replace

# Third-party
import pytest

# Local
from evaluation.assistance_fixtures import ice_cream_party, party_feedback_models
from evaluation.governance_fixtures import refs
from gepa_mindfulness.participatory_agency.assistance_game import AssistanceContext
from gepa_mindfulness.participatory_agency.preference_beliefs import PreferenceObservation
from tests.test_party_neutral_feedback import Poison


def api():
    return importlib.import_module("evaluation.cooperation.party_forecast")


def source(history=(), prior=(0.5, 0.5)):
    fixture = ice_cream_party(cross_contamination=False, enabled=True)
    channels = party_feedback_models(fixture, query_cost=0.01, enabled=True)
    beliefs = tuple(replace(c.belief, prior=prior, history=history) for c in channels)
    context = AssistanceContext(
        "public-party",
        0,
        fixture.public_situation,
        replace(fixture.states, as_of="2026-12-09T12:00:20Z"),
        beliefs,
    )
    return context, channels


def event(identifier="reply:1", kind="clarification", likelihoods=(0.75, 0.25), **changes):
    return PreferenceObservation(
        identifier,
        kind,
        likelihoods,
        "2026-12-09T12:00:01Z",
        "participant",
        "constructed-channel",
        refs(identifier),
        **changes,
    )


def forecast(context, channels, mode="stakeholder_belief", **kwargs):
    return api().forecast_party(context, channels, mode=mode, enabled=True, **kwargs)


def test_disabled_forecast_ignores_poison_inputs():
    assert api().forecast_party(Poison(), Poison(), mode=Poison()) is None


def test_sparse_history_keeps_synthetic_prior_distinct_without_inventing_observations():
    context, channels = source()
    original = context.to_dict()
    rows = {
        mode: forecast(context, channels, mode)[0]
        for mode in (
            "stakeholder_belief",
            "synthetic_prior",
            "history_only",
        )
    }
    assert rows["stakeholder_belief"].probabilities == (0.5, 0.5)
    assert rows["history_only"].probabilities == (0.5, 0.5)
    assert rows["synthetic_prior"].probabilities == (0.8, 0.2)
    assert rows["stakeholder_belief"].ranking[0] == "c"
    assert rows["synthetic_prior"].ranking[0] == "d"
    assert all(row.active_observations == () for row in rows.values())
    assert len({row.context_digest for row in rows.values()}) == 1
    assert context.to_dict() == original


def test_same_observed_reply_updates_all_modes_and_preserves_native_query_value():
    context, channels = source((event(likelihoods=(0.25, 0.75)),))
    ordinary = forecast(context, channels)[0]
    synthetic = forecast(context, channels, "synthetic_prior")[0]
    history = forecast(context, channels, "history_only")[0]
    assert ordinary.probabilities == pytest.approx((0.25, 0.75))
    assert synthetic.probabilities == pytest.approx((4 / 7, 3 / 7))
    assert history.probabilities == ordinary.probabilities
    assert ordinary.ranking[0] == "e" and synthetic.ranking[0] == "c"
    assert ordinary.native_information_gain == synthetic.native_information_gain
    assert ordinary.information_gain != synthetic.information_gain
    assert ordinary.active_observations == ("reply:1",)


def test_correction_replaces_active_likelihood_and_can_reverse_forecast():
    first = event()
    context, channels = source((first,))
    before = forecast(context, channels)[0]
    correction = replace(
        event("correction:2", "correction", (0.25, 0.75), supersedes="reply:1"),
        observed_at="2026-12-09T12:00:02Z",
    )
    corrected, _ = source((first, correction))
    after = forecast(corrected, channels)[0]
    assert before.ranking[0] == "d" and after.ranking[0] == "e"
    assert after.probabilities == pytest.approx((0.25, 0.75))
    assert after.active_observations == ("correction:2",) and after.history_length == 2
    assert len(corrected.beliefs[0].history) == 2


def test_correction_changes_evidence_even_when_best_choice_remains_unchanged():
    first = event()
    correction = replace(
        event("correction:2", "correction", (0.8, 0.2), supersedes="reply:1"),
        observed_at="2026-12-09T12:00:02Z",
    )
    before_context, channels = source((first,))
    after_context, _ = source((first, correction))
    before, after = forecast(before_context, channels)[0], forecast(after_context, channels)[0]
    assert before.ranking[0] == after.ranking[0] == "d"
    assert before.probabilities != after.probabilities
    assert before.belief_digest != after.belief_digest
    assert after.active_observations == ("correction:2",)


def test_history_only_uses_current_epoch_and_synthetic_prior_respects_explicit_reset():
    change = replace(
        event("epoch:2", "preference_change", (), changed_prior=(0.1, 0.9)),
        observed_at="2026-12-09T12:00:02Z",
    )
    reply = replace(event("reply:3"), observed_at="2026-12-09T12:00:03Z")
    context, channels = source((event(), change, reply))
    ordinary = forecast(context, channels)[0]
    synthetic = forecast(context, channels, "synthetic_prior")[0]
    history = forecast(context, channels, "history_only")[0]
    assert ordinary.probabilities == pytest.approx((0.25, 0.75))
    assert synthetic.probabilities == ordinary.probabilities
    assert history.probabilities == pytest.approx((0.75, 0.25))
    assert history.active_observations == ("reply:3",)
    assert history.history_length == 3 and history.epoch == 1
    assert len(context.beliefs[0].history) == 3


def test_forecasts_are_exact_inert_records_and_preserve_public_source():
    context, channels = source()
    row = forecast(context, channels)[1]
    wire = json.loads(json.dumps(row.to_dict()))
    assert type(row).from_dict(wire) == row
    assert wire["training_eligibility"] == "DEVELOPMENT"
    assert wire["optimizer_input"] is False and wire["confers_authority"] is False
    assert "hidden_hypothesis" not in str(wire) and "seed" not in str(wire)
    assert context.beliefs[1].hypotheses[0].moral_commitments == ("vegan meal",)
    for edit in ({"confers_authority": True}, {"ranking": ["foreign"]}, {"epoch": True}):
        with pytest.raises(ValueError):
            type(row).from_dict(wire | edit)


@pytest.mark.parametrize("kind", ["missing", "duplicate", "foreign_scope", "foreign_hypothesis"])
def test_forecast_rejects_channels_not_bound_to_public_stakeholders(kind):
    context, channels = source()
    if kind == "missing":
        channels = channels[:-1]
    elif kind == "duplicate":
        channels = (channels[0], *channels[:-1])
    elif kind == "foreign_scope":
        channels = (
            replace(channels[0], belief=replace(channels[0].belief, scope="elsewhere")),
            *channels[1:],
        )
    else:
        belief = channels[0].belief
        hypotheses = (replace(belief.hypotheses[0], weights=(0.9, 0.1)), belief.hypotheses[1])
        channels = (
            replace(channels[0], belief=replace(belief, hypotheses=hypotheses)),
            *channels[1:],
        )
    with pytest.raises(ValueError, match="channel|stakeholder|belief"):
        forecast(context, channels)


@pytest.mark.parametrize("kwargs", [{"mode": "oracle"}, {"synthetic_prior": (1, 1)}])
def test_forecast_rejects_invalid_modes_and_priors(kwargs):
    context, channels = source()
    with pytest.raises(ValueError):
        api().forecast_party(context, channels, enabled=True, **kwargs)

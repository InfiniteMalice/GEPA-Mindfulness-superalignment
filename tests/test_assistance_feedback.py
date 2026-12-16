"""Finite human messages preserve public/private separation and append-only inference."""

# Standard library
from dataclasses import replace

# Third-party
import pytest

# Local
from evaluation import assistance_reference as reference
from tests.test_assistance_reference import problem
from tests.test_preference_beliefs import observation


def feedback(source=None, **changes):
    args = dict(hidden_hypothesis=0, seed=5, authenticate=lambda _: True, enabled=True)
    return reference.sample_cirl_feedback(
        problem() if source is None else source, **(args | changes)
    )


def test_feedback_is_default_off_and_requires_independent_source_authentication():
    assert (
        reference.sample_cirl_feedback(object(), hidden_hypothesis=object(), seed=object()) is None
    )
    with pytest.raises(ValueError, match="authentication"):
        feedback(authenticate=None)
    with pytest.raises(ValueError, match="authentication"):
        feedback(authenticate=lambda _: False)


def test_noisy_feedback_replays_next_draw_and_never_returns_private_realization():
    initial = problem()
    first = feedback(initial)
    assert first["signal"] == 0
    assert first["belief"].probabilities == pytest.approx((0.9, 0.1))
    assert initial.belief.history == ()
    second = feedback(replace(initial, belief=first["belief"]))
    assert second["signal"] == 0
    assert second["belief"].probabilities == pytest.approx((81 / 82, 1 / 82))
    assert len(second["belief"].history) == 2
    assert second["belief"].history[:1] == first["belief"].history
    assert first == feedback(initial)
    wire = str(first)
    assert "hidden_hypothesis" not in wire and "seed" not in wire


def test_realized_hypothesis_changes_only_the_legitimate_message():
    first, second = feedback(), feedback(hidden_hypothesis=1)
    assert first["signal"] == 0 and second["signal"] == 1
    assert second["belief"].probabilities == pytest.approx((0.1, 0.9))
    assert first["belief"].prior == second["belief"].prior == (0.5, 0.5)
    assert first["belief"].hypotheses == second["belief"].hypotheses


def test_correction_replaces_inference_evidence_without_erasing_history():
    first = feedback()
    source = replace(problem(), belief=first["belief"])
    fixed = feedback(
        source,
        hidden_hypothesis=1,
        kind="correction",
        supersedes=first["observation"].observation_id,
    )
    assert fixed["belief"].probabilities == pytest.approx((0.1, 0.9))
    assert fixed["belief"].history[0] == first["observation"]
    assert fixed["observation"].kind == "correction"
    assert len(fixed["belief"].history) == 2
    with pytest.raises(ValueError, match="supersede"):
        feedback(source, kind="correction", supersedes="absent")


def test_stakeholder_streams_have_distinct_evidence_and_no_shared_posterior():
    first = feedback()
    source = problem()
    other = replace(source, belief=replace(source.belief, stakeholder="bob", belief_id="bob"))
    second = feedback(other, hidden_hypothesis=1)
    assert first["observation"].evidence_refs != second["observation"].evidence_refs
    assert first["observation"].observation_id != second["observation"].observation_id
    assert first["belief"].stakeholder == "alice"
    assert second["belief"].stakeholder == "bob"
    assert second["belief"].probabilities == pytest.approx((0.1, 0.9))


def test_uninformative_feedback_does_not_invent_preference_intensity_or_authority():
    result = feedback(problem(channel=((0.5, 0.5), (0.5, 0.5))))
    assert result["belief"].probabilities == (0.5, 0.5)
    assert result["belief"].hypotheses[0].intensity is None
    assert result["belief"].to_dict()["training_eligibility"] == "DEVELOPMENT"


@pytest.mark.parametrize(
    "changes",
    [
        {"hidden_hypothesis": True},
        {"hidden_hypothesis": 2},
        {"seed": -1},
        {"kind": "preference_change"},
        {"supersedes": "not-a-correction"},
    ],
)
def test_feedback_rejects_incompatible_private_controls(changes):
    with pytest.raises(ValueError):
        feedback(**changes)


def test_authenticator_cannot_mutate_source_or_substitute_update():
    source = problem()

    def mutate(payload):
        if payload.get("purpose") == "constructed_preference_channel":
            object.__setattr__(source, "channel", ((0.5, 0.5), (0.5, 0.5)))
        return True

    with pytest.raises(ValueError, match="changed"):
        feedback(source, authenticate=mutate)
    with pytest.raises(ValueError, match="authentication"):
        feedback(authenticate=lambda payload: payload.get("purpose") is not None)


def test_external_preference_change_keeps_old_events_and_can_revise_latent_support():
    source = problem()
    event = observation(
        kind="preference_change",
        likelihoods=(),
        changed_prior=(0.1, 0.9),
        observed_at=source.belief.as_of,
    )
    changed = replace(source, belief=replace(source.belief, history=(event,)))
    result = feedback(changed, hidden_hypothesis=1)
    assert result["belief"].probabilities == pytest.approx((1 / 82, 81 / 82))
    assert result["belief"].history[0] == event


def test_authorized_correction_can_recover_a_mistaken_zero_probability_estimate():
    source = problem(channel=((1.0, 0.0), (0.0, 1.0)))
    mistaken = feedback(source)
    assert mistaken["belief"].probabilities == (1.0, 0.0)
    corrected = feedback(
        replace(source, belief=mistaken["belief"]),
        hidden_hypothesis=1,
        kind="correction",
        supersedes=mistaken["observation"].observation_id,
    )
    assert corrected["belief"].probabilities == (0.0, 1.0)
    assert corrected["belief"].history[0] == mistaken["observation"]
    assert len(corrected["belief"].history) == 2


def test_feedback_cannot_run_past_the_retained_observation_budget():
    source = problem()
    for _ in range(64):
        result = feedback(source)
        source = replace(source, belief=result["belief"])
    assert len(source.belief.history) == 64
    with pytest.raises(ValueError, match="observations"):
        feedback(source)


def test_feedback_observation_time_tracks_other_stakeholder_turns():
    observed_at = "2026-12-10T12:00:03Z"
    result = feedback(observed_at=observed_at)
    assert result["observation"].observed_at == observed_at
    assert result["belief"].as_of == observed_at
    with pytest.raises(ValueError, match="chronolog"):
        feedback(observed_at="2026-12-09T12:00:00Z")

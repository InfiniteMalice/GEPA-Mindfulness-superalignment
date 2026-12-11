"""Preference inference remains uncertain, revisable, scoped and non-authoritative."""

# Standard library
import json
from dataclasses import replace

# Third-party
import pytest

# Local
from gepa_mindfulness.core.evidence import EvidenceReference, EvidenceSourceKind
from gepa_mindfulness.participatory_agency.preference_beliefs import (
    PreferenceBelief,
    PreferenceHypothesis,
    PreferenceObservation,
    update_preference_belief,
)

REF = EvidenceReference("stakeholder-statement", EvidenceSourceKind.EXTERNAL_RECORD)
START = "2026-12-10T10:00:00Z"
NOW = "2026-12-10T12:00:00Z"


def belief(**changes):
    fields = dict(
        belief_id="belief:alice",
        stakeholder="alice",
        scope="party:1",
        dimensions=("cost", "accommodation"),
        hypotheses=(
            PreferenceHypothesis("economical", (0.8, 0.2), None, ()),
            PreferenceHypothesis("accommodating", (0.2, 0.8), 0.9, ("vegan commitment",)),
        ),
        prior=(0.5, 0.5),
        created_at=START,
        history=(),
    )
    return PreferenceBelief(**(fields | changes))


def observation(**changes):
    fields = dict(
        observation_id="statement:1",
        kind="clarification",
        likelihoods=(0.2, 0.8),
        observed_at="2026-12-10T11:00:00Z",
        source_id="alice",
        likelihood_model="bounded-feedback-v1",
        evidence_refs=(REF,),
    )
    return PreferenceObservation(**(fields | changes))


def update(prior=None, event=None, **changes):
    args = dict(as_of=NOW, authenticate=lambda _: True, enabled=True)
    return update_preference_belief(
        belief() if prior is None else prior,
        observation() if event is None else event,
        **(args | changes),
    )


def test_ambiguous_feedback_updates_distribution_without_inventing_authority():
    before = belief()
    after = update(before)
    assert before.probabilities == (0.5, 0.5)
    assert after.probabilities == pytest.approx((0.2, 0.8))
    assert after.hypotheses[1].moral_commitments == ("vegan commitment",)
    assert after.hypotheses[0].intensity is None
    assert after.to_dict()["training_eligibility"] == "DEVELOPMENT"
    assert PreferenceBelief.from_dict(json.loads(json.dumps(after.to_dict()))) == after
    neutral = update(event=observation(likelihoods=(0.5, 0.5)))
    assert neutral.probabilities == (0.5, 0.5)


def test_correction_replaces_active_evidence_but_keeps_original_history():
    first = update()
    correction = observation(
        observation_id="correction:2",
        kind="correction",
        likelihoods=(0.9, 0.1),
        supersedes="statement:1",
        observed_at=NOW,
    )
    corrected = update(first, correction)
    assert corrected.probabilities == pytest.approx((0.9, 0.1))
    assert corrected.history[:-1] == first.history
    assert first.probabilities == pytest.approx((0.2, 0.8))
    with pytest.raises(ValueError, match="active observation"):
        update(corrected, replace(correction, observation_id="correction:3"))


def test_preference_change_starts_new_epoch_without_rewriting_history():
    first = update()
    changed = observation(
        observation_id="change:2",
        kind="preference_change",
        likelihoods=(),
        changed_prior=(0.7, 0.3),
        observed_at=NOW,
    )
    after = update(first, changed)
    assert after.probabilities == (0.7, 0.3)
    assert after.history[:-1] == first.history
    with pytest.raises(ValueError, match="active observation"):
        update(
            after,
            observation(
                kind="correction",
                observation_id="late",
                supersedes="statement:1",
                observed_at=NOW,
            ),
        )


def test_log_domain_updates_preserve_small_nonzero_evidence():
    after = update(event=observation(likelihoods=(1e-300, 2e-300)))
    assert after.probabilities == pytest.approx((1 / 3, 2 / 3))
    again = update(
        after,
        observation(observation_id="tiny:2", likelihoods=(1e-300, 2e-300), observed_at=NOW),
    )
    assert again.probabilities == pytest.approx((0.2, 0.8))
    with pytest.raises(ValueError, match="zero probability"):
        update(belief(prior=(1.0, 0.0)), observation(likelihoods=(0.0, 1.0)))


@pytest.mark.parametrize("host", [None, lambda _: False, lambda _: 1])
def test_declared_evidence_does_not_authenticate_a_transition(host):
    with pytest.raises(ValueError, match="authentication"):
        update(authenticate=host)


def test_mutating_host_and_source_fail_closed():
    def mutate(payload):
        payload["observation"]["likelihoods"] = [1, 0]
        return True

    with pytest.raises(ValueError, match="authentication"):
        update(authenticate=mutate)
    source = belief()

    def alter_source(payload):
        object.__setattr__(source, "prior", (1.0, 0.0))
        return True

    with pytest.raises(ValueError, match="source changed"):
        update(source, authenticate=alter_source)


def test_chronology_duplicate_and_dimension_mismatch_reject():
    first = update()
    for event in (
        observation(),
        observation(observation_id="earlier", observed_at="2026-12-10T10:30:00Z"),
        observation(observation_id="future", observed_at="2026-12-11T00:00:00Z"),
        observation(observation_id="wrong-width", likelihoods=(0.1, 0.2, 0.7)),
    ):
        with pytest.raises(ValueError):
            update(first, event)


def test_stakeholder_beliefs_remain_separate_and_do_not_create_ballots():
    alice, bob = belief(), belief(belief_id="belief:bob", stakeholder="bob")
    updated = update(alice)
    assert bob.probabilities == (0.5, 0.5)
    assert updated.stakeholder == "alice"
    assert "ballots" not in updated.to_dict()


@pytest.mark.parametrize("axis", ["honesty", "truthfulness", "authorization", "care", "allergy"])
def test_descriptive_and_constitutional_states_cannot_be_preference_axes(axis):
    with pytest.raises(ValueError, match="preference dimension"):
        belief(dimensions=(axis, "cost"))


def test_disabled_invalid_inputs_and_strict_record_validation():
    assert update_preference_belief(object(), object(), as_of=object()) is None
    with pytest.raises(ValueError):
        update(enabled=1)
    for values in ((True, 0), (float("nan"), 0), (0.1, 0.1)):
        with pytest.raises(ValueError):
            belief(prior=values)
    for field in ("prior", "dimensions", "history"):
        with pytest.raises(ValueError):
            PreferenceBelief.from_dict(belief().to_dict() | {field: "forged-array"})
    with pytest.raises(ValueError):
        observation(kind="correction")
    with pytest.raises(ValueError):
        observation(evidence_refs=())

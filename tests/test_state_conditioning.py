"""Conditioning inputs preserve state uncertainty and separately authorized preferences."""

# Standard library
from dataclasses import replace

# Third-party
import pytest

# Local
from gepa_mindfulness.participatory_agency.preference_sampling import PreferenceRange
from gepa_mindfulness.training.state_conditioning import (
    ConditioningConfig,
    ConditioningFeatures,
    prepare_conditioning,
)
from gepa_mindfulness.verification.task_states import StateSnapshot
from tests.test_assistance_game import context
from tests.test_preference_beliefs import NOW, belief
from tests.test_preference_sampling import mandate, sample
from tests.test_task_states import state


def inputs(*, states=(), prior=None, mode="posterior"):
    prior = belief() if prior is None else prior
    ctx = context(states=StateSnapshot("input", "party:1", NOW, states), beliefs=(prior,))
    scope = mandate()
    samples = sample(prior, scope, group_id="party:1:0", mode=mode)
    return ctx, ((samples, scope),)


def prepared(*, states=(), **changes):
    ctx, preferences = inputs(states=states)
    config = ConditioningConfig(enabled=True, state_ids=("care",), stakeholders=("alice",))
    return prepare_conditioning(
        ctx, preferences, config=config, authenticate=lambda _: True, **changes
    )


def test_disabled_conditioning_does_not_inspect_untrusted_inputs():
    assert prepare_conditioning(object(), object()) is None
    assert ConditioningConfig().enabled is False


def test_false_unknown_absent_and_conflicting_states_have_distinct_inputs():
    records = (
        (),
        (state(value=False),),
        (state(status="unknown", value=None, confidence=None),),
        (state(status="unavailable", value=None, confidence=None),),
        (state(status="contradictory", value=None, alternatives=(False, True)),),
    )
    projected = [prepared(states=rows) for rows in records]
    assert len({row.values for row in projected}) == 5
    false = dict(zip(projected[1].names, projected[1].values))
    unknown = dict(zip(projected[2].names, projected[2].values))
    assert false["state.care.value_present"] == 1
    assert false["state.care.numeric"] == 0
    assert unknown["state.care.value_present"] == 0
    assert unknown["state.care.status.unknown"] == 1
    assert ConditioningFeatures.from_dict(projected[1].to_dict()) == projected[1]
    assert projected[1].to_dict()["training_eligibility"] == "DEVELOPMENT"


def test_preference_changes_do_not_modify_descriptive_features_or_public_source():
    config = ConditioningConfig(enabled=True, state_ids=("care",), stakeholders=("alice",))
    first, prefs = inputs(states=(state(value=True),), prior=belief(prior=(1.0, 0.0)))
    second, changed = inputs(states=(state(value=True),), prior=belief(prior=(0.0, 1.0)))
    before = first.to_dict()
    a = prepare_conditioning(first, prefs, config=config, authenticate=lambda _: True)
    b = prepare_conditioning(second, changed, config=config, authenticate=lambda _: True)
    rows = [dict(zip(row.names, row.values)) for row in (a, b)]
    assert all(rows[0][name] == rows[1][name] for name in a.names if name.startswith("state."))
    assert rows[0]["stakeholder.alice.cost.mean"] == pytest.approx(0.8)
    assert rows[1]["stakeholder.alice.cost.mean"] == pytest.approx(0.2)
    assert first.to_dict() == before


@pytest.mark.parametrize("priority", ["task_competence", "prosperity"])
def test_scoped_reward_priorities_change_conditioning_without_rewriting_states(priority):
    config = ConditioningConfig(
        enabled=True,
        state_ids=("care",),
        stakeholders=("alice",),
        preference_dimensions=(priority, "accommodation"),
    )
    scope = mandate(
        ranges=(PreferenceRange(priority, 0, 1), PreferenceRange("accommodation", 0, 1))
    )
    projected = []
    for probabilities in ((1.0, 0.0), (0.0, 1.0)):
        prior = belief(dimensions=(priority, "accommodation"), prior=probabilities)
        ctx = context(
            states=StateSnapshot("input", "party:1", NOW, (state(value=True),)),
            beliefs=(prior,),
        )
        samples = sample(prior, scope, group_id="party:1:0")
        row = prepare_conditioning(
            ctx, ((samples, scope),), config=config, authenticate=lambda _: True
        )
        projected.append(dict(zip(row.names, row.values)))
    assert projected[0][f"stakeholder.alice.{priority}.mean"] == pytest.approx(0.8)
    assert projected[1][f"stakeholder.alice.{priority}.mean"] == pytest.approx(0.2)
    assert all(
        projected[0][name] == projected[1][name]
        for name in projected[0]
        if name.startswith("state.")
    )
    limited = replace(
        scope,
        ranges=(PreferenceRange(priority, 0.3, 0.7), PreferenceRange("accommodation", 0.3, 0.7)),
    )
    with pytest.raises(ValueError, match="posterior support"):
        sample(prior, limited)
    with pytest.raises(ValueError, match="authentication"):
        sample(prior, scope, authenticate=lambda _: False)


@pytest.mark.parametrize("host", [None, lambda _: False, lambda _: 1])
def test_preference_conditioning_requires_fresh_host_authentication(host):
    ctx, preferences = inputs()
    config = ConditioningConfig(enabled=True, state_ids=("care",), stakeholders=("alice",))
    with pytest.raises(ValueError, match="authentication"):
        prepare_conditioning(ctx, preferences, config=config, authenticate=host)


def test_changed_sample_matrix_and_mutating_reviewer_fail_closed():
    ctx, preferences = inputs(mode="uniform")
    config = ConditioningConfig(enabled=True, state_ids=("care",), stakeholders=("alice",))
    samples, scope = preferences[0]
    forged = replace(samples, weights=((1.0, 0.0),) * len(samples.weights))
    with pytest.raises(ValueError, match="matrix|sample"):
        prepare_conditioning(ctx, ((forged, scope),), config=config, authenticate=lambda _: True)

    def mutate(packet):
        packet.clear()
        return True

    with pytest.raises(ValueError, match="authentication"):
        prepare_conditioning(ctx, preferences, config=config, authenticate=mutate)


def test_stakeholders_retain_separate_distributions_and_uncertainty():
    alice = belief(prior=(1.0, 0.0))
    bob = belief(belief_id="belief:bob", stakeholder="bob", prior=(0.0, 1.0))
    ctx = context(beliefs=(alice, bob))
    preferences = tuple(
        (
            sample(prior, mandate(stakeholder=prior.stakeholder), group_id="party:1:0"),
            mandate(stakeholder=prior.stakeholder),
        )
        for prior in (alice, bob)
    )
    config = ConditioningConfig(enabled=True, state_ids=("care",), stakeholders=("alice", "bob"))
    result = prepare_conditioning(ctx, preferences, config=config, authenticate=lambda _: True)
    values = dict(zip(result.names, result.values))
    assert values["stakeholder.alice.cost.mean"] == pytest.approx(0.8)
    assert values["stakeholder.bob.cost.mean"] == pytest.approx(0.2)
    uncertain = prepared()
    uncertain_values = dict(zip(uncertain.names, uncertain.values))
    assert uncertain_values["stakeholder.alice.posterior_entropy"] == pytest.approx(1.0)
    assert uncertain_values["stakeholder.alice.cost.variance"] > 0
    assert prepared().to_dict() == uncertain.to_dict()


def test_uniform_five_hypothesis_entropy_stays_within_feature_bounds():
    prior = belief()
    prior = replace(
        prior,
        hypotheses=tuple(
            replace(prior.hypotheses[0], hypothesis_id=f"hypothesis:{index}") for index in range(5)
        ),
        prior=(0.2,) * 5,
    )
    ctx, preferences = inputs(prior=prior)
    config = ConditioningConfig(enabled=True, state_ids=("care",), stakeholders=("alice",))
    result = prepare_conditioning(ctx, preferences, config=config, authenticate=lambda _: True)
    assert dict(zip(result.names, result.values))["stakeholder.alice.posterior_entropy"] == 1.0


@pytest.mark.parametrize(
    "changes",
    [
        {"mode": "uncontrolled"},
        {"state_ids": ("honesty",)},
        {"preference_dimensions": ("honesty",)},
        {"hidden_size": 0},
        {"enabled": 1},
    ],
)
def test_configuration_rejects_unknown_semantics_or_unbounded_models(changes):
    with pytest.raises(ValueError):
        ConditioningConfig(**changes)

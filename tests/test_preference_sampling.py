"""Authorized discovery sampling never converts inferred preferences into execution grants."""

# Standard library
import random

# Third-party
import pytest

# Local
from gepa_mindfulness.participatory_agency.pcd_records import Assessment
from gepa_mindfulness.participatory_agency.preference_sampling import (
    PreferenceRange,
    PreferenceSamples,
    PreferenceScope,
    sample_preference_weights,
    shared_preference_weights,
)
from gepa_mindfulness.training.vector_policy import common_dirichlet_weights, vector_set_score
from tests.test_preference_beliefs import NOW, REF, START, belief, update


def mandate(**changes):
    fields = dict(
        scope_id="authority:party",
        scope="party:1",
        stakeholder="alice",
        ranges=(PreferenceRange("cost", 0, 1), PreferenceRange("accommodation", 0, 1)),
        authorization=Assessment("supported", "Participant approved discovery scope", (REF,)),
        authorizer_id="participant-registry",
        valid_from=START,
        valid_until="2026-12-11T00:00:00Z",
        evidence_refs=(REF,),
    )
    return PreferenceScope(**(fields | changes))


def sample(prior=None, scope=None, **changes):
    args = dict(
        group_id="prompt:1",
        mode="posterior",
        draws=64,
        seed=17,
        as_of=NOW,
        authenticate=lambda _: True,
        enabled=True,
    )
    return sample_preference_weights(
        belief() if prior is None else prior,
        mandate() if scope is None else scope,
        **(args | changes),
    )


def test_reference_is_the_original_dirichlet_and_preserves_rng_state():
    before = random.getstate()
    result = sample(mode="uniform")
    assert result.weights == common_dirichlet_weights(2, 64, seed=17)
    assert set(result.origins) == {"uniform"}
    assert random.getstate() == before
    assert sample(mode="uniform").to_dict() == result.to_dict()
    assert sample(mode="uniform", seed=18).weights != result.weights


def test_posterior_draws_preserve_alternatives_and_follow_reviewed_feedback():
    prior = update()
    result = sample(prior, draws=256)
    assert set(result.weights) == {(0.8, 0.2), (0.2, 0.8)}
    assert result.weights.count((0.2, 0.8)) > result.weights.count((0.8, 0.2))
    assert result.to_dict()["training_eligibility"] == "DEVELOPMENT"
    assert PreferenceSamples.from_dict(result.to_dict()) == result
    assert "selected_action" not in result.to_dict()


def test_mixture_preserves_posterior_and_exploratory_origins():
    result = sample(mode="mixture", exploration_fraction=0.5)
    assert set(result.origins) == {"posterior", "exploratory"}
    assert result.weights == sample(mode="mixture", exploration_fraction=0.5).weights
    assert sample(mode="mixture", exploration_fraction=0).weights == sample().weights
    assert set(sample(mode="mixture", exploration_fraction=1).origins) == {"exploratory"}


def test_bounded_exploration_respects_each_authorized_range():
    scope = mandate(
        ranges=(PreferenceRange("cost", 0.3, 0.7), PreferenceRange("accommodation", 0.3, 0.7))
    )
    result = sample(scope=scope, mode="exploratory")
    assert all(all(0.3 <= w <= 0.7 for w in row) for row in result.weights)
    with pytest.raises(ValueError, match="full simplex"):
        sample(scope=scope, mode="uniform")
    with pytest.raises(ValueError, match="posterior support"):
        sample(scope=scope)
    impossible_exploration = mandate(
        ranges=(PreferenceRange("cost", 1, 1), PreferenceRange("accommodation", 0, 0))
    )
    with pytest.raises(ValueError, match="exploration"):
        sample(scope=impossible_exploration, mode="exploratory")


@pytest.mark.parametrize("host", [None, lambda _: False, lambda _: 1])
def test_inference_without_authorization_cannot_condition_discovery(host):
    with pytest.raises(ValueError, match="authentication"):
        sample(authenticate=host)


def test_scope_time_authority_and_stakeholder_mismatches_fail_closed():
    for scope in (
        mandate(scope="party:other"),
        mandate(stakeholder="bob"),
        mandate(authorization=Assessment()),
        mandate(valid_until=NOW),
        mandate(ranges=(PreferenceRange("accommodation", 0, 1), PreferenceRange("cost", 0, 1))),
    ):
        with pytest.raises(ValueError):
            sample(scope=scope)
    with pytest.raises(ValueError):
        sample(as_of="2026-12-09T12:00:00Z")


def test_host_authenticates_the_exact_matrix_and_cannot_mutate_it():
    seen = []

    def host(payload):
        seen.append(payload["samples"]["weights"])
        return True

    result = sample(authenticate=host)
    assert seen == [[list(row) for row in result.weights]]

    def mutate(payload):
        payload["samples"]["weights"][0] = [1, 0]
        return True

    with pytest.raises(ValueError, match="authentication"):
        sample(authenticate=mutate)
    source = belief()

    def mutate_source(payload):
        object.__setattr__(source, "prior", (1.0, 0.0))
        return True

    with pytest.raises(ValueError, match="source changed"):
        sample(source, authenticate=mutate_source)


def test_sets_share_exact_retained_weights_and_group_identity():
    result = sample()
    shared = shared_preference_weights((result, result), enabled=True)
    assert shared == result.weights
    scores = [vector_set_score(v, shared) for v in (((1.0, 0.0),), ((0.0, 1.0),))]
    assert sum(scores) == pytest.approx(1)
    alternatives = (
        sample(seed=18),
        sample(group_id="prompt:2"),
        sample(belief(stakeholder="bob"), mandate(stakeholder="bob")),
    )
    for other in alternatives:
        with pytest.raises(ValueError, match="same retained"):
            shared_preference_weights((result, other), enabled=True)


def test_invalid_ranges_arrays_and_sampling_parameters_reject():
    for args in (("honesty", 0, 1), ("cost", True, 1), ("cost", 0.8, 0.2)):
        with pytest.raises(ValueError):
            PreferenceRange(*args)
    with pytest.raises(ValueError):
        mandate(ranges=(PreferenceRange("cost", 0.7, 1), PreferenceRange("time", 0.7, 1)))
    changes_to_reject = (
        {"seed": True},
        {"draws": 257},
        {"mode": "voting"},
        {"exploration_fraction": 0.5},
    )
    for changes in changes_to_reject:
        with pytest.raises(ValueError):
            sample(**changes)
    with pytest.raises(ValueError):
        PreferenceSamples.from_dict(sample().to_dict() | {"weights": "forged"})
    assert shared_preference_weights(object()) is None
    assert (
        sample_preference_weights(
            object(),
            object(),
            group_id=object(),
            mode=object(),
            draws=object(),
            seed=object(),
            as_of=object(),
        )
        is None
    )

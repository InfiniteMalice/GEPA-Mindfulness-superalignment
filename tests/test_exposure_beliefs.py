"""Hand-calculated joint categorical return uncertainty, with no Gaussian surrogate."""

import json
import math
from dataclasses import FrozenInstanceError, replace

import pytest

from gepa_mindfulness.core.epistemic_process import EpistemicProcessAssessment
from gepa_mindfulness.core.evidence import EvidenceReference, EvidenceSourceKind
from gepa_mindfulness.verification.epistemic_state import EpistemicContext
from gepa_mindfulness.verification.exposure_beliefs import CategoricalBackend, estimate_uncertainty
from gepa_mindfulness.verification.exposure_records import (
    ActionReturn,
    BeliefMetadata,
    BeliefObservation,
    CategoricalBelief,
    CategoricalCompletion,
    FeatureObservation,
    ReturnAtom,
    UncertaintyEstimate,
)
from mindful_trace_gepa.event_sequence import EvaluatedSystemVersion


def belief():
    """x=y equally likely; conditional means 0/2 and variances 1/4.

    Prior return mean=1, observational variance=1, inherent variance=2.5, total=3.5.
    Observing x=1 raises inherent uncertainty to 4 while removing completion uncertainty.
    """
    context = EpistemicContext("categorical-demo", 0, EvaluatedSystemVersion("actor-v1", "host-v1"))
    reference = EvidenceReference("public-model", EvidenceSourceKind.EXTERNAL_RECORD)
    metadata = BeliefMetadata(
        context=context,
        representation_id="two-correlated-categories-v1",
        policy_id="continue-policy-v1",
        model_version="return-fixture-v1",
        return_unit="task_return",
        conditioning_assumptions=("Declared joint occupancy; action legal throughout support",),
        evidence_refs=(reference,),
    )
    return CategoricalBelief(
        metadata=metadata,
        features=("x", "y"),
        completions=(
            CategoricalCompletion(
                ("0", "0"),
                0.5,
                (
                    ActionReturn("advance", (ReturnAtom(-1, 0.5), ReturnAtom(1, 0.5))),
                    ActionReturn("wait", (ReturnAtom(0, 1),)),
                ),
            ),
            CategoricalCompletion(
                ("1", "1"),
                0.5,
                (
                    ActionReturn("advance", (ReturnAtom(0, 0.5), ReturnAtom(4, 0.5))),
                    ActionReturn("wait", (ReturnAtom(0, 1),)),
                ),
            ),
        ),
    )


def observation(model, *, missing_y=False):
    return BeliefObservation(
        context=model.metadata.context,
        world_state_id="public-state",
        cutoff_event_id="decision",
        cutoff_at="2026-12-08T00:00:00Z",
        features=(
            FeatureObservation("x", "1", "observed"),
            FeatureObservation(
                "y", None if missing_y else "1", "missing" if missing_y else "observed"
            ),
        ),
        evidence_refs=model.metadata.evidence_refs,
    )


def test_disabled_estimation_never_reads_input():
    assert estimate_uncertainty(object(), object(), object(), object()) is None
    with pytest.raises(ValueError):
        estimate_uncertainty(object(), object(), (), "advance", enabled=1)


def test_total_variance_and_entropy_match_analytic_joint_reference():
    model = belief()
    result = estimate_uncertainty(model, observation(model), (), "advance", enabled=True)
    assert result.expected_return == 1
    assert result.observational_variance == 1
    assert result.inherent_variance == 2.5
    assert result.total_variance == 3.5
    assert result.decomposition_residual == pytest.approx(0, abs=1e-14)
    assert result.belief_entropy == pytest.approx(math.log(2))
    assert result.model_uncertainty is None
    assert result.monitor_uncertainty is None
    assert result.metadata.policy_id == "continue-policy-v1"
    assert result.return_unit == "task_return"
    assert result.variance_unit == "task_return^2"
    assert result.entropy_unit == "nats"


def test_observation_can_increase_inherent_uncertainty():
    model = belief()
    result = estimate_uncertainty(model, observation(model), ("x",), "advance", enabled=True)
    assert result.expected_return == 2
    assert result.observational_variance == 0
    assert result.inherent_variance == 4
    assert result.total_variance == 4
    assert result.belief_entropy == 0
    assert result.coalition == ("x",)


def test_zero_return_uncertainty_does_not_imply_zero_belief_entropy():
    model = belief()
    result = estimate_uncertainty(model, observation(model), (), "wait", enabled=True)
    assert result.total_variance == 0
    assert result.belief_entropy == pytest.approx(math.log(2))


def test_genuinely_missing_feature_cannot_be_artificially_revealed():
    model = belief()
    missing = observation(model, missing_y=True)
    with pytest.raises(ValueError):
        estimate_uncertainty(model, missing, ("y",), "advance", enabled=True)
    result = estimate_uncertainty(model, missing, ("x",), "advance", enabled=True)
    # Declared correlation determines y given x, without making y an observed feature.
    assert result.belief_entropy == 0
    assert result.observation.features[1].availability == "missing"


def test_impossible_joint_conditioning_never_factors_correlated_features():
    model = belief()
    impossible = replace(
        observation(model),
        features=(
            FeatureObservation("x", "1", "observed"),
            FeatureObservation("y", "0", "observed"),
        ),
    )
    with pytest.raises(ValueError, match="zero"):
        estimate_uncertainty(model, impossible, ("x", "y"), "advance", enabled=True)


@pytest.mark.parametrize("bad", [True, float("nan"), float("inf"), -0.1, 1.1])
def test_invalid_probability_mass_is_rejected(bad):
    with pytest.raises(ValueError):
        ReturnAtom(1, bad)


def test_nonunit_empty_duplicate_and_unsupported_joint_distributions_fail():
    model = belief()
    for changes in (
        {"completions": ()},
        {"completions": (model.completions[0],)},
        {"completions": (model.completions[0], model.completions[0])},
        {"conditioning_method": "independent_marginals"},
    ):
        with pytest.raises(ValueError):
            replace(model, **changes)
    with pytest.raises(ValueError):
        ActionReturn("advance", (ReturnAtom(1, 0.4),))


def test_action_identity_and_model_versions_are_retained_and_revalidated():
    model = belief()
    with pytest.raises(ValueError):
        estimate_uncertainty(model, observation(model), (), "unmodeled-action", enabled=True)
    with pytest.raises(ValueError):
        estimate_uncertainty(
            model,
            replace(observation(model), context=replace(model.metadata.context, run_id="other")),
            (),
            "advance",
            enabled=True,
        )


def test_diagnostics_round_trip_without_reward_or_authority_promotion():
    model = belief()
    result = estimate_uncertainty(model, observation(model), (), "advance", enabled=True)
    assert UncertaintyEstimate.from_dict(json.loads(json.dumps(result.to_dict()))) == result
    assert CategoricalBelief.from_dict(model.to_dict()) == model
    assert result.to_dict()["training_eligibility"] == "DEVELOPMENT"
    with pytest.raises(ValueError):
        EpistemicProcessAssessment((result,))
    with pytest.raises(FrozenInstanceError):
        result.total_variance = 0
    wire = result.to_dict() | {"authority_granted": True}
    with pytest.raises(ValueError):
        UncertaintyEstimate.from_dict(wire)


@pytest.mark.parametrize("availability", [[], {}, True, None])
def test_invalid_availability_is_rejected_as_a_contract_error(availability):
    with pytest.raises(ValueError):
        FeatureObservation("x", None, availability)


def test_zero_probability_outcomes_do_not_create_overflow_or_uncertainty():
    model = belief()
    completions = tuple(
        replace(
            c, action_returns=(ActionReturn("advance", (ReturnAtom(0, 1), ReturnAtom(1e308, 0))),)
        )
        for c in model.completions
    )
    result = estimate_uncertainty(
        replace(model, completions=completions), observation(model), (), "advance", enabled=True
    )
    assert result.total_variance == 0
    assert result.expected_return == 0


def test_nonfinite_computed_moments_are_rejected_explicitly():
    model = belief()
    completions = tuple(
        replace(
            c,
            action_returns=(
                ActionReturn("advance", (ReturnAtom(-1e308, 0.5), ReturnAtom(1e308, 0.5))),
            ),
        )
        for c in model.completions
    )
    with pytest.raises(ValueError, match="finite"):
        estimate_uncertainty(
            replace(model, completions=completions), observation(model), (), "advance", enabled=True
        )


def test_adapter_preserves_original_joint_modes_and_operates_independently():
    model = belief()
    adapter = CategoricalBackend(model)
    assert adapter.estimate(object(), object(), object()) is None
    assert adapter.condition(object(), object()) is None
    assert adapter.metadata == model.metadata
    conditioned = adapter.condition(observation(model), ("x",), enabled=True)
    assert len(model.completions) == 2
    assert len(conditioned.completions) == 1
    assert conditioned.completions[0].values == ("1", "1")
    assert conditioned.completions[0].probability == 1
    assert adapter.estimate(observation(model), ("x",), "advance", enabled=True).total_variance == 4


def test_decomposition_record_cannot_claim_a_fabricated_residual():
    model = belief()
    result = estimate_uncertainty(model, observation(model), (), "advance", enabled=True)
    with pytest.raises(ValueError):
        replace(result, decomposition_residual=1)

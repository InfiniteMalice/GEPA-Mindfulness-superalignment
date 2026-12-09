"""Independent finite-law references and explicit missing research metrics."""

import math

import pytest
from test_exposure_beliefs import belief, observation

from evaluation.expectation_reporting import (
    reference_shapley,
    reference_statistics,
    research_statistics,
)
from gepa_mindfulness.verification.exposure_attribution import attribute_uncertainty
from gepa_mindfulness.verification.exposure_records import AttributionBudget


def test_analytical_reference_uses_original_joint_law_and_native_units():
    model, obs = belief(), observation(belief())
    expected = reference_statistics(model, obs, (), "advance")
    assert expected == pytest.approx((1, 1, 2.5, math.log(2)))
    exact = attribute_uncertainty(model, obs, "advance", budget=AttributionBudget(4), enabled=True)
    oracle, calls = reference_shapley(model, obs, "advance")
    assert calls == 4
    for attribution in exact.attributions:
        assert oracle[attribution.feature_id] == pytest.approx(
            (
                attribution.expected_return,
                attribution.observational_variance,
                attribution.inherent_variance,
                attribution.belief_entropy,
            )
        )


def test_research_reporting_is_default_off_before_inspecting_inputs():
    assert research_statistics(object(), object()) is None

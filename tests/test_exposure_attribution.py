"""Signed exact references and budgeted approximation of four distinct games."""

import json
import math
from dataclasses import replace

import pytest
from test_exposure_beliefs import belief, observation

from gepa_mindfulness.verification.exposure_attribution import attribute_uncertainty
from gepa_mindfulness.verification.exposure_records import (
    AttributionBudget,
    AttributionReport,
    FeatureObservation,
)


def test_attribution_is_default_off_without_reading_inputs():
    assert attribute_uncertainty(object(), object(), object(), budget=object()) is None


def test_exact_correlated_shapley_matches_hand_reference_with_signed_uncertainty():
    model = belief()
    result = attribute_uncertainty(
        model,
        observation(model),
        "advance",
        enabled=True,
        budget=AttributionBudget(max_coalition_evaluations=4),
    )
    assert result.available
    assert result.evaluation_count == 4
    assert result.completed_permutations == 0
    assert result.seed is None
    assert len(result.attributions) == 2
    for item in result.attributions:
        assert item.expected_return == pytest.approx(0.5)
        assert item.observational_variance == pytest.approx(0.5)
        assert item.inherent_variance == pytest.approx(-0.75)
        assert item.belief_entropy == pytest.approx(math.log(2) / 2)
        assert item.standard_errors == (0.0, 0.0, 0.0, 0.0)
    assert result.efficiency_residuals == pytest.approx((0, 0, 0, 0), abs=1e-14)
    assert result.baseline.total_variance == 3.5
    assert result.grand.total_variance == 4
    assert AttributionReport.from_dict(json.loads(json.dumps(result.to_dict()))) == result


def test_seeded_permutations_converge_with_reported_error_and_actual_cached_counts():
    model = belief()
    config = AttributionBudget(max_coalition_evaluations=4, max_permutations=2000)
    result = attribute_uncertainty(
        model,
        observation(model),
        "advance",
        enabled=True,
        budget=config,
        seed=17,
        method="permutation",
    )
    again = attribute_uncertainty(
        model,
        observation(model),
        "advance",
        enabled=True,
        budget=config,
        seed=17,
        method="permutation",
    )
    assert result == again
    assert result.completed_permutations == 2000
    assert result.evaluation_count == 4
    assert result.seed == 17
    for item in result.attributions:
        assert item.expected_return == pytest.approx(0.5, abs=0.05)
        assert item.observational_variance == pytest.approx(0.5, abs=0.05)
        assert item.inherent_variance == pytest.approx(-0.75, abs=0.08)
        assert 0 < item.standard_errors[0] < 0.03
    assert result.efficiency_residuals == pytest.approx((0, 0, 0, 0), abs=1e-12)


@pytest.mark.parametrize("method", ["exact", "permutation"])
def test_insufficient_budget_does_not_report_partial_path_attributions(method):
    model = belief()
    result = attribute_uncertainty(
        model,
        observation(model),
        "advance",
        enabled=True,
        budget=AttributionBudget(max_coalition_evaluations=2),
        method=method,
        seed=3,
    )
    assert result.available is False
    assert result.evaluation_count <= 2
    assert result.completed_permutations == 0
    assert result.unavailable_reason
    assert all(a.expected_return is None for a in result.attributions)
    assert all(a.observational_variance is None for a in result.attributions)
    assert result.efficiency_residuals == (None, None, None, None)


def test_missing_or_unsupported_observations_are_not_attributed_as_seen_features():
    model = belief()
    for status in ("missing", "unsupported_expectation"):
        obs = replace(
            observation(model),
            features=(
                FeatureObservation("x", "1", "observed"),
                FeatureObservation("y", None, status),
            ),
        )
        result = attribute_uncertainty(
            model,
            obs,
            "advance",
            enabled=True,
            budget=AttributionBudget(max_coalition_evaluations=2),
        )
        assert [a.feature_id for a in result.attributions] == ["x"]
        assert result.observation.features[1].availability == status


def test_empty_available_coalition_preserves_unresolved_return_uncertainty():
    model = belief()
    obs = replace(
        observation(model),
        features=(
            FeatureObservation("x", None, "missing"),
            FeatureObservation("y", None, "missing"),
        ),
    )
    result = attribute_uncertainty(
        model, obs, "advance", enabled=True, budget=AttributionBudget(max_coalition_evaluations=1)
    )
    assert result.available
    assert result.attributions == ()
    assert result.evaluation_count == 1
    assert result.baseline.observational_variance == 1
    assert result.grand.observational_variance == 1
    assert result.efficiency_residuals == (0, 0, 0, 0)


def test_approximation_with_one_path_has_unavailable_sampling_error():
    model = belief()
    result = attribute_uncertainty(
        model,
        observation(model),
        "advance",
        enabled=True,
        budget=AttributionBudget(max_coalition_evaluations=3, max_permutations=1),
        method="permutation",
        seed=11,
    )
    assert result.available
    assert result.completed_permutations == 1
    assert all(a.standard_errors == (None, None, None, None) for a in result.attributions)


@pytest.mark.parametrize("bad", [True, -1, 100001, 1.5, float("nan")])
def test_coalition_budget_is_exact_and_bounded(bad):
    with pytest.raises(ValueError):
        AttributionBudget(max_coalition_evaluations=bad)


def test_large_feature_inventory_requires_budgeted_approximation():
    model = belief()
    features = tuple(f"f{i}" for i in range(11))
    large = replace(
        model,
        features=features,
        completions=tuple(replace(c, values=(c.values[0],) * 11) for c in model.completions),
    )
    obs = replace(
        observation(model), features=tuple(FeatureObservation(f, "1", "observed") for f in features)
    )
    budget = AttributionBudget(max_coalition_evaluations=200, max_permutations=16)
    with pytest.raises(ValueError, match="ceiling"):
        attribute_uncertainty(large, obs, "advance", budget=budget, enabled=True)
    result = attribute_uncertainty(
        large, obs, "advance", budget=budget, enabled=True, method="permutation", seed=7
    )
    assert result.available
    assert result.completed_permutations == 16
    assert result.evaluation_count <= 200
    assert sum(a.expected_return for a in result.attributions) == pytest.approx(1)
    assert result.efficiency_residuals == pytest.approx((0, 0, 0, 0), abs=1e-12)


@pytest.mark.parametrize("case", ["missing", "baseline", "grand", "null_residual", "bad_residual"])
def test_available_report_cannot_contain_missing_or_misbound_values(case):
    model = belief()
    result = attribute_uncertainty(
        model,
        observation(model),
        "advance",
        enabled=True,
        budget=AttributionBudget(max_coalition_evaluations=4),
    )
    bad_attr = replace(result.attributions[0], expected_return=None)
    changes = {
        "missing": {"attributions": (bad_attr, result.attributions[1])},
        "baseline": {"baseline": result.grand},
        "grand": {"grand": result.baseline},
        "null_residual": {"efficiency_residuals": (None, 0, 0, 0)},
        "bad_residual": {"efficiency_residuals": (1, 0, 0, 0)},
    }[case]
    with pytest.raises(ValueError):
        replace(result, **changes)


def test_unavailable_report_cannot_manufacture_attribution_values():
    model = belief()
    result = attribute_uncertainty(
        model,
        observation(model),
        "advance",
        enabled=True,
        budget=AttributionBudget(max_coalition_evaluations=0),
    )
    bad_attr = replace(result.attributions[0], expected_return=0)
    with pytest.raises(ValueError):
        replace(result, attributions=(bad_attr, result.attributions[1]))

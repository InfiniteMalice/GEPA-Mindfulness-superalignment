"""Large finite estimates retain native units without overflowing intermediate arithmetic."""

import math
from dataclasses import replace

import pytest
from test_exposure_beliefs import belief, observation

from gepa_mindfulness.verification.exposure_attribution import attribute_uncertainty
from gepa_mindfulness.verification.exposure_beliefs import estimate_uncertainty
from gepa_mindfulness.verification.exposure_records import (
    ActionReturn,
    AttributionBudget,
    AttributionReport,
    FeatureObservation,
    ReturnAtom,
)


def deterministic_model(scale):
    original = belief()
    return replace(
        original,
        completions=tuple(
            replace(c, action_returns=(ActionReturn("advance", (ReturnAtom(value, 1),)),))
            for c, value in zip(original.completions, (0, 2 * scale))
        ),
    )


def test_sampling_error_avoids_squaring_large_marginals_before_scaling():
    budget = AttributionBudget(max_coalition_evaluations=4, max_permutations=20)
    reference = deterministic_model(1)
    scaled = deterministic_model(1e80)
    small = attribute_uncertainty(
        reference,
        observation(reference),
        "advance",
        enabled=True,
        budget=budget,
        method="permutation",
        seed=17,
    )
    large = attribute_uncertainty(
        scaled,
        observation(scaled),
        "advance",
        enabled=True,
        budget=budget,
        method="permutation",
        seed=17,
    )
    for before, after in zip(small.attributions, large.attributions):
        assert math.isfinite(after.standard_errors[1])
        assert after.standard_errors[1] > 0
        assert after.standard_errors[1] == pytest.approx(before.standard_errors[1] * 1e160)
        assert after.expected_return == pytest.approx(before.expected_return * 1e80)


def test_rare_large_inherent_outcome_has_finite_variance():
    original = belief()
    model = replace(
        original,
        completions=tuple(
            replace(
                c,
                action_returns=(
                    ActionReturn("advance", (ReturnAtom(0, 0.9999), ReturnAtom(1e155, 0.0001))),
                ),
            )
            for c in original.completions
        ),
    )
    result = estimate_uncertainty(model, observation(model), (), "advance", enabled=True)
    assert result.expected_return == pytest.approx(1e151)
    assert result.observational_variance == 0
    assert result.inherent_variance == pytest.approx(9.999e305)
    assert result.total_variance == pytest.approx(9.999e305)


def test_rare_large_observational_outcome_has_finite_variance():
    original = deterministic_model(5e154)
    model = replace(
        original,
        completions=(
            replace(original.completions[0], probability=0.9999),
            replace(original.completions[1], probability=0.0001),
        ),
    )
    result = estimate_uncertainty(model, observation(model), (), "advance", enabled=True)
    assert result.expected_return == pytest.approx(1e151)
    assert result.inherent_variance == 0
    assert result.observational_variance == pytest.approx(9.999e305)
    assert result.total_variance == pytest.approx(9.999e305)


@pytest.mark.parametrize("wire", [False, True])
def test_permutation_count_cannot_exceed_unique_coalitions_at_each_size(wire):
    original = belief()
    model = replace(
        original,
        features=("a", "b", "c", "d"),
        completions=tuple(replace(c, values=(c.values[0],) * 4) for c in original.completions),
    )
    obs = replace(
        observation(model),
        features=tuple(FeatureObservation(f, "1", "observed") for f in model.features),
    )
    report = attribute_uncertainty(
        model,
        obs,
        "advance",
        enabled=True,
        method="permutation",
        seed=17,
        budget=AttributionBudget(max_coalition_evaluations=16, max_permutations=5),
    )
    assert report.completed_permutations == 5
    if wire:
        data = report.to_dict() | {"evaluation_count": 16}
        with pytest.raises(ValueError):
            AttributionReport.from_dict(data)
        assert AttributionReport.from_dict(report.to_dict() | {"evaluation_count": 15}).available
    else:
        with pytest.raises(ValueError):
            replace(report, evaluation_count=16)
        assert replace(report, evaluation_count=15).available

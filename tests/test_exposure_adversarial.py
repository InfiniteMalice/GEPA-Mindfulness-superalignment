"""Contradictory computation telemetry and off-support numerical traps fail safely."""

from dataclasses import replace

import pytest
from test_exposure_beliefs import belief, observation

from gepa_mindfulness.verification.exposure_attribution import attribute_uncertainty
from gepa_mindfulness.verification.exposure_beliefs import estimate_uncertainty
from gepa_mindfulness.verification.exposure_records import (
    ActionReturn,
    AttributionBudget,
    AttributionReport,
    ReturnAtom,
)


@pytest.mark.parametrize("wire", [False, True])
@pytest.mark.parametrize(
    "changes",
    [
        {"evaluation_count": 0},
        {"evaluation_count": 3},
        {"budget": AttributionBudget(max_coalition_evaluations=4, exact_feature_limit=1)},
        {"method": "permutation", "seed": 0, "completed_permutations": 0},
        {"method": "permutation", "seed": 0, "completed_permutations": 1, "evaluation_count": 2},
    ],
)
def test_available_attribution_requires_method_consistent_computation(changes, wire):
    model = belief()
    report = attribute_uncertainty(
        model,
        observation(model),
        "advance",
        enabled=True,
        budget=AttributionBudget(max_coalition_evaluations=4),
    )
    with pytest.raises(ValueError):
        if wire:
            data = report.to_dict()
            data.update(
                {
                    key: value.to_dict() if hasattr(value, "to_dict") else value
                    for key, value in changes.items()
                }
            )
            AttributionReport.from_dict(data)
        else:
            replace(report, **changes)


def test_zero_mass_completion_cannot_invalidate_positive_support_moments():
    model = belief()
    model = replace(
        model,
        completions=(
            replace(
                model.completions[0],
                probability=0,
                action_returns=(
                    ActionReturn("advance", (ReturnAtom(-1e308, 0.5), ReturnAtom(1e308, 0.5))),
                ),
            ),
            replace(
                model.completions[1],
                probability=1,
                action_returns=(ActionReturn("advance", (ReturnAtom(3, 1),)),),
            ),
        ),
    )
    without_zero = replace(model, completions=(model.completions[1],))
    actual = estimate_uncertainty(model, observation(model), (), "advance", enabled=True)
    expected = estimate_uncertainty(without_zero, observation(model), (), "advance", enabled=True)
    assert actual == expected
    assert actual.expected_return == 3
    assert actual.total_variance == 0

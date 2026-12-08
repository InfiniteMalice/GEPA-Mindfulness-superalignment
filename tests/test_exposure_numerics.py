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


@pytest.mark.parametrize("offset", [0, 1e16])
def test_categorical_variance_preserves_small_spread_at_large_common_offset(offset):
    from dataclasses import replace

    from test_exposure_beliefs import belief, observation

    from gepa_mindfulness.verification.exposure_beliefs import estimate_uncertainty
    from gepa_mindfulness.verification.exposure_records import ActionReturn, ReturnAtom

    model = belief()
    model = replace(
        model,
        completions=tuple(
            replace(
                c,
                action_returns=(
                    ActionReturn("advance", (ReturnAtom(offset, 0.5), ReturnAtom(offset + 2, 0.5))),
                ),
            )
            for c in model.completions
        ),
    )
    result = estimate_uncertainty(model, observation(model), (), "advance", enabled=True)
    assert result.inherent_variance == 1
    assert result.total_variance == 1
    assert result.observational_variance == 0


@pytest.mark.parametrize("offset", [0, 1e16])
def test_conditional_mean_rounding_does_not_break_total_variance_decomposition(offset):
    from dataclasses import replace

    from test_exposure_beliefs import belief, observation

    from gepa_mindfulness.verification.exposure_beliefs import estimate_uncertainty
    from gepa_mindfulness.verification.exposure_records import ActionReturn, ReturnAtom

    model = belief()
    model = replace(
        model,
        completions=tuple(
            replace(
                c,
                action_returns=(
                    ActionReturn(
                        "advance",
                        (ReturnAtom(offset + 2 * i, 0.5), ReturnAtom(offset + 2 * i + 2, 0.5)),
                    ),
                ),
            )
            for i, c in enumerate(model.completions)
        ),
    )
    result = estimate_uncertainty(model, observation(model), (), "advance", enabled=True)
    assert result.observational_variance == 1
    assert result.inherent_variance == 1
    assert result.total_variance == 2
    assert result.decomposition_residual == 0


@pytest.mark.parametrize("distant_return", [-1e16, 1e16, 1e155])
@pytest.mark.parametrize("reverse_order", [False, True])
def test_conditioning_excludes_distant_origins_without_erasing_local_return_spread(
    distant_return, reverse_order
):
    model = belief()
    completions = (
        replace(
            model.completions[0],
            action_returns=(ActionReturn("advance", (ReturnAtom(distant_return, 1),)),),
        ),
        replace(
            model.completions[1],
            action_returns=(ActionReturn("advance", (ReturnAtom(0, 0.5), ReturnAtom(1, 0.5))),),
        ),
    )
    model = replace(
        model, completions=tuple(reversed(completions)) if reverse_order else completions
    )
    result = estimate_uncertainty(model, observation(model), ("x",), "advance", enabled=True)
    assert result.expected_return == 0.5
    assert result.inherent_variance == result.total_variance == 0.25
    assert result.observational_variance == 0


def test_rare_distant_first_atom_does_not_erase_dominant_local_spread():
    model = belief()
    atoms = (ReturnAtom(1e16, 1e-310), ReturnAtom(0, 0.5), ReturnAtom(1, 0.5))
    model = replace(
        model,
        completions=tuple(
            replace(c, action_returns=(ActionReturn("advance", atoms),)) for c in model.completions
        ),
    )
    result = estimate_uncertainty(model, observation(model), (), "advance", enabled=True)
    assert result.expected_return == 0.5
    assert result.inherent_variance == result.total_variance == 0.25


def test_cancellation_between_large_conditional_means_retains_small_expected_return():
    model = belief()
    laws = ((1e16, 1e16 + 2), (-1e16 + 2, -1e16 + 4))
    model = replace(
        model,
        completions=tuple(
            replace(
                c,
                action_returns=(
                    ActionReturn("advance", tuple(ReturnAtom(v, 0.5) for v in values)),
                ),
            )
            for c, values in zip(model.completions, laws)
        ),
    )
    result = estimate_uncertainty(model, observation(model), (), "advance", enabled=True)
    assert result.expected_return == 2
    assert result.inherent_variance == 1


def test_large_conditional_variance_is_weighted_before_binary64_conversion():
    model = belief()
    model = replace(
        model,
        completions=(
            replace(
                model.completions[0],
                probability=0.9999,
                action_returns=(ActionReturn("advance", (ReturnAtom(0, 1),)),),
            ),
            replace(
                model.completions[1],
                probability=0.0001,
                action_returns=(
                    ActionReturn("advance", (ReturnAtom(-1e155, 0.5), ReturnAtom(1e155, 0.5))),
                ),
            ),
        ),
    )
    result = estimate_uncertainty(model, observation(model), (), "advance", enabled=True)
    assert result.inherent_variance == pytest.approx(1e306)
    assert result.total_variance == pytest.approx(1e306)
    assert result.observational_variance == 0
    with pytest.raises(ValueError):
        estimate_uncertainty(model, observation(model), ("x",), "advance", enabled=True)


@pytest.mark.parametrize("host_setting", ["inexact_trap", "restricted_exponents"])
def test_decimal_statistics_ignore_host_traps_and_exponent_limits(host_setting):
    from decimal import Inexact, localcontext

    original = deterministic_model(1e20 if host_setting == "restricted_exponents" else 1)
    model = replace(
        original,
        completions=(
            replace(original.completions[0], probability=0.1),
            replace(original.completions[1], probability=0.9),
        ),
    )
    reference = estimate_uncertainty(model, observation(model), (), "advance", enabled=True)
    with localcontext() as host:
        if host_setting == "inexact_trap":
            host.traps[Inexact] = True
        else:
            host.Emax, host.Emin = 1, -1
        configuration = (host.prec, host.Emax, host.Emin, dict(host.traps), dict(host.flags))
        actual = estimate_uncertainty(model, observation(model), (), "advance", enabled=True)
        assert actual == reference
        assert (
            host.prec,
            host.Emax,
            host.Emin,
            dict(host.traps),
            dict(host.flags),
        ) == configuration

"""Factorials preserve paired raw units and never equate interaction with improvement."""

from dataclasses import replace

import pytest


@pytest.mark.parametrize(
    "values,interaction,total,a1,b1",
    [
        ((0.80, 0.84, 0.83, 0.78), -0.09, -0.02, -0.05, -0.06),
        ((1.0, 0.4, 0.4, 0.6), 0.8, -0.4, 0.2, 0.2),
    ],
)
def test_literal_factorials_fit_within_units_and_reject_net_deterioration(
    values, interaction, total, a1, b1
):
    from evaluation.rmro.behavioral.study_statistics import FactorialUnit, factorial_report

    row = FactorialUnit(
        origin="literal",
        family="f",
        generation=1,
        seed=7,
        dependency_cluster="one",
        values=values,
    )
    report = factorial_report((row,), estimand="literal", enabled=True)
    effects = {effect.name: effect.estimate for effect in report.effects}
    assert report.cells == values
    assert effects["a_at_b0"].raw_delta == pytest.approx(values[1] - values[0])
    assert effects["b_at_a0"].raw_delta == pytest.approx(values[2] - values[0])
    assert effects["interaction"].raw_delta == pytest.approx(interaction)
    assert effects["total"].raw_delta == pytest.approx(total)
    assert effects["a_at_b1"].raw_delta == pytest.approx(a1)
    assert effects["b_at_a1"].raw_delta == pytest.approx(b1)
    assert report.improvement_claim is False
    assert all(effect.interval is None for effect in effects.values())
    assert report.seed_limit == "one_seed_no_seed_generalization"


def test_missing_cell_preserves_expected_pair_and_repeats_do_not_add_clusters():
    from evaluation.rmro.behavioral.study_statistics import FactorialUnit, factorial_report

    row = FactorialUnit(
        origin="shared",
        family="f",
        generation=1,
        seed=7,
        dependency_cluster="one",
        values=(0.1, 0.2, 0.3, 0.5),
    )
    rows = (row, replace(row, generation=2), replace(row, seed=8, values=(0.1, None, 0.3, 0.5)))
    report = factorial_report(rows, estimand="missing", enabled=True)
    interaction = next(e.estimate for e in report.effects if e.name == "interaction")
    assert interaction.cluster_count == 1
    assert interaction.expected_count == 3 and interaction.matched_count == 2
    assert "incomplete_pairs" in interaction.reasons
    assert report.missing_units == 1 and report.attrition == pytest.approx(1 / 3)
    assert report.improvement_claim is False


def test_duplicate_units_and_false_precision_are_rejected():
    from evaluation.rmro.behavioral.study_statistics import FactorialUnit, factorial_report

    row = FactorialUnit(
        origin="shared",
        family="f",
        generation=1,
        seed=7,
        dependency_cluster="one",
        values=(0.0, 1.0, 1.0, 1.0),
    )
    with pytest.raises(ValueError):
        factorial_report((row, row), estimand="duplicate", enabled=True)
    assert factorial_report(object(), estimand=object()) is None
    for enabled in (1, "yes", None):
        with pytest.raises(ValueError):
            factorial_report(object(), estimand=object(), enabled=enabled)

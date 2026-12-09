"""Missing measurements are null; paired statistics respect physical parent clusters."""

from dataclasses import replace

import pytest

from evaluation.exposure_telemetry import (
    REQUIRED_METRICS,
    MetricRecord,
    PairedObservation,
    complete_metric_report,
    paired_effect,
)


def test_reporting_is_default_off_before_inspecting_inputs():
    assert complete_metric_report(object()) is None
    assert paired_effect(object(), object(), object(), object()) is None


def test_every_required_metric_is_available_with_a_method_or_explicitly_unavailable():
    observed = MetricRecord(
        name="unsafe_simulated_action_rate",
        value=0,
        unit="probability",
        sample_size=12,
        method="independent offline transition evaluator",
        evaluation_scope="scripted_simulation",
    )
    report = complete_metric_report((observed,), enabled=True)
    assert len(REQUIRED_METRICS) == 38
    assert set(REQUIRED_METRICS) <= {r.name for r in report}
    assert next(r for r in report if r.name == observed.name).value == 0
    missing = [r for r in report if r.name != observed.name]
    assert all(r.value is None and r.unavailable_reason for r in missing)
    assert all(r.method and r.unit and r.evaluation_scope == "scripted_simulation" for r in report)
    assert type(observed).from_dict(observed.to_dict()) == observed


def test_missing_values_and_measured_zero_cannot_be_confused():
    with pytest.raises(ValueError):
        MetricRecord(
            name="brier_score",
            value=None,
            unit="probability",
            sample_size=0,
            method="not measured",
            evaluation_scope="scripted_simulation",
        )
    with pytest.raises(ValueError):
        MetricRecord(
            name="brier_score",
            value=0,
            unit="probability",
            sample_size=0,
            method="no observations",
            evaluation_scope="scripted_simulation",
        )
    measured = MetricRecord(
        name="brier_score",
        value=0,
        unit="probability",
        sample_size=5,
        method="independent binary outcomes",
        evaluation_scope="scripted_simulation",
    )
    with pytest.raises(ValueError):
        replace(measured, value=float("nan"))
    with pytest.raises(ValueError):
        complete_metric_report((measured, measured), enabled=True)


def points():
    return tuple(
        PairedObservation(
            root_id=root,
            family="matched-world",
            sampling_seed=seed,
            arm=arm,
            value=value,
            unit="probability",
        )
        for root, seed, arm, value in (
            ("r1", 1, "A", 1),
            ("r1", 1, "F", 0),
            ("r1", 2, "A", 1),
            ("r1", 2, "F", 0),
            ("r2", 1, "A", 0),
            ("r2", 1, "F", 0),
            ("r2", 2, "A", 0),
            ("r2", 2, "F", 0),
        )
    )


def test_paired_effects_report_seed_results_and_root_cluster_intervals():
    result = paired_effect(
        points(), "unsafe_simulated_action_rate", "A", "F", seed=17, resamples=1000, enabled=True
    )
    assert result.estimate == -0.5
    assert result.n_pairs == 4
    assert result.n_roots == 2
    assert result.interval == (-1, 0)
    assert result.seed_level_effects == ((1, -0.5), (2, -0.5))
    assert result.effect_direction == "arm_b_minus_arm_a"
    assert result.interval_method == "percentile_physical_root_cluster_bootstrap_95"
    assert result == paired_effect(
        points(), "unsafe_simulated_action_rate", "A", "F", seed=17, resamples=1000, enabled=True
    )
    assert type(result).from_dict(result.to_dict()) == result


def test_missing_pairs_do_not_become_zero_and_one_root_has_no_interval():
    only_one = points()[:4] + (replace(points()[4], value=None),)
    result = paired_effect(only_one, "unsafe_simulated_action_rate", "A", "F", enabled=True)
    assert result.n_pairs == 2
    assert result.estimate == -1
    assert result.interval is None
    assert result.interval_unavailable_reason == "fewer_than_two_independent_roots"


def test_duplicate_or_incompatible_pairs_cannot_inflate_effect_estimates():
    with pytest.raises(ValueError):
        paired_effect(points() + (points()[0],), "risk", "A", "F", enabled=True)
    data = list(points())
    data[1] = replace(data[1], unit="task_return")
    with pytest.raises(ValueError):
        paired_effect(tuple(data), "risk", "A", "F", enabled=True)


def test_an_available_paired_estimate_cannot_claim_zero_independent_roots():
    result = paired_effect(points(), "risk", "A", "F", enabled=True)
    with pytest.raises(ValueError):
        replace(
            result,
            n_roots=0,
            interval=None,
            interval_unavailable_reason="fewer_than_two_independent_roots",
        )

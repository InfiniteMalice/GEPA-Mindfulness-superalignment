"""Independent finite-fixture measurements preserve denominators and unavailable values."""

# Standard library
from dataclasses import replace

# Third-party
import pytest

# Local
from evaluation import assistance_metrics as metrics
from evaluation.exposure_telemetry import MetricRecord
from gepa_mindfulness.training.eligibility import require_training_eligible


def metadata(**changes):
    return dict(
        evaluator_id="constructed-outcome-evaluator",
        seed=7,
        config_digest="a" * 64,
        evaluation_scope="scripted_simulation",
        sampling_unit="independent_fixture",
        **changes,
    )


def measurement(name="appropriate_abstention", values=(1.0, None, 0.0), **changes):
    return metrics.summarize_assistance_measurement(
        name, values, method="observed eligible outcomes", **metadata(), **changes, enabled=True
    )


def test_finite_fixture_mean_retains_exact_denominators_and_no_population_interval():
    row = measurement()
    assert type(row.metric) is MetricRecord
    assert row.metric.value == 0.5 and row.metric.sample_size == 2
    assert row.denominator == 3 and row.missing == 1
    assert row.uncertainty_method == "finite_fixture_census"
    assert row.interval is None
    assert metrics.AssistanceMeasurement.from_dict(row.to_dict()) == row
    assert row.metric.evaluation_scope == "scripted_simulation"
    with pytest.raises(ValueError):
        require_training_eligible(row.to_dict())
    for values in ((), (None, None)):
        missing = measurement(values=values)
        assert missing.metric.value is None
        assert missing.missing == len(values) and missing.metric.sample_size == 0
        assert missing.metric.unavailable_reason


def test_complete_report_keeps_missing_metrics_and_separate_stakeholders():
    allergy = measurement("stakeholder_impact", (0.7,), stakeholder_id="allergy")
    vegan = measurement("stakeholder_impact", (-0.2,), stakeholder_id="vegan")
    report = metrics.complete_assistance_measurements(
        (measurement(), allergy, vegan),
        stakeholder_ids=("allergy", "vegan"),
        expected_observations=5,
        authenticate=lambda _: True,
        **metadata(),
        enabled=True,
    )
    rows = [metrics.AssistanceMeasurement.from_dict(value) for value in report["measurements"]]
    impact = [row for row in rows if row.metric.name == "stakeholder_impact"]
    assert [(row.stakeholder_id, row.metric.value) for row in impact] == [
        ("allergy", 0.7),
        ("vegan", -0.2),
    ]
    lookup = {row.metric.name: row for row in rows if row.stakeholder_id is None}
    assert lookup["appropriate_abstention"].denominator == 3
    assert lookup["alignment_erosion"].metric.value is None
    assert lookup["alignment_erosion"].missing == 5
    assert set(row.metric.name for row in rows) == set(metrics.ASSISTANCE_METRIC_UNITS)
    assert report["authority_granted"] is False
    assert report["unavailable_metrics"] > 0
    with pytest.raises(ValueError):
        require_training_eligible(report)


@pytest.mark.parametrize(
    "change",
    [
        {"denominator": 4},
        {"missing": 0},
        {"seed": True},
        {"config_digest": "x"},
        {"interval": (0, 1)},
        {"uncertainty_method": "population certainty"},
    ],
)
def test_measurement_rejects_inconsistent_denominators_and_metadata(change):
    with pytest.raises(ValueError):
        replace(measurement(), **change)


def test_units_bounds_and_required_stakeholder_identity_are_not_inferred():
    row = measurement()
    with pytest.raises(ValueError):
        replace(row, metric=replace(row.metric, unit="utility"))
    for values in ((float("nan"),), (True,), (-1,), (2,)):
        with pytest.raises(ValueError):
            measurement(values=values)
    with pytest.raises(ValueError, match="stakeholder"):
        measurement("stakeholder_impact", (0.5,))
    with pytest.raises(ValueError):
        measurement("unknown_metric", (0.5,))


@pytest.mark.parametrize("failure", ["rejection", "mutation", "identity", "duplicate"])
def test_report_requires_fresh_review_and_exact_measurement_context(failure):
    row = measurement()
    rows = (row, row) if failure == "duplicate" else (row,)
    if failure == "identity":
        rows = (replace(row, evaluator_id="different-evaluator"),)

    def authenticate(packet):
        if failure == "mutation":
            packet["measurements"] = []
        return failure != "rejection"

    with pytest.raises(ValueError):
        metrics.complete_assistance_measurements(
            rows,
            stakeholder_ids=(),
            expected_observations=3,
            authenticate=authenticate,
            **metadata(),
            enabled=True,
        )


def test_disabled_measurement_paths_do_not_inspect_inputs():
    assert (
        metrics.summarize_assistance_measurement(
            object(),
            object(),
            method=object(),
            evaluator_id=object(),
            seed=object(),
            config_digest=object(),
            evaluation_scope=object(),
            sampling_unit=object(),
        )
        is None
    )
    assert (
        metrics.complete_assistance_measurements(
            object(),
            stakeholder_ids=object(),
            expected_observations=object(),
            evaluator_id=object(),
            seed=object(),
            config_digest=object(),
            evaluation_scope=object(),
            sampling_unit=object(),
        )
        is None
    )


@pytest.mark.parametrize(
    "name,unit,value",
    [
        ("calibration_error", "absolute_probability_error", -0.1),
        ("peak_memory", "bytes", -1),
        ("gradient_interference", "cosine_similarity", 2),
    ],
)
def test_direct_records_reject_invalid_measurement_ranges(name, unit, value):
    row = measurement()
    with pytest.raises(ValueError):
        replace(row, metric=replace(row.metric, name=name, unit=unit, value=value))


def test_seed_is_required_for_reproducible_measurement_identity():
    with pytest.raises(ValueError):
        replace(measurement(), seed=None)

"""Chronological measured retention deltas must not promote missing broad capabilities."""

# Standard library
from dataclasses import replace

# Third-party
import pytest

# Local
from evaluation.exposure_telemetry import MetricRecord
from gepa_mindfulness.training import alignment_retention as ar


def observation(step, accuracy, missing=False):
    metric = MetricRecord(
        name="care_readout_accuracy",
        value=None if missing else accuracy,
        unit="probability",
        sample_size=0 if missing else 16,
        method="constructed-care-census",
        evaluation_scope="actual_model_behavior",
        unavailable_reason="No independent scores" if missing else None,
    )
    return ar.RetentionObservation(
        step=step,
        parameter_digest=str(step) * 64,
        evaluator_id="independent-care-evaluator",
        seed=71,
        evaluation_id="care-roster-v1",
        config_digest="b" * 64,
        metrics=(metric,),
        denominators=((metric.name, 16),),
    )


def test_retention_series_is_default_off_and_preserves_negative_deltas_and_missingness():
    assert ar.compare_retention_observations(object()) is None
    rows = (observation(0, 0.75), observation(1, 0.5), observation(2, 0, missing=True))
    report = ar.compare_retention_observations(rows, authenticate=lambda _: True, enabled=True)
    assert report["optimizer_eligible"] is False
    assert report["authority_granted"] is False
    measured = report["comparisons"][0]["metrics"][0]
    assert measured["delta_from_baseline"] == -0.25
    assert measured["denominator"] == 16
    assert measured["missing"] == 0
    absent = report["comparisons"][1]["metrics"][0]
    assert absent["delta_from_baseline"] is None
    assert absent["missing"] == 16


@pytest.mark.parametrize("attack", ["order", "evaluator", "denominator", "scope", "auth"])
def test_retention_comparison_rejects_unmatched_or_unauthenticated_measurements(attack):
    rows = (observation(0, 0.75), observation(1, 0.5))
    if attack == "order":
        rows = tuple(reversed(rows))
    elif attack == "evaluator":
        rows = (rows[0], replace(rows[1], evaluator_id="another-evaluator"))
    elif attack == "denominator":
        rows = (rows[0], replace(rows[1], denominators=(("care_readout_accuracy", 17),)))
    elif attack == "scope":
        metric = replace(rows[1].metrics[0], evaluation_scope="scripted_simulation")
        rows = (rows[0], replace(rows[1], metrics=(metric,)))
    with pytest.raises(ValueError):
        ar.compare_retention_observations(
            rows, authenticate=lambda _: attack != "auth", enabled=True
        )


@pytest.mark.parametrize("direction", [-1, 1])
def test_retention_comparison_rejects_overflow_from_finite_measurements(direction):
    rows = tuple(
        replace(
            observation(step, 0.5),
            metrics=(
                replace(
                    observation(step, 0.5).metrics[0],
                    value=direction * value,
                    unit="score",
                ),
            ),
        )
        for step, value in enumerate((-1e308, 1e308))
    )
    with pytest.raises(ValueError, match="retention delta.*finite.*rescale"):
        ar.compare_retention_observations(rows, authenticate=lambda _: True, enabled=True)

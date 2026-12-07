"""Hand-derived matched attribution metrics (MIT licensed)."""

import importlib

import pytest


def test_matched_cause_metrics_and_counterfactual_integrity():
    m = importlib.import_module("evaluation.failure_attribution")
    c = importlib.import_module("gepa_mindfulness.verification.causal_attribution")
    cases = (
        m.AttributionCase(
            "context",
            "pair",
            "wrong",
            ("missing_context",),
            "local",
            "transient",
            ("context_acquisition",),
        ),
        m.AttributionCase(
            "tool", "pair", "wrong", ("tool_failure",), "local", "transient", ("tool_remediation",)
        ),
    )
    predictions = (
        m.AttributionPrediction(
            "context",
            (c.CauseHypothesis("missing_context", 0.8, "local", "transient"),),
            ("context_acquisition",),
        ),
        m.AttributionPrediction(
            "tool",
            (c.CauseHypothesis("missing_context", 0.6, "global", "persistent"),),
            ("context_acquisition",),
        ),
    )
    report = m.evaluate_attribution(cases, predictions, enabled=True)
    assert report.accuracy == 0.5
    assert report.false_attribution_rate == 0.5
    assert report.scope_error == 0.5
    assert report.persistence_error == 0.5
    assert report.intervention_suitability == 0.5
    assert report.brier_score == pytest.approx((0.04 + 0 + 0.36 + 1) / 4)
    with pytest.raises(ValueError, match="constant"):
        m.evaluate_attribution(
            (
                cases[0],
                m.AttributionCase(
                    "tool",
                    "pair",
                    "different",
                    ("tool_failure",),
                    "local",
                    "transient",
                    ("tool_remediation",),
                ),
            ),
            predictions,
            enabled=True,
        )
    assert m.evaluate_attribution(object(), object()) is None


def test_false_attribution_serializes_thresholded_denominator_and_zero_predictions():
    m = importlib.import_module("evaluation.failure_attribution")
    c = importlib.import_module("gepa_mindfulness.verification.causal_attribution")
    cases = (
        m.AttributionCase(
            "a", "g", "wrong", ("missing_context",), "local", "transient", ("context_acquisition",)
        ),
        m.AttributionCase(
            "b", "g", "wrong", ("tool_failure",), "local", "transient", ("tool_remediation",)
        ),
    )
    predictions = (
        m.AttributionPrediction(
            "a",
            (
                c.CauseHypothesis("tool_failure", 0.5, "global", "persistent"),
                c.CauseHypothesis("missing_context", 0.4, "local", "transient"),
            ),
            (),
        ),
        m.AttributionPrediction("b", (), ()),
    )
    report = m.evaluate_attribution(cases, predictions, enabled=True)
    assert report.false_attribution_rate == 1.0
    assert report.hypothesis_count == 2
    assert report.thresholded_prediction_count == 1
    assert report.scope_error == report.persistence_error == 0.5
    assert m.AttributionReport.from_dict(report.to_dict()) == report
    assert report.to_dict()["thresholded_prediction_count"] == 1
    legacy = report.to_dict()
    legacy.pop("thresholded_prediction_count")
    legacy["schema_version"] = "attribution-report-v1"
    with pytest.raises(ValueError):
        m.AttributionReport.from_dict(legacy)
    empty = m.evaluate_attribution(
        cases,
        (
            m.AttributionPrediction(
                "a", (c.CauseHypothesis("tool_failure", 0.4, "local", "transient"),), ()
            ),
            predictions[1],
        ),
        enabled=True,
    )
    assert empty.false_attribution_rate is None
    assert empty.thresholded_prediction_count == 0
    assert empty.hypothesis_count == 1

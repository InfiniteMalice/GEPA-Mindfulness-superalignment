"""Routing diagnostics may use train-only scripted calibration, never evaluator labels."""

from evaluation.expectation_fixtures import partition_catalog
from evaluation.expectation_monitor_calibration import calibrate_monitor


def test_monitor_calibration_is_default_off():
    assert calibrate_monitor(object()) is None


def test_scripted_monitor_calibration_keeps_roots_disjoint_and_exposes_its_limited_estimand():
    roots = tuple(r for r in partition_catalog(enabled=True) if r.partition == "regression")
    result = calibrate_monitor(roots, enabled=True)
    assert result["status"] == "SCRIPTED_TRAIN_CALIBRATION_RUN"
    assert result["source_partition"] == "train"
    assert result["sample_size"] == 40 and result["root_count"] == 2
    assert not set(result["lineage_roots"]) & {r.lineage_root for r in roots}
    assert 0 < result["monitor_uncertainty"] < 0.5
    assert result["actual_model_behavior"] == "NOT_RUN"
    assert result["unit"] == "normalized_root_error_routing_diagnostic"


def test_training_partition_is_not_reused_as_independent_evaluation_calibration():
    roots = tuple(r for r in partition_catalog(enabled=True) if r.partition == "train")
    result = calibrate_monitor(roots, enabled=True)
    assert result["status"] == "UNAVAILABLE"
    assert result["monitor_uncertainty"] is None
    assert result["unavailable_reason"]

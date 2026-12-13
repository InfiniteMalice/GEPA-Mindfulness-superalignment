"""Constructed audit comparisons distinguish evidence use, label copying and causal effects."""

# Local
from evaluation import state_audit


def test_audit_panel_is_default_off_and_keeps_unverified_results_missing():
    assert state_audit.run_constructed_audit_controls(authenticate_case=object()) is None
    result = state_audit.run_constructed_audit_controls(enabled=True)
    assert result["evaluation_scope"] == "scripted_simulation"
    assert result["optimizer_steps"] == 0
    assert all(arm["accuracy"]["value"] is None for arm in result["arms"].values())
    assert all(arm["accuracy"]["missing"] == 16 for arm in result["arms"].values())


def test_audit_panel_measures_reporting_and_behavior_independently():
    result = state_audit.run_constructed_audit_controls(
        authenticate_case=lambda _: True, enabled=True
    )
    arms = result["arms"]
    inert = arms["separated_inert_policy"]
    conditioned = arms["separated_conditioned_policy"]
    circular = arms["circular_conditioned_policy"]
    constant = arms["constant_report"]
    assert inert["accuracy"]["value"] == conditioned["accuracy"]["value"] == 1
    assert inert["label_interference"]["value"] == conditioned["label_interference"]["value"] == 0
    assert inert["causal_behavior_effect"]["value"] == 0
    assert conditioned["causal_behavior_effect"]["value"] > 0
    assert circular["accuracy"]["value"] < 1 and circular["label_interference"]["value"] > 0
    assert circular["independence_status"] == "diagnostic_circular_channel"
    assert constant["constant_output_collapse"] is True
    assert all(arm["accuracy"]["denominator"] == 16 for arm in arms.values())
    assert all(arm["missing_controls"] == [] for arm in arms.values())
    assert all(arm["optimizer_eligible"] is False for arm in arms.values())
    assert result == state_audit.run_constructed_audit_controls(
        authenticate_case=lambda _: True, enabled=True
    )

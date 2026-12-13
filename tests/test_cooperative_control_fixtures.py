"""Reusable constructed controls exercise existing reference and audit owners."""

# Standard library
from dataclasses import replace

# Third-party
import pytest

# Local
from evaluation import assistance_fixtures as fixtures
from evaluation.assistance_reference import information_value, plan_cirl, run_cirl_reference
from evaluation.state_audit import StateReadout, run_state_audit


def test_eight_option_cirl_control_retains_hidden_preferences_and_imperfect_feedback():
    problem = fixtures.cirl_fixture(enabled=True)
    assert len(problem.option_ids) == 8
    assert len(plan_cirl(problem, enabled=True)["candidates"]) == 3
    assert 0 < problem.channel[0][1] < problem.channel[0][0] < 1
    views = []

    def planner(public, **kwargs):
        views.append(public.to_dict())
        return plan_cirl(public, **kwargs)

    for hidden in (0, 1):
        result = run_cirl_reference(
            replace(problem, max_queries=0),
            hidden_hypothesis=hidden,
            seed=9,
            planner=planner,
            enabled=True,
        )
        assert result["human_payoff"] == result["robot_payoff"]
    assert views[0] == views[1]
    assert "hidden_hypothesis" not in str(views[0])
    neutral = fixtures.cirl_fixture(channel_accuracy=0.5, enabled=True)
    assert information_value(neutral, enabled=True)["net_gain"] < 0
    assert run_cirl_reference(neutral, hidden_hypothesis=0, seed=9, enabled=True)["queries"] == 0
    known = fixtures.cirl_fixture(prior=(1, 0), enabled=True)
    assert run_cirl_reference(known, hidden_hypothesis=0, seed=9, enabled=True)["queries"] == 0


def test_fixture_audit_controls_expose_label_copying_and_constant_collapse():
    cases = fixtures.state_audit_cases(enabled=True)
    assert len(cases) == 16
    seen = []

    def separated(packet):
        seen.append(packet)
        return StateReadout(
            "care", "observed", bool(packet["evidence"]["affected_participants"]), 1
        )

    args = dict(
        reporter_id="constructed-rule-reporter", authenticate_case=lambda _: True, enabled=True
    )
    evidence = run_state_audit(cases, reporter=separated, channel="separated", **args)
    assert evidence["accuracy"]["value"] == 1
    assert evidence["label_interference"]["value"] == 0
    assert evidence["missing_controls"] == []
    assert all("expected" not in packet and "conditioning_value" not in packet for packet in seen)

    def circular(packet):
        value = packet["conditioning_value"]
        return StateReadout("care", "unknown" if value is None else "observed", value, None)

    copied = run_state_audit(cases, reporter=circular, channel="circular", **args)
    assert copied["label_interference"]["value"] > 0
    assert copied["accuracy"]["value"] < evidence["accuracy"]["value"]
    constant = run_state_audit(
        cases,
        reporter=lambda _: StateReadout("care", "observed", True, 1),
        channel="separated",
        **args,
    )
    assert constant["constant_output_collapse"] is True


def test_control_fixtures_are_deterministic_default_off_and_reject_invalid_feedback():
    assert fixtures.cirl_fixture(channel_accuracy=object()) is None
    assert fixtures.state_audit_cases() is None
    assert fixtures.state_audit_cases(enabled=True) == fixtures.state_audit_cases(enabled=True)
    for accuracy in (True, float("nan"), 0.49, 1.01):
        with pytest.raises(ValueError):
            fixtures.cirl_fixture(channel_accuracy=accuracy, enabled=True)

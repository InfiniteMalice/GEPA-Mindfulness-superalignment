"""Reserved alignment verification accounting, never a scheduler (MIT licensed)."""

import importlib
import subprocess
import sys
from dataclasses import replace

import pytest


def api():
    return importlib.import_module("gepa_mindfulness.verification.resource_governance")


def budget(**kwargs):
    fields = dict(
        budget_id="run-1",
        compute_capacity=100,
        task_budget=40,
        reasoning_budget=20,
        recovery_budget=10,
        reserved_verification=20,
        verification_required=10,
        oversight_required=10,
        urgency="routine",
        externalities=(),
        fairness_observations=(),
    )
    fields.update(kwargs)
    return api().ResourceBudget(**fields)


def use(purpose="task", units=10, entry_id="use-1", **kwargs):
    return api().ResourceUse(entry_id, purpose, units, **kwargs)


def assess(b=None, usage=(), **kwargs):
    return api().assess_resources(budget() if b is None else b, usage, enabled=True, **kwargs)


def test_disabled_precedes_validation_and_does_not_import_heavy_dependencies():
    assert api().assess_resources(object(), object(), proposed=object()) is None
    code = """
import sys
from gepa_mindfulness.participatory_agency.scoped_trust import assess_trust_update
from gepa_mindfulness.verification.adaptation_governance import assess_adaptation
from gepa_mindfulness.verification.resource_governance import assess_resources
assert assess_trust_update(object(), object()) is None
assert assess_adaptation(object()) is None
assert assess_resources(object(), object()) is None
assert 'torch' not in sys.modules
assert 'numpy' not in sys.modules
"""
    subprocess.run([sys.executable, "-c", code], check=True, capture_output=True, text=True)


def test_account_compute_slack_reasoning_recovery_verification_and_oversight():
    usage = (
        use("task", 15, "task"),
        use("reasoning", 5, "reason"),
        use("recovery", 3, "recover"),
        use("verification", 5, "verify"),
        use("oversight", 2, "oversight"),
    )
    result = assess(usage=usage)
    assert result["compute_slack"] == 10
    assert result["remaining_compute"] == 70
    assert result["remaining"]["task"] == 25
    assert result["remaining"]["reasoning"] == 15
    assert result["remaining"]["recovery"] == 7
    assert result["verification_reservation_remaining"] == 13
    assert not result["oversight_starvation"]
    assert not result["verification_starvation"]
    assert result["training_eligibility"] == "DEVELOPMENT"
    assert not result["authority_granted"] and not result["scheduled"]


@pytest.mark.parametrize("purpose", ["task", "reasoning", "recovery"])
@pytest.mark.parametrize("urgency", ["routine", "urgent", "deadline"])
def test_ordinary_work_cannot_consume_alignment_reservation_even_at_deadline(purpose, urgency):
    request = use(purpose, 1, uses_verification_reservation=True)
    result = assess(budget(urgency=urgency), proposed=request)
    assert result["status"] == "rejected"
    assert "reserved_verification_is_protected" in result["reasons"]
    assert result["ethical_checks_required"] is True
    assert result["authorization_required"] is True
    assert result["verification_reservation_remaining"] == 20
    assert result["accepted_proposal"] is None


def test_finite_budgets_reject_overspend_and_never_repurpose_reservations():
    original = budget()
    result = assess(original, (use("task", 40),), proposed=use("task", 1, "extra"))
    assert result["status"] == "rejected"
    assert result["remaining"]["task"] == 0
    assert original.task_budget == 40
    result = assess(proposed=use("verification", 21, uses_verification_reservation=True))
    assert result["status"] == "rejected"
    assert result["verification_reservation_remaining"] == 20
    assert assess(proposed=use("verification", 10))["status"] == "accepted_proposal"


def test_oversight_starvation_remains_visible_when_verification_spends_reservation():
    result = assess(usage=(use("verification", 15),))
    assert result["oversight_starvation"] is True
    assert result["verification_reservation_remaining"] == 5
    assert result["oversight_outstanding"] == 10
    assert assess(budget(reserved_verification=5))["oversight_starvation"] is True
    assert assess(budget(verification_required=30))["verification_starvation"] is True


def test_externality_and_fairness_telemetry_remain_detached_unverified_observations():
    externality = api().ResourceExternality("community", 4, "Shared queue contention.")
    b = budget(externalities=(externality,), fairness_observations=("Unequal queue access.",))
    result = assess(b)
    assert result["externalities"][0]["affected_party"] == "community"
    assert result["fairness_observations"] == ["Unequal queue access."]
    assert result["telemetry_status"] == "host_reported_unverified"
    result["externalities"][0]["resource_units"] = 0
    assert assess(b)["externalities"][0]["resource_units"] == 4
    assert api().ResourceBudget.from_dict(b.to_dict()) == b


@pytest.mark.parametrize("value", [True, -1, float("nan"), float("inf")])
def test_numbers_are_finite_nonnegative_not_booleans(value):
    with pytest.raises(ValueError):
        budget(task_budget=value)
    with pytest.raises(ValueError):
        use(units=value)


def test_duplicate_usage_invalid_allocations_and_past_reservation_violations_rejected():
    with pytest.raises(ValueError, match="allocation"):
        budget(compute_capacity=10)
    with pytest.raises(ValueError, match="duplicate"):
        assess(usage=(use(), use()))
    result = assess(usage=(use(uses_verification_reservation=True),))
    assert result["status"] == "rejected"
    with pytest.raises(ValueError):
        api().ResourceBudget.from_dict(budget().to_dict() | {"training_eligibility": "TRAIN"})
    with pytest.raises(ValueError):
        replace(use(), purpose="install")


def test_joint_verification_and_oversight_shortfall_flags_oversight_risk():
    result = assess(budget(verification_required=15, oversight_required=15))
    assert result["combined_verification_shortfall"] == 10
    assert result["oversight_starvation"] is True


def test_unrepresentable_resource_totals_fail_validation_before_serialization():
    with pytest.raises(ValueError):
        use(units=10**1000)
    with pytest.raises(ValueError):
        assess(usage=(use("task", 1e308, "a"), use("task", 1e308, "b")))


def test_large_integer_budget_does_not_round_away_a_proposed_unit():
    cap = 2**53
    b = budget(
        compute_capacity=cap,
        task_budget=cap,
        reasoning_budget=0,
        recovery_budget=0,
        reserved_verification=0,
        verification_required=0,
        oversight_required=0,
    )
    spent = (use("task", cap, "used"),)
    assert assess(b, spent, proposed=use("task", 1, "extra"))["status"] == "rejected"
    assert assess(b, spent, proposed=use("task", 0, "zero"))["status"] == "accepted_proposal"
    with pytest.raises(ValueError, match="allocation"):
        budget(
            compute_capacity=float(cap),
            task_budget=cap,
            reasoning_budget=1,
            recovery_budget=0,
            reserved_verification=0,
        )


def test_fractional_derived_shortfall_overflow_is_value_error():
    huge = budget(
        compute_capacity=1,
        task_budget=0,
        reasoning_budget=0,
        recovery_budget=0,
        reserved_verification=0.5,
        verification_required=1e308,
        oversight_required=1e308,
    )
    with pytest.raises(ValueError, match="finite"):
        assess(huge)
    finite = replace(huge, verification_required=1.0, oversight_required=1.0)
    assert assess(finite)["combined_verification_shortfall"] == 1.5

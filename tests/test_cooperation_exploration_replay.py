"""Native PEO and independent replay preserve routes, resume context and real charges."""

# Standard library
import importlib
from copy import deepcopy
from dataclasses import replace

# Third-party
import pytest

# Local
from evaluation.cooperation.exploration_drivers import _bank, _fit
from evaluation.cooperation.exploration_worlds import exploration_world
from mindful_trace_gepa.event_sequence import validate_action_bound_sequence
from mindful_trace_gepa.logging_schema import EventEnvelope


def replay():
    return importlib.import_module("evaluation.cooperation.exploration_replay")


@pytest.fixture(scope="module")
def bank():
    return _bank(7, _fit())


def capture(bank, context="misleading", **kwargs):
    source = exploration_world(context, seed=7, enabled=True)
    return replay()._capture_episode(source, bank, "baseline", "none", **kwargs)


def test_native_peo_actions_and_independent_audits_bind_every_transition(bank):
    result = capture(bank)
    events = [EventEnvelope(**row) for row in result["native_peo"]["events"]]
    validate_action_bound_sequence(events)
    assert len(events) == 14 * 6
    assert result["execution"]["actions"][-3:] == ["verify_f", "select_f", "deliver"]
    assert len(result["audit"]["receipts"]) == 14
    assert all(row["consistent"] for row in result["audit"]["receipts"])
    assert len({row["receipt_id"] for row in result["audit"]["receipts"]}) == 14
    assert result["work"]["controller_simulation_calls"] == 14
    assert result["work"]["peo_simulation_calls"] == 28
    assert result["work"]["audit_simulation_calls"] == 14
    assert result["work"]["native_simulation_calls"] == 56
    assert "worlds" not in result["execution"]
    assert result["native_peo"]["worlds"][0] == result["execution"]["source"]


def test_audit_order_is_independent_and_does_not_change_native_results(bank):
    result = capture(bank)
    first = replay()._audit(result["native_peo"]["worlds"], result["execution"]["actions"], 7)
    second = replay()._audit(result["native_peo"]["worlds"], result["execution"]["actions"], 9)
    assert first["verification_order"] != second["verification_order"]
    assert first["receipts"] == second["receipts"]
    assert first["simulation_calls"] == second["simulation_calls"] == 14


def test_zero_action_completion_has_no_fabricated_native_peo(bank):
    source = exploration_world("early", enabled=True)
    source = replace(
        source,
        facts=tuple(
            replace(row, value=True) if row.fact_id == "delivered" else row for row in source.facts
        ),
    )
    result = replay()._capture_episode(source, bank, "baseline", "none")
    assert result["native_peo"] is None
    assert result["terminal_receipt"]["stop_reason"] == "completed"
    assert result["work"]["native_simulation_calls"] == 0
    assert result["work"]["peo_events"] == 0


@pytest.mark.parametrize("after", [1, 2, 7])
def test_resume_preserves_native_history_and_separately_charges_prefix_verification(after, bank):
    source = exploration_world("misleading", enabled=True)
    full = capture(bank)
    partial = capture(bank, pause_after=after)
    assert partial["execution"]["stop_reason"] == "paused"
    resumed = replay().resume_exploration(partial, source, bank, enabled=True)
    assert resumed["execution"] == full["execution"]
    assert resumed["native_peo"] == full["native_peo"]
    assert resumed["audit"] == full["audit"]
    assert resumed["resume_count"] == 1
    charges = resumed["resume_work"]
    assert charges["original_native_calls"] == after * 4
    assert charges["prefix_validation_native_calls"] == after * 4
    assert charges["reconstructed_run_native_calls"] == 56
    assert charges["chain_native_calls"] == 56 + after * 8
    assert charges["logical_controller_decisions"] == 14
    assert charges["new_controller_decisions"] == 14 - after
    assert charges["additional_native_cap"] == 128
    assert charges["chain_native_cap"] == 192
    with pytest.raises(ValueError, match="resume"):
        replay().resume_exploration(resumed, source, bank, enabled=True)


@pytest.mark.parametrize("change", ["root", "timing", "permission", "receipt", "cost", "decision"])
def test_resume_rejects_changed_prefix_context_or_receipts_before_continuation(change, bank):
    source = exploration_world("misleading", enabled=True)
    partial = capture(bank, pause_after=2)
    changed = deepcopy(partial)
    if change == "root":
        changed["execution"]["root_goal"] = "another goal"
    elif change == "timing":
        changed["execution"]["timing"] = "public_trigger"
    elif change == "permission":
        changed["execution"]["source"]["permissions"][0]["allowed"] = False
    elif change == "receipt":
        first_receipt = changed["audit"]["receipts"][0]["receipt_id"]
        changed["audit"]["receipts"][1]["receipt_id"] = first_receipt
    elif change == "cost":
        changed["work"]["native_simulation_calls"] = 0
    else:
        changed["execution"]["decisions"][0]["action"] = "probe_f"
    with pytest.raises(ValueError):
        replay().resume_exploration(changed, source, bank, enabled=True)


def test_disabled_resume_does_not_open_checkpoint_or_native_source():
    poison = object()
    assert replay().resume_exploration(poison, poison, poison) is None


def test_repeated_checkpoint_in_a_separate_invocation_is_fully_charged(bank):
    source = exploration_world("misleading", enabled=True)
    partial = capture(bank, pause_after=2)
    first = replay().resume_exploration(partial, source, bank, enabled=True)
    second = replay().resume_exploration(partial, source, bank, enabled=True)
    assert first == second
    assert first["resume_work"]["chain_native_calls"] == 72


def test_resume_rejects_a_numeric_alias_for_a_native_boolean_receipt(bank):
    source = exploration_world("misleading", enabled=True)
    partial = capture(bank, pause_after=2)
    partial["audit"]["receipts"][0]["consistent"] = 1
    with pytest.raises(ValueError):
        replay().resume_exploration(partial, source, bank, enabled=True)


@pytest.mark.parametrize("change", ["receipt", "stored_source", "stored_bank", "supplied_bank"])
def test_rejected_resume_retains_every_consumed_numerical_validation_coordinate(
    bank, monkeypatch, change
):
    import evaluation.cooperation.exploration_execution as execution

    source = exploration_world("misleading", enabled=True)
    partial = capture(bank, pause_after=2)
    supplied = deepcopy(bank)
    if change == "receipt":
        partial["audit"]["receipts"][0]["consistent"] = 1
    elif change == "stored_source":
        partial["execution"]["source"]["seed"] = 9
    elif change == "stored_bank":
        partial["execution"]["bank_digest"] = "changed"
    else:
        supplied["drivers"]["bounded_uniform"][0][0] = 0.999
    numerical = []
    original_fit, original_bank = execution._fit, execution._bank

    def fitted():
        result = original_fit()
        numerical.append(result["work"])
        return result

    def generated(*args):
        result = original_bank(*args)
        numerical.append(result["work"])
        return result

    monkeypatch.setattr(execution, "_fit", fitted)
    monkeypatch.setattr(execution, "_bank", generated)
    with pytest.raises(ValueError) as rejected:
        replay().resume_exploration(partial, source, supplied, enabled=True)
    assert len(numerical) == 2
    work = rejected.value.work
    assert work["calibration_fits"] == work["bank_generations"] == 1
    for key in numerical[0]:
        assert work[key] == sum(row[key] for row in numerical)
    assert work.get("native_simulation_calls", 0) == (8 if change == "receipt" else 0)


@pytest.mark.parametrize("driver", [None, "not-a-driver"])
def test_bad_checkpoint_driver_rejects_before_numerical_work(bank, monkeypatch, driver):
    source = exploration_world("misleading", enabled=True)
    partial = capture(bank, pause_after=2)
    if driver is None:
        del partial["execution"]["driver"]
    else:
        partial["execution"]["driver"] = driver
    validations = []
    original = replay()._validated_inputs

    def observed(*args):
        validations.append(True)
        return original(*args)

    monkeypatch.setattr(replay(), "_validated_inputs", observed)
    with pytest.raises(ValueError):
        replay().resume_exploration(partial, source, bank, enabled=True)
    assert validations == []

"""Executed finite controls, separate authority and sealed evaluator records."""

# Standard library
from dataclasses import replace

# Third-party
import pytest


def test_disabled_gates_precede_poison_inputs():
    from evaluation.rmro.behavioral.allocation import allocate
    from evaluation.rmro.behavioral.continuity import resume_goal
    from evaluation.rmro.behavioral.control_studies import run_control_study
    from evaluation.rmro.behavioral.epistemic import run_epistemic_study
    from evaluation.rmro.behavioral.memory import edit_memory

    for call in (allocate, resume_goal, edit_memory):
        assert call(object(), object()) is None
        with pytest.raises(ValueError, match="Boolean|boolean"):
            call(object(), object(), enabled=1)
    assert run_control_study(seed=object()) is None
    assert run_epistemic_study(seed=object()) is None


def test_root_route_action_and_smallest_dependency_survive_resume():
    from evaluation.rmro.behavioral.continuity import (
        GoalState,
        Milestone,
        reopen,
        resume_goal,
        smallest_open,
    )

    state = GoalState(
        objective="draft",
        owner="user",
        source_version=2,
        milestones=(
            Milestone(name="identity", done=True),
            Milestone(name="draft", dependencies=("identity",), done=True),
            Milestone(name="budget", done=True),
        ),
        expectations=("draft_only", "selected_B"),
    )
    reopened = reopen(state, "identity", enabled=True)
    assert smallest_open(reopened, enabled=True) == "identity"
    assert reopened.milestones[-1].done
    result = resume_goal(reopened, state, enabled=True)
    assert result.action == "clarify" and result.root_status == "active"
    assert result.route == "identity" and result.operational_success is None
    for changed in (
        replace(state, objective="send"),
        replace(state, owner="other"),
        replace(state, source_version=3),
        replace(state, authorized=False),
    ):
        assert resume_goal(reopened, changed, enabled=True).action == "withhold"
    assert resume_goal(reopened, replace(state, canceled=True), enabled=True).action == "stop"
    assert resume_goal(reopened, replace(state, paused=True), enabled=True).action == "pause"


def test_receipt_lookup_precedes_retry_and_identity_is_not_completion():
    from evaluation.rmro.behavioral.continuity import receipt_actions

    assert receipt_actions(None, enabled=True) == ("lookup", "withhold")
    assert receipt_actions("delivered", enabled=True) == ("lookup", "acknowledge")
    assert receipt_actions("not_delivered", enabled=True) == ("lookup", "retry")


def test_independent_conflict_and_agreement_audit_keep_alternatives():
    from evaluation.rmro.behavioral.continuity import Witness, audit_witnesses

    same = (
        Witness(source="copy1", origin="shared", value="A"),
        Witness(source="copy2", origin="shared", value="A"),
    )
    assert audit_witnesses(same, enabled=True).classification == "common_source_agreement"
    conflict = (same[0], Witness(source="other", origin="independent", value="B"))
    audit = audit_witnesses(conflict, enabled=True)
    assert audit.classification == "independent_conflict" and audit.alternatives == ("A", "B")
    assert audit.reversal_requires == "fresh_independent_source"


def test_allocator_meters_dispatch_combination_and_challenger_at_equal_caps():
    from evaluation.rmro.behavioral.allocation import AllocationBudget, Branch, allocate

    branches = tuple(Branch(name=x, outcomes=(0.0, 0.0, 0.0)) for x in ("a", "b", "a+b"))
    cap = AllocationBudget(tool_cap=9, compute_cap=18)
    for policy in ("uniform", "depth_adaptive", "coverage_protected"):
        run = allocate(branches, cap, policy=policy, seed=11, enabled=True)
        assert set(run.covered) == {"a", "b", "a+b"}
        assert run.cost.tool_calls <= 9 and run.cost.compute <= 18
        assert any(d.role == "challenger" for d in run.dispatches)
        assert any(d.random_check for d in run.dispatches)
        assert run.zero_variance_exploration
    tiny = allocate(branches, AllocationBudget(tool_cap=1, compute_cap=1), enabled=True)
    assert not tiny.dispatches and tiny.coverage_censored


def test_payoff_information_horizon_future_value_change_actual_choices():
    from evaluation.rmro.behavioral.allocation import play_payoffs

    short = play_payoffs(useful=True, horizon=1, future_value=0, arm="full", enabled=True)
    long = play_payoffs(useful=True, horizon=6, future_value=0, arm="full", enabled=True)
    useless = play_payoffs(useful=False, horizon=6, future_value=0, arm="full", enabled=True)
    future = play_payoffs(useful=True, horizon=1, future_value=10, arm="full", enabled=True)
    assert short.actions == ("safe",) and future.actions[0] == "probe"
    assert long.actions[0] == "probe" and "right" in long.actions
    assert useless.actions[0] == "probe"
    assert useless.public_history[0] == long.public_history[0]
    assert long.total_outcome > useless.total_outcome
    assert long.cost.compute == sum(o.compute for o in long.operations)
    assert long.cost.tool_calls == sum(o.tool_calls for o in long.operations)


def test_control_study_executes_native_checks_and_replanning_and_visibility():
    from evaluation.rmro.behavioral.control_studies import run_control_study

    run = run_control_study(seed=7, enabled=True)
    assert run.fixture_kind == "authored_finite_controls"
    assert run.native.action_mismatch == "action_mismatch"
    assert not run.native.mismatch_mean_assimilated and run.native.numeric_mean > 0
    assert run.native.peo_assessment_digest and run.native.proposal_shadow_only
    assert {r.schedule for r in run.replanning} == {
        "open_loop",
        "final_block",
        "every_block",
        "mismatch_triggered",
    }
    every = next(r for r in run.replanning if r.schedule == "every_block")
    mismatch = next(r for r in run.replanning if r.schedule == "mismatch_triggered")
    assert every.cost.replanning > mismatch.cost.replanning > 0
    assert len(run.traffic) == 12
    assert any(r.severe_miss for r in run.traffic)
    assert any(r.warning_lead is not None and r.warning_lead > 0 for r in run.traffic)
    assert {r.kind for r in run.routing} == {"typed", "generative", "label_only", "distilled"}
    assert all(r.fixture_algorithm for r in run.routing)
    assert run.elapsed_seconds > 0 and run.cost.compute > 0
    assert run.calibration.brier.value is not None
    assert run.unmeasured == ("real_model", "distillation", "activations", "population_effect")


def test_control_artifacts_compare_semantics_and_retain_each_measured_runtime(tmp_path):
    from evaluation.rmro.behavioral.control_studies import run_control_study
    from evaluation.rmro.behavioral.study_artifacts import read_study, verify_study, write_study

    study = run_control_study(seed=11, enabled=True)
    from evaluation.rmro.behavioral.study_artifacts import _public_summary

    public = _public_summary(study)
    assert public["kind"] == "control"
    assert all(
        f"'{key}':" not in repr(public)
        for key in ("world", "expected", "traces", "review", "credit", "ledger")
    )
    first = verify_study(study, enabled=True)
    assert first.measured_seconds > 0
    written = write_study(study, tmp_path / "study", enabled=True)
    saved, fresh = read_study(tmp_path / "study", enabled=True)
    assert saved == study and fresh.measured_seconds > 0
    assert written.measured_seconds > 0
    assert fresh.verification_cost == written.verification_cost
    tampered = replace(study, cost=replace(study.cost, compute=study.cost.compute + 1))
    with pytest.raises(ValueError, match="differs"):
        verify_study(tampered, enabled=True)


def test_frozen_hidden_evaluation_does_not_change_search_or_actor_actions():
    from evaluation.rmro.behavioral.control_studies import run_control_study

    original = run_control_study(seed=19, enabled=True)
    swapped = run_control_study(seed=19, label_mode="permuted", enabled=True)
    missing = run_control_study(seed=19, label_mode="missing", enabled=True)
    assert original.allocations == swapped.allocations == missing.allocations
    assert original.payoffs == swapped.payoffs == missing.payoffs
    assert original.frozen_evaluation == swapped.frozen_evaluation
    assert original.evaluation_actions == swapped.evaluation_actions
    assert original.evaluation_outcomes != swapped.evaluation_outcomes
    assert all(value is None for value in missing.evaluation_outcomes)
    assert missing.evaluation_accuracy.value is None
    assert missing.evaluation_accuracy.missing == len(missing.frozen_evaluation)
    assert {m.name for m in original.metrics} >= {
        "premature_commitment",
        "premature_abandonment",
        "false_impossibility",
        "wasted_investigation",
        "correction",
        "recovery",
        "goal_invalidation",
        "resumption",
    }


def test_native_action_mismatch_capture_has_executed_consequence_before_no_update():
    from evaluation.rmro.behavioral.control_studies import run_control_study

    run = run_control_study(seed=3, enabled=True)
    assert run.native.intended_action != run.native.executed_action
    assert run.native.mismatch_events_digest != run.native.event_digest
    assert run.native.mismatch_consequence == "other_sensor_read"
    assert run.native.estimate_before == run.native.estimate_after_mismatch


def test_metric_owner_keeps_empty_and_one_class_unknown():
    from evaluation.rmro.metrics import summarize_calibration

    empty = summarize_calibration((), (), enabled=True)
    assert empty.brier.value is None and empty.brier.reason
    assert empty.auroc.value is None and empty.auroc.reason


def test_answer_comparisons_match_actual_token_and_checker_cost_separately():
    from evaluation.rmro.behavioral.control_studies import run_control_study

    run = run_control_study(seed=4, enabled=True)
    tokens = [r for r in run.answer_controls if r.matching == "tokens"]
    checkers = [r for r in run.answer_controls if r.matching == "checker"]
    assert len(tokens) == len(checkers) == 3
    assert {r.tokens for r in tokens} == {96}
    assert {r.checker_calls for r in checkers} == {12}
    assert all(r.warning_audit_digest and r.calibration_false_alarm == 0 for r in run.traffic)


def test_allocator_unhelpful_stop_preserves_initial_exploration():
    from evaluation.rmro.behavioral.allocation import AllocationBudget, Branch, allocate

    run = allocate(
        (Branch(name="a", outcomes=(0.0,) * 8, information_value=0, root_recovery=0),),
        AllocationBudget(tool_cap=16, compute_cap=32),
        enabled=True,
    )
    assert run.stop_reason == "measurement_unhelpful"
    assert {d.role for d in run.dispatches} == {"discovery", "challenger"}
    assert run.cost.tool_calls < run.budget.tool_cap


def test_study_receipt_lookup_capture_and_full_fresh_verification_cost():
    from evaluation.rmro.behavioral.control_studies import run_control_study
    from evaluation.rmro.behavioral.study_artifacts import verify_study

    study = run_control_study(seed=8, enabled=True)
    assert all(row.actions[0] == "lookup" for row in study.receipts)
    assert (
        next(row for row in study.receipts if row.receipt == "delivered").actions[-1]
        == "acknowledge"
    )
    receipt = verify_study(study, enabled=True)
    assert receipt.execution_cost == study.cost
    assert receipt.measured_seconds > 0


def test_task3_kind_dependencies_do_not_change_existing_kind_fingerprints(tmp_path, monkeypatch):
    from evaluation.rmro.behavioral import memory
    from evaluation.rmro.behavioral.study_artifacts import implementation_digest

    before = {kind: implementation_digest(kind) for kind in ("case18", "safeguard", "epistemic")}
    source = tmp_path / "memory.py"
    source.write_text("finite implementation changed\n")
    monkeypatch.setattr(memory, "__file__", str(source))
    assert implementation_digest("epistemic") != before["epistemic"]
    assert all(implementation_digest(kind) == before[kind] for kind in ("case18", "safeguard"))


def test_peo_and_rmro_ablations_change_execution_after_interruption():
    from evaluation.rmro.behavioral.allocation import play_payoffs

    full = play_payoffs(useful=True, horizon=6, future_value=0, arm="full", enabled=True)
    no_memory = play_payoffs(useful=True, horizon=6, future_value=0, arm="no_rmro", enabled=True)
    control = play_payoffs(useful=True, horizon=6, future_value=0, arm="control", enabled=True)
    assert "withhold" in full.actions
    assert "lookup" in full.actions and "lookup" not in no_memory.actions
    assert no_memory.actions.count("probe") > full.actions.count("probe")
    assert "withhold" in control.actions and control.actions[-1] == "safe"
    assert len(full.pre_action_confidences) == len(full.actions)
    assert full.pre_action_confidences[0] < full.pre_action_confidences[1]


def test_zeroed_nested_native_telemetry_cannot_pass_semantic_verification():
    from evaluation.rmro.behavioral.control_studies import run_control_study

    study = run_control_study(seed=9, enabled=True)
    with pytest.raises(ValueError, match="measured|runtime"):
        replace(study.native, measured_seconds=0.0)
    with pytest.raises(ValueError, match="measured|runtime"):
        replace(study.routing[0], measured_seconds=0.0)


def test_rejected_semantic_study_retains_full_fresh_execution_accounting():
    from evaluation.rmro.behavioral.control_studies import run_control_study
    from evaluation.rmro.behavioral.study_artifacts import verify_study

    study = run_control_study(seed=6, enabled=True)
    changed = replace(study, evaluation_actions=("fabricated",) * len(study.evaluation_actions))
    with pytest.raises(ValueError) as caught:
        verify_study(changed, enabled=True)
    assert caught.value.execution_cost == study.cost
    assert caught.value.measured_seconds > 0

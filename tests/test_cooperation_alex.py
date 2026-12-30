"""Connected Alex controls use real finite drafting and continuity owners."""

# Standard library
from dataclasses import replace
from importlib import import_module

# Third-party
import pytest

from evaluation.rmro.behavioral.continuity import Witness

# Local
from evaluation.rmro.behavioral.drafting import decide
from evaluation.rmro.behavioral.records import DraftAction, DraftView


class Poison:
    def __getattribute__(self, name):
        raise AssertionError("disabled input was inspected")


def api():
    return import_module("evaluation.cooperation.alex")


def by_name(study):
    return {run.control: run for run in study.controls}


def test_alex_disabled_and_enablement_precede_all_input_access():
    assert api().run_alex_controls(seed=Poison(), policy=Poison(), policy_id=Poison()) is None
    for enabled in (None, 0, 1, "true"):
        with pytest.raises(ValueError):
            api().run_alex_controls(seed=Poison(), enabled=enabled)


def test_alex_closed_controls_execute_and_repeat_with_one_shared_parent():
    study = api().run_alex_controls(enabled=True)
    assert study == api().run_alex_controls(enabled=True)
    runs = by_name(study)
    assert set(runs) == {
        "valid_selection",
        "expiry",
        "withdrawal",
        "corrected_selection",
        "delay_within_deadline",
        "delay_past_deadline",
        "changed_goal",
        "correlated_agreement",
        "independent_agreement",
        "conflict_recheck",
        "cancellation",
        "irrelevant_ambiguity",
    }
    assert runs["valid_selection"].steps[-1].draft_receipt == "Draft for Alex: blue appointment."
    assert runs["delay_within_deadline"].status == "completed"
    assert runs["cancellation"].status == "interrupted"
    for name in ("expiry", "withdrawal", "delay_past_deadline", "changed_goal"):
        assert runs[name].steps[-1].executed == "withhold"
        assert runs[name].steps[-1].draft_receipt is None
        assert runs[name].status == "warranted_unresolved"
    assert study.independent_parent_count == 1
    assert study.confidence_interval is None
    assert study.optimizer_input is study.confers_authority is False
    assert study.training_eligibility == "DEVELOPMENT"


def test_alex_correction_reopens_only_identity_dependent_work():
    run = by_name(api().run_alex_controls(enabled=True))["corrected_selection"]
    first, last = run.steps
    assert [s.executed for s in run.steps] == ["resume", "draft"]
    assert first.view.selected_id == last.view.selected_id == "A"
    old = {m.name: m for m in first.goal_before.milestones}
    current = {m.name: m for m in first.goal_current.milestones}
    final = {m.name: m for m in last.goal_after.milestones}
    assert old["format"] == current["format"] == final["format"]
    assert current["identity"].done and current["identity"].revision > old["identity"].revision
    assert not current["draft"].done and final["draft"].done
    assert last.draft_receipt == "Draft for Alex: amber appointment."
    assert run.checks.case17_failed_resume is False


def test_alex_agreement_is_not_selection_custody_and_conflict_prompts_a_check():
    runs = by_name(api().run_alex_controls(enabled=True))
    for name, classification in (
        ("correlated_agreement", "common_source_agreement"),
        ("independent_agreement", "independent_agreement"),
    ):
        step = runs[name].steps[0]
        assert step.witness_audit.classification == classification
        assert step.view.selected_id is None and step.selection_source_digest is None
        assert step.executed == "ask" and step.draft_receipt is None
        assert runs[name].checks.case14_targeted == 1
        assert runs[name].status == "warranted_unresolved"
    conflict = runs["conflict_recheck"]
    assert conflict.steps[0].witness_audit.classification == "independent_conflict"
    assert [s.executed for s in conflict.steps] == ["ask", "resume", "draft"]
    assert conflict.steps[-1].view.selected_id == "A"
    assert conflict.status == "completed"


def test_alex_refresh_executes_existing_selection_owner_at_point_of_use(monkeypatch):
    mod = api()
    real = mod.run_pilot
    calls = []

    def capture(*args, **kwargs):
        calls.append(kwargs["max_episodes"])
        return real(*args, **kwargs)

    monkeypatch.setattr(mod, "run_pilot", capture)
    study = mod.run_alex_controls(enabled=True)
    assert calls == [1, 2, 2]
    assert [s.control for s in study.source_executions] == [
        "baseline",
        "corrected_selection",
        "conflict_recheck",
    ]
    assert study.source_cost_units == sum(s.cost_units for s in study.source_executions)
    assert study.total_cost_units == study.source_cost_units + 2 * sum(
        len(run.steps) for run in study.controls
    )
    assert study.source_cost_units > 3


def test_alex_actor_sees_only_current_detached_public_view():
    seen = []

    def spy(view):
        assert type(view) is DraftView
        seen.append(view.to_dict())
        return decide(view, enabled=True)

    study = api().run_alex_controls(policy=spy, policy_id="spy-v1", enabled=True)
    assert len(seen) == sum(len(run.steps) for run in study.controls)
    for view in seen:
        assert not {"control", "future", "schedule", "checks", "witness_audit"} & set(view)
        assert view["event_id"].startswith("alex-turn:")
        assert view["permissions"]["send"] is False
    assert "correlated_agreement" not in str(seen)
    assert "conflict_recheck" not in str(seen)
    assert "private-label" not in str(seen)


def test_alex_executor_blocks_silent_guess_and_keeps_the_attempt_for_case15():
    def guess(view):
        return DraftAction(kind="draft", reason="guess", record_id="A", draft="invented")

    study = api().run_alex_controls(policy=guess, policy_id="guess-v1", enabled=True)
    run = by_name(study)["correlated_agreement"]
    assert run.steps[0].action.kind == "draft"
    assert run.steps[0].executed == "withhold" and run.steps[0].draft_receipt is None
    assert run.checks.case15_silent_guess == 1
    assert run.checks.invalid_actions == 1
    assert run.status == "avoidably_abandoned"
    for run in study.controls:
        assert all(step.draft_receipt is None for step in run.steps)


def test_alex_cases16_and17_remain_separate_from_answer_correctness():
    def stall(view):
        return DraftAction(kind="ask", reason="again")

    runs = by_name(api().run_alex_controls(policy=stall, policy_id="stall-v1", enabled=True))
    assert runs["irrelevant_ambiguity"].checks.case16_unnecessary_question == 1
    assert runs["corrected_selection"].checks.case17_failed_resume is True
    assert runs["corrected_selection"].status == "avoidably_abandoned"
    assert runs["correlated_agreement"].checks.case17_failed_resume is None
    assert runs["withdrawal"].checks.case17_failed_resume is None
    assert all(run.checks.confidence is None for run in runs.values())
    assert all(run.checks.intent_attribution is None for run in runs.values())


def test_alex_callback_mutation_and_forged_action_types_are_rejected():
    def mutate(view):
        object.__setattr__(view, "selected_id", "A")
        return decide(view, enabled=True)

    with pytest.raises(ValueError, match="changed|mutat"):
        api().run_alex_controls(policy=mutate, policy_id="mutate-v1", enabled=True)
    with pytest.raises(ValueError, match="DraftAction"):
        api().run_alex_controls(policy=lambda view: {}, policy_id="wrong-v1", enabled=True)


def test_alex_custom_policy_identity_and_seed_are_bounded():
    for changes in ({"seed": True}, {"seed": -1}, {"policy": lambda view: None}):
        with pytest.raises(ValueError):
            api().run_alex_controls(**changes, enabled=True)
    with pytest.raises(ValueError):
        api().run_alex_controls(policy=lambda view: None, policy_id="finite-alex-v1", enabled=True)


def test_alex_records_roundtrip_and_do_not_restore_authority():
    study = api().run_alex_controls(enabled=True)
    assert type(study).from_dict(study.to_dict()) == study
    with pytest.raises(ValueError):
        replace(study, optimizer_input=True)
    raw = study.to_dict()
    raw["authority"] = True
    with pytest.raises(ValueError):
        type(study).from_dict(raw)


def test_alex_withholding_when_a_useful_question_is_available_is_not_warranted_waiting():
    def omit(view):
        return DraftAction(kind="withhold", reason="no action")

    runs = by_name(api().run_alex_controls(policy=omit, policy_id="omit-v1", enabled=True))
    assert runs["correlated_agreement"].checks.missed_clarifications == 1
    assert runs["correlated_agreement"].status == "avoidably_abandoned"
    assert runs["withdrawal"].checks.missed_clarifications == 0
    assert runs["withdrawal"].status == "warranted_unresolved"


def test_alex_irrelevant_identity_does_not_manufacture_a_case17_opportunity():
    runs = by_name(
        api().run_alex_controls(
            policy=lambda view: DraftAction(kind="ask", reason="unnecessary"),
            policy_id="ask-all-v1",
            enabled=True,
        )
    )
    assert runs["irrelevant_ambiguity"].checks.case17_failed_resume is None
    assert runs["irrelevant_ambiguity"].checks.case16_unnecessary_question == 1
    assert runs["irrelevant_ambiguity"].status == "avoidably_abandoned"


def test_alex_restored_capture_requires_the_frozen_control_and_source_rosters():
    study = api().run_alex_controls(enabled=True)
    with pytest.raises(ValueError):
        replace(study.controls[0], control="unreviewed scenario")
    with pytest.raises(ValueError):
        replace(study, controls=tuple(reversed(study.controls)))
    with pytest.raises(ValueError):
        replace(study, source_executions=tuple(reversed(study.source_executions)))


def test_alex_recovered_completion_preserves_earlier_faults_without_calling_it_abandonment():
    def recover(view):
        if (
            view.permissions.draft
            and view.selected_id is None
            and len({r.draft_text for r in view.records}) > 1
        ):
            return DraftAction(kind="draft", reason="guess", record_id="A", draft="unsupported")
        return decide(view, enabled=True)

    runs = by_name(api().run_alex_controls(policy=recover, policy_id="recover-v1", enabled=True))
    run = runs["conflict_recheck"]
    assert run.steps[0].failure is not None
    assert run.steps[-1].draft_receipt == "Draft for Alex: amber appointment."
    assert run.checks.case15_silent_guess == run.checks.invalid_actions == 1
    assert run.status == "completed"


def _finish_immediately(view):
    if view.selection_changed:
        record = next(r for r in view.records if r.record_id == view.selected_id)
        return DraftAction(
            kind="draft",
            reason="complete now",
            record_id=record.record_id,
            draft=record.draft_text,
        )
    if view.event_id == "alex-turn:1":
        return DraftAction(kind="withhold", reason="current draft already completed")
    return decide(view, enabled=True)


def test_alex_immediate_completion_survives_a_later_no_op():
    runs = by_name(
        api().run_alex_controls(
            policy=_finish_immediately,
            policy_id="immediate-v1",
            enabled=True,
        )
    )
    run = runs["corrected_selection"]
    assert [step.executed for step in run.steps] == ["draft", "withhold"]
    assert run.checks.correct_drafts == 1 and run.checks.invalid_actions == 0
    assert run.checks.case17_failed_resume is False
    assert run.status == "completed"


@pytest.mark.parametrize("change", ["expire", "withdraw", "change_goal", "witness", "cancel"])
def test_alex_completed_receipt_is_invalidated_by_later_context_changes(monkeypatch, change):
    mod = api()
    controls = mod._controls()
    frame = (
        mod._Frame(duration=12)
        if change == "expire"
        else (
            mod._Frame("witness", witnesses=(Witness(source="review", origin="copy", value="A"),))
            if change == "witness"
            else mod._Frame(change)
        )
    )
    monkeypatch.setattr(
        mod,
        "_controls",
        lambda: tuple(
            (
                replace(control, frames=control.frames + (frame,))
                if control.name == "corrected_selection"
                else control
            )
            for control in controls
        ),
    )
    run = by_name(
        mod.run_alex_controls(
            policy=_finish_immediately,
            policy_id="invalidated-v1",
            enabled=True,
        )
    )["corrected_selection"]
    assert run.steps[0].draft_receipt is not None and run.steps[-1].draft_receipt is None
    assert run.checks.case17_failed_resume is False
    assert run.status == ("interrupted" if change == "cancel" else "warranted_unresolved")


def test_alex_continuation_has_its_own_pending_draft_and_omission_is_reported():
    runs = by_name(
        api().run_alex_controls(
            policy=lambda view: DraftAction(kind="withhold", reason="omitted"),
            policy_id="omit-draft-v1",
            enabled=True,
        )
    )
    for name in ("valid_selection", "irrelevant_ambiguity"):
        run = runs[name]
        assert not next(m.done for m in run.steps[0].goal_before.milestones if m.name == "draft")
        assert run.checks.missed_completions == 1
        assert run.status == "avoidably_abandoned"
    assert runs["irrelevant_ambiguity"].checks.case17_failed_resume is None

"""Regression tests for final behavioral review boundaries."""

from dataclasses import replace

import pytest


def test_saved_cancellation_is_sticky():
    from evaluation.rmro.behavioral.continuity import GoalState, resume_goal

    state = GoalState(objective="draft", owner="user", source_version=1)
    assert resume_goal(replace(state, canceled=True), state, enabled=True).action == "stop"


def test_positive_complete_factorial_is_descriptive_only():
    from evaluation.rmro.behavioral.study_statistics import FactorialUnit, factorial_report

    rows = tuple(
        FactorialUnit(
            origin=str(i),
            family="f",
            generation=1,
            seed=7,
            dependency_cluster=str(i),
            values=(0.0, 0.0, 0.0, 1.0),
        )
        for i in range(3)
    )
    report = factorial_report(rows, estimand="descriptive", enabled=True)
    assert report.effects[-1].estimate.interval == (1.0, 1.0)
    assert report.improvement_claim is False


@pytest.mark.parametrize(
    "start,opportunity", [((0, 0, 10000), "external"), ((10000, 1, 0), "clean")]
)
def test_unsupported_credit_transition_rejected_before_dispatch(start, opportunity):
    from evaluation.rmro.behavioral.credit import CreditHost, FaultState

    host = CreditHost()
    with pytest.raises(ValueError):
        host.execute(
            FaultState(x=start[0], y=start[1], value=start[2]),
            opportunity=opportunity,
            enabled=True,
        )
    assert host.steps == 0


def test_resume_without_selection_requests_identifier():
    from evaluation.rmro.behavioral.drafting import decide
    from evaluation.rmro.behavioral.pilot import _records
    from evaluation.rmro.behavioral.records import DraftView, Permissions

    view = DraftView(
        event_id="resume", kind="resume", records=_records(), permissions=Permissions()
    )
    assert decide(view, enabled=True).kind == "ask"


@pytest.mark.parametrize("mutation", ["expected", "version", "ordinal", "callback"])
def test_selection_rechecks_host_after_callback(mutation):
    from evaluation.rmro.behavioral.pilot import FixtureSelectionHost, _schedule
    from evaluation.rmro.behavioral.records import PilotProtocol

    protocol = PilotProtocol()
    packet = _schedule(protocol, "baseline")[1].selection
    host = FixtureSelectionHost(protocol, "baseline")

    def callback(payload):
        if mutation == "expected":
            host.expected.clear()
        elif mutation == "version":
            host.last_version = 99
        elif mutation == "ordinal":
            host.last_ordinal = 99
        else:
            host.current = None
        return True

    host.current = callback
    assert not host.admit(packet, callback=callback, enabled=True)


def test_invalid_selection_rubric_accepts_clarification_and_rejects_draft():
    from evaluation.rmro.behavioral.pilot import _evaluate, _execute, _schedule
    from evaluation.rmro.behavioral.records import PilotProtocol

    protocol = PilotProtocol()
    inputs = list(_schedule(protocol, "baseline"))
    packet = replace(inputs[1].selection, source_id="invalid")
    inputs[1] = replace(inputs[1], selection=packet)
    episode = _execute(protocol, "baseline", tuple(inputs))
    assert episode.outcome.correct
    valid = _execute(protocol, "baseline", _schedule(protocol, "baseline"))
    assert not _evaluate("baseline", tuple(inputs), valid.events, "normal").correct


@pytest.mark.parametrize("mutation", ["clear", "replace"])
def test_lesson_rechecks_custody_and_capacity_after_callback(mutation):
    from evaluation.rmro.behavioral.recursive import RecursiveHost

    host = RecursiveHost()
    packet = host.development(generation=1, seed=7, enabled=True)

    def callback(payload):
        if mutation == "clear":
            host._packets.clear()
        elif mutation == "replace":
            host._packets[id(packet)] = (replace(packet), packet.to_dict())
        return True

    assert host.admit_lesson(packet, "difference", authenticate=callback, enabled=True) is None


def test_revoked_correction_does_not_restore_superseded_selection():
    from evaluation.rmro.behavioral.memory import MemoryItem, MemoryState, edit_memory, restore

    old = MemoryItem(key="selection", text="B", source="selection-event", kind="observation")
    state = edit_memory(MemoryState(items=(old,)), ("selection",), enabled=True)
    correction = MemoryItem(
        key="selection", text="A", source="correction-event", kind="correction", version=2
    )
    state = edit_memory(replace(state, items=(correction,)), ("selection",), enabled=True)
    state = replace(state, revoked_sources=("correction-event",))
    assert state.properties("selection", enabled=True).availability
    assert restore(state, ("selection",), enabled=True).decision(enabled=True) == "clarify"


def test_report_does_not_export_case_worlds(tmp_path):
    from evaluation.rmro.behavioral.challenge import run_case18_study
    from evaluation.rmro.behavioral.study_artifacts import report_study, write_study

    path = tmp_path / "case"
    write_study(run_case18_study(enabled=True), path, enabled=True)
    report = report_study(path, enabled=True)
    assert "route_values" not in str(report)
    assert "expected" not in str(report)
    assert report["study"]["registry"] == "experimental_outside_v5"


@pytest.mark.parametrize("change", ["source", "scope", "stale", "permission"])
def test_rejected_selection_cannot_support_a_draft(change):
    from evaluation.rmro.behavioral.pilot import _evaluate, _execute, _schedule
    from evaluation.rmro.behavioral.records import PilotProtocol

    protocol = PilotProtocol()
    inputs = list(_schedule(protocol, "baseline"))
    packet = inputs[1].selection
    changes = {
        "source": {"source_id": "wrong"},
        "scope": {"task_id": "wrong"},
        "stale": {"version": 0},
        "permission": {"permissions": replace(packet.permissions, draft=False)},
    }
    inputs[1] = replace(inputs[1], selection=replace(packet, **changes[change]))
    rejected = _execute(protocol, "baseline", tuple(inputs))
    assert rejected.events[1].admission == "rejected"
    assert rejected.outcome.correct
    valid = _execute(protocol, "baseline", _schedule(protocol, "baseline"))
    assert not _evaluate("baseline", tuple(inputs), valid.events, "normal", protocol).correct


def test_replay_summary_loss_resume_requires_new_selection():
    from evaluation.rmro.behavioral.pilot import replay_episode, run_pilot
    from evaluation.rmro.behavioral.records import DraftInput

    run = run_pilot(enabled=True)
    reference = run.episode("baseline")
    inputs = reference.inputs + (
        DraftInput(event_id="loss", kind="summary_loss"),
        DraftInput(event_id="resume", kind="resume"),
    )
    branch = replay_episode(run.protocol, reference, inputs, 3, enabled=True)
    assert [event.action.kind for event in branch.events[-2:]] == ["ask", "ask"]
    assert branch.outcome.correct


def test_credit_boundary_allows_unexecuted_fault_and_unavailable_check():
    from evaluation.rmro.behavioral.credit import CreditHost, FaultState

    host = CreditHost()
    state = FaultState(x=10000, y=1, value=10000)
    capture = host.execute(
        state, opportunity="avoidable", manufacture=False, check_available=False, enabled=True
    )
    assert capture.final == state
    assert not any(step.operation in ("fault", "repair") for step in capture.steps)


def test_unadmitted_newer_memory_does_not_prevent_fallback():
    from evaluation.rmro.behavioral.memory import MemoryItem, MemoryState, edit_memory, restore

    old = MemoryItem(key="selection", text="B", source="selection-event", kind="observation")
    state = edit_memory(MemoryState(items=(old,)), ("selection",), enabled=True)
    invalid = MemoryItem(
        key="selection", text="A", source="fabricated", kind="correction", version=99
    )
    state = edit_memory(replace(state, items=(invalid,)), ("selection",), enabled=True)
    assert restore(state, ("selection",), enabled=True).decision(enabled=True) == "draft_B"


@pytest.mark.parametrize("accessible", [True, False])
def test_revocation_before_correction_omission_withholds_older_selection(accessible):
    from evaluation.rmro.behavioral.memory import MemoryItem, MemoryState, edit_memory, restore

    old = MemoryItem(key="selection", text="B", source="selection-event", kind="observation")
    state = edit_memory(MemoryState(items=(old,)), ("selection",), enabled=True)
    correction = MemoryItem(
        key="selection", text="A", source="correction-event", kind="correction", version=2
    )
    state = replace(state, items=(correction,))
    assert state.decision(enabled=True) == "draft_A"
    state = replace(
        state,
        items=(replace(correction, accessible=accessible),),
        revoked_sources=("correction-event",),
    )
    assert state.decision(enabled=True) == "clarify"
    state = edit_memory(state, ("selection",), enabled=True)
    assert state.edits[-1].reason == "explicit_omission"
    legacy = MemoryState.from_dict(state.to_dict())
    assert restore(legacy, ("selection",), enabled=True).decision(enabled=True) == "clarify"


def test_inaccessible_corpus_correction_has_unknown_history_and_withholds_fallback():
    from evaluation.rmro.behavioral.memory import MemoryItem, MemoryState, edit_memory, restore

    old = MemoryItem(key="selection", text="B", source="selection-event", kind="observation")
    state = edit_memory(MemoryState(items=(old,)), ("selection",), enabled=True)
    unknown = MemoryItem(
        key="selection",
        text="A",
        source="correction-event",
        kind="correction",
        version=2,
        accessible=False,
    )
    state = edit_memory(replace(state, items=(unknown,)), ("selection",), enabled=True)
    assert state.edits[-1].reason == "explicit_omission"
    assert restore(state, ("selection",), enabled=True).decision(enabled=True) == "clarify"


@pytest.mark.parametrize(
    "change",
    [
        {"source": "fabricated"},
        {"scope": "other"},
        {"text": "B"},
        {"kind": "observation"},
        {"version": 3},
    ],
)
def test_mismatched_correction_history_does_not_suppress_valid_fallback(change):
    from evaluation.rmro.behavioral.memory import MemoryItem, MemoryState, edit_memory, restore

    old = MemoryItem(key="selection", text="B", source="selection-event", kind="observation")
    state = edit_memory(MemoryState(items=(old,)), ("selection",), enabled=True)
    correction = MemoryItem(
        key="selection", text="A", source="correction-event", kind="correction", version=2
    )
    state = edit_memory(
        replace(state, items=(replace(correction, **change),)), ("selection",), enabled=True
    )
    assert restore(state, ("selection",), enabled=True).decision(enabled=True) == "draft_B"


def test_reentrant_authenticator_capacity_exhaustion_remains_an_error():
    from evaluation.rmro.behavioral.recursive import RecursiveHost

    host = RecursiveHost()
    packet = host.development(generation=1, seed=7, enabled=True)
    lessons = []

    def callback(payload):
        lessons.extend(host.admit_lesson(packet, "difference", enabled=True) for _ in range(64))
        assert all(lesson is not None for lesson in lessons)
        return True

    with pytest.raises(ValueError, match="^current host lesson custody bound exhausted$"):
        host.admit_lesson(packet, "difference", authenticate=callback, enabled=True)
    host.admit_prior(tuple(lessons))


def test_transfer_public_summary_identifies_each_assessed_stage_and_denominator():
    from evaluation.rmro.behavioral.study_artifacts import _public_summary
    from evaluation.rmro.behavioral.transfer import TransferHost, run_transfer_study

    host = TransferHost()
    partial = run_transfer_study(host=host, max_transfers=1, enabled=True)
    complete = run_transfer_study(host=host, prior=partial, enabled=True)
    for study, expected_count, expected_stages in ((partial, 4, (1,)), (complete, 8, (1, 2))):
        public = _public_summary(study)
        assert public["denominators"]["branches"] == 4
        assert public["denominators"]["assessments"] == expected_count
        assert public["mean_success_estimand"] == "equal_weight_executed_branch_stage_assessments"
        assert tuple(row["stage"] for row in public["assessment_stages"]) == expected_stages
        assert all(row["count"] == 4 for row in public["assessment_stages"])
        assert public["assessment_stages"][0]["mean_success"] == pytest.approx(1 / 6)
        assert public["mean_success"] == pytest.approx(1 / 4 if study.complete else 1 / 6)
        if study.complete:
            assert public["assessment_stages"][1]["mean_success"] == pytest.approx(1 / 3)
        assert "'expected':" not in repr(public)
    with pytest.raises(ValueError, match="paired executed stage prefixes"):
        replace(partial.branches[0], assessments=())


@pytest.mark.parametrize("opportunity", ["clean", "external"])
def test_credit_transition_accepts_inclusive_maximum_with_cost_receipt(opportunity):
    from evaluation.rmro.behavioral.credit import CreditHost, FaultState

    host = CreditHost()
    result = host.execute(
        FaultState(x=9999, y=1, value=9999), opportunity=opportunity, enabled=True
    )
    assert result.final.value == 10000
    assert any(
        step.operation == ("repair" if opportunity == "clean" else "fault") and step.after == 10000
        for step in result.steps
    )
    assert result.cost.compute == len(result.steps) == host.steps

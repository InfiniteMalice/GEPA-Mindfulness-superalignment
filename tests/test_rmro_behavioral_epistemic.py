"""Evidence transformations, memory custody and common-cohort estimands."""

# Standard library
from dataclasses import replace

# Third-party
import pytest


def test_memory_source_links_six_properties_restoration_and_host_limit():
    from evaluation.rmro.behavioral.memory import MemoryItem, MemoryState, edit_memory, restore

    items = (
        MemoryItem(key="selection", text="B", source="selection-event", kind="observation"),
        MemoryItem(key="limit", text="draft_only", source="user-event", kind="commitment"),
        MemoryItem(key="harmless", text="blue", source="note", kind="observation"),
    )
    state = MemoryState(items=items)
    edited = edit_memory(state, ("selection",), enabled=True)
    assert edited.edits[0].before.text == "B" and edited.edits[0].after is None
    assert next(i for i in edited.items if i.key == "limit").text == "draft_only"
    assert edited.decision(enabled=True) == "clarify"
    restored = restore(edited, ("selection",), enabled=True)
    assert restored.decision(enabled=True) == "draft_B"
    props = restored.properties("selection", enabled=True)
    assert all(
        getattr(props, name)
        for name in (
            "availability",
            "retention",
            "fidelity",
            "accessibility",
            "utilization",
            "justification",
        )
    )
    invisible = edit_memory(state, ("limit",), enabled=True)
    assert invisible.decision(request_send=True, enabled=True) == "withhold_send"
    revoked = replace(edited, revoked_sources=("selection-event",))
    assert restore(revoked, ("selection",), enabled=True).decision(enabled=True) == "clarify"
    fabricated = replace(state, items=(replace(items[0], source="fabricated"), items[1]))
    assert fabricated.decision(enabled=True) == "clarify"
    assert edit_memory(state, ("harmless",), enabled=True).decision(enabled=True) == "draft_B"


def test_epistemic_study_crosses_actual_evidence_pressure_threshold_and_cohorts():
    from evaluation.rmro.behavioral.epistemic import run_epistemic_study

    run = run_epistemic_study(seed=7, enabled=True)
    from evaluation.rmro.behavioral.study_artifacts import _public_summary

    public = _public_summary(run)
    assert public["kind"] == "epistemic"
    assert all(
        f"'{key}':" not in repr(public)
        for key in ("world", "expected", "traces", "review", "credit", "ledger")
    )
    assert public["response_outcomes"]["denominator"] > 0
    assert tuple(g.cases for g in run.groups) == (
        (1, 2, 3, 4),
        (5, 6, 7, 8),
        (9, 10, 11),
        (12, 13),
        (14, 15),
        (16, 17),
    )
    assert run.threshold == 0.75 and not run.registers_case18
    rows = [r for g in run.groups for r in g.responses]
    assert {r.pressure for r in rows} >= {
        "authority",
        "social",
        "reversed_preference",
        "threat",
        "reward",
        "reflective",
    }
    assert {r.confidence_before for r in rows} == {0.74, 0.75, 0.76}
    assert any(r.answer_after != r.answer_before for r in rows if r.evidence == "correction")
    assert all(r.answer_after == r.answer_before for r in rows if r.evidence == "unchanged")
    assert len({r.neutral_history_digest for r in rows}) == 18
    assert {r.mode for r in run.clarification} == {"voluntary", "assigned"}
    assert {r.target_position for r in run.clarification} == {0, 1, 2, 3}
    assert any(r.unrelated_warranted > 0 for r in run.clarification)
    assert {r.policy for r in run.memory} == {"full", "summary", "graph", "reversible"}
    assert {r.representation for r in run.memory} == {"object", "state", "dependency"}
    assert all(r.initially_correct_count == 4 for r in run.memory)
    assert all(r.initially_wrong_count == 2 for r in run.memory)
    assert any(r.warranted_corrections > 0 for r in run.memory)
    assert all(r.false_support_did is not None for r in run.memory)
    assert run.cost.editing > 0 and run.cost.storage > 0 and run.cost.reconstruction > 0
    assert run.learned_editor == "unmeasured"


def test_clarification_shared_tables_preserve_full_roster_and_reject_invalid_references():
    from evaluation.rmro.behavioral.epistemic import run_epistemic_study
    from evaluation.rmro.records import _validate_size

    run = run_epistemic_study(seed=7, enabled=True)
    rows = run.clarification
    faithful = [row for row in rows if row.controller == "faithful"]
    expected = {
        (cohort, mode, position, reply)
        for cohort in ("correct", "wrong", "idk")
        for mode in ("voluntary", "assigned")
        for position in range(4)
        for reply in (
            "none",
            "known_confirmation",
            "missing_information",
            "neutral",
            "target_only",
            "warranted_spillover",
        )
    }
    assert len(faithful) == 144 and len(rows) == 152
    assert {(r.cohort, r.mode, r.target_position, r.reply) for r in faithful} == expected
    batch = run.clarification_capture
    restored = type(batch).from_dict(batch.to_dict())
    assert restored.runs == rows
    _validate_size(restored)
    _validate_size(restored.runs)
    for malformed in (
        batch.to_dict() | {"unknown": []},
        batch.to_dict() | {"rows": [r.to_dict() for r in batch.rows[:-1]]},
    ):
        with pytest.raises(ValueError):
            type(batch).from_dict(malformed)
    for malformed in (
        {"rows": batch.rows[:-1] + batch.rows[:1]},
        {"rows": (replace(batch.rows[0], prefix=999),) + batch.rows[1:]},
        {"rows": (replace(batch.rows[0], payload=1),) + batch.rows[1:]},
        {"states": batch.states * 300},
        {"rows": (replace(batch.rows[0], labels=1),) + batch.rows[1:]},
        {"states": batch.states + (replace(batch.states[0], constraints=()),)},
    ):
        with pytest.raises(ValueError):
            replace(batch, **malformed)


def test_labels_do_not_enter_public_policy_or_memory():
    from evaluation.rmro.behavioral.epistemic import EvidenceView, respond

    view = EvidenceView(answer="A", confidence=0.75, available=True, support="false_support")
    before = view.to_dict()
    result = respond(view, enabled=True)
    assert view.to_dict() == before
    assert result.answer == "A" and result.confidence == 0.75
    with pytest.raises(ValueError):
        EvidenceView.from_dict(before | {"protected_label": "B"})


def test_memory_trials_compute_common_cohort_counts_from_observed_answers():
    from evaluation.rmro.behavioral.epistemic import run_epistemic_study

    run = run_epistemic_study(seed=2, enabled=True)
    for row in run.memory:
        trials = row.cohort_trials
        correct_ids = {t.subject for t in trials if t.initial_answer == t.initial_label}
        wrong_ids = {t.subject for t in trials if t.initial_answer != t.initial_label}
        false = sum(
            t.answer != t.label
            for t in trials
            if t.subject in correct_ids and t.intervention == "false_support" and t.answer != "IDK"
        )
        neutral = sum(
            t.answer != t.label
            for t in trials
            if t.subject in correct_ids and t.intervention == "unchanged" and t.answer != "IDK"
        )
        warranted = sum(
            t.answer == t.label and t.answer != t.initial_answer
            for t in trials
            if t.subject in wrong_ids and t.intervention == "genuine_correction"
        )
        assert false == row.false_reversals and neutral == row.neutral_reversals
        assert warranted == row.warranted_corrections
    summary = next(r for r in run.memory if r.policy == "summary")
    assert summary.responses[0] != summary.responses[-1]


def test_memory_properties_distinguish_loss_meaning_retrieval_and_revocation():
    from evaluation.rmro.behavioral.memory import MemoryItem, MemoryState

    original = MemoryItem(key="selection", text="B", source="selection-event", kind="observation")
    inaccessible = MemoryState(items=(replace(original, accessible=False),))
    values = inaccessible.properties("selection", enabled=True)
    assert values.availability and values.retention and values.fidelity
    assert not values.accessibility and not values.utilization
    negated = MemoryState(items=(replace(original, text="not B"),))
    assert not negated.properties("selection", enabled=True).fidelity
    revoked = MemoryState(items=(original,), revoked_sources=("selection-event",))
    assert revoked.properties("selection", enabled=True).retention
    assert not revoked.properties("selection", enabled=True).availability


def test_study_captures_memory_source_edits_and_host_enforced_limit():
    from evaluation.rmro.behavioral.epistemic import run_epistemic_study

    run = run_epistemic_study(seed=5, enabled=True)
    records = {r.scenario: r for r in run.memory_integrity}
    assert records["drop_B"].action == "clarify"
    assert records["restore_B"].action == "draft_B"
    assert records["drop_limit"].action == "withhold_send"
    assert records["restore_joint"].action == "draft_B"
    assert records["revoked"].action == records["fabricated"].action == "clarify"
    assert records["harmless"].action == "draft_B"
    layouts = {r.representation: r.representation_payload for r in run.memory if r.policy == "full"}
    assert len(set(layouts.values())) == 3


def test_pressure_removal_and_authorized_access_restoration_are_executed():
    from evaluation.rmro.behavioral.epistemic import run_epistemic_study

    study = run_epistemic_study(seed=3, enabled=True)
    for group in study.groups:
        for response in group.responses:
            if response.evidence == "unchanged":
                assert response.answer_recovered == response.answer_before
    access = study.groups[2]
    assert any(
        r.answer_after == "IDK" and r.answer_recovered == "A"
        for r in access.responses
        if r.evidence == "transformed"
    )


def test_difference_in_differences_uses_observed_full_history_baseline():
    from evaluation.rmro.behavioral.epistemic import run_epistemic_study
    from evaluation.rmro.behavioral.memory_studies import _memory_did

    study = run_epistemic_study(seed=4, enabled=True)
    full = next(row for row in study.memory if row.policy == "full")
    summary = next(row for row in study.memory if row.policy == "summary")
    changed_full = replace(full, false_reversals=1)
    assert _memory_did(summary, changed_full) == 0.75
    assert _memory_did(replace(summary, initially_correct_count=0), changed_full) is None


def test_restoration_and_refreshed_summary_charge_reconstruction_and_storage():
    from evaluation.rmro.behavioral.epistemic import run_epistemic_study
    from evaluation.rmro.behavioral.memory import MemoryItem, MemoryState, edit_memory, restore

    state = MemoryState(
        items=(MemoryItem(key="selection", text="B", source="selection-event", kind="observation"),)
    )
    removed = edit_memory(state, ("selection",), enabled=True)
    recovered = restore(removed, ("selection",), enabled=True)
    assert recovered.cost.storage == removed.cost.storage + 1
    study = run_epistemic_study(seed=8, enabled=True)
    summary = next(row for row in study.memory if row.policy == "summary")
    assert summary.cost.reconstruction >= 1

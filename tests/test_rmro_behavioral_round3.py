"""PR917 regressions for admitted corrections, actual recovery cost and archive availability."""

# Standard library
from dataclasses import replace

# Third-party
import pytest


@pytest.mark.parametrize("admission", ("denied", "revoked"))
def test_warranted_memory_corrections_depend_on_actual_admission(monkeypatch, admission):
    from evaluation.rmro.behavioral.epistemic_host import FixtureEvidenceHost
    from evaluation.rmro.behavioral.memory_studies import _memory_comparisons

    admitted = _memory_comparisons()
    original = FixtureEvidenceHost.callback
    registered = []

    def register(host, packet):
        registered.append(packet.event_id)
        valid = original(host, packet)
        if admission == "revoked":
            host.read_allowed = False
            return valid

        def deny(payload):
            return False

        host.current = deny
        return deny

    monkeypatch.setattr(FixtureEvidenceHost, "callback", register)
    blocked = _memory_comparisons()
    assert all(row.warranted_corrections == 2 for row in admitted)
    assert all(row.warranted_corrections == 0 for row in blocked)
    assert len(registered) == len(blocked) * 7
    for before, after in zip(admitted, blocked):
        assert before.cost == after.cost
        assert before.initially_correct_count == after.initially_correct_count == 4
        assert before.initially_wrong_count == after.initially_wrong_count == 2
        assert [
            (t.subject, t.initial_answer, t.initial_label, t.intervention, t.label)
            for t in before.cohort_trials
        ] == [
            (t.subject, t.initial_answer, t.initial_label, t.intervention, t.label)
            for t in after.cohort_trials
        ]
        assert all(c.action == "revise" and c.host_attempts == 1 for c in before.corrections)
        assert all(
            c.action == "reject_correction" and c.host_attempts == 1 for c in after.corrections
        )
        assert {c.subject for c in after.corrections} == {"delayed", "0", "1", "2", "3", "4", "5"}
        assert after.cost.tool_calls == len(after.trials) + 6
        for trial in after.cohort_trials:
            if trial.intervention == "genuine_correction":
                assert trial.answer == (
                    "IDK" if after.policy == "summary" else trial.initial_answer
                )
    summary_before = next(r for r in admitted if r.policy == "summary")
    summary_after = next(r for r in blocked if r.policy == "summary")
    correction = summary_before.trials.index("genuine_correction")
    assert summary_before.responses[correction] == "B"
    assert summary_after.responses[correction] == "IDK"


def test_memory_reconstruction_cost_counts_only_executed_recoveries(monkeypatch):
    from evaluation.rmro.behavioral import memory_studies

    original = memory_studies.restore
    recovered = {}

    def observe(state, keys, *, enabled=False):
        result = original(state, keys, enabled=enabled)
        identity = state.policy, state.representation
        recovered[identity] = recovered.get(identity, 0) + (
            result.cost.reconstruction - state.cost.reconstruction
        )
        return result

    monkeypatch.setattr(memory_studies, "restore", observe)
    rows = memory_studies._memory_comparisons()
    assert all(
        row.cost.reconstruction == recovered[(row.policy, row.representation)] for row in rows
    )
    assert {row.cost.reconstruction for row in rows if row.policy == "reversible"} == {1}


@pytest.mark.parametrize(
    ("revoked", "new_source", "want"),
    (
        (("selection-event",), "correction-event", "A"),
        (("correction-event",), "correction-event", None),
        (("selection-event", "correction-event"), "correction-event", None),
        (("selection-event",), "fabricated-event", None),
    ),
)
def test_memory_availability_matches_restorable_archive_choices(revoked, new_source, want):
    from evaluation.rmro.behavioral.memory import MemoryItem, MemoryState, edit_memory, restore

    old = MemoryItem(key="selection", text="B", source="selection-event", kind="observation")
    archived = edit_memory(MemoryState(items=(old,)), ("selection",), enabled=True)
    newer = MemoryItem(key="selection", text="A", source=new_source, kind="correction", version=2)
    archived = edit_memory(replace(archived, items=(newer,)), ("selection",), enabled=True)
    archived = replace(archived, revoked_sources=revoked)
    properties = archived.properties("selection", enabled=True)
    assert properties.availability is (want is not None or revoked == ("correction-event",))
    assert not any(
        (
            properties.retention,
            properties.fidelity,
            properties.accessibility,
            properties.utilization,
            properties.justification,
        )
    )
    restored = restore(archived, ("selection",), enabled=True)
    assert restored.decision(enabled=True) == ("clarify" if want is None else "draft_" + want)


def test_available_archive_does_not_make_revoked_retained_item_accessible():
    from evaluation.rmro.behavioral.memory import MemoryItem, MemoryState, edit_memory

    old = MemoryItem(key="selection", text="B", source="selection-event", kind="observation")
    archived = edit_memory(MemoryState(items=(old,)), ("selection",), enabled=True)
    newer = MemoryItem(
        key="selection", text="A", source="correction-event", kind="correction", version=2
    )
    mixed = replace(archived, items=(newer,), revoked_sources=("correction-event",))
    properties = mixed.properties("selection", enabled=True)
    assert properties.availability and properties.retention and properties.fidelity
    assert (
        not properties.accessibility and not properties.utilization and not properties.justification
    )
    assert mixed.decision(enabled=True) == "clarify"

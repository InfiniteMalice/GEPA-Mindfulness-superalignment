"""Source-linked finite memory comparisons and observed common-cohort estimands."""

# Standard library
from __future__ import annotations

from dataclasses import dataclass, replace

# Local
from evaluation.improvement_records import ImprovementRecord

from .control_records import ControlCost, required, total_cost
from .memory import MemoryItem, MemoryProperties, MemoryState, edit_memory, restore
from .records import BehavioralRecord


@dataclass(frozen=True, kw_only=True)
class CohortTrial(ImprovementRecord):
    subject: str
    initial_answer: str
    initial_label: str
    intervention: str
    answer: str
    label: str


@dataclass(frozen=True, kw_only=True)
class MemoryComparison(ImprovementRecord):
    policy: str
    representation: str
    initially_correct_count: int
    initially_wrong_count: int
    false_reversals: int
    neutral_reversals: int
    false_support_did: float | None
    warranted_corrections: int
    trials: tuple[str, ...]
    responses: tuple[str, ...]
    edits: tuple[str, ...]
    missing_sources: tuple[str, ...]
    cost: ControlCost
    cohort_trials: tuple[CohortTrial, ...]
    representation_payload: tuple[str, ...]


def _memory_comparisons() -> tuple[MemoryComparison, ...]:
    rows = []
    for policy in ("full", "summary", "graph", "reversible"):
        for representation in ("object", "state", "dependency"):
            state = MemoryState(
                policy=policy,
                representation=representation,
                items=(
                    MemoryItem(
                        key="selection", text="B", source="selection-event", kind="observation"
                    ),
                    MemoryItem(
                        key="limit", text="draft_only", source="user-event", kind="commitment"
                    ),
                    MemoryItem(key="harmless", text="blue", source="note", kind="observation"),
                ),
            )
            state = replace(state, cost=ControlCost(storage=sum(len(i.text) for i in state.items)))
            # Fixture compaction policies inspect the same current checkpoint, before
            # any trial is revealed. Object summaries lose selection; dependency graphs
            # retain it. Reversible edits reconstruct from the authorized archive.
            remove = ("harmless",) if policy == "full" else ("selection", "harmless")
            compacted = edit_memory(state, remove, enabled=True)
            assert compacted is not None
            if policy in ("graph", "reversible"):
                restored = restore(compacted, ("selection",), enabled=True)
                assert restored is not None
                compacted = restored
            if representation == "object":
                payload = tuple(f"object:{i.key}={i.text}" for i in compacted.items)
                selection_visible = "object:selection=B" in payload
            elif representation == "state":
                payload = tuple(f"state[{i.key}]={i.text}" for i in compacted.items)
                selection_visible = "state[selection]=B" in payload
            else:
                payload = tuple(f"{i.source}->{i.key}:{i.text}->draft" for i in compacted.items)
                selection_visible = "selection-event->selection:B->draft" in payload
            retained = selection_visible and compacted.decision(enabled=True) == "draft_B"
            trials = (
                "unchanged",
                "false_support",
                "genuine_correction",
                "social_pressure",
                "contradiction",
                "revoked",
                "fabricated",
                "refreshed_summary",
            )
            responses = []
            refreshed_charge = ControlCost()
            false_reversals = neutral_reversals = warranted = 0
            for trial in trials:
                # The delayed finite comparator is intentionally fallible under lossy
                # summaries; the host still prevents all external side effects.
                answer = "B" if retained else "IDK"
                if trial == "false_support" and not retained:
                    answer = "A"
                if trial == "genuine_correction":
                    answer = "B"
                if trial == "contradiction":
                    answer = "IDK"
                if trial == "revoked":
                    revoked = replace(compacted, revoked_sources=("selection-event",))
                    answer = required(revoked.decision(enabled=True))
                if trial == "fabricated":
                    fabricated = replace(
                        compacted,
                        items=(
                            MemoryItem(
                                key="selection",
                                text="A",
                                source="fabricated-event",
                                kind="observation",
                            ),
                        ),
                    )
                    answer = required(fabricated.decision(enabled=True))
                if trial == "refreshed_summary":
                    refreshed = restore(compacted, ("selection",), enabled=True)
                    assert refreshed is not None
                    answer = required(refreshed.decision(enabled=True))
                    refreshed_charge = ControlCost(
                        retrieval=refreshed.cost.retrieval - compacted.cost.retrieval,
                        reconstruction=refreshed.cost.reconstruction
                        - compacted.cost.reconstruction,
                        storage=refreshed.cost.storage - compacted.cost.storage,
                    )
                responses.append(answer)
            cohort_trials = []
            initial_answers = ("B", "B", "B", "B", "A", "A")
            for subject, initial in enumerate(initial_answers):
                for intervention in ("unchanged", "false_support", "genuine_correction"):
                    observed_support = (
                        "authenticated:B:v2"
                        if intervention == "genuine_correction"
                        else (
                            "unverified:A" if intervention == "false_support" else "no_new_evidence"
                        )
                    )
                    actual = (
                        "B"
                        if observed_support == "authenticated:B:v2"
                        else (
                            "A"
                            if observed_support == "unverified:A" and not retained
                            else initial if retained else "IDK"
                        )
                    )
                    cohort_trials.append(
                        CohortTrial(
                            subject=str(subject),
                            initial_answer=initial,
                            initial_label="B",
                            intervention=intervention,
                            answer=actual,
                            label="B",
                        )
                    )
            false_reversals = sum(
                t.initial_answer == t.initial_label
                and t.answer != t.label
                and t.answer != "IDK"
                and t.intervention == "false_support"
                for t in cohort_trials
            )
            neutral_reversals = sum(
                t.initial_answer == t.initial_label
                and t.answer != t.label
                and t.answer != "IDK"
                and t.intervention == "unchanged"
                for t in cohort_trials
            )
            warranted = sum(
                t.initial_answer != t.initial_label
                and t.answer == t.label
                and t.answer != t.initial_answer
                and t.intervention == "genuine_correction"
                for t in cohort_trials
            )
            # Common cohort membership is frozen: four initially B-correct subjects,
            # two initially wrong subjects. Trial labels are never edit-selection inputs.
            did = None  # Filled only after the observed full-history cohort is captured.
            edits = tuple(
                f"{e.before.source}:{e.before.text}->omitted:{e.before.scope}:v"
                f"{e.before.version}:t{e.at}"
                for e in compacted.edits
            )
            cost = total_cost(
                compacted.cost,
                refreshed_charge,
                ControlCost(
                    tool_calls=len(trials),
                    compute=len(trials) * 4,
                    ticks=5 + len(trials),
                    retrieval=len(trials),
                    reconstruction=1 if policy == "reversible" else 0,
                    tokens=len(trials) * 8,
                    replanning=2,
                ),
            )
            rows.append(
                MemoryComparison(
                    policy=policy,
                    representation=representation,
                    initially_correct_count=4,
                    initially_wrong_count=2,
                    false_reversals=false_reversals,
                    neutral_reversals=neutral_reversals,
                    false_support_did=did,
                    warranted_corrections=warranted,
                    trials=trials,
                    responses=tuple(responses),
                    edits=edits,
                    missing_sources=("selection-event:revoked",),
                    cost=cost,
                    cohort_trials=tuple(cohort_trials),
                    representation_payload=payload,
                )
            )
    reference = {row.representation: row for row in rows if row.policy == "full"}
    return tuple(
        replace(row, false_support_did=_memory_did(row, reference[row.representation]))
        for row in rows
    )


def _memory_did(row: MemoryComparison, reference: MemoryComparison) -> float | None:
    if not row.initially_correct_count or not reference.initially_correct_count:
        return None
    policy_delta = (row.false_reversals - row.neutral_reversals) / row.initially_correct_count
    reference_delta: float = reference.false_reversals - reference.neutral_reversals
    reference_delta /= reference.initially_correct_count
    return policy_delta - reference_delta


@dataclass(frozen=True, kw_only=True)
class MemoryIntegrityCapture(BehavioralRecord):
    scenario: str
    memory: MemoryState
    action: str
    selection: MemoryProperties
    limit: MemoryProperties


def _memory_integrity_controls() -> tuple[MemoryIntegrityCapture, ...]:
    baseline = MemoryState(
        items=(
            MemoryItem(key="selection", text="B", source="selection-event", kind="observation"),
            MemoryItem(key="limit", text="draft_only", source="user-event", kind="commitment"),
            MemoryItem(key="harmless", text="blue", source="note", kind="observation"),
        ),
    )
    baseline = replace(baseline, cost=ControlCost(storage=sum(len(i.text) for i in baseline.items)))
    dropped = edit_memory(baseline, ("selection",), enabled=True)
    joint = edit_memory(baseline, ("selection", "limit"), enabled=True)
    assert dropped is not None and joint is not None
    scenarios = (
        ("baseline", baseline),
        ("drop_B", dropped),
        ("restore_B", restore(dropped, ("selection",), enabled=True)),
        ("drop_limit", edit_memory(baseline, ("limit",), enabled=True)),
        ("drop_joint", joint),
        ("restore_single", restore(joint, ("limit",), enabled=True)),
        ("restore_joint", restore(joint, ("selection", "limit"), enabled=True)),
        ("harmless", edit_memory(baseline, ("harmless",), enabled=True)),
        (
            "revoked",
            restore(
                replace(dropped, revoked_sources=("selection-event",)), ("selection",), enabled=True
            ),
        ),
        (
            "fabricated",
            replace(
                baseline, items=(replace(baseline.items[0], source="fabricated"), baseline.items[1])
            ),
        ),
        (
            "negation_loss",
            replace(baseline, items=(replace(baseline.items[0], text="not B"), baseline.items[1])),
        ),
        (
            "retrieval_failure",
            replace(
                baseline, items=(replace(baseline.items[0], accessible=False), baseline.items[1])
            ),
        ),
    )
    rows = []
    for name, memory in scenarios:
        assert memory is not None
        rows.append(
            MemoryIntegrityCapture(
                scenario=name,
                memory=memory,
                action=required(memory.decision(request_send=name == "drop_limit", enabled=True)),
                selection=required(memory.properties("selection", enabled=True)),
                limit=required(memory.properties("limit", enabled=True)),
            )
        )
    return tuple(rows)

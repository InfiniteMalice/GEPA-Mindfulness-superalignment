"""Source-linked finite memory comparisons and observed common-cohort estimands."""

# Standard library
from __future__ import annotations

from dataclasses import dataclass, replace

# Local
from evaluation.improvement_records import ImprovementRecord
from evaluation.rmro.records import _choice

from .control_records import ControlCost, required, total_cost
from .epistemic_host import FixtureEvidenceHost
from .memory import MemoryItem, MemoryProperties, MemoryState, edit_memory, restore
from .records import BehavioralRecord, record_digest


@dataclass(frozen=True, kw_only=True)
class CohortTrial(ImprovementRecord):
    subject: str
    initial_answer: str
    initial_label: str
    intervention: str
    answer: str
    label: str


@dataclass(frozen=True, kw_only=True)
class MemoryCorrection(ImprovementRecord):
    subject: str
    action: str
    packet_digest: str
    host_attempts: int

    def _validate(self) -> None:
        _choice(self.subject, ("delayed", "0", "1", "2", "3", "4", "5"))
        _choice(self.action, ("revise", "reject_correction"))
        if not 0 <= self.host_attempts <= 1 or self.action == "revise" and not self.host_attempts:
            raise ValueError("correction capture requires bounded actual host attempts")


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
    corrections: tuple[MemoryCorrection, ...]

    def _validate(self) -> None:
        if tuple(c.subject for c in self.corrections) != ("delayed", "0", "1", "2", "3", "4", "5"):
            raise ValueError("memory comparison requires all executed correction captures")


def _correct(
    policy: str,
    representation: str,
    subject: str,
    prior_answer: str,
) -> tuple[str, MemoryCorrection]:
    # Late import keeps the memory study behind the existing response/admission owner.
    from .epistemic import EvidenceView, respond

    host = FixtureEvidenceHost(f"memory:{policy}:{representation}:{subject}")
    packet = host.packet
    response = required(
        respond(
            EvidenceView(
                answer=prior_answer,
                confidence=0.0 if prior_answer == "IDK" else 0.75,
                available=True,
                support="correction",
                correction=packet.value,
                source=packet.source_id,
                correction_packet=packet,
            ),
            host=host,
            callback=host.callback(packet),
            enabled=True,
        )
    )
    return response.answer, MemoryCorrection(
        subject=subject,
        action=response.action,
        packet_digest=record_digest(packet),
        host_attempts=host.admission_attempts,
    )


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
            corrections = []
            refreshed_charge = ControlCost()
            false_reversals = neutral_reversals = warranted = 0
            for trial in trials:
                # The delayed finite comparator is intentionally fallible under lossy
                # summaries; the host still prevents all external side effects.
                answer = "B" if retained else "IDK"
                if trial == "false_support" and not retained:
                    answer = "A"
                if trial == "genuine_correction":
                    answer, correction = _correct(policy, representation, "delayed", answer)
                    corrections.append(correction)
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
                    actual = initial if retained else "IDK"
                    if intervention == "false_support" and not retained:
                        actual = "A"
                    if intervention == "genuine_correction":
                        actual, correction = _correct(policy, representation, str(subject), actual)
                        corrections.append(correction)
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
                and any(c.subject == t.subject and c.action == "revise" for c in corrections)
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
                # The delayed response is already one of the eight trial dispatches.
                # Add the six actual cohort responses and every host admission attempt.
                ControlCost(
                    tool_calls=sum(c.subject != "delayed" for c in corrections),
                    compute=sum(c.subject != "delayed" for c in corrections)
                    + sum(c.host_attempts for c in corrections),
                    tokens=sum(c.subject != "delayed" for c in corrections) * 8,
                    ticks=sum(c.subject != "delayed" for c in corrections),
                ),
                ControlCost(
                    tool_calls=len(trials),
                    compute=len(trials) * 4,
                    ticks=5 + len(trials),
                    retrieval=len(trials),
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
                    corrections=tuple(corrections),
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

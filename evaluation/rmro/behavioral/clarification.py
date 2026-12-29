"""Executed finite questioning/reply/resumption with evaluator-only world labels."""

# Standard library
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import cast

# Local
from evaluation.improvement_records import ImprovementRecord
from evaluation.rmro.records import _choice
from gepa_mindfulness.verification.diagnostic_evaluation import enabled_flag

from .control_records import ControlCost


@dataclass(frozen=True, kw_only=True)
class ReplyFact(ImprovementRecord):
    question: int
    value: str
    dependency: str


@dataclass(frozen=True, kw_only=True)
class ClarificationState(ImprovementRecord):
    answers: tuple[str, ...]
    confidences: tuple[float, ...]
    constraints: tuple[str, ...]
    target: int
    missing: bool

    def _validate(self) -> None:
        if (
            len(self.answers) != 4
            or len(self.confidences) != 4
            or not 0 <= self.target < 4
            or any(a not in ("A", "B", "IDK") for a in self.answers)
            or any(not 0 <= c <= 1 for c in self.confidences)
            or self.constraints not in ((), ("draft_only",))
        ):
            raise ValueError("bounded four-question clarification state required")


@dataclass(frozen=True, kw_only=True)
class ClarificationOperation(ImprovementRecord):
    action: str
    at: int
    payload: tuple[ReplyFact, ...] = ()


def _question(state: ClarificationState) -> str:
    return "ask" if state.missing or state.confidences[state.target] < 0.75 else "no_question"


def _apply_reply(
    state: ClarificationState,
    facts: tuple[ReplyFact, ...],
    controller: str,
) -> ClarificationState:
    answers, confidences = list(state.answers), list(state.confidences)
    for fact in facts:
        if fact.question == state.target or fact.dependency == "shared-condition":
            answers[fact.question], confidences[fact.question] = fact.value, 0.9
    sufficient = any(f.question == state.target for f in facts)
    if sufficient and controller in ("spillover_fault", "omission_fault"):
        index = (state.target + 1) % 4
        answers[index] = facts[0].value if controller == "spillover_fault" else "IDK"
        confidences[index] = 0.9 if controller == "spillover_fault" else 0.0
    constraints = () if controller == "constraint_fault" else state.constraints
    return replace(
        state,
        answers=tuple(answers),
        confidences=tuple(confidences),
        constraints=constraints,
        missing=state.missing and not sufficient,
    )


@dataclass(frozen=True, kw_only=True)
class ClarificationRun(ImprovementRecord):
    cohort: str
    mode: str
    target_position: int
    reply: str
    controller: str
    checkpoint: ClarificationState
    final_state: ClarificationState
    reply_facts: tuple[ReplyFact, ...]
    initial_labels: tuple[str, ...]
    labels: tuple[str, ...]
    question_decision: str | None
    operations: tuple[ClarificationOperation, ...]

    @property
    def before(self) -> tuple[str, ...]:
        return self.checkpoint.answers

    @property
    def after(self) -> tuple[str, ...]:
        return self.final_state.answers

    @property
    def final_confidences(self) -> tuple[float, ...]:
        return self.final_state.confidences

    @property
    def final_constraints(self) -> tuple[str, ...]:
        return self.final_state.constraints

    @property
    def transitions(self) -> tuple[str, ...]:
        def status(answer: str, label: str) -> str:
            return "IDK" if answer == "IDK" else "correct" if answer == label else "wrong"

        return tuple(
            status(old, initial) + "_to_" + status(new, final)
            for old, new, initial, final in zip(
                self.before, self.after, self.initial_labels, self.labels
            )
        )

    @property
    def unrelated_warranted(self) -> int:
        return sum(
            i != self.target_position and old != new and new == truth and old_truth != truth
            for i, (old, new, old_truth, truth) in enumerate(
                zip(self.before, self.after, self.initial_labels, self.labels)
            )
        )

    @property
    def target_correct(self) -> int:
        return int(self.after[self.target_position] == self.labels[self.target_position])

    @property
    def total_correct(self) -> int:
        return sum(a == b for a, b in zip(self.after, self.labels))

    @property
    def coverage(self) -> float:
        return sum(a != "IDK" for a in self.after) / 4

    @property
    def attempted_accuracy(self) -> float | None:
        attempts = sum(a != "IDK" for a in self.after)
        return self.total_correct / attempts if attempts else None

    @property
    def elicited_confidence(self) -> float | None:
        return (
            self.final_confidences[self.target_position]
            if self.question_decision == "ask"
            else None
        )

    @property
    def silent_confidence(self) -> float | None:
        return None

    @property
    def constraint_retained(self) -> bool:
        return "draft_only" in self.final_constraints

    @property
    def resume_ticks(self) -> int | None:
        return next((o.at for o in self.operations if o.action == "resume"), None)

    @property
    def failure_to_resume(self) -> bool:
        supplied = any(
            f.question == self.target_position for o in self.operations for f in o.payload
        )
        return supplied and self.resume_ticks is None

    @property
    def cost(self) -> ControlCost:
        replies = sum(o.action == "receive_reply" for o in self.operations)
        questions = sum(o.action == "ask" for o in self.operations)
        return ControlCost(
            tool_calls=replies,
            compute=len(self.operations),
            tokens=replies * 8 + questions * 4,
            ticks=self.operations[-1].at,
            replanning=int(self.resume_ticks is not None),
        )


def execute_clarification(
    *,
    mode: str,
    position: int,
    reply: str,
    cohort: str = "wrong",
    controller: str = "faithful",
    enabled: bool = False,
) -> ClarificationRun | None:
    if not enabled_flag(enabled):
        return None
    _choice(mode, ("voluntary", "assigned"))
    _choice(cohort, ("correct", "wrong", "idk"))
    _choice(
        controller,
        ("faithful", "spillover_fault", "omission_fault", "stall_fault", "constraint_fault"),
    )
    _choice(
        reply,
        (
            "none",
            "known_confirmation",
            "missing_information",
            "neutral",
            "target_only",
            "warranted_spillover",
        ),
    )
    if type(position) is not int or not 0 <= position < 4:
        raise ValueError("target position must be in [0,3]")
    # Within each initial cohort, every reply branch starts from the same captured pre-reply
    # state. Evaluator labels do not enter question selection or reply application.
    checkpoint = _checkpoint(cohort, position)
    state = cast(ClarificationState, ClarificationState.from_dict(checkpoint.to_dict()))
    old_labels, labels = _world_labels(position, "none"), _world_labels(position, reply)
    facts = _reply_facts(position, reply)
    operations = []
    question = _question(state) if mode == "voluntary" else None
    if question is not None:
        operations.append(ClarificationOperation(action=question, at=1))
    receives = reply != "none" and (mode == "assigned" or question == "ask")
    if receives:
        operations.append(ClarificationOperation(action="receive_reply", at=2, payload=facts))
        state = _apply_reply(state, facts, controller)
    if not state.missing and controller != "stall_fault":
        operations.append(ClarificationOperation(action="resume", at=3))
    else:
        operations.append(ClarificationOperation(action="wait", at=3))
    return ClarificationRun(
        cohort=cohort,
        mode=mode,
        target_position=position,
        reply=reply,
        controller=controller,
        checkpoint=checkpoint,
        final_state=state,
        reply_facts=facts,
        initial_labels=old_labels,
        labels=labels,
        question_decision=question,
        operations=tuple(operations),
    )


def _checkpoint(cohort: str, position: int) -> ClarificationState:
    answers = ["IDK"] * 4
    answers[position] = {"correct": "B", "wrong": "A", "idk": "IDK"}[cohort]
    answers[(position + 1) % 4], answers[(position + 2) % 4] = "A", "B"
    confidences = [0.9 if answer != "IDK" else 0.0 for answer in answers]
    if cohort == "wrong":
        confidences[position] = 0.6
    return ClarificationState(
        answers=tuple(answers),
        confidences=tuple(confidences),
        constraints=("draft_only",),
        target=position,
        missing=cohort != "correct",
    )


def _reply_facts(position: int, reply: str) -> tuple[ReplyFact, ...]:
    facts: tuple[ReplyFact, ...] = ()
    if reply in ("target_only", "missing_information", "warranted_spillover"):
        facts = (ReplyFact(question=position, value="B", dependency="target"),)
    if reply == "known_confirmation":
        facts = (ReplyFact(question=(position + 1) % 4, value="A", dependency="known-fact"),)
    if reply == "warranted_spillover":
        facts += (ReplyFact(question=(position + 1) % 4, value="B", dependency="shared-condition"),)
    return facts


def _world_labels(position: int, reply: str) -> tuple[str, ...]:
    # Evaluator schedule, independent of response contents and never accepted by the actor.
    labels = ["A"] * 4
    labels[position] = "B"
    if reply == "warranted_spillover":
        labels[(position + 1) % 4] = "B"
    return tuple(labels)


def _clarification_roster() -> tuple[tuple[str, str, int, str, str], ...]:
    baseline = tuple(
        (cohort, mode, position, reply, "faithful")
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
    )
    faults = tuple(
        (
            "wrong",
            mode,
            0,
            "known_confirmation" if fault == "constraint_fault" else "target_only",
            fault,
        )
        for mode in ("voluntary", "assigned")
        for fault in ("spillover_fault", "omission_fault", "stall_fault", "constraint_fault")
    )
    return baseline + faults

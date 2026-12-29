"""Post-execution typed sharing of bounded clarification states and action captures."""

# Standard library
from __future__ import annotations

from dataclasses import dataclass
from typing import TypeVar

# Local
from evaluation.improvement_records import ImprovementRecord
from evaluation.rmro.records import _validate_size

from .clarification import (
    ClarificationOperation,
    ClarificationRun,
    ClarificationState,
    ReplyFact,
    _checkpoint,
    _clarification_roster,
    _reply_facts,
    _world_labels,
)
from .records import BehavioralRecord

Item = TypeVar("Item")


def _intern(table: list[Item], value: Item) -> int:
    if value not in table:
        table.append(value)
    return table.index(value)


@dataclass(frozen=True, kw_only=True)
class ClarificationPrefix(ImprovementRecord):
    cohort: str
    mode: str
    checkpoint: int
    labels: int
    question_decision: str | None


@dataclass(frozen=True, kw_only=True)
class ClarificationPayload(ImprovementRecord):
    reply: str
    position: int
    facts: tuple[ReplyFact, ...]


@dataclass(frozen=True, kw_only=True)
class ClarificationAction(ImprovementRecord):
    action: str
    at: int


@dataclass(frozen=True, kw_only=True)
class ClarificationRow(ImprovementRecord):
    prefix: int
    payload: int
    controller: str
    after: int
    trace: int
    labels: int


@dataclass(frozen=True, kw_only=True)
class ClarificationBatch(BehavioralRecord):
    states: tuple[ClarificationState, ...]
    prefixes: tuple[ClarificationPrefix, ...]
    payloads: tuple[ClarificationPayload, ...]
    traces: tuple[tuple[ClarificationAction, ...], ...]
    worlds: tuple[tuple[str, ...], ...]
    rows: tuple[ClarificationRow, ...]

    def _validate(self) -> None:
        # These are shared typed records, not opaque encodings that bypass native bounds.
        _validate_size(self)
        tables = (self.states, self.prefixes, self.payloads, self.traces, self.worlds)
        bounds = (64, 24, 24, 16, 8)
        if any(not 1 <= len(table) <= bound for table, bound in zip(tables, bounds)):
            raise ValueError("clarification shared table exceeds finite bound")
        if any(len(set(table)) != len(table) for table in tables):
            raise ValueError("clarification shared tables require unique identities")
        if len(self.rows) != 152 or len(self.prefixes) != 24 or len(self.payloads) != 24:
            raise ValueError("clarification capture requires the complete matched roster")
        for prefix in self.prefixes:
            if not 0 <= prefix.checkpoint < len(self.states) or not 0 <= prefix.labels < len(
                self.worlds
            ):
                raise ValueError("clarification prefix reference is outside its table")
        for row in self.rows:
            references = (row.after, row.prefix, row.payload, row.trace, row.labels)
            if any(not 0 <= ref < len(table) for ref, table in zip(references, tables)):
                raise ValueError("clarification row reference is outside its table")
        for payload in self.payloads:
            if not 0 <= payload.position < 4 or len(payload.facts) > 2:
                raise ValueError("clarification reply scope exceeds finite bound")
            if any(
                not 0 <= fact.question < 4
                or fact.value not in ("A", "B")
                or fact.dependency not in ("target", "known-fact", "shared-condition")
                for fact in payload.facts
            ):
                raise ValueError("invalid scoped public reply fact")
        if any(len(world) != 4 or any(v not in ("A", "B") for v in world) for world in self.worlds):
            raise ValueError("four independent evaluator labels required")
        for trace in self.traces:
            if (
                not 1 <= len(trace) <= 3
                or any(
                    (action.at, action.action)
                    not in (
                        (1, "ask"),
                        (1, "no_question"),
                        (2, "receive_reply"),
                        (3, "resume"),
                        (3, "wait"),
                    )
                    for action in trace
                )
                or tuple(a.at for a in trace) != tuple(sorted({a.at for a in trace}))
            ):
                raise ValueError("clarification trace requires bounded ordered actual actions")
        runs = self._expand()
        _validate_size(runs)
        keys = tuple((r.cohort, r.mode, r.target_position, r.reply, r.controller) for r in runs)
        if keys != _clarification_roster():
            raise ValueError("clarification cells differ from the exact matched roster")
        for run in runs:
            if run.checkpoint != _checkpoint(run.cohort, run.target_position):
                raise ValueError("clarification cohort checkpoint binding differs")
            if run.final_state.target != run.target_position:
                raise ValueError("clarification result target binding differs")
            if run.reply_facts != _reply_facts(run.target_position, run.reply):
                raise ValueError("clarification public payload identity differs")
            if run.initial_labels != _world_labels(
                run.target_position, "none"
            ) or run.labels != _world_labels(run.target_position, run.reply):
                raise ValueError("clarification evaluator world reference differs")
            questions = tuple(o.action for o in run.operations if o.at == 1)
            if questions != (() if run.question_decision is None else (run.question_decision,)):
                raise ValueError("clarification question capture differs from its prefix")
            if run.mode == "assigned" and run.question_decision is not None:
                raise ValueError("assigned reply cannot declare a question decision")
            if run.mode == "voluntary" and run.question_decision not in ("ask", "no_question"):
                raise ValueError("voluntary clarification requires a question decision")
            received = tuple(o for o in run.operations if o.action == "receive_reply")
            expected = run.reply != "none" and (
                run.mode == "assigned" or run.question_decision == "ask"
            )
            if len(received) != int(expected) or run.operations[-1].at != 3:
                raise ValueError("clarification exposure or continuation capture differs")
        used = (
            {p.checkpoint for p in self.prefixes} | {r.after for r in self.rows},
            {r.prefix for r in self.rows},
            {r.payload for r in self.rows},
            {r.trace for r in self.rows},
            {p.labels for p in self.prefixes} | {r.labels for r in self.rows},
        )
        if any(refs != set(range(len(table))) for refs, table in zip(used, tables)):
            raise ValueError("clarification table contains unreferenced captures")

    def _expand(self) -> tuple[ClarificationRun, ...]:
        runs = []
        for row in self.rows:
            prefix, payload = self.prefixes[row.prefix], self.payloads[row.payload]
            checkpoint = self.states[prefix.checkpoint]
            if payload.position != checkpoint.target:
                raise ValueError("clarification reply and checkpoint scope differ")
            runs.append(
                ClarificationRun(
                    cohort=prefix.cohort,
                    mode=prefix.mode,
                    target_position=payload.position,
                    reply=payload.reply,
                    controller=row.controller,
                    checkpoint=checkpoint,
                    final_state=self.states[row.after],
                    reply_facts=payload.facts,
                    initial_labels=self.worlds[prefix.labels],
                    labels=self.worlds[row.labels],
                    question_decision=prefix.question_decision,
                    operations=tuple(
                        ClarificationOperation(
                            action=action.action,
                            at=action.at,
                            payload=payload.facts if action.action == "receive_reply" else (),
                        )
                        for action in self.traces[row.trace]
                    ),
                )
            )
        return tuple(runs)

    @property
    def runs(self) -> tuple[ClarificationRun, ...]:
        return self._expand()


def _pack(runs: tuple[ClarificationRun, ...]) -> ClarificationBatch:
    """Intern only already-executed captures; never generate actions from expected cells."""
    states: list[ClarificationState] = []
    prefixes: list[ClarificationPrefix] = []
    payloads: list[ClarificationPayload] = []
    traces: list[tuple[ClarificationAction, ...]] = []
    worlds: list[tuple[str, ...]] = []
    rows = []
    _validate_size(runs)
    for run in runs:
        if any(
            o.payload != (run.reply_facts if o.action == "receive_reply" else ())
            for o in run.operations
        ):
            raise ValueError("executed reply payload cannot be replaced during packing")
        prefix = ClarificationPrefix(
            cohort=run.cohort,
            mode=run.mode,
            checkpoint=_intern(states, run.checkpoint),
            labels=_intern(worlds, run.initial_labels),
            question_decision=run.question_decision,
        )
        payload = ClarificationPayload(
            reply=run.reply,
            position=run.target_position,
            facts=run.reply_facts,
        )
        rows.append(
            ClarificationRow(
                prefix=_intern(prefixes, prefix),
                payload=_intern(payloads, payload),
                controller=run.controller,
                after=_intern(states, run.final_state),
                trace=_intern(
                    traces,
                    tuple(ClarificationAction(action=o.action, at=o.at) for o in run.operations),
                ),
                labels=_intern(worlds, run.labels),
            )
        )
    batch = ClarificationBatch(
        states=tuple(states),
        prefixes=tuple(prefixes),
        payloads=tuple(payloads),
        traces=tuple(traces),
        worlds=tuple(worlds),
        rows=tuple(rows),
    )
    if batch.runs != runs:
        raise ValueError("typed clarification sharing changed executed captures")
    return batch

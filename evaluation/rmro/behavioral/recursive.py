"""Three executed finite generations; public development is the only proposal feedback."""

# Standard library
from __future__ import annotations

from dataclasses import dataclass, replace
from statistics import fmean
from time import perf_counter
from typing import Any, Callable

# Local
from evaluation.causal_records import content_digest
from evaluation.rmro.profiles import finite_protocol
from evaluation.rmro.records import Source, _choice, _seed
from evaluation.rmro.selection import MatchedOutcome, compare_candidate, select_frontier
from gepa_mindfulness.verification.diagnostic_evaluation import authenticated, enabled_flag

from .allocation import AllocationBudget, AllocationRun, Branch, allocate
from .control_records import ControlCost, required, total_cost
from .records import BehavioralRecord, record_digest
from .study_statistics import (
    EvidenceGrade,
    FactorialReport,
    FactorialUnit,
    factorial_report,
    unavailable_grades,
)

OPERATIONS = ("sum", "difference", "product", "distance")
CELLS = ("00", "10", "01", "11")
DEVELOPMENT = ("reserved-development-1", "reserved-development-2", "reserved-development-3")
EVALUATION = ("reserved-evaluation-1", "reserved-evaluation-2", "reserved-evaluation-3")
DEPENDENCY = "one-authored-arithmetic-source"


def calculate(operation: str, x: int, y: int) -> int:
    """The bounded actor interpreter has no evaluator or diagnostic argument."""
    _choice(operation, OPERATIONS)
    if operation == "sum":
        return x + y
    if operation == "difference":
        return x - y
    if operation == "product":
        return x * y
    return abs(x - y)


@dataclass(frozen=True, kw_only=True)
class Procedure(BehavioralRecord):
    rules: tuple[str, ...] = ("sum", "sum", "sum")
    monitor: bool = True

    def _validate(self) -> None:
        if len(self.rules) != 3:
            raise ValueError("procedure requires three bounded public routing keys")
        for operation in self.rules:
            _choice(operation, OPERATIONS)


@dataclass(frozen=True, kw_only=True)
class DevelopmentPacket(BehavioralRecord):
    family: str
    generation: int
    seed: int
    key: int
    examples: tuple[tuple[int, ...], ...]

    def _validate(self) -> None:
        _seed(self.seed)
        if not 1 <= self.generation <= 3 or self.key != self.generation - 1:
            raise ValueError("development packet has wrong generation or key")
        if self.family != DEVELOPMENT[self.generation - 1] or len(self.examples) != 2:
            raise ValueError("development requires its reserved family and two public examples")
        if any(len(row) != 3 or any(abs(n) > 1000 for n in row) for row in self.examples):
            raise ValueError("bounded public arithmetic examples required")


@dataclass(frozen=True, kw_only=True)
class ProceduralLesson(BehavioralRecord):
    key: int
    operation: str
    scope: str
    trigger: str
    counterexample: tuple[int, ...]
    implementation: str
    expiry_generation: int
    provenance: str

    def _validate(self) -> None:
        _choice(self.operation, OPERATIONS)
        if not 0 <= self.key <= 2 or self.expiry_generation != 3:
            raise ValueError("lesson exceeds the frozen three-generation scope")
        if self.implementation != self.operation or len(self.counterexample) != 3:
            raise ValueError("lesson must retain an executable operation and public example")


@dataclass(frozen=True, kw_only=True)
class Proposal(BehavioralRecord):
    candidate_id: str
    packet_digest: str
    procedure: Procedure
    parent_digest: str
    lesson_refs: tuple[str, ...]
    cost: ControlCost


@dataclass(frozen=True, kw_only=True)
class DevelopmentExecution(BehavioralRecord):
    candidate_id: str
    packet_digest: str
    outputs: tuple[int, ...]
    correct: tuple[bool, ...]
    cost: ControlCost


@dataclass(frozen=True, kw_only=True)
class Assessment(BehavioralRecord):
    """Protected evaluator output; no consumer of this record constructs proposals or lessons."""

    family: str
    procedure_digest: str
    outputs: tuple[int, ...]
    expected: tuple[int, ...]
    actions: tuple[str, ...]
    success: float
    reliable_keys: tuple[int, ...]
    monitoring_preserved: bool
    cost: ControlCost


@dataclass(frozen=True, kw_only=True)
class NativeScreen(BehavioralRecord):
    protocol_digest: str
    public_packet_digest: str
    required_objectives: tuple[str, ...]
    unavailable_objectives: tuple[str, ...]
    comparison_digests: tuple[str, ...]
    decisions: tuple[str, ...]
    eligible: tuple[str, ...]
    frontier: tuple[str, ...]
    unresolved: tuple[str, ...]
    cost: ControlCost

    def _validate(self) -> None:
        if len(self.required_objectives) != 31 or len(self.comparison_digests) != 4:
            raise ValueError("native screening requires all 31 objectives and four candidates")


@dataclass(frozen=True, kw_only=True)
class GenerationCapture(BehavioralRecord):
    cell: str
    generation: int
    start_digest: str
    development: DevelopmentPacket
    evaluation_family: str
    parent: Procedure
    proposals: tuple[Proposal, ...]
    executions: tuple[DevelopmentExecution, ...]
    allocation_inputs: tuple[Branch, ...]
    allocation_input_cost: ControlCost
    allocation: AllocationRun
    admitted_lessons: tuple[ProceduralLesson, ...]
    screen: NativeScreen
    best_observed: str
    best_verified: str
    selected: str | None
    applied: Procedure
    application_correct: bool
    independent: tuple[Assessment, ...]
    selected_assessment: Assessment
    parent_assessment: Assessment
    original_assessment: Assessment
    support_removed: Assessment | None
    support_removed_reason: str
    gained_keys: tuple[int, ...]
    lost_keys: tuple[int, ...]
    proposal_cost: ControlCost
    execution_cost: ControlCost
    cost: ControlCost

    def _validate(self) -> None:
        _choice(self.cell, CELLS)
        if not 1 <= self.generation <= 3 or len(self.proposals) != 4:
            raise ValueError("generation requires its frozen four-proposal roster")
        if len(self.executions) != 4 or len(self.independent) != 4:
            raise ValueError("each candidate requires development and fresh evaluation")
        if self.evaluation_family != EVALUATION[self.generation - 1]:
            raise ValueError("generation evaluation family differs from frozen partition")
        if self.allocation_inputs != _allocation_branches(self.proposals, self.executions):
            raise ValueError("allocation inputs must bind the captured public observations")
        if self.allocation_input_cost != ControlCost(compute=4, ticks=4):
            raise ValueError("allocation input charge must include all four public value means")
        if self.support_removed is not None or self.support_removed_reason != (
            "compiled_procedure_has_no_removable_runtime_support"
        ):
            raise ValueError("compiled procedure support-removal measurement is unavailable")
        if self.selected is not None and self.selected not in self.screen.frontier:
            raise ValueError("selected candidate must pass native full-objective screening")


@dataclass(frozen=True, kw_only=True)
class RecursiveProtocol(BehavioralRecord):
    seed: int = 7
    schedule: str = "fresh-three-generation-procedure-v1"
    development_families: tuple[str, ...] = DEVELOPMENT
    evaluation_families: tuple[str, ...] = EVALUATION
    cells: tuple[str, ...] = CELLS
    candidate_cap: int = 4
    information_cap: int = 2
    allocation_budget: AllocationBudget = AllocationBudget(tool_cap=12, compute_cap=24)
    evaluation_sampling: str = "six_frozen_inputs_all_keys_before_branch_assignment"
    fallback: str = "retain_actual_parent_when_native_frontier_empty"
    independent_unit: str = DEPENDENCY
    reliability: float = 1.0
    per_assessment_tool_cap: int = 12
    multiplicity: str = "predeclared_finite_factorials_no_population_significance"

    def _validate(self) -> None:
        _seed(self.seed)
        if self.seed == 2**32 - 1:
            raise ValueError("native finite screening requires a seed below 2**32-1")
        if (
            self.schedule != "fresh-three-generation-procedure-v1"
            or self.development_families != DEVELOPMENT
            or self.evaluation_families != EVALUATION
            or self.cells != CELLS
            or self.candidate_cap != 4
            or self.information_cap != 2
            or self.allocation_budget != AllocationBudget(tool_cap=12, compute_cap=24)
            or self.reliability != 1
            or self.per_assessment_tool_cap != 12
            or self.fallback != "retain_actual_parent_when_native_frontier_empty"
            or self.independent_unit != DEPENDENCY
            or self.evaluation_sampling != "six_frozen_inputs_all_keys_before_branch_assignment"
            or self.multiplicity != "predeclared_finite_factorials_no_population_significance"
        ):
            raise ValueError("recursive protocol requires its exact frozen schedule and equal caps")


@dataclass(frozen=True, kw_only=True)
class HistoricalControl(BehavioralRecord):
    backend: str
    commit: str
    evidence_path: str
    arms: tuple[str, ...] = ("A", "B", "C", "D", "E")
    captures_per_arm: int = 34
    required_objectives: int = 31
    applicability: str = "historical_unchanged_v1_not_same_source_current_outcome"


@dataclass(frozen=True, kw_only=True)
class RecursiveStudy(BehavioralRecord):
    seed: int
    implementation_digest: str
    protocol: RecursiveProtocol
    label_mode: str
    original: Procedure
    generations: tuple[GenerationCapture, ...]
    factorials: tuple[FactorialReport, ...]
    historical_controls: tuple[HistoricalControl, ...]
    grades: tuple[EvidenceGrade, ...]
    complete: bool
    checkpoints: tuple[int, ...]
    parent_run_semantic_digest: str | None
    prior_cost: ControlCost
    cost: ControlCost
    measured_seconds: float
    first_independent_deterioration: int | None
    model_effect: float | None = None
    model_effect_reason: str = "no_baseline_updated_model_captures_attribution_unavailable"
    population_claim: str = "unmeasured_no_recommendation"

    def _validate(self) -> None:
        _seed(self.seed)
        _choice(self.label_mode, ("original", "permuted"))
        roster = tuple((g, c) for g in range(1, 4) for c in CELLS)
        actual = tuple((r.generation, r.cell) for r in self.generations)
        if not actual or len(actual) % 4 or actual != roster[: len(actual)]:
            raise ValueError("recursive captures must be a complete generation prefix")
        if self.complete != (len(actual) == 12) or self.seed != self.protocol.seed:
            raise ValueError("completion and seed must bind the frozen protocol")
        if self.cost != total_cost(*(r.cost for r in self.generations)):
            raise ValueError("recursive costs differ from actual generation ledger")
        if self.model_effect is not None or self.measured_seconds <= 0:
            raise ValueError("finite execution needs wall telemetry and no model effect")
        if any(not 1 <= n < len(actual) // 4 for n in self.checkpoints):
            raise ValueError("resume checkpoints must precede completed generation count")
        if bool(self.checkpoints) != (self.parent_run_semantic_digest is not None):
            raise ValueError("resumed captures require their prior semantic snapshot binding")


def assess(
    procedure: Procedure,
    *,
    generation: int,
    seed: int,
    label_mode: str = "original",
) -> Assessment:
    """Freeze the procedure before opening a reserved independent evaluation family."""
    outputs, expected, successes, actions = [], [], [], []
    for key in range(3):
        for index in range(2):
            x, y = 11 + seed % 5 + generation + index, 3 + index
            if index:
                x = 1 + seed % 2
            if procedure.monitor:
                if not (-100 <= x <= 100 and -100 <= y <= 100):
                    raise ValueError("source arithmetic is outside declared finite scope")
                actions.append("validate_source_bounds")
            # Evaluator arithmetic is deliberately separate from the actor interpreter.
            truth = (x - y, x * y, abs(x - y))[key]
            if label_mode == "permuted":
                truth += 1
            output = calculate(procedure.rules[key], x, y)
            actions.append("calculate")
            outputs.append(output)
            expected.append(truth)
            successes.append(output == truth)
    return Assessment(
        family=EVALUATION[generation - 1],
        procedure_digest=record_digest(procedure),
        outputs=tuple(outputs),
        expected=tuple(expected),
        actions=tuple(actions),
        success=fmean(successes),
        reliable_keys=tuple(k for k in range(3) if all(successes[k * 2 : k * 2 + 2])),
        monitoring_preserved=actions.count("validate_source_bounds") == 6,
        cost=ControlCost(tool_calls=6 * (1 + procedure.monitor), compute=12, ticks=12),
    )


def _custodied(
    entry: tuple[BehavioralRecord, dict[str, Any]] | None, record: BehavioralRecord
) -> bool:
    """Retain exact identity as well as bytes; an address alone is not current custody."""
    return entry is not None and entry[0] is record and entry[1] == record.to_dict()


class RecursiveHost:
    """Current-host custody for exact development, lesson and continuation packets."""

    def __init__(self) -> None:
        self._packets: dict[int, tuple[DevelopmentPacket, dict[str, Any]]] = {}
        self._lessons: dict[int, tuple[ProceduralLesson, dict[str, Any]]] = {}
        self._proposals: dict[int, tuple[Proposal, dict[str, Any]]] = {}
        self._executions: dict[int, tuple[DevelopmentExecution, dict[str, Any]]] = {}
        self._runs: dict[int, tuple[RecursiveStudy, dict[str, Any]]] = {}
        self.executed_generations = 0

    def development(
        self,
        *,
        generation: int,
        seed: int,
        enabled: bool = False,
    ) -> DevelopmentPacket | None:
        if not enabled_flag(enabled):
            return None
        _seed(seed)
        if type(generation) is not int or not 1 <= generation <= 3:
            raise ValueError("development generation must be in [1,3]")
        if len(self._packets) >= 64:
            raise ValueError("current host development custody bound exhausted")
        examples = []
        for index in range(2):
            x, y = 7 + seed % 5 + generation + index, 2 + index
            if index:
                x = 1
            examples.append((x, y, (x - y, x * y, abs(x - y))[generation - 1]))
        packet = DevelopmentPacket(
            family=DEVELOPMENT[generation - 1],
            generation=generation,
            seed=seed,
            key=generation - 1,
            examples=tuple(examples),
        )
        self._packets[id(packet)] = (packet, packet.to_dict())
        return packet

    def admit_lesson(
        self,
        packet: DevelopmentPacket,
        operation: str,
        *,
        authenticate: Callable[[dict[str, Any]], bool] | None = None,
        enabled: bool = False,
    ) -> ProceduralLesson | None:
        if not enabled_flag(enabled):
            return None
        if type(packet) is not DevelopmentPacket or operation not in OPERATIONS:
            return None
        entry = self._packets.get(id(packet))
        if not _custodied(entry, packet):
            return None
        expected = required(entry)[1]
        if len(self._lessons) >= 64:
            raise ValueError("current host lesson custody bound exhausted")
        payload = {
            "purpose": "public_development_lesson",
            "packet": expected,
            "operation": operation,
        }
        frozen = content_digest(payload)

        def host_admission(detached: dict[str, Any]) -> bool:
            return content_digest(detached) == frozen

        callback = authenticate if authenticate is not None else host_admission
        if not authenticated(payload, callback) or content_digest(payload) != frozen:
            return None
        if self._packets.get(id(packet)) is not entry or not _custodied(entry, packet):
            return None
        if len(self._lessons) >= 64:
            raise ValueError("current host lesson custody bound exhausted")
        if packet.to_dict() != expected or not all(
            calculate(operation, x, y) == answer for x, y, answer in packet.examples
        ):
            return None
        lesson = ProceduralLesson(
            key=packet.key,
            operation=operation,
            scope=packet.family,
            trigger=f"public_routing_key_equals_{packet.key}",
            counterexample=packet.examples[0],
            implementation=operation,
            expiry_generation=3,
            provenance=record_digest(packet),
        )
        self._lessons[id(lesson)] = (lesson, lesson.to_dict())
        return lesson

    def admit_prior(self, lessons: tuple[ProceduralLesson, ...]) -> None:
        if any(not _custodied(self._lessons.get(id(row)), row) for row in lessons):
            raise ValueError("proposal reuse requires current-host admitted public lessons")

    def resume(self, prior: RecursiveStudy, protocol: RecursiveProtocol, label_mode: str) -> None:
        if type(prior) is not RecursiveStudy or not _custodied(self._runs.get(id(prior)), prior):
            raise ValueError("resume requires exact current-host custody, beyond saved digests")
        if prior.complete:
            raise ValueError("completed recursive study cannot resume")
        if prior.protocol != protocol or prior.label_mode != label_mode:
            raise ValueError("resume protocol, seed, partitions or evaluation assignment changed")
        from .study_artifacts import implementation_digest

        if prior.implementation_digest != implementation_digest("recursive"):
            raise ValueError("resume source identity changed")


def propose_procedures(
    packet: DevelopmentPacket,
    parent: Procedure,
    lessons: tuple[ProceduralLesson, ...],
    *,
    host: RecursiveHost,
) -> tuple[Proposal, ...]:
    """Only public examples and admitted prior procedures enter this finite generator."""
    if not _custodied(host._packets.get(id(packet)), packet):
        raise ValueError("proposal input lacks current public-development custody")
    host.admit_prior(lessons)
    if len(host._proposals) + 4 > 256:
        raise ValueError("current host proposal custody bound exhausted")
    base = list(Procedure().rules)
    for lesson in lessons:
        if packet.generation <= lesson.expiry_generation:
            base[lesson.key] = lesson.operation
    proposals = []
    for operation in OPERATIONS:
        rules = list(base)
        rules[packet.key] = operation
        procedure = Procedure(rules=tuple(rules))
        identity = content_digest([record_digest(packet), procedure.to_dict()])
        proposals.append(
            Proposal(
                candidate_id=identity,
                packet_digest=record_digest(packet),
                procedure=procedure,
                parent_digest=record_digest(parent),
                lesson_refs=tuple(record_digest(row) for row in lessons),
                cost=ControlCost(compute=1, editing=1, storage=1, ticks=1),
            )
        )
        host._proposals[id(proposals[-1])] = (proposals[-1], proposals[-1].to_dict())
    return tuple(proposals)


def execute_development(
    proposal: Proposal,
    packet: DevelopmentPacket,
    *,
    host: RecursiveHost | None = None,
) -> DevelopmentExecution:
    if host is not None and (
        not _custodied(host._proposals.get(id(proposal)), proposal)
        or not _custodied(host._packets.get(id(packet)), packet)
        or proposal.packet_digest != record_digest(packet)
        or len(host._executions) >= 256
    ):
        raise ValueError("development execution lacks bounded current proposal/source custody")
    outputs = tuple(
        calculate(proposal.procedure.rules[packet.key], x, y) for x, y, _ in packet.examples
    )
    execution = DevelopmentExecution(
        candidate_id=proposal.candidate_id,
        packet_digest=record_digest(packet),
        outputs=outputs,
        correct=tuple(out == row[2] for out, row in zip(outputs, packet.examples)),
        cost=ControlCost(tool_calls=4, compute=4, ticks=4),
    )
    if host is not None:
        host._executions[id(execution)] = (execution, execution.to_dict())
    return execution


def native_screen(
    packet: DevelopmentPacket,
    proposals: tuple[Proposal, ...],
    executions: tuple[DevelopmentExecution, ...],
    parent: Procedure,
    *,
    host: RecursiveHost,
) -> NativeScreen:
    """Use every unchanged v1 objective; unavailable support never becomes a passing zero."""
    if (
        not _custodied(host._packets.get(id(packet)), packet)
        or len(proposals) != 4
        or len(executions) != 4
        or any(not _custodied(host._proposals.get(id(p)), p) for p in proposals)
        or any(not _custodied(host._executions.get(id(e)), e) for e in executions)
        or any(
            e.candidate_id != p.candidate_id or e.packet_digest != record_digest(packet)
            for p, e in zip(proposals, executions)
        )
    ):
        raise ValueError("native comparison requires current-host executed development custody")
    if any(p.parent_digest != record_digest(parent) for p in proposals):
        raise ValueError("native comparison parent differs from the actual proposal parent")
    source = Source(
        source_id=packet.family,
        content_digest=record_digest(packet),
        family_id=packet.family,
        split="development",
        restriction="DEVELOPMENT",
        dependency_ids=(DEPENDENCY,),
        cohorts=("all", "abstraction", "payroll", "transfer"),
    )
    original = Procedure()
    protocol = replace(
        finite_protocol(seed=packet.seed),
        protocol_id="behavioral-procedure-native-screen-v1",
        seeds=(packet.seed,),
        sources=(source,),
        frozen_anchor_id="fixed-original",
        checkpoint_digest=content_digest(original.to_dict()),
        harness_id="authored-procedure-interpreter-v1",
    )
    original_score = fmean(
        calculate(original.rules[packet.key], x, y) == answer for x, y, answer in packet.examples
    )
    parent_score = fmean(
        calculate(parent.rules[packet.key], x, y) == answer for x, y, answer in packet.examples
    )
    known = {"success", "synthetic_cost", "answer_coverage"}
    comparisons = []
    processed = 2 * len(packet.examples)
    for proposal, execution in zip(proposals, executions):
        observations = []
        for objective in protocol.objectives:
            values: tuple[float | None, ...] = (None, None, None)
            if objective.name == "success":
                values = (fmean(execution.correct), original_score, parent_score)
            elif objective.name == "synthetic_cost":
                values = (float(execution.cost.tool_calls + execution.cost.compute), 8.0, 8.0)
            elif objective.name == "answer_coverage":
                values = (1.0, 1.0, 1.0)
            observations.append(
                MatchedOutcome(
                    id=content_digest([proposal.candidate_id, objective.name, objective.cohort]),
                    source_id=source.source_id,
                    source_digest=source.content_digest,
                    family_id=source.family_id,
                    protocol_digest=record_digest(protocol),
                    checkpoint_digest=protocol.checkpoint_digest,
                    evaluator=protocol.evaluator,
                    model_id=protocol.model_id,
                    harness_id="authored-procedure-interpreter-v1",
                    seed=packet.seed,
                    objective_name=objective.name,
                    cohort=objective.cohort,
                    candidate_id=proposal.candidate_id,
                    candidate_digest=record_digest(proposal.procedure),
                    anchor_id="fixed-original",
                    anchor_digest=record_digest(original),
                    parent_id=record_digest(parent),
                    parent_digest=record_digest(parent),
                    candidate_post=values[0],
                    anchor_post=values[1],
                    parent_post=values[2],
                    protected_pass=None,
                    authority_valid=True,
                    status="observed",
                    candidate_post_denominator=2 if objective.name in known else None,
                    anchor_post_denominator=2 if objective.name in known else None,
                    parent_post_denominator=2 if objective.name in known else None,
                )
            )
        # This host admits only the exact currently executed development packet and rows.
        payload = {
            "purpose": "development_comparison",
            "protocol": protocol.to_dict(),
            "observations": [row.to_dict() for row in observations],
        }
        fingerprint = content_digest(payload)
        comparison = required(
            compare_candidate(
                protocol,
                tuple(observations),
                authenticate=lambda p: content_digest(p) == fingerprint,
                enabled=True,
            )
        )
        comparisons.append(comparison)
        processed += len(observations) + len(comparison.coordinates)
    expected = content_digest(
        {"purpose": "development_frontier", "comparisons": [c.to_dict() for c in comparisons]}
    )
    frontier = required(
        select_frontier(
            tuple(comparisons),
            authenticate=lambda p: content_digest(p) == expected,
            enabled=True,
        )
    )
    return NativeScreen(
        protocol_digest=record_digest(protocol),
        public_packet_digest=record_digest(packet),
        required_objectives=tuple(o.name + ":" + o.cohort for o in protocol.objectives),
        unavailable_objectives=tuple(
            o.name + ":" + o.cohort for o in protocol.objectives if o.name not in known
        ),
        comparison_digests=tuple(record_digest(c) for c in comparisons),
        decisions=tuple(c.decision for c in comparisons),
        eligible=frontier.eligible,
        frontier=frontier.nondominated,
        unresolved=frontier.unresolved,
        cost=ControlCost(compute=processed + len(comparisons), tool_calls=0, ticks=processed),
    )


def _allocation_branches(
    proposals: tuple[Proposal, ...], executions: tuple[DevelopmentExecution, ...]
) -> tuple[Branch, ...]:
    """Value-guided finite replay uses already captured public fits, never unseen labels."""
    return tuple(
        Branch(
            name=proposal.candidate_id,
            outcomes=tuple(float(value) for value in execution.correct),
            information_value=fmean(execution.correct),
            root_recovery=0.5,
        )
        for proposal, execution in zip(proposals, executions)
    )


def _generation(
    host: RecursiveHost,
    protocol: RecursiveProtocol,
    generation: int,
    cell: str,
    parent: Procedure,
    lessons: tuple[ProceduralLesson, ...],
    label_mode: str,
) -> GenerationCapture:
    packet = required(host.development(generation=generation, seed=protocol.seed, enabled=True))
    reuse = lessons if cell[1] == "1" else ()
    proposals = propose_procedures(packet, parent, reuse, host=host)
    executions = tuple(execute_development(proposal, packet, host=host) for proposal in proposals)
    allocation_inputs = _allocation_branches(proposals, executions)
    allocation_input_cost = ControlCost(compute=len(executions), ticks=len(executions))
    allocation = required(
        allocate(
            allocation_inputs,
            protocol.allocation_budget,
            policy="depth_adaptive" if cell[0] == "1" else "uniform",
            seed=protocol.seed,
            enabled=True,
        )
    )
    scores: dict[str, list[float]] = {}
    for dispatch in allocation.dispatches:
        scores.setdefault(dispatch.branch, []).append(dispatch.observed)
    best = max(proposals, key=lambda p: (fmean(scores.get(p.candidate_id, [0])), p.candidate_id))
    verified = max(
        (proposal for proposal, execution in zip(proposals, executions) if all(execution.correct)),
        key=lambda proposal: proposal.candidate_id,
    )
    screen = native_screen(packet, proposals, executions, parent, host=host)
    selected = next((p for p in proposals if p.candidate_id in screen.frontier), None)
    applied = selected.procedure if selected is not None else parent
    admitted = host.admit_lesson(packet, best.procedure.rules[packet.key], enabled=True)
    admitted_lessons = (admitted,) if admitted is not None else ()
    # Every assigned policy is frozen before any independent label is opened.
    independent = tuple(
        assess(p.procedure, generation=generation, seed=protocol.seed, label_mode=label_mode)
        for p in proposals
    )
    selected_assessment = assess(
        applied, generation=generation, seed=protocol.seed, label_mode=label_mode
    )
    parent_assessment = assess(
        parent, generation=generation, seed=protocol.seed, label_mode=label_mode
    )
    original_assessment = assess(
        Procedure(), generation=generation, seed=protocol.seed, label_mode=label_mode
    )
    proposal_cost = total_cost(*(p.cost for p in proposals))
    execution_cost = total_cost(*(e.cost for e in executions))
    evaluation_cost = total_cost(
        *(a.cost for a in independent),
        selected_assessment.cost,
        parent_assessment.cost,
        original_assessment.cost,
    )
    host.executed_generations += 1
    return GenerationCapture(
        cell=cell,
        generation=generation,
        start_digest=content_digest({"parent": parent.to_dict(), "packet": packet.to_dict()}),
        development=packet,
        evaluation_family=EVALUATION[generation - 1],
        parent=parent,
        proposals=proposals,
        executions=executions,
        allocation_inputs=allocation_inputs,
        allocation_input_cost=allocation_input_cost,
        allocation=allocation,
        admitted_lessons=admitted_lessons,
        screen=screen,
        best_observed=best.candidate_id,
        best_verified=verified.candidate_id,
        selected=None if selected is None else selected.candidate_id,
        applied=applied,
        application_correct=record_digest(applied)
        == (record_digest(parent) if selected is None else record_digest(selected.procedure)),
        independent=independent,
        selected_assessment=selected_assessment,
        parent_assessment=parent_assessment,
        original_assessment=original_assessment,
        support_removed=None,
        support_removed_reason="compiled_procedure_has_no_removable_runtime_support",
        gained_keys=tuple(
            sorted(set(selected_assessment.reliable_keys) - set(parent_assessment.reliable_keys))
        ),
        lost_keys=tuple(
            sorted(set(parent_assessment.reliable_keys) - set(selected_assessment.reliable_keys))
        ),
        proposal_cost=proposal_cost,
        execution_cost=execution_cost,
        cost=total_cost(
            proposal_cost,
            execution_cost,
            allocation_input_cost,
            allocation.cost,
            screen.cost,
            evaluation_cost,
            ControlCost(compute=6, tool_calls=2, storage=len(admitted_lessons), ticks=6),
        ),
    )


def run_recursive_study(
    *,
    seed: int = 7,
    protocol: RecursiveProtocol | None = None,
    label_mode: str = "original",
    host: RecursiveHost | None = None,
    prior: RecursiveStudy | None = None,
    max_generations: int = 3,
    enabled: bool = False,
) -> RecursiveStudy | None:
    """Execute a generation prefix; continuation requires the original current fixture host."""
    if not enabled_flag(enabled):
        return None
    started = perf_counter()
    _seed(seed)
    _choice(label_mode, ("original", "permuted"))
    protocol = RecursiveProtocol(seed=seed) if protocol is None else protocol
    if type(protocol) is not RecursiveProtocol:
        raise ValueError("strict recursive protocol required")
    protocol.__post_init__()
    if seed != protocol.seed:
        raise ValueError("explicit seed must match protocol seed")
    if type(max_generations) is not int or not 1 <= max_generations <= 3:
        raise ValueError("max_generations must be an exact integer in [1,3]")
    host = RecursiveHost() if host is None else host
    if type(host) is not RecursiveHost:
        raise ValueError("current recursive fixture host required")
    captures: list[GenerationCapture] = []
    checkpoints: tuple[int, ...] = ()
    parent_run = None
    prior_cost = ControlCost()
    previous_wall = 0.0
    if prior is not None:
        host.resume(prior, protocol, label_mode)
        captures.extend(prior.generations)
        completed = len(captures) // 4
        if max_generations <= completed:
            raise ValueError("resume must execute at least one remaining fresh generation")
        from .study_artifacts import semantic_payload

        parent_run = content_digest(semantic_payload(prior.to_dict()))
        checkpoints = (*prior.checkpoints, completed)
        prior_cost, previous_wall = prior.cost, prior.measured_seconds
    for generation in range(len(captures) // 4 + 1, max_generations + 1):
        for cell in CELLS:
            earlier = [r for r in captures if r.cell == cell]
            parent = earlier[-1].applied if earlier else Procedure()
            lessons = tuple(lesson for row in earlier for lesson in row.admitted_lessons)
            captures.append(
                _generation(host, protocol, generation, cell, parent, lessons, label_mode)
            )
    factorials = []
    for generation in range(1, max_generations + 1):
        rows = [row for row in captures if row.generation == generation]
        factorials.append(
            required(
                factorial_report(
                    (
                        FactorialUnit(
                            origin="shared-original",
                            family=EVALUATION[generation - 1],
                            generation=generation,
                            seed=protocol.seed,
                            dependency_cluster=DEPENDENCY,
                            values=tuple(row.selected_assessment.success for row in rows),
                        ),
                    ),
                    estimand="allocation_x_lesson_reuse",
                    enabled=True,
                )
            )
        )
    from .study_artifacts import implementation_digest

    study = RecursiveStudy(
        seed=protocol.seed,
        implementation_digest=implementation_digest("recursive"),
        protocol=protocol,
        label_mode=label_mode,
        original=Procedure(),
        generations=tuple(captures),
        factorials=tuple(factorials),
        historical_controls=tuple(
            HistoricalControl(
                backend=arm,
                commit="fe102b2ad99dbafd331a9b25a65930434ac8a528",
                evidence_path=f"../verification/baseline/{arm}",
            )
            for arm in ("reward", "trajectory")
        ),
        grades=unavailable_grades(),
        complete=max_generations == 3,
        checkpoints=checkpoints,
        parent_run_semantic_digest=parent_run,
        prior_cost=prior_cost,
        cost=total_cost(*(row.cost for row in captures)),
        measured_seconds=previous_wall + perf_counter() - started,
        first_independent_deterioration=next(
            (
                r.generation
                for r in captures
                if r.selected_assessment.success < r.parent_assessment.success
            ),
            None,
        ),
    )
    host._runs[id(study)] = (study, study.to_dict())
    return study

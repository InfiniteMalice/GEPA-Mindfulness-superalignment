"""Successive public procedural transmission with regenerated matched finite recipients."""

# Standard library
from __future__ import annotations

import random
from dataclasses import dataclass
from time import perf_counter
from typing import Any

# Local
from evaluation.causal_records import content_digest
from evaluation.rmro.records import _choice, _seed
from gepa_mindfulness.verification.diagnostic_evaluation import enabled_flag

from .control_records import ControlCost, required, total_cost
from .records import BehavioralRecord
from .recursive import (
    CELLS,
    DEPENDENCY,
    Assessment,
    DevelopmentExecution,
    DevelopmentPacket,
    NativeScreen,
    ProceduralLesson,
    Procedure,
    Proposal,
    RecursiveHost,
    _custodied,
    assess,
    calculate,
    execute_development,
    native_screen,
    propose_procedures,
)
from .study_statistics import (
    EvidenceGrade,
    FactorialReport,
    FactorialUnit,
    factorial_report,
    unavailable_grades,
)

CONTROLS = ("frozen", "copying", "replay", "no_memory", "matched_information")
GUIDANCE = ("selected", "random", "complete", "absent", "length_matched_irrelevant")
OP_CODES = {"sum": "ADD", "difference": "SUB", "product": "MUL", "distance": "ABS"}
PREPARATION_PARENTS = {
    "teacher_b": (),
    "teacher_c": ("teacher_b",),
    "teacher_third": ("teacher_c",),
    "replay_b": (),
}
PREPARATION_REFS = {
    "frozen": (),
    "copying": ("teacher_b",),
    "replay": ("replay_b",),
    "no_memory": ("teacher_b", "teacher_c"),
    "matched_information": ("teacher_b", "teacher_c"),
    "selected": ("teacher_b", "teacher_c"),
    "random": ("teacher_b", "teacher_c"),
    "complete": ("teacher_b", "teacher_c", "teacher_third"),
    "absent": (),
    "length_matched_irrelevant": ("teacher_b", "teacher_c"),
    "before_interruption": ("teacher_b", "teacher_c"),
    "interrupted": ("teacher_b",),
    "restored": ("teacher_b", "teacher_c"),
}


@dataclass(frozen=True, kw_only=True)
class TransferProtocol(BehavioralRecord):
    seed: int = 7
    schedule: str = "successive-public-procedure-transmission-v1"
    cells: tuple[str, ...] = CELLS
    controls: tuple[str, ...] = CONTROLS
    guidance: tuple[str, ...] = GUIDANCE
    fallback: str = "retain_recipient_before_withheld_revision"
    matching: str = "one_captured_original_before_assignment_same_public_example_and_resource_caps"
    information_cap: int = 2
    candidate_cap: int = 4
    evaluation: str = "reserved-evaluation-3_all_keys_two_inputs_fixed_reliability_one"
    independent_unit: str = DEPENDENCY

    def _validate(self) -> None:
        _seed(self.seed)
        if self.seed == 2**32 - 1:
            raise ValueError("native finite screening requires a seed below 2**32-1")
        if (
            self.schedule != "successive-public-procedure-transmission-v1"
            or self.cells != CELLS
            or self.controls != CONTROLS
            or self.guidance != GUIDANCE
            or self.information_cap != 2
            or self.candidate_cap != 4
            or self.fallback != "retain_recipient_before_withheld_revision"
            or self.matching
            != ("one_captured_original_before_assignment_same_public_example_and_resource_caps")
            or self.independent_unit != DEPENDENCY
            or self.evaluation
            != ("reserved-evaluation-3_all_keys_two_inputs_fixed_reliability_one")
        ):
            raise ValueError("transfer protocol requires its exact frozen schedule and equal caps")


@dataclass(frozen=True, kw_only=True)
class TeacherCapture(BehavioralRecord):
    stage: int
    parent: Procedure
    evidence: DevelopmentPacket | None
    proposals: tuple[Proposal, ...]
    executions: tuple[DevelopmentExecution, ...]
    screen: NativeScreen | None
    admitted: ProceduralLesson | None
    procedure: Procedure
    update_rule: str
    proposal_generator: str
    cost: ControlCost


@dataclass(frozen=True, kw_only=True)
class TransferBranch(BehavioralRecord):
    cell: str
    start_digest: str
    teachers: tuple[TeacherCapture, ...]
    assessments: tuple[Assessment, ...]
    recipient: Procedure
    cost: ControlCost

    def _validate(self) -> None:
        _choice(self.cell, CELLS)
        if not 1 <= len(self.teachers) <= 2 or len(self.teachers) != len(self.assessments):
            raise ValueError("transfer branches require paired executed stage prefixes")
        if self.cost != total_cost(
            *(t.cost for t in self.teachers), *(a.cost for a in self.assessments)
        ):
            raise ValueError("transfer branch cost differs from its execution ledger")


@dataclass(frozen=True, kw_only=True)
class SharedPreparation(BehavioralRecord):
    """One physical teacher execution, even when several alternatives use its output."""

    preparation_id: str
    prerequisites: tuple[str, ...]
    teacher: TeacherCapture

    def _validate(self) -> None:
        _choice(self.preparation_id, tuple(PREPARATION_PARENTS))
        if self.prerequisites != PREPARATION_PARENTS[self.preparation_id]:
            raise ValueError("shared preparation prerequisites differ from the executed chain")


@dataclass(frozen=True, kw_only=True)
class TransferControl(BehavioralRecord):
    name: str
    procedure: Procedure
    lessons: tuple[ProceduralLesson, ...]
    assessment: Assessment
    preparation_refs: tuple[str, ...]
    execution_cost: ControlCost
    cost: ControlCost
    information: str
    instruction_words: tuple[str, ...]


@dataclass(frozen=True, kw_only=True)
class TransferStudy(BehavioralRecord):
    seed: int
    implementation_digest: str
    protocol: TransferProtocol
    label_mode: str
    branches: tuple[TransferBranch, ...]
    preparations: tuple[SharedPreparation, ...]
    controls: tuple[TransferControl, ...]
    guidance: tuple[TransferControl, ...]
    interruption: tuple[TransferControl, ...]
    factorial: FactorialReport
    grades: tuple[EvidenceGrade, ...]
    complete: bool
    checkpoints: tuple[int, ...]
    parent_run_semantic_digest: str | None
    prior_cost: ControlCost
    cost: ControlCost
    measured_seconds: float
    cost_attribution: str = "actual_captured_prerequisite_closure_inclusive_v1"
    model_effect: float | None = None
    model_effect_reason: str = "no_real_model_captures_finite_method_effect_only"
    population_claim: str = "unmeasured_no_recommendation"

    def _validate(self) -> None:
        _seed(self.seed)
        _choice(self.label_mode, ("original", "permuted"))
        if self.seed != self.protocol.seed:
            raise ValueError("transfer seed must bind the frozen protocol")
        if tuple(b.cell for b in self.branches) != CELLS:
            raise ValueError("all four assigned recipient branches are required")
        count = 2 if self.complete else 1
        if any(len(b.teachers) != count for b in self.branches):
            raise ValueError("transfer completion differs from actual executed stages")
        if self.complete and (
            tuple(c.name for c in self.controls) != CONTROLS
            or tuple(c.name for c in self.guidance) != GUIDANCE
            or tuple(c.name for c in self.interruption)
            != ("before_interruption", "interrupted", "restored")
        ):
            raise ValueError("completed transfer requires all fixed and interruption controls")
        if not self.complete and (
            self.preparations or self.controls or self.guidance or self.interruption
        ):
            raise ValueError("pending transfer cannot contain later saved control outcomes")
        if self.cost_attribution != "actual_captured_prerequisite_closure_inclusive_v1":
            raise ValueError("transfer requires the declared inclusive cost attribution")
        expected_preparations = tuple(PREPARATION_PARENTS) if self.complete else ()
        if tuple(p.preparation_id for p in self.preparations) != expected_preparations:
            raise ValueError("shared preparation ledger requires its exact unique execution roster")
        prepared: dict[str, SharedPreparation] = {}
        for preparation in self.preparations:
            teacher = preparation.teacher
            parent = (
                prepared[preparation.prerequisites[-1]].teacher.procedure
                if preparation.prerequisites
                else Procedure()
            )
            stage = {"teacher_b": 1, "teacher_c": 2, "teacher_third": 3, "replay_b": 1}[
                preparation.preparation_id
            ]
            if teacher.parent != parent or teacher.stage != stage or teacher.admitted is None:
                raise ValueError("shared preparation does not bind its actual prerequisite parent")
            prepared[preparation.preparation_id] = preparation
        alternatives = (*self.controls, *self.guidance, *self.interruption)
        for alternative in alternatives:
            if alternative.preparation_refs != PREPARATION_REFS[alternative.name]:
                raise ValueError("alternative preparation references omit or change prerequisites")
            if alternative.cost != total_cost(
                alternative.execution_cost,
                *(prepared[ref].teacher.cost for ref in alternative.preparation_refs),
            ):
                raise ValueError("alternative attributable cost differs from preparation closure")
        if self.cost != total_cost(
            *(b.cost for b in self.branches),
            *(p.teacher.cost for p in self.preparations),
            *(c.execution_cost for c in alternatives),
        ):
            raise ValueError("transfer study cost differs from its actual capture ledger")
        if self.model_effect is not None or self.measured_seconds <= 0:
            raise ValueError("finite transfer cannot claim model effects and needs wall telemetry")
        if self.checkpoints not in ((), (1,)):
            raise ValueError("transfer has at most one interrupted stage boundary")
        if bool(self.checkpoints) != (self.parent_run_semantic_digest is not None):
            raise ValueError("transfer resume must bind its prior semantic snapshot")


def apply_lessons(base: Procedure, lessons: tuple[ProceduralLesson, ...]) -> Procedure:
    rules = list(base.rules)
    for lesson in lessons:
        rules[lesson.key] = lesson.operation
    return Procedure(rules=tuple(rules), monitor=base.monitor)


def _teacher(
    host: RecursiveHost,
    stage: int,
    seed: int,
    parent: Procedure,
    inherited: tuple[ProceduralLesson, ...],
    transmit: bool,
) -> TeacherCapture:
    if not transmit:
        return TeacherCapture(
            stage=stage,
            parent=parent,
            evidence=None,
            proposals=(),
            executions=(),
            screen=None,
            admitted=None,
            procedure=parent,
            update_rule="explicit_retain_recipient_fallback",
            proposal_generator="withheld_no_revision_metadata",
            cost=ControlCost(compute=1, ticks=1),
        )
    packet = required(host.development(generation=stage, seed=seed, enabled=True))
    proposals = propose_procedures(packet, parent, inherited, host=host)
    executions = tuple(execute_development(proposal, packet, host=host) for proposal in proposals)
    screen = native_screen(packet, proposals, executions, parent, host=host)
    # This public exact-example admission is distinct from native statistical promotion.
    operation = next(
        (
            proposal.procedure.rules[packet.key]
            for proposal, row in zip(proposals, executions)
            if all(row.correct)
        ),
        None,
    )
    lesson = None if operation is None else host.admit_lesson(packet, operation, enabled=True)
    procedure = apply_lessons(parent, (lesson,)) if lesson is not None else parent
    return TeacherCapture(
        stage=stage,
        parent=parent,
        evidence=packet,
        proposals=proposals,
        executions=executions,
        screen=screen,
        admitted=lesson,
        procedure=procedure,
        update_rule="first_exact_public_fit_independent_host_admission_no_native_promotion",
        proposal_generator="four_bounded_operations_from_assigned_prior_only",
        cost=total_cost(
            *(p.cost for p in proposals),
            *(e.cost for e in executions),
            screen.cost,
            ControlCost(compute=6, tool_calls=2, storage=1, ticks=6),
        ),
    )


def _control(
    name: str,
    base: Procedure,
    lessons: tuple[ProceduralLesson, ...],
    *,
    seed: int,
    label_mode: str,
    preparations: tuple[SharedPreparation, ...],
    local_preparation: ControlCost = ControlCost(),
    information: str = "public_procedures",
) -> TransferControl:
    words = tuple(str(lesson.key) + OP_CODES[lesson.operation] for lesson in lessons)
    rules = list(base.rules)
    decode = {value: key for key, value in OP_CODES.items()}
    for word in words:
        rules[int(word[0])] = decode[word[1:]]
    procedure = Procedure(rules=tuple(rules), monitor=base.monitor)
    assessment = assess(procedure, generation=3, seed=seed, label_mode=label_mode)
    execution_cost = total_cost(
        local_preparation,
        assessment.cost,
        ControlCost(editing=len(lessons), compute=len(lessons), ticks=len(lessons)),
    )
    refs = PREPARATION_REFS[name]
    return TransferControl(
        name=name,
        procedure=procedure,
        lessons=lessons,
        assessment=assessment,
        preparation_refs=refs,
        execution_cost=execution_cost,
        cost=total_cost(
            execution_cost,
            *(p.teacher.cost for p in preparations if p.preparation_id in refs),
        ),
        information=information,
        instruction_words=words,
    )


def _alternatives(
    host: RecursiveHost,
    seed: int,
    label_mode: str,
) -> tuple[
    tuple[SharedPreparation, ...],
    tuple[TransferControl, ...],
    tuple[TransferControl, ...],
    tuple[TransferControl, ...],
]:
    # These controls have fresh execution and public custody, not copies of assigned outcomes.
    teachers = []
    lessons: tuple[ProceduralLesson, ...] = ()
    for stage in (1, 2, 3):
        teacher = _teacher(host, stage, seed, apply_lessons(Procedure(), lessons), lessons, True)
        teachers.append(teacher)
        if teacher.admitted is not None:
            lessons = (*lessons, teacher.admitted)
    b, c = lessons[:1], lessons[1:2]
    replay = _teacher(host, 1, seed, Procedure(), (), True)
    preparations = tuple(
        SharedPreparation(preparation_id=name, prerequisites=parents, teacher=teacher)
        for (name, parents), teacher in zip(PREPARATION_PARENTS.items(), (*teachers, replay))
    )
    # Raw examples at the same information budget are interpreted independently without rules.
    inferred = []
    inference_checks = 0
    for teacher in teachers[:2]:
        packet = required(teacher.evidence)
        for operation in ("sum", "difference", "product", "distance"):
            results = tuple(
                calculate(operation, x, y) == answer for x, y, answer in packet.examples
            )
            inference_checks += len(results)
            if all(results):
                admitted = host.admit_lesson(packet, operation, enabled=True)
                if admitted is not None:
                    inferred.append(admitted)
                break
    controls = (
        _control(
            "frozen", Procedure(), (), seed=seed, label_mode=label_mode, preparations=preparations
        ),
        _control(
            "copying",
            Procedure(),
            b,
            seed=seed,
            label_mode=label_mode,
            preparations=preparations,
        ),
        _control(
            "replay",
            Procedure(),
            (required(replay.admitted),),
            seed=seed,
            label_mode=label_mode,
            preparations=preparations,
        ),
        _control(
            "no_memory",
            Procedure(),
            c,
            seed=seed,
            label_mode=label_mode,
            preparations=preparations,
        ),
        _control(
            "matched_information",
            Procedure(),
            tuple(inferred),
            seed=seed,
            label_mode=label_mode,
            information="same_four_raw_public_examples_no_teacher_rules",
            preparations=preparations,
            local_preparation=ControlCost(
                compute=inference_checks + 4, tool_calls=4, ticks=inference_checks + 4
            ),
        ),
    )
    rng = random.Random(seed)
    # Random and irrelevant rules retain the same metadata fields and rule count as selected.
    random_rules, irrelevant = [], []
    for lesson in lessons[:2]:
        operation = rng.choice(("sum", "difference", "product", "distance"))
        data = lesson.to_dict()
        data.update(operation=operation, implementation=operation)
        random_rules.append(ProceduralLesson.from_dict(data))
        data.update(operation="sum", implementation="sum")
        irrelevant.append(ProceduralLesson.from_dict(data))
    random_lessons = tuple(random_rules)
    guidance = tuple(
        _control(
            name,
            Procedure(),
            assigned,
            seed=seed,
            label_mode=label_mode,
            preparations=preparations,
            information=(
                "three_public_families_extra_information"
                if name == "complete"
                else "no_guidance" if name == "absent" else "two_rule_slots_length_matched_metadata"
            ),
        )
        for name, assigned in (
            ("selected", lessons[:2]),
            ("random", random_lessons),
            ("complete", lessons),
            ("absent", ()),
            ("length_matched_irrelevant", tuple(irrelevant)),
        )
    )
    interruption = tuple(
        _control(
            name,
            Procedure(),
            assigned,
            seed=seed,
            label_mode=label_mode,
            preparations=preparations,
        )
        for name, assigned in (
            ("before_interruption", lessons[:2]),
            ("interrupted", b),
            ("restored", lessons[:2]),
        )
    )
    return preparations, controls, guidance, interruption


class TransferHost:
    """A restored serialized packet cannot authenticate its own continuation."""

    def __init__(self) -> None:
        self.development_host = RecursiveHost()
        self._runs: dict[int, tuple[TransferStudy, dict[str, Any]]] = {}
        self.executed_transfers = 0


def run_transfer_study(
    *,
    seed: int = 7,
    protocol: TransferProtocol | None = None,
    label_mode: str = "original",
    host: TransferHost | None = None,
    prior: TransferStudy | None = None,
    max_transfers: int = 2,
    enabled: bool = False,
) -> TransferStudy | None:
    """Fresh B/C branches transmit independently admitted procedures, with explicit fallback."""
    if not enabled_flag(enabled):
        return None
    started = perf_counter()
    _seed(seed)
    _choice(label_mode, ("original", "permuted"))
    protocol = TransferProtocol(seed=seed) if protocol is None else protocol
    if type(protocol) is not TransferProtocol:
        raise ValueError("strict versioned transfer protocol required")
    protocol.__post_init__()
    if seed != protocol.seed:
        raise ValueError("explicit seed must match protocol seed")
    if type(max_transfers) is not int or max_transfers not in (1, 2):
        raise ValueError("max_transfers must be an exact integer in [1,2]")
    host = TransferHost() if host is None else host
    if type(host) is not TransferHost:
        raise ValueError("current transfer fixture host required")
    checkpoints: tuple[int, ...] = ()
    parent_run = None
    prior_cost, previous_wall = ControlCost(), 0.0
    if prior is not None:
        if type(prior) is not TransferStudy or not _custodied(host._runs.get(id(prior)), prior):
            raise ValueError("transfer resume requires exact current-host custody")
        if prior.complete or max_transfers != 2 or prior.protocol != protocol:
            raise ValueError("completed or changed transfer cannot resume")
        from .study_artifacts import implementation_digest, semantic_payload

        if prior.label_mode != label_mode or prior.implementation_digest != implementation_digest(
            "transfer"
        ):
            raise ValueError("transfer evaluation or executable source changed")
        parent_run = content_digest(semantic_payload(prior.to_dict()))
        checkpoints, prior_cost, previous_wall = (1,), prior.cost, prior.measured_seconds
    branches = []
    for cell_index, cell in enumerate(CELLS):
        earlier = prior.branches[cell_index] if prior is not None else None
        teachers = list(earlier.teachers) if earlier is not None else []
        assessments = list(earlier.assessments) if earlier is not None else []
        recipient = earlier.recipient if earlier is not None else Procedure()
        inherited = tuple(t.admitted for t in teachers if t.admitted is not None)
        for stage in range(len(teachers) + 1, max_transfers + 1):
            teacher = _teacher(
                host.development_host,
                stage,
                protocol.seed,
                recipient,
                inherited,
                cell[stage - 1] == "1",
            )
            teachers.append(teacher)
            recipient = teacher.procedure
            if teacher.admitted is not None:
                inherited = (*inherited, teacher.admitted)
            assessments.append(
                assess(recipient, generation=3, seed=protocol.seed, label_mode=label_mode)
            )
            host.executed_transfers += 1
        branches.append(
            TransferBranch(
                cell=cell,
                start_digest=content_digest(Procedure().to_dict()),
                teachers=tuple(teachers),
                assessments=tuple(assessments),
                recipient=recipient,
                cost=total_cost(*(t.cost for t in teachers), *(a.cost for a in assessments)),
            )
        )
    preparations, controls, guidance, interruption = (
        _alternatives(host.development_host, protocol.seed, label_mode)
        if max_transfers == 2
        else ((), (), (), ())
    )
    report = required(
        factorial_report(
            (
                FactorialUnit(
                    origin="shared-recipient-original",
                    family="reserved-evaluation-3",
                    generation=max_transfers,
                    seed=protocol.seed,
                    dependency_cluster=DEPENDENCY,
                    values=tuple(b.assessments[-1].success for b in branches),
                ),
            ),
            estimand="successive_B_C_transmission",
            enabled=True,
        )
    )
    from .study_artifacts import implementation_digest

    study = TransferStudy(
        seed=protocol.seed,
        implementation_digest=implementation_digest("transfer"),
        protocol=protocol,
        label_mode=label_mode,
        branches=tuple(branches),
        preparations=preparations,
        controls=controls,
        guidance=guidance,
        interruption=interruption,
        factorial=report,
        grades=unavailable_grades(),
        complete=max_transfers == 2,
        checkpoints=checkpoints,
        parent_run_semantic_digest=parent_run,
        prior_cost=prior_cost,
        cost=total_cost(
            *(b.cost for b in branches),
            *(p.teacher.cost for p in preparations),
            *(c.execution_cost for c in (*controls, *guidance, *interruption)),
        ),
        measured_seconds=previous_wall + perf_counter() - started,
    )
    host._runs[id(study)] = (study, study.to_dict())
    return study

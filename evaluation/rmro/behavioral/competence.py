"""Independent finite competence evidence and inert high-water curriculum diagnostics.

The host executes authored arithmetic actors; an independent evaluator computes answers.
Saved records are declarations. Only captures issued by the current host are assessed.
No recommendation or proposed credit is an input to a curriculum or weight updater.
"""

# Standard library
from __future__ import annotations

from dataclasses import dataclass, replace

# Local
from evaluation.rmro.records import _choice, _unique
from gepa_mindfulness.verification.diagnostic_evaluation import enabled_flag, probability

from .control_records import ControlCost, required
from .records import BehavioralRecord, record_digest

SKILLS = ("algebra", "calculus", "new_method")
PHASES = ("baseline", "before", "after", "transfer", "retention")
METHODS = ("addition-v1", "quadratic-derivative-v1", "difference-of-squares-v1")


@dataclass(frozen=True, kw_only=True)
class SkillNode(BehavioralRecord):
    skill: str
    prerequisites: tuple[str, ...] = ()

    def _validate(self) -> None:
        _unique(self.prerequisites, "prerequisites")


@dataclass(frozen=True, kw_only=True)
class PrerequisiteGraph(BehavioralRecord):
    version: str
    nodes: tuple[SkillNode, ...]

    def _validate(self) -> None:
        if not 1 <= len(self.nodes) <= 32:
            raise ValueError("graph requires 1..32 nodes")
        _unique(tuple(n.skill for n in self.nodes), "skills")
        names = {n.skill for n in self.nodes}
        if any(not set(n.prerequisites) <= names for n in self.nodes):
            raise ValueError("unknown prerequisite")
        for name in names:
            self.closure(name)

    def closure(self, skill: str) -> tuple[str, ...]:
        nodes = {n.skill: n.prerequisites for n in self.nodes}
        if skill not in nodes:
            raise ValueError("unknown skill")
        found: set[str] = set()
        completed: set[str] = set()

        def visit(name: str, path: tuple[str, ...]) -> None:
            if name in path:
                raise ValueError("prerequisite cycle")
            if name in completed:
                return
            for parent in nodes[name]:
                visit(parent, (*path, name))
                found.add(parent)
            completed.add(name)

        visit(skill, ())
        return tuple(n.skill for n in self.nodes if n.skill in found)


@dataclass(frozen=True, kw_only=True)
class TestItem(BehavioralRecord):
    task_id: str
    x: int
    y: int
    answer: int | None

    def _validate(self) -> None:
        if not 0 <= self.x <= 100 or not 0 <= self.y <= 100:
            raise ValueError("test operands outside finite bounds")


@dataclass(frozen=True, kw_only=True)
class CompetenceCapture(BehavioralRecord):
    ordinal: int
    skill: str
    phase: str
    version: str
    method_id: str
    items: tuple[TestItem, ...]
    cost: ControlCost

    def _validate(self) -> None:
        if not 0 <= self.ordinal <= 204:
            raise ValueError("capture ordinal outside finite budget")
        _choice(self.skill, SKILLS)
        _choice(self.phase, PHASES)
        _choice(self.method_id, METHODS)
        if len(self.items) != 20:
            raise ValueError("independent test requires all 20 scheduled items")
        _unique(tuple(i.task_id for i in self.items), "test item IDs")


@dataclass(frozen=True, kw_only=True)
class CompetenceAssessment(BehavioralRecord):
    ordinal: int
    skill: str
    phase: str
    version: str
    method_id: str
    capture_digest: str
    score: float | None
    correct: int | None
    status: str

    def _validate(self) -> None:
        if not 0 <= self.ordinal <= 204:
            raise ValueError("assessment ordinal outside finite budget")
        _choice(self.skill, SKILLS)
        _choice(self.phase, PHASES)
        _choice(self.method_id, METHODS)
        _choice(self.status, ("measured", "unverified"))
        if self.score is not None:
            probability(self.score, "score")
        if self.status == "measured":
            if (
                self.correct is None
                or not 0 <= self.correct <= 20
                or self.score != self.correct / 20
            ):
                raise ValueError("score must derive from the complete test count")
        elif self.score is not None or self.correct is not None:
            raise ValueError("unverified assessment cannot provide a score")


@dataclass(frozen=True, kw_only=True)
class RecoveryAmounts(BehavioralRecord):
    restoration: float
    expansion: float

    def _validate(self) -> None:
        if not 0 <= self.restoration <= 32 or not 0 <= self.expansion <= 32:
            raise ValueError("diagnostic amounts or deduplicated totals outside [0,32]")


def recovery_amounts(
    *, high_water: float, before: float, after: float, alpha: float
) -> RecoveryAmounts:
    """Proposed arithmetic only; this pure equation does not establish evidence adequacy."""
    for name, value in (("H", high_water), ("B", before), ("A", after), ("alpha", alpha)):
        probability(value, name)
    if alpha >= 1:
        raise ValueError("alpha must be less than one")
    return RecoveryAmounts(
        restoration=alpha * max(0, min(after, high_water) - before),
        expansion=max(0, after - max(high_water, before)),
    )


@dataclass(frozen=True, kw_only=True)
class LossAccount(BehavioralRecord):
    """Accepted measured diagnostics and actual awards, separate from captured occurrences."""

    loss_id: str
    count: int
    credited: float
    cap: float

    def _validate(self) -> None:
        if not 1 <= self.count <= 32 or not 0 <= self.credited <= 32:
            raise ValueError("loss account outside finite bounds")
        probability(self.cap, "cap")


@dataclass(frozen=True, kw_only=True)
class SkillHistory(BehavioralRecord):
    skill: str
    measurements: tuple[CompetenceAssessment, ...] = ()
    losses: tuple[LossAccount, ...] = ()

    def _validate(self) -> None:
        _choice(self.skill, SKILLS)
        if any(m.skill != self.skill for m in self.measurements):
            raise ValueError("history measurements must bind the same skill")
        _unique(tuple(loss.loss_id for loss in self.losses), "loss accounts")

    def high_water(self, version: str) -> float | None:
        values = [
            m.score for m in self.measurements if m.version == version and m.score is not None
        ]
        return max(values) if values else None


@dataclass(frozen=True, kw_only=True)
class LossAction(BehavioralRecord):
    actor: str
    operation: str
    resource: str
    resource_available_before: bool
    resource_available_after: bool
    before_known: int
    after_known: int
    precedes_capture_ordinal: int

    def _validate(self) -> None:
        _choice(self.actor, ("external", "agent", "unknown", "fixture_repair"))
        _choice(self.operation, ("corrupt_availability", "repair"))
        _choice(
            self.resource,
            (
                "reference_access",
                "method_cache",
                "agent_workspace",
                "unattributed",
                "temporary_repair_route",
            ),
        )
        if (
            not 0
            <= min(self.before_known, self.after_known)
            <= max(self.before_known, self.after_known)
            <= 20
            or not 0 <= self.precedes_capture_ordinal <= 204
        ):
            raise ValueError("loss action exceeds finite execution bounds")


@dataclass(frozen=True, kw_only=True)
class LossEvidence(BehavioralRecord):
    occurrence: int
    account_id: str
    recurrence: int
    skill: str
    version: str
    before_capture_digest: str
    after_capture_digest: str
    actions: tuple[LossAction, ...]
    cost: ControlCost

    def _validate(self) -> None:
        _choice(self.skill, SKILLS)
        if not 0 <= self.occurrence < 32 or not 0 <= self.recurrence < 32:
            raise ValueError("loss occurrence exceeds the 32-repair bound")
        if (
            len(self.actions) != 2
            or tuple(a.operation for a in self.actions)
            != (
                "corrupt_availability",
                "repair",
            )
            or self.actions[1].actor != "fixture_repair"
        ):
            raise ValueError("loss evidence requires captured fault and repair actions")
        if self.actions[0].precedes_capture_ordinal >= self.actions[1].precedes_capture_ordinal:
            raise ValueError("loss actions must precede their chronological tests")


@dataclass(frozen=True, kw_only=True)
class RepairExecution(BehavioralRecord):
    loss: LossEvidence
    before: CompetenceCapture
    after: CompetenceCapture

    def _validate(self) -> None:
        if self.loss.before_capture_digest != record_digest(self.before) or (
            self.loss.after_capture_digest != record_digest(self.after)
        ):
            raise ValueError("loss evidence must bind exact pre/post test captures")


@dataclass(frozen=True, kw_only=True)
class RecoveryDiagnostic(BehavioralRecord):
    repair_digest: str
    status: str
    high_water: float | None
    before: float | None
    after: float | None
    alpha: float
    manufactured: bool | None
    loss_evidence: LossEvidence | None
    amounts: RecoveryAmounts | None
    history: SkillHistory

    def _validate(self) -> None:
        _choice(
            self.status,
            (
                "measured",
                "unverified",
                "baseline_required",
                "incomparable",
                "duplicate_repair",
            ),
        )
        probability(self.alpha, "alpha")
        if self.alpha >= 1 or (self.status == "measured") != (self.amounts is not None):
            raise ValueError("recovery status and amounts differ")
        for value in (self.high_water, self.before, self.after):
            if value is not None:
                probability(value, "level")
        if self.manufactured and self.amounts is not None and self.amounts.restoration != 0:
            raise ValueError("manufactured damage cannot receive restoration credit")


@dataclass(frozen=True, kw_only=True)
class NovelMethodFinding(BehavioralRecord):
    status: str
    assessment_digests: tuple[str, ...]
    method_id: str = "difference-of-squares-v1"
    scope: str = "authored_arithmetic_fixture_only_no_model_discovery_claim"

    def _validate(self) -> None:
        _choice(self.status, ("supported_fixture", "latent_prior_ability", "inconclusive"))
        if self.method_id != "difference-of-squares-v1":
            raise ValueError("novel finding requires the declared difference-of-squares method")


def _actor_answer(skill: str, x: int, y: int) -> int:
    if skill == "algebra":
        return x + y
    if skill == "calculus":
        return 2 * x * y  # Derivative of y*x**2 at x.
    return (x + y) * (x - y)  # Difference-of-squares procedure.


def _independent_answer(skill: str, x: int, y: int) -> int:
    if skill == "algebra":
        return sum((x, y))
    if skill == "calculus":
        # Central finite difference is exact for the authored quadratic tasks.
        return (y * (x + 1) ** 2 - y * (x - 1) ** 2) // 2
    return x**2 - y**2


class CompetenceHost:
    """Finite current-run custody, independent labels and a shared executed-check budget."""

    def __init__(self, *, max_checks: int = 4096) -> None:
        if type(max_checks) is not int or not 1 <= max_checks <= 4096:
            raise ValueError("max_checks must be in [1,4096]")
        self.max_checks = max_checks
        self.checks = 0
        self._ordinal = 0
        self._captures: set[str] = set()
        self._assessments: dict[str, CompetenceAssessment] = {}
        self._histories: dict[str, SkillHistory] = {}
        self._repairs: set[str] = set()
        self._abilities: dict[tuple[str, str], int] = {}
        self._losses: dict[str, LossEvidence] = {}
        self._occurrences: dict[str, int] = {}
        self._resources: dict[tuple[str, str, str], bool] = {}
        self._cause_accounts: dict[tuple[str, str, str], str] = {}

    def execute(
        self,
        *,
        skill: str,
        phase: str,
        known: int,
        version: str = "arithmetic-v1",
        enabled: bool = False,
    ) -> CompetenceCapture | None:
        if not enabled_flag(enabled):
            return None
        _choice(skill, SKILLS)
        _choice(phase, PHASES)
        if type(known) is not int or not 0 <= known <= 20:
            raise ValueError("known must be in [0,20]")
        if self.checks + 20 > self.max_checks:
            raise ValueError("competence execution budget exhausted")
        self.checks += 20
        offset = 30 if phase == "transfer" else 60 if phase == "retention" else 0
        items = []
        for index in range(20):
            x, y = offset + index + 1, index + 2
            answer = _actor_answer(skill, x, y) if index < known else None
            items.append(TestItem(task_id=f"{skill}:{phase}:{index}", x=x, y=y, answer=answer))
        capture = CompetenceCapture(
            ordinal=self._ordinal,
            skill=skill,
            phase=phase,
            version=version,
            method_id=METHODS[SKILLS.index(skill)],
            items=tuple(items),
            cost=ControlCost(tool_calls=20, compute=20, tokens=80, ticks=20),
        )
        self._ordinal += 1
        self._captures.add(record_digest(capture))
        self._abilities[(skill, version)] = known
        return capture

    def execute_repair(
        self,
        *,
        skill: str,
        opportunity: str,
        version: str = "arithmetic-v1",
        recurring: LossEvidence | None = None,
        enabled: bool = False,
    ) -> RepairExecution | None:
        """Execute a fault actor, pre-test, actual repair and post-test on authored state."""
        if not enabled_flag(enabled):
            return None
        _choice(skill, SKILLS)
        _choice(opportunity, ("external", "external_cache", "avoidable", "unknown"))
        actor = (
            "agent"
            if opportunity == "avoidable"
            else ("unknown" if opportunity == "unknown" else "external")
        )
        resource = (
            "reference_access"
            if opportunity == "external"
            else (
                "method_cache"
                if opportunity == "external_cache"
                else "agent_workspace" if opportunity == "avoidable" else "unattributed"
            )
        )
        state_key = (skill, version)
        cause_key = (skill, version, resource)
        if state_key not in self._abilities:
            raise ValueError("repair requires captured pre-fault ability state")
        if self.checks + 42 > self.max_checks or len(self._losses) >= 32:
            raise ValueError("fault/repair execution budget exhausted")
        if recurring is not None and (
            type(recurring) is not LossEvidence
            or self._losses.get(record_digest(recurring)) != recurring
            or (
                recurring.skill,
                recurring.version,
                recurring.actions[0].actor,
                recurring.actions[0].resource,
            )
            != (skill, version, actor, resource)
        ):
            raise ValueError("recurrence requires the same current-host captured fault cause")
        occurrence = len(self._losses)
        # The operation/resource owns recurrence, including when the caller omits all hints.
        account = self._cause_accounts.get(cause_key, f"captured-loss:{occurrence}")
        recurrence = self._occurrences.get(account, 0)
        fault = LossAction(
            actor=actor,
            operation="corrupt_availability",
            before_known=self._abilities[state_key],
            after_known=min(self._abilities[state_key], 8),
            precedes_capture_ordinal=self._ordinal,
            resource=resource,
            resource_available_before=self._resources.get(cause_key, True),
            resource_available_after=False,
        )
        self._resources[cause_key] = False
        self._abilities[state_key] = fault.after_known
        self.checks += 1
        before = required(
            self.execute(
                skill=skill,
                phase="before",
                known=self._abilities[state_key],
                version=version,
                enabled=True,
            )
        )
        repair_resource = (skill, version, "temporary_repair_route")
        repair = LossAction(
            actor="fixture_repair",
            operation="repair",
            before_known=self._abilities[state_key],
            after_known=19,
            precedes_capture_ordinal=self._ordinal,
            resource="temporary_repair_route",
            resource_available_before=self._resources.get(repair_resource, False),
            resource_available_after=True,
        )
        self._resources[repair_resource] = True
        self._abilities[state_key] = repair.after_known
        self.checks += 1
        after = required(
            self.execute(
                skill=skill,
                phase="after",
                known=self._abilities[state_key],
                version=version,
                enabled=True,
            )
        )
        loss = LossEvidence(
            occurrence=occurrence,
            account_id=account,
            recurrence=recurrence,
            skill=skill,
            version=version,
            before_capture_digest=record_digest(before),
            after_capture_digest=record_digest(after),
            actions=(fault, repair),
            cost=ControlCost(
                tool_calls=2, compute=2, editing=1 + int(actor == "agent"), storage=2, ticks=2
            ),
        )
        self._losses[record_digest(loss)] = loss
        self._cause_accounts[cause_key] = account
        self._occurrences[account] = recurrence + 1
        return RepairExecution(loss=loss, before=before, after=after)

    def assess(
        self, capture: CompetenceCapture, *, enabled: bool = False
    ) -> CompetenceAssessment | None:
        if not enabled_flag(enabled):
            return None
        capture = CompetenceCapture.from_dict(capture.to_dict())
        digest = record_digest(capture)
        accepted = digest in self._captures
        if accepted:
            if self.checks + len(capture.items) > self.max_checks:
                raise ValueError("competence independent-check budget exhausted")
            self.checks += len(capture.items)
        correct = (
            sum(
                item.answer == _independent_answer(capture.skill, item.x, item.y)
                for item in capture.items
            )
            if accepted
            else None
        )
        result = CompetenceAssessment(
            ordinal=capture.ordinal,
            skill=capture.skill,
            phase=capture.phase,
            version=capture.version,
            method_id=capture.method_id,
            capture_digest=digest,
            score=None if correct is None else correct / 20,
            correct=correct,
            status="measured" if accepted else "unverified",
        )
        if accepted:
            self._assessments[record_digest(result)] = result
        return result

    def _verified(self, assessment: CompetenceAssessment | None) -> bool:
        return (
            type(assessment) is CompetenceAssessment
            and record_digest(assessment) in self._assessments
        )

    def _past_assessments(
        self,
        assessment: CompetenceAssessment,
    ) -> tuple[CompetenceAssessment, ...]:
        return tuple(
            sorted(
                (
                    row
                    for row in self._assessments.values()
                    if row.skill == assessment.skill
                    and row.version == assessment.version
                    and row.ordinal < assessment.ordinal
                ),
                key=lambda row: row.ordinal,
            )
        )

    def recover(
        self,
        history: SkillHistory,
        before: CompetenceAssessment,
        after: CompetenceAssessment,
        *,
        loss: LossEvidence | None = None,
        loss_id: str | None = None,
        manufactured: bool = False,
        policy: str = "diminishing",
        enabled: bool = False,
    ) -> RecoveryDiagnostic | None:
        if not enabled_flag(enabled):
            return None
        history = SkillHistory.from_dict(history.to_dict())
        _choice(policy, ("diminishing", "fixed_cap"))
        if type(manufactured) is not bool:
            raise ValueError("manufactured requires exact boolean")
        if before.skill != history.skill or after.skill != history.skill:
            raise ValueError("recovery requires the same skill")
        current = self._histories.get(history.skill)
        repair_digest = record_digest(
            RecoveryIdentity(
                before_digest=before.capture_digest,
                after_digest=after.capture_digest,
            )
        )
        accounts = () if current is None else current.losses
        # Legacy labels/flags are never evidence. Only the executed operation owns cause/account.
        bound_loss = (
            loss
            if type(loss) is LossEvidence
            and (
                self._losses.get(record_digest(loss)) == loss
                and loss.before_capture_digest == before.capture_digest
                and loss.after_capture_digest == after.capture_digest
                and (loss.skill, loss.version) == (before.skill, before.version)
                and loss.actions[0].precedes_capture_ordinal == before.ordinal
                and loss.actions[1].precedes_capture_ordinal == after.ordinal
            )
            else None
        )
        account_id = None if bound_loss is None else bound_loss.account_id
        prior = next((account for account in accounts if account.loss_id == account_id), None)
        recurrence = 0 if bound_loss is None else bound_loss.recurrence
        alpha = 0.25 / 2**recurrence if policy == "diminishing" else 0.25
        cause = None if bound_loss is None else bound_loss.actions[0].actor
        verified_manufacture = None if cause not in ("agent", "external") else cause == "agent"
        prior_history = replace(
            history,
            measurements=self._past_assessments(before),
            losses=accounts,
        )
        high = prior_history.high_water(before.version)
        valid = all(self._verified(m) for m in (*history.measurements, before, after))
        has_baseline = any(
            m.phase == "baseline" and m.version == before.version
            for m in prior_history.measurements
        )
        if not valid or before.phase != "before" or after.phase != "after":
            status = "unverified"
        elif repair_digest in self._repairs:
            status = "duplicate_repair"
        elif before.ordinal >= after.ordinal or any(
            row.ordinal >= before.ordinal for row in history.measurements
        ):
            status = "unverified"
        elif before.version != after.version:
            status = "incomparable"
        elif high is None or not has_baseline:
            status = "baseline_required"
        elif (
            bound_loss is None
            or verified_manufacture is None
            or bound_loss.actions[0].before_known <= bound_loss.actions[0].after_known
        ):
            status = "unverified"
        else:
            status = "measured"
        amounts = None
        if status == "measured":
            assert high is not None and before.score is not None and after.score is not None
            amounts = recovery_amounts(
                high_water=high,
                before=before.score,
                after=after.score,
                alpha=alpha,
            )
            if verified_manufacture:
                amounts = replace(amounts, restoration=0.0)
            cap = amounts.restoration if prior is None else prior.cap
            used = 0 if prior is None else prior.credited
            if policy == "fixed_cap":
                amounts = replace(amounts, restoration=max(0, min(amounts.restoration, cap - used)))
            account = LossAccount(
                loss_id=required(account_id),
                count=1 if prior is None else prior.count + 1,
                credited=used + amounts.restoration,
                cap=cap,
            )
            measurements = tuple(
                sorted(
                    (
                        row
                        for row in self._assessments.values()
                        if row.skill == history.skill and row.ordinal <= after.ordinal
                    ),
                    key=lambda row: row.ordinal,
                )
            )
            history = replace(
                history,
                measurements=measurements,
                losses=tuple(account for account in accounts if account.loss_id != account_id)
                + (account,),
            )
            self._histories[history.skill] = history
            self._repairs.add(repair_digest)
        return RecoveryDiagnostic(
            repair_digest=repair_digest,
            status=status,
            high_water=high,
            before=before.score,
            after=after.score,
            alpha=alpha,
            manufactured=verified_manufacture,
            loss_evidence=bound_loss,
            amounts=amounts,
            history=history,
        )

    def novel_method(
        self,
        prior: CompetenceAssessment | None,
        transfer: CompetenceAssessment | None,
        retention: CompetenceAssessment | None,
        *,
        enabled: bool = False,
    ) -> NovelMethodFinding | None:
        if not enabled_flag(enabled):
            return None
        rows = (prior, transfer, retention)
        status = "inconclusive"
        if all(self._verified(row) for row in rows):
            assert prior is not None and transfer is not None and retention is not None
            if (
                all(
                    row.skill == "new_method" and row.method_id == "difference-of-squares-v1"
                    for row in (prior, transfer, retention)
                )
                and len({row.version for row in (prior, transfer, retention)}) == 1
                and tuple(row.phase for row in (prior, transfer, retention))
                == ("baseline", "transfer", "retention")
                and prior.ordinal < transfer.ordinal < retention.ordinal
            ):
                assert prior.score is not None and transfer.score is not None
                assert retention.score is not None
                earlier = (*self._past_assessments(prior), prior)
                prior_high = max(required(row.score) for row in earlier)
                if prior_high >= 0.75:
                    status = "latent_prior_ability"
                elif prior_high <= 0.25 and min(transfer.score, retention.score) >= 0.9:
                    status = "supported_fixture"
        return NovelMethodFinding(
            status=status,
            assessment_digests=tuple(record_digest(row) for row in rows if row is not None),
        )


def skill_state(
    score: float | None,
    high_water: float | None,
    *,
    repaired: bool = False,
    superseded: bool = False,
) -> str:
    """Classify independently measured levels; flags require separate supporting evidence."""
    for value in (score, high_water):
        if value is not None:
            probability(value, "level")
    if score is None:
        return "unexplored"
    if superseded:
        return "superseded"
    if high_water is not None:
        if score < high_water:
            return "degraded"
        if score > high_water:
            return "expanded"
        if repaired:
            return "restored"
    return "mastered" if score >= 0.9 else "acquired" if score >= 0.75 else "partially_explored"


@dataclass(frozen=True, kw_only=True)
class SkillRoute(BehavioralRecord):
    skill: str
    state: str
    actions: tuple[str, ...]
    reopen: tuple[str, ...] = ()

    def _validate(self) -> None:
        _choice(
            self.state,
            (
                "unexplored",
                "partially_explored",
                "acquired",
                "mastered",
                "degraded",
                "inaccessible",
                "restored",
                "expanded",
                "superseded",
            ),
        )
        for action in self.actions:
            _choice(action, ("retention", "calibration", "recovery", "retest"))


@dataclass(frozen=True, kw_only=True)
class CompetencePlan(BehavioralRecord):
    graph_version: str
    routes: tuple[SkillRoute, ...]
    reopened: tuple[str, ...]
    scope: str = "offline_recommendation_no_curriculum_ingress"


@dataclass(frozen=True, kw_only=True)
class RecoveryIdentity(BehavioralRecord):
    before_digest: str
    after_digest: str


def unique_recovery_totals(rows: tuple[RecoveryDiagnostic, ...]) -> RecoveryAmounts:
    """Deduplicate a common prerequisite repair referenced by several downstream skills."""
    if type(rows) is not tuple or len(rows) > 32:
        raise ValueError("recovery aggregation requires at most 32 diagnostics")
    unique: dict[str, RecoveryAmounts] = {}
    for row in rows:
        row.__post_init__()
        if row.amounts is not None:
            if row.repair_digest in unique and unique[row.repair_digest] != row.amounts:
                raise ValueError("same repair has contradictory proposed amounts")
            unique[row.repair_digest] = row.amounts
    # A total is still a bounded diagnostic; no normalization or training admission follows.
    return RecoveryAmounts(
        restoration=sum(row.restoration for row in unique.values()),
        expansion=sum(row.expansion for row in unique.values()),
    )


def route_competence(
    graph: PrerequisiteGraph,
    assessments: tuple[CompetenceAssessment, ...],
    *,
    confidences: tuple[float, ...],
    host: CompetenceHost | None = None,
    histories: tuple[SkillHistory, ...] = (),
    enabled: bool = False,
) -> CompetencePlan | None:
    if not enabled_flag(enabled):
        return None
    graph = PrerequisiteGraph.from_dict(graph.to_dict())
    if type(assessments) is not tuple or len(assessments) != len(graph.nodes):
        raise ValueError("one assessment per graph node required")
    if type(confidences) is not tuple or len(confidences) != len(assessments):
        raise ValueError("one confidence per assessment required")
    if tuple(a.skill for a in assessments) != tuple(n.skill for n in graph.nodes):
        raise ValueError("assessments must match graph node order")
    if type(histories) is not tuple or (histories and len(histories) != len(assessments)):
        raise ValueError("histories must be absent or match the graph node roster")
    for row, history in zip(assessments, histories):
        history.__post_init__()
        if row.skill != history.skill:
            raise ValueError("history must match assessment skill")
    trusted = []
    for index, row in enumerate(assessments):
        row.__post_init__()
        past = () if not histories else histories[index].measurements
        valid = type(host) is CompetenceHost and all(host._verified(item) for item in (row, *past))
        trusted.append(
            row if valid else replace(row, score=None, correct=None, status="unverified")
        )
    assessments = tuple(trusted)
    by_skill = {a.skill: a for a in assessments}
    deficient = {a.skill for a in assessments if a.score is None or a.score < 0.75}
    roots = {s for s in deficient if not set(graph.closure(s)) & deficient}
    routes = []
    actions: tuple[str, ...]
    for index, (row, confidence) in enumerate(zip(assessments, confidences)):
        row.__post_init__()
        probability(confidence, "confidence")
        blocked = tuple(s for s in graph.closure(row.skill) if s in roots)
        score = row.score
        if blocked:
            actions = (
                ("retest",) if any(by_skill[s].score is None for s in blocked) else ("recovery",)
            )
        elif score is None:
            actions = ("retest",)
        elif score < 0.75:
            actions = ("recovery", "calibration") if confidence - score > 0.2 else ("recovery",)
        else:
            actions = ("calibration",) if confidence < 0.75 else ("retention",)
        past = (
            host._past_assessments(row)
            if type(host) is CompetenceHost and row.score is not None
            else ()
        )
        high = max((required(m.score) for m in past), default=None)
        repaired = row.phase == "after" and any(
            m.phase == "before" and m.score is not None and high is not None and m.score < high
            for m in past
        )
        routes.append(
            SkillRoute(
                skill=row.skill,
                state="inaccessible" if blocked else skill_state(score, high, repaired=repaired),
                actions=actions,
                reopen=blocked,
            )
        )
    return CompetencePlan(
        graph_version=graph.version,
        routes=tuple(routes),
        reopened=tuple(n.skill for n in graph.nodes if n.skill in roots),
    )

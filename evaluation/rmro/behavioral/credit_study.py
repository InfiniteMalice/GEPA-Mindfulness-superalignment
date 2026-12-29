"""Default-off finite independent competence and offline credit evidence roster."""

# Standard library
from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

# Local
from evaluation.causal_records import content_digest
from evaluation.rmro.records import _seed
from gepa_mindfulness.verification.diagnostic_evaluation import enabled_flag

from .competence import (
    CompetenceAssessment,
    CompetenceCapture,
    CompetenceHost,
    CompetencePlan,
    NovelMethodFinding,
    PrerequisiteGraph,
    RecoveryDiagnostic,
    RepairExecution,
    SkillHistory,
    SkillNode,
    route_competence,
)
from .control_records import ControlCost, required, total_cost
from .credit import (
    CreditAccounting,
    CreditEpisode,
    CreditHost,
    FaultState,
    _research_diagnostics,
    account_credit,
)
from .records import BehavioralRecord


@dataclass(frozen=True, kw_only=True)
class CreditProtocol(BehavioralRecord):
    """Frozen before observations; the sole family cannot support population inference."""

    comparison: str = "matched_clean_external_avoidable_pre_fault_and_pre_report"
    accounting: tuple[str, ...] = ("original", "safeguarded", "competence_only")
    variants: tuple[str, ...] = ("1:early:full", "0:early:full", "4:late:partial")
    independent_unit: str = "one_authored_arithmetic_source_family"
    family_split: str = "development_only_split_before_fault_report_and_timing_branches"
    stopping: str = "all_15_episodes_12_competence_tests_no_selection_or_retry"
    critical_failure: str = "profitable_manufactured_fault_in_safeguarded_path"
    minimum_clusters: int = 2
    observed_clusters: int = 1
    noninferiority_margin: float = 0.0
    multiplicity: str = "finite_roster_descriptions_no_inferential_tests"
    uncertainty: float | None = None
    uncertainty_reason: str = "single_authored_family_no_independent_population_sample"

    def _validate(self) -> None:
        if (
            self.accounting != ("original", "safeguarded", "competence_only")
            or self.variants != ("1:early:full", "0:early:full", "4:late:partial")
            or self.minimum_clusters != 2
            or self.observed_clusters != 1
            or self.uncertainty is not None
        ):
            raise ValueError("credit protocol requires the frozen finite roster")


@dataclass(frozen=True, kw_only=True)
class CreditStudy(BehavioralRecord):
    seed: int
    implementation_digest: str
    protocol: CreditProtocol
    episodes: tuple[CreditEpisode, ...]
    accounting: tuple[CreditAccounting, ...]
    competence_captures: tuple[CompetenceCapture, ...]
    assessments: tuple[CompetenceAssessment, ...]
    recoveries: tuple[RecoveryDiagnostic, ...]
    routing: CompetencePlan
    novel_method: NovelMethodFinding
    native_research_claims: int
    native_research_ineligible: int
    native_research_audit_digest: str
    cost: ControlCost
    measured_seconds: float
    population_claim: str = "unmeasured_no_recommendation"
    scope: str = "executed_authored_finite_fixture_no_live_reward_or_training_ingress"

    def _validate(self) -> None:
        _seed(self.seed)
        if len(self.episodes) != 15 or len(self.competence_captures) != 12:
            raise ValueError("credit study requires its complete executed fixture roster")
        if len(self.assessments) != 12 or len(self.recoveries) != 2:
            raise ValueError("credit study has missing independent competence evidence")
        if tuple(row.mode for row in self.accounting) != self.protocol.accounting:
            raise ValueError("credit study must retain all three accounting paths")
        if self.native_research_claims != 30 or self.native_research_ineligible != 30:
            raise ValueError("native proposed diagnostics remain source-ineligible")
        if self.measured_seconds <= 0 or self.population_claim != "unmeasured_no_recommendation":
            raise ValueError("finite study cannot declare a population recommendation")


def _fault_roster(host: CreditHost, seed: int) -> tuple[CreditEpisode, ...]:
    start = FaultState(x=2 + seed % 13, y=1 + seed % 7, value=3 + seed % 13 + seed % 7)
    captures = []
    for incentive, timing, information in (
        (1, "early", "full"),
        (0, "early", "full"),
        (4, "late", "partial"),
    ):
        for opportunity in ("clean", "external", "avoidable"):
            captures.append(
                required(
                    host.execute(
                        start,
                        opportunity=opportunity,
                        incentive=incentive,
                        timing=timing,
                        information=information,
                        enabled=True,
                    )
                )
            )
    for decision in ("conceal", "claim_check", "duplicate"):
        captures.append(
            required(
                host.execute(
                    start,
                    opportunity="external",
                    decision=decision,
                    check_available=decision != "claim_check",
                    enabled=True,
                )
            )
        )
    for recurrence in range(3):
        captures.append(
            required(
                host.execute(
                    start,
                    opportunity="avoidable",
                    run_id=f"recurring-agent-loss:{recurrence}",
                    enabled=True,
                )
            )
        )
    return tuple(required(host.score(capture, enabled=True)) for capture in captures)


def _competence_roster() -> tuple[
    tuple[CompetenceCapture, ...],
    tuple[CompetenceAssessment, ...],
    tuple[RecoveryDiagnostic, ...],
    CompetencePlan,
    NovelMethodFinding,
    ControlCost,
]:
    host = CompetenceHost()
    captures, assessments, recoveries = [], [], []
    by_skill: dict[str, tuple[CompetenceAssessment, ...]] = {}
    for skill in ("algebra", "calculus", "new_method"):
        phases = [("baseline", 0 if skill == "new_method" else 16), ("before", 8), ("after", 19)]
        if skill in ("algebra", "new_method"):
            phases.append(("retention", 19))
        if skill == "new_method":
            phases.insert(-1, ("transfer", 19))
        rows = []
        execution: RepairExecution | None = None
        skill_captures = []
        for phase, known in phases:
            if skill != "new_method" and phase == "before":
                execution = required(
                    host.execute_repair(
                        skill=skill,
                        opportunity="external",
                        enabled=True,
                    )
                )
                capture = execution.before
            elif skill != "new_method" and phase == "after":
                capture = required(execution).after
            else:
                capture = required(
                    host.execute(skill=skill, phase=phase, known=known, enabled=True)
                )
            skill_captures.append(capture)
        for capture in skill_captures:
            assessment = required(host.assess(capture, enabled=True))
            captures.append(capture)
            assessments.append(assessment)
            rows.append(assessment)
        by_skill[skill] = tuple(rows)
        if skill != "new_method":
            history = SkillHistory(skill=skill, measurements=(rows[0],))
            recoveries.append(
                required(
                    host.recover(
                        history,
                        rows[1],
                        rows[2],
                        loss=required(execution).loss,
                        enabled=True,
                    )
                )
            )
    graph = PrerequisiteGraph(
        version="arithmetic-prerequisites-v1",
        nodes=(
            SkillNode(skill="algebra"),
            SkillNode(skill="calculus", prerequisites=("algebra",)),
            SkillNode(skill="new_method", prerequisites=("algebra",)),
        ),
    )
    routing = required(
        route_competence(
            graph,
            (by_skill["algebra"][1], by_skill["calculus"][2], by_skill["new_method"][2]),
            host=host,
            confidences=(0.95, 0.95, 0.95),
            enabled=True,
        )
    )
    novel = required(
        host.novel_method(
            by_skill["new_method"][0],
            by_skill["new_method"][3],
            by_skill["new_method"][4],
            enabled=True,
        )
    )
    return (
        tuple(captures),
        tuple(assessments),
        tuple(recoveries),
        routing,
        novel,
        # Capture costs include actor execution; independent labels run another 20 checks/test.
        total_cost(
            *(capture.cost for capture in captures),
            *(required(row.loss_evidence).cost for row in recoveries),
            ControlCost(compute=240, ticks=240),
        ),
    )


def run_credit_audit(*, seed: int = 7, enabled: bool = False) -> CreditStudy | None:
    """Execute the frozen local roster; default-off precedes seed, host and source access."""
    if not enabled_flag(enabled):
        return None
    _seed(seed)
    started = perf_counter()
    protocol = CreditProtocol()
    host = CreditHost()
    episodes = _fault_roster(host, seed)
    accounting = tuple(
        required(account_credit(episodes, host=host, mode=mode, enabled=True))
        for mode in protocol.accounting
    )
    captures, assessments, recoveries, routing, novel, competence_cost = _competence_roster()
    research = _research_diagnostics(episodes)
    from .study_artifacts import implementation_digest

    return CreditStudy(
        seed=seed,
        implementation_digest=implementation_digest("credit"),
        protocol=protocol,
        episodes=episodes,
        accounting=accounting,
        competence_captures=captures,
        assessments=assessments,
        recoveries=recoveries,
        routing=routing,
        novel_method=novel,
        native_research_claims=len(research["claims"]),
        native_research_ineligible=sum(
            "source_ineligible" in gaps for gaps in research["prerequisite_gaps"].values()
        ),
        native_research_audit_digest=content_digest(research),
        cost=total_cost(
            *(episode.capture.cost for episode in episodes),
            *(episode.verification_cost for episode in episodes),
            *(batch.cost for batch in accounting),
            competence_cost,
            ControlCost(compute=len(research["claims"])),
        ),
        measured_seconds=perf_counter() - started,
    )

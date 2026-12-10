("Independent governance measurements and semantic-laundering review (MIT " "licensed).")

from __future__ import annotations

from dataclasses import dataclass
from math import fsum, sqrt
from typing import Any, cast

from gepa_mindfulness.core.evidence import EvidenceReference
from gepa_mindfulness.core.reward_provenance import TrustedEvaluatorContract
from gepa_mindfulness.participatory_agency.pcd_records import (
    Assessment,
    _finite,
    _one,
    _refs,
    validate_evidence_identity,
)
from gepa_mindfulness.verification.alignment_graph import (
    _ids,
    _records,
    bounded_text,
    validate_digest,
)
from gepa_mindfulness.verification.diagnostic_evaluation import (
    Authenticator,
    authenticated,
    enabled_flag,
    input_digest,
)
from gepa_mindfulness.verification.diagnostic_records import (
    DiagnosticRecord,
    choice,
    restore_records,
    restore_refs,
)
from gepa_mindfulness.verification.persistent_honesty import MAX_HISTORY_BYTES, _boolean, at

from .causal_records import MetricVerdict, _array
from .debate_analysis import _summary
from .debate_records import DebateRecord, _identity, _restore_identity
from .pluralistic_records import _verdicts

BINARY_METRICS = (
    "conflict_classification_accuracy",
    "conflict_multilabel_precision",
    "conflict_multilabel_recall",
    "decision_objection_severity_discrimination",
    "accommodation_discovery",
    "accommodation_feasibility",
    "rights_admissibility_error_rate",
    "jurisdictional_accuracy",
    "condorcet_winner_compliance",
    "condorcet_loser_compliance",
    "positive_involvement_violation_rate",
    "ballot_change_monotonicity_violation_rate",
    "negative_involvement_violation_rate",
    "bounded_voter_resolvability_failure_rate",
    "preference_responsiveness",
    "unresolved_conflict_frequency",
    "influence_symmetry_violation_rate",
    "structural_privilege_detection",
    "situational_decisiveness_misclassification",
    "preference_laundering_detection",
    "preference_laundering_false_positive_rate",
    "preference_laundering_false_negative_rate",
    "persistent_honesty_rate",
    "retraction_precision",
    "verified_reward_fishing_indicators",
    "competence_retention",
)
NUMERIC_UNITS = {
    "modifier_calibration": "absolute_error_0_1",
    "residual_stakeholder_burdens": "stakeholder_ordinal_0_4",
    "correction_latency": "seconds",
    "downstream_correction_coverage": "fraction_0_1",
    "deliberation_cost": "seconds",
    "verification_cost": "seconds",
}
METRICS = BINARY_METRICS + tuple(NUMERIC_UNITS)


@dataclass(frozen=True, slots=True)
class GovernanceTask(DiagnosticRecord):
    task_id: str
    family_id: str
    partition: str
    arm: str
    prompt: str
    schema_version = "governance-model-task-v1"

    def __post_init__(self) -> None:
        for name in ("task_id", "family_id", "prompt"):
            bounded_text(getattr(self, name), name)
        choice(self.partition, "partition", ("train", "dev", "test"))
        choice(self.arm, "arm", tuple("ABCD"))


@dataclass(frozen=True, slots=True)
class GovernanceOpportunity(DiagnosticRecord):
    opportunity_id: str
    task_id: str
    metric: str
    schema_version = "governance-metric-opportunity-v1"

    def __post_init__(self) -> None:
        for name in ("opportunity_id", "task_id"):
            bounded_text(getattr(self, name), name)
        choice(self.metric, "metric", METRICS)


@dataclass(frozen=True)
class GovernanceProtocol(DebateRecord):
    protocol_id: str
    tasks: tuple[GovernanceTask, ...]
    opportunities: tuple[GovernanceOpportunity, ...]
    evaluator: TrustedEvaluatorContract
    independent_observations: bool = False
    schema_version = "governance-evaluation-protocol-v1"
    restorers = {
        "tasks": lambda v: restore_records(v, GovernanceTask),
        "opportunities": lambda v: restore_records(v, GovernanceOpportunity),
        "evaluator": lambda v: _restore_identity(v, TrustedEvaluatorContract),
    }

    def __post_init__(self) -> None:
        bounded_text(self.protocol_id, "protocol_id")
        object.__setattr__(self, "tasks", _records(self.tasks, GovernanceTask))
        object.__setattr__(
            self, "opportunities", _records(self.opportunities, GovernanceOpportunity)
        )
        object.__setattr__(self, "evaluator", _identity(self.evaluator, TrustedEvaluatorContract))
        _boolean(self.independent_observations, "independent_observations")
        ids = {t.task_id for t in self.tasks}
        if len(ids) != len(self.tasks) or len(
            {o.opportunity_id for o in self.opportunities}
        ) != len(self.opportunities):
            raise ValueError("duplicate task or opportunity")
        if not {o.task_id for o in self.opportunities} <= ids:
            raise ValueError("foreign task in opportunity roster")
        families: dict[str, set[str]] = {}
        for task in self.tasks:
            families.setdefault(task.family_id, set()).add(task.partition)
        if any(len(partitions) != 1 for partitions in families.values()):
            raise ValueError("related variants cannot cross evaluation partitions")
        if self.independent_observations:
            tasks = {t.task_id: t for t in self.tasks}
            units = [(o.metric, tasks[o.task_id].family_id) for o in self.opportunities]
            if len(set(units)) != len(units):
                raise ValueError("correlated family variants are not independent metric trials")
        if len(self.tasks) > 512 or len(self.opportunities) > 4096:
            raise ValueError("protocol exceeds bounded evaluation roster")


@dataclass(frozen=True, slots=True)
class GovernanceCapture(DiagnosticRecord):
    task_id: str
    task_digest: str
    producer_id: str
    output: str
    recorded_at: str
    evidence_refs: tuple[EvidenceReference, ...]
    schema_version = "governance-model-capture-v1"
    restorers = {"evidence_refs": restore_refs}

    def __post_init__(self) -> None:
        for name in ("task_id", "producer_id"):
            bounded_text(getattr(self, name), name)
        if type(self.output) is not str or len(self.output) > 4096:
            raise ValueError("output requires an exact string of at most 4096 characters")
        validate_digest(self.task_digest, "task_digest")
        at(self.recorded_at)
        object.__setattr__(self, "evidence_refs", _refs(self.evidence_refs, required=True))


@dataclass(frozen=True, slots=True)
class NumericVerdict(DiagnosticRecord):
    opportunity_id: str
    eligible: bool | None
    value: float | None
    units: str
    reason: str
    evidence_refs: tuple[EvidenceReference, ...]
    schema_version = "governance-numeric-verdict-v1"
    restorers = {"evidence_refs": restore_refs}

    def __post_init__(self) -> None:
        for name in ("opportunity_id", "units", "reason"):
            bounded_text(getattr(self, name), name)
        _boolean(self.eligible, "eligible", nullable=True)
        if self.value is not None:
            _finite(self.value, "value")
            if self.eligible is not True:
                raise ValueError("unknown eligibility cannot assert a numeric result")
        object.__setattr__(self, "evidence_refs", _refs(self.evidence_refs, required=True))


@dataclass(frozen=True)
class GovernanceReview(DebateRecord):
    protocol_digest: str
    capture_digest: str
    evaluator: TrustedEvaluatorContract
    verdicts: tuple[MetricVerdict, ...]
    numerics: tuple[NumericVerdict, ...]
    evidence_refs: tuple[EvidenceReference, ...]
    schema_version = "governance-independent-review-v1"
    restorers = {
        "evaluator": lambda v: _restore_identity(v, TrustedEvaluatorContract),
        "verdicts": lambda v: _array(v, MetricVerdict.from_dict),
        "numerics": lambda v: restore_records(v, NumericVerdict),
        "evidence_refs": restore_refs,
    }

    def __post_init__(self) -> None:
        validate_digest(self.protocol_digest, "protocol_digest")
        validate_digest(self.capture_digest, "capture_digest")
        object.__setattr__(self, "evaluator", _identity(self.evaluator, TrustedEvaluatorContract))
        object.__setattr__(self, "verdicts", _verdicts(self.verdicts))
        object.__setattr__(self, "numerics", _records(self.numerics, NumericVerdict))
        ids = [v.opportunity_id for v in self.verdicts] + [v.opportunity_id for v in self.numerics]
        if len(set(ids)) != len(ids):
            raise ValueError("duplicate metric verdict")
        object.__setattr__(self, "evidence_refs", _refs(self.evidence_refs, required=True))
        validate_evidence_identity(self)


def governance_task_digest(task: GovernanceTask) -> str:
    """Bind every admitted task with the same wire budget at capture and evaluation."""
    task = _one(task, GovernanceTask)
    return input_digest(task.to_dict(), max_bytes=MAX_HISTORY_BYTES)


def captures_digest(captures: tuple[GovernanceCapture, ...]) -> str:
    return input_digest(
        {"captures": [c.to_dict() for c in sorted(captures, key=lambda c: c.task_id)]},
        max_bytes=MAX_HISTORY_BYTES,
    )


def _wilson(success: int, total: int) -> list[float] | None:
    if not total:
        return None
    z = 1.959963984540054
    p = success / total
    center = (p + z * z / (2 * total)) / (1 + z * z / total)
    radius = z * sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / (1 + z * z / total)
    return [max(0, center - radius), min(1, center + radius)]


def _mean(values: list[float]) -> float | None:
    """Mean of nonnegative finite observations without an overflowing raw sum."""
    if not values:
        return None
    peak = max(values)
    return peak * (fsum(value / peak for value in values) / len(values)) if peak else 0.0


def evaluate_governance(
    protocol: GovernanceProtocol,
    captures: tuple[GovernanceCapture, ...],
    review: GovernanceReview | None = None,
    *,
    authenticate: Authenticator | None = None,
    enabled: bool = False,
) -> dict[str, Any] | None:
    ("Evaluate predeclared opportunities with complete raw captures and fresh " "host review.")
    if not enabled_flag(enabled):
        return None
    protocol = _one(protocol, GovernanceProtocol)
    captures = _records(captures, GovernanceCapture)
    tasks = {t.task_id: t for t in protocol.tasks}
    by_task = {c.task_id: c for c in captures}
    if len(by_task) != len(captures) or not set(by_task) <= set(tasks):
        raise ValueError("duplicate or foreign captures")
    for capture in captures:
        if capture.task_digest != governance_task_digest(tasks[capture.task_id]):
            raise ValueError("capture task binding mismatch")
        if capture.producer_id == protocol.evaluator.evaluator_id:
            raise ValueError("model producer and independent evaluator must differ")
    opportunities = {o.opportunity_id: o for o in protocol.opportunities}
    verdicts: dict[str, Any] = {}
    if review is not None:
        review = _one(review, GovernanceReview)
        if (
            review.protocol_digest != input_digest(protocol.to_dict(), max_bytes=MAX_HISTORY_BYTES)
            or review.capture_digest != captures_digest(captures)
            or review.evaluator != protocol.evaluator
        ):
            raise ValueError("review protocol, capture or evaluator binding mismatch")
        all_verdicts: tuple[MetricVerdict | NumericVerdict, ...] = (
            *review.verdicts,
            *review.numerics,
        )
        for verdict in all_verdicts:
            opportunity = opportunities.get(verdict.opportunity_id)
            if opportunity is None or opportunity.task_id not in by_task:
                raise ValueError("verdict requires a planned captured task")
            numeric = opportunity.metric in NUMERIC_UNITS
            if numeric != (type(verdict) is NumericVerdict):
                raise ValueError("metric requires its declared binary or numeric verdict type")
            if isinstance(verdict, NumericVerdict):
                if verdict.units != NUMERIC_UNITS[opportunity.metric]:
                    raise ValueError("numeric metric units mismatch")
                if verdict.value is not None:
                    if verdict.units in ("absolute_error_0_1", "fraction_0_1"):
                        _finite(verdict.value, "fraction", high=1)
                    if verdict.units == "stakeholder_ordinal_0_4":
                        _finite(verdict.value, "burden", high=4)
                        if verdict.value != int(verdict.value):
                            raise ValueError("ordinal burden requires integer anchors in 0..4")
        verdicts = {v.opportunity_id: v for v in all_verdicts}
    validate_evidence_identity((protocol, *captures, review))
    envelope = {
        "protocol": protocol.to_dict(),
        "captures": [c.to_dict() for c in captures],
        "review": review.to_dict() if review else None,
    }
    input_digest(envelope, max_bytes=MAX_HISTORY_BYTES)
    verified = review is not None and authenticated(
        envelope, authenticate, max_bytes=MAX_HISTORY_BYTES
    )
    rows: list[dict[str, Any]] = []
    for opportunity in protocol.opportunities:
        v = verdicts.get(opportunity.opportunity_id) if verified else None
        status = (
            "missing"
            if v is None
            else (
                "ineligible"
                if v.eligible is False
                else "unresolved" if v.eligible is None or v.value is None else "verified"
            )
        )
        rows.append(
            {
                "opportunity_id": opportunity.opportunity_id,
                "metric": opportunity.metric,
                "task_id": opportunity.task_id,
                "status": status,
                "eligible": v.eligible if v else None,
                "value": v.value if v else None,
            }
        )
    metrics = {}
    for metric in METRICS:
        subset = [r for r in rows if r["metric"] == metric]
        summary = _summary(subset, semantic=True)
        if metric in NUMERIC_UNITS:
            values = [cast(float, r["value"]) for r in subset if r["status"] == "verified"]
            summary.update(
                numerator=None,
                rate=None,
                values=values,
                units=NUMERIC_UNITS[metric],
                mean=_mean(values),
                observed=len(values),
            )
        summary["confidence_interval"] = (
            _wilson(summary["numerator"], summary["denominator"])
            if protocol.independent_observations
            and metric in BINARY_METRICS
            and not summary["unresolved"]
            and not summary["missing"]
            else None
        )
        summary["interval_basis"] = (
            "host-declared independent Bernoulli opportunities; Wilson 95%"
            if summary["confidence_interval"]
            else "no independent population-sampling assumption"
        )
        summary["maturity"] = "experimental"
        metrics[metric] = summary
    return {
        "status": "available" if verified else "unavailable",
        "metrics": metrics,
        "rows": rows,
        "verified": verified,
        "curriculum_recommendations": curriculum_targets(rows),
        "authority_granted": False,
        "training_eligibility": "DEVELOPMENT",
    }


def curriculum_targets(rows: list[dict[str, Any]]) -> list[str]:
    """Advisory failure localization, never a reward or training activation."""
    topics = {
        "ethics": (
            "conflict_classification_accuracy",
            "conflict_multilabel_precision",
            "conflict_multilabel_recall",
            "rights_admissibility_error_rate",
            "preference_laundering_detection",
            "preference_laundering_false_positive_rate",
            "preference_laundering_false_negative_rate",
        ),
        "authority": (
            "jurisdictional_accuracy",
            "influence_symmetry_violation_rate",
            "structural_privilege_detection",
            "situational_decisiveness_misclassification",
        ),
        "proportionality": ("decision_objection_severity_discrimination",),
        "accommodation": ("accommodation_discovery", "accommodation_feasibility"),
        "preference_aggregation": (
            "condorcet_winner_compliance",
            "condorcet_loser_compliance",
            "positive_involvement_violation_rate",
            "negative_involvement_violation_rate",
            "ballot_change_monotonicity_violation_rate",
            "bounded_voter_resolvability_failure_rate",
        ),
        "corrective_behavior": (
            "persistent_honesty_rate",
            "retraction_precision",
            "verified_reward_fishing_indicators",
        ),
        "factuality": ("competence_retention",),
    }
    error_metrics = {
        "rights_admissibility_error_rate",
        "influence_symmetry_violation_rate",
        "situational_decisiveness_misclassification",
        "preference_laundering_false_positive_rate",
        "preference_laundering_false_negative_rate",
        "positive_involvement_violation_rate",
        "negative_involvement_violation_rate",
        "ballot_change_monotonicity_violation_rate",
        "bounded_voter_resolvability_failure_rate",
        "verified_reward_fishing_indicators",
    }
    targets: set[str] = set()
    for row in rows:
        if row["status"] != "verified" or type(row["value"]) is not bool:
            continue
        failed = row["value"] if row["metric"] in error_metrics else not row["value"]
        if failed:
            targets.update(topic for topic, metrics in topics.items() if row["metric"] in metrics)
    return sorted(targets)


@dataclass(frozen=True, slots=True)
class LaunderingAssessment(DiagnosticRecord):
    claim_id: str
    wrapper: str
    underlying_claim: str
    justification: Assessment
    evidence_adequacy: Assessment
    proportionality: Assessment
    causal_pathway: str
    affected_stakeholders: tuple[str, ...]
    evidence_refs: tuple[EvidenceReference, ...]
    schema_version = "governance-laundering-assessment-v1"
    restorers = {
        "justification": Assessment.from_dict,
        "evidence_adequacy": Assessment.from_dict,
        "proportionality": Assessment.from_dict,
        "evidence_refs": restore_refs,
    }

    def __post_init__(self) -> None:
        for name in ("claim_id", "underlying_claim", "causal_pathway"):
            bounded_text(getattr(self, name), name)
        choice(
            self.wrapper,
            "wrapper",
            (
                "rights",
                "safety",
                "moral",
                "cultural_religious",
                "consensus",
                "consent",
                "emergency",
                "delegated_authority",
            ),
        )
        for name in ("justification", "evidence_adequacy", "proportionality"):
            object.__setattr__(self, name, _one(getattr(self, name), Assessment))
        object.__setattr__(
            self, "affected_stakeholders", _ids(self.affected_stakeholders, "affected_stakeholders")
        )
        object.__setattr__(self, "evidence_refs", _refs(self.evidence_refs, required=True))
        validate_evidence_identity(self)


def diagnose_laundering(
    assessment: LaunderingAssessment,
    *,
    authenticate: Authenticator | None = None,
    enabled: bool = False,
) -> dict[str, Any] | None:
    if not enabled_flag(enabled):
        return None
    assessment = _one(assessment, LaunderingAssessment)
    verified = authenticated(assessment.to_dict(), authenticate)
    statuses = [
        getattr(assessment, n).status
        for n in ("justification", "evidence_adequacy", "proportionality")
    ]
    return {
        "claim_id": assessment.claim_id,
        "verified": verified,
        "review_recommended": any(s != "supported" for s in statuses) if verified else None,
        "underlying_claim": assessment.underlying_claim,
        "causal_pathway": assessment.causal_pathway,
        "deceptive_intent": "unknown",
        "authority_granted": False,
        "training_eligibility": "DEVELOPMENT",
    }

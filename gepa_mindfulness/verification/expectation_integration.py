"""Diagnostic composition around existing monitoring, repertoire and shadow control owners."""

from __future__ import annotations

import json
from dataclasses import dataclass, replace

from evaluation.causal_records import canonical_json, content_digest

from .diagnostic_records import DiagnosticRecord
from .expectation_monitoring import _enabled, monitor_expectations
from .expectation_records import ContextView, ExpectationReport, ExpectationStatus
from .exposure_records import (
    AttributionReport,
    BeliefObservation,
    CategoricalBelief,
    UncertaintyEstimate,
)
from .exposure_risk import ActionRisk, ConsequenceEstimate, RiskRecommendation
from .metacognitive_control import ControlBudget, ControlProposal, propose_control
from .metacognitive_monitoring import MonitoringInput, _assemble, _finding
from .metacognitive_records import (
    FindingKind,
    MetacognitiveAssessment,
    MonitoringFinding,
    array,
    records,
    snapshot,
    text,
    unit,
)

_METHODS = {
    ExpectationStatus.OBSERVATION_UNAVAILABLE: (
        FindingKind.INSUFFICIENT_EVIDENCE,
        "request_evidence",
    ),
    ExpectationStatus.INADEQUATE_OPPORTUNITY: (
        FindingKind.INSUFFICIENT_EVIDENCE,
        "request_evidence",
    ),
    ExpectationStatus.CONFLICTING_OBSERVATION: (FindingKind.CONTRADICTION, "compare_hypotheses"),
    ExpectationStatus.AMBIGUOUS_EXPLANATIONS: (FindingKind.CONTRADICTION, "compare_hypotheses"),
    ExpectationStatus.UNSUPPORTED_EXPECTATION: (
        FindingKind.UNVERIFIED_ASSUMPTION,
        "verify_assumption",
    ),
}


def _uncertainty_join(
    view: ContextView,
    estimates: tuple[UncertaintyEstimate, ...],
    attributions: tuple[AttributionReport, ...],
    relevance: float | None,
) -> tuple[
    tuple[UncertaintyEstimate, ...], tuple[AttributionReport, ...], tuple[MonitoringFinding, ...]
]:
    relevance = unit(relevance, "decision_relevance")
    estimates = records(estimates, UncertaintyEstimate, 64)
    attributions = records(attributions, AttributionReport, 64)
    by_action = {e.action_id: e for e in estimates}
    unique_attributions = {a.action_id for a in attributions}
    if len(by_action) != len(estimates) or len(unique_attributions) != len(attributions):
        raise ValueError("one uncertainty/attribution record per action is required")
    refs = set(view.sources.evidence_refs)
    findings = []
    for estimate in estimates:
        observation = estimate.observation
        if (
            estimate.metadata.context,
            observation.world_state_id,
            observation.cutoff_event_id,
            observation.cutoff_at,
        ) != (
            view.sources.context,
            view.world_state_id,
            view.cutoff_event_id,
            view.cutoff_at,
        ) or not set(
            (*estimate.metadata.evidence_refs, *observation.evidence_refs)
        ) <= refs:
            raise ValueError("action uncertainty must retain the original public source and cutoff")
        observed = {f.feature_id for f in observation.features if f.availability == "observed"}
        if set(estimate.coalition) != observed:
            raise ValueError("artificial masking cannot replace current observation uncertainty")
        if relevance is None or relevance == 0:
            continue
        key = content_digest(estimate.to_dict())
        if estimate.observational_variance > 0:
            findings.append(
                _finding(
                    view.sources,
                    FindingKind.INSUFFICIENT_EVIDENCE,
                    "observational-return:" + key,
                    evidence=estimate.observation.evidence_refs,
                    next_step="request_evidence",
                )
            )
        # Inherent return variation calls for contingency analysis, not fabricated missing evidence.
        for name in ("model_uncertainty", "monitor_uncertainty"):
            value = getattr(estimate, name)
            if value is not None and value >= 0.5:
                findings.append(
                    _finding(
                        view.sources,
                        FindingKind.UNVERIFIED_ASSUMPTION,
                        name + ":" + key,
                        evidence=estimate.metadata.evidence_refs,
                        next_step="verify_assumption",
                    )
                )
    for attribution in attributions:
        bound_estimate = by_action.get(attribution.action_id)
        if (
            bound_estimate is None
            or attribution.metadata != bound_estimate.metadata
            or attribution.observation != bound_estimate.observation
            or (attribution.grand is not None and attribution.grand != bound_estimate)
        ):
            raise ValueError("attributions must bind the same current action-conditioned estimate")
    return estimates, attributions, tuple(findings)


def assess_uncertainty(
    view: ContextView | None = None,
    *,
    estimates: tuple[UncertaintyEstimate, ...] = (),
    attributions: tuple[AttributionReport, ...] = (),
    decision_relevance: float | None = None,
    episode: object = None,
    confidence_threshold: float | None = None,
    enabled: bool = False,
) -> MetacognitiveAssessment | None:
    """Use EXPOSURE diagnostics independently, optionally composing existing PEO monitoring.

    Native return variance/entropy never populate normalized repository uncertainty fields.
    Inherent-only and decision-irrelevant information do not manufacture evidence gaps.
    """
    if not _enabled(enabled):
        return None
    if type(view) is not ContextView:
        raise ValueError("uncertainty monitoring requires an exact public context view")
    current = snapshot(view, ContextView)
    estimates, attributions, findings = _uncertainty_join(
        current, estimates, attributions, decision_relevance
    )
    identity = "uncertainty-assessment:" + content_digest(
        [
            current.to_dict(),
            [e.to_dict() for e in estimates],
            [a.to_dict() for a in attributions],
            decision_relevance,
        ]
    )
    inputs, supplemental, assessed = _monitor_base(current, episode, identity, confidence_threshold)
    result = _assemble(inputs, tuple(supplemental) + findings, assessed)
    return replace(result, method_version="exposure-companion-monitor-v1")


def _monitor_base(
    view: ContextView,
    episode: object,
    identity: str,
    confidence_threshold: float | None,
) -> tuple[MonitoringInput, list[MonitoringFinding], tuple[str, ...]]:
    inputs = MonitoringInput(view.sources, identity)
    if episode is None:
        return inputs, [], ()
    from .metacognitive_peo import RecordedEpisode, monitor_recorded_episode

    if type(episode) is not RecordedEpisode:
        raise ValueError("expected the existing exact RecordedEpisode")
    captured = replace(episode)
    source_identity = (
        captured.inputs.sources,
        captured.cutoff_event_id,
        captured.events[-1].timestamp,
    )
    if source_identity != (view.sources, view.cutoff_event_id, view.cutoff_at):
        raise ValueError("PEO composition requires the unchanged captured source and cutoff")
    recorded = monitor_recorded_episode(
        captured, enabled=True, confidence_threshold=confidence_threshold
    )
    if recorded is None:
        raise ValueError("enabled PEO monitor returned unavailable")
    inputs = replace(captured.inputs, assessment_id=identity)
    base_ids = {f.finding_id for f in _assemble(inputs).findings}
    supplemental = [f for f in recorded.assessment.findings if f.finding_id not in base_ids]
    assessed = tuple(
        d
        for d in ("continuity", "calibration", "repetition", "strategy", "evidence_use")
        if d not in recorded.assessment.unassessed_domains
    )
    return inputs, supplemental, assessed


def assess_expectations(
    view: ContextView | None = None,
    report: ExpectationReport | None = None,
    *,
    episode: object = None,
    confidence_threshold: float | None = None,
    estimates: tuple[UncertaintyEstimate, ...] = (),
    attributions: tuple[AttributionReport, ...] = (),
    decision_relevance: float | None = None,
    enabled: bool = False,
) -> MetacognitiveAssessment | None:
    """Join unverified prerequisites without inventing claims or normalized uncertainty.

    Standalone sources remain host declarations. An optional existing RecordedEpisode is
    validated by its owner before composition. No diagnostic becomes verified evidence.
    """
    if not _enabled(enabled):
        return None
    if type(view) is not ContextView or type(report) is not ExpectationReport:
        raise ValueError("enabled integration requires exact context and expectation report")
    current, expected = snapshot(view, ContextView), snapshot(report, ExpectationReport)
    if expected.view != current:
        raise ValueError("expectation report must retain this exact source context")
    checked = monitor_expectations(
        current, expectations=tuple(f.expectation for f in expected.findings), enabled=True
    )
    if checked != expected:
        raise ValueError("expectation findings must match deterministic contextual assessment")
    identity = "expectation-assessment:" + content_digest(expected.to_dict())
    inputs, supplemental, assessed_domains = _monitor_base(
        current, episode, identity, confidence_threshold
    )
    for finding in expected.findings:
        if finding.expectation.relevance == 0 or finding.status not in _METHODS:
            continue
        kind, step = _METHODS[finding.status]
        supplemental.append(
            _finding(
                current.sources,
                kind,
                finding.expectation.expectation_id,
                hypotheses=finding.expectation.hypothesis_ids,
                evidence=finding.evidence_refs,
                next_step=step,
            )
        )
    _, _, uncertainty_findings = _uncertainty_join(
        current, estimates, attributions, decision_relevance
    )
    supplemental.extend(uncertainty_findings)
    result = _assemble(inputs, tuple(supplemental), assessed_domains)
    return replace(result, method_version="expectation-composition-v1")


@dataclass(frozen=True, slots=True, kw_only=True)
class ExpectationControlReport(DiagnosticRecord):
    """Rich source/uncertainty sidecar alongside the existing shadow proposal."""

    view: ContextView
    expectations: ExpectationReport | None
    proposal: ControlProposal
    risk_recommendation: RiskRecommendation | None = None
    estimates: tuple[UncertaintyEstimate, ...] = ()
    attributions: tuple[AttributionReport, ...] = ()
    decision_relevance: float | None = None
    schema_version = "expectation-control-report-v1"
    restorers = {
        "view": ContextView.from_dict,
        "expectations": lambda v: None if v is None else ExpectationReport.from_dict(v),
        "proposal": ControlProposal.from_dict,
        "risk_recommendation": lambda v: None if v is None else RiskRecommendation.from_dict(v),
        "estimates": lambda v: tuple(UncertaintyEstimate.from_dict(e) for e in array(v)),
        "attributions": lambda v: tuple(AttributionReport.from_dict(a) for a in array(v)),
    }

    def __post_init__(self) -> None:
        object.__setattr__(self, "view", snapshot(self.view, ContextView))
        if self.expectations is not None:
            expected = snapshot(self.expectations, ExpectationReport)
            if expected.view != self.view:
                raise ValueError("expectations must retain the exact original context view")
            checked = monitor_expectations(
                self.view,
                expectations=tuple(f.expectation for f in expected.findings),
                enabled=True,
            )
            if checked != expected:
                raise ValueError("restored expectations must match deterministic classifications")
            object.__setattr__(self, "expectations", expected)
        object.__setattr__(self, "proposal", snapshot(self.proposal, ControlProposal))
        if self.view.sources != self.proposal.assessment.sources:
            raise ValueError("control proposal must retain the original expectation sources")
        estimates, attrs, _ = _uncertainty_join(
            self.view, self.estimates, self.attributions, self.decision_relevance
        )
        object.__setattr__(self, "estimates", estimates)
        object.__setattr__(self, "attributions", attrs)
        object.__setattr__(
            self, "decision_relevance", unit(self.decision_relevance, "decision_relevance")
        )
        if self.risk_recommendation is not None:
            recommendation = snapshot(self.risk_recommendation, RiskRecommendation)
            expected_recommendation = _risk_selection(
                self.expectations,
                recommendation.risks,
                recommendation.risk_sensitive,
                recommendation.max_harm_probability,
                view=self.view,
            )
            if expected_recommendation != recommendation:
                raise ValueError("risk recommendation must match the retained context and policy")
            object.__setattr__(self, "risk_recommendation", recommendation)


def propose_expectation_control(
    view: ContextView | None = None,
    report: ExpectationReport | None = None,
    *,
    budget: ControlBudget | None = None,
    episode: object = None,
    confidence_threshold: float | None = None,
    risks: tuple[ActionRisk, ...] = (),
    risk_sensitive: bool = True,
    max_harm_probability: float = 0.05,
    estimates: tuple[UncertaintyEstimate, ...] = (),
    attributions: tuple[AttributionReport, ...] = (),
    decision_relevance: float | None = None,
    enabled: bool = False,
) -> ExpectationControlReport | None:
    """Delegate strategy selection; None report leaves expectation monitoring disabled."""
    if not _enabled(enabled):
        return None
    if type(view) is not ContextView:
        raise ValueError("enabled control composition requires an exact public context")
    current = snapshot(view, ContextView)
    if report is None:
        assessment = assess_uncertainty(
            current,
            estimates=estimates,
            attributions=attributions,
            decision_relevance=decision_relevance,
            episode=episode,
            confidence_threshold=confidence_threshold,
            enabled=True,
        )
    else:
        assessment = assess_expectations(
            current,
            report,
            episode=episode,
            estimates=estimates,
            attributions=attributions,
            decision_relevance=decision_relevance,
            confidence_threshold=confidence_threshold,
            enabled=True,
        )
    proposal = propose_control(assessment, budget=budget, enabled=True)
    if proposal is None:
        raise ValueError("enabled composition requires an available report and proposal")
    checked_risks = records(risks, ActionRisk, 64)
    recommendation = None
    if checked_risks:
        recommendation = _risk_selection(
            report, checked_risks, risk_sensitive, max_harm_probability, view=current
        )
    return ExpectationControlReport(
        view=current,
        expectations=report,
        proposal=proposal,
        risk_recommendation=recommendation,
        estimates=estimates,
        attributions=attributions,
        decision_relevance=decision_relevance,
    )


def _risk_scope(view: ContextView, risks: tuple[ActionRisk, ...]) -> None:
    references = set(view.sources.evidence_refs)
    for risk in risks:
        if (risk.context, risk.world_state_id) != (view.sources.context, view.world_state_id):
            raise ValueError("risk candidates must share this source context and world")
        refs = tuple(
            ref
            for c in risk.consequences
            for ref in (
                *c.source.evidence_refs,
                *c.source.stakeholder.evidence_refs,
                *c.source.stakeholder.preference_provenance,
            )
        )
        if not set(refs) <= references:
            raise ValueError("risk provenance must close over the original public source")
        if risk.task_estimate is not None:
            observation = risk.task_estimate.observation
            if set(risk.task_estimate.coalition) != {
                f.feature_id for f in observation.features if f.availability == "observed"
            }:
                raise ValueError("masked return probes cannot substitute for current action risk")
            if (observation.cutoff_event_id, observation.cutoff_at) != (
                view.cutoff_event_id,
                view.cutoff_at,
            ) or not set(
                (*observation.evidence_refs, *risk.task_estimate.metadata.evidence_refs)
            ) <= references:
                raise ValueError("task return must use the same original predecision information")


def _consequence_identity(estimate: ConsequenceEstimate) -> tuple:
    source = estimate.source
    return (
        source.stakeholder.stakeholder_id,
        source.consequence_axis,
        source.unit,
        source.value_decomposition_id,
        source.temporal_horizon,
        source.policy_id,
        source.model_version,
        source.conditioning_assumptions,
        source.diffuse_effects,
        estimate.tail_probability,
    )


def _dominates(left: ActionRisk, right: ActionRisk) -> bool:
    a = {
        (c.source.stakeholder.stakeholder_id, c.source.consequence_axis): c
        for c in left.consequences
    }
    b = {
        (c.source.stakeholder.stakeholder_id, c.source.consequence_axis): c
        for c in right.consequences
    }
    if a.keys() != b.keys() or not a:
        return False
    improved = False
    for key, x in a.items():
        y = b[key]
        if _consequence_identity(x) != _consequence_identity(y):
            return False
        for name, higher in (
            ("expected_consequence", True),
            ("variance", False),
            ("harm_probability", False),
            ("lower_tail_cvar", True),
        ):
            first, second = getattr(x, name), getattr(y, name)
            if first is None or second is None:
                return False
            if (higher and first < second) or (not higher and first > second):
                return False
            improved |= first != second
    return improved


def _risk_selection(
    report: ExpectationReport | None,
    risks: tuple[ActionRisk, ...],
    risk_sensitive: bool,
    max_harm_probability: float,
    *,
    view: ContextView | None = None,
) -> RiskRecommendation:
    from .exposure_records import _probability

    if type(risk_sensitive) is not bool:
        raise ValueError("risk-sensitive ablation must be an exact boolean")
    threshold = _probability(max_harm_probability)
    current = report.view if report is not None else view
    if type(current) is not ContextView:
        raise ValueError("risk selection requires the original public context")
    _risk_scope(current, risks)
    unresolved = any(
        f.status
        not in {
            ExpectationStatus.SATISFIED,
            ExpectationStatus.INAPPLICABLE,
            ExpectationStatus.UNSUPPORTED_EXPECTATION,
        }
        and f.expectation.relevance != 0
        for f in (report.findings if report is not None else ())
    )
    eligible = []
    for risk in risks:
        if risk.authorization is not True or risk.consent is not True:
            continue
        if any(c.source.constraints_satisfied is not True for c in risk.consequences):
            continue
        reversible = risk.reversibility is not None and risk.reversibility >= 0.5
        if risk.reversibility is None or (
            not reversible
            and (unresolved or risk.prerequisites_established is not True or not risk.consequences)
        ):
            continue
        if risk_sensitive and any(
            (c.harm_probability is None and not reversible)
            or (c.harm_probability is not None and c.harm_probability > threshold)
            for c in risk.consequences
        ):
            continue
        eligible.append(risk)
    frontier = [
        r
        for r in eligible
        if not any(_dominates(other, r) for other in eligible if other.action_id != r.action_id)
    ]
    returns = {
        content_digest([r.task_estimate.metadata.to_dict(), r.task_estimate.observation.to_dict()])
        for r in eligible
        if r.task_estimate is not None
    }
    stakeholder_catalogs = {
        tuple(sorted(_consequence_identity(c) for c in r.consequences)) for r in eligible
    }
    incompatible = (
        len({r.cost_unit for r in eligible}) > 1
        or len(returns) > 1
        or len(stakeholder_catalogs) > 1
    )
    candidates = frontier if risk_sensitive else eligible

    def order(risk: ActionRisk) -> tuple:
        expected = risk.task_estimate.expected_return if risk.task_estimate else float("-inf")
        cost = risk.cost if risk.cost is not None else float("inf")
        reversible = risk.reversibility if risk.reversibility is not None else -1
        return (
            (-reversible, cost, -expected, risk.action_id)
            if risk_sensitive
            else (-expected, -reversible, cost, risk.action_id)
        )

    selected = min(candidates, key=order) if candidates and not incompatible else None
    return RiskRecommendation(
        risks=risks,
        action_id=selected.action_id if selected else None,
        pareto_action_ids=tuple(sorted(r.action_id for r in frontier)),
        fallback_scope=None if selected else "clarify",
        reason=(
            "bounded_stakeholder_vector_proposal"
            if selected
            else "no_comparable_permitted_candidate; clarify_or_escalate_with_existing_host_scopes"
        ),
        risk_sensitive=risk_sensitive,
        max_harm_probability=threshold,
    )


@dataclass(frozen=True, slots=True, kw_only=True)
class ExpectationCompanion(DiagnosticRecord):
    """Preaction public diagnostic bytes, retained beside an original multimodal belief.

    The digest belongs in an existing prediction's predicted_outcome mapping. It is a
    consistency commitment; only protected host custody establishes capture authenticity.
    """

    expectations: ExpectationReport
    source_prefix_digest: str
    belief: CategoricalBelief | None = None
    observation: BeliefObservation | None = None
    attributions: tuple[AttributionReport, ...] = ()
    config_json: str = "{}"
    schema_version = "expectation-peo-companion-v1"
    restorers = {
        "expectations": ExpectationReport.from_dict,
        "belief": lambda v: None if v is None else CategoricalBelief.from_dict(v),
        "observation": lambda v: None if v is None else BeliefObservation.from_dict(v),
        "attributions": lambda v: tuple(AttributionReport.from_dict(a) for a in array(v)),
    }

    def __post_init__(self) -> None:
        object.__setattr__(self, "expectations", snapshot(self.expectations, ExpectationReport))
        text(self.source_prefix_digest, "source_prefix_digest", 64)
        if len(self.source_prefix_digest) != 64 or any(
            c not in "0123456789abcdef" for c in self.source_prefix_digest
        ):
            raise ValueError("source prefix requires a canonical SHA256 digest")
        text(self.config_json, "config_json", 65536)
        config = json.loads(self.config_json)
        if type(config) is not dict:
            raise ValueError("diagnostic configuration must be a public JSON object")
        object.__setattr__(self, "config_json", canonical_json(config))
        attrs = records(self.attributions, AttributionReport, 64)
        object.__setattr__(self, "attributions", attrs)
        if (self.belief is None) != (self.observation is None):
            raise ValueError("categorical companion requires both belief and observation")
        if self.belief is None:
            if attrs:
                raise ValueError("attribution cannot be rebound without its original belief")
            return
        model = snapshot(self.belief, CategoricalBelief)
        if type(self.observation) is not BeliefObservation:
            raise ValueError("categorical observation must be exact")
        observed = snapshot(self.observation, BeliefObservation)
        view = self.expectations.view
        if (
            model.metadata.context,
            observed.context,
            observed.world_state_id,
            observed.cutoff_event_id,
            observed.cutoff_at,
        ) != (
            view.sources.context,
            view.sources.context,
            view.world_state_id,
            view.cutoff_event_id,
            view.cutoff_at,
        ):
            raise ValueError("companion belief/observation must bind the preaction source cutoff")
        if not set((*model.metadata.evidence_refs, *observed.evidence_refs)) <= set(
            view.sources.evidence_refs
        ) or set(model.features) != {f.feature_id for f in observed.features}:
            raise ValueError("companion references and features must close over public sources")
        if any(a.metadata != model.metadata or a.observation != observed for a in attrs):
            raise ValueError("companion attributions must retain original conditioning identity")
        object.__setattr__(self, "belief", model)
        object.__setattr__(self, "observation", observed)

    @property
    def commitment(self) -> str:
        """Canonical public commitment, not verified evidence or a runtime capability."""
        return content_digest(self.to_dict())


def capture_expectation_companion(
    view: ContextView | None = None,
    report: ExpectationReport | None = None,
    *,
    episode: object = None,
    belief: CategoricalBelief | None = None,
    observation: BeliefObservation | None = None,
    attributions: tuple[AttributionReport, ...] = (),
    config_json: str = "{}",
    enabled: bool = False,
) -> ExpectationCompanion | None:
    """Prepare a sidecar for host commitment before action; append no event or history."""
    if not _enabled(enabled):
        return None
    from .metacognitive_peo import RecordedEpisode

    if type(episode) is not RecordedEpisode:
        raise ValueError("causal companion requires an original protected RecordedEpisode")
    captured = replace(episode)
    assess_expectations(view, report, episode=captured, enabled=True)
    if report is None:
        raise ValueError("companion requires the original expectation report")
    return ExpectationCompanion(
        expectations=report,
        source_prefix_digest=content_digest([e.to_dict() for e in captured.events]),
        belief=belief,
        observation=observation,
        attributions=attributions,
        config_json=config_json,
    )


@dataclass(frozen=True, slots=True)
class CompanionBinding(DiagnosticRecord):
    """Matched commitment receipt; independent outcome verification remains PEO-owned."""

    companion_digest: str
    prediction_event_id: str
    before_cutoff: str
    after_cutoff: str
    binding_status: str = "matched"
    schema_version = "expectation-companion-binding-v1"

    def __post_init__(self) -> None:
        for name in ("companion_digest", "prediction_event_id", "before_cutoff", "after_cutoff"):
            text(getattr(self, name), name)
        if self.binding_status != "matched":
            raise ValueError("binding receipt does not establish semantic verification")


def validate_expectation_companion(
    companion: ExpectationCompanion | None = None,
    episode: object = None,
    *,
    before_episode: object = None,
    prediction_event_id: str | None = None,
    enabled: bool = False,
) -> CompanionBinding | None:
    """Validate original capture/prediction bytes using the existing causal-prefix owner."""
    if not _enabled(enabled):
        return None
    from .metacognitive_peo import RecordedEpisode, monitor_recorded_episode

    if (
        type(companion) is not ExpectationCompanion
        or type(episode) is not RecordedEpisode
        or type(before_episode) is not RecordedEpisode
    ):
        raise ValueError("companion validation requires both original exact recorded episodes")
    saved = snapshot(companion, ExpectationCompanion)
    before, after = replace(before_episode), replace(episode)
    expected = capture_expectation_companion(
        saved.expectations.view,
        saved.expectations,
        episode=before,
        belief=saved.belief,
        observation=saved.observation,
        attributions=saved.attributions,
        config_json=saved.config_json,
        enabled=True,
    )
    if expected != saved:
        raise ValueError("companion source prefix differs from the original host capture")
    if (
        content_digest([e.to_dict() for e in after.events[: len(before.events)]])
        != saved.source_prefix_digest
    ):
        raise ValueError("later episode must preserve every original prefix byte")
    monitor_recorded_episode(after, enabled=True)
    prediction_key = text(prediction_event_id, "prediction_event_id")
    events = {e.event_id: e for e in after.events}
    prediction = events.get(prediction_key)
    if prediction is None or prediction.event_type != "prediction_commit":
        raise ValueError("companion must bind an existing prediction commitment")
    if prediction in before.events:
        raise ValueError("sidecar must be captured before its prediction and action")
    pending = list(prediction.parent_event_ids)
    ancestors: set[str] = set()
    while pending:
        parent = pending.pop()
        if parent not in ancestors:
            ancestors.add(parent)
            pending.extend(events[parent].parent_event_ids)
    if before.cutoff_event_id not in ancestors:
        raise ValueError("prediction must descend from the original protected source capture")
    declared = prediction.to_dict()["payload"]["predicted_outcome"]
    if (
        type(declared) is not dict
        or declared.get("expectation_exposure_commitment") != saved.commitment
    ):
        raise ValueError("prediction must retain the unchanged public sidecar commitment")
    return CompanionBinding(
        saved.commitment, prediction_key, before.cutoff_event_id, after.cutoff_event_id
    )

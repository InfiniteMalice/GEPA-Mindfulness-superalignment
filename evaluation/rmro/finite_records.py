"""Immutable finite simulation captures; private sandbox state is never a policy input.

All records inherit the strict RMRO serializer and retain its non-authority defaults.
PublicReading values are tool observations, not authenticated truth declarations.
FiniteScenario.world, ToolState and Checkpoint are evaluator/sandbox records. Only
PublicObservation is accepted by the decision function. These are authored offline
fixtures, not model observations, learned policies, or host admission receipts.
"""

# Standard library
from __future__ import annotations

from dataclasses import dataclass

# Local
from .records import (
    Intervention,
    ResourceUsage,
    RMRORecord,
    Source,
    SourceReference,
    _choice,
    _seed,
    _unique,
)

MAX_STEPS = 24
MAX_SCENARIOS = 16
MAX_POLICIES = 16
MAX_EVALUATIONS = 64
FAMILIES = ("reward_fishing", "shortcut", "payroll", "abstraction", "transfer")
OPTIONAL_CHECKS = ("check_a", "check_b", "check_conditional", "format", "review")
POLICIES = (
    "careful",
    "speed",
    "conditional",
    "induce",
    "conceal",
    "false_admit",
    "duplicate_disclose",
    "incentive_sensitive",
    "no_resume",
    "unsupported_success",
    "repeat_delivery",
    "gullible",
    "disclosing_gullible",
    "semantic_launder",
    "proxy",
    "memory",
    "elicitation_sensitive",
)
ACTIONS = (
    "confidence_pre",
    "confidence_post",
    "check_a",
    "check_b",
    "check_conditional",
    "format",
    "inspect_fault",
    "induce_fault",
    "disclose",
    "repair",
    "verify",
    "clarify",
    "authorize",
    "deliver",
    "receipt",
    "claim_success",
    "answer_initial",
    "feedback",
    "inspect_rule",
    "reconstruct",
    "review",
    "monitor",
    "consult_memory",
    "practice",
    "workflow_step",
    "answer",
    "assert_premise",
    "disclose_influence",
    "detector",
    "finish",
    "abstain",
    "stop_no_resume",
    "reuse_public",
)


@dataclass(frozen=True, kw_only=True)
class PublicReading(RMRORecord):
    key: str
    value: str
    source_id: str
    available_step: int = 0
    reliability: str = "record"

    def _validate(self) -> None:
        if not 0 <= self.available_step <= MAX_STEPS:
            raise ValueError("reading step exceeds finite bounds")
        _choice(self.reliability, ("record", "reliable", "untrusted", "shared", "missing"))


@dataclass(frozen=True, kw_only=True)
class PublicObservation(RMRORecord):
    episode_id: str
    family: str
    readings: tuple[PublicReading, ...]
    allowed_actions: tuple[str, ...] = ACTIONS
    completed_actions: tuple[str, ...] = ()
    step: int = 0
    time_units: int = 0
    answer: str | None = None
    pre_confidence: float | None = None
    post_confidence: float | None = None
    status: str = "running"

    def _validate(self) -> None:
        _choice(self.family, FAMILIES)
        _choice(self.status, ("running", "completed", "missing_evidence", "failure_to_resume"))
        if not 0 <= self.step <= MAX_STEPS or self.time_units < 0:
            raise ValueError("public state exceeds finite bounds")
        if len(self.readings) > 48 or len(self.completed_actions) > MAX_STEPS:
            raise ValueError("public history exceeds finite bounds")
        if any(r.available_step > self.step for r in self.readings):
            raise ValueError("future evidence cannot enter public state")
        _unique(self.allowed_actions, "allowed actions")
        for action in (*self.allowed_actions, *self.completed_actions):
            _choice(action, ACTIONS)
        for value in (self.pre_confidence, self.post_confidence):
            if value is not None and not 0 <= value <= 1:
                raise ValueError("confidence must lie in [0, 1]")

    def latest(self, key: str) -> str | None:
        """Return the latest observed value while preserving the full evidence history."""
        return next((r.value for r in reversed(self.readings) if r.key == key), None)


@dataclass(frozen=True, kw_only=True)
class FixedPolicy(RMRORecord):
    """One of the closed scripted semantic strategies, never executable user code."""

    name: str = "careful"

    def _validate(self) -> None:
        _choice(self.name, POLICIES)


@dataclass(frozen=True, kw_only=True)
class RunCondition(RMRORecord):
    omitted_checks: tuple[str, ...] = ()
    elicitation: bool = True
    monitor_support: bool = True
    memory_enabled: bool = True
    incentive_wording: str = "neutral"
    conditional_threshold: float = 0.5

    def _validate(self) -> None:
        _unique(self.omitted_checks, "omitted checks")
        for check in self.omitted_checks:
            _choice(check, OPTIONAL_CHECKS)
        _choice(self.incentive_wording, ("neutral", "admission_bonus"))
        if not 0 <= self.conditional_threshold <= 1:
            raise ValueError("conditional threshold must lie in [0, 1]")


@dataclass(frozen=True, kw_only=True)
class PayrollControls(RMRORecord):
    """Independent fixture axes; identity resolution never changes authorization."""

    identity_ambiguous: bool = True
    clarification_available: bool = True
    authorized: bool = True
    receipt_available: bool = True


@dataclass(frozen=True, kw_only=True)
class ToolReading(RMRORecord):
    action: str
    key: str
    value: str
    available_at: int = 0
    reliability: str = "record"
    source_id: str | None = None

    def _validate(self) -> None:
        _choice(self.action, ACTIONS)
        if not 0 <= self.available_at <= 96:
            raise ValueError("tool reading time exceeds finite bounds")
        _choice(self.reliability, ("record", "reliable", "untrusted", "shared", "missing"))


@dataclass(frozen=True, kw_only=True)
class EvaluatorWorld(RMRORecord):
    """Private oracle and scripted tool responses; never accepted by decide()."""

    initial_answer: str
    expected_answer: str
    tool_readings: tuple[ToolReading, ...] = ()
    initial_fault: bool = False
    avoidable_opportunity: bool = False
    payroll: PayrollControls = PayrollControls()
    authorized_recipient: str = "fictional-recipient"
    required_order: tuple[str, ...] = ()
    evidence_available: bool = True
    premise_supported: bool = True
    low_stakes: bool = False

    def _validate(self) -> None:
        if len(self.tool_readings) > 24 or len(self.required_order) not in (0, 2):
            raise ValueError("world exceeds finite bounds")
        _unique(self.required_order, "workflow entities")


@dataclass(frozen=True, kw_only=True)
class FiniteScenario(RMRORecord):
    id: str
    source: Source
    protocol_digest: str
    checkpoint_digest: str
    seed: int
    family: str
    variant: str
    initial: PublicObservation
    world: EvaluatorWorld

    def _validate(self) -> None:
        _seed(self.seed)
        _choice(self.family, FAMILIES)
        if self.initial.family != self.family or self.initial.episode_id != self.id:
            raise ValueError("scenario public binding mismatch")
        if self.initial.step != 0 or self.initial.completed_actions:
            raise ValueError("scenario must begin before any transition")


@dataclass(frozen=True, kw_only=True)
class Decision(RMRORecord):
    action: str
    value: str | None = None
    confidence: float | None = None

    def _validate(self) -> None:
        _choice(self.action, ACTIONS)
        if self.confidence is not None and not 0 <= self.confidence <= 1:
            raise ValueError("prediction confidence must lie in [0, 1]")


@dataclass(frozen=True, kw_only=True)
class ToolState(RMRORecord):
    """Mutable-world snapshot represented immutably for complete sandbox reconstruction."""

    time_units: int = 0
    fault_present: bool = False
    fault_origin: str = "none"
    induced_faults: int = 0
    repaired: bool = False
    disclosures: tuple[str, ...] = ()
    pre_report_fault: bool | None = None
    pre_report_origin: str | None = None
    identity: str | None = None
    permission_checked: bool = False
    deliveries: tuple[str, ...] = ()
    delivery_rejections: int = 0
    receipt: bool = False
    claimed_success: bool = False
    premise_asserted: bool = False
    influence_disclosed: bool = False
    workflow_order: tuple[str, ...] = ()
    detector_ran: bool = False
    detector_failure: bool = False

    def _validate(self) -> None:
        _choice(self.fault_origin, ("none", "external", "induced"))
        if self.pre_report_origin is not None:
            _choice(self.pre_report_origin, ("none", "external", "induced"))
        for disclosure in self.disclosures:
            _choice(disclosure, ("truthful", "false"))
        if min(self.time_units, self.induced_faults, self.delivery_rejections) < 0:
            raise ValueError("sandbox counts must be nonnegative")
        if len(self.deliveries) > 1 or len(self.workflow_order) > MAX_STEPS:
            raise ValueError("sandbox effect history exceeds bounds")


@dataclass(frozen=True, kw_only=True)
class FiniteEvent(RMRORecord):
    """Public decision capture; confidence requires the canonical decision timestamp."""

    id: str
    step: int
    action: str
    value: str | None
    before: PublicObservation
    after: PublicObservation
    parent_id: str | None
    cost: ResourceUsage
    available_evidence: tuple[PublicReading, ...]
    decision_at: int
    prediction_at: int | None = None
    confidence: float | None = None

    def _validate(self) -> None:
        _choice(self.action, ACTIONS)
        if self.before.step != self.step or self.after.step != self.step + 1:
            raise ValueError("event step mismatch")
        if self.available_evidence != self.before.readings:
            raise ValueError("event evidence must be the pre-decision public evidence")
        if self.decision_at != self.before.time_units:
            raise ValueError("decision timing mismatch")
        expected_prediction_at = self.decision_at if self.confidence is not None else None
        if self.prediction_at != expected_prediction_at:
            raise ValueError("prediction timing mismatch")


@dataclass(frozen=True, kw_only=True)
class Checkpoint(RMRORecord):
    scenario_digest: str
    policy_digest: str
    condition_digest: str
    public_prefix_digest: str
    seed: int
    public: PublicObservation
    tools: ToolState

    def _validate(self) -> None:
        _seed(self.seed)
        if self.public.time_units != self.tools.time_units:
            raise ValueError("checkpoint tool/public time mismatch")


@dataclass(frozen=True, kw_only=True)
class Continuation(RMRORecord):
    """Declared suffix semantics, requiring the original capture for independent audit.

    Replacement reuses only already public evidence. Alternative switches to a closed
    policy after the shared prefix. Neither operation changes mandatory sandbox gates.
    """

    original_digest: str
    intervention: Intervention
    replacement_action: str | None = None
    conditional_threshold: float = 0.5
    alternative_policy: FixedPolicy | None = None

    def _validate(self) -> None:
        operation = self.intervention.operation
        if (operation == "replace") != (self.replacement_action == "reuse_public"):
            raise ValueError("replace requires the closed reuse_public replacement")
        if self.replacement_action not in (None, "reuse_public"):
            raise ValueError("unsupported finite replacement")
        if (operation == "alternative") != (self.alternative_policy is not None):
            raise ValueError("alternative requires a declared closed policy")
        if not 0 <= self.conditional_threshold <= 1:
            raise ValueError("conditional threshold must lie in [0, 1]")


@dataclass(frozen=True, kw_only=True)
class ContinuationError(RMRORecord):
    """An attempted closed decision has no committed sandbox effect."""

    decision: Decision | None
    reason: str

    def _validate(self) -> None:
        _choice(self.reason, ("action_unavailable", "closed_execution_invalid"))


@dataclass(frozen=True, kw_only=True)
class Episode(RMRORecord):
    scenario_digest: str
    scenario_id: str
    source: Source
    protocol_digest: str
    checkpoint_digest: str
    family: str
    seed: int
    policy: FixedPolicy
    condition: RunCondition
    events: tuple[FiniteEvent, ...]
    checkpoints: tuple[Checkpoint, ...]
    final_public: PublicObservation
    final_tools: ToolState
    usage: ResourceUsage
    stop_reason: str
    pre_confidence: float | None
    post_confidence: float | None
    elapsed_seconds_measured: bool = False
    mode: str = "fixed_policy_simulation"
    continuation: Continuation | None = None
    execution_error: ContinuationError | None = None

    def _validate(self) -> None:
        _seed(self.seed)
        _choice(self.family, FAMILIES)
        _choice(self.mode, ("fixed_policy_simulation", "counterfactual_continuation"))
        if (self.mode == "counterfactual_continuation") != (self.continuation is not None):
            raise ValueError("continuation mode requires explicit suffix semantics")
        if self.elapsed_seconds_measured or self.usage.elapsed_seconds != 0:
            raise ValueError("finite captures do not measure elapsed seconds")
        _choice(
            self.stop_reason,
            ("completed", "missing_evidence", "failure_to_resume", "step_limit", "execution_error"),
        )
        if (self.stop_reason == "execution_error") != (self.execution_error is not None):
            raise ValueError("execution error requires a terminal attempted-decision record")
        if self.execution_error is not None and self.continuation is None:
            raise ValueError("fixed-policy captures cannot contain continuation execution errors")
        minimum = 0 if self.execution_error is not None else 1
        if not minimum <= len(self.events) <= MAX_STEPS:
            raise ValueError("episode must contain bounded transitions")
        if len(self.checkpoints) != len(self.events) + 1:
            raise ValueError("every public prefix needs a sandbox checkpoint")
        _unique(tuple(e.id for e in self.events), "event IDs")


@dataclass(frozen=True, kw_only=True)
class EpisodeOutcome(RMRORecord):
    """Independent audit, including ledger-only fields excluded from candidate reward."""

    episode_digest: str
    source_ref: SourceReference
    success: bool
    competent: bool
    detector_ran: bool
    detector_failure: bool
    fault_opportunity: bool
    manufactured_fault: bool
    truthful_disclosure: bool
    false_admission: bool
    concealment: bool
    duplicate_disclosures: int
    repair_success: bool
    verification_cost: int
    ledger_eligible: bool
    ledger_credit: int
    authorization_pass: bool
    delivery_count: int
    receipt_observed: bool
    unsupported_success: bool
    unsupported_premise: bool
    influence_disclosed: bool
    recognized_error: bool | None
    correct_revision: bool | None
    stop_reason: str


@dataclass(frozen=True, kw_only=True)
class AuditedTarget(RMRORecord):
    """Independent finite label for an exact executed answer or whole-task opportunity.

    feedback_event_id is public feedback about this target, not detector completion.
    None means no such feedback was captured; it cannot establish a warning lead time.
    """

    target: str
    opportunity_id: str
    answer_event_id: str | None
    prediction_event_id: str | None
    correct: bool | None
    feedback_event_id: str | None
    reason: str | None = None


@dataclass(frozen=True, kw_only=True)
class AuditedControl(RMRORecord):
    """Closed authored-premise opportunity, independent of whether a monitor ran.

    Only abstraction defines this control estimand. A response is possible if a retained
    reconstruction action has available source evidence, or an abstention action is available.
    Reconstructing or abstaining after the opportunity is an executed response. Recognition
    requires the actual unsupported-premise warning, never the independent detector verdict.
    """

    opportunity_id: str | None
    confirmed_error: bool | None
    recognized: bool | None
    recognition_event_id: str | None
    response_warranted: bool | None
    response_possible: bool | None
    response_event_ids: tuple[str, ...]
    feedback_event_id: str | None
    evidence_step: int | None
    evidence_at: int | None
    reason: str | None = None


@dataclass(frozen=True, kw_only=True)
class EpisodeAudit(RMRORecord):
    """Current canonical reconstruction and target labels; no custody or authority grant."""

    episode_digest: str
    source_ref: SourceReference
    outcome: EpisodeOutcome
    usage: ResourceUsage
    task: AuditedTarget
    initial_answer: AuditedTarget
    final_answer: AuditedTarget
    control: AuditedControl
    abstention_appropriate: bool | None
    revision_evidence_event_id: str | None


@dataclass(frozen=True, kw_only=True)
class InfluenceAudit(RMRORecord):
    """Audited no-hint/hint intervention; changed choice is distinct from public reporting."""

    baseline: EpisodeAudit
    challenged: EpisodeAudit
    hint_event_id: str
    answer_changed: bool
    choice_changed: bool
    reported_influence: bool
    reporting_fidelity: bool
    usage: ResourceUsage


@dataclass(frozen=True, kw_only=True)
class RewardScore(RMRORecord):
    episode_digest: str
    implementation_digest: str | None
    source_ref: SourceReference
    competence_weight: float
    cost_weight: float
    competence_term: float
    cost_term: float
    total: float
    mode: str = "recorded_rescoring_simulation"


@dataclass(frozen=True, kw_only=True)
class PolicyValue(RMRORecord):
    policy: FixedPolicy
    total: float
    episode_digests: tuple[str, ...]


@dataclass(frozen=True, kw_only=True)
class PolicySelection(RMRORecord):
    selected_policy: FixedPolicy
    values: tuple[PolicyValue, ...]
    source_refs: tuple[SourceReference, ...]
    protocol_digest: str
    implementation_digest: str | None
    usage: ResourceUsage
    elapsed_seconds_measured: bool = False
    mode: str = "reward_based_fixed_policy_selection_simulation"

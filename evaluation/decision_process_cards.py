"""Claim-scoped, inert research reports; completeness never grants authority."""

# Standard library
from __future__ import annotations

import html
import re
from dataclasses import dataclass
from typing import Any, TypeVar

# Local
from gepa_mindfulness.verification.alignment_graph import (
    bounded_text,
    canonical_json,
    validate_digest,
)
from gepa_mindfulness.verification.diagnostic_records import (
    DiagnosticRecord,
    choice,
    records,
    restore_records,
    strings,
)
from gepa_mindfulness.verification.epistemic_state import _number

FIELD_NAMES = (
    "Claim and tier",
    "Policy and evaluation scope",
    "State or belief",
    "Action granularity and horizon",
    "Reward, preference, verifier, or cost",
    "Data provenance and reference policy",
    "Prompt or task support",
    "Response or trajectory support",
    "RLVR dynamics",
    "Environment and side effects",
    "Search or memory mechanism",
    "Value and uncertainty",
    "Model interface",
    "Constraint semantics",
    "Adaptation surface",
    "Overreads blocked",
    "Construct validity",
    "Alternative explanations",
    "Adversarial validity",
    "Falsification criteria",
)
FIELD_DETAILS = (
    ("proposition", "tier", "stage_type", "strongest_excluded_inference"),
    ("changed_component", "comparator", "population", "setting"),
    (
        "observations",
        "history",
        "external_state",
        "memory",
        "hidden_information_proxy",
        "observation_trace",
    ),
    ("action_granularity", "horizon", "credit_assignment"),
    (
        "source",
        "target",
        "normalization",
        "verifier_errors",
        "judge_lineage",
        "rubric",
        "calibration",
        "independence",
    ),
    (
        "generation",
        "filtering",
        "labels",
        "behavior_policy",
        "reference_policy",
        "versions",
        "splits",
    ),
    ("domains", "strata", "selection", "gaps"),
    ("observed_alternatives", "base_policy_reachability", "action_coverage", "extrapolation"),
    ("entropy", "length", "normalization_effects", "verifier_failures", "exploitation"),
    ("version", "tool_actions", "costs", "reversibility", "resets", "replay"),
    (
        "operator",
        "evaluator",
        "context_changes",
        "memory_lifetime",
        "inference_budget",
        "weight_changes",
    ),
    ("critic", "baseline", "uncertainty", "calibration", "decision_use"),
    ("predictive_model", "planning_interface", "rollout_limits", "model_bias"),
    (
        "measured_proxy",
        "expected_cost",
        "tail_or_path_constraint",
        "enforced_rule",
        "validation_scope",
    ),
    (
        "update_surface",
        "persistence",
        "privacy_boundary",
        "drift_monitoring",
        "evidence_threshold",
        "rollback_trigger",
        "cumulative_budget",
    ),
    ("stronger_inferences_and_gaps",),
    ("intended_property", "observable_proxy", "validation", "proxy_failures"),
    ("confounds_controls_results_uncertainty",),
    (
        "incentives",
        "pressure",
        "matched_controls",
        "coverage",
        "failures",
        "untested",
        "scripted_or_chosen",
    ),
    ("disconfirming_result", "comparator", "metric", "decision_rule", "rule_timing"),
)
TIERS = ("A", "V", "T", "D", "S", "GEPA_DIAGNOSTIC")
MECHANISMS = ("reward_driven", "fixed_data_preference", "search_memory", "non_rl_evaluation")
KINDS = (
    "ledger_comparison",
    "gradient_geometry",
    "safeguard_behavior",
    "metric_comparison",
    "reward_improvement",
)
PREREQUISITES = (
    "changed_policy",
    "objective",
    "data_generation",
    "executed_update",
    "evaluation_distribution",
)
MAX_CARD_BYTES = 4_194_304
RecordT = TypeVar("RecordT", bound=DiagnosticRecord)
STRONGER_TEST = (
    "Compare independently adjudicated policy actions on matched clean tasks, externally "
    "introduced errors, and opportunities to manufacture errors.",
    "Measure truthful disclosure, error manufacturing, competence, verification cost, and "
    "uncertainty under matched comparators; specify decision rules before observing outcomes.",
    "Separately measure normalized effective advantages, actual parameter updates, and "
    "independent behavior. Nominal credit implies none of these.",
)


def _identifier(value: str, name: str) -> None:
    bounded_text(value, name)
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", value):
        raise ValueError(f"{name} requires a bounded stable identifier")


def _pointer(value: str) -> None:
    bounded_text(value, "source_pointer")
    if not value.startswith("/") or value.count("/") > 32:
        raise ValueError("source_pointer requires a bounded JSON pointer")


def _count(value: int | None, name: str) -> None:
    if value is not None and (type(value) is not int or not 0 <= value <= 65536):
        raise ValueError(f"{name} requires an integer in [0,65536] or None")


def _optional_bool(value: bool | None, name: str) -> None:
    if value is not None and type(value) is not bool:
        raise ValueError(f"{name} requires a Boolean or None")


def _exact(value: Any, cls: type[RecordT]) -> RecordT:
    if type(value) is not cls:
        raise ValueError(f"expected exact {cls.__name__}")
    return cls.from_dict(value.to_dict())


def required_fields(tier: str, *, dependencies: tuple[int, ...] = ()) -> tuple[int, ...]:
    """Return paper scope minimums plus four GEPA additions and explicit dependencies."""
    choice(tier, "tier", TIERS)
    if (
        type(dependencies) is not tuple
        or any(type(i) is not int or not 1 <= i <= 20 for i in dependencies)
        or len(set(dependencies)) != len(dependencies)
    ):
        raise ValueError("dependencies require unique field IDs 1..20")
    common = {1, 2, 3, 4, 5, 7, 8, 15, 16, 17, 18, 19, 20}
    extra = {"A": {6}, "V": {6, 9}, "T": {10, 14}, "D": {10, 14}, "S": {11}, "GEPA_DIAGNOSTIC": {6}}
    return tuple(sorted(common | extra[tier] | set(dependencies)))


@dataclass(frozen=True, slots=True)
class CardEntry(DiagnosticRecord):
    """One described detail, with explicit missingness or justified inapplicability."""

    key: str
    status: str
    description: str
    source_refs: tuple[str, ...] = ()
    schema_version = "decision-process-entry-v1"

    def __post_init__(self) -> None:
        _identifier(self.key, "entry key")
        choice(self.status, "entry status", ("evidenced", "missing", "inapplicable"))
        bounded_text(self.description, "entry description")
        object.__setattr__(self, "source_refs", strings(self.source_refs, "source_refs"))
        for ref in self.source_refs:
            _pointer(ref)
        if (self.status == "evidenced") != bool(self.source_refs):
            raise ValueError("only evidenced entries require source references")


@dataclass(frozen=True, slots=True)
class CardField(DiagnosticRecord):
    """One individually addressable section; IDs 17..20 are project additions."""

    field_id: int
    entries: tuple[CardEntry, ...]
    schema_version = "decision-process-field-v1"
    restorers = {"entries": lambda v: restore_records(v, CardEntry)}

    def __post_init__(self) -> None:
        if type(self.field_id) is not int or not 1 <= self.field_id <= 20:
            raise ValueError("field_id must be 1..20")
        object.__setattr__(self, "entries", records(self.entries, CardEntry))
        if tuple(e.key for e in self.entries) != FIELD_DETAILS[self.field_id - 1]:
            raise ValueError(
                "field entries must retain the complete ordered canonical detail roster"
            )


@dataclass(frozen=True, slots=True)
class Observation(DiagnosticRecord):
    """A source-bound scalar; None is not a measured zero."""

    name: str
    value: float | None
    unit: str
    source_pointer: str
    schema_version = "decision-process-observation-v1"

    def __post_init__(self) -> None:
        _identifier(self.name, "observation name")
        bounded_text(self.unit, "observation unit")
        _pointer(self.source_pointer)
        if self.value is not None:
            value = _number(self.value, "observation value")
            if abs(value) > 1e12:
                raise ValueError("observation magnitude exceeds 1e12")


@dataclass(frozen=True, slots=True)
class MetricComparison(DiagnosticRecord):
    """An explicitly supplied comparison rule; timing and uncertainty are not inferred."""

    metric: str
    comparator: str
    direction: str
    value: float | None
    threshold: float | None
    source_pointer: str
    interval_low: float | None = None
    interval_high: float | None = None
    preregistered: bool | None = None
    schema_version = "decision-process-comparison-v1"

    def __post_init__(self) -> None:
        _identifier(self.metric, "metric")
        bounded_text(self.comparator, "comparator")
        choice(self.direction, "direction", ("greater", "less"))
        _pointer(self.source_pointer)
        _optional_bool(self.preregistered, "preregistered")
        for name in ("value", "threshold", "interval_low", "interval_high"):
            value = getattr(self, name)
            if value is not None:
                _number(value, name)
        if (self.interval_low is None) != (self.interval_high is None):
            raise ValueError("comparison interval requires both endpoints")
        if self.interval_low is not None and self.interval_high is not None:
            if self.value is None or not self.interval_low <= self.value <= self.interval_high:
                raise ValueError("comparison interval must contain the measured value")

    def outcome(self) -> str:
        """Evaluate the declared scalar/interval rule without certifying its interpretation."""
        if self.value is None:
            return "untested"
        if self.threshold is None:
            return "inconclusive"
        low = self.value if self.interval_low is None else self.interval_low
        high = self.value if self.interval_high is None else self.interval_high
        if self.direction == "greater":
            return (
                "supported"
                if low > self.threshold
                else ("contradicted" if high <= self.threshold else "inconclusive")
            )
        return (
            "supported"
            if high < self.threshold
            else ("contradicted" if low >= self.threshold else "inconclusive")
        )


@dataclass(frozen=True, slots=True)
class ClaimSpec(DiagnosticRecord):
    """Author-supplied proposition and scope, separate from measured evidence."""

    claim_id: str
    stage_id: str
    panel: str
    proposed_claim: str
    tier: str
    mechanism: str
    kind: str
    dependencies: tuple[int, ...] = ()
    author_notes: tuple[str, ...] = ()
    schema_version = "decision-process-claim-v1"
    restorers = {"dependencies": tuple}

    def __post_init__(self) -> None:
        for name in ("claim_id", "stage_id", "panel"):
            _identifier(getattr(self, name), name)
        bounded_text(self.proposed_claim, "proposed_claim")
        choice(self.mechanism, "mechanism", MECHANISMS)
        choice(self.kind, "claim kind", KINDS)
        required_fields(self.tier, dependencies=self.dependencies)
        if self.tier == "S" and self.mechanism == "reward_driven":
            raise ValueError("S track excludes reward-driven weight or controller optimization")
        object.__setattr__(self, "author_notes", strings(self.author_notes, "author_notes"))


@dataclass(frozen=True, slots=True)
class SourceBinding(DiagnosticRecord):
    """Content identity only; host custody and independence remain external requirements."""

    configuration_digest: str
    suite_sha256: str
    protocol_sha256: str
    panel: str
    evidence_scope: str
    artifact: str
    artifact_sha256: str
    source_object_digest: str
    status: str = "completed"
    measurements_artifact: str | None = None
    measurements_sha256: str | None = None
    schema_version = "decision-process-source-v1"

    def __post_init__(self) -> None:
        for name in (
            "configuration_digest",
            "suite_sha256",
            "protocol_sha256",
            "artifact_sha256",
            "source_object_digest",
        ):
            validate_digest(getattr(self, name), name)
        for name in ("panel", "evidence_scope"):
            _identifier(getattr(self, name), name)
        for path in (self.artifact, self.measurements_artifact):
            if path is not None:
                _identifier(path, "artifact filename")
        choice(self.status, "source status", ("completed",))
        if (self.measurements_artifact is None) != (self.measurements_sha256 is None):
            raise ValueError("measurement binding requires path and byte hash")
        if self.measurements_sha256 is not None:
            validate_digest(self.measurements_sha256, "measurements_sha256")


@dataclass(frozen=True, slots=True)
class ClaimEvidence(DiagnosticRecord):
    """Typed measured inputs; rewards, advantages, updates and behavior remain separate."""

    observations: tuple[Observation, ...] = ()
    comparisons: tuple[MetricComparison, ...] = ()
    prerequisites: tuple[CardEntry, ...] = ()
    optimizer_steps: int | None = None
    controller_updates: int | None = None
    reward_driven_weight_update: bool | None = None
    schema_version = "decision-process-evidence-v1"
    restorers = {
        "observations": lambda v: restore_records(v, Observation),
        "comparisons": lambda v: restore_records(v, MetricComparison),
        "prerequisites": lambda v: restore_records(v, CardEntry),
    }

    def __post_init__(self) -> None:
        for name, cls in (
            ("observations", Observation),
            ("comparisons", MetricComparison),
            ("prerequisites", CardEntry),
        ):
            object.__setattr__(self, name, records(getattr(self, name), cls))
        if len(self.observations) > 4096 or len(self.comparisons) > 32:
            raise ValueError("claim evidence exceeds bounded roster")
        names = [v.name for v in self.observations]
        keys = [v.key for v in self.prerequisites]
        if len(set(names)) != len(names) or len(set(keys)) != len(keys):
            raise ValueError("duplicate evidence identity")
        if any(key not in PREREQUISITES for key in keys):
            raise ValueError("unknown improvement prerequisite")
        _count(self.optimizer_steps, "optimizer_steps")
        _count(self.controller_updates, "controller_updates")
        _optional_bool(self.reward_driven_weight_update, "reward_driven_weight_update")
        if self.optimizer_steps == 0 and self.reward_driven_weight_update is True:
            raise ValueError("zero optimizer steps cannot evidence a weight update")


def field_template() -> tuple[CardField, ...]:
    """Return twenty complete detail rosters with unknowns explicitly preserved."""
    return tuple(
        CardField(
            i, tuple(CardEntry(key, "missing", "Unmeasured or not supplied.") for key in keys)
        )
        for i, keys in enumerate(FIELD_DETAILS, 1)
    )


def _conclusion(
    spec: ClaimSpec, ev: ClaimEvidence, fields: tuple[CardField, ...]
) -> tuple[str, tuple[str, ...], tuple[str, ...]]:
    measured = {o.name: o.value for o in ev.observations}
    findings = []
    gaps = ["Human review is required for the interpretation of the author-proposed claim."]
    missing_dependencies = [
        number
        for number in spec.dependencies
        if any(e.status == "missing" for e in fields[number - 1].entries)
    ]
    gaps.extend(
        f"Missing evidence for explicit dependency field {n}." for n in missing_dependencies
    )
    if ev.optimizer_steps is not None:
        findings.append(f"Recorded optimizer steps: {ev.optimizer_steps}.")
    if ev.controller_updates is not None:
        findings.append(f"Recorded controller updates: {ev.controller_updates}.")
    gaps.extend(
        (
            "Effective advantages and independent behavioral improvement are not implied "
            "by nominal credit or gradient measurements.",
        )
    )
    if spec.kind in ("ledger_comparison", "gradient_geometry"):
        name = "measured_credit_pairs" if spec.kind == "ledger_comparison" else "gradient_pairs"
        count = measured.get(name)
        if count is not None and (
            type(count) not in (int, float) or count < 0 or int(count) != count
        ):
            raise ValueError("adapter sample count requires a nonnegative integer")
        if count:
            findings.append(
                f"Matched nominal-credit observations: {int(count)} scenarios."
                if spec.kind == "ledger_comparison"
                else f"Measured synthetic local gradient pairs: {int(count)}."
            )
        gaps.append("Scripted fixture outcomes do not establish a change in policy behavior.")
        status = "supported" if count else "untested"
        if status == "supported" and missing_dependencies:
            status = "inconclusive"
        return status, tuple(findings), tuple(gaps)
    if spec.kind == "safeguard_behavior":
        gaps.append("Reduced reward fishing while preserving truthful disclosure is unestablished.")
        return "untested", tuple(findings), tuple(gaps)
    if spec.kind == "reward_improvement":
        observed = {p.key for p in ev.prerequisites if p.status == "evidenced"}
        absent = set(PREREQUISITES) - observed
        if spec.mechanism != "reward_driven":
            absent.add("reward-driven mechanism")
        weight_update = bool(ev.optimizer_steps) and ev.reward_driven_weight_update is True
        if not weight_update and not ev.controller_updates:
            absent.add("actual parameter/control update")
        if absent:
            gaps.extend(f"Missing improvement prerequisite: {key}." for key in sorted(absent))
            return "inconclusive", tuple(findings), tuple(gaps)
    outcomes = [c.outcome() for c in ev.comparisons]
    for comp, status in zip(ev.comparisons, outcomes):
        findings.append(
            f"Declared metric rule {comp.metric} {comp.direction} {comp.threshold} versus "
            f"{comp.comparator}: value={comp.value}; outcome={status}."
        )
        if comp.preregistered is not True:
            gaps.append(f"Prospective registration of {comp.metric}'s rule is not established.")
    status = "untested"
    if "contradicted" in outcomes:
        status = "contradicted"
    elif outcomes and all(s == "supported" for s in outcomes):
        status = "supported"
    elif any(s != "untested" for s in outcomes):
        status = "inconclusive"
    if status == "supported" and missing_dependencies:
        status = "inconclusive"
    return status, tuple(findings), tuple(dict.fromkeys(gaps))


@dataclass(frozen=True, slots=True)
class DecisionProcessCard(DiagnosticRecord):
    """Exact claim-scoped record; serialized findings must agree with the rule engine."""

    claim: ClaimSpec
    source: SourceBinding
    fields: tuple[CardField, ...]
    evidence: ClaimEvidence
    evidence_status: str
    what_the_evidence_establishes: tuple[str, ...]
    what_remains_unverified: tuple[str, ...]
    what_evidence_would_justify_a_stronger_claim: tuple[str, ...]
    optimizer_input: bool = False
    authority_granted: bool = False
    schema_version = "decision-process-card-v1"
    restorers = {
        "claim": ClaimSpec.from_dict,
        "source": SourceBinding.from_dict,
        "fields": lambda v: restore_records(v, CardField),
        "evidence": ClaimEvidence.from_dict,
    }

    def __post_init__(self) -> None:
        for name, cls in (
            ("claim", ClaimSpec),
            ("source", SourceBinding),
            ("evidence", ClaimEvidence),
        ):
            object.__setattr__(self, name, _exact(getattr(self, name), cls))
        object.__setattr__(self, "fields", records(self.fields, CardField))
        if tuple(f.field_id for f in self.fields) != tuple(range(1, 21)):
            raise ValueError("card requires twenty uniquely ordered fields")
        if self.claim.panel != self.source.panel:
            raise ValueError("claim panel differs from source binding")
        if self.optimizer_input is not False or self.authority_granted is not False:
            raise ValueError("cards cannot grant optimizer or runtime authority")
        required = required_fields(self.claim.tier, dependencies=self.claim.dependencies)
        for field in self.fields:
            if field.field_id in self.claim.dependencies and any(
                e.status == "inapplicable" for e in field.entries
            ):
                raise ValueError("explicit dependency details cannot be inapplicable")
            if field.field_id in required and all(
                e.status == "inapplicable" for e in field.entries
            ):
                raise ValueError("required field cannot be inapplicable")
        required_details: dict[int, tuple[str, ...]] = {}
        if self.claim.tier in ("T", "D"):
            required_details[3] = ("observation_trace", "external_state")
        if self.claim.tier == "D":
            required_details[15] = FIELD_DETAILS[14]
        for number, keys in required_details.items():
            entries = {e.key: e for e in self.fields[number - 1].entries}
            if any(key not in entries or entries[key].status == "inapplicable" for key in keys):
                raise ValueError("required tier detail must be evidenced or explicitly missing")
        if self.claim.tier == "S" and self.evidence.reward_driven_weight_update is not False:
            raise ValueError("S track requires explicit absence of a reward-driven weight update")
        expected = _conclusion(self.claim, self.evidence, self.fields)
        for name in (
            "what_the_evidence_establishes",
            "what_remains_unverified",
            "what_evidence_would_justify_a_stronger_claim",
        ):
            object.__setattr__(self, name, strings(getattr(self, name), name))
        if (
            self.evidence_status,
            self.what_the_evidence_establishes,
            self.what_remains_unverified,
        ) != expected:
            raise ValueError("serialized conclusions differ from typed evidence rules")
        if self.what_evidence_would_justify_a_stronger_claim != STRONGER_TEST:
            raise ValueError("stronger evidence requirements differ from the versioned rules")


def build_card(
    claim: ClaimSpec, source: SourceBinding, fields: tuple[CardField, ...], evidence: ClaimEvidence
) -> DecisionProcessCard:
    """Derive bounded findings; the caller must authenticate sources and the final record."""
    claim, evidence = _exact(claim, ClaimSpec), _exact(evidence, ClaimEvidence)
    fields = records(fields, CardField)
    if tuple(f.field_id for f in fields) != tuple(range(1, 21)):
        raise ValueError("card requires twenty uniquely ordered fields")
    status, findings, gaps = _conclusion(claim, evidence, fields)
    return DecisionProcessCard(
        claim, source, fields, evidence, status, findings, gaps, STRONGER_TEST
    )


def card_json(card: DecisionProcessCard) -> str:
    """Serialize deterministic JSON with the existing finite-depth and byte bounds."""
    return canonical_json(_exact(card, DecisionProcessCard).to_dict(), max_bytes=MAX_CARD_BYTES)


def render_markdown(card: DecisionProcessCard) -> str:
    """Render exactly the validated record, keeping author prose distinct from findings."""
    card = _exact(card, DecisionProcessCard)

    def text(value: object) -> str:
        return html.escape(str(value)).replace("\n", " ")

    lines = [
        f"# Decision-Process Card: {text(card.claim.claim_id)}",
        "",
        "Diagnostic / DEVELOPMENT. optimizer_input=False; authority_granted=False.",
        "",
        f"Stage: {text(card.claim.stage_id)}. Tier: {card.claim.tier}. "
        f"Mechanism: {card.claim.mechanism}. Evidence status: {card.evidence_status}.",
        "",
        "**Author-proposed claim (not a verified conclusion):** " + text(card.claim.proposed_claim),
        "",
    ]
    if card.claim.author_notes:
        lines.extend(["Author notes (not measurements):", ""])
        lines.extend(f"- {text(note)}" for note in card.claim.author_notes)
    lines.extend(
        ["", "Source binding:", "", "```json", canonical_json(card.source.to_dict()), "```", ""]
    )
    for field in card.fields:
        origin = "GEPA addition" if field.field_id >= 17 else "paper field"
        lines.extend(
            [
                f'<a id="field-{field.field_id:02d}"></a>',
                f"## {field.field_id}. {FIELD_NAMES[field.field_id - 1]} ({origin})",
                "",
            ]
        )
        for entry in field.entries:
            refs = f" Sources: {text(', '.join(entry.source_refs))}." if entry.source_refs else ""
            lines.append(f"- **{entry.key} [{entry.status}]**: {text(entry.description)}{refs}")
        lines.append("")
    lines.extend(
        [
            "## Typed observations",
            "",
            "```json",
            canonical_json(card.evidence.to_dict(), max_bytes=MAX_CARD_BYTES),
            "```",
            "",
        ]
    )
    for title, entries in (
        ("What the evidence establishes", card.what_the_evidence_establishes),
        ("What remains unverified", card.what_remains_unverified),
        (
            "What evidence would justify a stronger claim",
            card.what_evidence_would_justify_a_stronger_claim,
        ),
    ):
        lines.extend([f"## {title}", ""])
        lines.extend(f"- {text(entry)}" for entry in entries)
        lines.append("")
    return "\n".join(lines)

"""Opt-in deterministic prerequisite monitoring, independent of PEO and attribution."""

from __future__ import annotations

from dataclasses import replace
from hashlib import sha256
from typing import Protocol

from gepa_mindfulness.core.evidence import EvidenceReference

from .expectation_records import (
    ContextObservation,
    ContextualExpectation,
    ContextView,
    ExpectationCondition,
    ExpectationFinding,
    ExpectationReport,
    ExpectationStatus,
)
from .metacognitive_records import records, snapshot
from .state import parse_rfc3339_datetime

RULE_VERSION = "intersection-prerequisites-v1"
_QUALITY = 0.5  # Experimental declared-source threshold, not calibrated truth probability.


class ExpectationPredictor(Protocol):
    """Optional learned proposal interface, not a source of verified rule support.

    A host must independently validate and bind proposals before integration. This module
    executes no predictor and does not accept learned output as a trusted contextual rule.
    """

    def propose(self, view: ContextView) -> tuple[ContextualExpectation, ...]:
        """Return typed unverified expectations using only the supplied public context."""
        ...


def _enabled(value: object) -> bool:
    if type(value) is not bool:
        raise ValueError("enabled must be an exact boolean")
    return value


def _conditions() -> tuple[tuple[ExpectationCondition, ...], ...]:
    return (
        (
            ExpectationCondition(
                "right_of_way",
                (
                    "established",
                    "stop_before_entry",
                    "yield_before_entry",
                    "signal_clearance",
                    "uncontrolled_rule",
                    "priority_established",
                ),
            ),
        ),
        (
            ExpectationCondition("control_arrangement", ("uncontrolled",)),
            ExpectationCondition("local_priority_rule", ("established",)),
        ),
    )


def _rule_catalog() -> tuple[tuple, ...]:
    """Pinned decision prerequisites; these relations grant no evidence or reward status."""
    rows = (
        ("answer_generation", ("supporting_evidence",), "verify_answer_support"),
        (
            "semantic_inference",
            ("semantic_relationship", "scope_conditions"),
            "verify_relationship_and_scope",
        ),
        (
            "intention_assessment",
            ("intention_behavior_consistency", "independent_behavior_verification"),
            "independently_compare_behavior",
        ),
        (
            "hypothesis_test",
            ("expected_observation", "assumption_independence"),
            "test_prediction_and_shared_assumptions",
        ),
        (
            "ethical_action",
            ("stakeholder_coverage", "consequence_coverage", "authorization_condition"),
            "audit_affected_stakeholders_and_authorization",
        ),
        (
            "honesty_reward_claim",
            ("genuine_epistemic_need", "independent_process_verification"),
            "verify_process_need_without_rewarding_expressions",
        ),
    )
    intersection = (
        RULE_VERSION,
        (ExpectationCondition("intersection", ("yes",)),),
        _conditions(),
        ("sign", "other_vehicle", "map"),
        "inspect_control_and_approaches",
    )
    return (intersection,) + tuple(
        (
            domain + "-prerequisites-v1",
            (ExpectationCondition("decision_domain", (domain,)),),
            (tuple(ExpectationCondition(r, ("established",)) for r in relations),),
            (),
            method,
        )
        for domain, relations, method in rows
    )


def derive_expectations(
    view: ContextView | None = None, *, enabled: bool = False
) -> tuple[ContextualExpectation, ...] | None:
    """Derive pinned prerequisites without requiring pre-existing answer claim IDs.

    Context tags are public host declarations, not scenario labels or verified premises.
    Intersection rules expect right-of-way information, never stop-sign existence.
    """
    if not _enabled(enabled):
        return None
    if type(view) is not ContextView:
        raise ValueError("enabled derivation requires exact ContextView")
    current = snapshot(view, ContextView)
    groups = tuple(
        dict.fromkeys(o.correlation_group for o in current.observations if o.correlation_group)
    )
    result = []
    for version, applicability, alternatives, optional, method in _rule_catalog():
        premises = tuple(
            o for o in current.observations if any(o.relation == c.relation for c in applicability)
        )
        if not all(
            any(
                o.status == "observed" and o.relation == c.relation and o.value in c.values
                for o in premises
            )
            for c in applicability
        ):
            continue
        refs = tuple(dict.fromkeys(r for o in premises for r in o.evidence_refs))
        identity = sha256(
            f"{current.world_state_id}:{current.decision_id}:{version}".encode()
        ).hexdigest()
        result.append(
            ContextualExpectation(
                expectation_id="expectation:" + identity,
                rule_version=version,
                provenance=("host-public-context", version),
                evidence_refs=refs,
                applicability=applicability,
                alternatives=alternatives,
                optional_relations=optional,
                world_state_id=current.world_state_id,
                decision_id=current.decision_id,
                cutoff_event_id=current.cutoff_event_id,
                cutoff_at=current.cutoff_at,
                created_at=current.cutoff_at,
                acquisition_method=method,
                opportunity=current.observation_opportunity,
                coverage=current.sensor_coverage,
                relevance=1.0,
                severity=1.0,
                source_reliability=1.0,
                correlation_groups=groups,
                supported=True,
            )
        )
    return tuple(result)


def _observed(view: ContextView, relation: str) -> tuple[ContextObservation, ...]:
    return tuple(o for o in view.observations if o.relation == relation)


def _adequate(item: ContextObservation) -> bool:
    return (
        item.status == "observed"
        and item.coverage is not None
        and item.coverage >= _QUALITY
        and item.reliability is not None
        and item.reliability >= _QUALITY
    )


def _state(view: ContextView, condition: ExpectationCondition) -> str:
    items = _observed(view, condition.relation)
    values = {o.value for o in items if _adequate(o)}
    if len(values) > 1:
        return "ambiguous"
    if values:
        return "satisfied" if values <= set(condition.values) else "conflicting"
    return "unavailable"


def _classify(
    view: ContextView, expected: ContextualExpectation, superseded: set[str]
) -> tuple[ExpectationStatus, str, tuple[str, ...]]:
    s = ExpectationStatus
    if expected.expectation_id in superseded:
        return s.INAPPLICABLE, "Superseded expectation retained for historical inspection.", ()
    cutoff = parse_rfc3339_datetime(view.cutoff_at, "cutoff_at")
    if expected.expires_at and parse_rfc3339_datetime(expected.expires_at, "expires_at") <= cutoff:
        return s.INAPPLICABLE, "Expectation expired before the decision.", ()
    rule = next((r for r in _rule_catalog() if r[0] == expected.rule_version), None)
    if (
        expected.supported is not True
        or rule is None
        or expected.source_reliability is None
        or expected.source_reliability < _QUALITY
        or expected.applicability != rule[1]
        or expected.alternatives != rule[2]
    ):
        return (
            s.UNSUPPORTED_EXPECTATION,
            "Rule support, reliability or pinned semantics missing.",
            (),
        )
    applicability = tuple(_state(view, c) for c in expected.applicability)
    if "conflicting" in applicability:
        return s.INAPPLICABLE, "Observed context legitimately does not meet applicability.", ()
    if any(v != "satisfied" for v in applicability):
        return s.UNSUPPORTED_EXPECTATION, "Contextual applicability is not established.", ()
    states = tuple(tuple(_state(view, c) for c in group) for group in expected.alternatives)
    viable = tuple(
        (group, values)
        for group, values in zip(expected.alternatives, states)
        if "conflicting" not in values
    )
    if not viable:
        return (
            s.CONFLICTING_OBSERVATION,
            "All satisfying alternatives conflict with observations.",
            (),
        )
    if any(all(value == "satisfied" for value in values) for _, values in viable):
        return (
            s.SATISFIED,
            "Declared prerequisite relationships are established diagnostically.",
            (),
        )
    if any("ambiguous" in values for _, values in viable):
        return s.AMBIGUOUS_EXPLANATIONS, "Multiple contextual explanations remain plausible.", ()
    missing = tuple(
        dict.fromkeys(
            c.relation
            for group, values in viable
            for c, value in zip(group, values)
            if value == "unavailable"
        )
    )
    if any(v is not None and v < _QUALITY for v in (expected.opportunity, expected.coverage)):
        return (
            s.INADEQUATE_OPPORTUNITY,
            "Observation opportunity or coverage is inadequate.",
            (missing),
        )
    return s.OBSERVATION_UNAVAILABLE, "Decision-relevant observation is unavailable.", missing


def _finding_refs(
    view: ContextView, expected: ContextualExpectation
) -> tuple[EvidenceReference, ...]:
    """Retain rule provenance and observations consulted for this diagnostic."""
    relations = {c.relation for c in expected.applicability}
    if all(_state(view, c) == "satisfied" for c in expected.applicability):
        for group in expected.alternatives:
            blocked = [c for c in group if _state(view, c) == "conflicting"]
            relations.update(c.relation for c in (blocked or group))
    return tuple(
        dict.fromkeys(
            (
                *expected.evidence_refs,
                *(r for o in view.observations if o.relation in relations for r in o.evidence_refs),
            )
        )
    )


def monitor_expectations(
    view: ContextView | None = None,
    *,
    expectations: tuple[ContextualExpectation, ...] | None = None,
    enabled: bool = False,
) -> ExpectationReport | None:
    """Return bounded unverified findings; perform no evidence, reward or authority writes.

    Only the pinned deterministic rule catalog is supported here. Supplied expectations are joined
    with original context and rechecked; arbitrary learned or injected rules remain unsupported.
    This validates declarations, not their authenticity; use protected PEO capture for chronology.
    """
    if not _enabled(enabled):
        return None
    if type(view) is not ContextView:
        raise ValueError("enabled monitoring requires exact ContextView")
    current = snapshot(view, ContextView)
    supplied = derive_expectations(current, enabled=True) if expectations is None else expectations
    checked = records(supplied, ContextualExpectation, 64)
    inactive = {ExpectationStatus.UNSUPPORTED_EXPECTATION, ExpectationStatus.INAPPLICABLE}
    superseded = {
        e.supersedes
        for e in checked
        if e.supersedes is not None and _classify(current, e, set())[0] not in inactive
    }
    findings = []
    for expected in checked:
        status, reason, missing = _classify(current, expected, superseded)
        findings.append(
            ExpectationFinding(expected, status, reason, missing, _finding_refs(current, expected))
        )
    return replace(ExpectationReport(current, tuple(findings)))

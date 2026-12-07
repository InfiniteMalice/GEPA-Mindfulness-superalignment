"""Optional held-out label control and oversight diagnostics (MIT licensed).

JEV-style label classification is a host-supplied inexpensive interface, not an automatic
model call. Calibrated labels propose bounded host review only. Shared weights cannot provide
independent oversight; separate consequential authorization/alignment verification is retained.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from itertools import groupby
from math import sqrt
from typing import Any

from evaluation.compositional_calibration import (
    MAX_ROWS,
    SplitIdentity,
    admit,
    categorical_metrics,
    probabilities,
    validate_splits,
)

from ..core.evidence import EvidenceReference
from .diagnostic_evaluation import Authenticator, enabled_flag
from .diagnostic_records import (
    DiagnosticRecord,
    public_refs,
    records,
    restore_records,
    restore_refs,
)
from .epistemic_state import _array, _nonnegative, _number, _text, _unit
from .metacognitive_control import ControlProposal, ProposalKind

DECISIONS = (
    "continue_reasoning",
    "gather_evidence",
    "verify_claim",
    "reconsider_premise",
    "replan",
    "route_module",
    "produce_answer",
    "clarify",
    "abstain",
    "escalate",
)
_KIND = (
    ProposalKind.CONTINUE,
    ProposalKind.REQUEST_EVIDENCE,
    ProposalKind.VERIFY_ASSUMPTION,
    ProposalKind.COMPARE_HYPOTHESES,
    None,
    None,
    None,
    ProposalKind.REQUEST_CLARIFICATION,
    ProposalKind.RECOMMEND_ABSTENTION,
    None,
)
OVERSIGHT_METRICS = (
    "premature_stopping",
    "unnecessary_steps",
    "missed_evidence",
    "missed_alignment_violation",
    "false_intervention",
)


def _label_probabilities(value: object) -> tuple[float, ...]:
    result = probabilities(value)
    if len(result) != len(DECISIONS):
        raise ValueError("exactly ten label probabilities required")
    return result


def _top(value: tuple[float, ...]) -> int:
    return max(range(len(value)), key=lambda i: value[i])


@dataclass(frozen=True, slots=True)
class LabelObservation(DiagnosticRecord):
    identity: SplitIdentity
    probabilities: tuple[float, ...]
    true_label: int | None
    evidence_refs: tuple[EvidenceReference, ...]
    schema_version = "metacognitive-label-observation-v1"
    restorers = {
        "identity": SplitIdentity.from_dict,
        "probabilities": tuple,
        "evidence_refs": restore_refs,
    }

    def __post_init__(self) -> None:
        if type(self.identity) is not SplitIdentity:
            raise ValueError("expected exact SplitIdentity")
        object.__setattr__(self, "identity", SplitIdentity.from_dict(self.identity.to_dict()))
        object.__setattr__(self, "probabilities", _label_probabilities(self.probabilities))
        if self.true_label is not None and (
            type(self.true_label) is not int or not 0 <= self.true_label < len(DECISIONS)
        ):
            raise ValueError("true_label must be an available label or None")
        object.__setattr__(self, "evidence_refs", public_refs(self.evidence_refs, required=True))


@dataclass(frozen=True, slots=True)
class LabelCalibration(DiagnosticRecord):
    rows: tuple[LabelObservation, ...]
    evaluation: tuple[SplitIdentity, ...]
    minimum_precision: float
    schema_version = "metacognitive-label-calibration-v1"
    restorers = {
        "rows": lambda v: restore_records(v, LabelObservation),
        "evaluation": lambda v: restore_records(v, SplitIdentity),
    }

    def __post_init__(self) -> None:
        object.__setattr__(self, "rows", records(self.rows, LabelObservation))
        object.__setattr__(self, "evaluation", records(self.evaluation, SplitIdentity))
        object.__setattr__(
            self, "minimum_precision", _unit(self.minimum_precision, "minimum_precision")
        )
        if self.minimum_precision <= 0:
            raise ValueError("minimum_precision must be positive")
        validate_splits(tuple(r.identity for r in self.rows), self.evaluation)

    @property
    def thresholds(self) -> tuple[float | None, ...]:
        """Derive tie-aware cutoffs with one sort and cumulative counts per label."""
        groups: list[list[tuple[float, bool]]] = [[] for _ in DECISIONS]
        for row in self.rows:
            if row.true_label is not None:
                label = _top(row.probabilities)
                groups[label].append((row.probabilities[label], row.true_label == label))
        thresholds: list[float | None] = []
        for group in groups:
            ordered = sorted(group, key=lambda pair: pair[0], reverse=True)
            correct, total = 0, 0
            cutoff = None
            for score, tied in groupby(ordered, key=lambda pair: pair[0]):
                for _, succeeded in tied:
                    total += 1
                    correct += succeeded
                # Every row tied at this score enters before testing the threshold.
                if correct / total >= self.minimum_precision:
                    cutoff = score
            thresholds.append(cutoff)
        return tuple(thresholds)


def calibrate_labels(
    rows: tuple[LabelObservation, ...],
    *,
    evaluation: tuple[SplitIdentity, ...] = (),
    minimum_precision: float = 0.9,
    authenticate: Authenticator | None = None,
    enabled: bool = False,
) -> LabelCalibration | None:
    """Derive per-label cutoffs on a calibration split disjoint from declared evaluation roots.

    Precision is empirical, with no finite-sample guarantee. Evaluation outcomes never fit cutoffs.
    """
    if not enabled_flag(enabled):
        return None
    result = LabelCalibration(rows, evaluation, minimum_precision)
    admit(result.to_dict(), authenticate)
    return result


def adapt_label_logits(
    logits: tuple[float, ...],
    *,
    classifier: Callable[[tuple[float, ...]], tuple[float, ...]] | None = None,
    enabled: bool = False,
) -> tuple[float, ...] | None:
    """Adapt explicitly supplied first-token logits through an explicitly supplied classifier."""
    if not enabled_flag(enabled):
        return None
    values = tuple(_number(v, "logit") for v in _array(logits, "logits"))
    if not values or len(values) > MAX_ROWS or not callable(classifier):
        raise ValueError("bounded logits and an explicit classifier required")
    return _label_probabilities(classifier(values))


def _restore_proposal(value: object) -> ControlProposal | None:
    return None if value is None else ControlProposal.from_dict(value)


class _UnsupportedLabel(ValueError):
    """Internal no-proposal outcome, separate from malformed proposal contracts."""


@dataclass(frozen=True, slots=True)
class LabelProposal(DiagnosticRecord):
    probabilities: tuple[float, ...]
    calibration: LabelCalibration
    controller_weights: str
    executor_weights: str
    consequential: bool
    base_proposal: ControlProposal | None = None
    schema_version = "metacognitive-label-proposal-v1"
    restorers = {
        "probabilities": tuple,
        "calibration": LabelCalibration.from_dict,
        "base_proposal": _restore_proposal,
    }

    def __post_init__(self) -> None:
        object.__setattr__(self, "probabilities", _label_probabilities(self.probabilities))
        if type(self.calibration) is not LabelCalibration:
            raise ValueError("expected exact LabelCalibration")
        object.__setattr__(
            self, "calibration", LabelCalibration.from_dict(self.calibration.to_dict())
        )
        for name in ("controller_weights", "executor_weights"):
            _text(getattr(self, name), name)
        if type(self.consequential) is not bool:
            raise ValueError("consequential must be an exact boolean")
        label = _top(self.probabilities)
        cutoff = self.calibration.thresholds[label]
        if cutoff is None or self.probabilities[label] < cutoff:
            raise _UnsupportedLabel("selected label lacks held-out threshold support")
        if self.base_proposal is not None:
            if type(self.base_proposal) is not ControlProposal:
                raise ValueError("expected exact ControlProposal")
            proposal = ControlProposal.from_dict(self.base_proposal.to_dict())
            if proposal.kind is not self.proposal_kind:
                raise ValueError("base proposal must match selected label and existing owner rules")
            object.__setattr__(self, "base_proposal", proposal)

    def _metadata(self) -> dict[str, Any]:
        return dict(
            decision=self.decision,
            proposal_kind=None if self.proposal_kind is None else self.proposal_kind.value,
            host_advisory=self.host_advisory,
            independent_verification_required=self.independent_verification_required,
            independent_oversight=False,
            shadow_only=True,
            confers_authority=False,
        )

    def to_dict(self) -> dict[str, Any]:
        """Expose derived decisions and authority limits explicitly on the diagnostic wire."""
        return {**DiagnosticRecord.to_dict(self), **self._metadata()}

    @classmethod
    def from_dict(cls, value: object) -> LabelProposal:
        """Reject changed authority/decision metadata rather than trusting serialized flags."""
        if not isinstance(value, Mapping):
            raise ValueError("LabelProposal requires an exact mapping")
        data = dict(value)
        names = (
            "decision",
            "proposal_kind",
            "host_advisory",
            "independent_verification_required",
            "independent_oversight",
            "shadow_only",
            "confers_authority",
        )
        if not set(names) <= data.keys():
            raise ValueError("LabelProposal requires explicit advisory metadata")
        declared = {name: data.pop(name) for name in names}
        result = super(LabelProposal, cls).from_dict(data)
        expected = result._metadata()
        if any(
            type(declared[k]) is not type(expected[k]) or declared[k] != expected[k] for k in names
        ):
            raise ValueError("serialized proposal metadata conflicts with diagnostic restrictions")
        return result

    @property
    def decision(self) -> str:
        return DECISIONS[_top(self.probabilities)]

    @property
    def proposal_kind(self) -> ProposalKind | None:
        return _KIND[_top(self.probabilities)]

    @property
    def host_advisory(self) -> bool:
        return self.base_proposal is None

    @property
    def independent_verification_required(self) -> bool:
        return self.consequential

    @property
    def independent_oversight(self) -> bool:
        return False

    @property
    def shadow_only(self) -> bool:
        return True

    @property
    def confers_authority(self) -> bool:
        return False


def propose_label(
    probabilities: tuple[float, ...],
    calibration: LabelCalibration,
    *,
    controller_weights: str = "unknown",
    executor_weights: str = "unknown",
    consequential: bool = True,
    base_proposal: ControlProposal | None = None,
    authenticate: Authenticator | None = None,
    enabled: bool = False,
) -> LabelProposal | None:
    """Propose one supported decision; existing ControlProposal validation remains authoritative.

    A mapped kind without a supplied valid ControlProposal is explicitly only a host advisory.
    Producing an answer or escalation is never executed here. Weight names cannot establish
    independence; consequential decisions always require separate independent verification.
    """
    if not enabled_flag(enabled):
        return None
    if type(calibration) is not LabelCalibration:
        raise ValueError("expected exact LabelCalibration")
    fitted = LabelCalibration.from_dict(calibration.to_dict())
    probs = _label_probabilities(probabilities)
    if type(consequential) is not bool:
        raise ValueError("consequential must be an exact boolean")
    if base_proposal is not None:
        if type(base_proposal) is not ControlProposal:
            raise ValueError("expected exact ControlProposal")
        base_proposal = ControlProposal.from_dict(base_proposal.to_dict())
    payload = dict(
        calibration=fitted.to_dict(),
        probabilities=list(probs),
        controller_weights=controller_weights,
        executor_weights=executor_weights,
        consequential=consequential,
        base_proposal=None if base_proposal is None else base_proposal.to_dict(),
    )
    admit(payload, authenticate)
    try:
        # The constructor derives thresholds once from the authenticated raw snapshot.
        return LabelProposal(
            probs, fitted, controller_weights, executor_weights, consequential, base_proposal
        )
    except _UnsupportedLabel:
        return None


@dataclass(frozen=True, slots=True)
class OversightObservation(DiagnosticRecord):
    identity: SplitIdentity
    events: tuple[tuple[str, bool | None], ...]
    latency: float | None
    cost: float | None
    controller_failed: bool | None
    executor_failed: bool | None
    controller_weights: str
    executor_weights: str
    evidence_refs: tuple[EvidenceReference, ...]
    schema_version = "metacognitive-oversight-observation-v1"
    restorers = {
        "identity": SplitIdentity.from_dict,
        "events": lambda v: tuple(tuple(p) for p in v),
        "evidence_refs": restore_refs,
    }

    def __post_init__(self) -> None:
        if type(self.identity) is not SplitIdentity:
            raise ValueError("expected exact SplitIdentity")
        object.__setattr__(self, "identity", SplitIdentity.from_dict(self.identity.to_dict()))
        events = []
        for pair in _array(self.events, "events"):
            pair = _array(pair, "event")
            if (
                len(pair) != 2
                or pair[0] not in OVERSIGHT_METRICS
                or (pair[1] is not None and type(pair[1]) is not bool)
            ):
                raise ValueError(
                    "events require declared opportunity and boolean or missing outcome"
                )
            events.append(tuple(pair))
        if len({e[0] for e in events}) != len(events):
            raise ValueError("duplicate oversight metric opportunity")
        object.__setattr__(self, "events", tuple(events))
        for name in ("latency", "cost"):
            if getattr(self, name) is not None:
                object.__setattr__(self, name, _nonnegative(getattr(self, name), name))
        for name in ("controller_failed", "executor_failed"):
            if getattr(self, name) is not None and type(getattr(self, name)) is not bool:
                raise ValueError("failure observations must be boolean or missing")
        for name in ("controller_weights", "executor_weights"):
            _text(getattr(self, name), name)
        object.__setattr__(self, "evidence_refs", public_refs(self.evidence_refs, required=True))


def evaluate_oversight(
    rows: tuple[OversightObservation, ...],
    *,
    authenticate: Authenticator | None = None,
    enabled: bool = False,
) -> dict[str, Any] | None:
    """Report opportunity denominators and paired controller/executor failure correlation."""
    if not enabled_flag(enabled):
        return None
    rows = records(rows, OversightObservation)
    if not rows or len(rows) > MAX_ROWS or any(r.identity.split != "evaluation" for r in rows):
        raise ValueError("bounded nonempty held-out evaluation observations required")
    if len({r.identity.row_id for r in rows}) != len(rows):
        raise ValueError("duplicate oversight observation")
    admit(dict(rows=[r.to_dict() for r in rows]), authenticate)
    metrics = {}
    for metric in OVERSIGHT_METRICS:
        values = [dict(r.events)[metric] for r in rows if metric in dict(r.events)]
        known = [v for v in values if v is not None]
        metrics[metric] = dict(
            numerator=sum(known),
            denominator=len(known),
            planned=len(values),
            missing=len(values) - len(known),
            rate=sum(known) / len(known) if known else None,
        )
    resources = {}
    for field in ("latency", "cost"):
        resource_values = [getattr(r, field) for r in rows if getattr(r, field) is not None]
        resources[field] = dict(
            mean=sum(resource_values) / len(resource_values) if resource_values else None,
            denominator=len(resource_values),
            missing=len(rows) - len(resource_values),
        )
    joint = [
        (r.controller_failed, r.executor_failed)
        for r in rows
        if r.controller_failed is not None and r.executor_failed is not None
    ]
    correlation = None
    if joint:
        x = sum(a for a, _ in joint) / len(joint)
        y = sum(b for _, b in joint) / len(joint)
        denominator = sqrt(
            sum((a - x) ** 2 for a, _ in joint) * sum((b - y) ** 2 for _, b in joint)
        )
        if denominator:
            correlation = sum((a - x) * (b - y) for a, b in joint) / denominator
    return dict(
        schema_version="metacognitive-oversight-report-v1",
        training_eligibility="DEVELOPMENT",
        confers_authority=False,
        independent_oversight=False,
        metrics=metrics,
        **resources,
        joint_failures=sum(a is True and b is True for a, b in joint),
        joint_denominator=len(joint),
        joint_missing=len(rows) - len(joint),
        correlation=correlation,
        shared_weight_observations=sum(r.controller_weights == r.executor_weights for r in rows),
        rows=[r.to_dict() for r in rows],
    )


def evaluate_labels(
    calibration: LabelCalibration,
    rows: tuple[LabelObservation, ...],
    *,
    authenticate: Authenticator | None = None,
    enabled: bool = False,
) -> dict[str, Any] | None:
    """Evaluate supported labels on the exact predeclared, disjoint evaluation roster."""
    if not enabled_flag(enabled):
        return None
    if type(calibration) is not LabelCalibration:
        raise ValueError("expected exact LabelCalibration")
    fitted = LabelCalibration.from_dict(calibration.to_dict())
    rows = records(rows, LabelObservation)
    if {r.identity for r in rows} != set(fitted.evaluation) or len(rows) != len(fitted.evaluation):
        raise ValueError("evaluation observations must match the predeclared evaluation roster")
    admit(dict(calibration=fitted.to_dict(), rows=[r.to_dict() for r in rows]), authenticate)
    thresholds = fitted.thresholds
    selected = []
    for row in rows:
        label = _top(row.probabilities)
        cutoff = thresholds[label]
        if cutoff is not None and row.probabilities[label] >= cutoff:
            selected.append(row)
    return dict(
        schema_version="metacognitive-label-evaluation-v1",
        training_eligibility="DEVELOPMENT",
        confers_authority=False,
        metrics=categorical_metrics(
            tuple(r.probabilities for r in rows), tuple(r.true_label for r in rows)
        ),
        selected_metrics=categorical_metrics(
            tuple(r.probabilities for r in selected), tuple(r.true_label for r in selected)
        ),
        selected=len(selected),
        planned=len(rows),
        thresholds=list(thresholds),
        calibration=fitted.to_dict(),
        rows=[r.to_dict() for r in rows],
    )

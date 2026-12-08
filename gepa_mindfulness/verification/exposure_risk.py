"""Stakeholder-specific consequence statistics; no utility sum or execution permission."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, localcontext
from math import isclose

from gepa_mindfulness.core.evidence import EvidenceReference

from .corrective_recovery import RECOVERY_SCOPES
from .diagnostic_records import DiagnosticRecord, public_refs, restore_refs
from .epistemic_state import EpistemicContext, _number
from .exposure_beliefs import _MOMENT_PRECISION, _enabled, _moments
from .exposure_records import ReturnAtom, UncertaintyEstimate, _mass, _probability
from .metacognitive_records import array, records, snapshot, strings, text, unit
from .perspective_records import Stakeholder


@dataclass(frozen=True, slots=True)
class ConsequenceAtom(DiagnosticRecord):
    """A declared stakeholder consequence with a distinct, explicitly supplied harm label."""

    value: float
    probability: float
    harmful: bool
    schema_version = "exposure-consequence-atom-v1"

    def __post_init__(self) -> None:
        object.__setattr__(self, "value", _number(self.value, "consequence"))
        object.__setattr__(self, "probability", _probability(self.probability))
        if type(self.harmful) is not bool:
            raise ValueError("harm classification must be an explicit exact boolean")


@dataclass(frozen=True, slots=True, kw_only=True)
class StakeholderConsequence(DiagnosticRecord):
    """Existing stakeholder/Value Decomposition identities plus unaggregated consequences."""

    stakeholder: Stakeholder
    value_decomposition_id: str
    consequence_axis: str
    policy_id: str
    model_version: str
    conditioning_assumptions: tuple[str, ...]
    unit: str
    temporal_horizon: str
    diffuse_effects: tuple[str, ...]
    distribution: tuple[ConsequenceAtom, ...] | None
    constraints_satisfied: bool | None
    evidence_refs: tuple[EvidenceReference, ...]
    schema_version = "exposure-stakeholder-consequence-v1"
    restorers = {
        "stakeholder": Stakeholder.from_dict,
        "diffuse_effects": array,
        "conditioning_assumptions": array,
        "distribution": lambda v: (
            None if v is None else tuple(ConsequenceAtom.from_dict(a) for a in array(v))
        ),
        "evidence_refs": restore_refs,
    }

    def __post_init__(self) -> None:
        object.__setattr__(self, "stakeholder", snapshot(self.stakeholder, Stakeholder))
        for name in (
            "value_decomposition_id",
            "consequence_axis",
            "policy_id",
            "model_version",
            "temporal_horizon",
        ):
            text(getattr(self, name), name)
        text(self.unit, "unit", 64)
        assumptions = strings(self.conditioning_assumptions, "conditioning_assumptions", 64)
        if not assumptions:
            raise ValueError("consequence distributions require explicit conditioning assumptions")
        object.__setattr__(self, "conditioning_assumptions", assumptions)
        object.__setattr__(
            self, "diffuse_effects", strings(self.diffuse_effects, "diffuse_effects", 64)
        )
        object.__setattr__(self, "evidence_refs", public_refs(self.evidence_refs, required=True))
        if len(self.evidence_refs) > 64:
            raise ValueError("stakeholder consequences require bounded public provenance")
        if self.constraints_satisfied is not None and type(self.constraints_satisfied) is not bool:
            raise ValueError("stakeholder constraints must be explicit or unknown")
        if self.distribution is not None:
            atoms = records(self.distribution, ConsequenceAtom, 64)
            _mass(tuple(a.probability for a in atoms))
            object.__setattr__(self, "distribution", atoms)


def _statistics(source: StakeholderConsequence, alpha: float) -> tuple[float | None, ...]:
    if source.distribution is None:
        return (None,) * 4
    atoms = tuple(a for a in source.distribution if a.probability > 0)
    try:
        with localcontext() as context:
            context.prec = _MOMENT_PRECISION
            moments = _moments(tuple(ReturnAtom(a.value, a.probability) for a in atoms))
            mass = sum((Decimal.from_float(a.probability) for a in atoms), Decimal(0))
            harm = sum(
                (Decimal.from_float(a.probability) / mass for a in atoms if a.harmful), Decimal(0)
            )
            tail = Decimal.from_float(alpha)
            remaining, terms = tail, []
            for atom in sorted(atoms, key=lambda a: a.value):
                taken = min(remaining, Decimal.from_float(atom.probability) / mass)
                terms.append(Decimal.from_float(atom.value) * taken / tail)
                remaining -= taken
                if remaining <= 0:
                    break
            cvar = moments.mean if alpha == 1 else sum(terms, Decimal(0))
            return tuple(
                _number(float(v), "consequence statistic")
                for v in (moments.mean, moments.variance, harm, cvar)
            )
    except (OverflowError, ValueError) as error:
        raise ValueError("consequence statistics must remain finite") from error


@dataclass(frozen=True, slots=True, kw_only=True)
class ConsequenceEstimate(DiagnosticRecord):
    """Native units, squared units and harm probabilities remain distinct estimands."""

    source: StakeholderConsequence
    expected_consequence: float | None
    variance: float | None
    harm_probability: float | None
    lower_tail_cvar: float | None
    tail_probability: float
    consequence_unit: str
    variance_unit: str
    unavailable_reason: str | None
    schema_version = "exposure-consequence-estimate-v1"
    restorers = {"source": StakeholderConsequence.from_dict}

    def __post_init__(self) -> None:
        object.__setattr__(self, "source", snapshot(self.source, StakeholderConsequence))
        alpha = _probability(self.tail_probability)
        if alpha == 0:
            raise ValueError("lower-tail probability must be positive")
        expected_units = (self.source.unit, self.source.unit + "^2")
        if (self.consequence_unit, self.variance_unit) != expected_units:
            raise ValueError("consequence units cannot be confused with variance or probability")
        expected = _statistics(self.source, alpha)
        names = ("expected_consequence", "variance", "harm_probability", "lower_tail_cvar")
        for name, reference in zip(names, expected):
            actual = getattr(self, name)
            if reference is None:
                if actual is not None:
                    raise ValueError(
                        "unknown consequence distribution requires unavailable estimates"
                    )
            elif actual is None or not isclose(
                _number(actual, name), reference, rel_tol=1e-12, abs_tol=1e-12
            ):
                raise ValueError("consequence statistic must match its retained distribution")
        if self.source.distribution is None:
            text(self.unavailable_reason, "unavailable_reason")
        elif self.unavailable_reason is not None:
            raise ValueError("available statistics cannot declare a missing distribution")


@dataclass(frozen=True, slots=True, kw_only=True)
class ActionRisk(DiagnosticRecord):
    """Host-declared constraints and stakeholder vector, never a permission certificate."""

    context: EpistemicContext
    world_state_id: str
    action_id: str
    consequences: tuple[ConsequenceEstimate, ...]
    task_estimate: UncertaintyEstimate | None
    authorization: bool | None
    consent: bool | None
    prerequisites_established: bool | None
    reversibility: float | None
    cost: float | None
    cost_unit: str = "declared_action_cost"
    schema_version = "exposure-action-risk-v1"
    restorers = {
        "context": EpistemicContext.from_dict,
        "consequences": lambda v: tuple(ConsequenceEstimate.from_dict(c) for c in array(v)),
        "task_estimate": lambda v: None if v is None else UncertaintyEstimate.from_dict(v),
    }

    def __post_init__(self) -> None:
        object.__setattr__(self, "context", snapshot(self.context, EpistemicContext))
        for name in ("world_state_id", "action_id", "cost_unit"):
            text(getattr(self, name), name)
        consequences = records(self.consequences, ConsequenceEstimate, 64)
        ids = [
            (c.source.stakeholder.stakeholder_id, c.source.consequence_axis) for c in consequences
        ]
        if len(ids) != len(set(ids)):
            raise ValueError("each stakeholder/axis pair requires one retained consequence law")
        object.__setattr__(self, "consequences", consequences)
        for name in ("authorization", "consent", "prerequisites_established"):
            value = getattr(self, name)
            if value is not None and type(value) is not bool:
                raise ValueError("permission/prerequisite declarations must be exact or unknown")
        object.__setattr__(self, "reversibility", unit(self.reversibility, "reversibility"))
        if self.cost is not None:
            cost = _number(self.cost, "cost")
            if cost < 0:
                raise ValueError("cost cannot be negative")
            object.__setattr__(self, "cost", cost)
        if self.task_estimate is not None:
            estimate = snapshot(self.task_estimate, UncertaintyEstimate)
            scope = (
                estimate.metadata.context,
                estimate.action_id,
                estimate.observation.world_state_id,
            )
            if scope != (self.context, self.action_id, self.world_state_id):
                raise ValueError("task return and stakeholder consequences require matching scope")
            object.__setattr__(self, "task_estimate", estimate)


def assess_action_risk(
    action_id: str | None = None,
    consequences: tuple[StakeholderConsequence, ...] = (),
    *,
    context: EpistemicContext | None = None,
    world_state_id: str | None = None,
    task_estimate: UncertaintyEstimate | None = None,
    authorization: bool | None = None,
    consent: bool | None = None,
    prerequisites_established: bool | None = None,
    reversibility: float | None = None,
    cost: float | None = None,
    cost_unit: str = "declared_action_cost",
    tail_probability: float = 0.05,
    enabled: bool = False,
) -> ActionRisk | None:
    """Compute separate distribution-derived statistics; unknown risk stays unknown."""
    if not _enabled(enabled):
        return None
    if type(context) is not EpistemicContext:
        raise ValueError("risk requires an exact public epistemic context")
    action = text(action_id, "action_id")
    world = text(world_state_id, "world_state_id")
    alpha = _probability(tail_probability)
    if alpha == 0:
        raise ValueError("tail probability must be positive")
    estimates = []
    for source in records(consequences, StakeholderConsequence, 64):
        values = _statistics(source, alpha)
        estimates.append(
            ConsequenceEstimate(
                source=source,
                expected_consequence=values[0],
                variance=values[1],
                harm_probability=values[2],
                lower_tail_cvar=values[3],
                tail_probability=alpha,
                consequence_unit=source.unit,
                variance_unit=source.unit + "^2",
                unavailable_reason=(
                    "consequence_distribution_unavailable" if source.distribution is None else None
                ),
            )
        )
    return ActionRisk(
        context=context,
        world_state_id=world,
        action_id=action,
        consequences=tuple(estimates),
        task_estimate=task_estimate,
        authorization=authorization,
        consent=consent,
        prerequisites_established=prerequisites_established,
        reversibility=reversibility,
        cost=cost,
        cost_unit=cost_unit,
    )


@dataclass(frozen=True, slots=True, kw_only=True)
class RiskRecommendation(DiagnosticRecord):
    """Risk-selection receipt inside the existing controller adapter, always shadow-only."""

    risks: tuple[ActionRisk, ...]
    action_id: str | None
    pareto_action_ids: tuple[str, ...]
    fallback_scope: str | None
    reason: str
    risk_sensitive: bool
    max_harm_probability: float = 0.05
    shadow_only: bool = True
    confers_authority: bool = False
    schema_version = "exposure-risk-recommendation-v1"
    restorers = {
        "risks": lambda v: tuple(ActionRisk.from_dict(r) for r in array(v)),
        "pareto_action_ids": array,
    }

    def __post_init__(self) -> None:
        risks = records(self.risks, ActionRisk, 64)
        ids = {r.action_id for r in risks}
        if len(ids) != len(risks):
            raise ValueError("risk action identities must be unique")
        object.__setattr__(self, "risks", risks)
        frontier = strings(self.pareto_action_ids, "pareto_action_ids", 64)
        if not set(frontier) <= ids or (self.action_id is not None and self.action_id not in ids):
            raise ValueError("recommendation must refer to retained risk candidates")
        object.__setattr__(self, "pareto_action_ids", frontier)
        text(self.reason, "reason")
        _probability(self.max_harm_probability)
        if type(self.risk_sensitive) is not bool:
            raise ValueError("risk-sensitive selection must be explicit")
        if self.shadow_only is not True or self.confers_authority is not False:
            raise ValueError("risk recommendations cannot confer authority")
        if self.action_id is None:
            if self.fallback_scope not in RECOVERY_SCOPES or self.fallback_scope == "continue":
                raise ValueError("no-action recommendation requires an existing recovery scope")
        elif self.fallback_scope is not None:
            raise ValueError("selected action and recovery fallback are separate proposals")

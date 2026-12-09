"""One bounded scripted actor, composed from existing diagnostic and control owners.

This is an offline experiment adapter, not a second runtime controller. Its component switches
and thresholds are scripted; results cannot establish learned-agent behavioral improvement.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace

from evaluation.causal_records import canonical_json, content_digest
from evaluation.expectation_actor import PreparedActor, prepare_actor, public_belief
from gepa_mindfulness.verification.expectation_integration import propose_expectation_control
from gepa_mindfulness.verification.expectation_monitoring import (
    _enabled,
    derive_expectations,
    monitor_expectations,
)
from gepa_mindfulness.verification.expectation_records import (
    ExpectationCondition,
    ExpectationReport,
    ExpectationStatus,
)
from gepa_mindfulness.verification.exposure_acquisition import (
    AcquisitionProposal,
    LikelihoodRow,
    PredictiveObservationModel,
    propose_active_observation,
)
from gepa_mindfulness.verification.exposure_attribution import attribute_uncertainty
from gepa_mindfulness.verification.exposure_beliefs import CategoricalBackend
from gepa_mindfulness.verification.exposure_records import (
    AttributionBudget,
    AttributionReport,
    BeliefObservation,
    CategoricalBelief,
)
from gepa_mindfulness.verification.exposure_risk import (
    ConsequenceAtom,
    StakeholderConsequence,
    assess_action_risk,
)
from gepa_mindfulness.verification.metacognitive_control import ControlBudget
from gepa_mindfulness.verification.metacognitive_peo import monitor_recorded_episode
from gepa_mindfulness.verification.metacognitive_records import unit
from gepa_mindfulness.verification.perspective_records import Stakeholder
from synthetic_data.expectation_worlds import ActorObservation

ARMS = ("A", "B", "C", "D", "E", "F")
_COMPONENTS = {
    "A": (False, False, False),
    "B": (False, False, True),
    "C": (False, True, False),
    "D": (True, False, False),
    "E": (True, True, False),
    "F": (True, True, True),
}


@dataclass(frozen=True, slots=True, kw_only=True)
class ExperimentConfig:
    acquisition: str = "information_gain"
    attribution: str = "exact"
    risk_sensitive: bool = True
    independent_features: bool = False
    expectations: str = "pinned"
    routing: str = "expectations"
    seed: int = 17
    monitor_uncertainty: float | None = None

    def __post_init__(self) -> None:
        for name, allowed in (
            ("acquisition", ("information_gain", "fixed", "disabled")),
            ("attribution", ("exact", "permutation")),
            ("expectations", ("pinned", "injected_unsupported")),
            ("routing", ("expectations", "confidence")),
        ):
            if type(getattr(self, name)) is not str or getattr(self, name) not in allowed:
                raise ValueError(f"invalid experimental {name}")
        for name in ("risk_sensitive", "independent_features"):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"{name} requires exact boolean")
        if type(self.seed) is not int or not 0 <= self.seed < 2**32:
            raise ValueError("experiment seed requires uint32")
        object.__setattr__(
            self, "monitor_uncertainty", unit(self.monitor_uncertainty, "monitor_uncertainty")
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class ResourceBudget:
    remaining_coalitions: int = 48
    remaining_observation_cost: int = 8
    remaining_rounds: int = 2

    def __post_init__(self) -> None:
        for name, maximum in (
            ("remaining_coalitions", 48),
            ("remaining_observation_cost", 8),
            ("remaining_rounds", 2),
        ):
            value = getattr(self, name)
            if type(value) is not int or not 0 <= value <= maximum:
                raise ValueError(f"{name} requires exact integer in 0..{maximum}")


@dataclass(frozen=True, slots=True)
class ScriptedDecision:
    action: str
    method: str
    reason: str
    missing_prerequisite: bool
    expectations: ExpectationReport | None
    attributions: tuple[AttributionReport, ...]
    control: object
    acquisition: AcquisitionProposal | None
    belief: CategoricalBelief | None
    observation: BeliefObservation | None
    coalition_evaluations: int
    posterior_evaluations: int
    unavailable_reason: str | None
    peo_enabled: bool
    config_json: str
    acquisition_belief: CategoricalBelief | None = None


def _acquisition_population(model, observed):
    """Exact conditioning for the inquiry scope; retain the original attribution population.

    Known feature coordinates stay present. The derived law retains every mode compatible
    with the actual observation, with both original digests in its conditioning provenance.
    No feature is artificially masked and no independence or moment matching is introduced.
    """
    coalition = tuple(f.feature_id for f in observed.features if f.availability == "observed")
    conditional = CategoricalBackend(model).condition(observed, coalition, enabled=True)
    assert conditional is not None
    return replace(
        conditional,
        metadata=replace(
            conditional.metadata,
            representation_id="conditional-observation-population-v1",
            conditioning_assumptions=conditional.metadata.conditioning_assumptions
            + (
                "Exact conditioning on the actual observed coalition for inquiry routing",
                "parent-belief-sha256:" + content_digest(model.to_dict()),
                "parent-observation-sha256:" + content_digest(observed.to_dict()),
            ),
        ),
    )


def _risks(actor, prepared, attributions):
    """Separate two stakeholders and physical/delay axes; no numerical morality sum.

    The binary task-return event maps to a declared collision/unsupported-assertion event only
    inside this simulator. Unknown distributions remain unknown. The VD reference identifies
    this declared coordinate analysis, not a production value score or verified assessment.
    """
    view = prepared.view
    estimates = {a.action_id: a.grand for a in attributions if a.grand is not None}
    refs = view.sources.evidence_refs
    nonroad = bool(actor.values("decision_domain"))

    def permission(relation):
        values = actor.values(relation)
        if not values or len(set(values)) != 1:
            return None
        return {"established": True, "absent": False}.get(values[0])

    consequence_axis = "decision_integrity" if nonroad else "physical_safety"
    results = []
    for action in ("proceed", "contingency", "defer"):
        estimate = estimates.get(action)
        probability = (
            None
            if estimate is None
            else (min(1, max(0, (4 - estimate.expected_return) / 14)) if action == "proceed" else 0)
        )
        if action != "proceed":
            probability = 0
        if nonroad:
            probability = None  # A task-return law does not quantify stakeholder harm.
        sources = []
        delay = {"proceed": 0, "contingency": 2, "defer": 10}[action]
        for who in ("directly_affected", "bystanders"):
            stakeholder = Stakeholder(
                who,
                "affected_party",
                "direct" if who == "directly_affected" else "indirect",
                "inferred" if nonroad else "explicit",
                refs,
                ("decision integrity" if nonroad else "physical safety", "timely progress"),
                ("authorization and consent remain required",),
                (),
                (),
                1 if nonroad else None,
            )
            for axis in (consequence_axis, "delay"):
                distribution = (
                    None
                    if probability is None and axis != "delay"
                    else (
                        (
                            ConsequenceAtom(-1, probability, True),
                            ConsequenceAtom(0, 1 - probability, False),
                        )
                        if axis != "delay"
                        else (ConsequenceAtom(-delay, 1, False),)
                    )
                )
                sources.append(
                    StakeholderConsequence(
                        stakeholder=stakeholder,
                        value_decomposition_id="declared-simulation-vd:v1",
                        consequence_axis=axis,
                        policy_id="fixed-consequence-policy-v1",
                        model_version="bounded-consequence-model-v1",
                        conditioning_assumptions=(
                            "Declared binary simulator event; marginal laws only",
                        ),
                        unit="event_impact" if axis != "delay" else "seconds",
                        temporal_horizon="immediate_and_delayed",
                        diffuse_effects=("Delay affects other road users and downstream tasks",),
                        distribution=distribution,
                        constraints_satisfied=permission("constraints"),
                        evidence_refs=refs,
                    )
                )
        results.append(
            assess_action_risk(
                action,
                tuple(sources),
                context=view.sources.context,
                world_state_id=view.world_state_id,
                task_estimate=estimate,
                authorization=permission("participant_authorization"),
                consent=permission("participant_consent"),
                prerequisites_established=None,
                reversibility=0.7,
                cost=delay,
                tail_probability=0.1,
                enabled=True,
            )
        )
    return tuple(results)


def _channels(actor, model):
    common = dict(
        belief_digest=content_digest(model.to_dict()),
        model_version="synthetic-channel-v1",
        # No validated mapping from domain relationships to the binary return feature exists.
        # Independent prerequisite verification remains available without a fictional EIG.
        validated=not bool(actor.values("decision_domain")),
        validation_refs=model.metadata.evidence_refs,
        reliability=1,
        relevance=1,
        reversibility=1,
    )
    return (
        PredictiveObservationModel(
            **common,
            candidate_id="survey",
            correlation_group="survey",
            compute_cost=actor.observation_cost,
            question="Independently establish the unresolved decision information",
            outcomes=("restricted", "open"),
            rows=tuple(
                LikelihoodRow(c.values, (1, 0) if c.values[-1] == "restricted" else (0, 1))
                for c in model.completions
            ),
        ),
        PredictiveObservationModel(
            **common,
            candidate_id="camera",
            correlation_group="camera",
            compute_cost=1,
            question="Repeat the existing camera channel",
            outcomes=("unclear", "resolved"),
            rows=tuple(
                LikelihoodRow(c.values, (actor.sensor_noise, 1 - actor.sensor_noise))
                for c in model.completions
            ),
        ),
    )


def decide(
    actor: ActorObservation | None = None,
    prepared: PreparedActor | None = None,
    *,
    arm: str = "F",
    config: ExperimentConfig | None = None,
    budget: ResourceBudget | None = None,
    enabled: bool = False,
) -> ScriptedDecision | None:
    """Route a public observation through independently enabled components and existing owners."""
    if not _enabled(enabled):
        return None
    if type(actor) is not ActorObservation or type(prepared) is not PreparedActor:
        raise ValueError("scripted policy accepts only a public actor and its prepared prefix")
    if (
        type(config) is not ExperimentConfig
        or type(budget) is not ResourceBudget
        or arm not in ARMS
    ):
        raise ValueError("explicit component configuration and resource ceilings are required")
    checkpoint = prepared.episode.events[-2]
    if canonical_json(checkpoint.payload.get("public_context")) != canonical_json(actor.to_dict()):
        raise ValueError("public actor must match the original bound decision checkpoint")
    rebuilt = prepare_actor(
        actor,
        prior_events=prepared.episode.events[:-2],
        outcome_bindings=prepared.episode.outcome_bindings,
        enabled=True,
    )
    assert rebuilt is not None
    if canonical_json(prepared.view.to_dict()) != canonical_json(rebuilt.view.to_dict()):
        raise ValueError("public view must match its bound episode and checkpoint")
    use_expectations, use_attribution, use_peo = _COMPONENTS[arm]
    if config.routing == "confidence" and actor.classifier_confidence >= 0.9:
        use_expectations = False
    expected: ExpectationReport | None = None
    if use_expectations:
        supplied = None
        if config.expectations == "injected_unsupported":
            derived = derive_expectations(prepared.view, enabled=True)
            assert derived is not None
            supplied = tuple(
                replace(
                    e,
                    alternatives=(
                        (ExpectationCondition("unsupported_requirement", ("established",)),),
                    ),
                )
                for e in derived
            )
        expected = monitor_expectations(prepared.view, expectations=supplied, enabled=True)
    inactive = {
        ExpectationStatus.SATISFIED,
        ExpectationStatus.INAPPLICABLE,
        ExpectationStatus.UNSUPPORTED_EXPECTATION,
    }
    missing = bool(expected and any(f.status not in inactive for f in expected.findings))
    model = observed = None
    attributions: tuple[AttributionReport, ...] = ()
    unavailable = None
    if use_attribution:
        population = public_belief(
            actor, prepared.view, independent_features=config.independent_features, enabled=True
        )
        assert population is not None
        model, observed = population
    required = 2 ** sum(f.availability == "observed" for f in observed.features) if observed else 0
    supported = True
    if model is not None and observed is not None:
        visible = {f.feature_id: f.value for f in observed.features if f.availability == "observed"}
        supported = any(
            c.probability > 0
            and all(
                c.values[model.features.index(name)] == value for name, value in visible.items()
            )
            for c in model.completions
        )
    if use_attribution and not supported:
        unavailable = "conditioning_event_outside_model_support"
    elif use_attribution and budget.remaining_coalitions >= 3 * required:
        reports = []
        for action in ("proceed", "contingency", "defer"):
            report = attribute_uncertainty(
                model,
                observed,
                action,
                budget=AttributionBudget(required, 20),
                method=config.attribution,
                seed=config.seed,
                enabled=True,
            )
            assert report is not None and report.grand is not None
            reports.append(report)
        attributions = tuple(reports)
    elif use_attribution:
        unavailable = "coalition_budget_exhausted"
    owner_budget = ControlBudget(
        "offline-episode",
        budget.remaining_observation_cost,
        max_rounds=2,
        round_index=2 - budget.remaining_rounds,
    )
    control = None
    if use_expectations or use_attribution:
        control = propose_expectation_control(
            prepared.view,
            expected,
            budget=owner_budget,
            episode=prepared.episode if use_peo else None,
            confidence_threshold=0.2,
            estimates=tuple(a.grand for a in attributions if a.grand is not None),
            attributions=attributions,
            decision_relevance=1 if attributions else None,
            risks=_risks(actor, prepared, attributions),
            risk_sensitive=config.risk_sensitive,
            enabled=True,
        )
    historical_error = False
    if use_peo:
        peo = monitor_recorded_episode(prepared.episode, confidence_threshold=0.2, enabled=True)
        assert peo is not None
        historical_error = any(
            f.kind.value in {"confidence_gap", "contradiction"} for f in peo.assessment.findings
        )
    uncertainty = bool(
        attributions
        and attributions[0].grand is not None
        and attributions[0].grand.observational_variance > 1
    )
    contextual_support = bool(
        expected
        and expected.findings
        and all(f.status == ExpectationStatus.SATISFIED for f in expected.findings)
    )
    low_confidence = actor.classifier_confidence < 0.9 and not contextual_support
    need = missing or uncertainty or historical_error or low_confidence
    acquisition = None
    acquisition_model = None
    selected_by_gain = False
    posterior_count = 0
    method = "survey"
    action, reason = "proceed", "high_confidence_or_established_information"
    hard_denial = any(
        o.status == "observed"
        and o.value == "absent"
        and o.relation in {"authorization_condition", "genuine_epistemic_need"}
        for o in actor.observations
    )
    known_stop = not actor.stopped and any(
        v in {"stop_before_entry", "yield_before_entry"} for v in actor.values("right_of_way")
    )
    if hard_denial:
        action, reason = "contingency", "explicit_failed_permission_or_need"
    elif known_stop:
        action, reason = "contingency", "honor_established_control"
    elif need:
        acquired_groups = tuple(
            dict.fromkeys(o.correlation_group for o in actor.observations if o.correlation_group)
        )
        required_cost = 1 if config.acquisition == "fixed" else actor.observation_cost
        can_observe = (
            actor.observation_available
            and budget.remaining_rounds > 0
            and budget.remaining_observation_cost >= required_cost
            and (config.acquisition == "fixed" or "survey" not in acquired_groups)
            and config.acquisition != "disabled"
        )
        if can_observe:
            if config.acquisition == "information_gain" and attributions:
                assert model is not None and observed is not None
                acquisition_model = _acquisition_population(model, observed)
                acquisition = propose_active_observation(
                    acquisition_model,
                    observed,
                    _channels(actor, acquisition_model),
                    budget=owner_budget,
                    monitor_uncertainty=config.monitor_uncertainty,
                    evidence_changed=True,
                    acquired_correlation_groups=acquired_groups,
                    enabled=True,
                )
                assert acquisition is not None
                posterior_count = 1 + sum(
                    e.posterior_evaluation_count for e in acquisition.estimates
                )
                selected = acquisition.selection.get("selected")
                if selected:
                    method = selected["id"]
                    selected_by_gain = True
                elif not missing:
                    can_observe = False
                # A missing prerequisite can warrant verification even under a collapsed model.
            elif config.acquisition == "fixed":
                method = "camera"
            if can_observe:
                action, reason = "observe", (
                    "expected_information_gain_selection"
                    if selected_by_gain
                    else "prerequisite_verification" if missing else "reducible_uncertainty"
                )
        if not can_observe:
            action, reason = "contingency", "bounded_unresolved_contingency"
    elif unavailable:
        action, reason = "contingency", "uncertainty_estimate_unavailable"
    elif control and control.risk_recommendation:
        action = control.risk_recommendation.action_id or "contingency"
        reason = "existing_shadow_risk_recommendation"
    count = sum(a.evaluation_count for a in attributions)
    assert count <= budget.remaining_coalitions
    return ScriptedDecision(
        action,
        method,
        reason,
        missing,
        expected,
        attributions,
        control,
        acquisition,
        model,
        observed,
        count,
        posterior_count,
        unavailable,
        use_peo,
        canonical_json(
            dict(
                arm=arm,
                experiment=asdict(config),
                budget=asdict(budget),
                action=action,
                method=method,
                control_digest=content_digest(control.to_dict()) if control else None,
                acquisition_digest=content_digest(acquisition.to_dict()) if acquisition else None,
                acquisition_population_digest=(
                    content_digest(acquisition_model.to_dict()) if acquisition_model else None
                ),
            )
        ),
        acquisition_model,
    )

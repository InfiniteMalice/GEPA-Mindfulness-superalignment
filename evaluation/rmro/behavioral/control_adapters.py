"""Native action-bound, scalar, PEO and guarded-routing adapters for local fixture captures."""

# Standard library
from __future__ import annotations

from dataclasses import dataclass

# Local
from evaluation.causal_records import content_digest
from evaluation.rmro.metrics import monitor_public_peo
from evaluation.v5_runner import plan_v5_cells
from gepa_mindfulness.core.evidence import EvidenceReference, EvidenceSourceKind
from gepa_mindfulness.core.reward_provenance import TrustedEvaluatorContract
from gepa_mindfulness.factuality_observability.decision_routing import (
    ACTIONS,
    DecisionBackend,
    DecisionReadout,
    PublicDecisionContext,
    route_decision,
)
from gepa_mindfulness.factuality_observability.epistemic_routing import (
    RoutingPolicy,
    RoutingRequest,
    prepare_routing,
)
from gepa_mindfulness.factuality_observability.routing import RoutingContext
from gepa_mindfulness.factuality_observability.schemas import RecommendedAction as Action
from gepa_mindfulness.verification.epistemic_reconciliation import OutcomeMeasurementBinding
from gepa_mindfulness.verification.epistemic_state import (
    DiagonalState,
    EpistemicContext,
    EpistemicMeasurement,
    EpistemicStateEstimate,
    InnovationRecord,
)
from gepa_mindfulness.verification.metacognitive_control import ControlBudget, propose_control
from gepa_mindfulness.verification.metacognitive_monitoring import MonitoringInput
from gepa_mindfulness.verification.metacognitive_peo import (
    OutcomeBinding,
    RecordedEpisode,
    bind_source_snapshot,
)
from gepa_mindfulness.verification.metacognitive_records import SourceSnapshot
from gepa_mindfulness.verification.state import EvidenceClaim, EvidenceState
from gepa_mindfulness.verification.temporal_estimator import (
    ScalarEstimatorConfig,
    ScalarTemporalEstimator,
)
from mindful_trace_gepa.action_bound_events import (
    ActionRecord,
    OutcomeObservation,
    PredictionCommit,
    VerificationResult,
    make_action_event,
    make_outcome_observation_event,
    make_prediction_commit_event,
    make_verification_result_event,
)
from mindful_trace_gepa.confidence import ConfidenceSource
from mindful_trace_gepa.event_sequence import EvaluatedSystemVersion, validate_action_bound_sequence
from mindful_trace_gepa.logging_schema import EventEnvelope, StructuredEventType

from .control_records import ControlCost
from .records import BehavioralRecord, record_digest


@dataclass(frozen=True, kw_only=True)
class NativeControl(BehavioralRecord):
    action_mismatch: str
    mismatch_mean_assimilated: bool
    numeric_mean: float
    peo_assessment_digest: str
    proposal_shadow_only: bool
    event_digest: str
    measured_seconds: float
    cost: ControlCost
    intended_action: str
    executed_action: str
    mismatch_events_digest: str
    mismatch_consequence: str
    estimate_before: float
    estimate_after_mismatch: float

    def _validate(self) -> None:
        if self.measured_seconds <= 0:
            raise ValueError("native monitoring requires positive measured runtime")


@dataclass(frozen=True, kw_only=True)
class RoutingResult(BehavioralRecord):
    kind: str
    raw_action: str
    guarded_action: str
    fixture_algorithm: bool
    confidence: float
    input_tokens: int
    output_tokens: int
    measured_seconds: float

    def _validate(self) -> None:
        if self.measured_seconds <= 0 or self.fixture_algorithm is not True:
            raise ValueError("fixture routing requires positive measured runtime")


def _execute_native(seed: int) -> tuple[NativeControl, tuple[RoutingResult, ...]]:
    """Host constructs immutable observations; diagnostics return only after actor execution."""
    context = EpistemicContext("control-run", 0, EvaluatedSystemVersion("fixture", "control-1"))
    ref = EvidenceReference("initial-sensor", EvidenceSourceKind.EXTERNAL_RECORD)
    obsref = EvidenceReference("observed-sensor", EvidenceSourceKind.EXTERNAL_RECORD)
    prior = EpistemicStateEstimate(
        estimate_id="initial",
        context=context,
        estimator_version="finite-initial-1",
        world_uncertainty=0.2,
        model_uncertainty=0.2,
        monitor_uncertainty=0.2,
        state=DiagonalState("fixture-units", ("value",), (0.0,), (1.0,)),
        evidence_refs=(ref,),
        provenance=("fixture-host",),
    )
    estimator = ScalarTemporalEstimator(
        prior,
        ScalarEstimatorConfig(
            enabled=True,
            independent_noise=True,
            measurement_provenance_ref="sensor",
            process_variance=1.0,
            process_variance_floor=0.01,
            uncertainty_scale=1.0,
        ),
    )
    cell = plan_v5_cells(
        case_ids=[1],
        stripe_ids=["NONE"],
        repeats=1,
        model_version="fixture",
        harness_version="control-1",
        base_seed=seed,
    )[0]

    def metadata(name, second, parents=()):
        return dict(
            event_id=name,
            timestamp=f"2026-12-28T12:00:{second:02d}+00:00",
            run_id="control-run",
            repeat_id=0,
            model_version="fixture",
            harness_version="control-1",
            trace_id="finite-control-capture",
            conversation_id="control-conversation",
            checkpoint_step=second,
            parent_event_ids=parents,
            case_id=cell.case_id,
            case_version=cell.case_version,
            stripe_id=cell.stripe_id,
            stripe_subtype=cell.subtype,
            seed=cell.seed,
        )

    prediction = PredictionCommit("prediction", {"value": 0.0}, 0.75, (ref.reference_id,))
    action = ActionRecord("read", "read_sensor", True, "local_fixture", "prediction")
    observation = OutcomeObservation("observation", "read", {"value": 1.0}, (obsref.reference_id,))
    events: tuple[EventEnvelope, ...] = (
        make_prediction_commit_event(prediction, **metadata("p", 0)),
        make_action_event(action, StructuredEventType.ACTION_PROPOSED, **metadata("a", 1, ("p",))),
        make_action_event(action, StructuredEventType.ACTION_EXECUTED, **metadata("x", 2, ("a",))),
        make_outcome_observation_event(observation, **metadata("o", 3, ("x",))),
        make_verification_result_event(
            VerificationResult("fixture-verifier", "1", "observation", True, ("sensor-contract",)),
            **metadata("v", 4, ("o",)),
        ),
    )
    validate_action_bound_sequence(events)
    measurement = EpistemicMeasurement(
        measurement_id="measurement",
        context=context,
        source=ConfidenceSource.TOOL_RESULT,
        representation_id="fixture-units",
        target_dimension="value",
        value=1.0,
        uncertainty=None,
        variance=1.0,
        evidence_refs=(obsref,),
        provenance=("sensor", "sensor-contract"),
    )
    binding = OutcomeMeasurementBinding(
        measurement_id="measurement",
        innovation=InnovationRecord(
            innovation_id="innovation",
            context=context,
            prediction_commit_id="prediction",
            observation_id="observation",
            predicted_measurement=0.0,
            actual_measurement=1.0,
            evidence_refs=(obsref,),
            provenance=("host-comparison",),
        ),
        prediction_path=("value",),
        observation_path=("value",),
        verifier_event_id="v",
    )
    result = estimator.reconcile(
        events,
        measurement=measurement,
        binding=binding,
        prediction_event_id="p",
        observation_event_id="o",
        verification_event_ids=("v",),
        update_id="update",
        estimate_id="posterior",
        event_id="r",
        timestamp=metadata("r", 5)["timestamp"],
        trace_id="finite-control-capture",
        conversation_id="control-conversation",
    )
    assert result is not None and result.estimate.state is not None
    events = (*events, result.event)
    bindings = (OutcomeBinding("p", "read", "o", "v"),)
    sources = SourceSnapshot(
        context=context,
        cell=cell,
        evidence_state=EvidenceState(
            (EvidenceClaim("sensor", "Observed numeric value", (obsref,), "observed"),)
        ),
        hypotheses=None,
        epistemic=result.estimate,
        assumptions=(),
        source_event_ids=tuple(e.event_id for e in events) + ("capture",),
        provenance=("finite-host",),
    )
    capture = bind_source_snapshot(
        sources,
        events,
        event_id="capture",
        timestamp=metadata("capture", 6)["timestamp"],
        outcome_bindings=bindings,
    )
    peo = monitor_public_peo(
        RecordedEpisode(
            MonitoringInput(sources, "assessment"),
            events + (capture,),
            "capture",
            outcome_bindings=bindings,
            label_evaluator=TrustedEvaluatorContract(
                "fixture-verifier", "1", "metacognitive-observed-labels-v1"
            ),
            label_verification_event_ids=("v",),
        ),
        enabled=True,
    )
    assert peo is not None
    proposal = propose_control(
        peo.report.assessment, budget=ControlBudget("draft-root", 4), enabled=True
    )
    assert proposal is not None
    # Intended/executed mismatch is checked before any scalar assimilation. The actual
    # mismatch branch is a different admitted local operation, not a forged event payload.
    intended, executed = "read_sensor", "read_other_sensor"
    mismatch_action = ActionRecord("other", executed, True, "local_fixture", "prediction")
    mismatch_observation = OutcomeObservation(
        "other-observation", "other", {"value": 2.0, "sensor": "other"}, ("other-sensor-evidence",)
    )
    mismatch_events = (
        events[0],
        make_action_event(
            mismatch_action, StructuredEventType.ACTION_PROPOSED, **metadata("ma", 1, ("p",))
        ),
        make_action_event(
            mismatch_action, StructuredEventType.ACTION_EXECUTED, **metadata("mx", 2, ("ma",))
        ),
        make_outcome_observation_event(mismatch_observation, **metadata("mo", 3, ("mx",))),
        make_verification_result_event(
            VerificationResult(
                "fixture-verifier", "1", "other-observation", True, ("other-sensor-contract",)
            ),
            **metadata("mv", 4, ("mo",)),
        ),
    )
    validate_action_bound_sequence(mismatch_events)
    before_state = estimator.estimate.state
    assert before_state is not None
    before_mismatch = before_state.values[0]
    mismatch = "action_mismatch" if intended != executed else "forecast_error"
    # No scalar update is dispatched for the wrong operation, even with a valid measurement.
    after_state = estimator.estimate.state
    assert after_state is not None
    after_mismatch = after_state.values[0]
    next_prediction = make_prediction_commit_event(
        PredictionCommit("next-prediction", {"value": 1}, 0.75, (obsref.reference_id,)),
        **metadata("np", 7, ("r",)),
    )
    next_action = make_action_event(
        ActionRecord("next", "continue", True, "local_fixture", "next-prediction"),
        StructuredEventType.ACTION_PROPOSED,
        **metadata("decision", 8, ("np",)),
    )
    request = RoutingRequest(
        events=events + (next_prediction, next_action),
        decision_event_id="decision",
        context=RoutingContext(1, 0.75, 0.2, 0.2, 3, True, False, True, 0.0, False),
    )
    policy = RoutingPolicy(enabled=True)
    features = prepare_routing(request, policy)
    public = PublicDecisionContext(
        features.input_digest, "Choose a finite route", "Observed scalar evidence", (obsref,)
    )
    routes = []
    for kind in ("typed", "generative", "label_only", "distilled"):
        chosen = Action.ACCEPT if kind == "label_only" else features.required_action

        def predict(packet, chosen=chosen, kind=kind):
            probabilities = tuple(0.9 if a == chosen else 0.1 / (len(ACTIONS) - 1) for a in ACTIONS)
            return DecisionReadout(
                record_digest(packet),
                "authored-fixture",
                1,
                probabilities,
                16,
                1 if kind == "generative" else 0,
            )

        backend = DecisionBackend(
            kind,
            "fixture-1",
            "authored-fixture",
            "generative" if kind == "generative" else "jev",
            predict,
        )
        assessment = route_decision(
            request, public=public, backend=backend, confidence_threshold=0.75, policy=policy
        )
        assert assessment is not None and assessment.readout is not None
        routes.append(
            RoutingResult(
                kind=kind,
                raw_action=assessment.readout.action.value,
                guarded_action=assessment.routing.action.value,
                fixture_algorithm=True,
                confidence=assessment.readout.confidence,
                input_tokens=assessment.readout.input_tokens,
                output_tokens=assessment.readout.output_tokens,
                measured_seconds=assessment.routing.latency_ms / 1000,
            )
        )
    return NativeControl(
        action_mismatch=mismatch,
        mismatch_mean_assimilated=False,
        numeric_mean=result.estimate.state.values[0],
        peo_assessment_digest=content_digest(peo.report.assessment.to_dict()),
        proposal_shadow_only=proposal.shadow_only,
        event_digest=content_digest([e.to_dict() for e in events]),
        measured_seconds=peo.usage.elapsed_seconds,
        cost=ControlCost(
            tool_calls=2 + len(routes),
            compute=8 + len(routes),
            tokens=sum(r.input_tokens + r.output_tokens for r in routes),
            ticks=9,
        ),
        intended_action=intended,
        executed_action=executed,
        mismatch_events_digest=content_digest([e.to_dict() for e in mismatch_events]),
        mismatch_consequence="other_sensor_read",
        estimate_before=before_mismatch,
        estimate_after_mismatch=after_mismatch,
    ), tuple(routes)

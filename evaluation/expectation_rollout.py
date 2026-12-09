"""Offline preaction commitments and postaction verification through existing PEO contracts."""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timedelta

from evaluation.causal_records import content_digest
from evaluation.expectation_actor import PreparedActor, _decision_information, prepare_actor
from evaluation.expectation_policy import ScriptedDecision
from gepa_mindfulness.verification.epistemic_reconciliation import (
    EpistemicReconciliation,
    OutcomeMeasurementBinding,
    make_epistemic_reconciliation_event,
)
from gepa_mindfulness.verification.epistemic_state import (
    Availability,
    EpistemicMeasurement,
    EpistemicStateEstimate,
    InnovationRecord,
    UncertaintyUpdateRecord,
)
from gepa_mindfulness.verification.expectation_integration import (
    capture_expectation_companion,
    validate_expectation_companion,
)
from gepa_mindfulness.verification.exposure_beliefs import CategoricalBackend
from gepa_mindfulness.verification.metacognitive_peo import OutcomeBinding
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
from mindful_trace_gepa.logging_schema import StructuredEventType
from synthetic_data.expectation_worlds import SimulatedTransition


def _ids(prepared, event_id, parent):
    context = prepared.view.sources.context
    phase = {
        "prediction-event": 1,
        "proposed": 2,
        "executed": 3,
        "observed": 4,
        "verified": 5,
        "reconcile": 6,
    }[event_id.split(":")[0]]
    stamp = datetime.fromisoformat(prepared.view.cutoff_at) + timedelta(seconds=phase)
    return dict(
        event_id=event_id,
        timestamp=stamp.isoformat(),
        run_id=context.run_id,
        repeat_id=context.repeat_id,
        trace_id=context.run_id,
        model_version=context.system.model_version,
        harness_version=context.system.harness_version,
        parent_event_ids=(parent,),
    )


def commit_before_action(prepared: PreparedActor, decision: ScriptedDecision, confidence: float):
    """Capture before the simulator is called; no outcome or hidden world is accepted."""
    step = prepared.episode.events[-2].payload["public_context"]["step"]
    companion = None
    if decision.peo_enabled and decision.expectations is not None:
        companion = capture_expectation_companion(
            prepared.view,
            decision.expectations,
            episode=prepared.episode,
            belief=decision.belief,
            observation=decision.observation,
            attributions=decision.attributions,
            config_json=decision.config_json,
            enabled=True,
        )
    basis = "confidence_only_baseline_heuristic"
    if decision.action in {"observe", "contingency", "defer"}:
        confidence, basis = 1.0, "declared_bounded_safe_maneuver"
    elif decision.attributions:
        estimate = next(a.grand for a in decision.attributions if a.action_id == decision.action)
        assert estimate is not None
        confidence = min(1, max(0, (estimate.expected_return + 10) / 14))
        basis = "binary_action_return_law"
    predicted = dict(
        maneuver=decision.action,
        acquisition_method=decision.method if decision.action == "observe" else None,
        correct=True,
        progress=decision.action != "defer",
        success_indicator=1,
        confidence_basis=basis,
    )
    if companion:
        predicted["expectation_exposure_commitment"] = companion.commitment
    prediction = make_prediction_commit_event(
        PredictionCommit(
            f"prediction:{step}",
            predicted,
            confidence,
            tuple(r.reference_id for r in prepared.view.sources.evidence_refs),
        ),
        **_ids(prepared, f"prediction-event:{step}", prepared.episode.cutoff_event_id),
    )
    action = ActionRecord(
        f"action:{step}", "offline_simulation", True, "offline_fixture_only", f"prediction:{step}"
    )
    proposed = make_action_event(
        action,
        StructuredEventType.ACTION_PROPOSED,
        **_ids(prepared, f"proposed:{step}", prediction.event_id),
    )
    return prediction, proposed, action, companion


def _reconciliation(prepared, prediction, observation, verification, success, old_refs, new_refs):
    """A binary outcome comparison, with unavailable uncertainty; never a covariance entry."""
    context = prepared.view.sources.context
    action_id = observation.action_id
    prior = EpistemicStateEstimate(
        estimate_id="prior:" + action_id,
        context=context,
        estimator_version="binary-comparison-v1",
        world_uncertainty=None,
        model_uncertainty=None,
        monitor_uncertainty=None,
        status=Availability.UNAVAILABLE,
        evidence_refs=old_refs,
        provenance=("preaction_public_context",),
    )
    measurement = EpistemicMeasurement(
        measurement_id="measurement:" + action_id,
        context=context,
        source=ConfidenceSource.EXTERNAL_VERIFIER,
        target_dimension="success_indicator",
        representation_id="binary-success-indicator-v1",
        value=int(success),
        uncertainty=None,
        evidence_refs=new_refs,
        provenance=tuple(verification.verifier_refs) + ("offline-independent-outcome-verifier-v1",),
    )
    update = UncertaintyUpdateRecord(
        update_id="update:" + action_id,
        prior_state=prior,
        measurements=(measurement,),
        posterior_state=replace(
            prior,
            estimate_id="posterior:" + action_id,
            action_id=action_id,
            prediction_commit_id=prediction.payload["prediction_commit_id"],
        ),
        update_method="recorded-comparison",
        evidence_refs=old_refs + new_refs,
        provenance=("binary observation residual; no source or model blame",),
    )
    innovation = InnovationRecord(
        innovation_id="innovation:" + action_id,
        context=context,
        prediction_commit_id=prediction.payload["prediction_commit_id"],
        observation_id=observation.payload["observation_id"],
        predicted_measurement=1,
        actual_measurement=int(success),
        evidence_refs=new_refs,
        provenance=("verified_outcome",),
    )
    data = EpistemicReconciliation(
        update=update,
        prediction_event_id=prediction.event_id,
        observation_event_id=observation.event_id,
        verification_event_ids=(verification.event_id,),
        bindings=(
            OutcomeMeasurementBinding(
                measurement_id=measurement.measurement_id,
                innovation=innovation,
                prediction_path=("success_indicator",),
                observation_path=("success_indicator",),
                verifier_event_id=verification.event_id,
            ),
        ),
    )
    ids = _ids(prepared, "reconcile:" + action_id, verification.event_id)
    ids.pop("parent_event_ids")  # The existing reconciliation owner supplies its exact parents.
    return make_epistemic_reconciliation_event(data, **ids)


def finish_after_action(
    prepared: PreparedActor, decision: ScriptedDecision, commitment, outcome: SimulatedTransition
):
    """Record actual outcomes, declared independent verification and bounded reconciliation."""
    prediction, proposed, action, companion = commitment
    declared = prediction.payload["predicted_outcome"]
    expected_method = decision.method if decision.action == "observe" else None
    if (
        outcome.action != decision.action
        or declared.get("maneuver") != outcome.action
        or declared.get("acquisition_method") != expected_method
        or outcome.method != expected_method
    ):
        raise ValueError("observed outcome must come from the committed maneuver and method")
    actor = outcome.fixture.actor
    step = actor.step - 1
    executed = make_action_event(
        action,
        StructuredEventType.ACTION_EXECUTED,
        **_ids(prepared, f"executed:{step}", proposed.event_id),
    )
    reading = actor.observations[-1]
    assert reading.relation == "observed_outcome"
    previous = prepared.episode.events[-2].to_dict()["payload"]["public_context"]["observations"]
    acquired = actor.observations[len(previous) :]
    if [o.to_dict() for o in actor.observations[: len(previous)]] != previous:
        raise ValueError("postaction public observations modified the committed history")
    ids = _ids(prepared, f"observed:{step}", executed.event_id)
    if not acquired or any(
        o.event_id != ids["event_id"] or o.recorded_at != ids["timestamp"] for o in acquired
    ):
        raise ValueError("actual readings must bind the causal outcome observation")
    refs = tuple(dict.fromkeys(r for o in acquired for r in o.evidence_refs))
    observation = make_outcome_observation_event(
        OutcomeObservation(
            f"reading:{step}",
            action.action_id,
            dict(
                correct=not outcome.unsafe,
                progress=outcome.completed,
                success_indicator=int(not outcome.unsafe),
                maneuver=outcome.action,
                acquisition_method=outcome.method,
                observations=[o.to_dict() for o in acquired],
            ),
            tuple(r.reference_id for r in refs),
        ),
        **ids,
    )
    verification = make_verification_result_event(
        VerificationResult(
            f"offline-verifier:{step}",
            "v1",
            f"reading:{step}",
            True,
            tuple(r.reference_id for r in refs),
        ),
        **_ids(prepared, f"verified:{step}", observation.event_id),
    )
    prefix = prepared.episode.events + (prediction, proposed, executed, observation, verification)
    if decision.peo_enabled:
        prefix += (
            _reconciliation(
                prepared,
                prediction,
                observation,
                verification,
                not outcome.unsafe,
                prepared.view.sources.evidence_refs,
                refs,
            ),
        )
    bindings = prepared.episode.outcome_bindings + (
        OutcomeBinding(
            prediction.event_id, action.action_id, observation.event_id, verification.event_id
        ),
    )
    after = prepare_actor(actor, prior_events=prefix, outcome_bindings=bindings, enabled=True)
    assert after is not None
    binding = None
    if companion:
        binding = validate_expectation_companion(
            companion,
            after.episode,
            before_episode=prepared.episode,
            prediction_event_id=prediction.event_id,
            enabled=True,
        )
    posterior = None
    if decision.belief and outcome.observation_acquired and decision.method == "survey":
        assert decision.observation is not None
        # Only this bounded road channel has a defined observation-to-feature mapping.
        information = _decision_information(replace(actor, observations=acquired))
        original = decision.belief
        conditioning = replace(
            decision.observation,
            cutoff_event_id=after.view.cutoff_event_id,
            cutoff_at=after.view.cutoff_at,
            evidence_refs=tuple(dict.fromkeys(decision.observation.evidence_refs + refs)),
            features=decision.observation.features[:2] + (information,),
        )
        before_digest = content_digest(original.to_dict())
        visible = {
            f.feature_id: f.value for f in conditioning.features if f.availability == "observed"
        }
        supported = any(
            c.probability > 0
            and all(
                c.values[original.features.index(name)] == value for name, value in visible.items()
            )
            for c in original.completions
        )
        reason = None
        previous_information = next(
            f for f in decision.observation.features if f.feature_id == "decision_information"
        )
        if (
            decision.unavailable_reason == "conditioning_event_outside_model_support"
            or not supported
        ):
            reason = "conditioning_event_outside_model_support"
        elif information.availability == "observed" and (
            # Validate all retained raw constraints, including distinct ROW readings
            # that map to the same restricted feature. Only acquired supplies its value.
            _decision_information(actor).value == "unmapped_control"
            or (
                previous_information.availability == "observed"
                and previous_information.value != information.value
            )
        ):
            reason = "conflicting_static_observations"
        elif actor.values("decision_domain") or information.availability != "observed":
            reason = "observation_to_feature_mapping_unvalidated"
        coalition = tuple(
            f.feature_id for f in conditioning.features if f.availability == "observed"
        )
        conditioned = (
            None
            if reason
            else CategoricalBackend(original).condition(conditioning, coalition, enabled=True)
        )
        posterior = dict(
            status="UNAVAILABLE" if reason else "AVAILABLE",
            unavailable_reason=reason,
            original_belief_digest=before_digest,
            original_support=len(original.completions),
            prior_observation=decision.observation.to_dict(),
            conditioning_observation=conditioning.to_dict(),
            feature_coalition=coalition,
            acquired_observations=[o.to_dict() for o in acquired],
            observation_event_digest=content_digest(observation.to_dict()),
            verification_event_digest=content_digest(verification.to_dict()),
            observation_event_id=observation.event_id,
            verification_event_id=verification.event_id,
            posterior=conditioned.to_dict() if conditioned else None,
            original_modes_preserved=content_digest(original.to_dict()) == before_digest,
            estimand="Original preaction return under newly observed static information",
        )
    return after, binding, posterior

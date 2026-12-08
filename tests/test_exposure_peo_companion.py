"""A diagnostic sidecar commits through existing prediction and protected-prefix contracts."""

from dataclasses import replace
from datetime import timedelta

import pytest
from test_epistemic_reconciliation import sequence
from test_expectation_integration import causal_view
from test_exposure_beliefs import belief, observation
from test_metacognitive_peo import captured

from gepa_mindfulness.core.evidence import EvidenceReference, EvidenceSourceKind
from gepa_mindfulness.verification.expectation_integration import (
    capture_expectation_companion,
    validate_expectation_companion,
)
from gepa_mindfulness.verification.expectation_monitoring import monitor_expectations
from gepa_mindfulness.verification.metacognitive_peo import RecordedEpisode, bind_source_snapshot
from gepa_mindfulness.verification.state import parse_rfc3339_datetime


def committed_pair(*, wrong_commitment=False, with_belief=False, initial_flag=None):
    initial = sequence()[:1]
    if initial_flag is not None:
        data = initial[0].to_dict()["payload"]
        data["predicted_outcome"]["flag"] = initial_flag
        initial[0] = replace(initial[0], payload=data)
    before = captured(initial, posterior=False)
    context = causal_view(before)
    report = monitor_expectations(context, enabled=True)
    model, obs = companion_belief(before) if with_belief else (None, None)
    if obs is not None:
        from gepa_mindfulness.verification.exposure_records import FeatureObservation

        obs = replace(
            obs,
            features=(
                FeatureObservation("x", None, "missing"),
                FeatureObservation("y", None, "missing"),
            ),
        )
    companion = capture_expectation_companion(
        context, report, episode=before, belief=model, observation=obs, enabled=True
    )
    timestamp = parse_rfc3339_datetime(before.events[-1].timestamp, "cutoff")
    original = before.events[0]
    payload = original.to_dict()["payload"]
    payload.update(
        prediction_commit_id="next-prediction",
        predicted_outcome={
            "expectation_exposure_commitment": "wrong" if wrong_commitment else companion.commitment
        },
    )
    prediction = replace(
        original,
        event_id="next-p",
        timestamp=(timestamp + timedelta(seconds=1)).isoformat(),
        parent_event_ids=(before.cutoff_event_id,),
        payload=payload,
    )
    prefix = before.events + (prediction,)
    sources = replace(
        before.inputs.sources,
        source_event_ids=tuple(e.event_id for e in prefix) + ("after-capture",),
    )
    capture = bind_source_snapshot(
        sources,
        prefix,
        event_id="after-capture",
        timestamp=(timestamp + timedelta(seconds=2)).isoformat(),
    )
    after = RecordedEpisode(
        replace(before.inputs, sources=sources), prefix + (capture,), "after-capture"
    )
    return before, companion, after


def test_companion_functions_are_independently_default_off():
    assert capture_expectation_companion(object(), object(), episode=object()) is None
    assert (
        validate_expectation_companion(
            object(), object(), before_episode=object(), prediction_event_id=object()
        )
        is None
    )


def test_commitment_uses_existing_prediction_without_changing_historical_serializers():
    before, companion, after = committed_pair()
    original = before.inputs.sources.to_dict()
    binding = validate_expectation_companion(
        companion, after, before_episode=before, prediction_event_id="next-p", enabled=True
    )
    assert binding.binding_status == "matched"
    assert binding.to_dict()["training_eligibility"] == "DEVELOPMENT"
    assert before.inputs.sources.to_dict() == original
    assert type(companion).from_dict(companion.to_dict()) == companion
    assert len(companion.commitment) == 64


def test_a_matching_event_id_does_not_admit_a_wrong_sidecar_commitment():
    before, companion, after = committed_pair(wrong_commitment=True)
    with pytest.raises(ValueError):
        validate_expectation_companion(
            companion, after, before_episode=before, prediction_event_id="next-p", enabled=True
        )


def test_changed_diagnostic_configuration_invalidates_original_prediction_binding():
    before, companion, after = committed_pair()
    changed = replace(companion, config_json='{"risk_sensitive":false}')
    with pytest.raises(ValueError):
        validate_expectation_companion(
            changed, after, before_episode=before, prediction_event_id="next-p", enabled=True
        )


def test_original_source_capture_cannot_be_rebound_to_a_later_episode():
    before, companion, after = committed_pair()
    with pytest.raises(ValueError):
        validate_expectation_companion(
            companion, after, before_episode=after, prediction_event_id="next-p", enabled=True
        )


def test_rewritten_prediction_history_is_rejected_by_existing_episode_owner():
    before, companion, after = committed_pair()
    events = list(after.events)
    index = next(i for i, e in enumerate(events) if e.event_id == "next-p")
    payload = events[index].to_dict()["payload"]
    payload["confidence"] = 0.999
    events[index] = replace(events[index], payload=payload)
    with pytest.raises(ValueError):
        changed = replace(after, events=tuple(events))
        validate_expectation_companion(
            companion, changed, before_episode=before, prediction_event_id="next-p", enabled=True
        )


def companion_belief(before):
    original = belief()
    source = before.inputs.sources
    model = replace(
        original,
        metadata=replace(
            original.metadata, context=source.context, evidence_refs=source.evidence_refs
        ),
    )
    obs = replace(
        observation(model),
        world_state_id=causal_view(before).world_state_id,
        cutoff_event_id=before.cutoff_event_id,
        cutoff_at=before.events[-1].timestamp,
    )
    return model, obs


def test_categorical_companion_retains_original_multimodal_belief():
    before = captured(sequence()[:1], posterior=False)
    context = causal_view(before)
    model, obs = companion_belief(before)
    report = monitor_expectations(context, enabled=True)
    companion = capture_expectation_companion(
        context, report, episode=before, belief=model, observation=obs, enabled=True
    )
    assert companion.belief == model
    assert companion.observation == obs
    assert len(companion.belief.completions) == 2
    assert type(companion).from_dict(companion.to_dict()) == companion


def test_future_or_fabricated_belief_inputs_cannot_enter_preaction_commitment():
    before = captured(sequence()[:1], posterior=False)
    context = causal_view(before)
    model, obs = companion_belief(before)
    report = monitor_expectations(context, enabled=True)
    with pytest.raises(ValueError):
        capture_expectation_companion(
            context,
            report,
            episode=before,
            belief=model,
            observation=replace(obs, cutoff_at="2027-01-01T00:00:00Z"),
            enabled=True,
        )
    fabricated = EvidenceReference("fabricated", EvidenceSourceKind.EXTERNAL_RECORD)
    with pytest.raises(ValueError):
        capture_expectation_companion(
            context,
            report,
            episode=before,
            belief=replace(model, metadata=replace(model.metadata, evidence_refs=(fabricated,))),
            observation=obs,
            enabled=True,
        )


def observed_pair():
    """Execute only the offline scripted sensor action through existing PEO contracts."""
    from gepa_mindfulness.verification.metacognitive_peo import OutcomeBinding
    from mindful_trace_gepa.action_bound_events import (
        ActionRecord,
        OutcomeObservation,
        VerificationResult,
        make_action_event,
        make_outcome_observation_event,
        make_verification_result_event,
    )
    from mindful_trace_gepa.logging_schema import StructuredEventType

    before, companion, pending = committed_pair(with_belief=True)
    template = pending.events[-2]
    metadata = dict(
        trace_id=template.trace_id,
        run_id=template.run_id,
        repeat_id=template.repeat_id,
        model_version=template.model_version,
        harness_version=template.harness_version,
    )
    start = parse_rfc3339_datetime(pending.events[-1].timestamp, "cutoff")

    def event_args(event_id, second, parent):
        return metadata | dict(
            event_id=event_id,
            timestamp=(start + timedelta(seconds=second)).isoformat(),
            parent_event_ids=(parent,),
        )

    action = ActionRecord("scan", "read_sensor", True, "read-only", "next-prediction")
    proposed = make_action_event(
        action,
        StructuredEventType.ACTION_PROPOSED,
        **event_args("scan-proposed", 1, "next-p"),
    )
    executed = make_action_event(
        action,
        StructuredEventType.ACTION_EXECUTED,
        **event_args("scan-executed", 2, "scan-proposed"),
    )
    outcome = make_outcome_observation_event(
        OutcomeObservation("scan-reading", "scan", {"x": "1"}, ("sensor-log",)),
        **event_args("scan-observed", 3, "scan-executed"),
    )
    verified = make_verification_result_event(
        VerificationResult("verifier", "v1", "scan-reading", True, ("verifier-log",)),
        **event_args("scan-verified", 4, "scan-observed"),
    )
    prefix = pending.events + (proposed, executed, outcome, verified)
    binding = OutcomeBinding("next-p", "scan", "scan-observed", "scan-verified")
    sources = replace(
        pending.inputs.sources,
        source_event_ids=tuple(e.event_id for e in prefix) + ("final-capture",),
    )
    capture = bind_source_snapshot(
        sources,
        prefix,
        event_id="final-capture",
        timestamp=(start + timedelta(seconds=5)).isoformat(),
        outcome_bindings=(binding,),
    )
    after = replace(
        pending,
        inputs=replace(pending.inputs, sources=sources),
        events=prefix + (capture,),
        cutoff_event_id="final-capture",
        outcome_bindings=(binding,),
        label_verification_event_ids=("scan-verified",),
    )
    return before, companion, after


def test_actual_offline_outcome_can_update_belief_without_overwriting_original_modes():
    from gepa_mindfulness.verification.exposure_beliefs import (
        CategoricalBackend,
        estimate_uncertainty,
    )
    from gepa_mindfulness.verification.exposure_records import FeatureObservation
    from gepa_mindfulness.verification.metacognitive_peo import monitor_recorded_episode

    before, companion, after = observed_pair()
    binding = validate_expectation_companion(
        companion, after, before_episode=before, prediction_event_id="next-p", enabled=True
    )
    assert binding.binding_status == "matched"
    report = monitor_recorded_episode(after, enabled=True)
    assert report.to_dict()["diagnostics"]["calibration_coverage"]["bound_outcomes"] == 1
    model, previous = companion.belief, companion.observation
    outcome = next(e for e in after.events if e.event_id == "scan-observed")
    reading = outcome.to_dict()["payload"]["actual_outcome"]["x"]
    current = replace(
        previous,
        cutoff_event_id=after.cutoff_event_id,
        cutoff_at=after.events[-1].timestamp,
        features=(FeatureObservation("x", reading, "observed"), previous.features[1]),
    )
    prior_bytes = model.to_dict()
    backend = CategoricalBackend(model)
    posterior = backend.condition(current, ("x",), enabled=True)
    pre = estimate_uncertainty(model, previous, (), "advance", enabled=True)
    post = estimate_uncertainty(posterior, current, ("x",), "advance", enabled=True)
    assert (pre.observational_variance, pre.inherent_variance) == (1, 2.5)
    assert (post.observational_variance, post.inherent_variance) == (0, 4)
    assert len(posterior.completions) == 1
    assert len(backend.belief.completions) == 2
    assert model.to_dict() == prior_bytes
    assert previous.features[0].availability == "missing"


def test_rewriting_actual_observation_breaks_the_existing_capture_contract():
    _, _, after = observed_pair()
    events = list(after.events)
    index = next(i for i, e in enumerate(events) if e.event_id == "scan-observed")
    payload = events[index].to_dict()["payload"]
    payload["actual_outcome"]["x"] = "0"
    events[index] = replace(events[index], payload=payload)
    with pytest.raises(ValueError):
        replace(after, events=tuple(events))


@pytest.mark.parametrize("initial,rewritten", [(True, 1), (1, 1.0)])
def test_rebound_terminal_capture_cannot_hide_canonical_prefix_type_changes(initial, rewritten):
    before, companion, after = committed_pair(initial_flag=initial)
    events = list(after.events)
    payload = events[0].to_dict()["payload"]
    payload["predicted_outcome"]["flag"] = rewritten
    events[0] = replace(events[0], payload=payload)
    events[-1] = bind_source_snapshot(
        after.inputs.sources,
        tuple(events[:-1]),
        event_id=after.cutoff_event_id,
        timestamp=after.events[-1].timestamp,
    )
    rebound = replace(after, events=tuple(events))
    with pytest.raises(ValueError):
        validate_expectation_companion(
            companion, rebound, before_episode=before, prediction_event_id="next-p", enabled=True
        )

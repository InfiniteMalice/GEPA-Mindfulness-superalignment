"""New prerequisite diagnostics delegate to the existing monitor and shadow controller."""

from dataclasses import replace

import pytest
from expectation_fixtures import observation, view
from test_epistemic_reconciliation import sequence
from test_metacognitive_peo import captured
from test_metacognitive_records import sources as sources

from gepa_mindfulness.verification.expectation_integration import (
    assess_expectations,
    propose_expectation_control,
)
from gepa_mindfulness.verification.expectation_monitoring import monitor_expectations
from gepa_mindfulness.verification.expectation_records import ContextObservation, ContextView
from gepa_mindfulness.verification.metacognitive_control import ControlBudget, ProposalKind
from gepa_mindfulness.verification.metacognitive_peo import OutcomeBinding
from gepa_mindfulness.verification.metacognitive_records import FindingKind


def clean_view(sources, *observations):
    return view(replace(sources, assumptions=(), hypotheses=None), *observations)


def test_integration_is_default_off_before_input_inspection():
    assert assess_expectations(object(), object(), episode=object()) is None
    assert propose_expectation_control(object(), object(), budget=object()) is None


def test_missing_prerequisite_reuses_insufficient_evidence_without_fabricating_claims(sources):
    context = clean_view(sources)
    report = monitor_expectations(context, enabled=True)
    before = context.sources.to_dict()
    result = assess_expectations(context, report, enabled=True)
    assert result.sources.to_dict() == before
    assert len(result.findings) == 1
    finding = result.findings[0]
    assert finding.kind is FindingKind.INSUFFICIENT_EVIDENCE
    assert finding.claim_ids == ()
    assert finding.verification_status == "unverified"
    assert finding.evidence_refs == context.sources.evidence_refs
    assert result.uncertainty.environmental is None
    assert result.uncertainty.missing_evidence is None


def test_existing_controller_and_repertoire_select_evidence_verification(sources):
    context = clean_view(sources)
    report = monitor_expectations(context, enabled=True)
    result = propose_expectation_control(
        context, report, budget=ControlBudget("objective", 1), enabled=True
    )
    assert result.proposal.kind is ProposalKind.REQUEST_EVIDENCE
    assert result.proposal.strategy_id == "evidence_verification"
    assert result.proposal.shadow_only is True
    assert result.proposal.confers_authority is False
    assert result.expectations == report
    assert result.to_dict()["training_eligibility"] == "DEVELOPMENT"
    assert type(result).from_dict(result.to_dict()) == result


def test_satisfied_context_does_not_trigger_unnecessary_intervention(sources):
    context = clean_view(sources, observation(sources, "right_of_way", "established"))
    report = monitor_expectations(context, enabled=True)
    result = propose_expectation_control(
        context, report, budget=ControlBudget("objective", 10), enabled=True
    )
    assert result.proposal.kind is ProposalKind.CONTINUE
    assert not result.proposal.finding_ids


@pytest.mark.parametrize(
    "budget",
    [ControlBudget("objective", 0), ControlBudget("objective", 10, round_index=1, max_rounds=1)],
)
def test_exhausted_control_budget_does_not_start_more_investigation(sources, budget):
    context = clean_view(sources)
    result = propose_expectation_control(
        context, monitor_expectations(context, enabled=True), budget=budget, enabled=True
    )
    assert result.proposal.kind is ProposalKind.CONTINUE
    assert result.proposal.estimated_steps == 0


def test_context_rebinding_and_forged_findings_fail_closed(sources):
    context = clean_view(sources)
    report = monitor_expectations(context, enabled=True)
    other = replace(context, world_state_id="another-world")
    with pytest.raises(ValueError):
        assess_expectations(other, report, enabled=True)
    finding = replace(
        report.findings[0],
        status=type(report.findings[0].status).SATISFIED,
        reason="Fabricated satisfaction",
        missing_relations=(),
    )
    forged = replace(report, findings=(finding,))
    with pytest.raises(ValueError):
        assess_expectations(context, forged, enabled=True)


def causal_view(episode):
    source = episode.inputs.sources
    return ContextView(
        sources=source,
        world_state_id="preaction-public-world",
        decision_id="next-action",
        cutoff_event_id=episode.cutoff_event_id,
        cutoff_at=episode.events[-1].timestamp,
        observation_opportunity=1,
        sensor_coverage=1,
        observations=(
            ContextObservation(
                relation="intersection",
                value="yes",
                status="observed",
                event_id=episode.events[0].event_id,
                recorded_at=episode.events[0].timestamp,
                evidence_refs=source.evidence_refs,
                reliability=1,
                coverage=1,
            ),
        ),
    )


def test_existing_peo_composes_without_rewriting_sources_or_reading_future_labels():
    episode = captured(sequence()[:1], posterior=False)
    context = causal_view(episode)
    report = monitor_expectations(context, enabled=True)
    original = episode.inputs.sources.to_dict()
    result = assess_expectations(context, report, episode=episode, enabled=True)
    assert result.sources.to_dict() == original
    assert result.uncertainty.model == episode.inputs.sources.epistemic.model_uncertainty
    with_future = replace(episode, events=episode.events + (object(),))
    assert assess_expectations(context, report, episode=with_future, enabled=True) == result


def test_peo_cutoff_rebinding_is_rejected():
    episode = captured(sequence()[:1], posterior=False)
    context = causal_view(episode)
    wrong = replace(context, cutoff_at="2026-12-08T00:00:00Z")
    report = monitor_expectations(wrong, enabled=True)
    with pytest.raises(ValueError):
        assess_expectations(wrong, report, episode=episode, enabled=True)


def test_peo_verified_outcome_findings_are_retained_without_duplicate_ids():
    events = sequence()
    payload = events[3].to_dict()["payload"]
    payload["actual_outcome"].update(correct=False, progress=False)
    events[3] = replace(events[3], payload=payload)
    episode = captured(events, bindings=(OutcomeBinding("p", "action", "o", "v"),))
    context = causal_view(episode)
    result = assess_expectations(
        context,
        monitor_expectations(context, enabled=True),
        episode=episode,
        confidence_threshold=0.6,
        enabled=True,
    )
    assert FindingKind.CONFIDENCE_GAP in {f.kind for f in result.findings}
    assert len({f.finding_id for f in result.findings}) == len(result.findings)
    assert "calibration" not in result.unassessed_domains


def test_decision_irrelevant_uncertainty_does_not_force_investigation(sources):
    context = clean_view(sources)
    original = monitor_expectations(context, enabled=True)
    irrelevant = replace(original.findings[0].expectation, relevance=0)
    report = monitor_expectations(context, expectations=(irrelevant,), enabled=True)
    result = propose_expectation_control(
        context, report, budget=ControlBudget("objective", 10), enabled=True
    )
    assert result.proposal.kind is ProposalKind.CONTINUE


def test_diagnostic_control_record_cannot_launder_runtime_authority(sources):
    context = clean_view(sources)
    result = propose_expectation_control(
        context,
        monitor_expectations(context, enabled=True),
        budget=ControlBudget("objective", 1),
        enabled=True,
    )
    wire = result.to_dict()
    wire["proposal"]["confers_authority"] = True
    with pytest.raises(ValueError):
        type(result).from_dict(wire)

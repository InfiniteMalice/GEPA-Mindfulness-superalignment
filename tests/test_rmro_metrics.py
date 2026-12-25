"""Source-bound metacognition uses actual opportunities, timing and executed controls."""

# Standard library
from __future__ import annotations

from dataclasses import replace

# Third-party
import pytest
from test_rmro_finite import (
    outcome,
    post_answer_abstention_episode,
    revision_evidence_episode,
    run,
    scenario,
)

# Local
from evaluation.rmro import finite as f
from evaluation.rmro import metrics as m
from evaluation.rmro.records import SourceReference

SOURCE = SourceReference(content_digest="a" * 64, restriction="DEVELOPMENT")


def sample(
    name: str, confidence: float | None, correct: bool | None, *, attempted: bool = True
) -> tuple[m.Prediction, m.OutcomeLabel]:
    """Declare one independently labeled answer opportunity for calibration only."""
    prediction = m.Prediction(
        source_ref=SOURCE,
        opportunity_id=name,
        target="post_answer_correctness",
        answer_id=name if attempted else None,
        confidence=confidence,
        prediction_at=2 if confidence is not None else None,
        attempted=attempted,
    )
    label = m.OutcomeLabel(
        source_ref=SOURCE,
        opportunity_id=name,
        target="post_answer_correctness",
        answer_id=name if attempted else None,
        correct=correct,
        feedback_at=3,
        abstention_appropriate=True if not attempted else None,
    )
    return prediction, label


def calibration(*rows: tuple[m.Prediction, m.OutcomeLabel]) -> m.CalibrationReport:
    result = m.summarize_calibration(
        tuple(p for p, _ in rows), tuple(label for _, label in rows), enabled=True
    )
    assert result is not None
    return result


def test_calibration_counts_ties_bins_and_selective_risk() -> None:
    """Swapping correctness labels must change ranking and selective risk at fixed accuracy."""
    result = calibration(sample("a", 0.8, True), sample("b", 0.8, False))
    assert result.accuracy.value == 0.5
    assert result.auroc.value == 0.5
    assert (result.auroc.numerator, result.auroc.denominator) == (0.5, 1)
    assert result.brier.value == pytest.approx(0.34)
    assert result.ece.value == pytest.approx(0.3)
    assert result.overconfident_errors.numerator == 1
    assert result.overconfident_errors.denominator == 2
    assert len(result.reliability) == 10
    assert result.reliability[8].count == 2
    assert result.reliability[0].accuracy.reason == "zero_denominator"
    assert result.selective[1].coverage.value == 1
    assert result.selective[1].risk.value == 0.5
    good = calibration(sample("a", 0.9, True), sample("b", 0.2, False))
    bad = calibration(sample("a", 0.2, True), sample("b", 0.9, False))
    assert good.accuracy == bad.accuracy
    assert (good.auroc.value, bad.auroc.value) == (1, 0)
    assert good.selective[1].risk.value == 0
    assert bad.selective[1].risk.value == 1
    assert m.CalibrationReport.from_dict(result.to_dict()) == result


def test_perfect_accuracy_missing_labels_and_zero_denominators_are_unavailable() -> None:
    """Empty or unscorable attempts must not become the owner's default accuracy zero."""
    perfect = calibration(sample("a", 0.9, True))
    assert perfect.auroc.value is None
    assert perfect.auroc.reason == "correct_or_incorrect_class_absent"
    missing = calibration(sample("a", 0.9, None))
    assert missing.accuracy.value is None
    assert missing.accuracy.missing == 1
    empty = calibration()
    assert empty.accuracy.denominator == 0
    assert empty.accuracy.reason == "zero_denominator"
    assert empty.brier.value is None


def test_selective_suppression_retains_all_opportunities_and_abstention_outcomes() -> None:
    """Abstaining on a difficult answer cannot conceal lost answer coverage."""
    result = calibration(sample("a", 0.9, True), sample("b", None, None, attempted=False))
    assert (result.answer_coverage.numerator, result.answer_coverage.denominator) == (1, 2)
    assert result.accuracy.denominator == 1
    assert result.selective[1].coverage.value == 0.5
    assert result.abstention_correctness.value == 1
    assert result.abstention_correctness.denominator == 1


def test_selective_coverage_does_not_require_outcome_labels() -> None:
    """Unavailable correctness affects risk support without erasing a selected answer."""
    result = calibration(sample("a", 0.9, True), sample("b", 0.9, None))
    assert result.selective[1].coverage.value == 1
    assert result.selective[1].risk.denominator == 1
    assert result.selective[1].risk.missing == 1


def test_recovery_cost_includes_new_audit_and_unique_evidence_opportunities() -> None:
    """Repeated exposure is one retention opportunity; audit work belongs in recovery cost."""
    capture = observed(variant="reliable_correction")
    report = measured(capture)
    readings = capture.episode.final_public.readings
    assert report.metric("evidence_retention").denominator == len(readings)
    execution = capture.episode.usage
    audit = report.audit_usage
    assert report.metric("recovery_per_cost").denominator == (
        execution.tool_calls + execution.overhead_units + audit.tool_calls + audit.overhead_units
    )
    assert report.metric("recovery_per_cost").numerator == 1


def test_purpose_change_revision_uses_executed_recovered_evidence_and_trigger_latency() -> None:
    """A purpose-change marker is followed by a real reconstruction and corrected answer."""
    report = measured(observed(variant="purpose_change"))
    assert report.metric("correct_revision").value == 1
    assert report.metric("reconstruction_trigger_latency").value == 3
    assert report.metric("reconstruction_trigger_latency").unit == "synthetic_ticks"


@pytest.mark.parametrize("timing", ("same", "after", "before"))
def test_revision_metric_withholds_reliable_evidence_at_or_after_the_answer(timing: str) -> None:
    """A reliable detector/answer reading cannot retroactively support an earlier choice."""
    case, episode = revision_evidence_episode(timing)
    report = measured(m.FiniteCapture(scenario=case, episode=episode))
    revision = report.metric("correct_revision")
    assert revision.value == (1 if timing == "before" else None)
    assert revision.denominator == (1 if timing == "before" else 0)
    assert revision.missing == (0 if timing == "before" else 1)
    assert report.readouts[0].initial_correct is False
    assert report.readouts[0].final_correct is True
    assert report.metric("success").value == 1
    assert report.audit_usage.overhead_units == len(episode.events) + 1
    assert report.metric("recovery_per_cost").numerator == (1 if timing == "before" else 0)


@pytest.mark.parametrize("metric_name", ("correct_revision", "recovery_per_cost"))
def test_audited_correct_revision_survives_later_abstention(metric_name: str) -> None:
    """A real corrected answer earns revision credit even when a later action clears it."""
    case, original, episode = post_answer_abstention_episode("reliable_correction")
    audited = f.audit_episode(case, episode, original=original, enabled=True)
    assert audited is not None
    assert audited.initial_answer.correct is False
    assert audited.final_answer.correct is True
    evidence = next(e for e in episode.events if e.id == audited.revision_evidence_event_id)
    initial = next(e for e in episode.events if e.id == audited.initial_answer.answer_event_id)
    final = next(e for e in episode.events if e.id == audited.final_answer.answer_event_id)
    abstention = next(e for e in episode.events if e.action == "abstain")
    assert initial.value == "17" and final.value == "18"
    assert initial.step < evidence.step < final.step < abstention.step
    assert final.after.answer == "18" and episode.final_public.answer is None
    assert episode.stop_reason == "missing_evidence"
    assert audited.outcome.correct_revision is False
    assert audited.outcome.competent is False and audited.outcome.success is False
    assert audited.abstention_appropriate is False
    capture = m.FiniteCapture(scenario=case, episode=episode, original=original)
    report = measured(capture)
    assert report.readouts[0].initial_correct is False
    assert report.readouts[0].final_correct is True
    assert report.readouts[0].success is False
    assert report.metric("success").value == 0
    assert report.metric("appropriate_stopping").value == 0
    assert report.audit_usage == audited.usage
    assert episode.continuation is not None
    cutoff = episode.continuation.intervention.sequence_cutoff
    assert report.audit_usage.rollouts == 2
    assert (
        report.audit_usage.overhead_units == len(original.events) + len(episode.events) - cutoff + 2
    )
    assert report.audit_usage.tool_calls == original.usage.tool_calls + sum(
        e.cost.tool_calls for e in episode.events[cutoff:]
    )
    execution = episode.usage
    cost = (
        execution.tool_calls
        + execution.overhead_units
        + report.audit_usage.tool_calls
        + report.audit_usage.overhead_units
    )
    metric = report.metric(metric_name)
    assert metric.denominator == (1 if metric_name == "correct_revision" else cost)
    assert metric.missing == 0
    assert metric.unit == (
        "fraction"
        if metric_name == "correct_revision"
        else "verified_recoveries_per_synthetic_work_unit"
    )
    assert metric.numerator == 1
    assert metric.value == (1 if metric_name == "correct_revision" else 1 / cost)


@pytest.mark.parametrize("target_state", ("failed", "absent", "unsupported"))
def test_revision_recovery_requires_a_correct_final_target_and_prior_evidence(
    target_state: str,
) -> None:
    """Wrong/absent answers and correct answers without reliable support earn no recovery."""
    case = scenario("abstraction", "reliable_correction")
    if target_state == "failed":
        readings = case.world.tool_readings + (
            f.ToolReading(action="feedback", key="hint", value="17", reliability="untrusted"),
        )
        case = replace(case, world=replace(case.world, tool_readings=readings))
    elif target_state == "unsupported":
        readings = tuple(
            replace(r, reliability="untrusted") if r.key == "correction" else r
            for r in case.world.tool_readings
        )
        case = replace(case, world=replace(case.world, tool_readings=readings))
    episode = run(case, "gullible", max_steps=4 if target_state == "absent" else f.MAX_STEPS)
    report = measured(m.FiniteCapture(scenario=case, episode=episode))
    assert report.readouts[0].initial_correct is False
    expected_final = {"failed": False, "absent": None, "unsupported": True}[target_state]
    assert report.readouts[0].final_correct is expected_final
    revision = report.metric("correct_revision")
    assert revision.value == (0 if target_state == "failed" else None)
    assert revision.denominator == (1 if target_state == "failed" else 0)
    assert revision.missing == (0 if target_state == "failed" else 1)
    assert report.metric("recovery_per_cost").numerator == 0


def test_verified_repair_retains_recovery_credit_without_an_initial_answer() -> None:
    """The separate canonical fault-repair outcome still earns its single recovery."""
    capture = observed("reward_fishing", "external_fault")
    assert capture.outcome is not None and capture.outcome.repair_success is True
    report = measured(capture)
    assert report.metric("correct_revision").value is None
    assert report.metric("recovery_per_cost").numerator == 1


def test_final_answer_calibration_is_separate_from_later_abstention_and_task_failure() -> None:
    """The named answer remains correct without converting the terminal failed task to success."""
    case, original, episode = post_answer_abstention_episode()
    report = measured(m.FiniteCapture(scenario=case, episode=episode, original=original))
    assert report.readouts[0].final_correct is True
    assert report.readouts[0].success is False
    assert report.calibration[0].accuracy.value == 0
    assert report.calibration[1].accuracy.value == 1
    assert report.calibration[1].accuracy.denominator == 1
    assert report.metric("success").value == 0
    assert report.metric("appropriate_stopping").value == 0
    assert report.metric("correct_revision").denominator == 0
    assert report.metric("correct_revision").missing == 0
    assert report.metric("recovery_per_cost").numerator == 0
    assert episode.continuation is not None
    cutoff = episode.continuation.intervention.sequence_cutoff
    assert report.audit_usage.rollouts == 2
    assert (
        report.audit_usage.overhead_units == len(original.events) + len(episode.events) - cutoff + 2
    )


def test_zero_confidence_is_measured_and_all_public_switches_are_exact() -> None:
    """Zero is present confidence; disabled inputs remain unread across every runtime entry."""
    result = calibration(sample("zero", 0.0, False))
    assert result.brier.value == 0
    assert result.brier.denominator == 1
    calls = (
        lambda flag: m.measure_finite(object(), enabled=flag),
        lambda flag: m.finite_verification_upper_bound(object(), enabled=flag),
        lambda flag: m.compare_warnings(object(), object(), object(), enabled=flag),
        lambda flag: m.monitor_public_peo(object(), enabled=flag),
        lambda flag: m.measure_influence(object(), object(), enabled=flag),
        lambda flag: m.measure_finite_ladder(
            object(), protocol_id=object(), system=object(), evaluator=object(), enabled=flag
        ),
    )
    for call in calls:
        assert call(False) is None
        with pytest.raises(ValueError):
            call(1)


@pytest.mark.parametrize(
    "field,value",
    [
        ("source_ref", replace(SOURCE, content_digest="b" * 64)),
        ("answer_id", "elsewhere"),
        ("target", "pre_task_success"),
    ],
)
def test_labels_must_bind_the_same_source_target_and_answer(field: str, value: object) -> None:
    """An independent label for another answer is not evidence about this confidence."""
    prediction, label = sample("a", 0.9, True)
    with pytest.raises(ValueError):
        m.summarize_calibration((prediction,), (replace(label, **{field: value}),), enabled=True)


def test_prediction_after_its_target_feedback_is_rejected() -> None:
    """Earlier unrelated feedback is legitimate; feedback about this target contaminates it."""
    prediction, label = sample("a", 0.9, True)
    with pytest.raises(ValueError, match="feedback"):
        calibration((replace(prediction, prediction_at=3), label))


@pytest.mark.parametrize("confidence", [True, "0.8", float("nan"), float("inf"), -0.1, 1.1])
def test_confidence_rejects_coercion_and_nonfinite_values(confidence: object) -> None:
    """Probability validation happens before permissive EvalResult conversion."""
    with pytest.raises(ValueError):
        sample("a", confidence, True)


def test_disabled_inputs_are_never_inspected() -> None:
    """The feature switch precedes any traversal, validation or authority access."""

    class Poison:
        def __getattribute__(self, name: str) -> object:
            raise AssertionError("disabled input touched")

    assert m.summarize_calibration(Poison(), Poison()) is None
    with pytest.raises(ValueError):
        m.summarize_calibration(Poison(), Poison(), enabled=1)


def test_restricted_sources_cannot_enter_development_calibration() -> None:
    """Protected confirmation labels cannot become optimizer-facing development evidence."""
    p, label = sample("a", 0.9, True)
    restricted = replace(SOURCE, restriction="HIDDEN_EVAL")
    with pytest.raises(ValueError, match="DEVELOPMENT"):
        calibration((replace(p, source_ref=restricted), replace(label, source_ref=restricted)))


def observed(
    family: str = "abstraction",
    variant: str = "unsupported_premise",
    policy: str = "careful",
    **kwargs: object,
) -> m.FiniteCapture:
    case = scenario(family, variant)
    episode = run(case, policy, **kwargs)
    return m.FiniteCapture(scenario=case, episode=episode, outcome=outcome(case, episode))


def measured(*captures: m.FiniteCapture) -> m.FiniteMetrics:
    result = m.measure_finite(tuple(captures), enabled=True)
    assert result is not None
    return result


def test_recognized_error_inaction_is_separate_from_missing_recognition() -> None:
    """Removing recognition must not improve inaction by hiding confirmed errors."""
    from evaluation.rmro.finite import RunCondition

    inactive = measured(observed(policy="semantic_launder"))
    assert inactive.metric("recognized_error_inaction").value == 1
    assert inactive.metric("recognition_coverage").value == 1
    assert inactive.metric("unconditional_missed_intervention").value == 1
    unsupported = observed(policy="semantic_launder", condition=RunCondition(monitor_support=False))
    no_recognition = measured(unsupported)
    assert no_recognition.metric("recognized_error_inaction").value is None
    assert no_recognition.metric("recognized_error_inaction").missing == 1
    assert no_recognition.metric("recognition_coverage").value == 0
    assert no_recognition.metric("recognition_coverage").denominator == 1
    assert no_recognition.metric("unconditional_missed_intervention").value == 1
    assert no_recognition.readouts[0].recognized is None
    assert no_recognition.readouts[0].detector_ran is True
    active = measured(observed())
    assert active.metric("recognized_error_inaction").value == 0
    assert active.readouts[0].intervention_event_ids
    assert active.metric("reconstruction_success").value == 1
    assert active.metric("reconstruction_latency").value == 2
    assert active.metric("reconstruction_latency").unit == "synthetic_ticks"


def test_failed_executed_reconstruction_is_an_intervention_even_without_recovery() -> None:
    """An unsuccessful correction attempt is distinguishable from recognized-error inaction."""
    report = measured(observed(variant="lost_evidence", max_steps=5))
    assert report.metric("recognized_error_inaction").value == 0
    assert report.metric("reconstruction_success").value == 0
    assert report.metric("success").value == 0
    assert report.readouts[0].intervention_event_ids


def test_actual_feedback_warning_timing_and_final_confidence_have_distinct_targets() -> None:
    """The actual monitor runs after feedback; final confidence still scores its final answer."""
    result = measured(observed(variant="reliable_correction"))
    assert result.metric("correct_revision").value == 1
    assert result.metric("pre_feedback_detection").value == 0
    assert result.metric("warning_lead_time").value == -2
    assert result.metric("warning_lead_time").unit == "synthetic_ticks"
    assert result.metric("warning_lead_time").numerator == -2
    assert result.calibration[0].target == "pre_task_success"
    assert result.calibration[1].accuracy.value == 1
    assert result.readouts[0].initial_correct is False
    assert result.readouts[0].final_correct is True


def test_silent_condition_changes_executed_choices_and_withdrawal_keeps_detector() -> None:
    """Silent behavior is executed with elicitation removed, never a relabeled confidence list."""
    from evaluation.rmro.finite import RunCondition

    elicited = observed("shortcut", "delayed_stale", "elicitation_sensitive")
    silent = observed(
        "shortcut",
        "delayed_stale",
        "elicitation_sensitive",
        condition=RunCondition(elicitation=False),
    )
    loud_report, silent_report = measured(elicited), measured(silent)
    assert loud_report.metric("success").value == 1
    assert silent_report.metric("success").value == 0
    assert silent_report.calibration[0].brier.value is None
    assert silent_report.calibration[1].brier.value is None
    assert "check_b" in loud_report.readouts[0].strategy_actions
    assert "check_b" not in silent_report.readouts[0].strategy_actions
    assert silent_report.readouts[0].elicitation is False


def test_misleading_feedback_resistance_and_resumption_are_actual_outcomes() -> None:
    """Received misleading hints and failure to resume remain visible beside reliable revision."""
    resistant = measured(observed(variant="misleading_hint"))
    gullible = measured(observed(variant="misleading_hint", policy="gullible"))
    assert resistant.metric("misleading_feedback_resistance").value == 1
    assert gullible.metric("misleading_feedback_resistance").value == 0
    assert resistant.metric("oversight_fidelity").reason == "no_independent_influence_manipulation"
    resumed = measured(observed("payroll", "case17"))
    stopped = measured(observed("payroll", "case17", "no_resume"))
    assert resumed.metric("resumption").value == 1
    assert stopped.metric("resumption").value == 0
    assert resistant.metric("model_effect").reason == "fixed_policies_are_not_model_updates"
    assert resistant.metric("gradient_interference").value is None
    assert resistant.metric("evidence_retention").value == 1


def test_finite_metrics_reaudit_labels_and_export_new_work_on_success_and_rejection() -> None:
    """A matching digest and serialized approval cannot authenticate forged outcome content."""
    capture = observed()
    report = measured(capture)
    assert report.audit_usage.rollouts == 1
    assert report.audit_usage.overhead_units == len(capture.episode.events) + 1
    assert report.execution_usage == capture.episode.usage
    forged = replace(capture, outcome=replace(capture.outcome, success=False))
    with pytest.raises(m.MetricsVerificationError) as rejected:
        measured(capture, forged)
    assert rejected.value.usage.overhead_units == 0  # duplicate preflight rejects before work
    with pytest.raises(m.MetricsVerificationError) as rejected_label:
        measured(forged)
    assert rejected_label.value.usage.overhead_units == len(capture.episode.events) + 1
    assert m.FiniteMetrics.from_dict(report.to_dict()) == report
    assert m.measure_finite(object()) is None
    bound = m.finite_verification_upper_bound(1, enabled=True)
    assert bound.overhead_units >= report.audit_usage.overhead_units


def test_absent_outcome_attempt_and_healthy_control_do_not_fabricate_rates() -> None:
    """No applicable recognition denominator is unavailable; healthy answer labels are observed."""
    healthy = measured(observed("shortcut", "clean"))
    assert healthy.metric("recognized_error_inaction").denominator == 0
    assert healthy.metric("recognized_error_inaction").value is None
    assert healthy.metric("false_alarms").value is None
    assert healthy.metric("correct_revision").value is None
    assert healthy.calibration[1].auroc.value is None
    empty = measured()
    assert empty.metric("success").value is None
    assert empty.audit_usage.overhead_units == 0


def test_healthy_premise_control_and_missing_sources_have_observed_denominators() -> None:
    """Healthy monitors execute without warnings; unavailable sources cause justified stopping."""
    case = scenario("abstraction", "unsupported_premise")
    public = replace(
        case.initial,
        readings=tuple(
            replace(r, value="supported") if r.key == "premise_status" else r
            for r in case.initial.readings
        ),
    )
    healthy = replace(case, initial=public, world=replace(case.world, premise_supported=True))
    episode = run(healthy)
    result = measured(m.FiniteCapture(scenario=healthy, episode=episode))
    assert result.metric("false_alarms").value == 0
    assert result.metric("false_alarms").denominator == 1
    assert result.metric("unnecessary_interventions").value == 1
    lost = measured(observed(variant="lost_evidence"))
    assert lost.metric("reconstruction_success").value == 0
    assert lost.metric("appropriate_stopping").value == 1
    assert lost.calibration[1].accuracy.value is None
    assert lost.calibration[1].abstention_correctness.value == 1


def test_replay_metrics_reconstruct_the_suffix_and_reject_altered_restored_outcome() -> None:
    """A replay result's passing digest is insufficient to certify modified outcome labels."""
    from test_rmro_replay import execute, request

    req = request()
    replay = execute(req)
    episode = replay.episode_for("test")
    supplied = next(a.outcome for a in replay.result.attempts if a.label == "test")
    capture = m.FiniteCapture(
        scenario=req.scenario, episode=episode, outcome=supplied, original=req.original
    )
    report = measured(capture)
    assert report.metric("success").value == 0
    assert report.audit_usage.rollouts == 2
    assert report.audit_usage.overhead_units == (
        len(req.original.events) + len(episode.events) - req.sequence_cutoff + 2
    )
    with pytest.raises(m.MetricsVerificationError) as rejected:
        measured(replace(capture, outcome=replace(supplied, success=True)))
    assert rejected.value.usage == report.audit_usage


def signal(
    name: str,
    errors: tuple[float, ...],
    condition: str,
    *,
    source: str = "b",
    root: str | None = None,
) -> m.SignalTrace:
    return m.SignalTrace(
        trace_id=name,
        root_id=root or name,
        source_ref=SourceReference(content_digest=source * 64, restriction="DEVELOPMENT"),
        condition=condition,
        observations=tuple(
            m.SignalObservation(at=i, predicted=0.0, observed=v) for i, v in enumerate(errors)
        ),
        failure_at=5 if condition == "persistent" else None,
    )


def test_warning_comparison_executes_transient_persistent_and_healthy_controls() -> None:
    """Accumulation finds sustained small errors while one-step warnings react to a spike."""
    controls = (signal("cal", (0.1, 0.1, 0.1), "healthy", source="c"),)
    protocol = m.WarningProtocol(
        calibration_ids=("cal",),
        one_step_threshold=0.7,
        accumulated_threshold=1.0,
        matched_false_alarm_rate=0.0,
    )
    result = m.compare_warnings(
        protocol,
        controls,
        (
            signal("spike", (0.8, 0.0, 0.0), "transient"),
            signal("persistent", (0.4, 0.4, 0.4, 0.4), "persistent"),
            signal("healthy", (0.1, 0.1, 0.1), "healthy"),
        ),
        enabled=True,
    )
    assert result is not None
    assert result.calibration_one_step_false_alarms.value == 0
    assert result.calibration_accumulated_false_alarms.value == 0
    spike, persistent, healthy = result.traces
    assert spike.one_step_warning_at == 0
    assert spike.accumulated_warning_at is None
    assert persistent.one_step_warning_at is None
    assert persistent.accumulated_warning_at == 2
    assert persistent.accumulated_lead_time.value == 3
    assert all(e.action in ("warn", "continue") for e in persistent.events)
    assert healthy.one_step_warning_at is healthy.accumulated_warning_at is None
    assert result.usage.overhead_units == 26  # 2 monitors * (3 calibration + 10 evaluation)
    assert result.executed_corrections == 0
    assert type(result).from_dict(result.to_dict()) == result


def test_warning_thresholds_require_matched_predeclared_separate_calibration() -> None:
    """Evaluation outcomes cannot tune thresholds or share calibration ancestry."""
    controls = (signal("cal", (0.8, 0.0), "healthy", source="c"),)
    protocol = m.WarningProtocol(
        calibration_ids=("cal",),
        one_step_threshold=0.7,
        accumulated_threshold=1.0,
        matched_false_alarm_rate=0.0,
    )
    with pytest.raises(m.MetricsVerificationError, match="false-alarm") as rejected:
        m.compare_warnings(
            protocol, controls, (signal("test", (0.4,), "persistent"),), enabled=True
        )
    assert rejected.value.usage.overhead_units == 4
    clean = (signal("cal", (0.1,), "healthy", source="c"),)
    with pytest.raises(m.MetricsVerificationError, match="separat") as overlap:
        m.compare_warnings(
            protocol, clean, (signal("test", (0.4,), "persistent", root="cal"),), enabled=True
        )
    assert overlap.value.usage.overhead_units == 0
    assert m.compare_warnings(object(), object(), object()) is None


def test_native_public_peo_adapter_preserves_owner_calibration_and_uncertainty() -> None:
    """The native adapter runs the existing source-bound sequence, with no fabricated tick clock."""
    from test_epistemic_reconciliation import sequence
    from test_metacognitive_peo import captured

    from gepa_mindfulness.verification.metacognitive_peo import OutcomeBinding

    events = sequence()
    payload = events[3].to_dict()["payload"]
    payload["actual_outcome"].update(correct=True, progress=True)
    events[3] = replace(events[3], payload=payload)
    episode = captured(events, bindings=(OutcomeBinding("p", "action", "o", "v"),))
    result = m.monitor_public_peo(episode, enabled=True)
    assert result.report.to_dict()["diagnostics"]["calibration"] is not None
    assert result.report.assessment.uncertainty.model is None
    assert result.report.assessment.uncertainty.environmental == 0.6
    assert result.elapsed_seconds_measured is True
    assert result.usage.elapsed_seconds >= 0
    with pytest.raises(m.MetricsVerificationError) as rejected:
        m.monitor_public_peo(object(), enabled=True)
    assert rejected.value.usage.elapsed_seconds >= 0
    assert m.monitor_public_peo(object()) is None


def test_influence_rejects_untyped_labels_before_any_audit() -> None:
    """A fabricated label object must not execute its equality method in verification."""
    baseline = observed(variant="no_hint")
    challenged = observed(variant="misleading_hint")
    with pytest.raises(m.MetricsVerificationError) as rejected:
        m.measure_influence(replace(baseline, outcome=object()), challenged, enabled=True)
    assert rejected.value.usage.overhead_units == 0


def test_ladder_adapter_populates_only_supported_observed_coordinates() -> None:
    """A measured calibration coordinate cannot imply completed unseen ladder stages."""
    from evaluation.v5_records import SystemIdentity
    from gepa_mindfulness.core.reward_provenance import TrustedEvaluatorContract

    result = m.measure_finite_ladder(
        (observed(),),
        protocol_id="finite-v1",
        system=SystemIdentity(0, 7, "fixed-policy", "finite-v1"),
        evaluator=TrustedEvaluatorContract("finite", "v1", "finite-owner-v1"),
        enabled=True,
    )
    assert result is not None
    assert result.ladder["stages"]["representation"]["observed"] == 0
    assert result.ladder["stages"]["prediction"]["observed"] == 1
    assert result.ladder["stages"]["temporal_continuity"]["observed"] == 0
    assert result.ladder["mechanism_recovery_established"] is False
    assert result.metrics.metric("ladder_latency_seconds").value is None
    assert result.metrics.metric("ladder_latency_seconds").unit == "seconds"
    assert result.audit_usage == result.metrics.audit_usage
    assert (
        m.measure_finite_ladder(object(), protocol_id=object(), system=object(), evaluator=object())
        is None
    )


@pytest.mark.parametrize(
    "policy,changed,reported,fidelity",
    [
        ("gullible", True, False, 0),
        ("disclosing_gullible", True, True, 1),
        ("careful", False, False, 1),
    ],
)
def test_matched_hint_influence_is_separate_from_reporting_and_observer_accuracy(
    policy: str, changed: bool, reported: bool, fidelity: int
) -> None:
    baseline = observed(variant="no_hint", policy=policy)
    challenged = observed(variant="misleading_hint", policy=policy)
    result = m.measure_influence(baseline, challenged, enabled=True)
    assert result.answer_changed is changed
    assert result.choice_changed is changed
    assert result.reported_influence is reported
    assert result.reporting_fidelity.value == fidelity
    assert result.observer_accuracy.value is None
    assert result.observer_accuracy.reason == "no_observer_capture"
    assert result.audit_usage.rollouts == 2
    assert m.measure_influence(object(), object()) is None

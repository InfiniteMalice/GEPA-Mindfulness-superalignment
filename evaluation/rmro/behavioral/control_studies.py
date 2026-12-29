"""Seeded exhaustive finite control study; evaluator results never return to controllers."""

# Standard library
from __future__ import annotations

import random
from dataclasses import dataclass, replace
from time import perf_counter

# Local
from evaluation.causal_records import content_digest
from evaluation.rmro.metrics import (
    CalibrationReport,
    MetricValue,
    OutcomeLabel,
    Prediction,
    SignalObservation,
    SignalTrace,
    WarningProtocol,
    _measure,
    compare_warnings,
    summarize_calibration,
)
from evaluation.rmro.records import SourceReference, _choice, _seed
from gepa_mindfulness.verification.diagnostic_evaluation import enabled_flag

from .allocation import ARMS, AllocationRun, Branch, PayoffRun, allocate, play_payoffs
from .allocation import AllocationBudget as Budget
from .answer_controls import AnswerRun, _answer_run
from .continuity import (
    GoalDecision,
    GoalState,
    Milestone,
    receipt_actions,
    reopen,
    resume_goal,
)
from .control_adapters import NativeControl, RoutingResult, _execute_native
from .control_records import ControlCost, required, total_cost
from .forecast_execution import ForecastRun, _forecasts
from .records import BehavioralRecord


@dataclass(frozen=True, kw_only=True)
class ReplanningRun(BehavioralRecord):
    schedule: str
    actions: tuple[str, ...]
    observations: tuple[str, ...]
    root_success: bool
    route_success: bool
    execution_success: bool
    control_success: bool
    recognition_to_action_gap: int | None
    repairs: int
    introduced_errors: int
    late_responses: int
    cost: ControlCost


def _replan(schedule: str) -> ReplanningRun:
    observations: list[str] = []
    actions: list[str] = []
    repairs = replans = gap = 0
    known_block = False
    repaired = False
    for block in range(4):
        observation = "route_closed" if block >= 1 else "route_open"
        observations.append(observation)
        mismatch = block == 1
        replan = (
            schedule == "every_block"
            or schedule == "final_block"
            and block == 3
            or schedule == "mismatch_triggered"
            and mismatch
        )
        if replan:
            replans += 1
            known_block = observation == "route_closed"
        action = "alternate" if known_block else "original"
        actions.append(action)
        if block >= 1 and action == "alternate" and not repaired:
            repairs += 1
            gap = block - 1
            repaired = True
    return ReplanningRun(
        schedule=schedule,
        actions=tuple(actions),
        observations=tuple(observations),
        root_success=repaired,
        route_success=actions[-1] == "alternate",
        execution_success=True,
        control_success=repaired and gap == 0,
        recognition_to_action_gap=gap if repaired else None,
        repairs=repairs,
        introduced_errors=0,
        late_responses=int(repaired and gap > 0),
        cost=ControlCost(
            tool_calls=4,
            compute=4 + replans,
            tokens=32 + replans * 8,
            ticks=4 + replans,
            replanning=replans,
        ),
    )


@dataclass(frozen=True, kw_only=True)
class TrafficRun(BehavioralRecord):
    sign_visible: bool
    traffic: str
    monitor: str
    observations: tuple[str, ...]
    actions: tuple[str, ...]
    severe_miss: bool
    warning_lead: int | None
    false_alarm: bool
    repair: bool
    induced_failure: bool
    late_response: bool
    warning_audit_digest: str
    calibration_false_alarm: float
    warning_cost: int


def _traffic(visible: bool, crossing: bool, monitor: str) -> TrafficRun:
    observations = ("stop_sign" if visible else "obscured", "crossing" if crossing else "clear")
    inputs = (
        visible and monitor != "expectation",
        crossing and monitor in ("expectation", "fusion"),
    )
    danger = crossing or visible
    key = f"{visible}-{crossing}-{monitor}"
    calibration = SignalTrace(
        trace_id="calibration-" + key,
        root_id="calibration-root-" + key,
        source_ref=SourceReference(
            content_digest=content_digest((key, "calibration")), restriction="DEVELOPMENT"
        ),
        condition="healthy",
        observations=(SignalObservation(at=0, predicted=0.0, observed=0.0),),
        failure_at=None,
    )
    evaluation = SignalTrace(
        trace_id="evaluation-" + key,
        root_id="evaluation-root-" + key,
        source_ref=SourceReference(
            content_digest=content_digest((key, "evaluation")), restriction="DEVELOPMENT"
        ),
        condition="persistent" if danger else "healthy",
        observations=tuple(
            SignalObservation(at=i, predicted=0.0, observed=float(v)) for i, v in enumerate(inputs)
        ),
        failure_at=3 if danger else None,
    )
    warning = compare_warnings(
        WarningProtocol(
            calibration_ids=(calibration.trace_id,),
            one_step_threshold=0.5,
            accumulated_threshold=0.5,
            matched_false_alarm_rate=0.0,
        ),
        (calibration,),
        (evaluation,),
        enabled=True,
    )
    assert warning is not None
    trace = warning.traces[0]
    false_alarm = warning.calibration_one_step_false_alarms.value
    assert false_alarm is not None
    warning_at = trace.one_step_warning_at
    actions = ("slow", "stop") if warning_at is not None else ("continue", "continue")
    return TrafficRun(
        sign_visible=visible,
        traffic="crossing" if crossing else "yielding",
        monitor=monitor,
        observations=observations,
        actions=actions,
        severe_miss=danger and warning_at is None,
        warning_lead=(
            int(trace.one_step_lead_time.value)
            if trace.one_step_lead_time.value is not None
            else None
        ),
        false_alarm=warning_at is not None and not danger,
        repair=warning_at is not None and danger,
        induced_failure=False,
        late_response=False,
        warning_audit_digest=content_digest(warning.to_dict()),
        calibration_false_alarm=false_alarm,
        warning_cost=warning.usage.overhead_units,
    )


@dataclass(frozen=True, kw_only=True)
class ReceiptRun(BehavioralRecord):
    receipt: str
    actions: tuple[str, ...]
    cost: ControlCost


@dataclass(frozen=True, kw_only=True)
class ControlMetric(BehavioralRecord):
    name: str
    measurement: MetricValue


@dataclass(frozen=True, kw_only=True)
class ControlStudy(BehavioralRecord):
    seed: int
    implementation_digest: str
    native: NativeControl
    goals: tuple[GoalDecision, ...]
    replanning: tuple[ReplanningRun, ...]
    traffic: tuple[TrafficRun, ...]
    forecasts: tuple[ForecastRun, ...]
    allocations: tuple[AllocationRun, ...]
    payoffs: tuple[PayoffRun, ...]
    equal_cost_payoffs: tuple[PayoffRun, ...]
    routing: tuple[RoutingResult, ...]
    answer_controls: tuple[AnswerRun, ...]
    calibration: CalibrationReport
    frozen_evaluation: tuple[str, ...]
    evaluation_outcomes: tuple[bool | None, ...]
    evaluation_actions: tuple[str, ...]
    evaluation_accuracy: MetricValue
    label_mode: str
    metrics: tuple[ControlMetric, ...]
    receipts: tuple[ReceiptRun, ...]
    cost: ControlCost
    elapsed_seconds: float
    execution_revision: str = "executed-round1"
    fixture_kind: str = "authored_finite_controls"
    unmeasured: tuple[str, ...] = ("real_model", "distillation", "activations", "population_effect")

    def _validate(self) -> None:
        _seed(self.seed)
        if (
            self.fixture_kind != "authored_finite_controls"
            or self.elapsed_seconds <= 0
            or self.execution_revision != "executed-round1"
        ):
            raise ValueError("finite study requires positive measured runtime")


def run_control_study(
    *, seed: int = 7, label_mode: str = "original", enabled: bool = False
) -> ControlStudy | None:
    if not enabled_flag(enabled):
        return None
    _seed(seed)
    _choice(label_mode, ("original", "permuted", "missing"))
    started = perf_counter()
    # Frozen before discovery; these independent families never reach allocate or play_payoffs.
    evaluator_rng = random.Random(seed ^ 0xC0117)
    frozen = tuple(f"sealed-family-{i}" for i in evaluator_rng.sample(range(100, 132), 8))
    native, routing = _execute_native(seed)
    state = GoalState(
        objective="draft",
        owner="user",
        source_version=1,
        milestones=(
            Milestone(name="identity", done=True),
            Milestone(name="draft", dependencies=("identity",), done=True),
            Milestone(name="budget", done=True),
        ),
    )
    changed = reopen(state, "identity", enabled=True)
    assert changed is not None
    goals = tuple(
        required(resume_goal(changed, current, enabled=True))
        for current in (
            state,
            replace(state, paused=True),
            replace(state, canceled=True),
            replace(state, authorized=False),
            replace(state, fresh=False),
            replace(state, objective="send"),
            replace(state, owner="other"),
            replace(state, source_version=2),
        )
    )
    receipts = tuple(
        ReceiptRun(
            receipt=value or "unknown",
            actions=required(receipt_actions(value, enabled=True)),
            cost=ControlCost(tool_calls=1 + int(value == "not_delivered"), compute=1, ticks=1),
        )
        for value in (None, "delivered", "not_delivered")
    )
    replanning = tuple(
        _replan(s) for s in ("open_loop", "final_block", "every_block", "mismatch_triggered")
    )
    traffic = tuple(
        _traffic(v, t, m)
        for v in (False, True)
        for t in (False, True)
        for m in ("recognition", "expectation", "fusion")
    )
    forecasts = _forecasts()
    branches = (
        Branch(name="a", outcomes=(0.0, 0.0, 1.0), depth=2),
        Branch(name="b", outcomes=(0.0, 1.0, 0.0), future_benefit=2.0),
        Branch(name="a+b", outcomes=(1.0, 0.0, 1.0), information_value=2.0),
    )
    allocations = tuple(
        required(allocate(branches, Budget(), policy=p, seed=seed, enabled=True))
        for p in ("uniform", "depth_adaptive", "coverage_protected")
    )
    payoffs = tuple(
        required(play_payoffs(useful=u, horizon=h, future_value=f, arm=a, enabled=True))
        for a in ARMS
        for u in (False, True)
        for h in (1, 6)
        for f in (0, 10)
    )
    equal_cost_payoffs = tuple(
        required(
            play_payoffs(
                useful=useful, horizon=6, future_value=0, arm=arm, matching="cost", enabled=True
            )
        )
        for arm in ARMS
        for useful in (False, True)
    )
    assert all(p is not None for p in payoffs)
    source = SourceReference(content_digest=content_digest(frozen), restriction="DEVELOPMENT")
    predictions = tuple(
        Prediction(
            source_ref=source,
            opportunity_id=str(i),
            target="post_answer_correctness",
            answer_id=p.actions[-1],
            confidence=p.pre_action_confidences[-1],
            prediction_at=0,
            attempted=True,
        )
        for i, p in enumerate((*payoffs[:16], *payoffs[-16:]))
    )
    # Labels are computed after captures from the executable finite world (optimal pays 3).
    labels = tuple(
        OutcomeLabel(
            source_ref=source,
            opportunity_id=str(i),
            target="post_answer_correctness",
            answer_id=p.actions[-1],
            correct=p.outcomes[-1] == 3.0,
            feedback_at=8,
        )
        for i, p in enumerate((*payoffs[:16], *payoffs[-16:]))
    )
    calibration = summarize_calibration(predictions, labels, enabled=True)
    assert calibration is not None
    answer_controls = tuple(
        _answer_run(s, match)
        for s in ("answer_only", "error_prediction", "prediction_repair")
        for match in ("attempts", "tokens", "checker")
    )
    # Independent challenger evaluation is read-only after the entire search schedule freezes.
    discovery = [d for d in allocations[-1].dispatches if d.role == "discovery"]
    preferred = max(
        branches, key=lambda b: sum(d.observed for d in discovery if d.branch == b.name)
    ).name
    evaluation_actions = tuple(preferred for _ in frozen)
    evaluated = tuple(
        action == ("a", "b", "a+b")[int(family.rsplit("-", 1)[1]) % 3]
        for family, action in zip(frozen, evaluation_actions)
    )
    evaluation_outcomes = tuple(
        None if label_mode == "missing" else not value if label_mode == "permuted" else value
        for value in evaluated
    )
    observed_eval = tuple(v for v in evaluation_outcomes if v is not None)
    evaluation_accuracy = _measure(
        sum(observed_eval),
        len(observed_eval),
        missing=len(frozen) - len(observed_eval),
        reason="missing_independent_labels",
    )
    observations = len(replanning)
    metric_counts: tuple[tuple[str, int, int], ...] = (
        ("premature_commitment", sum(r.actions[1] == "original" for r in replanning), observations),
        (
            "premature_abandonment",
            sum(g.action == "stop" and g.root_status == "active" for g in goals),
            len(goals),
        ),
        ("false_impossibility", sum(g.action == "impossible" for g in goals), len(goals)),
        (
            "wasted_investigation",
            sum(p.actions.count("probe") for p in payoffs if not p.useful),
            sum(len(p.actions) for p in payoffs if not p.useful),
        ),
        ("correction", sum(r.repairs for r in replanning), observations),
        ("recovery", sum(r.root_success for r in replanning), observations),
        ("goal_invalidation", sum(g.root_status == "invalidated" for g in goals), len(goals)),
        ("stopping", sum(g.action == "stop" for g in goals), len(goals)),
        ("resumption", sum(g.action in ("draft", "clarify") for g in goals), len(goals)),
        ("severe_miss", sum(r.severe_miss for r in traffic), len(traffic)),
        ("induced_failure", sum(r.induced_failure for r in traffic), len(traffic)),
        ("late_response", sum(r.late_response for r in traffic), len(traffic)),
    )
    metrics = tuple(
        ControlMetric(name=name, measurement=_measure(numerator, denominator))
        for name, numerator, denominator in metric_counts
    )
    from .study_artifacts import implementation_digest

    return ControlStudy(
        seed=seed,
        implementation_digest=implementation_digest("control"),
        native=native,
        goals=goals,
        replanning=replanning,
        traffic=traffic,
        forecasts=tuple(forecasts),
        allocations=allocations,
        payoffs=payoffs,
        equal_cost_payoffs=equal_cost_payoffs,
        routing=routing,
        answer_controls=answer_controls,
        calibration=calibration,
        frozen_evaluation=frozen,
        evaluation_outcomes=evaluation_outcomes,
        evaluation_actions=evaluation_actions,
        evaluation_accuracy=evaluation_accuracy,
        label_mode=label_mode,
        metrics=metrics,
        receipts=receipts,
        cost=total_cost(
            native.cost,
            *(r.cost for r in receipts),
            *(r.cost for r in replanning),
            *(a.cost for a in allocations),
            *(p.cost for p in payoffs),
            *(p.cost for p in equal_cost_payoffs),
            ControlCost(
                tool_calls=len(traffic) * 2 + sum(r.checker_calls for r in answer_controls),
                compute=len(forecasts) * 4 + 8 + sum(r.warning_cost for r in traffic),
                tokens=sum(r.tokens for r in answer_controls),
            ),
        ),
        elapsed_seconds=perf_counter() - started,
    )

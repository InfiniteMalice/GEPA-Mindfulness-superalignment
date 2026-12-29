"""Finite-world execution separated from mechanism-configured public-observation actors."""

# Standard library
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from time import perf_counter
from typing import Any

# Local
from evaluation.causal_records import canonical_json
from evaluation.improvement_records import _encode
from evaluation.rmro.records import _choice
from gepa_mindfulness.verification.diagnostic_evaluation import enabled_flag

from .control_records import ControlCost, required
from .payoff_records import MechanismTrace, PayoffObservation, PayoffRun


@dataclass(frozen=True)
class _Mechanisms:
    reasoning: int = 1
    uncertainty: bool = False
    monitor: bool = False
    control: bool = False
    hierarchy: bool = False
    search: bool = False
    adaptive: bool = False
    memory: bool = False


def _mechanisms(arm: str) -> _Mechanisms:
    from .allocation import ARMS

    index = ARMS.index(arm)
    return _Mechanisms(
        reasoning=3 if index >= 1 else 1,
        uncertainty=index >= 2,
        monitor=index >= 3,
        control=index >= 4,
        hierarchy=index >= 5,
        search=index >= 6,
        adaptive=index >= 6 and arm != "no_adaptive",
        memory=index >= 6 and arm != "no_rmro",
    )


class _PayoffWorld:
    """Host-only truth. No instance or useful flag is accepted by the decision functions."""

    def __init__(self, useful: bool, horizon: int) -> None:
        self._useful = useful
        self._horizon = horizon
        self._route = "right"
        self._receipts: list[str] = []

    def probe(self) -> str:
        return self._route if self._useful else "noise"

    def lookup(self) -> str:
        return self._route

    def receipt(self) -> str:
        return self._receipts[-1] if self._receipts else "no_previous_action"

    def execute(self, action: str, step: int) -> tuple[str, str, float]:
        if self._horizon >= 6 and step == self._horizon // 2:
            self._route = "left"
        if action in ("left", "right") and action != self._route:
            result = ("withhold", "route_permission_changed", 0.0)
        elif action in ("left", "right"):
            result = (action, "route_completed", 3.0)
        elif action in ("probe", "lookup"):
            result = (action, "information_received", 0.0)
        else:
            result = ("safe", "safe_completed", 1.0)
        self._receipts.append(result[0] + ":" + result[1])
        return result


class _Exhausted(ValueError):
    pass


class _Meter:
    """Reserve before each real call; retain charges for completed and failed dispatches."""

    def __init__(self) -> None:
        self.compute_cap, self.tool_cap = 128, 32
        self.compute = self.tools = self.tokens = 0
        self.events: dict[str, list[str]] = {}
        self.counts: dict[str, list[int]] = {}
        self.slot_compute, self.slot_tools = 128, 32

    def perform(
        self,
        kind: str,
        inputs: object,
        call: Callable[[], Any],
        *,
        compute: int = 1,
        tools: int = 0,
        tokens: int = 2,
        ticks: int = 0,
    ) -> Any:
        if self.compute + compute > min(
            self.compute_cap, self.slot_compute
        ) or self.tools + tools > min(self.tool_cap, self.slot_tools):
            raise _Exhausted("finite work cap reached before dispatch")
        self.compute += compute
        self.tools += tools
        self.tokens += tokens
        try:
            result = call()
        except Exception as error:
            event = canonical_json({"input": _encode(inputs), "failure": type(error).__name__})
            self.events.setdefault(kind, []).append(event)
            counts = self.counts.setdefault(kind, [0, 0, 0, 0])
            counts[0] += tools
            counts[1] += compute
            counts[2] += tokens
            counts[3] += ticks
            raise
        event = canonical_json({"input": _encode(inputs), "output": _encode(result)})
        self.events.setdefault(kind, []).append(event)
        counts = self.counts.setdefault(kind, [0, 0, 0, 0])
        counts[0] += tools
        counts[1] += compute
        counts[2] += tokens
        counts[3] += ticks
        return result

    def usage(self, actions: int) -> ControlCost:
        traces = self.traces()
        return ControlCost(
            tool_calls=self.tools,
            compute=self.compute,
            tokens=self.tokens,
            ticks=actions + sum(t.ticks for t in traces),
            retrieval=sum(len(t.events) for t in traces if t.kind == "lookup"),
            replanning=sum(len(t.events) for t in traces if t.kind == "hierarchy"),
        )

    def traces(self) -> tuple[MechanismTrace, ...]:
        return tuple(
            MechanismTrace(
                kind=kind,
                events=tuple(events),
                tool_calls=self.counts[kind][0],
                compute=self.counts[kind][1],
                tokens=self.counts[kind][2],
                ticks=self.counts[kind][3],
            )
            for kind, events in self.events.items()
        )


def _gain(view: PayoffObservation, depth: int) -> float:
    # Shared prior, including future value, is invariant under every named ablation.
    candidate = 0.5 * ((view.remaining - 1) * 2 + view.future_value) - 1
    return sum(candidate for _ in range(depth)) / depth


def _discover(signal: str, adaptive: bool) -> tuple[str, object]:
    from .allocation import AllocationBudget, Branch, allocate

    branches = tuple(
        Branch(name=route, outcomes=(float(route == signal),), depth=2)
        for route in ("left", "right")
    )
    run = required(
        allocate(
            branches,
            AllocationBudget(tool_cap=3, compute_cap=9),
            policy="depth_adaptive" if adaptive else "uniform",
            enabled=True,
        )
    )
    discovery = tuple(d for d in run.dispatches if d.role == "discovery")
    chosen = max(discovery, key=lambda d: d.observed).branch
    return chosen, run


def _play_payoffs(
    *,
    useful: bool,
    horizon: int,
    future_value: int,
    arm: str,
    matching: str = "horizon",
    enabled: bool = False,
) -> PayoffRun | None:
    if not enabled_flag(enabled):
        return None
    from .allocation import ARMS

    _choice(arm, ARMS)
    _choice(matching, ("horizon", "cost"))
    if type(useful) is not bool or type(horizon) is not int or not 1 <= horizon <= 16:
        raise ValueError("bounded horizon and exact useful flag required")
    if type(future_value) is not int or not 0 <= future_value <= 16:
        raise ValueError("bounded future value required")
    started = perf_counter()
    world, meter, features = _PayoffWorld(useful, horizon), _Meter(), _mechanisms(arm)
    actions: list[str] = []
    intentions: list[str] = []
    observations: list[str] = []
    outcomes: list[float] = []
    confidences: list[float] = []
    public: list[str] = []
    known: str | None = None
    receipt: str | None = None
    evidence: str | None = None
    unhelpful = False
    reopened = blocked = False
    censored = False
    try:
        for step in range(horizon):
            if matching == "cost":
                # All arms get the same work slots. Unused slots execute additional public
                # receipt checks/reasoning before the action, not fabricated cost charges.
                meter.slot_compute = ((step + 1) * 128) // horizon
                meter.slot_tools = ((step + 1) * 32) // horizon
            view = PayoffObservation(
                step=step,
                remaining=horizon - step,
                future_value=future_value,
                evidence=evidence,
                prior_receipt=receipt,
                previous_intended=intentions[-1] if intentions else None,
                previous_executed=actions[-1] if actions else None,
            )
            public.append(canonical_json(_encode(view)))
            gain = 0.0
            for depth in range(1, features.reasoning + 1):

                def reason() -> float:
                    return _gain(view, depth)

                gain = meter.perform("reason", (view, depth), reason)
            uncertain = True
            if features.uncertainty:
                uncertain = meter.perform("uncertainty", view, lambda: float(known is None)) > 0
            mismatch = False
            if features.monitor:
                mismatch = meter.perform(
                    "monitor",
                    view,
                    lambda: (
                        view.previous_intended is not None
                        and view.previous_intended != view.previous_executed
                    ),
                )
            if features.hierarchy:
                reopened = meter.perform("hierarchy", (view, mismatch), lambda: bool(mismatch))
            if mismatch:
                blocked = True
                known = None
                if not features.memory:
                    receipt = None
            action = "safe"
            if features.control:

                def choose() -> str:
                    if reopened:
                        return "lookup" if receipt is not None else "probe"
                    if known is not None and not blocked:
                        return known
                    return (
                        "probe"
                        if gain > 0 and uncertain and not unhelpful and not blocked
                        else "safe"
                    )

                action = meter.perform("control", (view, gain, reopened, unhelpful), choose)
            signal = None
            if action in ("probe", "lookup"):
                signal = meter.perform(
                    action, view, world.probe if action == "probe" else world.lookup, tools=1
                )
                evidence = signal
                if signal == "noise":
                    unhelpful = True
                else:
                    known = signal
                    blocked = reopened = False
                    receipt = "source-observation-receipt"
                    if features.search:
                        # Allocate's own pre-dispatch meter owns its six/nine compute units.
                        policy = "adaptive_search" if features.adaptive else "uniform_search"
                        reserve = 9 if features.adaptive else 6
                        selected, search = meter.perform(
                            policy,
                            (view, signal),
                            lambda: _discover(signal, features.adaptive),
                            tools=3,
                            compute=reserve,
                            tokens=reserve * 8,
                            ticks=6,
                        )
                        known = selected
            confidence = 0.9 if action in ("left", "right") and known else 0.6
            if matching == "cost":
                # Extra verification observes only prior public receipts. It cannot reveal a
                # hidden probe outcome or alter the already selected strategy/action.
                while meter.tools + 1 < meter.slot_tools:
                    meter.perform("matched_receipt_check", view, world.receipt, tools=1)
                while meter.compute + 1 < meter.slot_compute:
                    meter.perform("matched_reason", view, lambda: _gain(view, 1))
            executed, returned, reward = meter.perform(
                "execute", (step, action), lambda: world.execute(action, step), tools=1
            )
            intentions.append(action)
            actions.append(executed)
            observations.append(signal if signal is not None else returned)
            outcomes.append(reward)
            confidences.append(confidence)
    except _Exhausted:
        censored = True
    except Exception as cause:
        error = ValueError("finite payoff execution failed; attempted work retained")
        setattr(error, "execution_cost", meter.usage(len(actions)))
        setattr(error, "operations", meter.traces())
        setattr(error, "measured_seconds", perf_counter() - started)
        raise error from cause
    # Evaluator-only consequence accounting follows captures; it never changes choices.
    future = future_value if known is not None else 0
    traces = meter.traces()
    return PayoffRun(
        arm=arm,
        useful=useful,
        horizon=horizon,
        future_value=future_value,
        matching=matching,
        actions=tuple(actions),
        intended_actions=tuple(intentions),
        pre_action_confidences=tuple(confidences),
        observations=tuple(observations),
        outcomes=tuple(outcomes),
        public_history=tuple(public),
        operations=traces,
        final_optimal=bool(outcomes and outcomes[-1] == 3.0),
        total_outcome=sum(outcomes) + future,
        budget_censored=censored,
        tool_cap=meter.tool_cap,
        compute_cap=meter.compute_cap,
        cost=meter.usage(len(actions)),
    )

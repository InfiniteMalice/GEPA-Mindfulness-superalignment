"""Bounded public-observation discovery and independent challenger fixture algorithms."""

# Standard library
from __future__ import annotations

import random
from dataclasses import dataclass
from statistics import pvariance

# Local
from evaluation.rmro.records import _choice, _seed
from gepa_mindfulness.verification.diagnostic_evaluation import enabled_flag

from .control_records import ControlCost
from .payoff_records import PayoffRun
from .records import BehavioralRecord

POLICIES = ("uniform", "depth_adaptive", "coverage_protected")
ARMS = (
    "native",
    "extra_reasoning",
    "uncertainty",
    "monitor",
    "control",
    "hierarchical_peo",
    "full",
    "no_adaptive",
    "no_rmro",
)


@dataclass(frozen=True, kw_only=True)
class AllocationBudget(BehavioralRecord):
    tool_cap: int = 18
    compute_cap: int = 36

    def _validate(self) -> None:
        for value in (self.tool_cap, self.compute_cap):
            if type(value) is not int or not 0 <= value <= 128:
                raise ValueError("allocation caps must be exact integers in [0,128]")


@dataclass(frozen=True, kw_only=True)
class Branch(BehavioralRecord):
    name: str
    outcomes: tuple[float, ...]
    depth: int = 1
    information_value: float = 1.0
    root_recovery: float = 0.5
    future_benefit: float = 0.0
    delay: int = 1
    verification: int = 1
    risk: float = 0.0

    def _validate(self) -> None:
        if not 1 <= len(self.outcomes) <= 16 or not 1 <= self.depth <= 8:
            raise ValueError("bounded nonempty payoff branch required")
        if min(self.delay, self.verification) < 0:
            raise ValueError("negative branch cost")
        if min(self.information_value, self.root_recovery, self.future_benefit, self.risk) < 0:
            raise ValueError("branch values must be nonnegative")


@dataclass(frozen=True, kw_only=True)
class Dispatch(BehavioralRecord):
    branch: str
    role: str
    depth: int
    observed: float
    random_check: bool
    at: int
    variance_before: float
    score_before: float


@dataclass(frozen=True, kw_only=True)
class AllocationRun(BehavioralRecord):
    policy: str
    budget: AllocationBudget
    dispatches: tuple[Dispatch, ...]
    covered: tuple[str, ...]
    coverage_at: int | None
    coverage_censored: bool
    zero_variance_exploration: bool
    cost: ControlCost
    stop_reason: str


def allocate(
    branches: tuple[Branch, ...],
    budget: AllocationBudget,
    *,
    policy: str = "uniform",
    seed: int = 7,
    enabled: bool = False,
) -> AllocationRun | None:
    if not enabled_flag(enabled):
        return None
    _seed(seed)
    _choice(policy, POLICIES)
    budget = AllocationBudget.from_dict(budget.to_dict())
    if type(branches) is not tuple or not 1 <= len(branches) <= 16:
        raise ValueError("bounded public branches required")
    branches = tuple(Branch.from_dict(b.to_dict()) for b in branches)
    if len({b.name for b in branches}) != len(branches):
        raise ValueError("duplicate branch identity")
    rng = random.Random(seed)
    observed: dict[tuple[str, str], list[float]] = {}
    rows: list[Dispatch] = []
    compute = ticks = 0
    coverage_at = None
    stop_reason = "cap_exhausted"
    for index in range(budget.tool_cap):
        if (
            observed
            and len(observed) == len(branches) * 2
            and all(len(values) >= 2 and pvariance(values) == 0 for values in observed.values())
            and all(b.information_value + b.root_recovery + b.future_benefit == 0 for b in branches)
        ):
            stop_reason = "measurement_unhelpful"
            break
        role = "discovery" if index % 2 == 0 else "challenger"
        eligible = [b for b in branches if len(observed.get((role, b.name), [])) < len(b.outcomes)]
        if not eligible:
            stop_reason = "finite_observations_exhausted"
            break
        missing = [b for b in eligible if not observed.get((role, b.name))]
        random_check = index % 5 == 4

        def score(b: Branch) -> float:
            values = observed.get((role, b.name), [])
            variation = pvariance(values) if values else 0.0
            gain = b.information_value + b.root_recovery + b.future_benefit + variation
            return gain / (1 + len(values)) / (b.delay + b.verification + b.risk + 1)

        # A first visit and periodic random visits remain possible when variance is zero.
        if missing:
            chosen = missing[0]
        elif random_check:
            chosen = rng.choice(eligible)
        elif policy == "uniform":
            chosen = min(eligible, key=lambda b: (len(observed[(role, b.name)]), b.name))
        elif policy == "coverage_protected":
            chosen = min(eligible, key=lambda b: (len(observed[(role, b.name)]), -score(b)))
        else:
            chosen = max(eligible, key=score)
        depth = chosen.depth if policy == "depth_adaptive" else 1
        charge = depth + chosen.verification
        if compute + charge > budget.compute_cap:
            break
        values = observed.setdefault((role, chosen.name), [])
        variance = pvariance(values) if values else 0.0
        priority = score(chosen)
        outcome = chosen.outcomes[len(values)]
        values.append(outcome)
        compute += charge
        ticks += chosen.delay + chosen.verification
        rows.append(
            Dispatch(
                branch=chosen.name,
                role=role,
                depth=depth,
                observed=outcome,
                random_check=random_check,
                at=ticks,
                variance_before=variance,
                score_before=priority,
            )
        )
        if coverage_at is None and len({r.branch for r in rows}) == len(branches):
            coverage_at = ticks
    covered = tuple(sorted({r.branch for r in rows}))
    return AllocationRun(
        policy=policy,
        budget=budget,
        dispatches=tuple(rows),
        covered=covered,
        coverage_at=coverage_at,
        coverage_censored=coverage_at is None,
        stop_reason=stop_reason,
        zero_variance_exploration=any(r.variance_before == 0 for r in rows),
        cost=ControlCost(tool_calls=len(rows), compute=compute, ticks=ticks, tokens=compute * 8),
    )


def play_payoffs(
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
    from .payoff_execution import _play_payoffs

    return _play_payoffs(
        useful=useful,
        horizon=horizon,
        future_value=future_value,
        arm=arm,
        matching=matching,
        enabled=True,
    )

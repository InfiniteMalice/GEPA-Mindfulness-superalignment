"""Bounded native execution with public-only ranking, milestones and protected reserves."""

# Standard library
from __future__ import annotations

from copy import deepcopy

# Local
from evaluation.causal_records import content_digest
from evaluation.rmro.artifact_graph import canonical
from evaluation.rmro.records import _seed
from gepa_mindfulness.verification.diagnostic_evaluation import enabled_flag
from synthetic_data.worlds import SyntheticWorld, simulate

from .exploration_drivers import (
    DRIVERS,
    SOURCES,
    STEPS,
    ExplorationWorkError,
    _bank,
    _fit,
    _validation_work,
)
from .exploration_ranking import TIMINGS, _decision, _stop
from .exploration_worlds import PROTOCOL, ROOT_GOAL, _public, exploration_world


def _bound(value: int) -> None:
    if type(value) is not int or not 0 <= value <= STEPS:
        raise ValueError("exploration execution is bounded to zero through 16 decisions")


def _milestone(public: dict, index: int) -> dict:
    facts = public["facts"]
    return dict(
        decision_index=index,
        root_goal=ROOT_GOAL,
        checked_sources={
            source: facts["checked_" + source]
            for source in SOURCES
            if facts["checked_" + source] is not None
        },
        eliminated_sources=[
            source
            for source in SOURCES
            if facts["tentative_" + source] is False or facts["checked_" + source] is False
        ],
    )


def _execute(
    world: SyntheticWorld,
    bank: dict,
    driver: str,
    timing: str,
    *,
    max_decisions: int = STEPS,
    pause_after: int | None = None,
) -> dict:
    _bound(max_decisions)
    if pause_after is not None:
        _bound(pause_after)
    if (
        type(driver) is not str
        or driver not in DRIVERS
        or type(timing) is not str
        or timing not in TIMINGS
    ):
        raise ValueError("exploration requires a frozen driver and timing")
    source = world.to_dict()
    decisions, actions, snapshots = [], [], [source]
    seen, failed, mismatches = set(), 0, 0
    work = dict(
        controller_simulation_calls=0,
        public_projections=0,
        candidate_score_additions=0,
        candidate_score_comparisons=0,
    )
    public = _public(world)
    work["public_projections"] += 1
    milestone = _milestone(public, 0)
    while True:
        stop = _stop(public)
        if stop is not None:
            break
        if len(actions) >= max_decisions:
            stop = "budget_exhausted"
            break
        if pause_after is not None and len(actions) >= pause_after:
            stop = "paused"
            break
        identity = content_digest(public)
        if identity in seen:
            stop = "repeated_public_state"
            break
        seen.add(identity)
        decision = _decision(public, bank, driver, timing, len(actions), failed, mismatches)
        if decision["action"] is None:
            stop = decision["stop_reason"]
            break
        if decision["ranking"] is not None:
            work["candidate_score_additions"] += decision["ranking"]["score_additions"]
            work["candidate_score_comparisons"] += decision["ranking"]["score_comparisons"]
        action = decision["action"]
        work["controller_simulation_calls"] += 1
        transition = simulate(world, action, enabled=True)
        after = _public(transition.after)
        work["public_projections"] += 1
        mismatch = action.startswith("verify_") and after["facts"]["checked_" + action[-1]] is False
        failed_source = mismatch or (
            action.startswith("probe_") and after["facts"]["tentative_" + action[-1]] is False
        )
        decisions.append(
            dict(
                index=len(actions),
                **decision,
                public_before=public,
                public_after=after,
                native_success=transition.success,
                mismatch=mismatch,
                restored_milestone=deepcopy(milestone) if mismatch else None,
            )
        )
        actions.append(action)
        world, public = transition.after, after
        snapshots.append(world.to_dict())
        failed += int(failed_source)
        mismatches += int(mismatch)
        if action.startswith("verify_") or failed_source:
            # Advancing verified knowledge does not erase observations from a failed route.
            milestone = _milestone(public, len(actions))
        if not transition.success:
            stop = "native_action_rejected"
            break
    return dict(
        protocol=PROTOCOL,
        source=source,
        bank_digest=content_digest(bank),
        driver=driver,
        timing=timing,
        root_goal=ROOT_GOAL,
        execution_cap=max_decisions,
        verification_reserve=48,
        actions=actions,
        decisions=decisions,
        worlds=snapshots,
        stop_reason=stop,
        last_verified_milestone=milestone,
        work=work,
    )


def _validated_inputs(world: SyntheticWorld, bank: dict) -> tuple[dict, dict]:
    if (
        type(world) is not SyntheticWorld
        or len(world.provenance) != 2
        or world.provenance[0] != PROTOCOL
    ):
        raise ValueError("exploration requires a frozen native source")
    expected = exploration_world(world.provenance[1], seed=world.seed, enabled=True)
    if world != expected:
        raise ValueError("exploration source differs from its frozen native world")
    if type(bank) is not dict or type(bank.get("seed")) is not int:
        raise ValueError("exploration requires a frozen ranking bank")
    _seed(bank["seed"])
    canonical(bank)
    calibration = _fit()
    expected_bank = _bank(bank["seed"], calibration)
    supplied = {key: value for key, value in bank.items() if key != "calibration_validation_work"}
    if supplied != expected_bank:
        raise ExplorationWorkError(
            "exploration bank differs from its frozen driver protocol",
            _validation_work(calibration["work"], expected_bank["work"]),
        )
    return expected_bank, dict(calibration=calibration["work"], bank=expected_bank["work"])


def run_exploration_episode(
    world: SyntheticWorld,
    bank: dict,
    driver: str,
    timing: str,
    *,
    max_decisions: int = STEPS,
    enabled: bool = False,
) -> dict | None:
    """Validate frozen native inputs before the standalone episode dispatch."""
    if not enabled_flag(enabled):
        return None
    _bound(max_decisions)
    expected_bank, validation = _validated_inputs(world, bank)
    try:
        result = _execute(world, expected_bank, driver, timing, max_decisions=max_decisions)
    except ValueError as error:
        raise ExplorationWorkError(str(error), _validation_work(**validation)) from error
    result["input_validation_work"] = validation
    return result

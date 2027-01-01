"""Native PEO, independently ordered transition audits and bounded offline continuation."""

# Standard library
from __future__ import annotations

import json
import random

# Local
from evaluation.causal_records import content_digest
from evaluation.rmro.artifact_graph import canonical
from gepa_mindfulness.verification.diagnostic_evaluation import enabled_flag
from gepa_mindfulness.verification.epistemic_state import EpistemicContext
from mindful_trace_gepa.event_sequence import EvaluatedSystemVersion
from synthetic_data.world_peo import EpisodeStep, build_episode
from synthetic_data.worlds import SyntheticWorld, simulate

from .exploration_drivers import (
    DRIVERS,
    STEPS,
    ExplorationWorkError,
    _stream_seed,
    _validation_work,
)
from .exploration_execution import _execute, _validated_inputs
from .exploration_ranking import TIMINGS
from .exploration_worlds import ROOT_GOAL

PROTOCOL = "cooperation-native-exploration-replay-v1"


class ReplayMismatch(ExplorationWorkError):
    """Retain already-consumed verification work when native reconstruction rejects input."""


def _json(value: object) -> object:
    # Native dataclass exports retain string enums and tuples; normalize at this boundary.
    return json.loads(json.dumps(value, allow_nan=False, ensure_ascii=False))


def _audit(worlds: list, actions: list[str], seed: int) -> dict:
    if not 0 <= len(actions) <= STEPS or len(worlds) != len(actions) + 1:
        raise ValueError("native exploration audit requires a bounded complete transition chain")
    order = list(range(len(actions)))
    random.Random(_stream_seed("verification", seed)).shuffle(order)
    receipts = [None] * len(actions)
    for index in order:
        before = SyntheticWorld.from_dict(worlds[index])
        expected_after = SyntheticWorld.from_dict(worlds[index + 1])
        transition = simulate(before, actions[index], enabled=True)
        receipts[index] = dict(
            receipt_id=content_digest(
                dict(index=index, before=before.digest, action=actions[index])
            ),
            index=index,
            before_digest=before.digest,
            after_digest=transition.after.digest,
            consistent=transition.after == expected_after,
            requirements_and_permission_satisfied=transition.reason == "proceed",
            native_success=transition.success,
        )
    return dict(verification_order=order, receipts=receipts, simulation_calls=len(actions))


def _capture_episode(
    source: SyntheticWorld, bank: dict, driver: str, timing: str, *, pause_after: int | None = None
) -> dict:
    run = _json(_execute(source, bank, driver, timing, pause_after=pause_after))
    identifier = (
        "exploration:"
        + content_digest(
            dict(source=source.digest, bank=run["bank_digest"], driver=driver, timing=timing)
        )[:20]
    )
    native = None
    if run["actions"]:
        native = _json(
            build_episode(
                source,
                tuple(EpisodeStep(action, 0.5, 0.5) for action in run["actions"]),
                context=EpistemicContext(identifier, 0, EvaluatedSystemVersion("fixed", PROTOCOL)),
                episode_id=identifier,
                start_timestamp="2000-01-01T00:00:00Z",
                enabled=True,
            )
        )
        if canonical(native["worlds"]) != canonical(run["worlds"]):
            raise ReplayMismatch("native PEO differs from controller transitions", run["work"])
    audit_seed = _stream_seed("audit-order:" + identifier, source.seed)
    audit = _audit(run["worlds"], run["actions"], audit_seed)
    length = len(run["actions"])
    work = dict(
        **run["work"],
        peo_simulation_calls=2 * length,
        audit_simulation_calls=audit["simulation_calls"],
        native_simulation_calls=4 * length,
        peo_events=0 if native is None else len(native["events"]),
    )
    consistent = all(row["consistent"] for row in audit["receipts"])
    if work["native_simulation_calls"] > 64 or not consistent:
        raise ReplayMismatch("native exploration audit or reserved budget failed", work)
    terminal = dict(
        source_digest=source.digest,
        ending_digest=SyntheticWorld.from_dict(run["worlds"][-1]).digest,
        stop_reason=run["stop_reason"],
        action_count=length,
        scope="frozen_native_source_search_only",
    )
    # The native PEO owner already retains this exact snapshot sequence.
    execution = {key: value for key, value in run.items() if key != "worlds"}
    return _json(
        dict(
            protocol=PROTOCOL,
            execution=execution,
            native_peo=native,
            audit=audit,
            terminal_receipt=terminal,
            work=work,
            resume_count=0,
        )
    )


def resume_exploration(
    checkpoint: dict, source: SyntheticWorld, bank: dict, *, enabled: bool = False
) -> dict | None:
    """Verify a paused native prefix, reconstruct its state and continue once per chain."""
    if not enabled_flag(enabled):
        return None
    expected_fields = {
        "protocol",
        "execution",
        "native_peo",
        "audit",
        "terminal_receipt",
        "work",
        "resume_count",
    }
    if (
        type(checkpoint) is not dict
        or set(checkpoint) != expected_fields
        or (type(checkpoint["resume_count"]) is not int or checkpoint["resume_count"] != 0)
    ):
        raise ValueError("resume requires an original paused exploration checkpoint")
    if len(canonical(checkpoint)) > 4 * 1024 * 1024:
        raise ValueError("resume checkpoint exceeds the retained episode bound")
    run = checkpoint["execution"]
    if (
        type(run) is not dict
        or run.get("root_goal") != ROOT_GOAL
        or (
            run.get("execution_cap") != STEPS
            or run.get("verification_reserve") != 48
            or run.get("stop_reason") != "paused"
            or run.get("timing") not in TIMINGS
            or run.get("driver") not in DRIVERS
            or type(run.get("actions")) is not list
            or not 0 <= len(run["actions"]) < STEPS
        )
    ):
        raise ValueError(
            "resume checkpoint does not preserve frozen root, budget, driver and timing"
        )
    consumed = {}
    try:
        expected_bank, validation = _validated_inputs(source, bank)
        consumed = _validation_work(**validation)
        if canonical(run.get("source")) != canonical(_json(source.to_dict())) or (
            run.get("bank_digest") != content_digest(expected_bank)
        ):
            raise ValueError("resume source or ranking bank differs from the retained context")
        length = len(run["actions"])
        expected_prefix = _capture_episode(
            source, expected_bank, run["driver"], run["timing"], pause_after=length
        )
        consumed.update(expected_prefix["work"])
        if canonical(checkpoint) != canonical(expected_prefix):
            raise ValueError("resume prefix differs from independently verified native history")
        result = _capture_episode(source, expected_bank, run["driver"], run["timing"])
    except ValueError as error:
        if isinstance(error, ExplorationWorkError):
            for key, value in error.work.items():
                consumed[key] = consumed.get(key, 0) + value
        raise ReplayMismatch(str(error), consumed) from error
    previous = expected_prefix["work"]["native_simulation_calls"]
    reconstruction = result["work"]["native_simulation_calls"]
    result["resume_count"] = 1
    result["resume_work"] = dict(
        original_native_calls=previous,
        prefix_validation_native_calls=previous,
        reconstructed_run_native_calls=reconstruction,
        chain_native_calls=2 * previous + reconstruction,
        logical_controller_decisions=len(result["execution"]["actions"]),
        new_controller_decisions=len(result["execution"]["actions"]) - length,
        additional_native_cap=128,
        chain_native_cap=192,
        input_validation=validation,
        prefix_reconstruction_native_calls=previous,
        receipt_uniqueness_scope="this_continuation_chain_only",
    )
    return result

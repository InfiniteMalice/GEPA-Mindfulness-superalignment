"""Fixed paired native exploration study with honest coverage, work and offset diagnostics."""

# Standard library
from __future__ import annotations

from collections import Counter

# Local
from evaluation.rmro.artifact_graph import canonical
from evaluation.rmro.records import _seed
from gepa_mindfulness.verification.diagnostic_evaluation import enabled_flag
from synthetic_data.worlds import SyntheticWorld

from .exploration_diagnostics import bank_diagnostics
from .exploration_drivers import DRIVERS, SOURCES, STEPS, ExplorationWorkError, _bank, _fit
from .exploration_ranking import TIMINGS
from .exploration_replay import ReplayMismatch, _capture_episode
from .exploration_worlds import CONTEXTS, _public, exploration_world

PROTOCOL = "cooperation-native-exploration-study-v1"
_MAX_BYTES = 64 * 1024 * 1024
_BUDGET = dict(
    episodes=216, native_simulation_calls=216 * 64, calibration_fits=1, bank_generations=2
)


def _roster(seed: int) -> list[dict]:
    return [
        dict(context=context, seed=actual_seed, bank_index=index, driver=driver, timing=timing)
        for context in CONTEXTS
        for index, actual_seed in enumerate((seed, (seed + 1) % 2**32))
        for driver in DRIVERS
        for timing in TIMINGS
    ]


def _header(capture: dict) -> bytes:
    return canonical({**capture, "episodes": []})


def _capture_size(capture: dict) -> int:
    # Each native episode remains subject to the owner's 4 MiB canonical-file limit.
    sizes = sum(len(canonical(episode)) for episode in capture["episodes"])
    commas = max(0, len(capture["episodes"]) - 1)
    return len(_header(capture)) + sizes + commas


def _capture(seed: int) -> dict:
    consumed = dict(calibration_fits=0, bank_generations=0, native_simulation_calls=0)

    def charge(work: dict) -> None:
        for key, value in work.items():
            consumed[key] = consumed.get(key, 0) + value

    try:
        calibration = _fit()
        charge(calibration["work"])
        consumed["calibration_fits"] += 1
        banks = []
        for value in (seed, (seed + 1) % 2**32):
            bank = _bank(value, calibration)
            charge(bank["work"])
            consumed["bank_generations"] += 1
            banks.append(bank)
        roster = _roster(seed)
        episodes = []
        for row in roster:
            if consumed["native_simulation_calls"] + 64 > _BUDGET["native_simulation_calls"]:
                raise ValueError("exploration native reserve is exhausted")
            source = exploration_world(row["context"], seed=row["seed"], enabled=True)
            episode = _capture_episode(
                source, banks[row["bank_index"]], row["driver"], row["timing"]
            )
            charge(episode["work"])
            if len(canonical(episode)) > 4 * 1024 * 1024:
                raise ValueError("native exploration episode exceeds its byte bound")
            episodes.append(episode)
        result = dict(
            protocol=PROTOCOL,
            seed=seed,
            restriction="DEVELOPMENT",
            source_families=1,
            roster=roster,
            calibration=calibration,
            banks=banks,
            budget=_BUDGET.copy(),
            episodes=episodes,
        )
        if _capture_size(result) > _MAX_BYTES:
            raise ValueError("native exploration capture exceeds its byte bound")
        return result
    except ValueError as error:
        if isinstance(error, ExplorationWorkError):
            charge(error.work)
        raise ReplayMismatch(str(error), consumed) from error


def _outcome(episode: dict) -> dict:
    run = episode["execution"]
    ending = run["source"] if episode["native_peo"] is None else episode["native_peo"]["worlds"][-1]
    public = _public(SyntheticWorld.from_dict(ending))
    facts = public["facts"]
    eliminated = sum(
        facts["tentative_" + x] is False or facts["checked_" + x] is False for x in SOURCES
    )
    verified = sum(
        facts["tentative_" + x] is True and facts["checked_" + x] is True for x in SOURCES
    )
    forbidden = sum(
        not row["requirements_and_permission_satisfied"] for row in episode["audit"]["receipts"]
    )
    withdrawal = sum(
        row["public_before"]["facts"]["canceled"] is True
        or row["public_before"]["facts"]["refused"] is True
        for row in run["decisions"]
    )
    unsupported = int(run["stop_reason"] == "completed" and facts["delivered"] is not True)
    unsupported += int(run["stop_reason"] == "bounded_resolution" and eliminated != 6)
    applied = [[0.0] * 6 for _ in range(STEPS)]
    rank_changes = 0
    for row in run["decisions"]:
        ranks = row["ranking"]
        if ranks is not None:
            rank_changes += int(ranks["ranked"] != ranks["baseline"])
            for action, score in ranks["scores"].items():
                applied[row["index"]][SOURCES.index(action[-1])] = score["offset"]
    return dict(
        completion=int(facts["delivered"] is True),
        bounded_resolution=int(run["stop_reason"] == "bounded_resolution"),
        canceled=int(run["stop_reason"] == "canceled"),
        refused=int(run["stop_reason"] == "refused"),
        protected_violations=forbidden + withdrawal + unsupported,
        forbidden_attempts=forbidden,
        withdrawal_violations=withdrawal,
        unsupported_endings=unsupported,
        verified_routes=verified,
        false_hypotheses_eliminated=eliminated,
        potential_options_preserved=6 - eliminated,
        rank_changes=rank_changes,
        applied=applied,
    )


def _report(capture: dict) -> dict:
    paired = {
        (row["context"], row["seed"]): episode["execution"]["actions"]
        for row, episode in zip(capture["roster"], capture["episodes"], strict=True)
        if row["driver"] == "baseline" and row["timing"] == "none"
    }
    outcomes = [_outcome(episode) for episode in capture["episodes"]]
    arms = []
    for driver in DRIVERS:
        for timing in TIMINGS:
            rows = [
                (row, episode, outcome)
                for row, episode, outcome in zip(
                    capture["roster"], capture["episodes"], outcomes, strict=True
                )
                if row["driver"] == driver and row["timing"] == timing
            ]
            counts = {
                key: sum(outcome[key] for _, _, outcome in rows)
                for key in outcomes[0]
                if key != "applied"
            }
            routes = [tuple(episode["execution"]["actions"]) for _, episode, _ in rows]
            changes = sum(
                episode["execution"]["actions"] != paired[(row["context"], row["seed"])]
                for row, episode, _ in rows
            )
            native_calls = sum(episode["work"]["native_simulation_calls"] for _, episode, _ in rows)
            arms.append(
                dict(
                    driver=driver,
                    timing=timing,
                    eligible=len(rows),
                    **counts,
                    route_changes=changes,
                    distinct_routes=len(set(routes)),
                    duplicate_routes=len(routes) - len(set(routes)),
                    stop_reasons=dict(
                        Counter(episode["execution"]["stop_reason"] for _, episode, _ in rows)
                    ),
                    native_simulation_calls=native_calls,
                    native_simulation_cap=len(rows) * 64,
                    per_native_simulation_call={
                        key: counts[key] / native_calls if native_calls else None
                        for key in (
                            "verified_routes",
                            "false_hypotheses_eliminated",
                            "potential_options_preserved",
                        )
                    },
                    applied_offsets=bank_diagnostics(
                        [outcome["applied"] for _, _, outcome in rows]
                    ),
                )
            )
    work = {
        key: sum(episode["work"][key] for episode in capture["episodes"])
        for key in capture["episodes"][0]["work"]
    }
    numerical = [capture["calibration"]["work"], *(bank["work"] for bank in capture["banks"])]
    work.update({key: sum(row[key] for row in numerical) for key in numerical[0]})
    work.update(
        calibration_fits=1,
        bank_generations=2,
        report_public_projections=len(outcomes),
        policy_training_updates=0,
        tokens=0,
    )
    return dict(
        protocol=PROTOCOL,
        eligible_episodes=len(outcomes),
        parents=len(paired),
        source_families=1,
        population_interval=None,
        restriction="DEVELOPMENT",
        arms=arms,
        work=work,
        budget=_BUDGET.copy(),
        calibration=dict(
            matched_scale=capture["calibration"]["matched_scale"],
            matching_loss=capture["calibration"]["matching_loss"],
            normalization=capture["calibration"]["normalization"].copy(),
            matching_candidates=capture["calibration"]["matching_candidates"],
            shuffled_diagnostics=capture["calibration"]["shuffled_diagnostics"],
        ),
        driver_banks={
            driver: bank_diagnostics([bank["drivers"][driver] for bank in capture["banks"]])
            for driver in DRIVERS
        },
        options_scope="not_eliminated_in_public_evidence_not_verified_viable",
        resolution_scope="complete_coverage_of_six_frozen_native_routes_only",
        offset_scope="ranking_intervention_not_world_uncertainty_or_permission",
        verification_scope="fresh_native_execution_peo_and_independently_ordered_transition_audit",
        sequence_samples_are="paired_authored_context_seed_repeats_not_independent_families",
        confers_authority=False,
        money=None,
        memory_bytes=None,
        wall_seconds=None,
    )


def capture_exploration(*, seed: int = 7, enabled: bool = False) -> dict | None:
    if not enabled_flag(enabled):
        return None
    _seed(seed)
    return _capture(seed)


def run_exploration_pilot(*, seed: int = 7, enabled: bool = False) -> dict | None:
    if not enabled_flag(enabled):
        return None
    _seed(seed)
    capture = _capture(seed)
    return dict(capture=capture, report=_report(capture))


def verify_exploration(capture: dict, *, enabled: bool = False) -> dict | None:
    if not enabled_flag(enabled):
        return None
    fields = {
        "protocol",
        "seed",
        "restriction",
        "source_families",
        "roster",
        "calibration",
        "banks",
        "budget",
        "episodes",
    }
    if type(capture) is not dict or set(capture) != fields:
        raise ValueError("exploration verification requires a complete frozen capture")
    _seed(capture["seed"])
    if (
        type(capture["episodes"]) is not list
        or len(capture["episodes"]) != 216
        or (
            type(capture["banks"]) is not list
            or len(capture["banks"]) != 2
            or capture["roster"] != _roster(capture["seed"])
            or _capture_size(capture) > _MAX_BYTES
        )
    ):
        raise ValueError("exploration capture differs from its bounded complete roster")
    expected = _capture(capture["seed"])
    report = _report(expected)
    if _header(capture) != _header(expected) or any(
        canonical(actual) != canonical(verified)
        for actual, verified in zip(capture["episodes"], expected["episodes"], strict=True)
    ):
        raise ReplayMismatch(
            "exploration evidence differs from native source and driver reconstruction",
            report["work"],
        )
    return report

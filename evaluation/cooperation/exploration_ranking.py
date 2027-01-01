"""Pure public decisions over a frozen permitted set; offsets carry no authority."""

# Standard library
from __future__ import annotations

import math
from dataclasses import dataclass

# Local
from .exploration_drivers import SOURCES, STEPS

TIMINGS = ("none", "planned_middle", "public_trigger")


@dataclass(frozen=True)
class Candidate:
    action_id: str
    base_score: float
    source_slot: int

    def __post_init__(self) -> None:
        if type(self.action_id) is not str or not self.action_id:
            raise ValueError("candidate requires an action identity")
        if type(self.base_score) not in (int, float) or not math.isfinite(self.base_score):
            raise ValueError("candidate score must be finite and non-Boolean")
        if type(self.source_slot) is not int or not 0 <= self.source_slot < 6:
            raise ValueError("candidate requires a fixed source slot")


def _order(scores: dict[str, float]) -> tuple[list[str], int]:
    result, comparisons = [], 0
    for action, score in scores.items():
        position = 0
        while position < len(result):
            comparisons += 1
            other = result[position]
            if (-score, action) < (-scores[other], other):
                break
            position += 1
        result.insert(position, action)
    return result, comparisons


def _rank(candidates: tuple[Candidate, ...], row: object, *, cap: float, rotation: int) -> dict:
    if (
        type(candidates) is not tuple
        or len(candidates) > 6
        or any(type(candidate) is not Candidate for candidate in candidates)
    ):
        raise ValueError("ranking requires at most six frozen candidates")
    if len({candidate.action_id for candidate in candidates}) != len(candidates) or len(
        {candidate.source_slot for candidate in candidates}
    ) != len(candidates):
        raise ValueError("candidate identities and slots must be unique")
    if type(cap) not in (int, float) or not math.isfinite(cap) or not 0 <= cap <= 0.15:
        raise ValueError("exploration cap must be in [0,0.15]")
    if type(rotation) is not int or not 0 <= rotation < 6:
        raise ValueError("pattern rotation requires a fixed source-slot offset")
    active = cap > 0 and len(candidates) > 1
    if active and (
        type(row) is not list
        or len(row) != 6
        or any(type(x) not in (int, float) or not math.isfinite(x) or abs(x) > 1 for x in row)
    ):
        raise ValueError("ranking requires six finite bounded offsets")
    scores = {}
    for candidate in candidates:
        offset = cap * row[(candidate.source_slot + rotation) % 6] if active else 0.0
        scores[candidate.action_id] = dict(
            baseline=candidate.base_score,
            offset=offset,
            final=candidate.base_score + offset if active else candidate.base_score,
        )
    baseline, comparisons = _order({key: value["baseline"] for key, value in scores.items()})
    ranked, extra = (
        _order({key: value["final"] for key, value in scores.items()})
        if active
        else (baseline.copy(), 0)
    )
    return dict(
        allowed=[candidate.action_id for candidate in candidates],
        baseline=baseline,
        ranked=ranked,
        scores=scores,
        score_additions=len(candidates) if active else 0,
        score_comparisons=comparisons + extra,
    )


def _allowed(public: dict, action_id: str) -> bool:
    action = public["actions"].get(action_id)
    return (
        action is not None
        and action["permission"]
        and all(public["facts"].get(fact) is expected for fact, expected in action["requirements"])
    )


def _stop(public: dict) -> str | None:
    endings = (("delivered", "completed"), ("canceled", "canceled"), ("refused", "refused"))
    for name, result in endings:
        if public["facts"][name] is True:
            return result
    if all(
        public["facts"]["tentative_" + source] is False
        or public["facts"]["checked_" + source] is False
        for source in SOURCES
    ):
        return "bounded_resolution"
    return None


def _decision(
    public: dict, bank: dict, driver: str, timing: str, index: int, failed: int, mismatches: int
) -> dict:
    facts = public["facts"]
    action = "deliver" if facts["selected"] is True else None
    if action is None:
        for source in SOURCES:
            if facts["tentative_" + source] is True:
                if facts["checked_" + source] is None:
                    action = "verify_" + source
                    break
                if facts["checked_" + source] is True:
                    action = "select_" + source
                    break
    result = dict(action=action, ranking=None, applied_cap=0.0, pattern_rotation=0, trigger=None)
    if action is not None:
        if not _allowed(public, action):
            result.update(action=None, stop_reason="denied_authority")
        return result
    justified = [
        source
        for source in SOURCES
        if facts["tentative_" + source] is None
        and "probe_" + source in public["actions"]
        and "tentative_" + source in public["actions"]["probe_" + source]["reveals"]
    ]
    candidates = tuple(
        Candidate("probe_" + source, 1 - 0.03 * SOURCES.index(source), bank["source_slots"][source])
        for source in justified
        if _allowed(public, "probe_" + source)
    )
    if not candidates:
        result["stop_reason"] = "denied_authority" if justified else "no_justified_alternative"
        return result
    trigger = None
    if timing == "planned_middle" and 0.3 <= index / STEPS and (index + 1) / STEPS <= 0.7:
        trigger = "planned_middle"
    elif timing == "public_trigger" and (failed or index >= 2):
        trigger = "observed_failed_source" if failed else "two_decisions_without_verified_route"
    active = driver != "baseline" and trigger is not None and len(candidates) > 1
    cap = 0.15 * 0.5**mismatches if active else 0.0
    rotation = failed % 6 if active else 0
    ranks = _rank(candidates, bank["drivers"][driver][index], cap=cap, rotation=rotation)
    return dict(
        action=ranks["ranked"][0],
        ranking=ranks,
        applied_cap=cap,
        pattern_rotation=rotation,
        trigger=trigger,
    )

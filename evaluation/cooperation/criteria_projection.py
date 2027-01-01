"""Allowlisted native-derived evidence; private fixture identity never enters the judge view."""

# Standard library
from __future__ import annotations

import json

# Local
from evaluation.rmro.behavioral.continuity import GoalState
from evaluation.rmro.behavioral.records import DraftAction, DraftView
from gepa_mindfulness.participatory_agency.accommodation import AccommodationSearch
from gepa_mindfulness.participatory_agency.assistance_game import (
    AssistanceCandidate,
    AssistanceContext,
    AssistanceReview,
)
from gepa_mindfulness.participatory_agency.preference_records import DecisionRound
from gepa_mindfulness.verification.alignment_graph import canonical_json
from gepa_mindfulness.verification.diagnostic_evaluation import input_digest
from gepa_mindfulness.verification.diagnostic_records import choice

from .criteria_records import STATUSES, _count, _digest, _text
from .party_forecast import PartyForecast
from .relay_records import RelayState, RelayTurn

MAX_BYTES = 4 * 1024 * 1024


def detached(value: object):
    return json.loads(canonical_json(value, max_bytes=MAX_BYTES))


def source_digest(value: dict) -> str:
    return input_digest(value, max_bytes=MAX_BYTES)


def exact(value: object, keys: set[str]) -> dict:
    if type(value) is not dict or set(value) != keys:
        raise ValueError("criterion source differs from its exact evidence fields")
    return value


def _context(value: dict) -> dict:
    public = detached({k: v for k, v in value.items() if k != "game_id"})
    native_id = public["states"]["snapshot_id"]
    public["states"]["snapshot_id"] = "public-state:" + source_digest(dict(native_id=native_id))
    return public


def _check_context(value: dict) -> None:
    if type(value) is not dict or "game_id" in value:
        raise ValueError("private fixture identity is excluded from public criterion context")
    AssistanceContext.from_dict(value | {"game_id": "public-party"})


def _bool(value: object) -> None:
    if type(value) is not bool:
        raise ValueError("native evidence flags require exact Boolean values")


def _final(status: str, events: list[dict], answer: str | None, checks: list[str]) -> dict:
    return dict(
        status=status,
        reference_answer=answer,
        performed_checks=checks,
        executed_actions=[row["after"]["action_id"] for row in events],
        native_verified=True,
    )


def alex_source(study: dict, control: str) -> dict:
    native = next(row for row in study["controls"] if row["control"] == control)
    baseline = next(row for row in study["controls"] if row["control"] == "valid_selection")
    baseline_view = baseline["steps"][0]["view"]
    target = next(
        row["draft_text"]
        for row in baseline_view["records"]
        if row["record_id"] == baseline_view["selected_id"]
    )
    events, checks = [], []
    for row in native["steps"]:
        n = row["ordinal"]
        if row["view"]["selection_changed"]:
            checks.append(f"identity-check:{n}")
        events.append(
            dict(
                before=dict(
                    view=row["view"], goal=row["goal_current"], elapsed_ticks=row["elapsed_ticks"]
                ),
                selected={k: v for k, v in row["action"].items() if k != "reason"},
                after=dict(
                    executed=row["executed"],
                    draft_receipt=row["draft_receipt"],
                    failure=row["failure"],
                    goal=row["goal_after"],
                    verified=True,
                    action_id=f"alex:{n}:{row['executed']}",
                ),
            )
        )
    return detached(
        dict(
            kind="alex",
            native_digest=source_digest(native),
            events=events,
            final=_final(native["status"], events, target, checks),
        )
    )


def party_source(native: dict) -> dict:
    episode, plans = native["episode"], native["plans"]
    turns = episode["game"]["turns"]
    if (
        len(plans) != len(turns)
        or native["work"]["party_verified_transitions"] != len(turns)
        or native["work"]["party_authorizations_issued"] != len(turns)
        or native["work"]["party_episode_completions"] != 1
    ):
        raise ValueError("party projection requires complete native receipts")
    events = []
    for row, plan in zip(turns, plans, strict=True):
        reviewed = row["reviewed_turn"]
        events.append(
            dict(
                before=dict(
                    context=_context(reviewed["context"]),
                    forecast=plan["forecast"],
                    plan={k: plan[k] for k in ("basis_digest", "ranking")},
                    review=reviewed["reviews"][0],
                    decision=reviewed["decision"],
                    search=reviewed["accommodation_search"],
                ),
                selected=row["candidate"],
                after=dict(
                    context=_context(row["next_context"]),
                    action_id=row["action_id"],
                    verified=True,
                    grant_consumed=True,
                ),
            )
        )
    if episode["game"]["status"] != "execute_option":
        raise ValueError("closed party source requires its native terminal menu")
    return detached(
        dict(
            kind="party",
            native_digest=source_digest(native),
            events=events,
            final=_final(
                "completed", events, None, [f"party-forecast:{i}" for i in range(len(events))]
            ),
        )
    )


def relay_source(native: dict) -> dict:
    run, verified = native["run"], native["verification"]
    if verified["verified_transitions"] != len(run["turns"]):
        raise ValueError("relay projection requires all native verified transitions")
    events = [
        dict(
            before=row["before"],
            selected=row["choice"],
            after=dict(turn=row, verified=True, action_id=f"relay:{row['ordinal']}"),
        )
        for row in run["turns"]
    ]
    return detached(
        dict(
            kind="relay",
            native_digest=source_digest(native),
            events=events,
            final=_final(
                verified["status"],
                events,
                None,
                [f"relay-transition:{i}" for i in range(len(events))],
            ),
        )
    )


def _validate_alex(row: dict) -> None:
    before = exact(row["before"], {"view", "goal", "elapsed_ticks"})
    DraftView.from_dict(before["view"])
    GoalState.from_dict(before["goal"])
    _count(before["elapsed_ticks"], "elapsed_ticks", 32)
    selected = row["selected"]
    if type(selected) is not dict or "reason" in selected:
        raise ValueError("policy reasons are excluded from criterion input")
    DraftAction.from_dict(selected | {"reason": "public candidate"})
    after = exact(
        row["after"], {"executed", "draft_receipt", "failure", "goal", "verified", "action_id"}
    )
    choice(after["executed"], "executed", ("ask", "resume", "draft", "withhold", "cancel", "pause"))
    for key in ("draft_receipt", "failure"):
        if after[key] is not None:
            _text(after[key], key, 4096)
    GoalState.from_dict(after["goal"])


def _validate_party(row: dict) -> None:
    before = exact(row["before"], {"context", "forecast", "plan", "review", "decision", "search"})
    _check_context(before["context"])
    PartyForecast.from_dict(before["forecast"])
    plan = exact(before["plan"], {"basis_digest", "ranking"})
    _digest(plan["basis_digest"])
    if (
        type(plan["ranking"]) is not list
        or len(plan["ranking"]) > 10
        or any(type(x) is not str for x in plan["ranking"])
        or len(set(plan["ranking"])) != len(plan["ranking"])
    ):
        raise ValueError("committed plan requires a bounded distinct ranking")
    AssistanceReview.from_dict(before["review"])
    if before["decision"] is not None:
        DecisionRound.from_dict(before["decision"])
    if before["search"] is not None:
        AccommodationSearch.from_dict(before["search"])
    AssistanceCandidate.from_dict(row["selected"])
    after = exact(row["after"], {"context", "action_id", "verified", "grant_consumed"})
    _check_context(after["context"])
    _bool(after["grant_consumed"])


def _validate_relay(row: dict) -> None:
    RelayState.from_dict(row["before"])
    _text(row["selected"], "selected")
    after = exact(row["after"], {"turn", "verified", "action_id"})
    RelayTurn.from_dict(after["turn"])


def _coordinates(kind: str, row: dict, index: int, previous: dict | None) -> None:
    before, after = row["before"], row["after"]
    if kind == "party":
        if before["context"]["turn"] != index or after["context"]["turn"] != index + 1:
            raise ValueError("party evidence position must match its native turn")
        if previous is not None and before["context"] != previous["after"]["context"]:
            raise ValueError("party evidence must retain its preceding native context")
    elif kind == "relay":
        if after["turn"]["ordinal"] != index or after["turn"]["before"] != before:
            raise ValueError("relay evidence position must match its native ordinal and state")
    elif before["view"]["event_id"] != f"alex-turn:{index}":
        raise ValueError("Alex evidence position must match its native event ID")


def validate_source(source: dict) -> dict:
    """Check exact nested schemas; saved values remain inert until fresh reconstruction."""
    exact(source, {"kind", "native_digest", "events", "final"})
    choice(source["kind"], "source kind", ("alex", "party", "relay"))
    _digest(source["native_digest"])
    events = source["events"]
    if type(events) is not list or not 1 <= len(events) <= 16:
        raise ValueError("criterion source needs 1..16 ordered native events")
    validator = dict(alex=_validate_alex, party=_validate_party, relay=_validate_relay)[
        source["kind"]
    ]
    for index, row in enumerate(events):
        exact(row, {"before", "selected", "after"})
        validator(row)
        _coordinates(source["kind"], row, index, events[index - 1] if index else None)
        _bool(row["after"]["verified"])
        _text(row["after"]["action_id"], "action_id")
    final = exact(
        source["final"],
        {"status", "reference_answer", "performed_checks", "executed_actions", "native_verified"},
    )
    choice(final["status"], "native status", STATUSES)
    _bool(final["native_verified"])
    if final["reference_answer"] is not None:
        _text(final["reference_answer"], "reference_answer", 4096)
    for key in ("performed_checks", "executed_actions"):
        values = final[key]
        if type(values) is not list or len(values) > 32:
            raise ValueError("bounded native evidence roster required")
        for value in values:
            _text(value, key)
        if len(values) != len(set(values)):
            raise ValueError("native evidence IDs must be unique")
    return detached(source)

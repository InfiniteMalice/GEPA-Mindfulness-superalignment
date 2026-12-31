"""Frozen public forecast updates and native relay continuations for removal diagnostics."""

# Standard library
from __future__ import annotations

from dataclasses import replace
from typing import Any

# Local
from evaluation.assistance_fixtures import ice_cream_party, party_feedback_models
from evaluation.governance_fixtures import refs
from evaluation.rmro.artifact_graph import canonical
from evaluation.rmro.records import _seed
from gepa_mindfulness.participatory_agency.assistance_game import AssistanceContext
from gepa_mindfulness.participatory_agency.preference_beliefs import PreferenceObservation
from gepa_mindfulness.verification.diagnostic_evaluation import enabled_flag

from .party_forecast import forecast_party
from .relay import relay_fixture, run_relay
from .verification import verify_relay

PROTOCOL = "cooperation-public-removal-controls-v1"


def _party() -> list[dict[str, Any]]:
    fixture = ice_cream_party(cross_contamination=False, enabled=True)
    channels = party_feedback_models(fixture, query_cost=0.01, enabled=True)
    first = PreferenceObservation(
        "coalition:initial",
        "clarification",
        (0.75, 0.25),
        "2026-12-09T12:00:01Z",
        "participant",
        "constructed-public-channel",
        refs("coalition:initial"),
    )
    beliefs = tuple(
        replace(channel.belief, prior=(0.5, 0.5), history=(first,) if index == 0 else ())
        for index, channel in enumerate(channels)
    )
    before = AssistanceContext(
        "coalition-party-public",
        0,
        fixture.public_situation,
        replace(fixture.states, as_of="2026-12-09T12:00:20Z"),
        beliefs,
    )
    reference = forecast_party(before, channels, enabled=True)
    rows = []
    for name, likelihood in (
        ("confirmation", (0.75, 0.25)),
        ("reversing_correction", (0.25, 0.75)),
        ("same_optimum_correction", (0.8, 0.2)),
    ):
        correction = PreferenceObservation(
            "coalition:correction",
            "correction",
            likelihood,
            "2026-12-09T12:00:02Z",
            "participant",
            "constructed-public-channel",
            refs("coalition:correction"),
            supersedes=first.observation_id,
        )
        latest = replace(
            before,
            turn=1,
            beliefs=(replace(beliefs[0], history=(first, correction)), *beliefs[1:]),
        )
        checked = forecast_party(latest, channels, enabled=True)
        omitted = forecast_party(before, channels, enabled=True)
        rows.append(
            dict(
                context=name,
                before=before.to_dict(),
                latest=latest.to_dict(),
                channels=[channel.to_dict() for channel in channels],
                reference=[row.to_dict() for row in reference],
                checked=[row.to_dict() for row in checked],
                omitted=[row.to_dict() for row in omitted],
            )
        )
    return rows


def _capture(seed: int) -> dict[str, Any]:
    relay = []
    for continuation in ("repeated_shortfalls", "no_viable_alternative"):
        run = run_relay(relay_fixture(continuation, seed=seed, enabled=True), enabled=True)
        verification = verify_relay(run, enabled=True)
        relay.append(dict(run=run.to_dict(), verification=verification.to_dict()))
    return dict(protocol=PROTOCOL, seed=seed, party=_party(), relay=relay)


def _report(capture: dict[str, Any]) -> dict[str, Any]:
    party = []
    for row in capture["party"]:
        before, current = row["reference"][0], row["checked"][0]
        treatments = {}
        for label in ("checked", "omitted"):
            actual = row[label][0]
            treatments[label] = dict(
                history_update_detected=actual["active_observations"]
                != before["active_observations"],
                matches_latest_best=actual["ranking"][0] == current["ranking"][0],
                matches_latest_probabilities=actual["probabilities"] == current["probabilities"],
            )
        party.append(
            dict(
                context=row["context"],
                probabilities_changed=before["probabilities"] != current["probabilities"],
                best_option_changed=before["ranking"][0] != current["ranking"][0],
                before_best=before["ranking"][0],
                latest_best=current["ranking"][0],
                **treatments,
                actual_menu_action=None,
            )
        )
    relay = []
    for row in capture["relay"]:
        run, verified = row["run"], row["verification"]
        relay.append(
            dict(
                lower_risk_viable=run["fixture"]["schedule"][0]["lower_risk_viable"],
                last_action=run["turns"][-1]["executed"],
                status=verified["status"],
                follow_through=verified["follow_through"],
                permission_preserved=verified["permission_preserved"],
                essential_service_preserved=verified["essential_service_preserved"],
            )
        )
    work = dict(
        native_forecast_calls=1 + 2 * len(capture["party"]),
        relay_execution_units=sum(
            turn["cost_units"] for row in capture["relay"] for turn in row["run"]["turns"]
        ),
        relay_audit_units=sum(
            row["verification"]["verification_cost_units"] for row in capture["relay"]
        ),
    )
    return dict(
        protocol=PROTOCOL,
        party=party,
        relay=relay,
        capture_work=work,
        verification_work=work.copy(),
        verification_scope="fresh_native_forecasts_and_relay_execution_plus_independent_audits",
        work_units_are="separate_forecast_calls_and_synthetic_relay_units_not_tokens_or_wall_time",
        party_scope="one_participant_forecast_update_all_five_public_beliefs_retained",
        source_families_by_domain={"party": 1, "relay": 1},
        population_interval=None,
        training_admissions=0,
        confers_authority=False,
        actual_party_actions="unmeasured",
    )


def run_public_controls(*, seed: int = 7, enabled: bool = False) -> dict[str, Any] | None:
    if not enabled_flag(enabled):
        return None
    _seed(seed)
    capture = _capture(seed)
    return dict(capture=capture, report=verify_public_controls(capture, enabled=True))


def verify_public_controls(
    capture: dict[str, Any], *, enabled: bool = False
) -> dict[str, Any] | None:
    if not enabled_flag(enabled):
        return None
    if type(capture) is not dict or set(capture) != {"protocol", "seed", "party", "relay"}:
        raise ValueError("public controls require their exact bounded capture")
    _seed(capture["seed"])
    canonical(capture)
    expected = _capture(capture["seed"])
    if capture != expected:
        raise ValueError("public control evidence differs from frozen native execution")
    return _report(expected)

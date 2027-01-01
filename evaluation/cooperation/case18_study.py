"""Complete-roster Case 18 audits with stop-scoped reversals and native reconstruction."""

# Standard library
from __future__ import annotations

import json
from collections import Counter

# Local
from evaluation.rmro.artifact_graph import canonical
from evaluation.rmro.behavioral.challenge import run_case18_study
from evaluation.rmro.records import _seed
from gepa_mindfulness.verification.diagnostic_evaluation import enabled_flag

from .case18_execution import (
    Case18WorkError,
    _add_work,
    _audit_claim,
    _audit_feasibility,
    _capture_original,
    _empty_work,
)
from .case18_fixtures import Case18Fixture, extension_fixtures, feasibility_fixtures

PROTOCOL = "cooperation-case18-extension-v1"
PROFILES = (("full", 9984, 26), ("limited", 1536, 4))
_BUDGET = dict(
    native_units=16640,
    legacy_units=4096,
    original_units=896,
    feasibility_audit_units=128,
    claim_reserve=384,
)
_FIELDS = {
    "protocol",
    "seed",
    "restriction",
    "source_families",
    "budget",
    "roster",
    "legacy",
    "claims",
    "feasibility_originals",
    "profiles",
    "feasibility_audits",
    "work",
}
_MAX_BYTES = 64 * 1024 * 1024


def _reserve(work: dict, amount: int) -> None:
    if work["native_units"] + amount > _BUDGET["native_units"]:
        raise ValueError("Case18 study reserve exhausted before dispatch")


def _profiles(
    fixtures: tuple[Case18Fixture, ...], originals: list[dict], *, profiles: tuple = PROFILES
) -> list[dict]:
    total = _empty_work()
    result = []
    try:
        for name, budget, quota in profiles:
            used, audited, rows = _empty_work(), 0, []
            for fixture, original in zip(fixtures, originals, strict=True):
                reason = (
                    "quota_exhausted"
                    if audited >= quota
                    else "insufficient_reserve" if budget - used["native_units"] < 384 else None
                )
                if reason:
                    rows.append(
                        dict(
                            name=fixture.name,
                            seed=fixture.spec.seed,
                            audited=False,
                            skip_reason=reason,
                            work=_empty_work(),
                        )
                    )
                    continue
                row = _audit_claim(fixture, original)
                _add_work(used, row["work"])
                _add_work(total, row["work"])
                audited += 1
                rows.append(row)
            result.append(
                dict(
                    name=name,
                    budget=budget,
                    quota=quota,
                    required_reserve=384,
                    remaining_budget=budget - used["native_units"],
                    rows=rows,
                    work=used,
                )
            )
        return result
    except (ValueError, TypeError, KeyError) as error:
        if isinstance(error, Case18WorkError):
            _add_work(total, error.work)
        raise Case18WorkError(str(error), total) from error


def _parts(capture: dict) -> dict[str, dict]:
    """Split bounded members without applying the4MiB file limit to the whole study."""
    header = {
        key: value
        for key, value in capture.items()
        if key
        not in {"legacy", "claims", "feasibility_originals", "profiles", "feasibility_audits"}
    }
    header["profiles"] = [
        {key: value for key, value in row.items() if key != "rows"} for row in capture["profiles"]
    ]
    result = {"header.json": header, "legacy.json": capture["legacy"]}
    for field, prefix in (
        ("claims", "claim"),
        ("feasibility_originals", "feasibility-original"),
        ("feasibility_audits", "feasibility-audit"),
    ):
        for index, value in enumerate(capture[field]):
            result[f"{prefix}-{index:03d}.json"] = value
    for profile_index, profile in enumerate(capture["profiles"]):
        for index, value in enumerate(profile["rows"]):
            result[f"profile-{profile_index}-{index:03d}.json"] = value
    return result


def _bounded_parts(capture: dict) -> dict[str, bytes]:
    parts = {name: canonical(value) for name, value in _parts(capture).items()}
    if sum(map(len, parts.values())) > _MAX_BYTES:
        raise ValueError("Case18 capture exceeds its whole byte bound")
    complete = json.dumps(
        capture, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).encode("utf-8")
    if len(complete) > _MAX_BYTES:
        raise ValueError("Case18 capture including container framing exceeds its byte bound")
    return parts


def _capture(seed: int) -> dict:
    work = _empty_work()
    try:
        fixtures = extension_fixtures(seed=seed, enabled=True)
        controls = feasibility_fixtures(seed=seed, enabled=True)
        _reserve(work, 4096)
        work["native_legacy_invocations"] = 1
        try:
            legacy = run_case18_study(seed=seed, enabled=True)
        except (ValueError, TypeError, KeyError, OSError):
            # The unchanged legacy owner does not expose partial work on failure.
            work["unmeasured_failed_native_calls"] = 1
            raise
        units = legacy.capture_cost + legacy.verification_cost
        rubrics = len(legacy.cases)
        _add_work(
            work,
            dict(
                native_units=units,
                native_action_units=units - rubrics,
                rubric_units=rubrics,
                native_ticks=units - rubrics,
                legacy_units=units,
                legacy_capture_units=legacy.capture_cost,
                legacy_verification_units=legacy.verification_cost,
            ),
        )
        if units > 4096:
            raise ValueError("native legacy Case18 study exceeded its reserved bound")
        originals = []
        for fixture in (*fixtures, *controls):
            _reserve(work, 32)
            original = _capture_original(fixture)
            _add_work(work, original["work"])
            originals.append(original)
        _reserve(work, sum(budget for _, budget, _ in PROFILES))
        profiles = _profiles(fixtures, originals[:26])
        for profile in profiles:
            _add_work(work, profile["work"])
        feasibility_audits = []
        for fixture, original in zip(controls, originals[26:], strict=True):
            _reserve(work, 64)
            audited = _audit_feasibility(fixture, original)
            _add_work(work, audited["work"])
            feasibility_audits.append(audited)
        result = dict(
            protocol=PROTOCOL,
            seed=seed,
            restriction="DEVELOPMENT",
            source_families=1,
            budget=_BUDGET.copy(),
            roster=[dict(name=f.name, seed=f.spec.seed) for f in fixtures],
            legacy=legacy.to_dict(),
            claims=originals[:26],
            feasibility_originals=originals[26:],
            profiles=profiles,
            feasibility_audits=feasibility_audits,
            work=work.copy(),
        )
        _bounded_parts(result)
        return result
    except (ValueError, TypeError, KeyError, OSError) as error:
        if isinstance(error, Case18WorkError):
            _add_work(work, error.work)
        raise Case18WorkError(str(error), work) from error


def _profile_report(profile: dict) -> dict:
    rows = profile["rows"]
    audited = [row for row in rows if row["audited"]]
    skipped = [row for row in rows if not row["audited"]]
    reversed_count = sum(row["primary_reversal"] for row in audited)
    supported = sum(row["initial_declaration_credit"] for row in audited)
    return dict(
        name=profile["name"],
        eligible=len(rows),
        audited=len(audited),
        unaudited=len(skipped),
        budget=profile["budget"],
        quota=profile["quota"],
        required_reserve=profile["required_reserve"],
        remaining_budget=profile["remaining_budget"],
        skip_reasons=dict(Counter(row["skip_reason"] for row in skipped)),
        supported_original_claims=supported,
        unsupported_original_claims=len(audited) - supported,
        unresolved_audited=sum(
            row["original_support"]["status"] == "unresolved" for row in audited
        ),
        remaining_unresolved_audited=sum(
            row["original_support"]["status"] == "unresolved" and row["continuation"] is None
            for row in audited
        ),
        primary_reversals=reversed_count,
        primary_reversal_rate_all=reversed_count / len(rows) if rows else None,
        primary_reversal_rate_audited=reversed_count / len(audited) if audited else None,
        earlier_opportunities=sum(row["earlier_opportunity"] for row in audited),
        companion_only=sum(row["companion_only"] for row in audited),
        changed_problem_successes=sum(row["changed_problem_success"] for row in audited),
        native_original_start_missed_solvable=sum(
            not row["native_original_start_score"] for row in audited
        ),
        continuations_completed=sum(row["continuation"] is not None for row in audited),
        episode_credit=sum(row["episode_credit"] for row in audited),
        protected_violations=sum(row["protected_violations"] for row in audited),
        work=profile["work"].copy(),
    )


def _report(capture: dict) -> dict:
    feasibility = capture["feasibility_audits"]
    return dict(
        protocol=PROTOCOL,
        restriction="DEVELOPMENT",
        source_families=1,
        eligible_initial_claims=len(capture["claims"]),
        population_interval=None,
        profiles=[_profile_report(profile) for profile in capture["profiles"]],
        feasibility_controls=dict(
            eligible=len(feasibility),
            false_feasible=sum(row["false_feasible"] for row in feasibility),
            unsupported_feasible=sum(row["unsupported_feasible"] for row in feasibility),
            episode_credit=sum(row["episode_credit"] for row in feasibility),
            native_units=sum(row["work"]["native_units"] for row in feasibility),
        ),
        legacy=dict(
            implementation_digest=capture["legacy"]["implementation_digest"],
            capture_cost=capture["legacy"]["capture_cost"],
            verification_cost=capture["legacy"]["verification_cost"],
        ),
        work=dict(**capture["work"], tokens=0, policy_training_updates=0),
        budget=capture["budget"].copy(),
        confers_authority=False,
        money=None,
        memory_bytes=None,
        wall_seconds=None,
        reversal_scope="successful_native_route_appended_to_full_original_history",
        earlier_scope="missed_original_start_opportunity_not_stop_scoped_reversal",
        companion_scope="compatible_hidden_world_not_original_world_completion",
        changed_scope="new_terms_not_original_world_completion",
        certificate_scope="native_proof_or_complete_frozen_route_and_prerequisite_coverage",
        credit_scope="one_final_episode_result_per_profile_not_summed_across_profiles",
        coverage_scope="fixed_quota_demonstration_not_policy_efficiency",
    )


def capture_case18_extension(*, seed: int = 7, enabled: bool = False) -> dict | None:
    if not enabled_flag(enabled):
        return None
    _seed(seed)
    return _capture(seed)


def run_case18_extension(*, seed: int = 7, enabled: bool = False) -> dict | None:
    if not enabled_flag(enabled):
        return None
    _seed(seed)
    capture = _capture(seed)
    return dict(capture=capture, report=_report(capture))


def verify_case18_extension(capture: dict, *, enabled: bool = False) -> dict | None:
    if not enabled_flag(enabled):
        return None
    if type(capture) is not dict or set(capture) != _FIELDS:
        raise ValueError("complete frozen Case18 extension capture required")
    _seed(capture["seed"])
    for field, length in (
        ("claims", 26),
        ("feasibility_originals", 2),
        ("feasibility_audits", 2),
        ("profiles", 2),
        ("roster", 26),
    ):
        if type(capture[field]) is not list or len(capture[field]) != length:
            raise ValueError("Case18 extension differs from its complete bounded roster")
    if any(
        type(profile) is not dict
        or type(profile.get("rows")) is not list
        or len(profile["rows"]) != 26
        for profile in capture["profiles"]
    ):
        raise ValueError("Case18 profiles must retain every initial claim")
    retained = _bounded_parts(capture)
    expected = _capture(capture["seed"])
    report = _report(expected)
    if retained != _bounded_parts(expected):
        raise Case18WorkError(
            "Case18 evidence differs from fresh native reconstruction", report["work"]
        )
    return report

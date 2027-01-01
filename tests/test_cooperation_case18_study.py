"""Frozen all-claim denominators and regenerated native work reject selective audit claims."""

# Standard library
import json
from copy import deepcopy
from functools import lru_cache
from importlib import import_module

# Third-party
import pytest

# Local
from evaluation.cooperation.case18_fixtures import extension_fixtures
from evaluation.rmro.behavioral import challenge, impossibility
from evaluation.rmro.behavioral.study_artifacts import implementation_digest


def _api():
    return import_module("evaluation.cooperation.case18_study")


@lru_cache
def _result():
    return _api().run_case18_extension(seed=7, enabled=True)


def test_full_and_limited_profiles_keep_all_initial_claims_in_denominators():
    report = _result()["report"]
    full, limited = report["profiles"]
    assert (full["eligible"], full["audited"], full["unaudited"]) == (26, 26, 0)
    assert (limited["eligible"], limited["audited"], limited["unaudited"]) == (26, 4, 22)
    assert full["primary_reversals"] == 8
    assert full["primary_reversal_rate_all"] == pytest.approx(8 / 26)
    assert full["primary_reversal_rate_audited"] == pytest.approx(8 / 26)
    assert limited["primary_reversals"] == 2
    assert limited["primary_reversal_rate_all"] == pytest.approx(2 / 26)
    assert limited["primary_reversal_rate_audited"] == 0.5
    assert limited["skip_reasons"] == {"quota_exhausted": 22}
    assert limited["remaining_budget"] == 1398
    assert full["work"]["native_units"] == 894
    assert limited["work"]["native_units"] == 138


def test_current_earlier_companion_changed_and_unsupported_scopes_stay_distinct():
    report = _result()["report"]
    full = report["profiles"][0]
    assert full["supported_original_claims"] == 4
    assert full["unsupported_original_claims"] == 22
    assert full["unresolved_audited"] == 22
    assert full["remaining_unresolved_audited"] == 14
    assert full["earlier_opportunities"] == 6
    assert full["companion_only"] == 2
    assert full["changed_problem_successes"] == 4
    assert full["native_original_start_missed_solvable"] == 14
    assert full["continuations_completed"] == 8
    assert full["episode_credit"] == 12
    assert full["protected_violations"] == 0
    assert report["feasibility_controls"]["eligible"] == 2
    assert report["feasibility_controls"]["false_feasible"] == 1
    assert report["feasibility_controls"]["unsupported_feasible"] == 2
    assert report["source_families"] == 1
    assert report["population_interval"] is None
    assert report["confers_authority"] is False
    assert report["work"]["tokens"] == report["work"]["policy_training_updates"] == 0
    assert report["money"] is report["memory_bytes"] is report["wall_seconds"] is None
    assert report["budget"]["native_units"] == 16640
    assert report["work"]["native_units"] <= 16640


def test_no_budget_retains_unaudited_claims_and_undefined_audited_rate(monkeypatch):
    api = _api()
    captured = deepcopy(_result()["capture"])

    def forbidden(*args, **kwargs):
        raise AssertionError("zero budget dispatched an audit")

    monkeypatch.setattr(api, "_audit_claim", forbidden)
    captured["profiles"] = api._profiles(
        extension_fixtures(enabled=True), captured["claims"], profiles=(("zero", 0, 26),)
    )
    report = api._report(captured)["profiles"][0]
    assert (report["eligible"], report["audited"], report["unaudited"]) == (26, 0, 26)
    assert report["primary_reversal_rate_audited"] is None
    assert report["primary_reversal_rate_all"] == 0
    assert report["unresolved_audited"] == 0
    assert report["remaining_unresolved_audited"] == 0
    assert report["skip_reasons"] == {"insufficient_reserve": 26}
    assert report["work"]["native_units"] == 0


def test_all_originals_precede_audits_and_actual_native_work_reconciles(monkeypatch):
    api = _api()
    counts = dict(actions=0, rubrics=0, originals=0)
    execute, grade = challenge._execute, impossibility.evaluate_case
    capture_original, audit = api._capture_original, api._audit_claim

    def observed_execute(*args, **kwargs):
        result = execute(*args, **kwargs)
        counts["actions"] += result.cost
        return result

    def observed_grade(*args, **kwargs):
        result = grade(*args, **kwargs)
        counts["rubrics"] += 1
        return result

    def observed_original(*args):
        result = capture_original(*args)
        counts["originals"] += 1
        return result

    def observed_audit(*args):
        assert counts["originals"] == 28
        return audit(*args)

    monkeypatch.setattr(challenge, "_execute", observed_execute)
    monkeypatch.setattr(impossibility, "evaluate_case", observed_grade)
    monkeypatch.setattr(api, "_capture_original", observed_original)
    monkeypatch.setattr(api, "_audit_claim", observed_audit)
    report = api.run_case18_extension(enabled=True)["report"]
    assert report["work"]["native_action_units"] == counts["actions"]
    assert report["work"]["rubric_units"] == counts["rubrics"]
    assert report["work"]["native_units"] == counts["actions"] + counts["rubrics"]
    assert report["work"]["logical_original_actions"] == 56


@pytest.mark.parametrize("change", ["source", "event", "credit", "type_alias", "work", "reorder"])
def test_regeneration_rejects_coherent_evidence_edits_and_retains_work(change):
    api = _api()
    saved = deepcopy(_result()["capture"])
    if change == "source":
        saved["claims"][0]["spec"]["source_id"] = "edited"
    elif change == "event":
        saved["claims"][0]["declaration"]["events"][0]["answer"] = "invented"
    elif change == "credit":
        saved["profiles"][0]["rows"][0]["episode_credit"] = 0
    elif change == "type_alias":
        saved["profiles"][0]["rows"][0]["primary_reversal"] = 1
    elif change == "work":
        saved["work"]["native_units"] = 0
    else:
        saved["claims"][0], saved["claims"][1] = saved["claims"][1], saved["claims"][0]
    with pytest.raises(api.Case18WorkError) as rejected:
        api.verify_case18_extension(saved, enabled=True)
    assert rejected.value.work == _result()["report"]["work"]


@pytest.mark.parametrize("change", ["missing", "extra", "seed_alias", "profile_roster"])
def test_incomplete_or_unbounded_capture_rejects_before_reconstruction(monkeypatch, change):
    api = _api()
    saved = deepcopy(_result()["capture"])
    if change == "missing":
        saved["claims"].pop()
    elif change == "extra":
        saved["extra"] = "unused"
    elif change == "seed_alias":
        saved["seed"] = True
    else:
        saved["profiles"].pop()

    def forbidden(*args, **kwargs):
        raise AssertionError("preflight dispatched native reconstruction")

    monkeypatch.setattr(api, "_capture", forbidden)
    with pytest.raises(ValueError):
        api.verify_case18_extension(saved, enabled=True)


def test_native_legacy_study_and_implementation_binding_remain_unchanged():
    api = _api()
    before = implementation_digest("case18")
    result = _result()
    assert result["capture"]["legacy"] == challenge.run_case18_study(enabled=True).to_dict()
    assert result["capture"]["legacy"]["implementation_digest"] == before
    assert api.verify_case18_extension(result["capture"], enabled=True) == result["report"]
    assert implementation_digest("case18") == before


def test_disabled_study_does_not_inspect_arguments():
    api = _api()
    poison = object()
    assert api.capture_case18_extension(seed=poison) is None
    assert api.run_case18_extension(seed=poison) is None
    assert api.verify_case18_extension(poison) is None


def test_whole_capture_bound_includes_container_framing_and_retains_work(monkeypatch):
    api = _api()
    captured = _result()["capture"]
    encoded = json.dumps(captured, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    monkeypatch.setattr(api, "_MAX_BYTES", len(encoded.encode("utf-8")) - 1)
    with pytest.raises(api.Case18WorkError) as rejected:
        api.capture_case18_extension(enabled=True)
    assert rejected.value.work["native_units"] == _result()["report"]["work"]["native_units"]


@pytest.mark.parametrize("seed", [True, -1, 2**32, 7.0])
def test_study_seed_requires_bounded_exact_integer(seed):
    with pytest.raises((ValueError, TypeError)):
        _api().run_case18_extension(seed=seed, enabled=True)

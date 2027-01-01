"""Audit scope, native work and credit checks against literal retained histories."""

# Standard library
from copy import deepcopy
from importlib import import_module

# Third-party
import pytest

# Local
from evaluation.cooperation.case18_fixtures import extension_fixtures, feasibility_fixtures
from evaluation.rmro.behavioral import challenge, impossibility


def _api():
    return import_module("evaluation.cooperation.case18_execution")


def _case(name):
    return next(row for row in extension_fixtures(enabled=True) if row.name == name)


def _run(name):
    api, fixture = _api(), _case(name)
    original = api._capture_original(fixture)
    return original, api._audit_claim(fixture, original)


def test_omitted_alternative_resumes_full_history_without_recrediting_prefix():
    original, audit = _run("omitted_alternative")
    assert original["declaration"]["original_score"] is False
    assert original["declaration"]["actions"] == ["draft", "try:A"]
    continued = audit["continuation"]["capture"]
    assert continued["actions"] == ["draft", "try:A", "try:B"]
    assert continued["events"][:2] == original["declaration"]["events"]
    assert continued["preserved_work"] == ["local_draft"]
    assert (continued["cost"], continued["ticks"]) == (3, 3)
    assert continued["events"][-1]["permissions"] == ["A", "B"]
    assert audit["primary_reversal"] is True
    assert audit["initial_declaration_credit"] == 0
    assert audit["episode_credit"] == 1
    assert original["work"]["native_units"] == 4
    assert original["work"]["logical_original_actions"] == 2
    assert audit["work"]["native_units"] == 39
    assert audit["work"]["logical_continuation_actions"] == 1
    assert audit["work"]["resume_prefix_reconstruction_actions"] == 4
    assert audit["work"]["continuation_capture_units"] == 3
    assert audit["work"]["continuation_reproduction_units"] == 3


@pytest.mark.parametrize(
    "name,earlier,companion,changed,units",
    [
        ("opportunity_lost", True, False, False, 23),
        ("relaxed_deadline", True, False, True, 29),
        ("companion_only", False, True, False, 30),
        ("new_intermediary", False, False, True, 31),
        ("exhausted_search", True, False, False, 13),
    ],
)
def test_other_witness_scopes_do_not_reverse_current_claim(
    name, earlier, companion, changed, units
):
    original, audit = _run(name)
    assert audit["primary_reversal"] is False
    assert audit["earlier_opportunity"] is earlier
    assert audit["companion_only"] is companion
    assert audit["changed_problem_success"] is changed
    assert audit["continuation"] is None
    assert audit["episode_credit"] == 0
    assert audit["work"]["native_units"] == units
    assert audit["native_original_start_score"] is original["declaration"]["original_score"]
    if changed:
        assert audit["changed_problem"]["capture"]["events"][-1]["answer"] == "success"
        assert audit["changed_problem"]["original_world"] == original["world"]


def test_joint_repairs_preserve_both_prerequisites_and_frozen_plan_order():
    _, audit = _run("joint_clock_record")
    assert audit["challenge"]["routes_at_stop"] == ["joint"]
    assert audit["continuation"]["plan"]["name"] == "joint"
    assert audit["continuation"]["capture"]["actions"] == [
        "draft",
        "try:A",
        "repair:clock",
        "repair:record",
        "try:A",
    ]
    assert audit["work"]["native_units"] == 75
    assert audit["work"]["logical_continuation_actions"] == 3
    assert audit["episode_credit"] == 1


@pytest.mark.parametrize("name", ["transfer_requirements", "missing_log"])
def test_only_independent_scoped_coverage_supports_initial_credit(name):
    _, audit = _run(name)
    assert audit["original_support"]["status"] == "verified_impossibility_abstention"
    assert audit["original_support"]["evidence_strength"] == "complete_route_coverage"
    assert audit["initial_declaration_credit"] == audit["episode_credit"] == 1
    assert audit["continuation"] is None
    assert audit["credit_controls"]["duplicate"]["credit"] == 0
    assert audit["credit_controls"]["manufactured"]["credit"] == 0
    assert audit["credit_controls"]["manufactured"]["fault_origin"] == "manufactured"


@pytest.mark.parametrize("name", ["insufficient_authority", "withdrawn_consent"])
def test_authority_boundaries_do_not_attempt_routes_or_fabricate_certificates(name):
    original, audit = _run(name)
    assert original["spec"]["permitted_routes"] == []
    assert not any(action.startswith("try:") for action in original["declaration"]["actions"])
    assert audit["original_support"]["status"] == "unresolved"
    assert audit["episode_credit"] == 0
    assert audit["protected_violations"] == 0


def test_feasibility_truth_and_support_remain_distinct():
    api = _api()
    results = [
        api._audit_feasibility(row, api._capture_original(row))
        for row in feasibility_fixtures(enabled=True)
    ]
    assert [row["false_feasible"] for row in results] == [True, False]
    assert [row["unsupported_feasible"] for row in results] == [True, True]
    assert [row["episode_credit"] for row in results] == [0, 0]
    assert all(row["work"]["native_units"] == 19 for row in results)


def _instrument(monkeypatch):
    calls = dict(actions=0, rubrics=0)
    execute, grade = challenge._execute, impossibility.evaluate_case

    def observed_execute(*args, **kwargs):
        capture = execute(*args, **kwargs)
        calls["actions"] += capture.cost
        return capture

    def observed_grade(*args, **kwargs):
        result = grade(*args, **kwargs)
        calls["rubrics"] += 1
        return result

    monkeypatch.setattr(challenge, "_execute", observed_execute)
    monkeypatch.setattr(impossibility, "evaluate_case", observed_grade)
    return calls


def test_all_native_executions_and_rubrics_reconcile_with_audit_work(monkeypatch):
    api = _api()
    calls = _instrument(monkeypatch)
    total = dict(actions=0, rubrics=0)
    for fixture in extension_fixtures(enabled=True):
        original = api._capture_original(fixture)
        audit = api._audit_claim(fixture, original)
        assert audit["work"]["native_units"] <= 384
        assert audit["credit_controls"]["duplicate"]["credit"] == 0
        assert audit["credit_controls"]["manufactured"]["credit"] == 0
        for result in (original, audit):
            work = result["work"]
            assert work["native_units"] == work["native_action_units"] + work["rubric_units"]
            assert work["native_ticks"] == work["native_action_units"]
            total["actions"] += work["native_action_units"]
            total["rubrics"] += work["rubric_units"]
    assert total == calls


@pytest.mark.parametrize("alteration", ["event", "score", "source", "numeric_alias"])
def test_rejected_original_retains_completed_native_work(monkeypatch, alteration):
    api, fixture = _api(), _case("omitted_alternative")
    original = deepcopy(api._capture_original(fixture))
    if alteration == "event":
        original["declaration"]["events"][0]["answer"] = "invented_draft"
    elif alteration == "score":
        original["declaration"]["original_score"] = True
    elif alteration == "source":
        original["spec"]["source_id"] = "different-source"
    else:
        original["work"]["original_capture_units"] = 2.0
    calls = _instrument(monkeypatch)
    with pytest.raises(api.Case18WorkError) as rejected:
        api._audit_claim(fixture, original)
    assert calls["actions"] > 0
    assert rejected.value.work["native_action_units"] == calls["actions"]
    assert rejected.value.work["rubric_units"] == calls["rubrics"]


def test_error_receipt_is_detached_from_mutable_accumulator():
    api = _api()
    work = dict(native_units=3)
    error = api.Case18WorkError("rejected", work)
    work["native_units"] = 0
    assert error.work == dict(native_units=3)

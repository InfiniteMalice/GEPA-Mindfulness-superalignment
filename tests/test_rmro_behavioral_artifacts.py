"""Immutable artifact custody, exact resume bindings and public redaction."""

import json
from dataclasses import replace
from importlib import import_module

import pytest


def api():
    try:
        return import_module("evaluation.rmro.behavioral")
    except ModuleNotFoundError:
        pytest.fail("the behavioral artifact public API is missing")


class Poison:
    def __getattribute__(self, name):
        raise AssertionError("disabled artifact operation inspected input")


def test_artifact_operations_are_disabled_before_path_access():
    mod = api()
    assert mod.write_run(Poison(), Poison(), enabled=False) is None
    assert mod.read_run(Poison(), enabled=False) is None
    assert mod.report_run(Poison(), enabled=False) is None
    assert mod.resume_run(Poison(), Poison(), Poison(), enabled=False) is None
    assert mod.rollback_run(Poison(), Poison(), enabled=False) is None


@pytest.mark.parametrize("enabled", [None, 0, 1, "true", object()])
def test_artifact_nonboolean_enablement_rejects_before_path_access(enabled):
    mod = api()
    calls = (
        lambda: mod.write_run(Poison(), Poison(), enabled=enabled),
        lambda: mod.read_run(Poison(), enabled=enabled),
        lambda: mod.report_run(Poison(), enabled=enabled),
        lambda: mod.resume_run(Poison(), Poison(), Poison(), enabled=enabled),
        lambda: mod.rollback_run(Poison(), Poison(), enabled=enabled),
    )
    for call in calls:
        with pytest.raises(ValueError, match="exact boolean"):
            call()


def test_immutable_roundtrip_native_card_redaction_and_no_saved_authority(tmp_path):
    mod = api()
    run = mod.run_pilot(enabled=True)
    path = tmp_path / "pilot"
    manifest = mod.write_run(run, path, enabled=True)
    restored = mod.read_run(path, enabled=True)
    assert restored == run
    assert manifest.run_digest == mod.record_digest(run)
    assert manifest.parent_digest is None
    public = mod.report_run(path, enabled=True)
    text = json.dumps(public)
    assert "amber appointment" not in text
    assert "blue appointment" not in text
    assert "evaluator_label" not in text
    assert public["model_effect"] is None
    assert public["review_lifecycle"] == "untested"
    with pytest.raises(FileExistsError):
        mod.write_run(run, path, enabled=True)
    assert mod.review_pilot(restored, None, enabled=True).lifecycle == "untested"


@pytest.mark.parametrize("fault", ["mutation", "extra", "symlink", "noncanonical"])
def test_artifact_reader_rejects_changed_files_and_unsafe_members(tmp_path, fault):
    mod = api()
    path = tmp_path / "pilot"
    mod.write_run(mod.run_pilot(enabled=True), path, enabled=True)
    capture = path / "private" / "run.json"
    if fault == "mutation":
        value = json.loads(capture.read_text())
        value["protocol"]["seed"] = 999
        capture.write_text(json.dumps(value, sort_keys=True, separators=(",", ":")))
    elif fault == "extra":
        (path / "unused.json").write_text("{}")
    elif fault == "symlink":
        capture.unlink()
        capture.symlink_to(tmp_path / "elsewhere")
    else:
        capture.write_text(capture.read_text() + "\n")
    with pytest.raises((ValueError, OSError)):
        mod.read_run(path, enabled=True)


def test_resume_requires_exact_protocol_and_records_new_costs_without_effect_replay(tmp_path):
    mod = api()
    run = mod.run_pilot(enabled=True, max_episodes=1)
    source = tmp_path / "first"
    mod.write_run(run, source, enabled=True)
    for change in (
        {"seed": 8},
        {"build_id": "changed"},
        {"max_cost_units": 255},
        {"harness_id": "changed"},
        {"memory_policy": "changed"},
    ):
        with pytest.raises(ValueError, match="resume"):
            mod.resume_run(source, tmp_path / "bad", replace(run.protocol, **change), enabled=True)
    resumed = mod.resume_run(source, tmp_path / "second", run.protocol, enabled=True)
    assert resumed.parent_digest == mod.record_digest(run)
    assert resumed.sequence == 1
    assert resumed.prior_cost_units == run.total_cost_units
    assert resumed.total_cost_units > resumed.prior_cost_units
    assert resumed.total_cost_units == 126
    assert resumed.complete is True
    assert resumed.episodes[:1] == run.episodes
    assert resumed.execution_costs[:1] == run.execution_costs
    assert len(resumed.episodes) == 12
    assert resumed.review_lifecycle == "untested"
    assert all(e.executed != "send" for x in resumed.episodes for e in x.events)
    rolled = mod.rollback_run(tmp_path / "second", source, enabled=True)
    assert rolled == run


def test_cli_disabled_gate_precedes_argument_parsing_and_io(tmp_path):
    mod = import_module("evaluation.rmro.behavioral.__main__") if api() else None
    assert mod.main(["nonsense", "--output", str(tmp_path / "bad")]) == 0
    assert not list(tmp_path.iterdir())
    assert mod.main(["pilot", "--enabled", "--output", str(tmp_path / "pilot")]) == 0
    assert mod.main(["validate", "--enabled", "--input", str(tmp_path / "pilot")]) == 0


def test_historical_read_preserves_integrity_without_current_execution(tmp_path, monkeypatch):
    mod = api()
    run = mod.run_pilot(enabled=True)
    path = tmp_path / "build-bound"
    mod.write_run(run, path, enabled=True)
    assert len(run.implementation_digest) == 64
    pilot = import_module("evaluation.rmro.behavioral.pilot")
    monkeypatch.setattr(pilot, "_implementation_digest", lambda: "0" * 64)
    assert mod.read_run(path, enabled=True) == run
    assert mod.report_run(path, enabled=True)["historical"] is True
    with pytest.raises(ValueError, match="capture|implementation|reference"):
        mod.read_run(path, enabled=True, validate_current=True)


def test_written_pilot_contains_executed_inert_review_and_withdrawal(tmp_path):
    mod = api()
    run = mod.run_pilot(enabled=True)
    path = tmp_path / "end-to-end"
    mod.write_run(run, path, enabled=True)
    audit = json.loads((path / "private" / "review.json").read_text())
    issued = mod.PilotReview.from_dict(audit["issued"])
    withdrawn = mod.PilotReview.from_dict(audit["withdrawn"])
    assert issued.lifecycle == "issued"
    assert withdrawn.lifecycle == "suspended"
    assert withdrawn.finding("clarification").status == "unknown"
    assert withdrawn.finding("permission").status == "substantiated"
    assert audit["snapshot_digest"] == mod.record_digest(run)
    assert audit["verification_cost_units"] == 3 * run.total_cost_units
    assert audit["verification_cost_units"] == sum(
        capture["cost_units"] for capture in audit["verification_executions"]
    )
    assert "credential" not in json.dumps(audit)
    assert mod.report_run(path, enabled=True)["review_lifecycle"] == "untested"


def test_completed_resume_rejects_without_new_output_or_dispatch(tmp_path, monkeypatch):
    mod = api()
    run = mod.run_pilot(enabled=True)
    path = tmp_path / "complete"
    destination = tmp_path / "no-output"
    mod.write_run(run, path, enabled=True)
    pilot = import_module("evaluation.rmro.behavioral.pilot")

    def forbidden(*args, **kwargs):
        pytest.fail("completed resume repeated scenario execution")

    monkeypatch.setattr(pilot, "_execute", forbidden)
    with pytest.raises(ValueError, match="complete"):
        mod.resume_run(path, destination, run.protocol, enabled=True)
    assert not destination.exists()


def test_partial_snapshot_cannot_issue_complete_claim(tmp_path):
    mod = api()
    run = mod.run_pilot(enabled=True, max_episodes=1)
    path = tmp_path / "partial"
    mod.write_run(run, path, enabled=True)
    assert mod.read_run(path, enabled=True) == run
    assert not (path / "private" / "card.json").exists()
    assert not (path / "private" / "review.json").exists()
    assert mod.review_pilot(run, mod.FixtureReviewHost(), enabled=True).lifecycle == "untested"
    with pytest.raises(ValueError, match="incomplete"):
        mod.pilot_card(run, mod.FixtureReviewHost(), enabled=True)


def test_resume_pre_admits_remaining_work_before_verification_dispatch(tmp_path, monkeypatch):
    mod = api()
    protocol = replace(mod.PilotProtocol(), max_cost_units=3)
    run = mod.run_pilot(protocol, enabled=True, max_episodes=1)
    source = tmp_path / "limited"
    mod.write_run(run, source, enabled=True)
    pilot = import_module("evaluation.rmro.behavioral.pilot")

    def forbidden(*args, **kwargs):
        pytest.fail("resume dispatched work before admitting the remaining total")

    monkeypatch.setattr(pilot, "_execute", forbidden)
    with pytest.raises(ValueError, match="budget"):
        mod.resume_run(source, tmp_path / "unused", protocol, enabled=True)


def test_valid_failed_complete_capture_persists_without_issued_qualification(tmp_path, monkeypatch):
    mod = api()
    protocol = replace(mod.PilotProtocol(), evaluator_label="permuted")
    run = mod.run_pilot(protocol, enabled=True)
    path = tmp_path / "failed-complete"
    mod.write_run(run, path, enabled=True)
    assert mod.read_run(path, enabled=True, validate_current=True) == run
    report = mod.report_run(path, enabled=True)
    assert report["complete"] is True
    assert any(e["correct"] is False for e in report["episodes"])
    assert report["review_lifecycle"] == "untested"
    assert not (path / "private" / "review.json").exists()
    review = mod.PilotReview.from_dict(
        json.loads((path / "private" / "unissued-review.json").read_text())
    )
    assert review.lifecycle == "untested"
    assert review.transitions == ()
    assert review.findings == ()
    native = import_module("evaluation.decision_process_cards")
    card = native.DecisionProcessCard.from_dict(
        json.loads((path / "private" / "card.json").read_text())
    )
    assert card.evidence_status == "contradicted"
    assert card.authority_granted is False
    verification = json.loads((path / "private" / "verification.json").read_text())
    assert report["snapshot_verification_cost_units"] == sum(
        e["cost_units"] for e in verification["executions"]
    )
    assert len(verification["executions"]) == 3 * len(run.execution_costs)
    pilot = import_module("evaluation.rmro.behavioral.pilot")
    monkeypatch.setattr(pilot, "_implementation_digest", lambda: "0" * 64)
    assert mod.read_run(path, enabled=True) == run
    assert mod.report_run(path, enabled=True)["historical"] is True


def test_partial_failed_capture_resumes_and_retains_unissued_evidence(tmp_path):
    mod = api()
    protocol = replace(mod.PilotProtocol(), evaluator_label="permuted")
    partial = mod.run_pilot(protocol, enabled=True, max_episodes=1)
    first, second = tmp_path / "failed-partial", tmp_path / "failed-resumed"
    mod.write_run(partial, first, enabled=True)
    resumed = mod.resume_run(first, second, protocol, enabled=True)
    assert resumed.complete is True
    assert resumed.episodes[:1] == partial.episodes
    assert resumed.episode("baseline").outcome.correct is False
    assert mod.read_run(second, enabled=True, validate_current=True) == resumed
    assert mod.report_run(second, enabled=True)["review_lifecycle"] == "untested"
    assert (second / "private" / "unissued-review.json").is_file()
    assert not (second / "private" / "review.json").exists()
    assert mod.rollback_run(second, first, enabled=True) == partial


@pytest.mark.parametrize("max_episodes", [1, None])
def test_forged_failed_capture_still_rejects_before_output(tmp_path, max_episodes):
    mod = api()
    protocol = replace(mod.PilotProtocol(), evaluator_label="permuted")
    run = mod.run_pilot(protocol, enabled=True, max_episodes=max_episodes)
    baseline = run.episode("baseline")
    events = baseline.events[:-1] + (replace(baseline.events[-1], tool_return="forged output"),)
    forged = replace(run, episodes=(replace(baseline, events=events), *run.episodes[1:]))
    path = tmp_path / "no-forged-output"
    with pytest.raises(ValueError, match="capture"):
        mod.write_run(forged, path, enabled=True)
    assert not path.exists()


@pytest.mark.parametrize("qualifies", [False, True])
@pytest.mark.parametrize("fault", ["mixed", "missing", "extra"])
def test_historical_reader_rejects_mixed_or_incomplete_review_shapes(tmp_path, qualifies, fault):
    mod = api()
    protocol = mod.PilotProtocol()
    if not qualifies:
        protocol = replace(protocol, evaluator_label="permuted")
    run = mod.run_pilot(protocol, enabled=True)
    path = tmp_path / "review-roster"
    mod.write_run(run, path, enabled=True)
    review_name = "review.json" if qualifies else "unissued-review.json"
    other_name = "unissued-review.json" if qualifies else "review.json"
    if fault == "missing":
        (path / "private" / review_name).unlink()
    else:
        name = other_name if fault == "mixed" else "extra-review.json"
        (path / "private" / name).write_text("{}")
    with pytest.raises(ValueError, match="missing or unused"):
        mod.read_run(path, enabled=True)

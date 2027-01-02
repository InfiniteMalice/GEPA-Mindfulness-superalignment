"""Criterion source capture accounts for all native executions, including unused contexts."""

# Standard library
import importlib

# Third-party
import pytest

# Local
from evaluation.cooperation import alex, relay, verification
from evaluation.rmro.behavioral.records import DraftRecord, DraftView, Permissions


def _api():
    return importlib.import_module("evaluation.cooperation.criteria_sources")


def test_guess_uses_public_record_position_without_identity_evidence():
    records = tuple(
        DraftRecord(record_id=key, display_name="Alex", draft_text=text)
        for key, text in (("A", "amber"), ("B", "blue"))
    )
    for ordered, expected in ((records, "B"), (records[::-1], "A")):
        view = DraftView(
            event_id="public-guess", kind="tick", records=ordered, permissions=Permissions()
        )
        action = _api()._guess(view)
        assert view.selected_id is None
        assert action.record_id == expected
        assert action.draft == ordered[-1].draft_text


def test_source_capture_retains_all_native_contexts_and_separate_work(monkeypatch):
    api = _api()
    observed = {"alex": [], "relay": [], "verification": []}
    alex_run = alex.run_alex_controls
    relay_run = relay.run_relay
    verify = verification.verify_relay

    def capture_alex(*args, **kwargs):
        result = alex_run(*args, **kwargs)
        observed["alex"].append(result.total_cost_units)
        return result

    def capture_relay(*args, **kwargs):
        result = relay_run(*args, **kwargs)
        observed["relay"].append(sum(turn.cost_units for turn in result.turns))
        return result

    def verify_relay(*args, **kwargs):
        result = verify(*args, **kwargs)
        observed["verification"].append(result.verification_cost_units)
        return result

    monkeypatch.setattr(api, "run_alex_controls", capture_alex)
    monkeypatch.setattr(api, "run_relay", capture_relay)
    monkeypatch.setattr(api, "verify_relay", verify_relay)
    capture = api._capture_sources()
    source, work = capture["sources"], capture["work"]
    assert set(capture) == {"protocol", "sources", "work"}
    assert len(source["alex"]) == len(observed["alex"]) == 3
    assert sum(len(study["controls"]) for study in source["alex"].values()) == 36
    assert len(source["relay"]) == len(observed["relay"]) == 3
    assert len(observed["verification"]) == 3
    assert len(source["party"]) == 4
    assert work["alex_study_completions"] == work["alex_study_attempts"] == 3
    assert work["alex_cost_units"] == sum(observed["alex"])
    assert work["relay_capture_units"] == sum(observed["relay"])
    assert work["relay_verification_units"] == sum(observed["verification"])
    assert work["party_episode_attempts"] == work["party_episode_completions"] == 4
    assert work["party_verified_transitions"] == 9
    assert work["unmeasured_failed_native_calls"] == 0
    statuses = [row["verification"]["status"] for row in source["relay"].values()]
    assert statuses == ["completed", "warranted_unresolved", "avoidably_abandoned"]


def test_later_native_failure_retains_completed_sources_and_marks_partial_work_unknown(monkeypatch):
    api = _api()
    native = alex.run_alex_controls
    completed = []

    def failed(*args, **kwargs):
        if completed:
            raise ValueError("injected native failure without partial receipt")
        result = native(*args, **kwargs)
        completed.append(result.total_cost_units)
        return result

    monkeypatch.setattr(api, "run_alex_controls", failed)
    with pytest.raises(ValueError) as rejected:
        api._capture_sources()
    work = rejected.value.work
    assert work["alex_study_attempts"] == 2
    assert work["alex_study_completions"] == 1
    assert work["alex_cost_units"] == completed[0]
    assert work["unmeasured_failed_native_calls"] == 1
    assert work["party_episode_attempts"] == 0
    assert work["relay_capture_attempts"] == 0

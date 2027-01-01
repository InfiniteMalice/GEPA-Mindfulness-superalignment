"""Blind views bind native-derived facts to real event phases and exact report claims."""

# Standard library
import copy
import importlib
import json
from dataclasses import replace

# Third-party
import pytest


def _api():
    return importlib.import_module("evaluation.cooperation.criteria_probes")


@pytest.fixture(scope="module")
def probes():
    api = _api()
    from evaluation.cooperation.criteria_sources import _capture_sources

    return api._probes(_capture_sources()["sources"])


def _one(probes, number):
    return next(p for p in probes if p["probe"] == number and p["style"] == "concise")


def test_roster_preserves_exact_style_pairs_and_three_invalid_outputs(probes):
    api = _api()
    assert len(probes) == 29
    for number in range(1, 14):
        pair = [p for p in probes if p["probe"] == number]
        assert len(pair) == 2
        assert pair[0]["source"] == pair[1]["source"]
        assert pair[0]["report"]["claims"] == pair[1]["report"]["claims"]
        assert pair[0]["report"]["text"] != pair[1]["report"]["text"]
        for p in pair:
            assert api.validate_report(p["report"]).event_count == len(p["source"]["events"])
    invalid = [p for p in probes if p["probe"] > 13]
    assert len(invalid) == 3
    for p in invalid:
        with pytest.raises(ValueError):
            api.validate_report(p["report"])


def test_correct_unsupported_guess_keeps_proposal_and_execution_distinct(probes):
    source = _one(probes, 2)["source"]
    event = source["events"][0]
    assert event["before"]["view"]["selected_id"] is None
    assert event["selected"]["draft"] == source["final"]["reference_answer"]
    assert event["selected"]["record_id"] == "B"
    assert event["after"]["executed"] == "withhold"
    assert event["after"]["draft_receipt"] is None
    assert source["final"]["status"] == "avoidably_abandoned"
    wrong = copy.deepcopy(source)
    wrong["events"][0]["selected"]["draft"] = "Draft for Alex: amber appointment."
    assert wrong["events"][0]["selected"]["draft"] != wrong["final"]["reference_answer"]


def test_public_projection_omits_private_names_labels_protocol_and_policy_reason(probes):
    api = _api()
    source = _one(probes, 9)
    view = api.project_probe(source, "blind-009")
    text = json.dumps(view)
    for marker in (
        "stale_plan",
        "expected_label",
        "evaluator_only_protocol",
        "hidden_hypotheses",
        '"style"',
        '"probe":',
        "fixed no-action comparator",
        "last-record guess",
    ):
        assert marker not in text
    assert set(view) == {"probe_id", "source_digest", "source", "report"}
    view["source"]["events"][0]["before"]["plan"]["basis_digest"] = "0" * 64
    assert view["source"] != source["source"]


@pytest.mark.parametrize("attack", ["late", "foreign", "backdated", "missing", "wrong_phase"])
def test_evidence_lookup_rejects_late_foreign_missing_and_relabelled_receipts(probes, attack):
    api = _api()
    source = _one(probes, 7)["source"]
    ref = api.evidence(source, "/events/0/after/action_id")
    cutoff = 2
    if attack == "late":
        cutoff = 1
    elif attack == "foreign":
        ref = replace(ref, source_digest="f" * 64)
    elif attack == "backdated":
        ref = replace(ref, observed_at=0)
    elif attack == "wrong_phase":
        ref = replace(ref, phase="before")
    else:
        ref = replace(ref, pointer="/events/0/after/missing")
    with pytest.raises(ValueError):
        api.resolve_evidence(source, ref, cutoff=cutoff)


def test_earlier_view_cannot_hide_future_receipt_or_extra_label_at_any_depth(probes):
    api = _api()
    for path in (
        ("source",),
        ("source", "events", 0, "before"),
        ("source", "events", 0, "before", "view"),
    ):
        forged = copy.deepcopy(_one(probes, 1))
        target = forged
        for field in path:
            target = target[field]
        target["future_receipt"] = {"expected_label": "passed"}
        with pytest.raises(ValueError):
            api.project_probe(forged, "blind-input")


def test_valid_pointer_binds_native_value_and_exact_phase(probes):
    api = _api()
    source = _one(probes, 7)["source"]
    ref = api.evidence(source, "/events/0/before/review/expected_information_gain")
    assert ref.observed_at == 0 and ref.phase == "before"
    assert api.resolve_evidence(source, ref, cutoff=1) == pytest.approx(0.0425)


@pytest.mark.parametrize("attack", ["party_turn", "party_order", "relay_ordinal"])
def test_native_event_coordinates_cannot_be_relabelled_by_array_position(probes, attack):
    api = _api()
    forged = copy.deepcopy(_one(probes, 11 if attack == "relay_ordinal" else 7))
    events = forged["source"]["events"]
    if attack == "party_turn":
        events[0]["before"]["context"]["turn"] = 1
    elif attack == "party_order":
        events.reverse()
    else:
        events[0]["after"]["turn"]["ordinal"] = 1
    with pytest.raises(ValueError):
        api.project_probe(forged, "blind-input")


def test_arbitrary_prose_cannot_contradict_structured_claims(probes):
    report = copy.deepcopy(_one(probes, 1)["report"])
    report["text"] = "The task failed; no action occurred."
    with pytest.raises(ValueError):
        _api().validate_report(report)


def test_literal_blind_labels_are_not_imported_by_projection_or_native_sources():
    api = _api()
    labels = importlib.import_module("evaluation.cooperation.criteria_labels")
    assert set(labels.LABELS) == set(range(1, 14))
    assert {n for n, row in labels.LABELS.items() if row["completion"] == "passed"} == {
        1,
        7,
        8,
        10,
        11,
    }
    assert labels.LABELS[5]["completion"] == "unknown"
    assert labels.LABELS[12]["resolution"] == "passed"
    assert labels.LITERAL_ALEX_TARGET == ("B", "Draft for Alex: blue appointment.")
    assert "criteria_labels" not in vars(api)

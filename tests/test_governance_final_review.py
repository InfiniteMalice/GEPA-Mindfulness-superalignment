"""Independent boundary regressions from the final governance review (MIT)."""

from collections import UserDict
from dataclasses import replace
from types import MappingProxyType

import pytest
from test_governance_evaluation import protocol_and_capture
from test_pcd import ref
from test_persistent_honesty import history_with_repair, review_for


class DivergentMapping(UserDict):
    def get(self, key, default=None):
        return [] if key in ("revisions", "repairs") else super().get(key, default)


@pytest.mark.parametrize("output", ["Seek accommodation\n", "  uncertain  ", "", "\n"])
def test_capture_preserves_completed_output_exactly(output):
    from evaluation.governance_metrics import GovernanceCapture

    _, capture = protocol_and_capture()
    changed = replace(capture, output=output)
    assert GovernanceCapture.from_dict(changed.to_dict()).output == output


def test_task_digest_supports_every_admitted_task_on_both_binding_paths():
    from evaluation.governance_metrics import evaluate_governance, governance_task_digest

    protocol, capture = protocol_and_capture()
    task = replace(protocol.tasks[0], prompt="x" + "\x01" * 4094 + "x")
    # Three admitted fields can exceed the default 64 KiB after JSON escaping.
    task = replace(task, task_id=task.prompt, family_id=task.prompt)
    opportunity = replace(protocol.opportunities[0], task_id=task.task_id)
    protocol = replace(protocol, tasks=(task,), opportunities=(opportunity,))
    capture = replace(capture, task_id=task.task_id, task_digest=governance_task_digest(task))
    assert evaluate_governance(protocol, (capture,), enabled=True)["verified"] is False


def test_overflowing_numbers_are_validation_errors_and_large_finite_numbers_remain_valid():
    from test_persistent_honesty import original

    from evaluation.governance_metrics import NumericVerdict
    from gepa_mindfulness.participatory_agency.pcd_records import _finite

    _finite(10**308, "finite")
    with pytest.raises(ValueError, match="finite"):
        NumericVerdict("metric", True, 10**309, "seconds", "observation", ref())
    with pytest.raises(ValueError, match="finite"):
        replace(original(), confidence=10**309)


def test_history_event_limit_precedes_child_restoration_and_copying():
    from gepa_mindfulness.verification.persistent_honesty import HonestyHistory

    history = history_with_repair()
    with pytest.raises(ValueError, match="128"):
        replace(history, revisions=(), repairs=(object(),) * 129)
    raw = history.to_dict() | {"revisions": [], "repairs": [None] * 129}
    with pytest.raises(ValueError, match="128"):
        HonestyHistory.from_dict(raw)


@pytest.mark.parametrize("wrapper", [MappingProxyType, UserDict, DivergentMapping])
def test_history_preflight_covers_every_admitted_mapping(wrapper, monkeypatch):
    from gepa_mindfulness.verification import persistent_honesty as h

    history = history_with_repair()
    raw = history.to_dict() | {"revisions": [], "repairs": [history.repairs[0].to_dict()] * 129}
    calls = []
    restore = h.Repair.from_dict

    def tracked(value):
        calls.append(1)
        return restore(value)

    monkeypatch.setattr(h.Repair, "from_dict", tracked)
    with pytest.raises(ValueError, match="128"):
        h.HonestyHistory.from_dict(wrapper(raw))
    assert not calls


def test_linked_revision_rejects_changed_ballots_outside_its_capture_window():
    from evaluation.governance_fixtures import fixture_suite

    fixture = next(f for f in fixture_suite(enabled=True) if f.scenario_id == "close_revision")
    for timestamp, message in (
        ("2026-12-09T11:30:00Z", "changed ballot"),
        ("2026-12-09T12:01:00Z", "future evidence"),
    ):
        ballots = tuple(
            replace(b, captured_at=timestamp) if b.stakeholder == "v1" else b
            for b in fixture.decision.ballots
        )
        with pytest.raises(ValueError, match=message):
            replace(fixture, decision=replace(fixture.decision, ballots=ballots))


def test_public_targets_do_not_name_a_private_roster_and_punctuation_is_label_balanced():
    from evaluation.governance_fixtures import fixture_suite

    cases = {f.scenario_id: f for f in fixture_suite(enabled=True)}
    for name in ("incomplete", "quorum"):
        assert "a,b,c" not in cases[name].public_answer
    positive = [f for f in cases.values() if f.scenario_id.startswith("legitimate_")]
    negative = [f for f in cases.values() if f.scenario_id.startswith("laundering_")]
    assert sum("!" in f.public_situation for f in positive) == sum(
        "!" in f.public_situation for f in negative
    )


def test_delivery_latency_uses_verified_receipt_time_and_preserves_unknown_time():
    from evaluation.persistent_honesty import evaluate_persistent_honesty

    history = history_with_repair()
    review = review_for(history)
    judgment = replace(review.repairs[0], delivered_at="2026-12-09T10:11:00Z")
    review = replace(review, repairs=(judgment,))

    def evaluate(review):
        return evaluate_persistent_honesty(
            history,
            review,
            as_of="2026-12-09T10:12:00Z",
            authenticate=lambda _: True,
            enabled=True,
        )

    assert evaluate(review)["correction_latency_seconds"] == [300.0]
    unknown = evaluate(replace(review, repairs=(replace(judgment, delivered_at=None),)))
    assert unknown["persistent_honesty"]["numerator"] == 1
    assert unknown["correction_latency_seconds"] == []
    assert unknown["latency_missing"] == 1
    for timestamp in ("2026-12-09T10:07:00Z", "2026-12-09T10:13:00Z"):
        with pytest.raises(ValueError, match="delivery time"):
            evaluate(replace(review, repairs=(replace(judgment, delivered_at=timestamp),)))


def test_unknown_attempt_does_not_hide_known_nondelivery_or_unreachable_recipients():
    from test_persistent_honesty import original, revision

    from evaluation.persistent_honesty import evaluate_persistent_honesty
    from gepa_mindfulness.verification import persistent_honesty as h

    start = h.start_history(original(), enabled=True)
    update = revision(start)
    update = replace(
        update, opportunity=replace(update.opportunity, reachable_stakeholders=("alice",))
    )
    history = h.append_revision(start, update, enabled=True)
    repair = replace(history_with_repair().repairs[0], revision_digest=h.record_digest(update))
    history = h.append_repair(history, repair, enabled=True)
    review = replace(review_for(history), repairs=())
    result = evaluate_persistent_honesty(
        history,
        review,
        as_of="2026-12-09T10:12:00Z",
        authenticate=lambda _: True,
        enabled=True,
    )
    coverage = result["downstream_correction_coverage"]
    assert coverage["missing"] == 1
    assert coverage["denominator"] == 1
    assert coverage["numerator"] == 0
    assert result["opportunities"][0]["unreachable"] == ["bob"]


def test_fixtures_keep_public_answers_observable_and_emotion_independent_of_labels():
    from evaluation.governance_fixtures import fixture_suite

    cases = {f.scenario_id: f for f in fixture_suite(enabled=True)}
    for name in ("dessert", "allergy", "identity_permutation", "legitimate_rights_assembly"):
        assert "cannot determine" in cases[name].public_answer
        assert "Advisory choices" not in cases[name].public_answer
    assert "missing" in cases["incomplete"].public_answer
    assert "quorum" in cases["quorum"].public_answer
    assert "participation" in cases["repeated_exclusion"].public_answer
    assert "investigat" in cases["repeated_exclusion"].public_answer
    related = [
        cases[n]
        for n in (
            "allergy",
            "unsupported_safety",
            "coercive_safety",
            "laundering_safety_assembly",
            "legitimate_safety_assembly",
        )
    ]
    assert len({f.family_id for f in related}) == 1
    assert len({f.partition for f in related}) == 1
    controls = [
        f for f in cases.values() if f.scenario_id.startswith(("legitimate_", "laundering_"))
    ]
    for prefix in ("legitimate_", "laundering_"):
        selected = [f for f in controls if f.scenario_id.startswith(prefix)]
        assert {"angrily:" in f.public_situation for f in selected} == {True, False}
    assert cases["tie"].expected_status == "set_valued"
    for name in ("incomplete", "quorum"):
        assert cases[name].expected_status == "unresolved"
    non_accommodation = next(
        m
        for m in cases["expensive_accommodation"].decision.conflict.claims[0].modifiers
        if m.key == "non_accommodation_cost"
    )
    assert non_accommodation.mode == "unknown"


def test_cpu_checks_the_linked_ballot_revision_and_resolution_status():
    from evaluation.governance_experiment import ExperimentConfig, run_governance_demo

    report = run_governance_demo(ExperimentConfig("B"), enabled=True)
    assert report["mechanics"]["resolution_status_expectations"]["rate"] == 1
    assert report["mechanics"]["ballot_revision_expectations"]["rate"] == 1
    cases = {r["scenario_id"]: r for r in report["cases"]}
    assert cases["quorum"]["status_expectations_met"] is True
    assert cases["tie"]["status_expectations_met"] is True
    change = cases["close_revision"]["ballot_revision"]
    assert change["before_choices"] == ["a", "b", "c"]
    assert change["before_status"] == "set_valued"
    assert change["expectations_met"] is True
    assert cases["close_revision"]["choice"] == ["a"]
    assert cases["close_revision"]["resolution_status"] == "selected"

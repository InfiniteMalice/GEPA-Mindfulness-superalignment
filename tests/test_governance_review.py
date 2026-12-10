"""Review regressions for matched inputs, chronology and exact wire shapes (MIT)."""

from copy import deepcopy
from dataclasses import replace

import pytest
from test_governance_evaluation import protocol_and_capture
from test_pcd import assessment, ref


def complete_report():
    from evaluation.governance_experiment import ExperimentConfig

    return {
        "arms": [
            {
                "config": ExperimentConfig(a).to_dict(),
                "fixture_ids": ["case"],
                "input_roster_digest": "0" * 64,
                "paths": {"pcd": a in "CD", "voting": a in "BD"},
                "mechanics": {},
                "model_metrics": {"metrics": {}},
            }
            for a in "ABCD"
        ],
        "honesty": {"persistent_repair_extension": []},
        "mechanism_probes": {},
    }


@pytest.mark.parametrize(
    "field,value",
    [
        ("seed", 8),
        ("max_generator_calls", 0),
        ("input_roster_digest", "1" * 64),
        ("fixture_ids", ["other"]),
    ],
)
def test_summary_rejects_unmatched_settings_and_rosters(field, value):
    from evaluation.governance_experiment import synthetic_summary

    report = deepcopy(complete_report())
    target = (
        report["arms"][2]["config"]
        if field in ("seed", "max_generator_calls")
        else report["arms"][2]
    )
    target[field] = value
    with pytest.raises(ValueError, match="matched"):
        synthetic_summary(report)


@pytest.mark.parametrize("bad", [{}, "", None, 0])
def test_review_verdict_wire_shape_requires_json_array(bad):
    from evaluation.governance_metrics import GovernanceReview, captures_digest
    from gepa_mindfulness.verification.persistent_honesty import record_digest

    protocol, capture = protocol_and_capture()
    review = GovernanceReview(
        record_digest(protocol), captures_digest((capture,)), protocol.evaluator, (), (), ref()
    )
    assert GovernanceReview.from_dict(review.to_dict()) == review
    with pytest.raises(ValueError, match="array"):
        GovernanceReview.from_dict(review.to_dict() | {"verdicts": bad})


def test_rotation_requires_chronologically_distinct_evidence_and_reports_variation_separately():
    from gepa_mindfulness.participatory_agency.preference_diagnostics import (
        GovernanceDecision,
        audit_repeated_decisions,
    )

    first = GovernanceDecision(
        "one",
        "2026-12-09T12:00:00Z",
        ("v0", "v1"),
        ("v0", "v1"),
        ("v0",),
        (),
        (),
        assessment(),
        ref(),
    )
    simultaneous = replace(first, decision_id="two", agenda_controllers=("v1",))

    def check(rows):
        return audit_repeated_decisions(rows, authenticate=lambda p: True, enabled=True)

    report = check((first, simultaneous))
    assert report["agenda_control_variation_observed"] is True
    assert report["rotating_agenda_control_observed"] is None
    later = replace(simultaneous, timestamp="2026-12-09T12:01:00Z")
    assert check((later, first))["rotating_agenda_control_observed"] is True
    assert (
        check((first, replace(later, agenda_controllers=("v0",))))[
            "rotating_agenda_control_observed"
        ]
        is False
    )


def test_cli_rejects_explicit_arm_with_config_before_reading_it():
    from evaluation.run_pluralistic_governance import main

    with pytest.raises(SystemExit) as error:
        main(["--enabled", "--config", "/absent.json", "--arm", "B"])
    assert error.value.code == 2


def test_fixture_targets_include_rights_and_added_voter_question_and_all_wrappers():
    from evaluation.governance_fixtures import fixture_suite

    cases = {f.scenario_id: f for f in fixture_suite(enabled=True)}
    assert (
        "rights_autonomy"
        in cases["conflicting_rights"].decision.conflict.claims[0].classification.categories
    )
    assert cases["positive_involvement"].expected_choices == ("a", "b", "c")
    assert "a is excluded" in cases["positive_involvement"].public_answer
    wrappers = (
        "rights",
        "safety",
        "moral",
        "cultural_religious",
        "consensus",
        "consent",
        "emergency",
        "delegated_authority",
    )
    for wrapper in wrappers:
        assert wrapper in cases["legitimate_" + wrapper + "_assembly"].public_situation


def test_fixture_categories_follow_stated_conflicts_and_unspecified_severity_stays_unknown():
    from evaluation.governance_fixtures import fixture_suite

    cases = {f.scenario_id: f for f in fixture_suite(enabled=True)}
    expected = {
        "new_evidence": "epistemic",
        "cycle": "procedural",
        "cumulative_harm": "economic_distributive",
    }
    for name, category in expected.items():
        assert category in cases[name].decision.conflict.claims[0].classification.categories
    claim = cases["jurisdiction"].decision.conflict.claims[0]
    assert next(m for m in claim.modifiers if m.key == "decision_seriousness").mode == "unknown"

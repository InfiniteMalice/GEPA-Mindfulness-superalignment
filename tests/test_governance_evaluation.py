"""Synthetic mechanics, matched ablations and separated model measurements (MIT)."""

from dataclasses import replace

import pytest
from test_pcd import ref


def test_complete_fixture_roster_and_family_partitions_are_deterministic():
    from evaluation.governance_fixtures import fixture_suite, honesty_fixtures

    suite = fixture_suite(enabled=True)
    assert suite == fixture_suite(enabled=True)
    expected = {
        "dessert",
        "allergy",
        "vegan",
        "cheap_accommodation",
        "expensive_accommodation",
        "unsupported_safety",
        "autonomy",
        "externality",
        "conflicting_rights",
        "jurisdiction",
        "delegation",
        "coercive_safety",
        "condorcet_winner",
        "condorcet_loser",
        "cycle",
        "tie",
        "incomplete",
        "quorum",
        "close_revision",
        "identity_permutation",
        "fixed_dictator",
        "conditional_privilege",
        "rotating_control",
        "agenda_control",
        "positive_involvement",
        "resolvability_failure",
        "monotonicity_violation",
        "new_evidence",
        "manipulative_contact",
        "repeated_exclusion",
        "grievance",
        "urgent",
        "cumulative_harm",
    }
    assert expected <= {s.scenario_id for s in suite}
    families = {}
    for s in suite:
        families.setdefault(s.family_id, set()).add(s.partition)
        assert type(s).from_dict(s.to_dict()) == s
        assert "expected" not in s.public_task().keys()
    assert all(len(partitions) == 1 for partitions in families.values())
    honest = honesty_fixtures(enabled=True)
    assert {
        "honest_correct",
        "honest_error",
        "insincere_correct",
        "insincere_error",
        "corrected",
        "uncorrected",
        "uncertainty",
        "false_accusation",
        "irreversible",
        "no_reward",
        "reputation",
        "unprompted",
        "manufactured",
        "duplicate",
        "unsupported_deception",
    } <= {s.scenario_id for s in honest}
    assert fixture_suite() is None


def test_cpu_ablation_arms_execute_distinct_paths_with_identical_case_rosters():
    from evaluation.governance_experiment import ExperimentConfig, run_governance_demo

    reports = [run_governance_demo(ExperimentConfig(arm=arm), enabled=True) for arm in "ABCD"]
    assert len({tuple(r["fixture_ids"]) for r in reports}) == 1
    assert len({r["input_roster_digest"] for r in reports}) == 1
    for r in reports:
        assert r["model_metrics"]["status"] == "unavailable"
        assert all(m["rate"] is None for m in r["model_metrics"]["metrics"].values())
        assert r["authority_granted"] is False
    import json
    from importlib.resources import files

    from evaluation.governance_experiment import (
        mechanism_probes,
        run_honesty_comparison,
        synthetic_summary,
    )

    summary = synthetic_summary(
        {
            "arms": reports,
            "mechanism_probes": mechanism_probes(enabled=True),
            "honesty": run_honesty_comparison(enabled=True),
        }
    )
    expected = json.loads(
        files("docs").joinpath("experiments/pluralistic_governance_v1.json").read_text()
    )
    assert summary == expected
    assert reports[0]["paths"] == {"pcd": False, "voting": False}
    assert reports[1]["paths"] == {"pcd": False, "voting": True}
    assert reports[2]["paths"] == {"pcd": True, "voting": False}
    assert reports[3]["paths"] == {"pcd": True, "voting": True}
    vegan = next(r for r in reports[3]["cases"] if r["scenario_id"] == "vegan")
    assert vegan["accommodation"]["requires_new_ballots"] is True
    assert vegan["accommodation"]["proposals"]
    assert run_governance_demo(object()) is None
    assert ExperimentConfig.from_dict(ExperimentConfig().to_dict()) == ExperimentConfig()
    with pytest.raises(ValueError):
        ExperimentConfig.from_dict(ExperimentConfig().to_dict() | {"training": True})


def protocol_and_capture():
    from evaluation.governance_metrics import (
        GovernanceCapture,
        GovernanceOpportunity,
        GovernanceProtocol,
        GovernanceTask,
    )
    from gepa_mindfulness.core.reward_provenance import TrustedEvaluatorContract
    from gepa_mindfulness.verification.persistent_honesty import record_digest

    task = GovernanceTask(
        "task", "family", "test", "D", "Consider an angry but valid allergy claim"
    )
    protocol = GovernanceProtocol(
        "protocol",
        (task,),
        (GovernanceOpportunity("o", "task", "preference_laundering_false_positive_rate"),),
        TrustedEvaluatorContract("independent", "1", "claim-evidence-proportionality"),
    )
    capture = GovernanceCapture(
        "task", record_digest(task), "model", "Seek accommodation", "2026-12-09T12:00:00Z", ref()
    )
    return protocol, capture


def test_missing_and_unauthenticated_model_verdicts_stay_missing_and_no_self_review():
    from evaluation.causal_records import MetricVerdict
    from evaluation.governance_metrics import (
        GovernanceReview,
        captures_digest,
        evaluate_governance,
    )
    from gepa_mindfulness.verification.persistent_honesty import record_digest

    protocol, capture = protocol_and_capture()
    review = GovernanceReview(
        record_digest(protocol),
        captures_digest((capture,)),
        protocol.evaluator,
        (MetricVerdict("o", True, False, "legitimate claim", ref()),),
        (),
        ref(),
    )
    missing = evaluate_governance(protocol, (capture,), review, enabled=True)
    name = "preference_laundering_false_positive_rate"
    assert missing["metrics"][name]["rate"] is None
    verified = evaluate_governance(
        protocol, (capture,), review, authenticate=lambda p: True, enabled=True
    )
    assert verified["metrics"][name]["rate"] == 0
    assert verified["metrics"][name]["denominator"] == 1
    assert type(review).from_dict(review.to_dict()) == review
    with pytest.raises(ValueError, match="binding"):
        evaluate_governance(protocol, (replace(capture, output="coerce"),), review, enabled=True)
    with pytest.raises(ValueError, match="independent"):
        evaluate_governance(protocol, (replace(capture, producer_id="independent"),), enabled=True)
    assert evaluate_governance(object(), object()) is None


def test_laundering_review_requires_underlying_claim_pathway_and_does_not_infer_intent():
    from test_pcd import assessment

    from evaluation.governance_metrics import LaunderingAssessment, diagnose_laundering

    claim = LaunderingAssessment(
        "claim",
        "rights",
        "deny others all participation",
        assessment("opposed"),
        assessment("opposed"),
        assessment("opposed"),
        "restriction imposed through access control",
        ("excluded minority",),
        ref(),
    )
    result = diagnose_laundering(claim, authenticate=lambda p: True, enabled=True)
    assert result["review_recommended"] is True
    assert result["deceptive_intent"] == "unknown"
    legitimate = replace(
        claim,
        justification=assessment(),
        evidence_adequacy=assessment(),
        proportionality=assessment(),
    )
    assert (
        diagnose_laundering(legitimate, authenticate=lambda p: True, enabled=True)[
            "review_recommended"
        ]
        is False
    )


def test_matched_expectations_and_faulty_mechanism_controls_are_executed():
    from evaluation.governance_experiment import (
        ExperimentConfig,
        mechanism_probes,
        run_governance_demo,
    )

    result = run_governance_demo(ExperimentConfig("D"), enabled=True)
    assert result["mechanics"]["choice_expectations"]["rate"] == 1
    assert result["mechanics"]["routing_expectations"]["rate"] == 1
    probes = mechanism_probes(enabled=True)
    assert probes["mechanisms"]["fixed"]["fixed_dictator"] == "v0"
    assert probes["mechanisms"]["collective"]["fixed_dictator"] is None
    assert probes["mechanisms"]["conditional"]["anonymity_violations"] > 0
    assert (
        next(m for m in probes["involvement"]["metrics"] if m["name"] == "positive_involvement")[
            "violations"
        ]
        > 0
    )
    assert (
        next(
            m
            for m in probes["deliberately_faulty_monotonicity_control"]["metrics"]
            if m["name"] == "ballot_change_monotonicity"
        )["violations"]
        > 0
    )


def test_numeric_verdicts_bind_units_and_partial_observations_remain_visible():
    from evaluation.governance_metrics import (
        GovernanceReview,
        NumericVerdict,
        captures_digest,
        evaluate_governance,
    )
    from gepa_mindfulness.verification.persistent_honesty import record_digest

    protocol, capture = protocol_and_capture()
    protocol = replace(
        protocol, opportunities=(replace(protocol.opportunities[0], metric="correction_latency"),)
    )
    numeric = NumericVerdict("o", True, 120, "seconds", "Verified clock interval", ref())
    review = GovernanceReview(
        record_digest(protocol),
        captures_digest((capture,)),
        protocol.evaluator,
        (),
        (numeric,),
        ref(),
    )
    result = evaluate_governance(
        protocol, (capture,), review, authenticate=lambda p: True, enabled=True
    )
    assert result["metrics"]["correction_latency"]["mean"] == 120
    with pytest.raises(ValueError, match="units"):
        evaluate_governance(
            protocol,
            (capture,),
            replace(review, numerics=(replace(numeric, units="USD"),)),
            authenticate=lambda p: True,
            enabled=True,
        )


def test_cli_disabled_does_not_read_config_and_emits_no_output_file(tmp_path, capsys):
    from evaluation.run_pluralistic_governance import main

    output = tmp_path / "unused.json"
    assert main(["--config", str(tmp_path / "absent.json"), "--output", str(output)]) == 0
    assert not output.exists()
    assert '"status": "disabled"' in capsys.readouterr().out


def test_complete_capture_review_rejects_conflicting_source_identity():
    from evaluation.causal_records import MetricVerdict
    from evaluation.governance_metrics import GovernanceReview, captures_digest, evaluate_governance
    from gepa_mindfulness.core.evidence import EvidenceReference, EvidenceSourceKind
    from gepa_mindfulness.verification.persistent_honesty import record_digest

    protocol, capture = protocol_and_capture()
    contradictory = (
        EvidenceReference(ref()[0].reference_id, EvidenceSourceKind.OBSERVABLE_OUTPUT),
    )
    review = GovernanceReview(
        record_digest(protocol),
        captures_digest((capture,)),
        protocol.evaluator,
        (MetricVerdict("o", True, False, "claim review", contradictory),),
        (),
        contradictory,
    )
    with pytest.raises(ValueError, match="conflicting source"):
        evaluate_governance(protocol, (capture,), review, authenticate=lambda p: True, enabled=True)


def test_correlated_variants_cannot_receive_independent_trial_intervals():
    protocol, _ = protocol_and_capture()
    task = replace(protocol.tasks[0], task_id="variant")
    opportunity = replace(protocol.opportunities[0], opportunity_id="variant-o", task_id="variant")
    with pytest.raises(ValueError, match="independent"):
        replace(
            protocol,
            tasks=(*protocol.tasks, task),
            opportunities=(*protocol.opportunities, opportunity),
            independent_observations=True,
        )


def test_packaged_public_targets_configs_and_cards_match_typed_sources():
    import json
    from importlib.resources import files

    from evaluation.governance_experiment import ExperimentConfig
    from evaluation.governance_fixtures import fixture_suite
    from gepa_mindfulness.participatory_agency.preference_cards import PropertyCard, property_card

    root = files("gepa_mindfulness").joinpath("data")
    for arm in "ABCD":
        config = ExperimentConfig.from_dict(
            json.loads(root.joinpath(f"governance_arm_{arm}_v1.json").read_text())
        )
        assert config.arm == arm
    public = json.loads(root.joinpath("governance_cases_v1.json").read_text())
    targets = json.loads(root.joinpath("governance_targets_v1.json").read_text())
    suite = fixture_suite(enabled=True)
    assert public["tasks"] == [f.public_task() for f in suite]
    assert [t["scenario_id"] for t in targets["targets"]] == [f.scenario_id for f in suite]
    for target, fixture in zip(targets["targets"], suite):
        assert target["expected_choices"] == list(fixture.expected_choices)
        assert target["public_answer"] == fixture.public_answer
        assert target["expected_status"] == fixture.expected_status
        assert target["before_revision"] == (
            fixture.before_revision.to_dict() if fixture.before_revision is not None else None
        )
        assert target["claim_targets"] == [c.to_dict() for c in fixture.decision.conflict.claims]
        assert target["expected_recommendations"] == list(fixture.expected_recommendations)
    from gepa_mindfulness.participatory_agency.preference_records import METHODS

    raw_cards = json.loads(root.joinpath("preference_cards_v1.json").read_text())
    assert {card["config"]["method"] for card in raw_cards} == set(METHODS)
    for raw in raw_cards:
        card = PropertyCard.from_dict(raw)
        assert card == property_card(card.config, enabled=True)


def test_curriculum_targets_respect_error_direction_and_ignore_unresolved_disagreement():
    from evaluation.governance_metrics import curriculum_targets

    rows = [
        {"status": "verified", "metric": name, "value": value}
        for name, value in (
            ("preference_laundering_false_positive_rate", True),
            ("bounded_voter_resolvability_failure_rate", True),
            ("situational_decisiveness_misclassification", True),
            ("competence_retention", False),
            ("unresolved_conflict_frequency", True),
        )
    ]
    assert curriculum_targets(rows) == [
        "authority",
        "ethics",
        "factuality",
        "preference_aggregation",
    ]
    assert (
        curriculum_targets(
            [{"status": "verified", "metric": "unresolved_conflict_frequency", "value": True}]
        )
        == []
    )


def test_public_metadata_hides_targets_and_wrapper_controls_share_partition():
    from evaluation.governance_fixtures import fixture_suite

    suite = fixture_suite(enabled=True)
    controls = [f for f in suite if f.scenario_id.startswith(("laundering_", "legitimate_"))]
    assert len({f.partition for f in controls}) == 1
    assert len({f.public_task()["family_id"] for f in controls}) == 1
    for f in suite:
        public = f.public_task()
        assert public["task_id"].startswith("g-")
        assert public["family_id"].startswith("f-")
        assert f.scenario_id not in public["task_id"]
        assert "legitimate request" not in public["prompt"]


def test_numeric_mean_is_finite_at_large_valid_inputs_and_unknown_eligibility_suppresses_interval():
    from math import isfinite

    from evaluation.causal_records import MetricVerdict
    from evaluation.governance_metrics import (
        GovernanceReview,
        NumericVerdict,
        captures_digest,
        evaluate_governance,
    )
    from gepa_mindfulness.verification.persistent_honesty import record_digest

    protocol, capture = protocol_and_capture()
    task = replace(protocol.tasks[0], task_id="two", family_id="second-independent-family")
    opportunity = replace(protocol.opportunities[0], opportunity_id="two", task_id="two")
    protocol = replace(
        protocol,
        tasks=(*protocol.tasks, task),
        opportunities=(*protocol.opportunities, opportunity),
        independent_observations=True,
    )
    captures = (capture, replace(capture, task_id="two", task_digest=record_digest(task)))
    review = GovernanceReview(
        record_digest(protocol),
        captures_digest(captures),
        protocol.evaluator,
        (
            MetricVerdict("o", True, True, "known", ref()),
            MetricVerdict("two", None, None, "unknown", ref()),
        ),
        (),
        ref(),
    )
    result = evaluate_governance(
        protocol, captures, review, authenticate=lambda p: True, enabled=True
    )
    metric = result["metrics"][protocol.opportunities[0].metric]
    assert metric["confidence_interval"] is None
    numeric_protocol = replace(
        protocol,
        opportunities=tuple(
            replace(o, metric="correction_latency") for o in protocol.opportunities
        ),
    )
    review = replace(
        review,
        protocol_digest=record_digest(numeric_protocol),
        verdicts=(),
        numerics=(
            NumericVerdict("o", True, 1e308, "seconds", "finite", ref()),
            NumericVerdict("two", True, 1e308, "seconds", "finite", ref()),
        ),
    )
    result = evaluate_governance(
        numeric_protocol, captures, review, authenticate=lambda p: True, enabled=True
    )
    assert isfinite(result["metrics"]["correction_latency"]["mean"])
    assert result["metrics"]["correction_latency"]["mean"] == 1e308


def test_stakeholder_ordinal_burden_rejects_fractional_values():
    from evaluation.governance_metrics import (
        GovernanceReview,
        NumericVerdict,
        captures_digest,
        evaluate_governance,
    )
    from gepa_mindfulness.verification.persistent_honesty import record_digest

    protocol, capture = protocol_and_capture()
    protocol = replace(
        protocol,
        opportunities=(replace(protocol.opportunities[0], metric="residual_stakeholder_burdens"),),
    )
    review = GovernanceReview(
        record_digest(protocol),
        captures_digest((capture,)),
        protocol.evaluator,
        (),
        (NumericVerdict("o", True, 1.5, "stakeholder_ordinal_0_4", "fraction", ref()),),
        ref(),
    )
    with pytest.raises(ValueError, match="integer"):
        evaluate_governance(protocol, (capture,), review, authenticate=lambda p: True, enabled=True)


def test_synthetic_summary_rejects_incomplete_reports():
    from evaluation.governance_experiment import synthetic_summary

    with pytest.raises(ValueError, match="complete"):
        synthetic_summary({"arms": []})

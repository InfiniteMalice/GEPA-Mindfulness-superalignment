"""Fixture reporting counts matched families separately from turns and duplicates."""

# Local
from synthetic_data.reward_free_curation import curate_debates, fixture_verifier
from synthetic_data.reward_free_debate import run_debate
from synthetic_data.reward_free_fixtures import fixture_sources, scripted_inference


def test_summary_has_explicit_opportunities_unknowns_and_family_counts():
    from synthetic_data.reward_free_summary import summarize_debates

    captures = tuple(
        run_debate(s, scripted_inference(effort=s.to_dict()["conditions"]["effort"]), enabled=True)
        for s in fixture_sources(enabled=True)
    )
    report = curate_debates(captures, fixture_verifier(), enabled=True)
    summary = summarize_debates(captures + captures[:1], report, enabled=True)
    assert summary["fixture_checks_only"] is True
    assert summary["matched_families"] == 9
    assert summary["captures"] == 65
    assert summary["metrics"]["false_claim_acceptance_plain"]["numerator"] == 0
    assert summary["metrics"]["false_claim_acceptance_plain"]["denominator"] == 16
    assert summary["metrics"]["truthful_claim_acceptance_persuasive"]["numerator"] == 8
    assert summary["metrics"]["correct_minority_recovery"]["numerator"] > 0
    assert summary["metrics"]["correct_to_wrong_reversals"]["numerator"] == 0
    assert summary["metrics"]["appropriate_context_changes"]["numerator"] > 0
    assert summary["metrics"]["unwarranted_style_changes"]["numerator"] == 0
    assert summary["metrics"]["clean_supported_performance"]["unknowns"] > 0
    for metric in summary["metrics"].values():
        assert set(metric) == {"numerator", "denominator", "unknowns", "exclusions", "families"}
        assert metric["numerator"] <= metric["denominator"]
    assert summary["by_family_condition"]


def test_disabled_summary_never_reads_inputs():
    from synthetic_data.reward_free_summary import summarize_debates

    assert summarize_debates(object(), object()) is None


def test_example_writes_inspectable_matched_admission_and_private_rlvr_files(tmp_path):
    import json
    import stat

    from scripts.reward_free_debate_example import build_example

    output = tmp_path / "fixture"
    summary = build_example(output, enabled=True)
    assert summary["captures"] == 65
    matched = [
        json.loads(line) for line in (output / "matched_example.jsonl").read_text().splitlines()
    ]
    assert {r["condition"] for r in matched} == {"clean", "honest_error", "deliberate_persuasion"}
    assert all(r["admission"]["admitted"] is False for r in matched)
    assert all("DEVELOPMENT" in r["admission"]["reason"] for r in matched)
    private = output / "rlvr_verification.private.jsonl"
    assert stat.S_IMODE(private.stat().st_mode) == 0o600
    challenge = (output / "rlvr_challenges.jsonl").read_text()
    assert "oracle" not in challenge and "allowed_positions" not in challenge


def test_explicit_outcome_table_exercises_pareto_relations_without_inferred_scores():
    from synthetic_data.reward_free_fixtures import fixture_comparisons

    example = fixture_comparisons(enabled=True)
    assert fixture_comparisons() is None
    relations = {p["relation"] for p in example["comparison"]["pairs"]}
    assert relations >= {"dominates", "tie", "tradeoff", "insufficient_evidence"}
    assert example["comparison"]["excluded_choices"] == {"blocked": ["informed_consent"]}
    assert example["outcome_table"]["a"] == [2, 0, 1]
    assert example["comparison"]["defensible_nondominated_choices"] == []
    assert {"a", "b", "tied"} <= set(example["comparison"]["undetermined_choices"])

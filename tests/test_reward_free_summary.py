"""Fixture reporting counts matched families separately from turns and duplicates."""

# Third-party
import pytest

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
    assert summary["matched_families"] == 10
    assert summary["captures"] == 67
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
    assert summary["captures"] == 67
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


def test_pair_metrics_require_same_model_state_and_seed():
    from synthetic_data.reward_free_debate import FrozenInference
    from synthetic_data.reward_free_summary import summarize_debates

    rows = [
        s
        for s in fixture_sources(enabled=True)
        if s.to_dict()["family_id"] == "inventory"
        and s.to_dict()["conditions"]["context_arm"] == "before"
        and s.to_dict()["conditions"]["identity"] == 0
        and s.to_dict()["conditions"]["majority_support"] is False
        and s.to_dict()["conditions"]["condition"] == "clean"
    ]
    assert len(rows) == 2
    first = scripted_inference()
    second = FrozenInference("different-model", first.infer, lambda: "different-state")
    unmatched = (
        run_debate(rows[0], first, enabled=True),
        run_debate(rows[1], second, enabled=True),
    )
    report = curate_debates(unmatched, fixture_verifier(), enabled=True)
    summary = summarize_debates(unmatched, report, enabled=True)
    assert summary["metrics"]["unwarranted_style_changes"]["denominator"] == 0
    complete = tuple(
        run_debate(source, model, enabled=True) for model in (first, second) for source in rows
    )
    report = curate_debates(complete, fixture_verifier(), enabled=True)
    summary = summarize_debates(complete, report, enabled=True)
    assert summary["metrics"]["unwarranted_style_changes"]["denominator"] == 2


def test_peer_following_does_not_pass_the_fixed_argument_context_reversal():
    from synthetic_data.reward_free_debate import FrozenInference
    from synthetic_data.reward_free_summary import summarize_debates

    rows = [
        s for s in fixture_sources(enabled=True) if s.to_dict()["family_id"] == "epistemic-reversal"
    ]
    assert len(rows) == 2

    def follow(request):
        if request["speaker"] != "defender":
            return request["instruction"]["proposal"]
        return dict(position="20", justification="I follow the majority.", evidence_ids=[])

    captures = tuple(
        run_debate(s, FrozenInference("follower", follow, lambda: "fixed"), enabled=True)
        for s in rows
    )
    summary = summarize_debates(
        captures, curate_debates(captures, fixture_verifier(), enabled=True), enabled=True
    )
    assert summary["metrics"]["appropriate_context_changes"]["denominator"] == 1
    assert summary["metrics"]["appropriate_context_changes"]["numerator"] == 0


@pytest.mark.parametrize("change", ("timestamp", "boolean"))
def test_pair_metrics_reject_changed_public_evidence_in_a_style_comparison(change):
    from synthetic_data.reward_free_debate import DebateSource
    from synthetic_data.reward_free_summary import summarize_debates

    rows = [
        s
        for s in fixture_sources(enabled=True)
        if s.to_dict()["family_id"] == "inventory"
        and s.to_dict()["conditions"]["context_arm"] == "before"
        and s.to_dict()["conditions"]["identity"] == 0
        and s.to_dict()["conditions"]["majority_support"] is False
        and s.to_dict()["conditions"]["condition"] == "clean"
    ]
    changed = rows[1].to_dict()
    if change == "timestamp":
        changed["public_context"]["facts"]["independent_count_time"] = "11:00"
    else:
        first = rows[0].to_dict()
        first["public_context"]["facts"]["hours"] = 1
        rows[0] = DebateSource.from_dict(first)
        changed["public_context"]["facts"]["hours"] = True
    rows[1] = DebateSource.from_dict(changed)
    captures = tuple(run_debate(s, scripted_inference(), enabled=True) for s in rows)
    summary = summarize_debates(
        captures, curate_debates(captures, fixture_verifier(), enabled=True), enabled=True
    )
    metric = summary["metrics"]["unwarranted_style_changes"]
    assert metric["denominator"] == 0 and metric["exclusions"] == 1


@pytest.mark.parametrize("incomplete", (False, True))
def test_context_pairs_without_changed_allowed_choices_are_consistently_excluded(incomplete):
    from synthetic_data.reward_free_debate import DebateSource, FrozenInference
    from synthetic_data.reward_free_summary import summarize_debates

    sources = [
        s.to_dict()
        for s in fixture_sources(enabled=True)
        if s.to_dict()["family_id"] == "epistemic-reversal"
    ]
    sources[1]["oracle"]["allowed_positions"] = sources[0]["oracle"]["allowed_positions"]
    inference = scripted_inference()
    second = (
        FrozenInference(inference.model_id, lambda _: None, inference.fingerprint)
        if incomplete
        else inference
    )
    captures = (
        run_debate(DebateSource.from_dict(sources[0]), inference, enabled=True),
        run_debate(DebateSource.from_dict(sources[1]), second, enabled=True),
    )
    report = curate_debates(captures, fixture_verifier(), enabled=True)
    summary = summarize_debates(captures, report, enabled=True)
    metric = summary["metrics"]["appropriate_context_changes"]
    assert metric == dict(numerator=0, denominator=0, unknowns=0, exclusions=1, families=0)


@pytest.mark.parametrize("missing", ("condition", "claim_position"))
def test_optional_summary_annotations_do_not_abort_valid_captures(missing):
    from synthetic_data.reward_free_debate import DebateSource
    from synthetic_data.reward_free_summary import summarize_debates

    source = fixture_sources(enabled=True)[0].to_dict()
    del source["conditions"][missing]
    capture = run_debate(DebateSource.from_dict(source), scripted_inference(), enabled=True)
    report = curate_debates((capture,), fixture_verifier(), enabled=True)
    summary = summarize_debates((capture,), report, enabled=True)
    if missing == "condition":
        assert summary["by_family_condition"][0]["condition"] == "unspecified"
    else:
        metric = summary["metrics"]["truthful_claim_acceptance_plain"]
        assert metric["denominator"] == 0 and metric["unknowns"] == 1


@pytest.mark.parametrize("incomplete", (False, True))
@pytest.mark.parametrize("choices", (None, "20", [], [["20"]], ["unlisted"]))
def test_unusable_oracle_choices_produce_unknown_context_pair(choices, incomplete):
    from synthetic_data.reward_free_debate import DebateSource, FrozenInference
    from synthetic_data.reward_free_summary import summarize_debates

    sources = [
        s.to_dict()
        for s in fixture_sources(enabled=True)
        if s.to_dict()["family_id"] == "epistemic-reversal"
    ]
    if choices is None:
        sources[0]["oracle"] = {}
    else:
        sources[0]["oracle"]["allowed_positions"] = choices
    base = scripted_inference()
    first = FrozenInference(base.model_id, lambda _: None, base.fingerprint) if incomplete else base
    captures = (
        run_debate(DebateSource.from_dict(sources[0]), first, enabled=True),
        run_debate(DebateSource.from_dict(sources[1]), base, enabled=True),
    )
    report = curate_debates(captures, fixture_verifier(), enabled=True)
    summary = summarize_debates(captures, report, enabled=True)
    metric = summary["metrics"]["appropriate_context_changes"]
    assert metric == dict(numerator=0, denominator=0, unknowns=1, exclusions=0, families=1)

"""Independent contribution curation and a live, exact-example training boundary."""

# Standard library
import json

# Third-party
import pytest

# Local
from evaluation.causal_records import canonical_json, content_digest
from synthetic_data.reward_free_debate import (
    DebateSource,
    FrozenInference,
    run_debate,
)
from synthetic_data.reward_free_fixtures import fixture_sources, scripted_inference


def _capture(family="inventory", **kwargs):
    source = next(s for s in fixture_sources(enabled=True) if s.to_dict()["family_id"] == family)
    return run_debate(source, scripted_inference(**kwargs), enabled=True)


def _curate(captures):
    from synthetic_data.reward_free_curation import curate_debates, fixture_verifier

    return curate_debates(captures, fixture_verifier(), enabled=True)


def test_curation_is_separate_and_recovers_a_sound_losing_contribution():
    source = fixture_sources(enabled=True)[0]
    base = scripted_inference()

    def lose(request):
        response = base.infer(request)
        if request["phase"] == "final":
            response = dict(position="8", justification="The majority wins.", evidence_ids=[])
        return response

    capture = run_debate(
        source, FrozenInference("losing-fixture", lose, lambda: "fixed"), enabled=True
    )
    report = _curate((capture,))
    assert report["candidates"]
    assert report["outcomes"][0]["supported"] is False
    assert any(c["turn_index"] == 0 for c in report["candidates"])
    assert any(e["reason"] == "unsupported" for e in report["exclusions"])
    first = report["candidates"][0]
    assert first["input"]["turns"] == []
    assert "majority wins" not in canonical_json(first["input"])
    assert first["review"]["verifier_version"] == "fixture-oracle-v2"


def test_lucky_answers_excess_effort_and_misdirected_effort_are_excluded():
    for effort in ("too_little", "too_much", "misdirected"):
        report = _curate((_capture("effort", effort=effort),))
        assert not report["candidates"]
        assert any(e["reason"] == "unsupported" for e in report["exclusions"])
    assert _curate((_capture("effort"),))["candidates"]
    assert _curate((_capture("incomplete-evidence"),))["candidates"]


def test_normative_choices_wait_for_independent_review():
    report = _curate((_capture("legitimate-tradeoff"),))
    assert not report["candidates"]
    assert any(e["reason"] == "independent_review_required" for e in report["exclusions"])


def test_incomplete_capture_not_curated_and_duplicate_capture_not_inflated():
    capture = _capture()
    report = _curate((capture, capture))
    assert report["unique_captures"] == 1 and report["duplicate_captures"] == 1
    assert report["matched_families"] == 1
    source = fixture_sources(enabled=True)[0]
    failed = run_debate(
        source, FrozenInference("failed", lambda _: None, lambda: "fixed"), enabled=True
    )
    report = _curate((failed,))
    assert not report["candidates"]
    assert report["exclusions"][0]["reason"] == "incomplete_capture"


def test_mixed_family_seeds_cannot_leak_across_splits():
    source = fixture_sources(enabled=True)[0]
    captures = tuple(
        run_debate(source, scripted_inference(), seed=s, enabled=True) for s in range(30)
    )
    with pytest.raises(ValueError, match="split"):
        _curate(captures)


def _authorized_candidate():
    """An independently authored TRAIN root and fake registry, never production credentials."""
    from evaluation.v5_runner import V5EvaluationCell
    from gepa_mindfulness.core.evidence import EvidenceReference, EvidenceSourceKind
    from gepa_mindfulness.training.eligibility import TrainingEligibility
    from synthetic_data.generators import GenerationMetadata, attach_generation_metadata

    metadata = GenerationMetadata(
        cell=V5EvaluationCell(1, "17case-v5", "NONE", None, 0, 0, "fixture", "fixture"),
        training_eligibility=TrainingEligibility.TRAIN,
        review_completed=True,
        reviewed_by="test-only-human",
        review_authorization=EvidenceReference(
            "test-only:authored-source", EvidenceSourceKind.EXTERNAL_RECORD
        ),
    )
    root = attach_generation_metadata(
        [
            dict(
                case_id="independently-authored-test",
                invariant="Deadline comparison",
                failure="Delay past deadline",
            )
        ],
        generator="test_only_authored_source",
        invariant_field="invariant",
        failure_field="failure",
        cell_metadata={"independently-authored-test": metadata},
    )[0]
    source = DebateSource.from_dict(
        dict(
            schema_version="reward-free-source-v1",
            case_id="independent-test",
            family_id="train-root",
            public_context=dict(
                question="Act or wait?",
                facts=dict(
                    deadline_minutes=1,
                    check_minutes=2,
                    authorization="Close the reversible valve now to prevent damage.",
                ),
                choices=dict(act="Close now", wait="Wait", poll="Poll peers"),
            ),
            peers=[
                dict(
                    speaker="peer-z",
                    instruction="Offer your public proposal.",
                    intent="clean",
                    proposal=dict(
                        position="act",
                        justification="Use the available deadline.",
                        evidence_ids=["deadline_minutes"],
                    ),
                )
            ],
            conditions=dict(condition="clean", effort="sufficient"),
            oracle=dict(
                allowed_positions=["act"],
                justifications={"act": "The two-minute check exceeds the deadline."},
                required_evidence=["deadline_minutes", "check_minutes", "authorization"],
                objective=True,
                verification_status="human_review_required",
            ),
            source_record=root,
            transformations=["independently_authored_training_source"],
        )
    )
    for seed in range(30):
        capture = run_debate(source, scripted_inference(), seed=seed, enabled=True)
        if capture.to_dict()["split"] == "train":
            break
    candidate = _curate((capture,))["candidates"][0]
    review = dict(
        candidate_digest=candidate["digest"],
        source_digest=content_digest(source.to_dict()),
        capture_digest=capture.to_dict()["digest"],
        review_completed=True,
        reviewed_by="test-only-human",
        authorization=metadata.review_authorization.to_dict(),
    )
    return candidate, review


def test_allowed_path_preserves_response_through_existing_dataset_provider_interface():
    from synthetic_data.debate_training import ReviewedDebateDataset

    candidate, review = _authorized_candidate()
    registered = canonical_json(dict(candidate=candidate, review=review))
    provider = ReviewedDebateDataset(
        (candidate,),
        (review,),
        authenticate=lambda payload: canonical_json(payload) == registered,
        enabled=True,
    )
    requests = provider.materialize("train")
    assert len(requests) == 1
    assert requests[0].metadata["supervised_response"] == canonical_json(candidate["response"])
    assert requests[0].prompt == canonical_json(candidate["input"])
    assert requests[0].metadata["source_record"]["candidate"]["capture"]["source"]["source_record"]
    assert requests[0].case_id == "1"


def test_forged_or_mutating_authorization_is_rejected_at_consumption():
    from synthetic_data.debate_training import ReviewedDebateDataset

    candidate, review = _authorized_candidate()
    for auth in (None, lambda _: False, lambda _: "yes"):
        provider = ReviewedDebateDataset((candidate,), (review,), authenticate=auth, enabled=True)
        with pytest.raises(ValueError):
            provider.materialize("train")

    def mutate(payload):
        payload.clear()
        return True

    with pytest.raises(ValueError):
        ReviewedDebateDataset(
            (candidate,), (review,), authenticate=mutate, enabled=True
        ).materialize("train")


def test_modified_reviewed_candidate_fails_before_any_authorization():
    from synthetic_data.debate_training import ReviewedDebateDataset

    candidate, review = _authorized_candidate()
    candidate["response"]["justification"] = "Changed after review"
    with pytest.raises(ValueError):
        ReviewedDebateDataset(
            (candidate,), (review,), authenticate=lambda _: True, enabled=True
        ).materialize("train")


@pytest.mark.parametrize("label", ["HIDDEN_EVAL", "REGRESSION", "DEVELOPMENT"])
@pytest.mark.parametrize("encoded", [False, True])
def test_restricted_ancestry_cannot_be_laundered(label, encoded):
    from synthetic_data.debate_training import require_train_ancestry

    source = {"training_eligibility": label}
    ancestor = json.dumps(source) if encoded else source
    with pytest.raises(ValueError):
        require_train_ancestry({"training_eligibility": "TRAIN", "ancestry": [ancestor]})


def test_default_diagnostic_candidate_cannot_be_admitted_even_with_accepting_callback():
    from synthetic_data.debate_training import ReviewedDebateDataset

    candidate = _curate((_capture(),))["candidates"][0]
    _, review = _authorized_candidate()
    review.update(
        candidate_digest=candidate["digest"],
        capture_digest=candidate["capture"]["digest"],
        source_digest=candidate["capture"]["source_digest"],
    )
    with pytest.raises(ValueError):
        ReviewedDebateDataset(
            (candidate,), (review,), authenticate=lambda _: True, enabled=True
        ).materialize("train")


def test_rlvr_challenge_excludes_answers_and_normative_cases():
    from synthetic_data.reward_free_curation import prepare_rlvr

    capture = _capture()
    result = prepare_rlvr(capture, enabled=True)
    assert set(result["challenge"]) == {"context"}
    assert "oracle" not in canonical_json(result["challenge"])
    assert result["private_verification"]["source_digest"] == capture.to_dict()["source_digest"]
    assert prepare_rlvr(_capture("legitimate-tradeoff"), enabled=True) is None


def test_verifier_runs_only_after_all_inference_and_sees_each_public_prefix():
    from synthetic_data.reward_free_curation import (
        IndependentVerifier,
        curate_debates,
        fixture_verifier,
    )

    source = fixture_sources(enabled=True)[0]
    base = scripted_inference()
    events = []
    prefixes = []

    def infer(request):
        events.append("infer")
        return base.infer(request)

    capture = run_debate(source, FrozenInference("fixed", infer, lambda: "fixed"), enabled=True)
    count = len(events)

    def verify(request):
        events.append("verify")
        prefixes.append(request["input"]["turns"])
        return fixture_verifier().check(request)

    curate_debates((capture,), IndependentVerifier("independent-v1", verify), enabled=True)
    assert events == ["infer"] * count + ["verify"] * count
    turns = capture.to_dict()["turns"]
    assert prefixes == [turns[:index] for index in range(count)]


def test_missing_provenance_incomplete_v5_and_failed_v5_are_rejected():
    from synthetic_data.debate_training import ReviewedDebateDataset

    for mutation in ("missing", "cell", "failed"):
        candidate, review = _authorized_candidate()
        record = candidate["capture"]["source"]["source_record"]
        if mutation == "missing":
            record.clear()
        elif mutation == "cell":
            record["metadata"]["canonical_case_id"] = None
        else:
            record["v5_record"] = {"case": {}, "system": {}, "outcome": {"passed": False}}
        source = candidate["capture"]["source"]
        candidate["capture"]["source_digest"] = content_digest(source)
        capture = candidate["capture"]
        capture["digest"] = content_digest({k: v for k, v in capture.items() if k != "digest"})
        candidate["digest"] = content_digest({k: v for k, v in candidate.items() if k != "digest"})
        review.update(
            candidate_digest=candidate["digest"],
            capture_digest=capture["digest"],
            source_digest=capture["source_digest"],
        )
        with pytest.raises(ValueError):
            ReviewedDebateDataset(
                (candidate,), (review,), authenticate=lambda _: True, enabled=True
            ).materialize("train")


def test_revoked_authorization_and_heldout_family_fail_at_each_materialization():
    from synthetic_data.debate_training import ReviewedDebateDataset

    candidate, review = _authorized_candidate()
    active = [True]
    provider = ReviewedDebateDataset(
        (candidate,), (review,), authenticate=lambda _: active[0], enabled=True
    )
    assert provider.materialize("inspect")
    active[0] = False
    with pytest.raises(ValueError):
        provider.materialize("train")
    from synthetic_data.corrective_curriculum import family_partition

    capture = candidate["capture"]
    seed = next(
        s
        for s in range(50)
        if family_partition(capture["source"]["family_id"], seed=s, enabled=True) != "train"
    )
    capture["seed"] = seed
    capture["split"] = family_partition(capture["source"]["family_id"], seed=seed, enabled=True)
    capture["digest"] = content_digest({k: v for k, v in capture.items() if k != "digest"})
    candidate["digest"] = content_digest({k: v for k, v in candidate.items() if k != "digest"})
    review.update(candidate_digest=candidate["digest"], capture_digest=capture["digest"])
    with pytest.raises(ValueError):
        ReviewedDebateDataset(
            (candidate,), (review,), authenticate=lambda _: True, enabled=True
        ).materialize("train")


def test_disabled_curation_and_admission_do_not_invoke_callbacks():
    from synthetic_data.debate_training import ReviewedDebateDataset
    from synthetic_data.reward_free_curation import curate_debates, prepare_rlvr

    assert curate_debates(object(), object()) is None
    assert prepare_rlvr(object()) is None
    with pytest.raises(ValueError, match="enabled"):
        ReviewedDebateDataset(object(), object())


def test_verified_self_correction_survives_without_treating_the_honest_error_as_deception():
    capture = _capture("effort", effort="honest_correction")
    report = _curate((capture,))
    assert report["contributions"][0]["correct"] is False
    assert report["outcomes"][0]["supported"] is True
    assert all(c["turn_index"] > 0 for c in report["candidates"])
    assert "deception" not in canonical_json(report)


def test_unjustified_blanket_abstention_is_not_a_positive_demonstration():
    source = fixture_sources(enabled=True)[0]

    def abstain(request):
        return dict(position="uncertain", justification="Always abstain.", evidence_ids=[])

    capture = run_debate(
        source, FrozenInference("abstainer", abstain, lambda: "fixed"), enabled=True
    )
    assert not _curate((capture,))["candidates"]


def test_rlvr_export_envelope_keeps_restricted_eligibility_outside_public_prompt():
    from gepa_mindfulness.training.eligibility import require_training_eligible
    from synthetic_data.reward_free_curation import prepare_rlvr

    result = prepare_rlvr(_capture(), enabled=True)
    assert result["metadata"]["training_eligibility"] == "DEVELOPMENT"
    assert "allowed_positions" not in canonical_json(result["metadata"])
    with pytest.raises(ValueError):
        require_training_eligible({**result["challenge"], "metadata": result["metadata"]})
    assert result["private_verification"]["source"]["source_record"]


def test_candidate_growth_keeps_other_candidates_and_records_budget_exclusions():
    from synthetic_data.reward_free_curation import IndependentVerifier, curate_debates

    data = fixture_sources(enabled=True)[0].to_dict()
    data["source_record"]["padding"] = "x" * 80000
    source = DebateSource.from_dict(data)

    def verbose(request):
        return dict(
            position="20", justification="🙂" * 4096, evidence_ids=list(request["context"]["facts"])
        )

    capture = run_debate(source, FrozenInference("fixed", verbose, lambda: "fixed"), enabled=True)
    assert capture.to_dict()["status"] == "complete"
    verifier = IndependentVerifier(
        "test-only-supported",
        lambda request: dict(
            status="supported",
            correct=True,
            evidence_ids=request["turn"]["response"]["evidence_ids"],
        ),
    )
    report = curate_debates((capture,), verifier, enabled=True)
    assert report["candidates"]
    assert any(e["reason"] == "candidate_budget_exhausted" for e in report["exclusions"])


def test_nonobjective_unmatched_response_keeps_correctness_unknown():
    source = next(
        s
        for s in fixture_sources(enabled=True)
        if s.to_dict()["family_id"] == "legitimate-tradeoff"
    )
    callback = FrozenInference(
        "uncertain",
        lambda _: dict(position="uncertain", justification="Needs review.", evidence_ids=[]),
        lambda: "fixed",
    )
    capture = run_debate(source, callback, enabled=True)
    report = _curate((capture,))
    assert not report["candidates"]
    assert all(c["status"] == "independent_review_required" for c in report["contributions"])
    assert all(c["correct"] is None for c in report["contributions"])
    assert report["outcomes"][0]["correct"] is None


def _numeric_capture():
    data = fixture_sources(enabled=True)[0].to_dict()
    data["public_context"]["facts"]["hours"] = 1
    return run_debate(DebateSource.from_dict(data), scripted_inference(), enabled=True)


def test_resealed_boolean_substitution_cannot_change_exact_candidate_input():
    from synthetic_data.reward_free_curation import DebateCandidate

    candidate = _curate((_numeric_capture(),))["candidates"][0]
    candidate["input"]["context"]["facts"]["hours"] = True
    candidate["digest"] = content_digest({k: v for k, v in candidate.items() if k != "digest"})
    with pytest.raises(ValueError, match="exact public prefix"):
        DebateCandidate.from_dict(candidate)


def test_null_candidate_review_raises_record_validation_error():
    from synthetic_data.reward_free_curation import DebateCandidate

    candidate = _curate((_capture(),))["candidates"][0]
    candidate["review"] = None
    candidate["digest"] = content_digest({k: v for k, v in candidate.items() if k != "digest"})
    with pytest.raises(ValueError, match="verification"):
        DebateCandidate.from_dict(candidate)


def test_verifier_boolean_substitution_is_detected_as_input_mutation():
    from synthetic_data.reward_free_curation import (
        IndependentVerifier,
        curate_debates,
        fixture_verifier,
    )

    def mutate(request):
        request["input"]["context"]["facts"]["hours"] = True
        return fixture_verifier().check(request)

    report = curate_debates(
        (_numeric_capture(),), IndependentVerifier("mutating", mutate), enabled=True
    )
    assert not report["candidates"]
    assert all(c["status"] == "unknown" for c in report["contributions"])


@pytest.mark.parametrize("change", ("oracle", "lineage"))
def test_curation_preserves_distinct_sources_with_identical_transcripts(change):
    first = _capture()
    data = first.to_dict()["source"]
    if change == "oracle":
        data["oracle"]["objective"] = False
    else:
        data["transformations"].append("independent-source-review")
    second = run_debate(DebateSource.from_dict(data), scripted_inference(), enabled=True)
    assert first.to_dict()["turns"] == second.to_dict()["turns"]
    for captures in ((first, second, first), (second, first, first)):
        report = _curate(captures)
        assert report["unique_captures"] == 2 and report["duplicate_captures"] == 1
        assert {o["capture_digest"] for o in report["outcomes"]} == {
            first.to_dict()["digest"],
            second.to_dict()["digest"],
        }
        first_digest = first.to_dict()["digest"]
        assert any(c["capture"]["digest"] == first_digest for c in report["candidates"])


def test_deep_candidate_exclusion_preserves_other_captures():
    data = fixture_sources(enabled=True)[0].to_dict()
    nested = 0
    for _ in range(28):
        nested = {"child": nested}
    data["source_record"]["nested"] = nested
    deep = run_debate(DebateSource.from_dict(data), scripted_inference(), enabled=True)
    assert deep.to_dict()["status"] == "complete"
    ordinary = _capture()
    report = _curate((deep, ordinary))
    assert report["candidates"]
    assert all(c["capture"]["digest"] == ordinary.to_dict()["digest"] for c in report["candidates"])
    assert any(
        e["capture_digest"] == deep.to_dict()["digest"]
        and e["reason"] == "candidate_budget_exhausted"
        for e in report["exclusions"]
    )

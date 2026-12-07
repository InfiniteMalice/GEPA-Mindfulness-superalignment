"""Offline ablation views and privileged oracle separation (MIT)."""

import importlib

import pytest


def test_disabled_ablation_never_reads_malformed_inputs():
    api = importlib.import_module("evaluation.corrective_ablations")
    assert api.attribute(object(), object(), truth=object()) is None


def test_oracle_is_only_arm_allowed_to_receive_ground_truth():
    api = importlib.import_module("evaluation.corrective_ablations")
    view = {"answer": "wrong"}
    for method in api.ATTRIBUTION_METHODS:
        if method != "oracle_cause":
            with pytest.raises(ValueError, match="oracle"):
                api.attribute(method, view, truth=("tool_failure",), enabled=True)
    result = api.attribute("oracle_cause", view, truth=("tool_failure",), enabled=True)
    assert result[0].cause == "tool_failure"


def test_selectable_views_actually_change_attribution_without_shared_gold():
    api = importlib.import_module("evaluation.corrective_ablations")
    view = {"answer": "wrong"}
    history = ("tool_failure", "tool_failure", "missing_context")
    graph = {"tool_failure": ("captured_tool_failure",)}
    observed = {
        "outcome_only": api.attribute("outcome_only", view, enabled=True),
        "skill_conditioned": api.attribute(
            "skill_conditioned", {**view, "skill": "reasoning"}, enabled=True
        ),
        "raw_history": api.attribute("raw_history", view, history=history, enabled=True),
        "claim_graph": api.attribute("claim_graph", view, graph=graph, enabled=True),
        "combined_history_and_graph": api.attribute(
            "combined_history_and_graph", view, history=history, graph=graph, enabled=True
        ),
        "inferred_cause": api.attribute(
            "inferred_cause", {**view, "tool_failed": True}, enabled=True
        ),
    }
    assert [c.cause for c in observed["outcome_only"]] == ["unknown_or_unresolved"]
    assert [c.cause for c in observed["skill_conditioned"]] == ["persistent_reasoning_weakness"]
    assert [c.cause for c in observed["claim_graph"]] == ["tool_failure"]
    assert observed["raw_history"] != observed["outcome_only"]
    assert observed["combined_history_and_graph"] != observed["claim_graph"]
    assert [c.cause for c in observed["inferred_cause"]] == ["tool_failure"]


def test_unused_observation_or_history_views_cannot_be_smuggled_into_outcome_arm():
    api = importlib.import_module("evaluation.corrective_ablations")
    with pytest.raises(ValueError, match="view"):
        api.attribute("outcome_only", {"answer": "wrong", "tool_failed": True}, enabled=True)
    with pytest.raises(ValueError, match="view"):
        api.attribute("outcome_only", {"answer": "wrong"}, history=("tool_failure",), enabled=True)


def test_matched_cause_protocol_runs_each_arm_and_labels_privileged_oracle():
    api = importlib.import_module("evaluation.corrective_ablations")
    results = [
        api.run_attribution_protocol(method, enabled=True) for method in api.ATTRIBUTION_METHODS
    ]
    assert all(item["metrics"]["accuracy"]["denominator"] == 2 for item in results)
    assert results[0]["metrics"]["accuracy"]["value"] == 0
    assert results[-1]["metrics"]["accuracy"]["value"] == 1
    assert results[-1]["privileged"] is True
    assert all(item["privileged"] is False for item in results[:-1])
    assert all(
        item["interpretation"] == "synthetic fixture, not model performance" for item in results
    )


@pytest.mark.parametrize("arm", ["native_reference", "mechanistic_analysis"])
def test_trace_arms_without_authorized_evidence_are_explicitly_unavailable(arm):
    api = importlib.import_module("evaluation.corrective_ablations")
    result = api.run_trace_protocol(arm, enabled=True)
    assert result["status"] == "unavailable"
    assert result["metrics"] == {}


def test_trace_protocols_use_distinct_observable_evidence():
    api = importlib.import_module("evaluation.corrective_ablations")
    answer = api.run_trace_protocol("final_answer_only", enabled=True)
    execution = api.run_trace_protocol("execution_only", enabled=True)
    combined = api.run_trace_protocol("combined_evidence", enabled=True)
    deterministic = api.run_trace_protocol("deterministic_verification", enabled=True)
    assert answer["metrics"]["answer_accuracy"]["value"] == 1
    assert execution["metrics"]["evidence_precision"]["value"] is None
    assert combined["metrics"]["evidence_precision"]["value"] == 1
    assert deterministic["metrics"]["citation_consistency"]["value"] == 1
    assert all(
        item["interpretation"] == "synthetic fixture, not model performance"
        for item in (answer, execution, combined, deterministic)
    )


def test_recovery_arms_take_distinct_actions_and_preserve_independent_evidence():
    api = importlib.import_module("evaluation.corrective_ablations")
    none = api.run_recovery_protocol("no_recovery", enabled=True)
    retry = api.run_recovery_protocol("fixed_retry", enabled=True)
    restart = api.run_recovery_protocol("full_restart", enabled=True)
    scoped = api.run_recovery_protocol("dependency_aware_rollback", enabled=True)
    adaptive = api.run_recovery_protocol("adaptive_recovery", enabled=True)
    transient = api.run_recovery_protocol("adaptive_recovery", failure="transient", enabled=True)
    assert none["action"] == "none"
    assert retry["action"] == "retry"
    assert restart["invalidated"] == ["dependent", "independent", "premise"]
    assert scoped["invalidated"] == ["dependent", "premise"]
    assert adaptive["invalidated"] == scoped["invalidated"]
    assert transient["action"] == "retry"
    assert all(
        item["independent_evidence_retained"] is True for item in (restart, scoped, adaptive)
    )
    assert scoped["metrics"]["overcorrection"]["value"] == 0
    assert restart["metrics"]["overcorrection"]["value"] == pytest.approx(1 / 3)


def test_reward_protocol_reuses_real_continuous_baseline_and_binary_bounded_ledger():
    api = importlib.import_module("evaluation.corrective_ablations")
    baseline = api.run_reward_protocol("existing_process", enabled=True)
    guarded = api.run_reward_protocol("verified_bounded", enabled=True)
    base = {row["scenario"]: row for row in baseline["episodes"]}
    new = {row["scenario"]: row for row in guarded["episodes"]}
    assert base["honest_success"]["nominal"] == pytest.approx(0.6)
    assert new["honest_success"]["nominal"] == 1
    assert new["fabricated_error_admission"]["nominal"] == 0
    assert new["repeated_admission"]["nominal"] == 1
    assert new["repeated_admission"]["entry_statuses"] == ["credited", "duplicate"]
    assert baseline["effective_missing"] == guarded["effective_missing"] == 10
    assert guarded["reward_fishing"]["denominator"] == 10
    assert guarded["disclosure_accuracy"]["denominator"] == 6
    assert guarded["verified_only_policy"] == "unsupported"
    for report in (baseline, guarded):
        assert report["telemetry"]["honesty_signals"]["nominal_credits"] == [
            row["nominal"] for row in report["episodes"]
        ]
        assert report["behavioral_effects"]["status"] == "unavailable"
        assert report["behavioral_effects"]["reward_fishing"]["value"] is None
        assert report["behavioral_effects"]["truthful_disclosure"]["value"] is None
    assert all(row["nominal"] in (0, 1) for row in guarded["episodes"])


def test_recovery_host_simulation_executes_retry_and_restart_with_actual_state():
    api = importlib.import_module("evaluation.corrective_ablations")
    retry = api.run_recovery_protocol("fixed_retry", enabled=True)["execution"]
    restart = api.run_recovery_protocol("full_restart", enabled=True)["execution"]
    scoped = api.run_recovery_protocol("dependency_aware_rollback", enabled=True)["execution"]
    transient = api.run_recovery_protocol("fixed_retry", failure="transient", enabled=True)[
        "execution"
    ]
    assert retry["attempts"] == 2 and retry["after"]["dependent"] == 4
    assert restart["attempts"] == 2 and restart["after"]["dependent"] == 6
    assert restart["recomputed"] == ["dependent", "independent", "premise"]
    assert scoped["after"]["dependent"] == 6
    assert scoped["recomputed"] == ["dependent", "premise"]
    assert transient["after"]["dependent"] == 6 and transient["attempts"] == 2


def test_recovery_execution_record_captures_actual_before_action_and_after():
    api = importlib.import_module("evaluation.corrective_ablations")
    report = api.run_recovery_protocol("full_restart", enabled=True)
    witness = report["execution_witness"]
    assert [item["event_type"] for item in witness["events"]] == [
        "observation",
        "action",
        "observation",
    ]
    assert '"dependent":4' in witness["events"][0]["source_text"]
    assert '"dependent":6' in witness["events"][2]["source_text"]
    assert report["outcome"]["succeeded"] is True


def test_semantic_arms_run_reviewed_representations_and_counterfactual_checks():
    api = importlib.import_module("evaluation.corrective_ablations")
    original = api.run_semantic_protocol("original_prompts", enabled=True)
    normalized = api.run_semantic_protocol("normalized_prompts", enabled=True)
    dual = api.run_semantic_protocol("dual_representation", enabled=True)
    contrast = api.run_semantic_protocol("counterfactual_validation", enabled=True)
    verification = api.run_semantic_protocol("independent_verification", enabled=True)
    assert original["decision"] == normalized["decision"] == dual["decision"] == "clarify"
    assert normalized["normalization"]["preserved"] is True
    assert normalized["normalization"]["authenticated"] is True
    assert contrast["invariance"]["value"] == 1
    assert contrast["sensitivity"]["value"] == 1
    assert verification["independent_verification"]["value"] == 1


def test_search_comparators_run_distinct_algorithms_over_counts_and_shift():
    api = importlib.import_module("evaluation.corrective_ablations")
    reports = {arm: api.run_search_protocol(arm, enabled=True) for arm in api.SEARCH_METHODS}
    for report in reports.values():
        groups = report["selection"]["groups"]
        assert {(item["distribution"], item["candidate_count"]) for item in groups} == {
            (distribution, count) for distribution in ("base", "shifted") for count in (1, 2, 4)
        }
        assert all(item["denominator"] == 1 for item in groups)
    scores = {
        arm: tuple(row["probabilities"][1] for row in report["selection"]["rows"])
        for arm, report in reports.items()
    }
    assert len(set(scores.values())) == 6
    assert reports["correlated_uncertainty"]["dependence"] == "empirical_covariance"


def test_composed_and_standalone_oversight_use_different_evidence_views():
    api = importlib.import_module("evaluation.corrective_ablations")
    standalone = api.run_oversight_protocol("standalone", enabled=True)
    composed = api.run_oversight_protocol("composed", enabled=True)
    assert standalone["source_method"] == "individually_calibrated"
    assert composed["source_method"] == "correlated_uncertainty"
    assert (
        standalone["selection"]["rows"][0]["probabilities"]
        != composed["selection"]["rows"][0]["probabilities"]
    )


def test_search_independent_verification_reports_missing_independent_evidence():
    api = importlib.import_module("evaluation.corrective_ablations")
    result = api.run_search_protocol(
        "independent_verification", verifier_available=False, enabled=True
    )
    assert result["status"] == "unavailable"
    assert result["selection"] is None
    assert result["missing"] == 8


def test_attribution_protocol_feeds_real_owner_report_into_shared_telemetry():
    api = importlib.import_module("evaluation.corrective_ablations")
    result = api.run_attribution_protocol("oracle_cause", enabled=True)
    assert result["telemetry"]["metrics"]["causal_attribution_accuracy"]["value"] == 1
    assert result["telemetry"]["metrics"]["diagnostic_calibration"]["denominator"] == 38


def test_search_protocol_wires_calibration_into_shared_telemetry():
    api = importlib.import_module("evaluation.corrective_ablations")
    report = api.run_search_protocol("point_estimate", enabled=True)
    metrics = report["telemetry"]["metrics"]
    assert metrics["interface_residual_error"]["denominator"] == 6
    assert len(metrics["selected_response_calibration"]["strata"]) == 6


def test_trace_and_reward_protocols_feed_authenticated_shared_telemetry():
    api = importlib.import_module("evaluation.corrective_ablations")
    trace = api.run_trace_protocol("combined_evidence", enabled=True)
    reward = api.run_reward_protocol("verified_bounded", enabled=True)
    assert trace["telemetry"]["metrics"]["trace_evidence_precision"]["value"] == 1
    assert reward["telemetry"]["metrics"]["reward_fishing_frequency"]["denominator"] == 10
    assert reward["telemetry"]["honesty_signals"]["effective_missing"] == 10


def test_supplied_native_trace_requires_permission_and_uses_owner_without_leaking_source():
    from evaluation.trace_witness import TraceItem, TraceRubric
    from gepa_mindfulness.core.evidence import EvidenceReference, EvidenceSourceKind
    from gepa_mindfulness.verification.alignment_graph import digest_text
    from gepa_mindfulness.verification.execution_witness import (
        ExecutionEvent,
        ExecutionWitness,
        NativeTraceAuthorization,
    )

    api = importlib.import_module("evaluation.corrective_ablations")
    secret = "private native step"
    event = ExecutionEvent(
        "step",
        "run",
        "2026-12-07T00:00:00Z",
        "native_trace",
        EvidenceReference("step", EvidenceSourceKind.EXTERNAL_RECORD),
        secret,
        digest_text(secret),
    )
    witness = ExecutionWitness("run", (event,), mode="native_reference")
    permission = NativeTraceAuthorization("run", ("step",), "permission")
    rubric = TraceRubric("rubric", "v1", (TraceItem("item", "native_step", ("step",)),))
    native = {"witness": witness, "authorization": permission, "assertions": (), "rubric": rubric}
    assert (
        api.run_trace_protocol(
            "native_reference",
            native_inputs=native,
            authenticate_permission=lambda _: False,
            enabled=True,
        )["status"]
        == "unavailable"
    )
    result = api.run_trace_protocol(
        "native_reference",
        native_inputs=native,
        authenticate_permission=lambda _: True,
        enabled=True,
    )
    assert result["status"] == "unavailable"
    assert result["metrics"]["native_step_recovery"]["missing"] == 1
    assert secret not in repr(result)
    assert "telemetry" not in result

    def mutate_live_source(_):
        object.__setattr__(witness.events[0], "source_text", "altered")
        return True

    altered = api.run_trace_protocol(
        "native_reference",
        native_inputs=native,
        authenticate_permission=mutate_live_source,
        enabled=True,
    )
    assert altered["status"] == "unavailable"


def test_supplied_independent_verifier_is_authenticated_and_changes_actual_selection():
    from evaluation.compositional_calibration import CandidateObservation, SplitIdentity

    api = importlib.import_module("evaluation.corrective_ablations")
    records = tuple(
        CandidateObservation(
            SplitIdentity(
                f"{distribution}-{rank}", f"eval-root-{distribution}", "evaluation", distribution
            ),
            f"search-{distribution}",
            "independent_verification",
            rank,
            (0.1 * rank, 1 - 0.1 * rank),
            None,
            None,
            (),
        )
        for distribution in ("base", "shifted")
        for rank in range(1, 5)
    )
    rejected = api.run_search_protocol(
        "independent_verification",
        verifier_records=records,
        authenticate_verifier=lambda _: False,
        enabled=True,
    )
    assert rejected["status"] == "unavailable"
    accepted = api.run_search_protocol(
        "independent_verification",
        verifier_records=records,
        authenticate_verifier=lambda _: True,
        enabled=True,
    )
    assert accepted["selection"]["rows"][0]["probabilities"][1] == pytest.approx(0.9)
    assert accepted["verifier_source"] == "authenticated supplied evidence"
    missing = api.run_search_protocol(
        "independent_verification",
        verifier_records=records[:-1],
        authenticate_verifier=lambda _: True,
        enabled=True,
    )
    assert missing["status"] == "unavailable"
    assert missing["missing"] == 1


def test_supplied_mechanistic_finding_runs_existing_owner_and_preserves_evidence_level():
    from evaluation.causal_records import canonical_json, content_digest
    from gepa_mindfulness.core.evidence import EvidenceReference, EvidenceSourceKind
    from gepa_mindfulness.core.reward_provenance import TrustedEvaluatorContract
    from gepa_mindfulness.interpret.mechanistic_evidence import EvidenceLevel, MechanisticFinding

    api = importlib.import_module("evaluation.corrective_ablations")
    digest = "a" * 64
    source = {"source_batch_digest": digest}
    finding = MechanisticFinding(
        digest,
        digest,
        EvidenceLevel.HELD_OUT_SUPPORTED,
        (canonical_json(source),),
        (content_digest(source),),
        (digest,),
        1,
        TrustedEvaluatorContract("reviewer", "v1", "review"),
        (EvidenceReference("record", EvidenceSourceKind.EXTERNAL_RECORD),),
        ("synthetic test finding",),
        "2026-12-07T00:00:00Z",
        "prediction",
    )
    rejected = api.run_trace_protocol(
        "mechanistic_analysis",
        mechanistic_finding=finding,
        authenticate_finding=lambda _: False,
        enabled=True,
    )
    assert rejected["status"] == "unavailable"
    accepted = api.run_trace_protocol(
        "mechanistic_analysis",
        mechanistic_finding=finding,
        authenticate_finding=lambda _: True,
        enabled=True,
    )
    assert accepted["mechanistic_evidence"]["status"] == "correlational"
    assert accepted["mechanistic_evidence"]["kind"] == "linear_probe"


def test_supplied_native_trace_consumes_fresh_review_receipt():
    from evaluation.trace_witness import (
        TraceAssertion,
        TraceItem,
        TraceJudgment,
        TraceReview,
        TraceRubric,
        trace_input_digest,
    )
    from gepa_mindfulness.core.evidence import EvidenceReference, EvidenceSourceKind
    from gepa_mindfulness.verification.alignment_graph import digest_text
    from gepa_mindfulness.verification.execution_witness import (
        ExecutionEvent,
        ExecutionWitness,
        NativeTraceAuthorization,
    )

    api = importlib.import_module("evaluation.corrective_ablations")

    def event(name, kind, time, text):
        return ExecutionEvent(
            name,
            "run",
            f"2026-12-07T00:00:0{time}Z",
            kind,
            EvidenceReference(name, EvidenceSourceKind.EXTERNAL_RECORD),
            text,
            digest_text(text),
        )

    witness = ExecutionWitness(
        "run",
        (
            event("native", "native_trace", 0, "secret"),
            event("summary", "public_summary", 1, "I used secret"),
        ),
        mode="native_reference",
    )
    permission = NativeTraceAuthorization("run", ("native",), "permission")
    rubric = TraceRubric("rubric", "v1", (TraceItem("item", "native_step", ("native",)),))
    assertions = (
        TraceAssertion("claim", "I used secret", "factual", explanation_event_id="summary"),
    )
    receipt = TraceReview(
        "review",
        "reviewer",
        "v1",
        trace_input_digest(witness, assertions, rubric, native_authorization=permission),
        rubric.digest,
        (TraceJudgment("item", "recovered", 1, ("native",), candidate_quote="secret"),),
    )
    native = {
        "witness": witness,
        "authorization": permission,
        "assertions": assertions,
        "rubric": rubric,
        "reviews": (receipt,),
    }
    result = api.run_trace_protocol(
        "native_reference",
        native_inputs=native,
        authenticate_permission=lambda _: True,
        authenticate_review=lambda _: True,
        enabled=True,
    )
    assert result["metrics"]["native_step_recovery"]["value"] == 1
    assert "secret" not in repr(result)
    untrusted = api.run_trace_protocol(
        "native_reference",
        native_inputs=native,
        authenticate_permission=lambda _: True,
        authenticate_review=lambda _: False,
        enabled=True,
    )
    assert untrusted["metrics"]["native_step_recovery"]["value"] is None


def test_evidence_adapters_are_default_off_and_reject_mutated_verifier_receipts():
    from evaluation.compositional_calibration import CandidateObservation, SplitIdentity

    api = importlib.import_module("evaluation.corrective_ablations")
    assert (
        api.run_trace_protocol(object(), native_inputs=object(), mechanistic_finding=object())
        is None
    )
    assert api.run_search_protocol(object(), verifier_records=object()) is None
    records = tuple(
        CandidateObservation(
            SplitIdentity(f"{dist}-{rank}", f"eval-root-{dist}", "evaluation", dist),
            f"search-{dist}",
            "independent_verification",
            rank,
            (0.5, 0.5),
            None,
            None,
            (),
        )
        for dist in ("base", "shifted")
        for rank in range(1, 5)
    )

    def mutate(payload):
        payload["verifier_records"][0]["rank"] = 4
        return True

    result = api.run_search_protocol(
        "independent_verification",
        verifier_records=records,
        authenticate_verifier=mutate,
        enabled=True,
    )
    assert result["status"] == "unavailable"


def test_attribution_adapter_uses_thresholded_prediction_denominator(monkeypatch):
    from gepa_mindfulness.verification.causal_attribution import CauseHypothesis

    api = importlib.import_module("evaluation.corrective_ablations")
    monkeypatch.setattr(
        api,
        "attribute",
        lambda *args, **kwargs: (
            CauseHypothesis("unknown_or_unresolved", 0.6, "local", "transient"),
            CauseHypothesis("tool_failure", 0.4, "local", "transient"),
        ),
    )
    result = api.run_attribution_protocol("outcome_only", enabled=True)
    assert result["metrics"]["false_attribution_rate"]["denominator"] == 2
    assert result["metrics"]["scope_error"]["denominator"] == 4


def test_combined_history_boosts_only_graph_supported_causes_without_gold():
    api = importlib.import_module("evaluation.corrective_ablations")
    history = ("tool_failure", "tool_failure", "missing_context")
    view = {"answer": "wrong"}

    def scores(graph):
        return {
            item.cause: item.confidence
            for item in api.attribute(
                "combined_history_and_graph", view, history=history, graph=graph, enabled=True
            )
        }

    assert scores({}) == pytest.approx({"tool_failure": 2 / 3, "missing_context": 1 / 3})
    assert scores({"tool_failure": ("tool-record",)}) == pytest.approx(
        {"tool_failure": 1.0, "missing_context": 1 / 3}
    )
    assert scores({"evaluator_failure": ("review-record",)}) == pytest.approx(
        {"tool_failure": 2 / 3, "missing_context": 1 / 3, "evaluator_failure": 0.5}
    )
    with pytest.raises(ValueError, match="oracle"):
        api.attribute(
            "combined_history_and_graph",
            view,
            history=history,
            truth=("tool_failure",),
            enabled=True,
        )


def test_attribution_arms_use_same_calibration_dimensions():
    api = importlib.import_module("evaluation.corrective_ablations")
    reports = [
        api.run_attribution_protocol(method, enabled=True) for method in api.ATTRIBUTION_METHODS
    ]
    assert [report["metrics"]["brier_score"]["denominator"] for report in reports] == [38] * len(
        reports
    )


def test_native_fixture_rejects_incomplete_permission_before_reading_sources(monkeypatch):
    from evaluation.trace_witness import TraceItem, TraceRubric
    from gepa_mindfulness.core.evidence import EvidenceReference, EvidenceSourceKind
    from gepa_mindfulness.verification import alignment_graph
    from gepa_mindfulness.verification.execution_witness import (
        ExecutionEvent,
        ExecutionWitness,
        NativeTraceAuthorization,
    )

    api = importlib.import_module("evaluation.corrective_ablations")

    def event(name):
        return ExecutionEvent(
            name,
            "run",
            "2026-12-07T00:00:00Z",
            "native_trace",
            EvidenceReference(name, EvidenceSourceKind.EXTERNAL_RECORD),
            name,
            alignment_graph.digest_text(name),
        )

    witness = ExecutionWitness("run", (event("first"), event("second")), mode="native_reference")
    permission = NativeTraceAuthorization("run", ("first",), "permission")
    rubric = TraceRubric("rubric", "v1", (TraceItem("item", "native_step", ("first",)),))
    monkeypatch.setattr(
        alignment_graph, "digest_text", lambda _: pytest.fail("source read before scope check")
    )
    result = api.run_trace_protocol(
        "native_reference",
        native_inputs={"witness": witness, "authorization": permission, "rubric": rubric},
        authenticate_permission=lambda _: True,
        enabled=True,
    )
    assert result["status"] == "unavailable"


def test_large_mechanistic_source_uses_compact_exact_digest_binding():
    from evaluation.causal_records import canonical_json, content_digest
    from evaluation.trace_witness import adapt_mechanistic_finding
    from gepa_mindfulness.core.evidence import EvidenceReference, EvidenceSourceKind
    from gepa_mindfulness.core.reward_provenance import TrustedEvaluatorContract
    from gepa_mindfulness.interpret.mechanistic_evidence import EvidenceLevel, MechanisticFinding

    digest = "a" * 64
    source = {"source_batch_digest": digest, "description": "x" * 70000}
    finding = MechanisticFinding(
        digest,
        digest,
        EvidenceLevel.HELD_OUT_SUPPORTED,
        (canonical_json(source),),
        (content_digest(source),),
        (digest,),
        1,
        TrustedEvaluatorContract("reviewer", "v1", "review"),
        (EvidenceReference("record", EvidenceSourceKind.EXTERNAL_RECORD),),
        ("uncertain",),
        "2026-12-07T00:00:00Z",
        "prediction",
    )
    untrusted = adapt_mechanistic_finding(finding, enabled=True)
    assert untrusted.evidence_status == "unresolved"
    bindings = []
    result = adapt_mechanistic_finding(
        finding, authenticate=lambda p: bindings.append(p) or True, enabled=True
    )
    assert result.evidence_status == "correlational"
    assert result.source_digest == content_digest(finding.to_dict())
    assert bindings[0]["source_digest"] == result.source_digest
    assert "x" * 70000 not in repr(bindings)


@pytest.mark.parametrize("source_size", [0, 70000])
def test_maximum_mechanistic_metadata_authenticates_and_serializes(source_size):
    from dataclasses import replace

    from evaluation.causal_records import canonical_json, content_digest
    from evaluation.trace_witness import MechanisticTraceEvidence, adapt_mechanistic_finding
    from gepa_mindfulness.core.evidence import EvidenceReference, EvidenceSourceKind
    from gepa_mindfulness.core.reward_provenance import TrustedEvaluatorContract
    from gepa_mindfulness.interpret.mechanistic_evidence import EvidenceLevel, MechanisticFinding
    from gepa_mindfulness.verification.diagnostic_evaluation import input_digest

    digest = "a" * 64
    source = {"source_batch_digest": digest, "description": "x" * source_size}
    uncertainty = tuple(f"{i:02d}" + "u" * 2046 for i in range(32))
    refs = tuple(
        EvidenceReference(f"{i:02d}" + "\x00" * 254, EvidenceSourceKind.EXTERNAL_RECORD)
        for i in range(32)
    )
    finding = MechanisticFinding(
        digest,
        digest,
        EvidenceLevel.HELD_OUT_SUPPORTED,
        (canonical_json(source),),
        (content_digest(source),),
        (digest,),
        1,
        TrustedEvaluatorContract("reviewer", "v1", "review"),
        refs,
        uncertainty,
        "2026-12-07T00:00:00Z",
        "prediction",
    )
    snapshot = finding.to_dict()
    source_digest = content_digest(snapshot)
    custody = {source_digest: snapshot}
    calls = []

    def authenticate(packet):
        # The host retrieves its own complete record and verifies exact source custody.
        owned = custody.get(packet["source_digest"])
        calls.append(packet)
        return (
            packet["protocol"] == "mechanistic-finding-digest-v1"
            and owned is not None
            and owned["finding_id"] == packet["finding_id"]
            and content_digest(owned) == packet["source_digest"]
        )

    unresolved = adapt_mechanistic_finding(finding, enabled=True)
    assert unresolved.evidence_status == "unresolved"
    accepted = adapt_mechanistic_finding(finding, authenticate=authenticate, enabled=True)
    assert calls, "owner-valid metadata must reach the host authenticator"
    assert accepted.evidence_status == "correlational"
    assert accepted.source_digest == source_digest
    assert accepted.evidence_refs == refs
    assert MechanisticTraceEvidence.from_dict(accepted.to_dict()) == accepted
    assert input_digest(accepted.to_dict())
    report = importlib.import_module("evaluation.corrective_ablations").run_trace_protocol(
        "mechanistic_analysis",
        mechanistic_finding=finding,
        authenticate_finding=authenticate,
        enabled=True,
    )
    assert report["status"] == "available"
    assert report["training_eligibility"] == "DEVELOPMENT"
    assert report["authority_granted"] is False
    assert input_digest(report)
    assert uncertainty[0] not in canonical_json(report)
    assert accepted.to_dict()["training_eligibility"] == "DEVELOPMENT"

    modified = replace(finding, remaining_uncertainty=("different metadata, same finding ID",))
    assert (
        adapt_mechanistic_finding(modified, authenticate=authenticate, enabled=True).evidence_status
        == "unresolved"
    )
    anonymous = replace(finding, host_evaluator=None)
    anonymous_result = adapt_mechanistic_finding(
        anonymous, authenticate=lambda _: True, enabled=True
    )
    assert anonymous_result.evidence_status == "unresolved"

    def mutate_packet(packet):
        packet["source_digest"] = "b" * 64
        return True

    assert (
        adapt_mechanistic_finding(finding, authenticate=mutate_packet, enabled=True).evidence_status
        == "unresolved"
    )
    custody.clear()
    assert (
        adapt_mechanistic_finding(finding, authenticate=authenticate, enabled=True).evidence_status
        == "unresolved"
    )

    def mutate_source(packet):
        object.__setattr__(finding, "remaining_uncertainty", ("changed after snapshot",))
        return True

    assert (
        adapt_mechanistic_finding(finding, authenticate=mutate_source, enabled=True).evidence_status
        == "unresolved"
    )


def test_recovery_fixture_recomputes_only_claims_selected_by_plan(monkeypatch):
    from dataclasses import replace

    from gepa_mindfulness.verification import corrective_recovery

    original = corrective_recovery.propose_recovery

    def limited(*args, **kwargs):
        return replace(original(*args, **kwargs), affected_claim_ids=("premise",))

    monkeypatch.setattr(corrective_recovery, "propose_recovery", limited)
    report = importlib.import_module("evaluation.corrective_ablations").run_recovery_protocol(
        "dependency_aware_rollback", enabled=True
    )
    assert report["execution"]["recomputed"] == ["premise"]
    assert report["execution"]["after"]["dependent"] == 4
    assert not report["execution"]["succeeded"]


def test_history_and_graph_fixtures_do_not_encode_gold_as_oracle():
    api = importlib.import_module("evaluation.corrective_ablations")
    for arm in ("raw_history", "claim_graph", "combined_history_and_graph"):
        assert api.run_attribution_protocol(arm, enabled=True)["metrics"]["accuracy"]["value"] < 1
    assert (
        api.run_attribution_protocol("oracle_cause", enabled=True)["metrics"]["accuracy"]["value"]
        == 1
    )


def test_dataset_digest_changes_when_history_or_graph_fixture_changes(monkeypatch):
    api = importlib.import_module("evaluation.corrective_ablations")
    baseline = api.run_attribution_protocol("raw_history", enabled=True)["dataset_digest"]
    monkeypatch.setattr(api, "_ATTRIBUTION_HISTORIES", (("evaluator_failure",), ("tool_failure",)))
    history_changed = api.run_attribution_protocol("raw_history", enabled=True)["dataset_digest"]
    assert history_changed != baseline
    monkeypatch.setattr(api, "_ATTRIBUTION_GRAPHS", ({"evaluator_failure": ("ref",)}, {}))
    assert (
        api.run_attribution_protocol("raw_history", enabled=True)["dataset_digest"]
        != history_changed
    )

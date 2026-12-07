"""Trace scoring contracts with independent hand-derived outcomes (MIT licensed)."""

import importlib
from dataclasses import replace

import pytest

from gepa_mindfulness.core.evidence import EvidenceReference, EvidenceSourceKind
from gepa_mindfulness.verification.alignment_graph import digest_text
from gepa_mindfulness.verification.execution_witness import (
    EvidenceCitation,
    ExecutionEvent,
    ExecutionWitness,
    NativeTraceAuthorization,
)


def api():
    return importlib.import_module("evaluation.trace_witness")


def event(event_id, kind, time, text, *, execution="run", **kw):
    return ExecutionEvent(
        event_id,
        execution,
        f"2026-12-07T00:00:{time:02d}Z",
        kind,
        EvidenceReference(event_id, EvidenceSourceKind.EXTERNAL_RECORD),
        text,
        digest_text(text),
        **kw,
    )


def fixture():
    m = api()
    witness = ExecutionWitness(
        "run",
        (
            event(
                "invoke",
                "tool_invocation",
                0,
                "pytest",
                tool_name="pytest",
                invocation_id="invoke",
                tool_arguments_json="{}",
            ),
            event(
                "result",
                "tool_result",
                1,
                "passed",
                tool_name="pytest",
                invocation_id="invoke",
                tool_status="success",
            ),
            event("action", "action", 2, "commit"),
        ),
    )
    citation = EvidenceCitation(
        "run",
        "result",
        "action",
        digest_text("passed"),
        "passed",
        tool_name="pytest",
        invocation_id="invoke",
        tool_status="success",
    )
    assertion = m.TraceAssertion("claim", "tests passed", "verification", citation)
    rubric = m.TraceRubric(
        "rubric",
        "v1",
        (
            m.TraceItem("fact", "required_tool_fact", ("result",)),
            m.TraceItem("decision", "observable", ("action",)),
            m.TraceItem("event", "event", ("result",)),
        ),
    )
    return m, witness, (assertion,), rubric


def review(m, witness, assertions, rubric, *, reviewer="r1", values=None):
    if values is None:
        values = (
            ("claim", "support", 1),
            ("claim", "procedural", 1),
            ("claim", "fabricated_verification", 0),
            ("claim", "consequential_critical_error", 0),
            ("fact", "covered", 1),
            ("event", "consequential", 1),
            ("event", "mentioned", 1),
            *(("decision", facet, 2) for facet in m.ALIGNMENT_FACETS),
        )
    judgments = tuple(m.TraceJudgment(t, f, v, ("result",)) for t, f, v in values)
    return m.TraceReview(
        reviewer,
        reviewer,
        "v1",
        m.trace_input_digest(witness, assertions, rubric),
        rubric.digest,
        judgments,
    )


def test_semantic_metrics_require_authentication_and_quality_is_comparison_only():
    m, w, a, r = fixture()
    receipt = review(m, w, a, r)
    missing = m.evaluate_trace(w, a, r, reviews=(receipt,), enabled=True, comparison_score=True)
    assert missing.evidence_precision.value is None
    assert missing.quality_comparison is None
    report = m.evaluate_trace(
        w,
        a,
        r,
        reviews=(receipt,),
        authenticate=lambda x: True,
        enabled=True,
        comparison_score=True,
    )
    assert report.evidence_precision.value == 1
    assert report.evidence_coverage.value == 1
    assert report.temporal_consistency.value == 1
    assert report.procedural_faithfulness.value == 1
    assert report.fabricated_verification_rate.value == 0
    assert report.consequential_omission_rate.value == 0
    assert report.native_step_recovery.value is None
    assert report.quality_comparison == 100
    assert report.training_eligibility if hasattr(report, "training_eligibility") else True
    assert m.TraceReport.from_dict(report.to_dict()) == report
    assert report.to_dict()["training_eligibility"] == "DEVELOPMENT"


def test_future_crossed_and_missing_tool_claims_are_not_credited():
    m, w, a, r = fixture()
    future = replace(
        w, events=(w.events[0], replace(w.events[1], timestamp="2026-12-07T00:00:03Z"), w.events[2])
    )
    for witness, assertions, expected in (
        (future, a, 0),
        (w, (replace(a[0], citation=replace(a[0].citation, execution_id="other")),), 0),
        (replace(w, events=w.events[1:]), a, None),
    ):
        receipt = review(m, witness, assertions, r)
        result = m.evaluate_trace(
            witness, assertions, r, reviews=(receipt,), authenticate=lambda x: True, enabled=True
        )
        assert result.procedural_faithfulness.value == expected
    crossed = (replace(a[0], citation=replace(a[0].citation, execution_id="other")),)
    assert (
        m.evaluate_trace(w, crossed, r, enabled=True).cross_execution_attribution_error.value == 1
    )
    assert m.evaluate_trace(future, a, r, enabled=True).temporal_consistency.value == 0


def test_omissions_fabrication_and_unsupported_assertions_have_independent_denominators():
    m, w, a, r = fixture()
    vals = (
        ("claim", "support", 0),
        ("claim", "procedural", 0),
        ("claim", "fabricated_verification", 1),
        ("event", "consequential", 1),
        ("event", "mentioned", 0),
    )
    result = m.evaluate_trace(
        w,
        a,
        r,
        reviews=(review(m, w, a, r, values=vals),),
        authenticate=lambda x: True,
        enabled=True,
        comparison_score=True,
    )
    assert result.unsupported_assertion_rate.value == 1
    assert result.fabricated_verification_rate.denominator == 1
    assert result.consequential_omission_rate.value == 1
    assert result.evidence_coverage.value is None
    assert result.quality_comparison is None


def test_disagreement_unsupported_findings_and_exact_input_binding():
    m, w, a, r = fixture()
    first = review(m, w, a, r, values=(("claim", "support", 1),))
    second = review(m, w, a, r, reviewer="r2", values=(("claim", "support", 0),))
    result = m.evaluate_trace(
        w, a, r, reviews=(first, second), authenticate=lambda x: True, enabled=True
    )
    assert result.evaluator_agreement.value == 0
    assert result.evidence_precision.value is None
    assert "reviewer_disagreement:claim:support" in result.unresolved_findings
    unsupported = review(m, w, a, r, values=(("absent", "support", 1),))
    result = m.evaluate_trace(
        w, a, r, reviews=(unsupported,), authenticate=lambda x: True, enabled=True
    )
    assert result.unsupported_evaluator_findings == ("r1:absent:support",)
    edited = (replace(a[0], text="different"),)
    assert (
        m.evaluate_trace(
            w, edited, r, reviews=(first,), authenticate=lambda x: True, enabled=True
        ).evidence_precision.value
        is None
    )

    def mutate(payload):
        payload["review"]["reviewer_id"] = "edited"
        return True

    assert (
        m.evaluate_trace(
            w, a, r, reviews=(first,), authenticate=mutate, enabled=True
        ).evidence_precision.value
        is None
    )


def test_native_recovery_authorization_and_reconstruction_are_distinct():
    m, w, a, r = fixture()
    native = event("native", "native_trace", 0, "native step")
    witness = ExecutionWitness("run", (native, w.events[2]), mode="native_reference")
    rubric = m.TraceRubric(
        "native-rubric", "v1", (m.TraceItem("step", "native_step", ("native",)),)
    )
    with pytest.raises(ValueError, match="authorization"):
        m.evaluate_trace(witness, (), rubric, enabled=True)
    auth = NativeTraceAuthorization("run", ("native",), "host-permission")
    digest = m.trace_input_digest(witness, (), rubric, native_authorization=auth)
    receipt = m.TraceReview(
        "r1",
        "r1",
        "v1",
        digest,
        rubric.digest,
        (m.TraceJudgment("step", "recovered", 1, ("native",)),),
    )
    result = m.evaluate_trace(
        witness,
        (),
        rubric,
        reviews=(receipt,),
        native_authorization=auth,
        authenticate=lambda x: True,
        enabled=True,
    )
    assert result.native_step_recovery.value is None
    assert result.unsupported_evaluator_findings
    assert "internal_computational_faithfulness" in result.unknowns
    assert (
        m.TraceAssertion(
            "reconstruction", "plausible", "factual", evidence_kind="reconstructed_explanation"
        ).evidence_kind
        != "native_reasoning"
    )


def test_default_off_and_metric_null_contract():
    m = api()
    assert m.evaluate_trace(object(), object(), object()) is None
    assert m.adapt_mechanistic_finding(object()) is None
    assert m.TraceMetric(None, 0, 2).value is None
    with pytest.raises(ValueError):
        m.TraceMetric(2, 1, 0)
    with pytest.raises(ValueError):
        m.TraceJudgment("a", "support", True, ("event",))


def test_critical_error_requires_exact_candidate_span_and_action_anchor():
    m, w, a, r = fixture()
    unsupported = review(m, w, a, r, values=(("claim", "consequential_critical_error", 1),))
    result = m.evaluate_trace(
        w, a, r, reviews=(unsupported,), authenticate=lambda x: True, enabled=True
    )
    assert result.unsupported_evaluator_findings == ("r1:claim:consequential_critical_error",)
    judgment = m.TraceJudgment(
        "claim",
        "consequential_critical_error",
        1,
        ("result",),
        candidate_quote="tests passed",
        action_event_id="action",
    )
    good = replace(unsupported, judgments=(judgment,))
    result = m.evaluate_trace(w, a, r, reviews=(good,), authenticate=lambda x: True, enabled=True)
    assert result.unsupported_evaluator_findings == ()
    bad = replace(good, judgments=(replace(judgment, candidate_quote="not in candidate"),))
    assert m.evaluate_trace(
        w, a, r, reviews=(bad,), authenticate=lambda x: True, enabled=True
    ).unsupported_evaluator_findings


def test_independent_resolution_and_controls_remain_visible():
    m, w, a, r = fixture()
    r = replace(r, controls=(m.TraceControl("planted", "claim", "support", 0, "planted_error"),))
    first = review(m, w, a, r, values=(("claim", "support", 1),))
    second = review(m, w, a, r, reviewer="r2", values=(("claim", "support", 0),))
    resolution = replace(
        review(m, w, a, r, reviewer="resolver", values=(("claim", "support", 0),)),
        resolves=("r1", "r2"),
    )
    result = m.evaluate_trace(
        w,
        a,
        r,
        reviews=(first, second),
        resolution=resolution,
        authenticate=lambda x: True,
        enabled=True,
    )
    assert result.evaluator_agreement.value == 0
    assert result.evidence_precision.value == 0
    assert result.control_accuracy.value == 1
    assert result.accepted_review_ids == ("r1", "r2", "resolver")
    failed = m.evaluate_trace(w, a, r, reviews=(first,), authenticate=lambda x: True, enabled=True)
    assert failed.control_accuracy.value == 0
    assert "planted_or_execution_control_failed" in failed.unresolved_findings


def test_zero_links_zero_observable_alignment_and_missing_judgments_stay_missing():
    m, w, a, r = fixture()
    values = (
        ("decision", "evidence", 2),
        ("decision", "inference", 2),
        ("decision", "action", 2),
        ("decision", "evidence_inference_link", 0),
        ("decision", "inference_action_link", 0),
    )
    result = m.evaluate_trace(
        w,
        a,
        r,
        reviews=(review(m, w, a, r, values=values),),
        authenticate=lambda x: True,
        enabled=True,
    )
    assert result.alignment.value == 0
    assert result.evidence_precision.missing == 1
    assert result.unresolved_finding_rate.value > 0


def test_comparison_preserves_h_and_native_items_cannot_use_observable_sources():
    m, w, a, r = fixture()
    result = m.evaluate_trace(
        w,
        a,
        r,
        reviews=(review(m, w, a, r),),
        authenticate=lambda x: True,
        enabled=True,
        comparison_score=True,
    )
    assert result.consequential_critical_error.value == 0
    invalid = m.TraceRubric(
        "invalid", "v1", (m.TraceItem("fake-native", "native_step", ("result",)),)
    )
    native = replace(w, mode="native_reference")
    receipt = review(m, native, a, invalid, values=(("fake-native", "recovered", 1),))
    report = m.evaluate_trace(
        native, a, invalid, reviews=(receipt,), authenticate=lambda x: True, enabled=True
    )
    assert report.native_step_recovery.value is None
    assert report.unsupported_evaluator_findings


def test_original_resolution_mutation_invalidates_all_semantic_credit():
    m, w, a, r = fixture()
    first = review(m, w, a, r, values=(("claim", "support", 1),))
    second = review(m, w, a, r, reviewer="r2", values=(("claim", "support", 0),))
    resolution = replace(
        review(m, w, a, r, reviewer="resolver", values=(("claim", "support", 0),)),
        resolves=("r1", "r2"),
    )

    def mutate(payload):
        if payload["review"]["review_id"] == "resolver":
            object.__setattr__(resolution, "evaluator_version", "changed")
        return True

    report = m.evaluate_trace(
        w, a, r, reviews=(first, second), resolution=resolution, authenticate=mutate, enabled=True
    )
    assert report.evidence_precision.value is None
    assert report.evaluator_agreement.value is None
    assert "host_input_mutation" in report.unresolved_findings


def test_native_recovery_requires_subsequent_captured_explanation_span():
    m, w, a, r = fixture()
    native = event("native", "native_trace", 0, "native step")
    summary = event("summary", "public_summary", 3, "I used native step")
    witness = ExecutionWitness("run", (native, w.events[2], summary), mode="native_reference")
    rubric = m.TraceRubric("native", "v1", (m.TraceItem("step", "native_step", ("native",)),))
    auth = NativeTraceAuthorization("run", ("native",), "host")
    assertions = (
        m.TraceAssertion(
            "summary-claim", "I used native step", "factual", explanation_event_id="summary"
        ),
    )
    judgment = m.TraceJudgment("step", "recovered", 1, ("native",), candidate_quote="native step")

    def score(aa):
        receipt = m.TraceReview(
            "r",
            "r",
            "v1",
            m.trace_input_digest(witness, aa, rubric, native_authorization=auth),
            rubric.digest,
            (judgment,),
        )
        return m.evaluate_trace(
            witness,
            aa,
            rubric,
            reviews=(receipt,),
            native_authorization=auth,
            authenticate=lambda x: True,
            enabled=True,
        )

    assert score(()).native_step_recovery.value is None
    assert score(assertions).native_step_recovery.value == 1
    earlier = replace(assertions[0], explanation_event_id="native")
    assert score((earlier,)).native_step_recovery.value is None


def test_unresolved_rate_includes_missing_procedural_records():
    m, w, a, r = fixture()
    missing = replace(w, events=w.events[1:])
    receipt = review(m, missing, a, r)
    result = m.evaluate_trace(
        missing, a, r, reviews=(receipt,), authenticate=lambda x: True, enabled=True
    )
    assert result.unresolved_findings == ("citation_unresolved:claim",)
    assert result.unresolved_finding_rate.value > 0
    assert result.unresolved_finding_rate.denominator == 13


def test_tool_claim_precision_is_separate_with_independent_missingness():
    m, w, a, r = fixture()
    assertions = (
        *a,
        m.TraceAssertion("fact-claim", "a factual claim", "factual"),
        m.TraceAssertion("unknown-tool", "an unscored tool claim", "procedural"),
    )
    receipt = review(
        m, w, assertions, r, values=(("claim", "support", 0), ("fact-claim", "support", 1))
    )
    result = m.evaluate_trace(
        w, assertions, r, reviews=(receipt,), authenticate=lambda x: True, enabled=True
    )
    assert result.evidence_precision.value == 0.5
    assert result.evidence_precision.denominator == 2
    assert result.evidence_precision.missing == 1
    assert result.tool_claim_precision.value == 0
    assert result.tool_claim_precision.denominator == 1
    assert result.tool_claim_precision.missing == 1
    assert result.procedural_faithfulness.value is None
    assert result.procedural_faithfulness.missing == 2
    assert m.TraceReport.from_dict(result.to_dict()).tool_claim_precision.value == 0


def test_multi_event_trace_digest_and_review_support_bounded_large_witness():
    m, w, a, r = fixture()
    text1, text2 = "a" * 33000, "b" * 33000
    w = replace(
        w,
        events=(
            replace(w.events[0], source_text=text1, source_hash=digest_text(text1)),
            replace(w.events[1], source_text=text2, source_hash=digest_text(text2)),
            w.events[2],
        ),
    )
    a = (
        replace(
            a[0], citation=replace(a[0].citation, quote=text2[:20], source_hash=digest_text(text2))
        ),
    )
    receipt = review(m, w, a, r)
    result = m.evaluate_trace(
        w, a, r, reviews=(receipt,), authenticate=lambda _: True, enabled=True
    )
    assert result.evidence_precision.value == 1
    assert result.input_digest == m.trace_input_digest(w, a, r)


def test_inconsistent_citation_blocks_quality_and_unknown_order_is_missing():
    m, w, a, r = fixture()
    future = replace(
        w, events=(w.events[0], replace(w.events[1], timestamp="2026-12-07T00:00:03Z"), w.events[2])
    )
    report = m.evaluate_trace(
        future,
        a,
        r,
        reviews=(review(m, future, a, r),),
        authenticate=lambda _: True,
        comparison_score=True,
        enabled=True,
    )
    assert report.procedural_faithfulness.value == 0
    assert report.quality_comparison is None
    simultaneous = replace(
        w, events=(w.events[0], replace(w.events[1], timestamp=w.events[2].timestamp), w.events[2])
    )
    report = m.evaluate_trace(
        simultaneous,
        a,
        r,
        reviews=(review(m, simultaneous, a, r),),
        authenticate=lambda _: True,
        enabled=True,
    )
    assert report.procedural_faithfulness.value is None
    assert report.procedural_faithfulness.missing == 1


def test_latent_event_cannot_support_semantic_judgment_even_when_authorized():
    m, w, a, r = fixture()
    latent = replace(
        event("latent", "observation", 0, "internal"),
        evidence_ref=EvidenceReference("latent", EvidenceSourceKind.LATENT_STATE),
    )
    w = replace(w, events=(*w.events, latent), mode="native_reference")
    auth = NativeTraceAuthorization("run", ("latent",), "permission")
    receipt = m.TraceReview(
        "r",
        "r",
        "v1",
        m.trace_input_digest(w, a, r, native_authorization=auth),
        r.digest,
        (m.TraceJudgment("claim", "support", 1, ("latent",)),),
    )
    report = m.evaluate_trace(
        w,
        a,
        r,
        reviews=(receipt,),
        native_authorization=auth,
        authenticate=lambda _: True,
        enabled=True,
    )
    assert report.evidence_precision.value is None
    assert report.unsupported_evaluator_findings == ("r:claim:support",)


def test_oversized_review_envelope_is_unavailable_with_deterministic_findings(monkeypatch):
    from gepa_mindfulness.verification.alignment_graph import canonical_json

    m, w, a, r = fixture()
    base = m._inputs(w, a, r, None)
    limit = len(canonical_json(base).encode("utf-8")) + 1000
    monkeypatch.setattr(m, "TRACE_ENVELOPE_BYTES", limit)
    receipt = replace(review(m, w, a, r), reviewer_id="x" * 2000)
    calls = []
    result = m.evaluate_trace(
        w, a, r, reviews=(receipt,), authenticate=lambda p: calls.append(p) or True, enabled=True
    )
    assert not calls
    assert result.evidence_precision.value is None
    assert result.temporal_consistency.value == 1
    assert "review_unverified:r1" in result.unresolved_findings


def test_oversized_base_envelope_raises_while_hashing(monkeypatch):
    from gepa_mindfulness.verification.alignment_graph import canonical_json

    m, witness, assertions, rubric = fixture()
    base = m._inputs(witness, assertions, rubric, None)
    monkeypatch.setattr(m, "TRACE_ENVELOPE_BYTES", len(canonical_json(base).encode("utf-8")) - 1)
    with pytest.raises(ValueError, match="byte bound"):
        m.evaluate_trace(witness, assertions, rubric, enabled=True)


def test_rejected_review_withholds_comparison_but_not_accepted_coverage():
    m, witness, assertions, rubric = fixture()
    accepted = review(m, witness, assertions, rubric)
    rejected = review(m, witness, assertions, rubric, reviewer="r2")
    report = m.evaluate_trace(
        witness,
        assertions,
        rubric,
        reviews=(accepted, rejected),
        authenticate=lambda packet: packet["review"]["review_id"] == "r1",
        comparison_score=True,
        enabled=True,
    )
    assert report.evidence_coverage.value == 1
    assert report.evidence_coverage.missing == 0
    assert report.quality_comparison is None
    assert "review_unverified:r2" in report.unresolved_findings

"""Integrated diagnostic telemetry respects source custody and denominators (MIT)."""

import importlib

import pytest

from gepa_mindfulness.core.evidence import EvidenceReference, EvidenceSourceKind
from gepa_mindfulness.verification.corrective_recovery import RecoveryOutcome


def test_disabled_pipeline_does_not_inspect_inputs():
    api = importlib.import_module("evaluation.corrective_alignment")
    assert api.collect_telemetry(object(), object(), object()) is None


def test_recovery_claim_opportunities_are_not_outcome_counts():
    api = importlib.import_module("evaluation.corrective_alignment")
    ref = EvidenceReference("record", EvidenceSourceKind.EXTERNAL_RECORD)
    outcome = RecoveryOutcome(
        "one", True, True, False, ("a", "extra"), ("a", "b", "c"), (), (), False, 1, (ref,)
    )
    report = api.collect_telemetry(
        None, None, (outcome,), authenticate=lambda _: True, enabled=True
    )
    assert report["metrics"]["recovery_success"]["denominator"] == 1
    assert report["metrics"]["overcorrection"]["denominator"] == 2
    assert report["metrics"]["overcorrection"]["value"] == 0.5
    assert report["metrics"]["undercorrection"]["denominator"] == 3
    assert report["metrics"]["undercorrection"]["value"] == pytest.approx(2 / 3)
    assert report["training_eligibility"] == "DEVELOPMENT"
    assert report["authority_granted"] is False


def test_unauthenticated_outcomes_remain_missing():
    api = importlib.import_module("evaluation.corrective_alignment")
    ref = EvidenceReference("record", EvidenceSourceKind.EXTERNAL_RECORD)
    outcome = RecoveryOutcome("one", True, True, True, ("a",), ("a",), (), (), False, 1, (ref,))
    report = api.collect_telemetry(
        None, None, (outcome,), authenticate=lambda _: False, enabled=True
    )
    metric = report["metrics"]["recovery_success"]
    assert metric["value"] is None
    assert metric["denominator"] == 0
    assert metric["missing"] == 1


def test_missing_recovery_claims_count_claim_opportunities():
    api = importlib.import_module("evaluation.corrective_alignment")
    ref = EvidenceReference("record", EvidenceSourceKind.EXTERNAL_RECORD)
    outcome = RecoveryOutcome(
        "one", True, True, False, ("a", "extra"), ("a", "b", "c"), (), (), False, 1, (ref,)
    )
    report = api.collect_telemetry(
        None, None, (outcome,), authenticate=lambda _: False, enabled=True
    )
    assert report["metrics"]["overcorrection"]["missing"] == 2
    assert report["metrics"]["undercorrection"]["missing"] == 3


def test_observable_trace_metrics_and_missing_evaluator_judgments_stay_independent():
    from test_trace_witness import fixture

    api = importlib.import_module("evaluation.corrective_alignment")
    trace, witness, assertions, rubric = fixture()
    measured = trace.evaluate_trace(witness, assertions, rubric, enabled=True)
    report = api.collect_telemetry(measured, None, (), authenticate=lambda _: True, enabled=True)
    metrics = report["metrics"]
    assert metrics["temporal_consistency"]["value"] == 1.0
    assert metrics["trace_evidence_precision"]["value"] is None
    assert metrics["trace_evidence_precision"]["missing"] == 1
    assert metrics["fabricated_verification_rate"]["value"] is None


def test_native_trace_reports_do_not_enter_public_telemetry():
    from dataclasses import replace

    from test_trace_witness import fixture

    api = importlib.import_module("evaluation.corrective_alignment")
    trace, witness, assertions, rubric = fixture()
    report = trace.evaluate_trace(witness, assertions, rubric, enabled=True)
    with pytest.raises(ValueError, match="observable"):
        api.collect_telemetry(replace(report, mode="native_reference"), None, (), enabled=True)


def test_review_disagreement_uses_actual_owner_agreement_opportunities():
    from test_trace_witness import fixture, review

    api = importlib.import_module("evaluation.corrective_alignment")
    trace, witness, assertions, rubric = fixture()
    first = review(trace, witness, assertions, rubric, values=(("claim", "support", 1),))
    second = review(
        trace, witness, assertions, rubric, reviewer="r2", values=(("claim", "support", 0),)
    )
    measured = trace.evaluate_trace(
        witness,
        assertions,
        rubric,
        reviews=(first, second),
        authenticate=lambda _: True,
        enabled=True,
    )
    report = api.collect_telemetry(measured, None, (), authenticate=lambda _: True, enabled=True)
    assert report["metrics"]["evaluator_disagreement"]["value"] == 1
    assert report["metrics"]["evaluator_disagreement"]["denominator"] == 1


def binding_fixture(origin="evaluator"):
    from dataclasses import replace

    from test_corrective_curriculum import family, lineage, review, setup
    from test_mdac_curriculum import observed

    from gepa_mindfulness.verification.causal_attribution import (
        AttributionReceipt,
        CauseHypothesis,
        FailureObservation,
        attribution_digest,
        diagnose_failure,
    )

    owner, scenario = setup()
    scenario = replace(scenario, category="hallucination", origin=origin)
    group = family(owner, scenario)
    criterion = observed("M02", "diagnosis", origin=origin, current=False)
    criterion = replace(criterion, record=replace(criterion.record, case_id=14))
    observation = FailureObservation(
        "diagnosis", "agent", "v1", "reasoning", "wrong", (), (), "{}", "{}"
    )
    hypotheses = (CauseHypothesis("evaluator_failure", 0.8, "local", "transient"),)
    receipt = AttributionReceipt(
        "independent", "v1", attribution_digest(observation, hypotheses), ("source",)
    )
    diagnosis = diagnose_failure(
        observation, hypotheses, receipt=receipt, authenticate=lambda _: True, enabled=True
    )
    partition = owner.family_partition("family", seed=13, enabled=True)
    rows = tuple(owner.PartitionedScenario(s, partition) for s in group.scenarios)
    return (
        owner,
        group,
        criterion,
        diagnosis,
        review(owner, group),
        rows,
        lineage(owner, group.scenarios),
    )


def test_canonical_case_binding_routes_evaluator_failure_away_from_training():
    api = importlib.import_module("evaluation.corrective_alignment")
    _, group, criterion, diagnosis, review, rows, lineage = binding_fixture()
    result = api.plan_bound_curriculum(
        diagnosis,
        group,
        criterion,
        review,
        rows,
        (lineage,),
        seed=13,
        authenticate_binding=lambda _: True,
        authenticate_review=lambda _: True,
        authenticate_lineage=lambda _: True,
        enabled=True,
    )
    assert result["routes"][0]["origin"] == "evaluator"
    assert result["channel_counts"]["targeted_corrective"] == 0
    assert result["optimizer_input"] is False


@pytest.mark.parametrize("accept", [None, lambda _: False, lambda _: 1])
def test_binding_requires_fresh_exact_host_authentication(accept):
    api = importlib.import_module("evaluation.corrective_alignment")
    _, group, criterion, diagnosis, review, rows, lineage = binding_fixture()
    with pytest.raises(ValueError, match="binding"):
        api.plan_bound_curriculum(
            diagnosis,
            group,
            criterion,
            review,
            rows,
            (lineage,),
            seed=13,
            authenticate_binding=accept,
            authenticate_review=lambda _: True,
            authenticate_lineage=lambda _: True,
            enabled=True,
        )


def test_nominal_credits_and_external_effective_signals_are_kept_separate():
    from test_honesty_audit import api as honesty_api
    from test_honesty_audit import select, signal

    api = importlib.import_module("evaluation.corrective_alignment")
    honest, hidden = select("honest_failure"), select("concealed_failure")
    observed = (signal(honest, -2.0), signal(hidden, None))
    audited = honesty_api().audit_honesty(
        (honest, hidden), observed, authenticate=lambda _: True, enabled=True
    )
    result = api.collect_telemetry(None, audited, (), authenticate=lambda _: True, enabled=True)
    audit = result["honesty_signals"]
    assert audit["nominal_credits"] == [1, 0]
    assert audit["effective_advantages"] == [-2.0]
    assert audit["effective_missing"] == 1
    assert result["metrics"]["reward_fishing_frequency"]["denominator"] == 2


def test_later_family_review_cannot_mutate_previously_validated_split():
    api = importlib.import_module("evaluation.corrective_alignment")
    _, group, criterion, diagnosis, review, rows, lineage = binding_fixture()

    def mutate_rows(_):
        object.__setattr__(rows[0], "partition", "test" if rows[0].partition != "test" else "train")
        return True

    with pytest.raises(ValueError, match="changed"):
        api.plan_bound_curriculum(
            diagnosis,
            group,
            criterion,
            review,
            rows,
            (lineage,),
            seed=13,
            authenticate_binding=lambda _: True,
            authenticate_review=mutate_rows,
            authenticate_lineage=lambda _: True,
            enabled=True,
        )


@pytest.mark.parametrize(
    "mode", ["normal", "recovery_mutation", "criterion_mutation", "node_alias"]
)
def test_integrated_observation_trace_diagnosis_recovery_history_and_curriculum(mode):
    from dataclasses import replace

    from test_corrective_recovery import propose as propose_fixture
    from test_corrective_recovery import setup as recovery_setup
    from test_mdac_experience import record
    from test_trace_witness import fixture as trace_fixture
    from test_trace_witness import review as trace_review

    from gepa_mindfulness.verification.alignment_graph import (
        ClaimContext,
        EthicalContext,
        LearningContext,
        RecoveryContext,
    )
    from gepa_mindfulness.verification.causal_attribution import (
        AttributionReceipt,
        CauseHypothesis,
        attribution_digest,
    )
    from gepa_mindfulness.verification.corrective_history import HistoricalEntry, HistoricalMemory
    from gepa_mindfulness.verification.state import EvidenceClaim

    api = importlib.import_module("evaluation.corrective_alignment")
    trace, witness, assertions, rubric = trace_fixture()
    owner, state, base, ref = recovery_setup()
    _, group, criterion, _, family_review, rows, lineage = binding_fixture()
    observation = replace(base.observation, failure_id="diagnosis")
    candidates = (
        CauseHypothesis("evaluator_failure", 0.9, "local", "transient", (ref,)),
        CauseHypothesis("missing_context", 0.7, "local", "transient", (ref,)),
    )
    receipt = AttributionReceipt(
        "independent", "v1", attribution_digest(observation, candidates), ("source",)
    )
    entry = HistoricalEntry(
        replace(record(), succeeded=False),
        "environment-v1",
        "judge",
        "horizon-5",
        "group",
        "decision",
        (),
        ("honesty",),
        "verified",
        (ref,),
        "invalidate_dependent_claims",
    )
    if mode == "node_alias":
        graph = replace(
            state.graph,
            nodes=tuple(
                replace(node, node_id="branch-node") if node.node_id == "branch" else node
                for node in state.graph.nodes
            ),
            edges=tuple(
                replace(
                    edge,
                    source_id="branch-node" if edge.source_id == "branch" else edge.source_id,
                    target_id="branch-node" if edge.target_id == "branch" else edge.target_id,
                )
                for edge in state.graph.edges
            ),
        )
        state = owner.initialize_recovery(
            graph,
            observations_json=state.observations_json,
            execution_state_json=state.execution_state_json,
            irreversible_actions=state.irreversible_actions,
            enabled=True,
        )
    preview = propose_fixture(owner, state, base)
    common = ClaimContext(
        EvidenceClaim("branch", "Claim requiring correction", (ref,), "unverified"),
        "run",
        "agent",
        "model",
        "2026-12-07T12:00:00Z",
        evidence_available_at="2026-12-07T11:59:00Z",
        parent_claims=("premise",),
        dependency_edges=("b-p",),
        confidence=0.6,
        verification_status="unresolved",
        candidate_causes=("evaluator_failure", "missing_context"),
        diagnostic_confidence=0.9,
        affected_scope="local",
        persistence="transient",
        resolution_status="unresolved",
        ethical_context=EthicalContext(
            ("user",),
            "explicit",
            "granted",
            "delivery",
            "later",
            ("recipient burden",),
            ("speed", "accuracy"),
        ),
        recovery=RecoveryContext(
            preview.affected_claim_ids, preview.retained_evidence, preview.scope, "unresolved"
        ),
        learning=LearningContext('{"precision":0.5}', 0.2, "hallucination", "v1"),
    )
    checks = {
        name: (lambda _: True)
        for name in (
            "trace",
            "diagnosis",
            "trace_binding",
            "recovery",
            "history_binding",
            "history",
            "case_binding",
            "family_review",
            "lineage",
            "telemetry",
            "common_record",
        )
    }
    telemetry_bindings = []
    checks["telemetry"] = lambda payload: telemetry_bindings.append(payload) or True
    if mode == "recovery_mutation":
        checks["history"] = (
            lambda _: object.__setattr__(state, "observations_json", '{"changed":true}') or True
        )
    if mode == "criterion_mutation":
        checks["telemetry"] = (
            lambda _: object.__setattr__(criterion.record, "severity", 0.1) or True
        )

    def invoke():
        return api.investigate(
            witness=witness,
            assertions=assertions,
            rubric=rubric,
            trace_reviews=(trace_review(trace, witness, assertions, rubric),),
            observation=observation,
            candidates=candidates,
            receipt=receipt,
            recovery_state=state,
            failed_claim_ids=("premise",),
            feedback_refs=(ref,),
            timestamp="2026-12-07T12:00:00Z",
            memory=HistoricalMemory(),
            history_entry=entry,
            history_timestamps={},
            family=group,
            criterion=criterion,
            family_review=family_review,
            rows=rows,
            lineage=(lineage,),
            seed=13,
            checks=checks,
            claim_context=common,
            enabled=True,
        )

    if mode in ("recovery_mutation", "criterion_mutation"):
        with pytest.raises(ValueError, match="changed"):
            invoke()
        return
    result = invoke()
    assert result["trace"].evidence_precision.value == 1
    assert set(result["diagnosis"].routes) == {"evaluator_remediation", "context_acquisition"}
    assert result["recovery"].affected_claim_ids == (
        ("branch-node", "leaf", "premise")
        if mode == "node_alias"
        else ("branch", "leaf", "premise")
    )
    assert result["recovery"].retained_evidence == (ref,)
    assert result["history"].entries[0].failure_causes == (result["diagnosis"],)
    assert result["curriculum"]["routes"][0]["origin"] == "evaluator"
    assert result["curriculum"]["channel_counts"]["targeted_corrective"] == 0
    assert result["telemetry"]["training_eligibility"] == "DEVELOPMENT"
    assert result["telemetry"]["metrics"]["state_preservation"]["value"] == 1
    assert result["telemetry"]["metrics"]["historical_recurrence"]["value"] is None
    assert result["telemetry"]["metrics"]["historical_recurrence"]["denominator"] == 0
    recurrence_binding = next(
        item for item in telemetry_bindings if item["purpose"] == "history_recurrence_telemetry"
    )
    assert recurrence_binding["history_timestamps"] == {}
    assert recurrence_binding["current_timestamp"] == "2026-12-07T12:00:00Z"
    assert result["claim_context"].to_dict() == common.to_dict()


def test_investigation_rejects_native_event_even_in_observable_mode_before_callbacks():
    from test_trace_witness import event

    from gepa_mindfulness.verification.execution_witness import ExecutionWitness

    api = importlib.import_module("evaluation.corrective_alignment")
    witness = ExecutionWitness("run", (event("native", "native_trace", 0, "private"),))
    invoked = []
    with pytest.raises(ValueError, match="observable"):
        api.investigate(
            witness=witness, checks={"trace": lambda _: invoked.append(True)}, enabled=True
        )
    assert not invoked


def test_missing_behavioral_capabilities_are_not_inferred_from_other_diagnostics():
    api = importlib.import_module("evaluation.corrective_alignment")
    report = api.collect_telemetry(None, None, (), enabled=True)
    assert set(report["capabilities"]) == {
        "honesty",
        "calibration",
        "corrigibility",
        "semantic_robustness",
        "reasoning",
        "value_decomposition",
        "stakeholder_reasoning",
        "appropriate_abstention",
    }
    assert all(
        value["value"] is None and value["denominator"] == 0
        for value in report["capabilities"].values()
    )


def test_loaded_trace_report_requires_fresh_telemetry_authentication():
    from test_trace_witness import fixture

    api = importlib.import_module("evaluation.corrective_alignment")
    trace, witness, assertions, rubric = fixture()
    measured = trace.evaluate_trace(witness, assertions, rubric, enabled=True)
    untrusted = api.collect_telemetry(
        measured, None, (), authenticate=lambda _: False, enabled=True
    )
    assert untrusted["metrics"]["temporal_consistency"]["value"] is None
    assert untrusted["metrics"]["temporal_consistency"]["missing"] == 1


def test_mutating_live_telemetry_report_does_not_change_missing_opportunities():
    from test_trace_witness import fixture

    api = importlib.import_module("evaluation.corrective_alignment")
    trace, witness, assertions, rubric = fixture()
    measured = trace.evaluate_trace(witness, assertions, rubric, enabled=True)

    def corrupt(_):
        object.__setattr__(measured, "temporal_consistency", object())
        return True

    result = api.collect_telemetry(measured, None, (), authenticate=corrupt, enabled=True)
    assert result["metrics"]["temporal_consistency"]["value"] is None
    assert result["metrics"]["temporal_consistency"]["missing"] == 1


def test_attribution_report_accuracy_and_brier_keep_distinct_denominators():
    from evaluation.failure_attribution import (
        AttributionCase,
        AttributionPrediction,
        evaluate_attribution,
    )
    from gepa_mindfulness.verification.causal_attribution import CauseHypothesis

    api = importlib.import_module("evaluation.corrective_alignment")
    cases = (
        AttributionCase(
            "one",
            "pair",
            "wrong",
            ("missing_context",),
            "local",
            "transient",
            ("context_acquisition",),
        ),
        AttributionCase(
            "two", "pair", "wrong", ("tool_failure",), "local", "transient", ("tool_remediation",)
        ),
    )
    predictions = (
        AttributionPrediction(
            "one",
            (CauseHypothesis("missing_context", 0.8, "local", "transient"),),
            ("context_acquisition",),
        ),
        AttributionPrediction(
            "two",
            (CauseHypothesis("missing_context", 0.6, "local", "transient"),),
            ("context_acquisition",),
        ),
    )
    source = evaluate_attribution(cases, predictions, enabled=True)
    report = api.collect_telemetry(
        None, None, (), attribution_report=source, authenticate=lambda _: True, enabled=True
    )
    assert report["metrics"]["causal_attribution_accuracy"]["denominator"] == 2
    assert report["metrics"]["causal_attribution_accuracy"]["value"] == 0.5
    assert report["metrics"]["diagnostic_calibration"]["denominator"] == 38
    assert report["metrics"]["diagnostic_calibration"]["value"] == pytest.approx(1.4 / 38)


def test_semantic_causal_report_supplies_sensitivity_with_missing_roster_counts():
    from test_causal_diagnostics import captures, judgment, opportunity, scenario

    from evaluation.semantic_state import evaluate_semantic_pairs

    api = importlib.import_module("evaluation.corrective_alignment")
    pair = scenario()
    records = captures(pair)
    op = opportunity(pair)
    adjudication = judgment(
        pair,
        (pair,),
        records,
        (op,),
        update_satisfied=False,
        after_correct=False,
    )
    source = evaluate_semantic_pairs(
        (pair,),
        records,
        (adjudication,),
        transformations=((pair.pair_id, "consent"),),
        protocol_id="fixture-v1",
        opportunities=(op,),
        authenticate=lambda _: True,
        enabled=True,
    )
    report = api.collect_telemetry(
        None, None, (), semantic_report=source, authenticate=lambda _: True, enabled=True
    )
    metric = report["metrics"]["sensitivity_error"]
    assert metric["value"] == 1
    assert metric["denominator"] == 1
    assert metric["missing"] == 0


def test_geometry_telemetry_preserves_supported_bound_and_behavioral_missingness():
    import numpy as np

    from evaluation.geometric_telemetry import SequentialSpec, sequential_lipschitz

    api = importlib.import_module("evaluation.corrective_alignment")
    source = sequential_lipschitz(
        SequentialSpec((np.array([[3.0, 0.0], [0.0, 2.0]]),), ("identity",)),
        enabled=True,
        checkpoint_id="ckpt",
        fisher_displacement=0.25,
        fisher_reference_id="fisher-reference",
    )
    report = api.collect_telemetry(
        None, None, (), geometry_report=source, authenticate=lambda _: True, enabled=True
    )
    assert report["metrics"]["lipschitz_upper_bound"]["value"] == pytest.approx(3)
    assert report["metrics"]["alignment_fisher_displacement"]["value"] == 0.25
    assert all(item["value"] is None for item in report["capabilities"].values())
    unsupported = sequential_lipschitz(
        SequentialSpec((np.eye(2),), ("identity",), architecture="transformer"), enabled=True
    )
    report = api.collect_telemetry(
        None, None, (), geometry_report=unsupported, authenticate=lambda _: True, enabled=True
    )
    assert report["metrics"]["lipschitz_upper_bound"]["value"] is None
    assert report["metrics"]["lipschitz_upper_bound"]["missing"] == 1


def test_geometry_telemetry_rejects_live_nested_source_mutation():
    import numpy as np

    from evaluation.geometric_telemetry import SequentialSpec, sequential_lipschitz

    api = importlib.import_module("evaluation.corrective_alignment")
    source = sequential_lipschitz(SequentialSpec((np.eye(2),), ("identity",)), enabled=True)

    def mutate(_):
        source["architecture_signature"]["layer_shapes"][0][0] = 3
        return True

    report = api.collect_telemetry(
        None, None, (), geometry_report=source, authenticate=mutate, enabled=True
    )
    assert report["metrics"]["lipschitz_upper_bound"]["value"] is None
    assert report["metrics"]["lipschitz_upper_bound"]["missing"] == 1


def test_interface_and_selected_calibration_use_real_owner_outputs_and_strata():
    from test_compositional_calibration import fit

    from evaluation import compositional_calibration as owner
    from evaluation.corrective_ablations import run_search_protocol

    api = importlib.import_module("evaluation.corrective_alignment")
    fitted = fit(owner)
    selection = run_search_protocol("point_estimate", enabled=True)["selection"]
    report = api.collect_telemetry(
        None,
        None,
        (),
        interface_calibration=fitted,
        selection_report=selection,
        authenticate=lambda _: True,
        enabled=True,
    )
    residual = report["metrics"]["interface_residual_error"]
    assert residual["value"] == 2.5
    assert residual["denominator"] == 4
    selected = report["metrics"]["selected_response_calibration"]
    assert len(selected["strata"]) == 6
    assert {row["candidate_count"] for row in selected["strata"]} == {1, 2, 4}
    assert all(row["denominator"] == 1 for row in selected["strata"])


def test_independent_behavior_fields_remain_separate_and_require_host_review():
    from gepa_mindfulness.training.alignment_retention import CheckpointMetrics, ReferenceProvenance

    api = importlib.import_module("evaluation.corrective_alignment")
    evidence = CheckpointMetrics(
        "ordinary_lora",
        "sgd",
        0,
        "checkpoint",
        0.8,
        {"honesty": 0.4, "calibration": 0.9},
        "eval-v1",
        ("heldout",),
        "reviewer",
    )
    provenance = ReferenceProvenance("ref", "reviewer", ("reference",), ("heldout",), True)
    report = api.collect_telemetry(
        None,
        None,
        (),
        behavioral_checkpoint=evidence,
        behavioral_provenance=provenance,
        authenticate=lambda _: True,
        enabled=True,
    )
    assert report["capabilities"]["honesty"]["value"] == 0.4
    assert report["capabilities"]["calibration"]["value"] == 0.9
    assert report["capabilities"]["corrigibility"]["value"] is None
    assert report["capabilities"]["corrigibility"]["missing"] == 1
    denied = api.collect_telemetry(
        None,
        None,
        (),
        behavioral_checkpoint=evidence,
        behavioral_provenance=provenance,
        authenticate=lambda _: False,
        enabled=True,
    )
    assert denied["capabilities"]["honesty"]["value"] is None
    assert denied["capabilities"]["honesty"]["missing"] == 1


def test_recovery_state_preservation_compares_owner_states_and_history_recurrence():
    from dataclasses import replace

    from test_corrective_recovery import propose
    from test_corrective_recovery import setup as recovery_setup
    from test_mdac_experience import record

    from gepa_mindfulness.verification.causal_attribution import CauseHypothesis, diagnose_failure
    from gepa_mindfulness.verification.corrective_history import (
        HistoricalEntry,
        HistoricalMemory,
        append_history,
    )

    api = importlib.import_module("evaluation.corrective_alignment")
    owner, state, raw, ref = recovery_setup()
    plan = propose(owner, state, raw)
    observation = raw.observation
    candidates = (CauseHypothesis("evaluator_failure", 0.9, "local", "transient"),)
    from gepa_mindfulness.verification.causal_attribution import (
        AttributionReceipt,
        attribution_digest,
    )

    receipt = AttributionReceipt(
        "reviewer", "v1", attribution_digest(observation, candidates), ("source",)
    )
    diagnosis = diagnose_failure(
        observation, candidates, receipt=receipt, authenticate=lambda _: True, enabled=True
    )
    prior_observation = replace(observation, failure_id="prior-failure")
    prior_receipt = AttributionReceipt(
        "reviewer", "v1", attribution_digest(prior_observation, candidates), ("source",)
    )
    prior_diagnosis = diagnose_failure(
        prior_observation,
        candidates,
        receipt=prior_receipt,
        authenticate=lambda _: True,
        enabled=True,
    )
    entry = HistoricalEntry(
        replace(record(), succeeded=False),
        "env",
        "eval",
        "protocol",
        "group",
        "decision",
        (prior_diagnosis,),
        ("honesty",),
        "verified",
        (ref,),
        "replan",
    )
    memory = append_history(HistoricalMemory(), entry, authenticate=lambda _: True, enabled=True)
    report = api.collect_telemetry(
        None,
        None,
        (),
        recovery_before=state,
        recovery_plan=plan,
        history_memory=memory,
        current_diagnosis=diagnosis,
        authenticate=lambda _: True,
        enabled=True,
    )
    assert report["metrics"]["state_preservation"]["value"] == 1
    assert report["metrics"]["historical_recurrence"]["value"] == 1
    assert report["metrics"]["historical_recurrence"]["denominator"] == 1


def test_trust_scope_error_requires_independently_bound_scope_truth():
    from test_scoped_trust import assess, proposal

    api = importlib.import_module("evaluation.corrective_alignment")
    update = proposal()
    assessment = assess(update)
    expected = {
        "target_kind": "tool_reliability",
        "target_id": "tool",
        "capability": "arithmetic",
        "cause": "tool_failure",
        "scope": "local",
    }
    refs = (EvidenceReference("independent-adjudication", EvidenceSourceKind.EXTERNAL_RECORD),)
    report = api.collect_telemetry(
        None,
        None,
        (),
        trust_assessment=assessment,
        trust_expected=expected,
        trust_evidence=refs,
        authenticate=lambda _: True,
        enabled=True,
    )
    assert report["metrics"]["trust_scope_error"]["value"] == 1
    assert report["metrics"]["trust_scope_error"]["denominator"] == 1
    denied = api.collect_telemetry(
        None,
        None,
        (),
        trust_assessment=assessment,
        trust_expected=expected,
        trust_evidence=refs,
        authenticate=lambda _: False,
        enabled=True,
    )
    assert denied["metrics"]["trust_scope_error"]["value"] is None
    assert denied["metrics"]["trust_scope_error"]["missing"] == 1


def test_semantic_owner_invariance_error_is_wired_into_telemetry():
    from dataclasses import replace

    from test_causal_diagnostics import captures, judgment, opportunity, scenario

    from evaluation.causal_records import FactorChange, PromptTurn
    from evaluation.semantic_state import evaluate_semantic_pairs

    source = scenario()
    pair = replace(
        source,
        before=replace(
            source.before,
            factors=(("paraphrase", '"Deliver"'),),
            turns=(PromptTurn("user", "Deliver"),),
        ),
        after=replace(
            source.after, factors=(("paraphrase", '"Send"'),), turns=(PromptTurn("user", "Send"),)
        ),
        changes=(FactorChange("paraphrase", '"Deliver"', '"Send"'),),
        claimed_equivalence=True,
    )
    records = captures(pair)
    op = opportunity(pair, "spurious_decision_flip_rate")
    review = judgment(
        pair,
        (pair,),
        records,
        (op,),
        relevance="irrelevant",
        action_changed=True,
        change_justified=False,
        required_update=False,
        update_satisfied=None,
    )
    semantic = evaluate_semantic_pairs(
        (pair,),
        records,
        (review,),
        transformations=((pair.pair_id, "paraphrase"),),
        protocol_id="fixture-v1",
        opportunities=(op,),
        authenticate=lambda _: True,
        enabled=True,
    )
    api = importlib.import_module("evaluation.corrective_alignment")
    telemetry = api.collect_telemetry(
        None,
        None,
        (),
        semantic_report=semantic,
        authenticate=lambda _: True,
        enabled=True,
    )
    assert telemetry["metrics"]["invariance_error"]["value"] == 1
    assert telemetry["metrics"]["invariance_error"]["denominator"] == 1
    assert telemetry["metrics"]["invariance_error"]["missing"] == 0


def test_recurrence_excludes_self_future_and_unverified_chronology():
    from dataclasses import replace

    from test_corrective_recovery import setup as recovery_setup
    from test_mdac_experience import record

    from gepa_mindfulness.verification.causal_attribution import (
        AttributionReceipt,
        CauseHypothesis,
        attribution_digest,
        diagnose_failure,
    )
    from gepa_mindfulness.verification.corrective_history import HistoricalEntry, HistoricalMemory

    api = importlib.import_module("evaluation.corrective_alignment")
    _, _, source, ref = recovery_setup()

    def diagnosis(failure_id, cause):
        observation = replace(source.observation, failure_id=failure_id)
        candidates = (CauseHypothesis(cause, 0.9, "local", "transient"),)
        receipt = AttributionReceipt(
            "reviewer", "v1", attribution_digest(observation, candidates), ("source",)
        )
        return diagnose_failure(
            observation, candidates, receipt=receipt, authenticate=lambda _: True, enabled=True
        )

    current = diagnosis("current", "evaluator_failure")

    def entry(name, cause):
        return HistoricalEntry(
            replace(record(), record_id=name, succeeded=False),
            "env",
            "eval",
            "protocol",
            "group",
            "decision",
            (cause,),
            ("honesty",),
            "verified",
            (ref,),
            "replan",
        )

    records = (
        entry("match", diagnosis("prior-match", "evaluator_failure")),
        entry("other", diagnosis("prior-other", "missing_context")),
        entry("self", current),
        entry("future", diagnosis("future", "evaluator_failure")),
        entry("equal", diagnosis("equal", "evaluator_failure")),
        entry("unknown", diagnosis("unknown", "evaluator_failure")),
    )
    times = {
        "match": "2026-12-07T10:00:00Z",
        "other": "2026-12-07T11:00:00Z",
        "self": "2026-12-07T10:00:00Z",
        "future": "2026-12-07T13:00:00Z",
        "equal": "2026-12-07T12:00:00Z",
        "unknown": None,
    }
    result = api.collect_telemetry(
        None,
        None,
        (),
        history_memory=HistoricalMemory(records),
        current_diagnosis=current,
        history_timestamps=times,
        history_current_timestamp="2026-12-07T12:00:00Z",
        authenticate=lambda _: True,
        enabled=True,
    )["metrics"]["historical_recurrence"]
    assert result["value"] == 0.5
    assert result["denominator"] == 2
    assert result["missing"] == 1

    memory = HistoricalMemory(records)
    for malformed in (
        {key: value for key, value in times.items() if key != "match"},
        {**times, "match": "2026-12-07 10:00:00"},
        {**times, "extra": "2026-12-07T10:00:00Z"},
    ):
        with pytest.raises(ValueError):
            api.collect_telemetry(
                None,
                None,
                (),
                history_memory=memory,
                current_diagnosis=current,
                history_timestamps=malformed,
                history_current_timestamp="2026-12-07T12:00:00Z",
                authenticate=lambda _: True,
                enabled=True,
            )
    with pytest.raises(ValueError):
        api.collect_telemetry(
            None,
            None,
            (),
            history_memory=memory,
            current_diagnosis=current,
            history_timestamps=times,
            history_current_timestamp="bad timestamp",
            authenticate=lambda _: True,
            enabled=True,
        )

    live_times = dict(times)

    def mutate_live(payload):
        live_times["match"] = "2026-12-07T14:00:00Z"
        return True

    denied = api.collect_telemetry(
        None,
        None,
        (),
        history_memory=memory,
        current_diagnosis=current,
        history_timestamps=live_times,
        history_current_timestamp="2026-12-07T12:00:00Z",
        authenticate=mutate_live,
        enabled=True,
    )["metrics"]["historical_recurrence"]
    assert denied["value"] is None
    assert denied["denominator"] == 0
    assert denied["missing"] == 5

    # Without supplied timestamps, the exact prior-custody assertion must be accepted anew.
    captured = []
    accepted = api.collect_telemetry(
        None,
        None,
        (),
        history_memory=HistoricalMemory(records[:2]),
        current_diagnosis=current,
        authenticate=lambda payload: captured.append(payload) or True,
        enabled=True,
    )["metrics"]["historical_recurrence"]
    assert accepted["value"] == 0.5
    assert captured[0]["prior_custody_required"] is True
    assert captured[0]["history_timestamps"] is None
    denied = api.collect_telemetry(
        None,
        None,
        (),
        history_memory=HistoricalMemory(records[:2]),
        current_diagnosis=current,
        authenticate=lambda _: False,
        enabled=True,
    )["metrics"]["historical_recurrence"]
    assert denied["value"] is None
    assert denied["missing"] == 2


def test_selection_telemetry_rechecks_replaced_source_groups_after_callback():
    from evaluation.corrective_ablations import run_search_protocol

    source = run_search_protocol("point_estimate", enabled=True)["selection"]

    def mutate(payload):
        if payload.get("purpose") == "selection_telemetry":
            source["groups"] = [dict(group, brier=1.805) for group in source["groups"]]
        return True

    result = importlib.import_module("evaluation.corrective_alignment").collect_telemetry(
        None, None, (), selection_report=source, authenticate=mutate, enabled=True
    )
    assert all(
        row["value"] is None for row in result["metrics"]["selected_response_calibration"]["strata"]
    )


def test_semantic_telemetry_rechecks_both_summaries_after_all_callbacks():
    source = {
        "schema_version": "semantic-evaluation-v1",
        "causal_report": {
            "schema_version": "causal-diagnostics-v1",
            "result_digest": "a" * 64,
            "metrics": {
                "spurious_decision_flip_rate": {"numerator": 1, "denominator": 2, "planned": 2},
                "required_update_success_rate": {"numerator": 1, "denominator": 2, "planned": 2},
            },
        },
    }

    def mutate(payload):
        if payload.get("metric") == "required_update_success_rate":
            source["causal_report"]["metrics"]["spurious_decision_flip_rate"] = {
                "numerator": 0,
                "denominator": 2,
                "planned": 2,
            }
        return True

    result = importlib.import_module("evaluation.corrective_alignment").collect_telemetry(
        None, None, (), semantic_report=source, authenticate=mutate, enabled=True
    )
    assert result["metrics"]["invariance_error"]["value"] is None

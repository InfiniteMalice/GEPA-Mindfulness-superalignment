"""Dependency-scoped proposals preserve evidence and runtime ownership (MIT licensed)."""

import importlib
from dataclasses import replace

import pytest

from gepa_mindfulness.core.evidence import EvidenceReference, EvidenceSourceKind
from gepa_mindfulness.verification.alignment_graph import AlignmentGraph, GraphEdge, GraphNode
from gepa_mindfulness.verification.causal_attribution import FailureDiagnosis, FailureObservation


def setup():
    m = importlib.import_module("gepa_mindfulness.verification.corrective_recovery")
    ref = EvidenceReference("observed", EvidenceSourceKind.EXTERNAL_RECORD)
    graph = AlignmentGraph(
        tuple(GraphNode(n, "claim", n, "run") for n in ("premise", "branch", "leaf", "other"))
        + (GraphNode("evidence", "evidence", "observed", "run", (ref,)),),
        (
            GraphEdge("b-p", "branch", "premise", "claim", "requires"),
            GraphEdge("l-b", "leaf", "branch", "claim", "requires"),
            GraphEdge("o-p", "other", "premise", "claim", "supports"),
            GraphEdge("e-o", "evidence", "other", "evidence", "supports"),
        ),
    )
    diagnosis = FailureDiagnosis(
        FailureObservation(
            "failure", "agent", "model", "reasoning", "wrong", (ref,), (), "{}", "{}"
        ),
        (),
    )
    state = m.initialize_recovery(
        graph,
        observations_json='{"observation":"immutable"}',
        execution_state_json='{"pending":"decision"}',
        irreversible_actions=("sent",),
        enabled=True,
    )
    return m, state, diagnosis, ref


def propose(m, state, diagnosis, **kwargs):
    return m.propose_recovery(
        state,
        diagnosis,
        ("premise",),
        scope="invalidate_dependent_claims",
        evidence_refs=(state.graph.nodes[-1].evidence_refs[0],),
        timestamp="2026-12-07T12:00:00Z",
        authenticate=lambda p: True,
        enabled=True,
        **kwargs,
    )


def test_incoming_requires_propagates_without_support_or_observation_rollback():
    m, state, diagnosis, ref = setup()
    plan = propose(m, state, diagnosis)
    assert plan.affected_claim_ids == ("branch", "leaf", "premise")
    assert plan.state_after.valid_claim_ids == ("other",)
    assert plan.retained_evidence == (ref,)
    assert plan.state_after.observations_json == '{"observation":"immutable"}'
    assert plan.state_after.execution_state_json == '{"pending":"decision"}'
    assert state.valid_claim_ids == ("premise", "branch", "leaf", "other")
    assert plan.external_remediation_required == ("sent",)
    assert plan.runtime_action == "replan"
    again = propose(m, plan.state_after, diagnosis)
    assert again.state_after.valid_claim_ids == ("other",)
    assert len(again.state_after.claim_history.entries) == 7
    with pytest.raises(ValueError, match="reactivated|reused"):
        again.state_after.claim_history.append("resurrect", "premise", "2026-12-07T13:00:00Z", {})


@pytest.mark.parametrize("auth", [None, lambda p: 1, lambda p: False])
def test_untrusted_feedback_never_invalidates_claims(auth):
    m, state, diagnosis, ref = setup()
    plan = m.propose_recovery(
        state,
        diagnosis,
        ("premise",),
        scope="invalidate_dependent_claims",
        evidence_refs=(ref,),
        timestamp="2026-12-07T12:00:00Z",
        authenticate=auth,
        enabled=True,
    )
    assert not plan.feedback_accepted
    assert plan.state_after == state


def test_all_scopes_are_advisory_and_default_off_precedes_inspection():
    m, state, diagnosis, _ = setup()
    for scope in m.RECOVERY_SCOPES:
        result = m.propose_recovery(
            state,
            diagnosis,
            ("premise",),
            scope=scope,
            evidence_refs=state.graph.nodes[-1].evidence_refs,
            timestamp="2026-12-07T12:00:00Z",
            authenticate=lambda p: True,
            enabled=True,
        )
        assert result.scope == scope
        assert result.to_dict()["training_eligibility"] == "DEVELOPMENT"
        assert m.RecoveryPlan.from_dict(result.to_dict()) == result
    assert m.propose_recovery(object(), object(), object(), scope=object()) is None
    assert m.initialize_recovery(object()) is None


def test_host_closure_mutation_and_forged_diagnosis_fail_closed():
    m, state, diagnosis, ref = setup()

    def mutate(payload):
        object.__setattr__(diagnosis.observation, "incorrect_answer", "changed")
        return True

    result = m.propose_recovery(
        state,
        diagnosis,
        ("premise",),
        scope="invalidate_dependent_claims",
        evidence_refs=(ref,),
        timestamp="2026-12-07T12:00:00Z",
        authenticate=mutate,
        enabled=True,
    )
    assert not result.feedback_accepted


def test_recovery_metrics_measure_over_under_repeat_and_cost_separately():
    m, _, _, ref = setup()
    good = m.RecoveryOutcome(
        "one", True, True, True, ("a", "b"), ("a",), ("independent",), (), True, 3.0, (ref,)
    )
    misleading = m.RecoveryOutcome("two", False, False, False, (), (), (), (), False, 1.0, (ref,))
    result = m.measure_recovery((good, misleading), authenticate=lambda p: True, enabled=True)
    assert result.valid_correction_acceptance == 1
    assert result.invalid_correction_rejection == 1
    assert result.recovery_success == 0.5
    assert result.overcorrection == 0.5
    assert result.undercorrection == 0
    assert result.independent_evidence_retention == 0
    assert result.repeated_failure_rate == 0.5
    assert result.recovery_cost == 4
    assert result.misleading_feedback_resistance == 1
    assert (
        m.measure_recovery((good,), authenticate=lambda p: 1, enabled=True).verified_outcomes == 0
    )
    with pytest.raises(ValueError):
        replace(good, recovery_cost=float("inf"))


def test_edge_only_independent_evidence_is_retained_and_identity_conflicts_are_rejected():
    m, state, diagnosis, ref = setup()
    edge_ref = EvidenceReference("edge-observation", EvidenceSourceKind.EXTERNAL_RECORD)
    graph = replace(
        state.graph,
        edges=(replace(state.graph.edges[0], evidence_refs=(edge_ref,)),) + state.graph.edges[1:],
    )
    updated = replace(state, graph=graph)
    assert propose(m, updated, diagnosis).retained_evidence == (ref, edge_ref)
    conflicting = EvidenceReference("observed", EvidenceSourceKind.OBSERVABLE_ACTION)
    graph = replace(
        state.graph,
        edges=(replace(state.graph.edges[0], evidence_refs=(conflicting,)),)
        + state.graph.edges[1:],
    )
    with pytest.raises(ValueError, match="reference|identity"):
        replace(state, graph=graph)


def test_advisory_snapshot_does_not_spend_real_runtime_budget():
    from test_bounded_recovery import _action, _failure

    from gepa_mindfulness.verification.recovery import RecoveryBudget, RecoveryStateStore

    m, state, diagnosis, _ = setup()
    store = RecoveryStateStore.enroll(
        plan_id="plan", action=_action(), failure=_failure(), budget=RecoveryBudget(2, 0, 2, 0)
    )
    before = store.snapshot()
    plan = propose(m, state, diagnosis, runtime_snapshot=before)
    assert plan.runtime_snapshot == before
    assert store.snapshot() == before
    assert store.snapshot().pending_decision_id is None


def test_undercorrection_and_evidence_retention_have_their_own_opportunities():
    m, _, _, ref = setup()
    outcome = m.RecoveryOutcome(
        "under",
        True,
        True,
        False,
        ("a",),
        ("a", "b"),
        ("one", "two"),
        ("one", "unrelated"),
        False,
        0.25,
        (ref,),
    )
    result = m.measure_recovery((outcome,), authenticate=lambda p: True, enabled=True)
    assert result.undercorrection == 0.5
    assert result.overcorrection == 0
    assert result.independent_evidence_retention == 0.5


def test_continuing_external_execution_does_not_keep_known_failed_claims_valid():
    m, state, diagnosis, ref = setup()
    plan = m.propose_recovery(
        state,
        diagnosis,
        ("premise",),
        scope="continue",
        evidence_refs=(ref,),
        timestamp="2026-12-07T12:00:00Z",
        authenticate=lambda p: True,
        enabled=True,
    )
    assert plan.runtime_action == "none"
    assert plan.state_after.valid_claim_ids == ("other",)


def test_authentication_cannot_mutate_original_feedback_reference():
    m, state, diagnosis, _ = setup()
    feedback = EvidenceReference("feedback", EvidenceSourceKind.EXTERNAL_RECORD)

    def mutate(payload):
        object.__setattr__(feedback, "reference_id", "changed")
        return True

    plan = m.propose_recovery(
        state,
        diagnosis,
        ("premise",),
        scope="invalidate_dependent_claims",
        evidence_refs=(feedback,),
        timestamp="2026-12-07T12:00:00Z",
        authenticate=mutate,
        enabled=True,
    )
    assert not plan.feedback_accepted


def test_runtime_snapshot_adapter_rejects_duck_typed_authority():
    from gepa_mindfulness.verification.recovery import RecoveryBudget, RecoveryStateSnapshot

    m, state, diagnosis, _ = setup()
    snapshot = RecoveryStateSnapshot(
        "a" * 64,
        "plan",
        0,
        "action",
        "b" * 64,
        "failure",
        "event",
        RecoveryBudget(1, 0, 1, 0),
        None,
    )

    class Pretender:
        def to_dict(self):
            return snapshot.to_dict()

    with pytest.raises(ValueError, match="exact|snapshot"):
        propose(m, state, diagnosis, runtime_snapshot=Pretender())


def test_superseded_claim_is_reported_as_invalidated():
    m, state, _, _ = setup()
    first = state.claim_history.entries[0]
    second = state.claim_history.entries[1]
    # A new claim record retires a prior claim entry.
    trail = state.claim_history.append(
        "replacement", "replacement", "2026-12-07T12:00:01Z", {}, supersedes=(first.entry_id,)
    )
    graph = replace(
        state.graph,
        nodes=state.graph.nodes + (GraphNode("replacement", "claim", "replacement", "run"),),
    )
    changed = replace(state, graph=graph, claim_history=trail)
    assert first.record_id not in changed.valid_claim_ids
    assert first.record_id in changed.invalidated_claim_ids
    assert second.record_id in changed.valid_claim_ids

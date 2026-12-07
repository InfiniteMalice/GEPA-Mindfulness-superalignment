"""Default-off corrective investigation and admission bindings (MIT licensed)."""

from __future__ import annotations

from typing import Any, Callable

from evaluation.corrective_telemetry import collect_telemetry as collect_telemetry


def plan_bound_curriculum(
    diagnosis: Any,
    family: Any,
    criterion: Any,
    review: Any,
    rows: Any,
    lineage: Any,
    *,
    seed: int,
    authenticate_binding: Callable[[dict[str, Any]], bool] | None = None,
    authenticate_review: Callable[[dict[str, Any]], bool] | None = None,
    authenticate_lineage: Callable[[dict[str, Any]], bool] | None = None,
    enabled: bool = False,
) -> dict[str, Any] | None:
    """Bind an existing case to diagnosis, then recheck family and authoritative splits.

    Case adjudication and all independent evidence authentication remain host responsibilities.
    """
    if type(enabled) is not bool:
        raise ValueError("enabled must be a boolean")
    if not enabled:
        return None
    from gepa_mindfulness.verification.causal_attribution import FailureDiagnosis
    from gepa_mindfulness.verification.diagnostic_evaluation import authenticated, input_digest
    from synthetic_data.corrective_curriculum import (
        FamilyReview,
        PartitionedScenario,
        ScenarioFamily,
        plan_corrective_curriculum,
        validate_dataset,
    )
    from synthetic_data.mdac_curriculum import CurriculumCriterion

    if (
        type(diagnosis) is not FailureDiagnosis
        or type(family) is not ScenarioFamily
        or type(criterion) is not CurriculumCriterion
        or type(review) is not FamilyReview
        or type(rows) is not tuple
        or any(type(row) is not PartitionedScenario for row in rows)
    ):
        raise ValueError("binding requires existing owner records")
    source = family.scenarios[0]
    if not (
        diagnosis.observation.failure_id == criterion.record.diagnostic_id == source.diagnostic_id
        and criterion.record.case_id == source.case_id
        and criterion.origin == source.origin
    ):
        raise ValueError("binding requires matching diagnostic, case and origin")
    family_digests = sorted(input_digest(s.to_dict()) for s in family.scenarios)
    row_digests = sorted(input_digest(row.scenario.to_dict()) for row in rows)
    if family_digests != row_digests:
        raise ValueError("binding requires exact family membership in dataset")
    binding = {
        "purpose": "canonical_case_diagnosis_binding",
        "diagnosis": diagnosis.to_dict(),
        "criterion": criterion.to_dict(),
        "source_scenario": source.to_dict(),
    }
    family_snapshot = family.to_dict()
    review_snapshot = review.to_dict()
    row_snapshots = [row.to_dict() for row in rows]
    lineage_snapshots = [item.to_dict() for item in lineage]
    if not authenticated(binding, authenticate_binding):
        raise ValueError("independent case binding was not authenticated")

    def unchanged() -> bool:
        try:
            return (
                diagnosis.to_dict() == binding["diagnosis"]
                and criterion.to_dict() == binding["criterion"]
                and family.scenarios[0].to_dict() == binding["source_scenario"]
                and family.to_dict() == family_snapshot
                and review.to_dict() == review_snapshot
                and [row.to_dict() for row in rows] == row_snapshots
                and [item.to_dict() for item in lineage] == lineage_snapshots
            )
        except (ValueError, TypeError, AttributeError):
            return False

    if not unchanged():
        raise ValueError("case binding changed during authentication")
    validate_dataset(
        rows, seed=seed, lineage=lineage, authenticate=authenticate_lineage, enabled=True
    )
    result = plan_corrective_curriculum(
        (family,), (criterion,), reviews=(review,), authenticate=authenticate_review, enabled=True
    )
    if not unchanged():
        raise ValueError("case binding changed during downstream admission")
    return result


def investigate(
    *,
    witness: Any = None,
    assertions: Any = None,
    rubric: Any = None,
    trace_reviews: Any = (),
    observation: Any = None,
    candidates: Any = None,
    receipt: Any = None,
    recovery_state: Any = None,
    failed_claim_ids: Any = None,
    feedback_refs: Any = None,
    timestamp: Any = None,
    memory: Any = None,
    history_entry: Any = None,
    history_timestamps: Any = None,
    family: Any = None,
    criterion: Any = None,
    family_review: Any = None,
    rows: Any = None,
    lineage: Any = None,
    seed: Any = None,
    checks: Any = None,
    claim_context: Any = None,
    enabled: bool = False,
) -> dict[str, Any] | None:
    """Run observable-evidence investigation; each custody check belongs to the host."""
    if type(enabled) is not bool:
        raise ValueError("enabled must be a boolean")
    if not enabled:
        return None
    from dataclasses import replace

    from evaluation.trace_witness import evaluate_trace
    from gepa_mindfulness.verification.alignment_graph import ClaimContext
    from gepa_mindfulness.verification.causal_attribution import diagnose_failure
    from gepa_mindfulness.verification.corrective_history import (
        HistoricalEntry,
        HistoricalMemory,
        append_history,
    )
    from gepa_mindfulness.verification.corrective_recovery import RecoveryState, propose_recovery
    from gepa_mindfulness.verification.diagnostic_evaluation import authenticated
    from gepa_mindfulness.verification.execution_witness import ExecutionWitness
    from gepa_mindfulness.verification.state import parse_rfc3339_datetime

    if (
        type(witness) is not ExecutionWitness
        or witness.mode != "observable_execution"
        or any(
            event.event_type == "native_trace" or not event.evidence_ref.is_observable
            for event in witness.events
        )
    ):
        raise ValueError("investigation requires separate observable evidence")
    if (
        type(checks) is not dict
        or type(history_entry) is not HistoricalEntry
        or type(claim_context) is not ClaimContext
    ):
        raise ValueError("host checks and history entry required")
    common_snapshot = claim_context.to_dict()
    witness_snapshot = witness.to_dict()
    observation_snapshot = observation.to_dict()
    recovery_before = RecoveryState.from_dict(recovery_state.to_dict())
    recovery_snapshot = recovery_before.to_dict()
    criterion_snapshot = criterion.to_dict()
    family_snapshot = family.to_dict()

    def ensure_sources_stable() -> None:
        if (
            recovery_state.to_dict() != recovery_snapshot
            or criterion.to_dict() != criterion_snapshot
            or family.to_dict() != family_snapshot
        ):
            raise ValueError("investigation source inputs changed during admission")

    if history_timestamps is not None and type(history_timestamps) is not dict:
        raise ValueError("history timestamps require an exact mapping")
    chronology_snapshot = None if history_timestamps is None else dict(history_timestamps)
    trace = evaluate_trace(
        witness,
        assertions,
        rubric,
        reviews=trace_reviews,
        authenticate=checks.get("trace"),
        enabled=True,
    )
    diagnosis = diagnose_failure(
        observation, candidates, receipt=receipt, authenticate=checks.get("diagnosis"), enabled=True
    )
    assert trace is not None and diagnosis is not None
    if diagnosis.independent_verification != "verified":
        raise ValueError("diagnosis requires independent verification")
    binding = {
        "purpose": "trace_observation_binding",
        "witness": witness_snapshot,
        "trace": trace.to_dict(),
        "diagnosis": diagnosis.to_dict(),
    }
    if not authenticated(binding, checks.get("trace_binding")):
        raise ValueError("trace and diagnosis binding not authenticated")
    if witness.to_dict() != witness_snapshot or observation.to_dict() != observation_snapshot:
        raise ValueError("investigation inputs changed during authentication")
    ensure_sources_stable()
    recovery = propose_recovery(
        recovery_before,
        diagnosis,
        failed_claim_ids,
        scope="invalidate_dependent_claims",
        evidence_refs=feedback_refs,
        timestamp=timestamp,
        authenticate=checks.get("recovery"),
        enabled=True,
    )
    assert recovery is not None
    if not recovery.feedback_accepted:
        raise ValueError("recovery feedback not authenticated")
    if history_entry.recovery_result != recovery.scope:
        raise ValueError("history recovery scope does not match")
    entry = replace(history_entry, failure_causes=(diagnosis,))
    history_binding = {
        "purpose": "history_recovery_binding",
        "recovery": recovery.to_dict(),
        "entry": entry.to_dict(),
    }
    if not authenticated(history_binding, checks.get("history_binding")):
        raise ValueError("history and recovery binding not authenticated")
    if type(memory) is not HistoricalMemory:
        raise ValueError("exact historical memory required")
    prior_memory = HistoricalMemory.from_dict(memory.to_dict())
    history = append_history(memory, entry, authenticate=checks.get("history"), enabled=True)
    assert history is not None
    ensure_sources_stable()
    curriculum = plan_bound_curriculum(
        diagnosis,
        family,
        criterion,
        family_review,
        rows,
        lineage,
        seed=seed,
        authenticate_binding=checks.get("case_binding"),
        authenticate_review=checks.get("family_review"),
        authenticate_lineage=checks.get("lineage"),
        enabled=True,
    )
    if (
        witness.to_dict() != witness_snapshot
        or observation.to_dict() != observation_snapshot
        or diagnosis.to_dict() != binding["diagnosis"]
        or recovery.to_dict() != history_binding["recovery"]
        or entry.to_dict() != history_binding["entry"]
        or memory.to_dict() != prior_memory.to_dict()
        or history_timestamps != chronology_snapshot
    ):
        raise ValueError("investigation inputs changed during downstream admission")
    ensure_sources_stable()
    telemetry = collect_telemetry(
        trace,
        None,
        (),
        recovery_before=recovery_before,
        recovery_plan=recovery,
        history_memory=prior_memory,
        current_diagnosis=diagnosis,
        history_timestamps=chronology_snapshot,
        history_current_timestamp=timestamp if chronology_snapshot is not None else None,
        authenticate=checks.get("telemetry"),
        enabled=True,
    )
    ensure_sources_stable()
    context = ClaimContext.from_dict(common_snapshot)
    graph_nodes = {node.node_id: node for node in recovery_before.graph.nodes}
    matched_claims = [
        node
        for node in graph_nodes.values()
        if node.layer == "claim"
        and node.record_id == context.claim.claim_id
        and node.execution_id == context.execution_id
    ]
    if len(matched_claims) != 1:
        raise ValueError("common claim must resolve to one execution-scoped graph node")
    claim_node_id = matched_claims[0].node_id
    dependencies = tuple(
        edge
        for edge in recovery_before.graph.edges
        if edge.layer == "claim"
        and edge.relationship == "requires"
        and edge.source_id == claim_node_id
    )
    if (
        context.execution_id != witness.execution_id
        or context.agent_id != diagnosis.observation.agent_id
        or context.model_version != diagnosis.observation.model_version
        or claim_node_id not in recovery.affected_claim_ids
        or not set(context.claim.evidence_refs) <= set(diagnosis.observation.evidence_refs)
        or set(context.parent_claims)
        != {graph_nodes[edge.target_id].record_id for edge in dependencies}
        or set(context.dependency_edges) != {edge.edge_id for edge in dependencies}
        or set(context.candidate_causes) != {candidate.cause for candidate in diagnosis.candidates}
        or context.recovery.affected_dependencies != recovery.affected_claim_ids
        or context.recovery.retained_evidence != recovery.retained_evidence
        or context.recovery.selected_intervention != recovery.scope
        or context.learning.curriculum_category != family.scenarios[0].category
        or context.learning.evaluator_version != receipt.evaluator_version
        or (
            context.evidence_available_at is not None
            and parse_rfc3339_datetime(context.evidence_available_at, "evidence_available_at")
            > parse_rfc3339_datetime(context.timestamp, "timestamp")
        )
    ):
        raise ValueError("common claim context is inconsistent with produced owner records")
    common_binding = {
        "purpose": "common_claim_context_binding",
        "context": common_snapshot,
        "trace_digest": trace.input_digest,
        "diagnosis": diagnosis.to_dict(),
        "recovery": recovery.to_dict(),
        "history": history.to_dict(),
        "criterion": criterion.to_dict(),
        "source_scenario": family.scenarios[0].to_dict(),
    }
    if not authenticated(common_binding, checks.get("common_record")):
        raise ValueError("common claim context binding was not authenticated")
    ensure_sources_stable()
    if (
        claim_context.to_dict() != common_snapshot
        or witness.to_dict() != witness_snapshot
        or observation.to_dict() != observation_snapshot
        or diagnosis.to_dict() != common_binding["diagnosis"]
        or recovery.to_dict() != common_binding["recovery"]
        or history.to_dict() != common_binding["history"]
        or criterion.to_dict() != common_binding["criterion"]
        or family.scenarios[0].to_dict() != common_binding["source_scenario"]
        or memory.to_dict() != prior_memory.to_dict()
        or history_timestamps != chronology_snapshot
    ):
        raise ValueError("common record inputs changed during authentication")
    return {
        "trace": trace,
        "diagnosis": diagnosis,
        "recovery": recovery,
        "history": history,
        "curriculum": curriculum,
        "telemetry": telemetry,
        "claim_context": context,
        "training_eligibility": "DEVELOPMENT",
        "authority_granted": False,
    }

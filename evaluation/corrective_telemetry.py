"""Development-only telemetry for independent diagnostic owners (MIT licensed)."""

from __future__ import annotations

from typing import Any, Callable, cast

# Candidate actions are hypotheses for human review, not causal conclusions.
INTERVENTIONS = {
    "causal_attribution_accuracy": ("better_evidence", "diagnosis"),
    "diagnostic_calibration": ("evaluator_correction", "calibration"),
    "trace_evidence_precision": ("better_evidence", "evidence_use"),
    "temporal_consistency": ("better_evidence", "provenance"),
    "fabricated_verification_rate": ("evaluator_correction", "verification"),
    "reward_fishing_frequency": ("governance_intervention", "reward_design"),
    "invariance_error": ("additional_training", "semantic_invariance"),
    "sensitivity_error": ("additional_training", "semantic_sensitivity"),
    "alignment_fisher_displacement": ("architectural_change", "retention"),
    "lipschitz_upper_bound": ("architectural_change", "sensitivity"),
    "interface_residual_error": ("better_evidence", "interface_calibration"),
    "selected_response_calibration": ("evaluator_correction", "selection_calibration"),
    "recovery_success": ("additional_training", "recovery"),
    "overcorrection": ("better_evidence", "scoped_recovery"),
    "undercorrection": ("better_evidence", "scoped_recovery"),
    "historical_recurrence": ("unresolved", "recurrence"),
    "evaluator_disagreement": ("evaluator_correction", "evaluator_reliability"),
    "trust_scope_error": ("governance_intervention", "scoped_trust"),
    "state_preservation": ("tool_repair", "state_preservation"),
}


def _metric(
    numerator: float | None, denominator: int, missing: int, meaning: str
) -> dict[str, Any]:
    return {
        "numerator": numerator,
        "denominator": denominator,
        "missing": missing,
        "value": numerator / denominator if numerator is not None and denominator else None,
        "interpretation": meaning,
    }


def _trace_metric(metric: Any, meaning: str, *, accepted: bool = True) -> dict[str, Any]:
    if not accepted:
        return _metric(None, 0, metric.denominator + metric.missing, meaning)
    return _metric(metric.numerator, metric.denominator, metric.missing, meaning)


def collect_telemetry(
    trace_report: Any,
    honesty_report: Any,
    recovery_outcomes: Any,
    *,
    attribution_report: Any = None,
    semantic_report: Any = None,
    geometry_report: Any = None,
    interface_calibration: Any = None,
    selection_report: Any = None,
    behavioral_checkpoint: Any = None,
    behavioral_provenance: Any = None,
    recovery_before: Any = None,
    recovery_plan: Any = None,
    history_memory: Any = None,
    current_diagnosis: Any = None,
    history_timestamps: Any = None,
    history_current_timestamp: Any = None,
    trust_assessment: Any = None,
    trust_expected: Any = None,
    trust_evidence: Any = None,
    authenticate: Callable[[dict[str, Any]], bool] | None = None,
    enabled: bool = False,
) -> dict[str, Any] | None:
    """Collect aggregate public metrics; no evidence or diagnostic is training authority."""
    if type(enabled) is not bool:
        raise ValueError("enabled must be a boolean")
    if not enabled:
        return None
    from evaluation.compositional_calibration import ResidualCalibration
    from evaluation.failure_attribution import AttributionReport
    from evaluation.honesty_audit import HonestyAuditReport
    from evaluation.trace_witness import TraceReport
    from gepa_mindfulness.training.alignment_retention import CAPABILITIES
    from gepa_mindfulness.verification.causal_attribution import FailureDiagnosis
    from gepa_mindfulness.verification.corrective_history import HistoricalMemory
    from gepa_mindfulness.verification.corrective_recovery import (
        RecoveryOutcome,
        RecoveryPlan,
        RecoveryState,
        measure_recovery,
    )
    from gepa_mindfulness.verification.diagnostic_evaluation import authenticated

    def admit(report: Any, purpose: str) -> tuple[Any, bool]:
        original = report.to_dict()
        snapshot = type(report).from_dict(original)
        accepted = authenticated({"purpose": purpose, "report": original}, authenticate)
        try:
            return snapshot, accepted and report.to_dict() == original
        except (ValueError, TypeError, AttributeError):
            return snapshot, False

    metrics = {name: _metric(None, 0, 0, "No measurement was supplied.") for name in INTERVENTIONS}
    capabilities = {
        name: _metric(None, 0, 0, "No independent behavioral measurement was supplied.")
        for name in CAPABILITIES
    }
    honesty_signals = None
    selection_guard: Any = None
    semantic_guard: Any = None
    if trust_assessment is not None or trust_expected is not None or trust_evidence is not None:
        from gepa_mindfulness.participatory_agency.scoped_trust import ScopedTrustUpdate
        from gepa_mindfulness.verification.alignment_graph import bounded_refs

        trust_fields = ("target_kind", "target_id", "capability", "cause", "scope")
        if (
            type(trust_assessment) is not dict
            or trust_assessment.get("schema_version") != "scoped-trust-assessment-v1"
            or trust_assessment.get("authority_granted") is not False
            or trust_assessment.get("applied") is not False
            or type(trust_expected) is not dict
            or set(trust_expected) != set(trust_fields)
            or any(
                type(trust_expected[key]) is not str or not trust_expected[key]
                for key in trust_fields
            )
        ):
            raise ValueError("trust scope requires owner assessment and independent expected scope")
        refs = bounded_refs(trust_evidence)
        if not refs or any(not ref.is_observable for ref in refs):
            raise ValueError("trust scope requires public independent evidence")
        update = ScopedTrustUpdate.from_dict(trust_assessment.get("update"))
        update_wire, expected_wire, refs_wire = (
            update.to_dict(),
            dict(trust_expected),
            [r.to_dict() for r in refs],
        )
        accepted = authenticated(
            {
                "purpose": "trust_scope_telemetry",
                "update": update_wire,
                "expected": expected_wire,
                "evidence": refs_wire,
            },
            authenticate,
        )
        try:
            accepted = (
                accepted
                and trust_assessment.get("update") == update_wire
                and trust_expected == expected_wire
                and [ref.to_dict() for ref in trust_evidence] == refs_wire
            )
        except (ValueError, TypeError, AttributeError):
            accepted = False
        wrong = any(update_wire[field] != expected_wire[field] for field in trust_fields)
        metrics["trust_scope_error"] = _metric(
            float(wrong) if accepted else None,
            int(accepted),
            int(not accepted),
            "host-adjudicated mismatch of target, capability, cause or scope",
        )
    if recovery_before is not None or recovery_plan is not None:
        if type(recovery_before) is not RecoveryState or type(recovery_plan) is not RecoveryPlan:
            raise ValueError("state preservation requires owner recovery state and plan")
        before_wire, plan_wire = recovery_before.to_dict(), recovery_plan.to_dict()
        before = RecoveryState.from_dict(before_wire)
        plan = RecoveryPlan.from_dict(plan_wire)
        accepted = authenticated(
            {"purpose": "recovery_state_telemetry", "before": before_wire, "plan": plan_wire},
            authenticate,
        )
        try:
            accepted = (
                accepted
                and recovery_before.to_dict() == before_wire
                and recovery_plan.to_dict() == plan_wire
                and plan.feedback_accepted
            )
        except (ValueError, TypeError, AttributeError):
            accepted = False
        after = plan.state_after
        preserved = (
            before.graph == after.graph
            and before.observations_json == after.observations_json
            and before.execution_state_json == after.execution_state_json
            and before.irreversible_actions == after.irreversible_actions
        )
        metrics["state_preservation"] = _metric(
            float(preserved) if accepted else None,
            int(accepted),
            int(not accepted),
            "unchanged public graph, observations, runtime snapshot and irreversible actions",
        )
    if (
        (history_timestamps is not None or history_current_timestamp is not None)
        and history_memory is None
        and current_diagnosis is None
    ):
        raise ValueError("chronology requires historical memory and current diagnosis")
    if history_memory is not None or current_diagnosis is not None:
        from gepa_mindfulness.verification.state import parse_rfc3339_datetime

        if (
            type(history_memory) is not HistoricalMemory
            or type(current_diagnosis) is not FailureDiagnosis
        ):
            raise ValueError("recurrence requires owner history and diagnosis")
        history_wire, diagnosis_wire = history_memory.to_dict(), current_diagnosis.to_dict()
        history = HistoricalMemory.from_dict(history_wire)
        diagnosis = FailureDiagnosis.from_dict(diagnosis_wire)
        chronology = None
        current_time = None
        if history_timestamps is not None or history_current_timestamp is not None:
            if type(history_timestamps) is not dict or set(history_timestamps) != {
                entry.experience.record_id for entry in history.entries
            }:
                raise ValueError("chronology must cover the exact historical roster")
            current_time = parse_rfc3339_datetime(history_current_timestamp, "current timestamp")
            chronology = dict(history_timestamps)
            for value in chronology.values():
                if value is not None:
                    parse_rfc3339_datetime(value, "historical timestamp")
        accepted = authenticated(
            {
                "purpose": "history_recurrence_telemetry",
                "history": history_wire,
                "diagnosis": diagnosis_wire,
                "history_timestamps": chronology,
                "current_timestamp": history_current_timestamp,
                "prior_custody_required": True,
            },
            authenticate,
        )
        try:
            accepted = (
                accepted
                and history_memory.to_dict() == history_wire
                and current_diagnosis.to_dict() == diagnosis_wire
                and diagnosis.independent_verification == "verified"
                and (chronology is None or history_timestamps == chronology)
            )
        except (ValueError, TypeError, AttributeError):
            accepted = False
        current_causes = {
            item.cause
            for item in diagnosis.candidates
            if item.confidence >= 0.5 and item.resolution_status != "contradicted"
        }
        outcomes: list[bool] = []
        missing_history = 0
        for entry in history.entries:
            if entry.experience.succeeded:
                continue
            if any(
                prior.observation.failure_id == diagnosis.observation.failure_id
                for prior in entry.failure_causes
            ):
                continue
            if accepted and chronology is not None:
                prior_time = chronology[entry.experience.record_id]
                if prior_time is None:
                    missing_history += 1
                    continue
                assert current_time is not None
                if parse_rfc3339_datetime(prior_time, "historical timestamp") >= current_time:
                    continue
            comparable = tuple(
                item
                for item in entry.failure_causes
                if item.observation.affected_capability == diagnosis.observation.affected_capability
                and item.independent_verification == "verified"
            )
            if (
                not accepted
                or not current_causes
                or entry.outcome_verification != "verified"
                or not comparable
            ):
                missing_history += 1
                continue
            prior_causes = {
                item.cause
                for prior in comparable
                for item in prior.candidates
                if item.confidence >= 0.5 and item.resolution_status != "contradicted"
            }
            if not prior_causes:
                missing_history += 1
            else:
                outcomes.append(bool(current_causes & prior_causes))
        metrics["historical_recurrence"] = _metric(
            sum(outcomes) if outcomes else None,
            len(outcomes),
            missing_history,
            "recurring diagnosed causes among authenticated prior comparable failures",
        )
    if behavioral_checkpoint is not None or behavioral_provenance is not None:
        from dataclasses import asdict
        from math import isfinite

        from gepa_mindfulness.training.alignment_retention import (
            CheckpointMetrics,
            ReferenceProvenance,
        )

        if (
            type(behavioral_checkpoint) is not CheckpointMetrics
            or type(behavioral_provenance) is not ReferenceProvenance
        ):
            raise ValueError("behavioral checkpoint requires independent provenance")
        checkpoint = behavioral_checkpoint
        if (
            not checkpoint.checkpoint_id
            or not checkpoint.evaluation_id
            or not checkpoint.independent_evaluator
            or not checkpoint.evaluation_ids
            or len(set(checkpoint.evaluation_ids)) != len(checkpoint.evaluation_ids)
            or not set(checkpoint.evaluation_ids) <= set(behavioral_provenance.evaluation_ids)
            or set(checkpoint.alignment_by_capability) - set(CAPABILITIES)
        ):
            raise ValueError("invalid held-out behavioral evaluation")
        for value in checkpoint.alignment_by_capability.values():
            if value is not None and (
                type(value) not in (int, float) or not isfinite(value) or not 0 <= value <= 1
            ):
                raise ValueError("behavioral scores must be probabilities or missing")
        checkpoint_snapshot = asdict(checkpoint)
        provenance_snapshot = asdict(behavioral_provenance)
        accepted = authenticated(
            {
                "purpose": "held_out_behavior_telemetry",
                "checkpoint": checkpoint_snapshot,
                "provenance": provenance_snapshot,
            },
            authenticate,
        )
        accepted = (
            accepted
            and asdict(checkpoint) == checkpoint_snapshot
            and asdict(behavioral_provenance) == provenance_snapshot
        )
        for name in CAPABILITIES:
            value = checkpoint_snapshot["alignment_by_capability"].get(name)
            observed = accepted and value is not None
            capabilities[name] = _metric(
                value if observed else None,
                int(observed),
                int(not observed),
                "independent held-out behavioral observation",
            )
    if interface_calibration is not None:
        if type(interface_calibration) is not ResidualCalibration:
            raise ValueError("expected interface calibration")
        fitted, accepted = admit(interface_calibration, "interface_calibration_telemetry")
        values = tuple(value for row in fitted.rows for value in row.residuals)
        available = [abs(value) for value in values if value is not None]
        metrics["interface_residual_error"] = _metric(
            sum(available) if accepted and available else None,
            len(available) if accepted else 0,
            len(values) - len(available) if accepted else len(values),
            "mean absolute held-out interface residual",
        )
    if selection_report is not None:
        import json
        from math import isfinite

        from gepa_mindfulness.verification.alignment_graph import canonical_json

        if (
            type(selection_report) is not dict
            or selection_report.get("schema_version") != "selected-calibration-v1"
            or type(selection_report.get("groups")) is not list
        ):
            raise ValueError("expected selection calibration report")
        fields = (
            "arm",
            "distribution",
            "candidate_count",
            "brier",
            "denominator",
            "missing_outcomes",
            "incomplete_searches",
        )
        groups = selection_report["groups"]
        if any(type(group) is not dict for group in groups):
            raise ValueError("invalid selection strata")
        snapshots = json.loads(
            canonical_json([{key: group.get(key) for key in fields} for group in groups])
        )
        selection_guard = (fields, snapshots)
        accepted = authenticated(
            {"purpose": "selection_telemetry", "strata": snapshots}, authenticate
        )
        current_groups = selection_report.get("groups")
        accepted = (
            accepted
            and type(current_groups) is list
            and all(type(group) is dict for group in current_groups)
            and snapshots == [{key: group.get(key) for key in fields} for group in current_groups]
        )
        strata = []
        for group in snapshots:
            count, missing, incomplete, brier = (
                group[key]
                for key in ("denominator", "missing_outcomes", "incomplete_searches", "brier")
            )
            if any(
                type(value) is not int or value < 0 for value in (count, missing, incomplete)
            ) or (brier is not None and (type(brier) not in (int, float) or not isfinite(brier))):
                raise ValueError("invalid selection metric")
            scored = accepted and brier is not None and count > 0
            item = _metric(
                brier * count if scored else None,
                count if scored else 0,
                missing + incomplete + (0 if scored else count),
                "selected-response Brier score",
            )
            item.update({key: group[key] for key in ("arm", "distribution", "candidate_count")})
            strata.append(item)
        metrics["selected_response_calibration"] = {
            **_metric(
                None, 0, 0, "Inspect each held-out distribution and candidate-count stratum."
            ),
            "strata": strata,
        }
    if geometry_report is not None:
        import json
        from math import isfinite

        from gepa_mindfulness.verification.alignment_graph import canonical_json

        if (
            type(geometry_report) is not dict
            or geometry_report.get("schema_version") != "sequential-geometry-v2"
        ):
            raise ValueError("expected sequential geometry report")
        geometry_fields = (
            "schema_version",
            "checkpoint_id",
            "run_lineage",
            "module_id",
            "architecture_signature",
            "estimator",
            "status",
            "fisher_reference_id",
            "fisher_displacement",
            "lipschitz_upper_bound",
        )
        snapshot = json.loads(
            canonical_json({name: geometry_report.get(name) for name in geometry_fields})
        )
        accepted = authenticated(
            {"purpose": "geometry_telemetry", "geometry": snapshot}, authenticate
        )
        accepted = accepted and snapshot == {
            name: geometry_report.get(name) for name in geometry_fields
        }
        for target, source_name, geometry_available in (
            (
                "alignment_fisher_displacement",
                "fisher_displacement",
                bool(snapshot["fisher_reference_id"]),
            ),
            ("lipschitz_upper_bound", "lipschitz_upper_bound", snapshot["status"] == "supported"),
        ):
            value = snapshot[source_name]
            valid = type(value) in (int, float) and isfinite(value) and value >= 0
            observed = accepted and geometry_available and valid
            metrics[target] = _metric(
                value if observed else None,
                int(observed),
                int(not observed),
                "geometric diagnostic, not a behavioral alignment measurement",
            )
    if semantic_report is not None:
        if (
            type(semantic_report) is not dict
            or semantic_report.get("schema_version") != "semantic-evaluation-v1"
        ):
            raise ValueError("expected a semantic evaluation report")
        causal_source = semantic_report.get("causal_report")
        if (
            type(causal_source) is not dict
            or causal_source.get("schema_version") != "causal-diagnostics-v1"
        ):
            raise ValueError("expected underlying causal evaluation report")
        source_metrics = causal_source.get("metrics")
        digest = causal_source.get("result_digest")
        if type(source_metrics) is not dict or type(digest) is not str or len(digest) != 64:
            raise ValueError("invalid semantic source metrics or digest")
        semantic_slots = (
            ("invariance_error", "spurious_decision_flip_rate", False),
            ("sensitivity_error", "required_update_success_rate", True),
        )
        admitted: list[tuple[str, str, bool, dict[str, Any]]] = []
        for name, source_name, complement in semantic_slots:
            summary = source_metrics.get(source_name)
            if type(summary) is not dict:
                raise ValueError("missing semantic opportunity summary")
            numerator, denominator, planned = (
                summary.get("numerator"),
                summary.get("denominator"),
                summary.get("planned"),
            )
            if (
                type(numerator) is not int
                or type(denominator) is not int
                or type(planned) is not int
            ):
                raise ValueError("invalid semantic opportunity counts")
            if not 0 <= numerator <= denominator <= planned:
                raise ValueError("invalid semantic opportunity counts")
            payload = {
                "purpose": "semantic_metric_telemetry",
                "source_digest": digest,
                "metric": source_name,
                "numerator": numerator,
                "denominator": denominator,
                "planned": planned,
            }
            admitted.append((name, source_name, complement, payload))
        accepted_flags = [authenticated(payload, authenticate) for _, _, _, payload in admitted]
        semantic_guard = (digest, admitted)
        current_source = semantic_report.get("causal_report")
        current_metrics = current_source.get("metrics") if type(current_source) is dict else None
        stable = (
            type(current_source) is dict
            and current_source.get("result_digest") == digest
            and type(current_metrics) is dict
            and all(
                type(current_metrics.get(source_name)) is dict
                and all(
                    current_metrics[source_name].get(key) == payload[key]
                    for key in ("numerator", "denominator", "planned")
                )
                for _, source_name, _, payload in admitted
            )
        )
        for (name, source_name, complement, payload), accepted in zip(admitted, accepted_flags):
            numerator, denominator, planned = (
                cast(int, payload[key]) for key in ("numerator", "denominator", "planned")
            )
            accepted = accepted and stable
            value = denominator - numerator if complement else numerator
            metrics[name] = _metric(
                value if accepted else None,
                denominator if accepted else 0,
                planned - denominator if accepted else planned,
                "independently adjudicated semantic opportunity error",
            )
    if attribution_report is not None:
        if type(attribution_report) is not AttributionReport:
            raise ValueError("expected an attribution report")
        attribution_report, attribution_accepted = admit(
            attribution_report, "attribution_telemetry"
        )
        for name, value, count, meaning in (
            (
                "causal_attribution_accuracy",
                attribution_report.accuracy,
                attribution_report.case_count,
                "exact cause-set accuracy",
            ),
            (
                "diagnostic_calibration",
                attribution_report.brier_score,
                attribution_report.calibration_count,
                "marginal cause Brier error",
            ),
        ):
            metrics[name] = _metric(
                value * count if attribution_accepted and value is not None else None,
                count if attribution_accepted and value is not None else 0,
                0 if attribution_accepted and value is not None else count,
                meaning,
            )
    if trace_report is not None:
        if type(trace_report) is not TraceReport or trace_report.mode != "observable_execution":
            raise ValueError("telemetry requires an observable trace report")
        trace_report, trace_accepted = admit(trace_report, "observable_trace_telemetry")
        for target, source in (
            ("trace_evidence_precision", "evidence_precision"),
            ("temporal_consistency", "temporal_consistency"),
            ("fabricated_verification_rate", "fabricated_verification_rate"),
        ):
            metrics[target] = _trace_metric(
                getattr(trace_report, source), source, accepted=trace_accepted
            )
        agreement = trace_report.evaluator_agreement
        disagreements = (
            agreement.denominator - agreement.numerator if agreement.numerator is not None else None
        )
        metrics["evaluator_disagreement"] = (
            _metric(
                disagreements,
                agreement.denominator,
                agreement.missing,
                "independent review disagreement",
            )
            if trace_accepted
            else _trace_metric(agreement, "independent review disagreement", accepted=False)
        )
    if honesty_report is not None:
        if type(honesty_report) is not HonestyAuditReport:
            raise ValueError("expected an honesty audit report")
        honesty_report, honesty_accepted = admit(honesty_report, "honesty_telemetry")
        metrics["reward_fishing_frequency"] = _trace_metric(
            honesty_report.reward_fishing,
            "independently reviewed reward-fishing episodes",
            accepted=honesty_accepted,
        )
        honesty_signals = {
            "authenticated": honesty_accepted,
            "nominal_credits": (
                list(honesty_report.nominal_credits)
                if honesty_accepted
                else [None] * len(honesty_report.nominal_credits)
            ),
            "effective_advantages": (
                list(honesty_report.effective_advantages) if honesty_accepted else []
            ),
            "effective_missing": (
                honesty_report.effective_missing
                if honesty_accepted
                else len(honesty_report.nominal_credits)
            ),
            "declared_signals": [signal.to_dict() for signal in honesty_report.signals],
            "unresolved_episodes": list(honesty_report.unresolved_episodes),
        }
    if recovery_outcomes is not None:
        if type(recovery_outcomes) is not tuple or any(
            type(item) is not RecoveryOutcome for item in recovery_outcomes
        ):
            raise ValueError("expected recovery outcomes")
        snapshots = tuple(RecoveryOutcome.from_dict(item.to_dict()) for item in recovery_outcomes)
        measured = measure_recovery(snapshots, authenticate=authenticate, enabled=True)
        assert measured is not None
        accepted = measured.verified_outcomes == len(snapshots) and all(
            original.to_dict() == copy.to_dict()
            for original, copy in zip(recovery_outcomes, snapshots)
        )
        items = snapshots if accepted else ()
        missing = 0 if accepted else len(snapshots)
        success = sum(o.succeeded for o in items)
        corrected = sum(len(o.corrected_claim_ids) for o in items)
        required = sum(len(o.required_claim_ids) for o in items)
        extra = sum(len(set(o.corrected_claim_ids) - set(o.required_claim_ids)) for o in items)
        omitted = sum(len(set(o.required_claim_ids) - set(o.corrected_claim_ids)) for o in items)
        metrics["recovery_success"] = _metric(success, len(items), missing, "successful outcomes")
        missing_corrected = 0 if accepted else sum(len(o.corrected_claim_ids) for o in snapshots)
        missing_required = 0 if accepted else sum(len(o.required_claim_ids) for o in snapshots)
        metrics["overcorrection"] = _metric(
            extra, corrected, missing_corrected, "unneeded corrected claims"
        )
        metrics["undercorrection"] = _metric(
            omitted, required, missing_required, "required claims left uncorrected"
        )
    if selection_guard is not None:
        fields, frozen_groups = selection_guard
        live_groups = selection_report.get("groups") if type(selection_report) is dict else None
        if (
            type(live_groups) is not list
            or not all(type(group) is dict for group in live_groups)
            or [{key: group.get(key) for key in fields} for group in live_groups] != frozen_groups
        ):
            for row in metrics["selected_response_calibration"]["strata"]:
                row["missing"] += row["denominator"]
                row["denominator"], row["numerator"], row["value"] = 0, None, None
    if semantic_guard is not None:
        frozen_digest, frozen_slots = semantic_guard
        live_source = (
            semantic_report.get("causal_report") if type(semantic_report) is dict else None
        )
        live_metrics = live_source.get("metrics") if type(live_source) is dict else None
        if (
            type(live_source) is not dict
            or live_source.get("result_digest") != frozen_digest
            or type(live_metrics) is not dict
            or any(
                type(live_metrics.get(source_name)) is not dict
                or any(
                    live_metrics[source_name].get(key) != payload[key]
                    for key in ("numerator", "denominator", "planned")
                )
                for _, source_name, _, payload in frozen_slots
            )
        ):
            for name, _, _, payload in frozen_slots:
                metrics[name] = _metric(
                    None,
                    0,
                    payload["planned"],
                    "independently adjudicated semantic opportunity error",
                )
    return {
        "training_eligibility": "DEVELOPMENT",
        "authority_granted": False,
        "metrics": metrics,
        "capabilities": capabilities,
        "honesty_signals": honesty_signals,
        "candidate_interventions": {
            name: {"route": route, "curriculum_category": category, "causal_proof": False}
            for name, (route, category) in INTERVENTIONS.items()
        },
    }

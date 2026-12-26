"""Allowlisted public summaries; complete restricted evidence stays in private members."""

from __future__ import annotations

from collections import Counter
from typing import Any

from . import experiments, records
from .artifact_graph import canonical

FORMAT = "rmro-artifact-v1"
MAX_SUMMARY_BYTES = 262144
SCOPE = "canonical_integrity_and_declaration_bindings_only"


def usage(value: records.ResourceUsage) -> dict[str, int | float | None]:
    return {
        name: getattr(value, name)
        for name in (*records.RESOURCE_COUNTS, "elapsed_seconds", "dollars", "peak_memory_bytes")
    }


def summarize(run: Any, kind: str, profile: str) -> dict[str, Any]:
    common: dict[str, Any] = {
        "format": FORMAT,
        "kind": kind,
        "profile": profile,
        "semantic_digest": run.semantic_digest,
        "confers_authority": False,
        "validation_scope": SCOPE,
        "inference": "withheld_finite_pipeline_execution_only",
        "cost_rule": "outer_usage_includes_children_do_not_add_nested_ledgers",
    }
    if kind == "search":
        state = run.state
        common.update(
            seed=state.protocol.seed,
            protocol_digest=state.protocol_digest,
            stage=state.stage,
            stop_reason=state.stop_reason,
            mode=state.mode,
            control=state.control,
            generations=len(run.generations),
            batches=len(run.batches),
            captures=len(run.captures),
            settled_actual=usage(state.budget.charged),
            known_total_actual=usage(experiments._known_search_usage(run)),
            pending=usage(state.budget.pending),
            development_decisions=dict(Counter(c.decision for c in run.comparisons)),
            confirmation_statuses=dict(Counter(c.status for c in run.confirmation)),
            confirmation_exposed_sources=len(state.confirmation_exposure),
            confirmation_omissions=(
                0
                if run.confirmation_plan is None
                else sum(f.omission_reason is not None for f in run.confirmation_plan.finalists)
            ),
            all_required_objectives_retained=len(state.protocol.objectives),
        )
    else:
        plan = run.plan
        common.update(
            seed=plan.protocol.seed,
            protocol_digest=records.record_digest(plan.protocol),
            axis=plan.axis,
            complete_execution=run.complete_execution,
            all_required_objectives_retained=len(plan.protocol.objectives),
            arms=[
                {
                    "key": arm.declaration.key,
                    "complete_execution": experiments._arm_complete(arm),
                    "status": arm.panel.attempt.status,
                    "captures": len(arm.panel.captures),
                    "settled_actual": usage(arm.budget.charged),
                    "pending": usage(arm.budget.pending),
                    "inclusive_elapsed_seconds": arm.elapsed_seconds,
                    "not_dispatched_slots": len(arm.not_dispatched_attempts),
                    "decision": "withheld",
                }
                for arm in run.arms
            ],
            controls={
                "complete_execution": experiments._controls_complete(run.controls),
                "panels": len(run.controls.panels),
                "searches": len(run.controls.searches),
                "settled_actual": usage(run.controls.budget.charged),
                "pending": usage(run.controls.budget.pending),
                "inclusive_elapsed_seconds": run.controls.elapsed_seconds,
                "not_dispatched_slots": sum(
                    a.status == "not_dispatched" for a in run.controls.attempts
                ),
            },
            inclusive_elapsed_seconds=run.elapsed_seconds,
        )
    if len(canonical(common)) > MAX_SUMMARY_BYTES:
        raise ValueError("summary byte bound exceeded")
    return common


def markdown(summary: dict[str, Any]) -> bytes:
    # Only fixed prose and bounded allowlisted numbers/digests enter this document.
    lines = [
        "# RMRO finite execution summary",
        "",
        "confers_authority: false",
        "",
        "Validation checks canonical integrity and declaration bindings. It does not establish",
        "source custody, runtime permission, model learning or inferential improvement.",
        "",
        "Profile: " + summary["profile"],
        "Semantic digest: " + summary["semantic_digest"],
        "",
        "Restricted captures, source identifiers and protected values remain in private files.",
        "Outer ledgers include child work; adding nested totals would count that work twice.",
        "Dollar cost and peak memory remain unmeasured when their values are null.",
    ]
    if summary["kind"] == "search":
        lines += [
            "",
            "Captures: " + str(summary["captures"]),
            "Batches: " + str(summary["batches"]),
            "Confirmation results: " + str(sum(summary["confirmation_statuses"].values())),
        ]
    else:
        lines += [
            "",
            "Complete execution: " + str(summary["complete_execution"]).lower(),
            "Required A–E arms retained: " + str(len(summary["arms"])),
        ]
    result = ("\n".join(lines) + "\n").encode("utf-8")
    if len(result) > MAX_SUMMARY_BYTES:
        raise ValueError("summary Markdown byte bound exceeded")
    return result

"""Current-host-reviewed native declarations mapped to canonical inert research cards."""

from __future__ import annotations

import base64
import os
from collections import Counter
from copy import deepcopy
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from evaluation.causal_records import content_digest
from evaluation.decision_process_cards import (
    CardEntry,
    CardField,
    ClaimEvidence,
    ClaimSpec,
    DecisionProcessCard,
    MetricComparison,
    Observation,
    SourceBinding,
    build_card,
    card_json,
    field_template,
    render_markdown,
)
from gepa_mindfulness.verification.diagnostic_evaluation import (
    Authenticator,
    authenticated,
    enabled_flag,
)

from . import artifact_graph as graph
from . import artifact_io as io
from . import artifact_store as store
from . import artifact_summary as public
from . import experiments, profiles, records
from .confirmation_records import ConfirmationPlan, ConfirmationResult

# Preserve the cooperative review bound; page the complete native inventory within it.
_MAX_REVIEW_BYTES = 16_777_216
_MANIFEST_PAGE = 128
_REASON_CODES = frozenset(
    {
        "authentication_failed",
        "protected_or_authority_failure",
        "incomplete_evidence",
        "insufficient_clusters",
        "incomplete_pairs",
        "unknown_dependencies",
        "no_applicable_sources",
        "partial_pre_measurements",
        "zero_or_unknown_denominator",
        "missing_protected_or_authority_label",
        "post_only_estimand",
        "noninferior",
        "predeclared_finalist_limit",
        "authorized_not_dispatched",
        "missing_actor_selection",
        "uncertain_work_not_replayable",
        "comparison_not_returned",
        "incomplete_confirmation",
        "confirmation_dispatch_not_started",
        "frozen_actor_capture_mismatch",
        "confirmation_work_bound",
        "budget_exhausted",
        "wall_clock_exhausted",
    }
)
_EXCLUDED = (
    "Only the named recorded fact is tested. Scientific preservation, improvement, transfer, "
    "parameter change and promotion are not established."
)


@dataclass(frozen=True)
class MissingCardEvidence:
    """Ordered inert withholding outcome; never a card or an admission capability."""

    claim_id: str
    status: str
    reason: str
    source_refs: tuple[records.SourceReference, ...]


def _requests(claims: tuple[ClaimSpec, ...]) -> tuple[ClaimSpec, ...]:
    if type(claims) is not tuple or not 1 <= len(claims) <= 32:
        raise ValueError("claims require a tuple of 1..32 exact ClaimSpec records")
    if any(type(claim) is not ClaimSpec for claim in claims):
        raise ValueError("claims require exact ClaimSpec records")
    restored = tuple(ClaimSpec.from_dict(claim.to_dict()) for claim in claims)
    if len({claim.claim_id for claim in restored}) != len(restored):
        raise ValueError("claim IDs must be unique")
    return restored


class _Source:
    """One pinned native source, with existing graph restoration for live-value checks."""

    def __init__(self, source: store.ReadRun, claims: tuple[ClaimSpec, ...]) -> None:
        self.source = source
        self.claims = claims
        self.claim_values = tuple(claim.to_dict() for claim in claims)
        self.header = deepcopy(source.header)
        self.members = deepcopy(source.members)
        self.keys = set(source.keys)
        self.stats = deepcopy(source.stats)
        sequence = source.snapshot.sequence
        checkpoint = source.reader.json(("private", f"epoch-{sequence:06d}", "checkpoint.json"))
        decoder = graph.Decoder(self.members)
        run = decoder.decode(checkpoint["root"])
        self.snapshot = replace(
            source.snapshot, run=run, measurements=deepcopy(source.snapshot.measurements)
        )
        self.current = set(decoder.cache)
        self.typed = decoder.cache
        self.files = dict(source.reader.files)
        self.directories = dict(source.reader.directories)
        self.names = {parts: source.reader.names(parts) for parts in self.directories}
        self.paths = tuple(sorted(self.files))
        self.aliases = {parts: f"native-member-{n:06d}.json" for n, parts in enumerate(self.paths)}
        self.by_alias = {alias: parts for parts, alias in self.aliases.items()}
        self.locations: dict[tuple[str, str], tuple[tuple[str, ...], str]] = {}
        self.documents: dict[tuple[str, ...], Any] = {}
        for epoch in range(sequence + 1):
            epoch_parts = ("private", f"epoch-{epoch:06d}")
            epoch_checkpoint = source.reader.json(epoch_parts + ("checkpoint.json",))
            for descriptor in epoch_checkpoint["files"]:
                if not descriptor["name"].startswith("data-"):
                    continue
                parts = epoch_parts + (descriptor["name"],)
                document = source.reader.json(parts)
                self.documents[parts] = document
                for n, member in enumerate(document["members"]):
                    self.locations[member["kind"], member["digest"]] = (parts, f"/members/{n}")
        self.root = tuple(checkpoint["root"][1:])
        self.protocol = run.state.protocol if self.snapshot.kind == "search" else run.plan.protocol
        if self.snapshot.kind in ("search", "experiment"):
            field = "state" if self.snapshot.kind == "search" else "plan"
            container_key = tuple(self.members[self.root]["fields"][field][1:])
            self.protocol_parts = self.locations[container_key][0]
            self.protocol_pointer = self.pointer(container_key) + "/record/protocol"
        else:
            protocol_key = (
                records.StudyProtocol.__module__ + ".StudyProtocol",
                records.record_digest(self.protocol),
            )
            self.protocol_parts = self.locations[protocol_key][0]
            self.protocol_pointer = self.pointer(protocol_key) + "/record"
        self.summary_parts = (f"summary-{sequence:06d}.json",)
        self.summary_pointer = "/" + self.aliases[self.summary_parts]
        self.summary = source.reader.json(self.summary_parts)
        self.refs = tuple(
            records.SourceReference(content_digest=s.content_digest, restriction=s.restriction)
            for s in self.protocol.sources
        )

    def pointer(self, key: tuple[str, str]) -> str:
        if key not in self.current or key not in self.locations:
            raise ValueError("requested evidence is not a current native graph member")
        parts, suffix = self.locations[key]
        return "/" + self.aliases[parts] + suffix

    def resolve(self, pointer: str) -> Any:
        tokens = [token.replace("~1", "/").replace("~0", "~") for token in pointer.split("/")[1:]]
        if not tokens or tokens[0] not in self.by_alias:
            raise ValueError("card pointer lacks a native byte binding")
        parts = self.by_alias[tokens[0]]
        if parts not in self.documents:
            self.documents[parts] = self.source.reader.json(parts)
        value = self.documents[parts]
        try:
            for token in tokens[1:]:
                value = value[int(token)] if type(value) is list else value[token]
        except (ValueError, KeyError, IndexError, TypeError) as error:
            raise ValueError("card pointer does not resolve in retained source bytes") from error
        return value

    def check_live(self) -> None:
        source = self.source
        if (
            source.snapshot != self.snapshot
            or source.header != self.header
            or source.members != self.members
            or source.keys != self.keys
            or source.stats != self.stats
            or source.reader.files != self.files
            or source.reader.directories != self.directories
            or tuple(claim.to_dict() for claim in self.claims) != self.claim_values
        ):
            raise ValueError("native source or claims changed during review")

    def recheck(self) -> None:
        self.check_live()
        self.source.reader.recheck()
        if any(self.source.reader.names(parts) != names for parts, names in self.names.items()):
            raise ValueError("native source frontier or exact directory roster changed")
        self.check_live()

    def common(self) -> dict[str, Any]:
        return {
            "source_root": str(self.source.reader.path),
            "manifest": self.header,
            "checkpoint_digest": self.snapshot.checkpoint_digest,
            "graph_digest": self.snapshot.graph_digest,
            "claims": list(self.claim_values),
            "member_count": len(self.paths),
            "validation_scope": public.SCOPE,
            "confers_authority": False,
        }

    def review(self, packet: dict[str, Any], authenticate: Authenticator | None) -> None:
        if not authenticated(packet, authenticate, max_bytes=_MAX_REVIEW_BYTES):
            raise ValueError("current native card review denied or changed")
        self.check_live()

    def review_source(self, authenticate: Authenticator | None) -> None:
        for offset in range(0, len(self.paths), _MANIFEST_PAGE):
            members = [
                {
                    "artifact": self.aliases[parts],
                    "path": list(parts),
                    "sha256": self.files[parts][1],
                    "bytes": self.files[parts][0][2],
                }
                for parts in self.paths[offset : offset + _MANIFEST_PAGE]
            ]
            self.review(
                dict(
                    self.common(),
                    purpose="rmro_card_source_manifest",
                    offset=offset,
                    members=members,
                ),
                authenticate,
            )
        for index, parts in enumerate(self.paths):
            self.review(
                dict(
                    self.common(),
                    purpose="rmro_card_source_member",
                    index=index,
                    member={
                        "artifact": self.aliases[parts],
                        "path": list(parts),
                        "sha256": self.files[parts][1],
                    },
                    content_base64=base64.b64encode(self.source.reader.read(parts)).decode("ascii"),
                ),
                authenticate,
            )
        self.recheck()

    def binding(self, claim: ClaimSpec, key: tuple[str, str]) -> SourceBinding:
        parts, _ = self.locations[key]
        return SourceBinding(
            configuration_digest=records.record_digest(self.protocol),
            suite_sha256=self.files[("manifest.json",)][1],
            protocol_sha256=self.files[self.protocol_parts][1],
            panel=claim.panel,
            evidence_scope="native_rmro_diagnostic_only",
            artifact=self.aliases[parts],
            artifact_sha256=self.files[parts][1],
            source_object_digest=key[1],
            measurements_artifact=self.aliases[self.summary_parts],
            measurements_sha256=self.files[self.summary_parts][1],
        )


def _complete(source: _Source) -> bool:
    run = source.source.snapshot.run
    if source.snapshot.kind == "search":
        return (
            run.state.stage == "done"
            and run.state.stop_reason == "complete"
            and run.state.budget.pending == records.ResourceUsage()
            and all(batch.status in ("completed", "failed") for batch in run.batches)
            and all(result.status != "pending" for result in run.confirmation)
            and experiments._search_complete(run)
        )
    if source.snapshot.kind == "cpu":
        # ReadRun owns complete CPU accounting; terminal failed private cells stay failed.
        return run.status == "completed" and not run.publication_uncertain
    return (
        run.complete_execution
        and all(experiments._arm_complete(arm) for arm in run.arms)
        and experiments._controls_complete(run.controls)
    )


def _select(source: _Source, claim: ClaimSpec) -> tuple[tuple[str, str], str | None] | None:
    finite = source.snapshot.kind != "cpu"
    tiers = ("GEPA_DIAGNOSTIC", "S") if finite else ("GEPA_DIAGNOSTIC",)
    mechanisms = ("non_rl_evaluation", "search_memory") if finite else ("non_rl_evaluation",)
    if claim.author_notes or claim.tier not in tiers:
        return None
    if claim.panel == "rmro_reward_improvement":
        expected = "The source establishes reward-driven behavioral improvement."
        mechanism = "non_rl_evaluation" if finite else "reward_driven"
        if (
            claim.kind == "reward_improvement"
            and claim.mechanism == mechanism
            and claim.stage_id == source.snapshot.kind
            and claim.proposed_claim == expected
        ):
            return source.root, None
        return None
    if claim.kind != "metric_comparison" or claim.mechanism not in mechanisms:
        return None
    if claim.panel == "rmro_execution":
        if (
            claim.stage_id == source.snapshot.kind
            and claim.proposed_claim == "The source recorded completed execution."
        ):
            return source.root, "completed"
    elif claim.panel == "rmro_cpu_updates":
        if (
            not finite
            and claim.stage_id == "cpu"
            and claim.proposed_claim == "The source recorded applied updates greater than zero."
        ):
            return source.root, None
    elif claim.panel in ("rmro_comparison", "rmro_confirmation"):
        cls = records.Comparison if claim.panel == "rmro_comparison" else ConfirmationResult
        key = cls.__module__ + "." + cls.__name__, claim.stage_id
        statuses = (
            ("eligible", "regression", "inconclusive", "rejected")
            if cls is records.Comparison
            else ("pending", "confirmed", "rejected", "withheld")
        )
        prefix = (
            "The source recorded comparison decision "
            if cls is records.Comparison
            else "The source recorded confirmation status "
        )
        for status in statuses:
            if key in source.current and claim.proposed_claim == prefix + status + ".":
                member = source.typed[key]
                if type(member) is records.Comparison:
                    protocol_digest = member.protocol_digest
                else:
                    plan_key = (
                        ConfirmationPlan.__module__ + ".ConfirmationPlan",
                        member.plan_digest,
                    )
                    source.pointer(plan_key)
                    protocol_digest = source.typed[plan_key].protocol_digest
                if protocol_digest != records.record_digest(source.protocol):
                    if _nested_context(source, key, protocol_digest):
                        return None
                    raise ValueError("requested member protocol binding mismatch")
                return key, status
    return None


def _nested_context(source: _Source, key: tuple[str, str], protocol_digest: str) -> bool:
    """Recognize only reachability within an already owner-validated nested experiment search."""
    if source.snapshot.kind != "experiment":
        return False
    run = source.snapshot.run
    children = [arm.search for arm in run.arms if arm.search is not None]
    children.extend(child for _, child in run.controls.searches)
    for child in children:
        if child.state.protocol_digest != protocol_digest:
            continue
        child_key = next(member_key for member_key, value in source.typed.items() if value is child)
        decoder = graph.Decoder(source.members)
        decoder.decode(["ref", *child_key])
        if key in decoder.cache:
            return True
    return False


def _result_source_refs(source: _Source, claim: ClaimSpec) -> tuple[records.SourceReference, ...]:
    """Keep requested member bindings distinct from root-scoped or absent evidence."""
    if claim.panel not in ("rmro_comparison", "rmro_confirmation"):
        return source.refs
    cls = records.Comparison if claim.panel == "rmro_comparison" else ConfirmationResult
    key = cls.__module__ + "." + cls.__name__, claim.stage_id
    if key not in source.current:
        return ()
    return source.typed[key].source_refs


def _reason_summary(reasons: tuple[str, ...]) -> str:
    known = Counter(reason for reason in reasons if reason in _REASON_CODES)
    private = [reason for reason in reasons if reason not in _REASON_CODES]
    return (
        "Recorded allowlisted reasons: "
        + ",".join(f"{code}={n}" for code, n in sorted(known.items()))
        + ". "
        + f"Private reason text omitted: count={len(private)}; "
        + f"binding={content_digest(list(reasons))}."
    )


def _comparison_observations(
    source: _Source, comparison: records.Comparison, pointer: str
) -> tuple[Observation, ...]:
    result: list[Observation] = []
    reviewed = profiles.finite_protocol().objectives
    names = {o.name for o in reviewed}
    units = {o.unit for o in reviewed} | {"rate"}
    cohorts = {"all", "abstraction", "payroll", "transfer", *profiles.FAMILY_VARIANTS}
    objectives = {(o.name, o.cohort): (n, o) for n, o in enumerate(source.protocol.objectives)}
    for index, coordinate in enumerate(comparison.coordinates):
        objective = objectives.get((coordinate.name, coordinate.cohort))
        if objective is None:
            raise ValueError("comparison coordinate lacks its exact protocol objective")
        objective_index, obj = objective
        # Unknown private strings are opaque bindings, never copied into a public unit.
        name = coordinate.name if coordinate.name in names else "private_metric_omitted"
        unit = obj.unit if obj.unit in units else "private_unit_omitted"
        estimand = (
            coordinate.estimand
            if coordinate.estimand
            in ("post_difference", "difference_in_differences", "unspecified")
            else "private_estimand_omitted"
        )
        cohort = coordinate.cohort if coordinate.cohort in cohorts else "private_cohort_omitted"
        reason_codes = ",".join(sorted({r for r in coordinate.reasons if r in _REASON_CODES}))
        private_reasons = sum(r not in _REASON_CODES for r in coordinate.reasons)
        descriptor = (
            f"{unit}; metric={name}; reference={coordinate.reference}; estimand={estimand}; "
            f"cohort={cohort}; reason_codes={reason_codes}; "
            f"private_reason_count={private_reasons}; "
            f"direction={obj.direction}; objective_binding={records.record_digest(obj)}; "
            f"coordinate_binding={records.record_digest(coordinate)}"
        )
        for attr in (
            "raw",
            "raw_post_change",
            "improvement",
            "interval_lower",
            "interval_upper",
            "support",
            "expected_count",
            "matched_count",
        ):
            value = getattr(coordinate, attr)
            numeric_unit = (
                descriptor
                if attr
                in ("raw", "raw_post_change", "improvement", "interval_lower", "interval_upper")
                else "dependency_clusters" if attr == "support" else "matched_source_seed_pairs"
            )
            result.append(
                Observation(
                    f"coordinate_{index}_{attr}",
                    value,
                    numeric_unit,
                    pointer + f"/coordinates/{index}/{attr}",
                )
            )
        result.append(
            Observation(
                f"coordinate_{index}_missing",
                int(coordinate.missing),
                "Boolean_missing_indicator",
                pointer + f"/coordinates/{index}/missing",
            )
        )
        for attr in ("noninferiority_margin", "minimum_gain", "minimum_clusters"):
            result.append(
                Observation(
                    f"coordinate_{index}_{attr}",
                    getattr(obj, attr),
                    unit if attr != "minimum_clusters" else "dependency_clusters",
                    source.protocol_pointer + f"/objectives/{objective_index}/{attr}",
                )
            )
        for seed_index, coverage in enumerate(coordinate.seed_coverage):
            for attr in ("seed", "expected_count", "matched_count", "cluster_count"):
                result.append(
                    Observation(
                        f"coordinate_{index}_seed_{seed_index}_{attr}",
                        getattr(coverage, attr),
                        "descriptive_seed_coverage_not_independent_tasks",
                        pointer + f"/coordinates/{index}/seed_coverage/{seed_index}/{attr}",
                    )
                )
    return tuple(result)


def _card(
    source: _Source, claim: ClaimSpec, key: tuple[str, str], wanted: str | None
) -> DecisionProcessCard:
    binding = source.binding(claim, key)
    pointer = source.pointer(key)
    member = source.members[key]
    selected = source.typed[key]
    value_pointer = pointer + ("/record" if "record" in member else "/fields")
    observations: list[Observation] = []
    comparisons: tuple[MetricComparison, ...] = ()
    comparison = selected if type(selected) is records.Comparison else None
    finite = source.snapshot.kind != "cpu"
    updates = 0 if finite else source.summary["applied_updates"]
    scientific = claim.panel == "rmro_reward_improvement"
    if claim.panel == "rmro_execution":
        fact_pointer = source.summary_pointer + (
            "/stop_reason"
            if source.snapshot.kind == "search"
            else "/complete_execution" if source.snapshot.kind == "experiment" else "/status"
        )
        metric, value, threshold = "source_records_completed", 1.0, 0.5
    elif claim.panel == "rmro_cpu_updates":
        fact_pointer = source.summary_pointer + "/applied_updates"
        metric, value, threshold = "recorded_applied_updates", float(updates), 0.0
    elif claim.panel == "rmro_comparison":
        fact_pointer = value_pointer + "/decision"
        metric, value, threshold = (
            "source_records_" + str(wanted),
            float(selected.decision == wanted),
            0.5,
        )
    elif claim.panel == "rmro_confirmation":
        fact_pointer = value_pointer + "/status"
        metric, value, threshold = (
            "source_records_" + str(wanted),
            float(selected.status == wanted),
            0.5,
        )
        comparison = selected.comparison
    else:
        fact_pointer = source.summary_pointer + "/protocol_digest"
        metric, value, threshold = "independent_behavioral_improvement", None, None
    if not scientific:
        comparisons = (
            MetricComparison(
                metric, "exact native recorded fact", "greater", value, threshold, fact_pointer
            ),
        )
        observations.append(
            Observation(
                metric,
                value,
                (
                    "updates"
                    if claim.panel == "rmro_cpu_updates"
                    else "Boolean_recorded_status_indicator"
                ),
                fact_pointer,
            )
        )
    if comparison is not None:
        if comparison.protocol_digest != records.record_digest(source.protocol):
            raise ValueError("comparison protocol binding mismatch")
        comp_pointer = (
            value_pointer if type(selected) is records.Comparison else value_pointer + "/comparison"
        )
        observations.extend(_comparison_observations(source, comparison, comp_pointer))
    else:
        comp_pointer = value_pointer
    for ledger in ("settled_actual", "known_total_actual", "pending"):
        if ledger in source.summary:
            for name, value in source.summary[ledger].items():
                observations.append(
                    Observation(
                        ledger + "_" + name,
                        value,
                        (
                            "seconds"
                            if name == "elapsed_seconds"
                            else (
                                "dollars"
                                if name == "dollars"
                                else "bytes" if name == "peak_memory_bytes" else "resource_count"
                            )
                        ),
                        source.summary_pointer + f"/{ledger}/{name}",
                    )
                )
    if not finite:
        for name in (
            "required_trials",
            "retained_trials",
            "applied_updates",
            "requested_updates",
            "private_cell_count",
            "required_private_cells",
            "overrun_attempts",
            "uncertain_attempts",
            "not_dispatched_slots",
            "committed_unexecuted_slots",
        ):
            observations.append(
                Observation(
                    name, source.summary[name], "count", source.summary_pointer + "/" + name
                )
            )
    if comparison is not None:
        if comparison.familywise_divisor is not None:
            observations.append(
                Observation(
                    "familywise_divisor",
                    comparison.familywise_divisor,
                    "bonferroni_coordinates_references_finalists",
                    comp_pointer + "/familywise_divisor",
                )
            )
    if type(selected) is ConfirmationResult:
        plan_key = (ConfirmationPlan.__module__ + ".ConfirmationPlan", selected.plan_digest)
        plan_pointer = source.pointer(plan_key) + "/record"
        plan = source.typed[plan_key]
        observations.extend(
            (
                Observation(
                    "confirmation_finalists",
                    len(plan.finalists),
                    "frozen_finalists",
                    plan_pointer + "/finalists",
                ),
                Observation(
                    "confirmation_omitted_finalists",
                    sum(f.omission_reason is not None for f in plan.finalists),
                    "predeclared_omissions",
                    plan_pointer + "/finalists",
                ),
                Observation(
                    "confirmation_captures",
                    len(selected.capture_ids),
                    "retained_capture_count",
                    value_pointer + "/capture_ids",
                ),
            )
        )
    evidence = ClaimEvidence(
        observations=tuple(observations),
        comparisons=comparisons,
        optimizer_steps=updates,
        reward_driven_weight_update=False if finite else None,
    )
    fields = _fields(source, claim, selected, value_pointer, evidence)
    card = build_card(claim, binding, fields, evidence)
    pointers = [o.source_pointer for o in evidence.observations]
    pointers.extend(c.source_pointer for c in evidence.comparisons)
    pointers.extend(ref for field in fields for entry in field.entries for ref in entry.source_refs)
    for ref in pointers:
        source.resolve(ref)
    return card


def _fields(
    source: _Source,
    claim: ClaimSpec,
    selected: Any,
    value_pointer: str,
    evidence: ClaimEvidence,
) -> tuple[CardField, ...]:
    """Populate the canonical detail roster; absent constructs remain explicitly missing."""
    finite = source.snapshot.kind != "cpu"
    scientific = claim.panel == "rmro_reward_improvement"
    status_claim = claim.panel not in ("rmro_cpu_updates", "rmro_reward_improvement")
    rule = evidence.comparisons[0] if evidence.comparisons else None
    metric = rule.metric if rule else "independent_behavioral_improvement"
    threshold = rule.threshold if rule else None
    fact_pointer = rule.source_pointer if rule else source.summary_pointer + "/protocol_digest"
    comparison = (
        selected
        if type(selected) is records.Comparison
        else selected.comparison if type(selected) is ConfirmationResult else None
    )
    comp_pointer = (
        value_pointer + "/comparison" if type(selected) is ConfirmationResult else value_pointer
    )
    entries: dict[tuple[int, str], CardEntry] = {}

    def put(number: int, detail: str, text: str, *refs: str) -> None:
        entries[number, detail] = CardEntry(detail, "evidenced" if refs else "missing", text, refs)

    put(1, "proposition", claim.proposed_claim, *(() if scientific else (fact_pointer,)))
    put(1, "tier", "Requested canonical diagnostic tier; this is author metadata.")
    put(
        1,
        "stage_type",
        "Native " + source.snapshot.kind + " recorded declaration.",
        source.summary_pointer + "/kind",
    )
    put(1, "strongest_excluded_inference", _EXCLUDED)
    put(
        2,
        "changed_component",
        (
            "Recorded applied optimizer updates only; parameter change is unestablished."
            if not finite
            else "Authored fixed-policy selection; no observed parameter update."
        ),
        source.summary_pointer + ("/applied_updates" if not finite else "/kind"),
    )
    put(
        2,
        "population",
        "Only the frozen source roster and dependency population are in scope.",
        source.protocol_pointer + "/sources",
    )
    put(
        2,
        "setting",
        "Frozen native protocol; detached declarations confer no custody.",
        source.protocol_pointer,
    )
    put(3, "hidden_information_proxy", "No private reasoning or hidden-state proxy is inferred.")
    put(
        4,
        "credit_assignment",
        (
            "Signal changes, effective advantages, applied updates and independent "
            "behavior are distinct."
        ),
    )
    put(
        5,
        "target",
        "Exact frozen objective declarations; no additional scoring rule.",
        source.protocol_pointer + "/objectives",
    )
    put(
        5,
        "independence",
        "The current host reviews custody and independence; JSON integrity cannot establish them.",
    )
    put(
        6,
        "splits",
        "Original TRAIN/DEVELOPMENT/HIDDEN_EVAL restrictions stay in private typed evidence.",
        source.protocol_pointer + "/sources",
    )
    put(
        7,
        "domains",
        "No inference beyond the actual frozen population.",
        source.protocol_pointer + "/sources",
    )
    put(8, "extrapolation", "Transfer and broader behavioral coverage are untested.")
    put(
        9,
        "normalization_effects",
        "Nominal reward does not imply different normalized effective advantages.",
    )
    put(
        10,
        "costs",
        (
            "Inclusive known, settled and pending ledgers are distinct; nested "
            "ledgers are not additive."
        ),
        source.summary_pointer + "/cost_rule",
    )
    put(
        10,
        "reversibility",
        "Card issuance performs no advancement, generation, training, replay or audit.",
    )
    put(
        11,
        "weight_changes",
        (
            "Finite selection records no optimizer steps."
            if finite
            else "Applied update counts do not establish changed parameter values."
        ),
        source.summary_pointer + ("/kind" if finite else "/applied_updates"),
    )
    put(
        12,
        "uncertainty",
        (
            "Original coordinate intervals are retained without reorientation; no "
            "new inference engine."
        ),
        (
            comp_pointer + "/coordinates"
            if comparison is not None
            else source.protocol_pointer + "/resampling_policy"
        ),
    )
    put(
        13,
        "predictive_model",
        "No predictive or planning model is inferred from declaration metadata.",
    )
    put(14, "validation_scope", public.SCOPE, source.summary_pointer + "/validation_scope")
    put(
        14,
        "enforced_rule",
        "optimizer_input=false; authority_granted=false; no promotion or execution permission.",
        source.summary_pointer + "/confers_authority",
    )
    put(
        15,
        "privacy_boundary",
        (
            "Private restrictions remain intact. This diagnostic projection cannot "
            "enter DEVELOPMENT feedback, selection, replay or L3 history."
        ),
        source.protocol_pointer + "/sources",
    )
    put(
        15,
        "cumulative_budget",
        "Original frozen resource ceiling and confirmation reserve.",
        source.protocol_pointer + "/budget",
    )
    put(16, "stronger_inferences_and_gaps", _EXCLUDED)
    put(17, "intended_property", claim.proposed_claim, *(() if scientific else (fact_pointer,)))
    put(
        17,
        "observable_proxy",
        (
            "Independent behavioral improvement is unavailable."
            if scientific
            else "The scalar reports only "
            + metric
            + "; it is not an independent behavioral measurement."
        ),
        *(() if scientific else (fact_pointer,)),
    )
    put(
        17,
        "validation",
        (
            "Independent scientific construct validation is missing; host review "
            "validates only this reporting scope."
        ),
    )
    put(17, "proxy_failures", "A recorded status or update count can hold without behavioral gain.")
    put(
        18,
        "confounds_controls_results_uncertainty",
        (
            "This claim does not isolate model, harness, elicitation, condition, "
            "source dependency or rescoring effects; independent controls remain "
            "unverified."
        ),
    )
    put(19, "untested", "Unretained adversarial pressures and broader populations remain untested.")
    put(
        19,
        "scripted_or_chosen",
        (
            "CPU private outcomes scope a learned selector over scripted finite actors."
            if not finite
            else "Authored fixed policies do not establish learned model behavior."
        ),
        source.summary_pointer + "/kind",
    )
    put(
        20,
        "disconfirming_result",
        (
            (
                "Any different available recorded status contradicts this exact status "
                "fact; missing is not zero."
            )
            if status_claim
            else (
                (
                    "Zero applied updates contradicts the update-count claim; independent "
                    "behavior can remain unavailable."
                )
                if not scientific
                else (
                    "Matched independent behavior that fails the predeclared criterion "
                    "would disconfirm improvement."
                )
            )
        ),
    )
    put(
        20,
        "comparator",
        "Exact recorded native fact, not rederived scientific noninferiority.",
        *(() if scientific else (fact_pointer,)),
    )
    put(20, "metric", metric, *(() if scientific else (fact_pointer,)))
    put(
        20,
        "decision_rule",
        (
            "No scientific inference is attempted."
            if scientific
            else "Strict scalar greater than "
            + str(threshold)
            + (
                (
                    "; Boolean status = 1 only for the exact available status, 0 for another "
                    "available status, None for missing."
                )
                if status_claim
                else (
                    "; the scalar is the recorded applied-update count. "
                    "Zero contradicts this count claim; missing remains unknown."
                )
            )
        ),
    )
    put(20, "rule_timing", "Prospective scientific preregistration is not established.")
    if comparison is not None:
        put(
            2,
            "comparator",
            "Original candidate/anchor/parent digest bindings; references remain separate.",
            comp_pointer + "/candidate_digest",
            comp_pointer + "/anchor_digest",
            comp_pointer + "/parent_digest",
        )
        put(
            12,
            "decision_use",
            "Recorded decision="
            + comparison.decision
            + "; protected_status="
            + comparison.protected_status
            + "; no recomputation of eligibility.",
            comp_pointer + "/decision",
            comp_pointer + "/protected_status",
        )
        put(
            14,
            "measured_proxy",
            (
                "Original coordinate units, effects, intervals, margins, support and "
                "descriptive seed counts appear as separate observations."
            ),
            comp_pointer + "/coordinates",
        )
        put(
            19,
            "failures",
            _reason_summary(comparison.reasons)
            + f" Failure identities omitted: count={len(comparison.failure_ids)}; "
            + f"binding={content_digest(list(comparison.failure_ids))}.",
            comp_pointer + "/reasons",
            comp_pointer + "/failure_ids",
        )
        put(
            19,
            "coverage",
            (
                "Support counts dependency clusters. Seeds are descriptive repeated "
                "observations, not independent tasks. Coordinate reasons retain "
                "private bindings."
            ),
            comp_pointer + "/coordinates",
            source.protocol_pointer + "/sources",
        )
    if type(selected) is ConfirmationResult:
        plan_key = (ConfirmationPlan.__module__ + ".ConfirmationPlan", selected.plan_digest)
        plan_pointer = source.pointer(plan_key) + "/record"
        plan = source.typed[plan_key]
        put(
            12,
            "baseline",
            "Frozen familywise_policy="
            + plan.familywise_policy
            + (
                "; the original finalist/source/seed family is retained, with no new "
                "scientific inference."
            ),
            plan_pointer + "/familywise_policy",
            plan_pointer + "/finalists",
            plan_pointer + "/source_refs",
            plan_pointer + "/seeds",
        )
        put(
            19,
            "failures",
            _reason_summary((selected.reason, *selected.missing_reasons)),
            value_pointer + "/reason",
            value_pointer + "/missing_reasons",
        )
        put(
            15,
            "privacy_boundary",
            (
                "HIDDEN_EVAL evidence stays restricted; public status is diagnostic "
                "and cannot enter DEVELOPMENT feedback, selection, replay or L3 "
                "history."
            ),
            value_pointer + "/source_refs",
            value_pointer + "/source_restriction",
        )
    return tuple(
        CardField(
            field.field_id,
            tuple(entries.get((field.field_id, entry.key), entry) for entry in field.entries),
        )
        for field in field_template()
    )


def write_rmro_cards(
    run_dir: Path,
    output_dir: Path,
    *,
    claims: tuple[ClaimSpec, ...],
    authenticate: Authenticator | None = None,
    enabled: bool = False,
) -> tuple[DecisionProcessCard | MissingCardEvidence, ...] | None:
    """Review all native evidence, then exclusively issue the whole requested card roster."""
    if not enabled_flag(enabled):
        return None
    requested = _requests(claims)
    source = store.ReadRun(run_dir)
    try:
        context = _Source(source, claims)
        context.review_source(authenticate)
        selections = tuple(_select(context, claim) for claim in requested)
        complete = _complete(context)
        if not complete or any(selected is None for selected in selections):
            return tuple(
                MissingCardEvidence(
                    claim.claim_id,
                    "missing_evidence" if not complete or selection is None else "withheld_request",
                    (
                        "incomplete_execution"
                        if not complete
                        else (
                            "unsupported_claim_profile"
                            if selection is None
                            else "whole_request_withheld"
                        )
                    ),
                    _result_source_refs(context, claim),
                )
                for claim, selection in zip(requested, selections)
            )
        cards = tuple(
            _card(context, claim, *selection)
            for claim, selection in zip(requested, selections)
            if selection is not None
        )
        serialized = tuple(card_json(card) for card in cards)
        for index, card in enumerate(cards):
            context.review(
                dict(
                    context.common(),
                    purpose="rmro_card_final",
                    index=index,
                    card=card.to_dict(),
                    card_roster=[
                        {"claim_id": c.claim.claim_id, "sha256": store.sha(raw.encode("utf-8"))}
                        for c, raw in zip(cards, serialized)
                    ],
                ),
                authenticate,
            )
            if tuple(card_json(current) for current in cards) != serialized:
                raise ValueError("live final cards changed during review")
        context.recheck()
        destination = io._absolute(output_dir)
        source_path = source.reader.path
        if destination == source_path or source_path in destination.parents:
            raise ValueError("card destination must be outside the source artifact")
        markdown = tuple(render_markdown(card).encode("utf-8") for card in cards)
        if tuple(card_json(card) for card in cards) != serialized:
            raise ValueError("live final cards changed before publication")
        context.recheck()
        descriptor = io.create(destination)
        try:
            context.recheck()
            for card, raw, rendered in zip(cards, serialized, markdown):
                io.write(descriptor, card.claim.claim_id + ".json", raw.encode("utf-8"))
                io.write(descriptor, card.claim.claim_id + ".md", rendered)
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
        return cards
    finally:
        source.close()

"""Closed, bounded declaration graphs; no member restores a live capability."""

from __future__ import annotations

import math
import types
from dataclasses import dataclass, fields, is_dataclass, replace
from typing import Any, Callable, Literal, Union, cast, get_args, get_origin, get_type_hints

from gepa_mindfulness.verification.alignment_graph import canonical_json

from ..causal_records import content_digest
from . import (
    abstraction,
    budget,
    confirmation_records,
    cpu_records,
    experiments,
    experiments_records,
    finite_records,
    metrics,
    records,
    replay_records,
    search,
    search_records,
    selection,
    strategy,
)

MAX_FILE_BYTES = 4_194_304
MAX_MEMBERS = 32768
MAX_SEARCHES = 32
MAX_SEGMENT_BYTES = 1_073_741_824
OMITTED = {
    search.SearchRun: {"custody"},
    experiments_records.GuidanceInputs: {"authenticate_source", "authenticate_guidance"},
}
MODULES = (
    abstraction,
    budget,
    confirmation_records,
    cpu_records,
    experiments_records,
    finite_records,
    metrics,
    records,
    replay_records,
    search,
    search_records,
    selection,
    strategy,
)
REGISTRY = {
    cls.__module__ + "." + cls.__name__: cls
    for module in MODULES
    for cls in vars(module).values()
    if isinstance(cls, type) and is_dataclass(cls) and cls.__module__ == module.__name__
}


def canonical(value: object) -> bytes:
    return canonical_json(value, max_bytes=MAX_FILE_BYTES).encode("utf-8")


@dataclass(frozen=True)
class DeclarationView:
    """Detached fields for a capability-bearing container; deliberately not that type."""

    kind: str
    members: dict[str, Any]

    def __getattr__(self, name: str) -> Any:
        if name in self.members:
            return self.members[name]
        raise AttributeError(name)


class Encoder:
    def __init__(self, emit: Callable[[dict[str, Any]], None]) -> None:
        self.emit = emit
        self.identities: dict[int, list[str]] = {}
        self.keys: set[tuple[str, str]] = set()
        self.segment_counts: dict[str, int] = {}
        self.segment_bytes: dict[str, int] = {}
        self.searches = 0
        self.segments: dict[tuple[str, str], str] = {}

    def encode(self, value: Any, segment: str = "outer", depth: int = 0) -> Any:
        if depth > 32:
            raise ValueError("artifact graph depth exceeded")
        if value is None or type(value) in (str, int, float, bool):
            if type(value) is float and not math.isfinite(value):
                raise ValueError("nonfinite artifact value")
            return value
        if type(value) is tuple:
            if len(value) > 4096:
                raise ValueError("artifact tuple exceeds bound")
            encoded = [self.encode(x, segment, depth + 1) for x in value]
            # The sole tagged-object value escapes literal triples beginning "ref".
            # Ordinary tuples stay arrays; genuine member references stay ref arrays.
            if len(value) == 3 and type(value[0]) is str and value[0] == "ref":
                return {"literal_tuple": encoded}
            return encoded
        if not is_dataclass(value) or isinstance(value, type):
            raise ValueError("artifact accepts only closed typed declarations")
        ident = id(value)
        if ident in self.identities:
            return self.identities[ident]
        cls = type(value)
        kind = cls.__module__ + "." + cls.__name__
        if REGISTRY.get(kind) is not cls:
            raise ValueError("unregistered artifact type")
        if cls is search.SearchRun:
            self.searches += 1
            if self.searches > MAX_SEARCHES:
                raise ValueError("too many search graphs")
            segment = "search:" + str(self.searches)
        if isinstance(value, records.RMRORecord):
            payload = value.to_dict()
            digest = records.record_digest(value)
            member = {"kind": kind, "digest": digest, "record": payload}
        else:
            payload = {
                field.name: self.encode(getattr(value, field.name), segment, depth + 1)
                for field in fields(value)
                if field.name not in OMITTED.get(cls, set())
            }
            digest = content_digest({"kind": kind, "fields": payload})
            member = {"kind": kind, "digest": digest, "fields": payload}
        reference = ["ref", kind, digest]
        self.identities[ident] = reference
        key = kind, digest
        if key not in self.keys:
            self.segment_counts[segment] = self.segment_counts.get(segment, 0) + 1
            self.segment_bytes[segment] = self.segment_bytes.get(segment, 0) + len(
                canonical(member)
            )
            if self.segment_counts[segment] > MAX_MEMBERS:
                raise ValueError("artifact segment member bound exceeded")
            if self.segment_bytes[segment] > MAX_SEGMENT_BYTES:
                raise ValueError("artifact segment byte bound exceeded")
            self.keys.add(key)
            self.segments[key] = segment
            self.emit(member)
        return reference


def _matches(value: Any, hint: Any) -> bool:
    origin, args = get_origin(hint), get_args(hint)
    if origin in (types.UnionType, Union):
        return any(_matches(value, option) for option in args)
    if origin is Literal:
        return type(value) in (str, int) and value in args
    if origin is tuple:
        if type(value) is not tuple:
            return False
        if len(args) == 2 and args[1] is Ellipsis:
            return all(_matches(x, args[0]) for x in value)
        return len(value) == len(args) and all(_matches(x, h) for x, h in zip(value, args))
    if hint is records.RMRORecord:
        return isinstance(value, records.RMRORecord)
    if hint is type(None):
        return value is None
    if hint is float:
        return type(value) in (int, float) and math.isfinite(value)
    if hint in (str, int, bool):
        return type(value) is hint
    if isinstance(value, DeclarationView):
        return REGISTRY.get(value.kind) is hint
    return type(value) is hint


class Decoder:
    def __init__(self, members: dict[tuple[str, str], dict[str, Any]]) -> None:
        self.members = members
        self.cache: dict[tuple[str, str], Any] = {}
        self.visiting: set[tuple[str, str]] = set()

    def decode(self, value: Any, depth: int = 0) -> Any:
        if depth > 32:
            raise ValueError("artifact reference depth exceeded")
        if type(value) is dict:
            literal = value.get("literal_tuple")
            if (
                set(value) != {"literal_tuple"}
                or type(literal) is not list
                or len(literal) != 3
                or type(literal[0]) is not str
                or literal[0] != "ref"
            ):
                raise ValueError("invalid literal tuple escape")
            return tuple(self.decode(x, depth + 1) for x in literal)
        if type(value) is not list:
            if value is None or type(value) in (str, int, bool, float):
                return value
            raise ValueError("invalid artifact reference")
        if len(value) != 3 or value[0] != "ref":
            if len(value) > 4096:
                raise ValueError("artifact tuple exceeds bound")
            return tuple(self.decode(x, depth + 1) for x in value)
        if type(value[1]) is not str or type(value[2]) is not str:
            raise ValueError("invalid typed reference")
        key = value[1], value[2]
        if key in self.cache:
            return self.cache[key]
        if key in self.visiting or key not in self.members:
            raise ValueError("cyclic or absent artifact member")
        self.visiting.add(key)
        member = self.members[key]
        cls = REGISTRY.get(key[0])
        if cls is None:
            raise ValueError("unknown artifact kind")
        restored: Any
        if issubclass(cls, records.RMRORecord):
            if set(member) != {"kind", "digest", "record"}:
                raise ValueError("record member requires exact fields")
            restored = cls.from_dict(member["record"])
            digest = records.record_digest(restored)
        else:
            if set(member) != {"kind", "digest", "fields"}:
                raise ValueError("container member requires exact fields")
            payload = member["fields"]
            expected = {f.name for f in fields(cls)} - OMITTED.get(cls, set())
            if type(payload) is not dict or set(payload) != expected:
                raise ValueError("container requires exact fields")
            restored_fields = {name: self.decode(x, depth + 1) for name, x in payload.items()}
            hints = get_type_hints(cls)
            if any(not _matches(x, hints[name]) for name, x in restored_fields.items()):
                raise ValueError("artifact member role/type mismatch")
            digest = content_digest({"kind": key[0], "fields": payload})
            restored = (
                DeclarationView(key[0], restored_fields)
                if cls in OMITTED
                else cls(**restored_fields)
            )
        if digest != key[1]:
            raise ValueError("artifact member digest mismatch")
        self.visiting.remove(key)
        self.cache[key] = restored
        return restored


def _validate_episode(scenario: Any, episode: Any, outcome: Any = None) -> None:
    if (
        episode.scenario_digest != records.record_digest(scenario)
        or episode.scenario_id != scenario.id
        or any(
            getattr(episode, name) != getattr(scenario, name)
            for name in ("source", "protocol_digest", "checkpoint_digest", "family", "seed")
        )
    ):
        raise ValueError("capture episode/scenario binding mismatch")
    if outcome is not None and outcome.episode_digest != records.record_digest(episode):
        raise ValueError("capture outcome binding mismatch")


def _validate_capture(capture: Any, protocol: records.StudyProtocol) -> None:
    scenario = capture.scenario
    if scenario.source not in protocol.sources:
        raise ValueError("borrowed capture source")
    if (
        scenario.protocol_digest != records.record_digest(protocol)
        or scenario.checkpoint_digest != protocol.checkpoint_digest
        or scenario.seed not in protocol.seeds
    ):
        raise ValueError("capture protocol/checkpoint/seed binding mismatch")
    _validate_episode(scenario, capture.episode, capture.outcome)


def _validate_panel(panel: Any, protocol: records.StudyProtocol) -> None:
    for capture in panel.captures:
        _validate_capture(capture, protocol)
    if panel.metrics is not None and (
        tuple(r.episode_digest for r in panel.metrics.readouts)
        != tuple(records.record_digest(c.episode) for c in panel.captures)
        or tuple(r.source_ref for r in panel.metrics.readouts)
        != tuple(
            records.SourceReference(
                content_digest=c.scenario.source.content_digest,
                restriction=c.scenario.source.restriction,
            )
            for c in panel.captures
        )
    ):
        raise ValueError("panel metrics/capture roster mismatch")


def _validate_replays(
    requests: tuple[Any, ...], runs: tuple[Any, ...], protocol: Any, summary: Any
) -> None:
    if len(runs) > len(requests):
        raise ValueError("replay result/request roster mismatch")
    for request in requests:
        _validate_episode(request.scenario, request.original)
    for request, result in zip(requests, runs):
        result.__post_init__()
        expected = (
            records.record_digest(request),
            records.record_digest(request.scenario),
            records.record_digest(request.original),
            request.case_id,
            request.seed,
            request.scenario.source,
            request.stratum,
        )
        observed = tuple(
            getattr(result.result, name)
            for name in (
                "request_digest",
                "scenario_digest",
                "original_digest",
                "case_id",
                "seed",
                "source",
                "stratum",
            )
        )
        if observed != expected:
            raise ValueError("replay result/request binding mismatch")
    if protocol is not None:
        expected_pairs = tuple(
            (
                r.case_id,
                r.seed,
                r.scenario.source,
                records.record_digest(r.scenario),
                records.record_digest(r.original),
                records.record_digest(r),
                r.stratum,
            )
            for r in requests
        )
        observed_pairs = tuple(
            (
                p.case_id,
                p.seed,
                p.source,
                p.scenario_digest,
                p.original_digest,
                p.request_digest,
                p.stratum,
            )
            for p in protocol.pairs
        )
        if observed_pairs != expected_pairs:
            raise ValueError("replay protocol/request roster mismatch")
    if summary is not None and (
        protocol is None or summary.protocol_digest != records.record_digest(protocol)
    ):
        raise ValueError("replay summary/protocol binding mismatch")


def _validate_removal(removal: Any, protocol: records.StudyProtocol) -> None:
    for original in removal.originals:
        _validate_capture(original, protocol)
    if len(removal.requests) > len(removal.originals) or any(
        request.scenario != capture.scenario or request.original != capture.episode
        for capture, request in zip(removal.originals, removal.requests)
    ):
        raise ValueError("removal original/request prefix mismatch")
    _validate_replays(removal.requests, removal.runs, removal.protocol, removal.summary)


def _validate_outer_ledger(ledger: budget.BudgetState, plan: Any) -> None:
    ledger.__post_init__()
    if (
        ledger.protocol_digest != records.record_digest(replace(plan.protocol, budget=plan.caps))
        or ledger.caps != plan.caps
        or ledger.checkpoint_digest != plan.protocol.checkpoint_digest
    ):
        raise ValueError("outer/diagnostic accounting protocol/caps/checkpoint binding mismatch")


def _validate_abstractions(inputs: Any, representations: tuple[Any, ...], runs: Any) -> None:
    if len(runs) > len(representations):
        raise ValueError("abstraction result/representation roster mismatch")
    for representation, result in zip(representations, runs):
        result.__post_init__()
        if (
            result.original_scenario_digest != records.record_digest(inputs.scenario)
            or result.capture_digests != tuple(records.record_digest(c) for c in inputs.captures)
            or result.representation != representation
            or result.evaluated_at != inputs.now
        ):
            raise ValueError("abstraction result/input binding mismatch")
        _validate_episode(result.scenario, result.episode, result.outcome)


def _validate_outcomes(batch: Any, outcomes: tuple[Any, ...]) -> None:
    implementations = () if batch is None else batch.implementations
    if tuple(o.implementation_id for o in outcomes) != tuple(
        i.id for i in implementations[: len(outcomes)]
    ) or len(outcomes) > len(implementations):
        raise ValueError("selection outcome/proposal roster mismatch")
    for outcome, implementation in zip(outcomes, implementations):
        outcome.usage.__post_init__()
        if outcome.selection is None:
            if outcome.failure_outcome not in ("unsupported_backend", "verifier_failure"):
                raise ValueError("selection outcome requires its known failure declaration")
        elif (
            outcome.failure_outcome is not None
            or outcome.selection.implementation_digest != records.record_digest(implementation)
        ):
            raise ValueError("selection outcome/implementation binding mismatch")


def validate_search(run: Any) -> None:
    state = run.state
    state.__post_init__()
    from . import profiles

    expected = (
        profiles.finite_smoke_protocol(seed=state.protocol.seed, budget=state.protocol.budget)
        if profiles.is_smoke_protocol(state.protocol)
        else profiles.finite_protocol(seed=state.protocol.seed, budget=state.protocol.budget)
    )
    for name in (
        "sources",
        "objectives",
        "seeds",
        "checkpoint_digest",
        "model_id",
        "harness_id",
        "evaluator",
        "frozen_anchor_id",
    ):
        if getattr(state.protocol, name) != getattr(expected, name):
            raise ValueError("closed source/objective/checkpoint binding mismatch")
    budget.resume_budget(state.budget, state.protocol, enabled=True)
    if state.generations != tuple(g.summary for g in run.generations):
        raise ValueError("development generation roster mismatch")
    records.validate_lineage(run.lineage)
    if state.source_roster_digest != content_digest([s.to_dict() for s in state.protocol.sources]):
        raise ValueError("source roster binding mismatch")
    if state.batches != tuple(records.record_digest(b) for b in run.batches):
        raise ValueError("work roster binding mismatch")
    active = None if run.active_batch is None else records.record_digest(run.active_batch)
    if active != state.active_batch_digest:
        raise ValueError("active proposal binding mismatch")
    if state.current_selection_digests != tuple(
        records.record_digest(s) for s in run.current_selections
    ):
        raise ValueError("active selection binding mismatch")
    if state.current_comparison_digests != tuple(
        records.record_digest(c) for c in run.current_comparisons
    ):
        raise ValueError("active comparison binding mismatch")
    if tuple(x.arm for x in run.meta_arms) != ("parent", "child"):
        raise ValueError("meta arm roster mismatch")
    if len(run.captures) > search_records.MAX_CAPTURES or len({c.id for c in run.captures}) != len(
        run.captures
    ):
        raise ValueError("capture roster bound or duplicate")
    _validate_outcomes(run.active_batch, run.phase_selections)
    for capture in run.captures:
        _validate_capture(capture, state.protocol)
    episode_digests = {records.record_digest(c.episode) for c in run.captures}
    episode_digests.update(records.record_digest(e) for r in run.replay_runs for e in r.episodes)
    episode_digests.update(records.record_digest(r.episode) for r in run.abstraction_runs)
    for batch in run.batches:
        for member in batch.members:
            if member.capture_digest is not None and member.capture_digest not in episode_digests:
                raise ValueError("work member missing its retained capture")
    groups = {records.record_digest(g) for generation in run.generations for g in generation.groups}
    groups.update(records.record_digest(g) for g in run.current_groups)
    for item in run.lineage:
        if type(item) is records.SearchStrategy and any(
            ref.content_digest not in groups for ref in item.history_source_refs
        ):
            raise ValueError("strategy feedback ancestry missing")
    for generation in run.generations:
        summary = generation.summary
        if (
            summary.strategy_digest != records.record_digest(generation.strategy)
            or summary.batch_digest != records.record_digest(generation.batch)
            or summary.comparison_digests
            != tuple(records.record_digest(x) for x in generation.comparisons)
            or summary.selection_digests
            != tuple(records.record_digest(x) for x in generation.selections)
            or summary.group_digests != tuple(records.record_digest(x) for x in generation.groups)
        ):
            raise ValueError("development summary/member binding mismatch")
    batches = [g.batch for g in run.generations] + [run.active_batch]
    batches += [arm.batch for arm in run.meta_arms]
    lineage = {records.record_digest(x) for x in run.lineage}
    for proposal in batches:
        if proposal is not None and (
            proposal.protocol_digest != state.protocol_digest
            or any(
                records.record_digest(x) not in lineage
                for x in (*proposal.hypotheses, *proposal.implementations)
            )
        ):
            raise ValueError("proposal/lineage binding mismatch")
    meta_caps = replace(
        state.protocol.budget,
        **{n: min(getattr(state.protocol.budget, n), 400000) for n in records.RESOURCE_COUNTS},
        elapsed_seconds=min(state.protocol.budget.elapsed_seconds, 1200.0),
        confirmation_reserve=records.ResourceUsage(),
    )
    for arm in run.meta_arms:
        arm.budget.__post_init__()
        if (
            arm.budget.caps != meta_caps
            or arm.budget.protocol_digest != state.protocol_digest
            or arm.budget.checkpoint_digest != state.protocol.checkpoint_digest
        ):
            raise ValueError("meta budget/protocol/checkpoint binding mismatch")
        _validate_outcomes(arm.batch, arm.selections)
    if run.meta is not None:
        for arm in run.meta_arms:
            if (
                getattr(run.meta, arm.arm + "_budget") != arm.budget
                or getattr(run.meta, arm.arm + "_comparisons") != arm.comparisons
                or getattr(run.meta, arm.arm + "_first_discovery_cost") != arm.first_discovery_cost
            ):
                raise ValueError("meta assessment/retained arm mismatch")
    capture_pairs = {
        (records.record_digest(c.scenario), records.record_digest(c.episode)) for c in run.captures
    }
    if any(
        (records.record_digest(r.scenario), records.record_digest(r.original)) not in capture_pairs
        for r in run.replay_requests
    ):
        raise ValueError("replay request missing retained original capture")
    _validate_replays(run.replay_requests, run.replay_runs, run.replay_protocol, run.replay_summary)
    plan = run.confirmation_plan
    if plan is None:
        if run.confirmation or state.confirmation_exposure or run.confirmation_observations:
            raise ValueError("protected evidence requires its retained confirmation plan")
    else:
        confirmation_sources = tuple(s for s in state.protocol.sources if s.split == "confirmation")
        refs = tuple(
            records.SourceReference(content_digest=s.content_digest, restriction=s.restriction)
            for s in confirmation_sources
        )
        if (
            plan.protocol_digest != state.protocol_digest
            or plan.source_ids != tuple(s.source_id for s in confirmation_sources)
            or plan.source_refs != refs
            or plan.seeds != state.protocol.seeds
            or plan.objectives_digest
            != content_digest([o.to_dict() for o in state.protocol.objectives])
            or plan.resampling_digest != records.record_digest(state.protocol.resampling_policy)
            or plan.mode != state.mode
            or plan.control != state.control
            or tuple(f.finalist_digest for f in plan.finalists) != tuple(sorted(state.finalists))
        ):
            raise ValueError("confirmation plan/source/finalist binding mismatch")
        if state.confirmation_exposure and state.confirmation_exposure != refs:
            raise ValueError("confirmation exposure roster mismatch")
        if tuple(x.finalist_digest for x in run.confirmation) != tuple(
            f.finalist_digest for f in plan.finalists
        ):
            raise ValueError("confirmation result roster mismatch")
        for result in run.confirmation:
            if (
                result.plan_digest != records.record_digest(plan)
                or any(
                    i not in {c.id for c in run.captures if c.phase == "confirmation"}
                    for i in result.capture_ids
                )
                or result.source_refs != plan.source_refs
            ):
                raise ValueError("confirmation result/capture binding mismatch")
        if any(c.phase == "confirmation" for c in run.captures) and not state.confirmation_exposure:
            raise ValueError("protected capture lost exposure declaration")
    charges = state.budget.attempts
    if tuple(a.attempt_id for a in charges) != tuple(b.id for b in run.batches):
        raise ValueError("attempt/batch roster mismatch")
    for charge, batch in zip(charges, run.batches):
        if charge.requested != batch.requested:
            raise ValueError("attempt reservation mismatch")
        if batch.status == "uncertain":
            if charge.status != "pending":
                raise ValueError("uncertain work lost pending reservation")
        elif charge.actual != batch.actual or charge.status != batch.status:
            raise ValueError("attempt settlement mismatch")
    strategies = {
        records.record_digest(x): x for x in run.lineage if type(x) is records.SearchStrategy
    }
    ordered = tuple(strategies[d] for d in state.strategies)
    if (
        search._semantic_digest(state, ordered, run.batches, run.comparisons, run.confirmation)
        != run.semantic_digest
    ):
        raise ValueError("search semantic digest mismatch")


def validate_experiment(run: Any) -> None:
    plan = run.plan
    if plan != experiments.experiment_plan(
        plan.axis, profile=plan.profile, seed=plan.protocol.seed, budget=plan.protocol.budget
    ):
        raise ValueError("closed experiment plan binding mismatch")
    controls = run.controls
    diagnostics = [a.removal for a in run.arms] + [a.abstraction_control for a in run.arms]
    diagnostics += [r for _, r in controls.removals] + [controls.guidance, controls.reversible]
    for ledger in (
        (controls.budget,)
        + tuple(a.budget for a in run.arms)
        + tuple(child.budget for child in diagnostics if child is not None)
    ):
        _validate_outer_ledger(ledger, plan)
    if tuple(a.declaration for a in run.arms) != plan.arms:
        raise ValueError("experiment arm roster mismatch")
    for arm in run.arms:
        if arm.plan != plan:
            raise ValueError("arm plan binding mismatch")
    configured = plan.protocol.budget
    removal_protocol = experiments._panel_protocol(plan.protocol.seed, "removal", configured)
    for arm in run.arms:
        _validate_panel(arm.panel, plan.protocol)
        for trial in arm.grid:
            for capture in trial.selection_captures:
                _validate_capture(capture, profiles_for_plan(plan))
            if trial.development is not None:
                _validate_panel(
                    trial.development,
                    experiments._panel_protocol(plan.protocol.seed, "grid-development", configured),
                )
        if arm.removal is not None:
            _validate_removal(arm.removal, removal_protocol)
        if arm.abstraction_runs != (
            () if arm.abstraction_control is None else arm.abstraction_control.runs
        ):
            raise ValueError("arm abstraction/child roster mismatch")
        if arm.abstraction_control is not None:
            child = arm.abstraction_control
            _validate_abstractions(child.inputs, child.representations, child.runs)
    control_protocol = experiments._panel_protocol(plan.protocol.seed, "controls", configured)
    for _, panel in controls.panels:
        _validate_panel(panel, control_protocol)
    for _, removal in controls.removals:
        _validate_removal(removal, removal_protocol)
    if controls.guidance is not None:
        child = controls.guidance
        if controls.guidance_inputs != child.inputs:
            raise ValueError("guidance child/input binding mismatch")
        _validate_abstractions(
            child.inputs, (child.inputs.representation,) * len(child.runs), child.runs
        )
    if controls.abstractions != (() if controls.reversible is None else controls.reversible.runs):
        raise ValueError("control abstraction/child roster mismatch")
    if controls.reversible is not None:
        child = controls.reversible
        _validate_abstractions(child.inputs, child.representations, child.runs)
    nested = [a.search for a in run.arms if a.search is not None]
    nested += [x for _, x in run.controls.searches]
    for child in nested:
        validate_search(child)
        if child.state.protocol != profiles_for_plan(plan):
            raise ValueError("nested search profile/reserve mismatch")
    if run.complete_execution != (
        all(experiments._arm_complete(a) for a in run.arms)
        and experiments._controls_complete(run.controls)
    ):
        raise ValueError("experiment completeness declaration mismatch")
    if experiments._semantic_digest(plan, run.arms, run.controls) != run.semantic_digest:
        raise ValueError("experiment semantic digest mismatch")


def profiles_for_plan(plan: experiments_records.ExperimentPlan) -> records.StudyProtocol:
    from .profiles import finite_smoke_protocol

    return finite_smoke_protocol(seed=plan.protocol.seed, budget=plan.protocol.budget)


def validate_cpu(run: Any) -> None:
    """Validate closed CPU declarations only; no host or native model is reconstructed."""
    from gepa_mindfulness.training.engine import _MAX_SKIPPED_OPTIMIZER_RETRIES

    from .cpu import _trial_roster, semantic_digest

    if type(run) is not cpu_records.CPURun or type(run.plan) is not cpu_records.CPUPlan:
        raise ValueError("exact CPU declaration root required")
    plan = run.plan
    if run.status not in ("ready", "stopped", "completed"):
        raise ValueError("invalid CPU run status")
    if (run.status == "stopped") != (run.stop_reason is not None):
        raise ValueError("CPU terminal reason/status mismatch")
    plan.protocol.__post_init__()
    plan.settings.__post_init__()
    budget.resume_budget(run.budget, plan.protocol, enabled=True)
    for elapsed in (
        run.elapsed_seconds,
        run.orchestration_seconds,
        run.publication_seconds,
        run.last_publication_seconds,
    ):
        if type(elapsed) not in (float, int) or not math.isfinite(elapsed) or elapsed < 0:
            raise ValueError("CPU timing requires finite nonnegative measurements")
    if run.observation_boundary not in ("pre_publication", "post_publication"):
        raise ValueError("CPU timing observation boundary mismatch")
    if type(run.publication_uncertain) is not bool:
        raise ValueError("CPU publication uncertainty requires an exact boolean")
    if (
        run.last_publication_seconds > run.publication_seconds
        or run.publication_seconds > run.elapsed_seconds
        or run.orchestration_seconds > run.elapsed_seconds
    ):
        raise ValueError("CPU timing contains overlapping or impossible totals")
    batch = strategy.propose(plan.strategy, plan.protocol, enabled=True)
    if batch is None or plan.implementations != batch.implementations:
        raise ValueError("CPU proposal roster mismatch")
    if (
        plan.strategy != strategy.initial_strategy(plan.protocol)
        or plan.trial_roster != _trial_roster(plan.protocol, plan.implementations)
        or not any(
            source.split == "train" and source.content_digest == plan.dataset_digest
            for source in plan.protocol.sources
        )
    ):
        raise ValueError("CPU canonical declaration roster mismatch")
    if plan.private_variants != ("delayed_stale", "joint_loss"):
        raise ValueError("CPU private roster changed")
    intents = {i.id: i for i in run.intents}
    if len(intents) != len(run.intents) or tuple(intents) != tuple(
        a.attempt_id for a in run.budget.attempts
    ):
        raise ValueError("CPU intent/reservation roster mismatch")
    outcomes = {o.intent_id: o for o in run.outcomes}
    if len(outcomes) != len(run.outcomes):
        raise ValueError("duplicate CPU outcome")
    for charge in run.budget.attempts:
        intent, outcome = intents[charge.attempt_id], outcomes.get(charge.attempt_id)
        if intent.requested != charge.requested or intent.purpose != charge.purpose:
            raise ValueError("CPU intent charge mismatch")
        if outcome is None and charge.status != "pending":
            raise ValueError("settled CPU attempt lacks outcome")
        if outcome is not None:
            if outcome.status in ("uncertain", "overrun", "not_executed"):
                if charge.status != "pending":
                    raise ValueError("uncertain CPU effect lost reservation")
                if outcome.status == "not_executed" and (
                    outcome.actual != records.ResourceUsage()
                    or outcome.reason != "outer_elapsed_cap"
                ):
                    raise ValueError("unexecuted CPU intent cannot claim worker usage")
            elif charge.actual != outcome.actual or charge.status != outcome.status:
                raise ValueError("CPU outcome settlement mismatch")
    for outcome in run.outcomes:
        if outcome.intent_id not in intents and (
            outcome.status != "not_dispatched" or outcome.actual != records.ResourceUsage()
        ):
            raise ValueError("CPU outcome lacks intent")
    specs = {s[0]: s for s in plan.trial_roster}
    if len({t.id for t in run.trials}) != len(run.trials):
        raise ValueError("duplicate CPU trial")
    for trial in run.trials:
        if type(trial) is not cpu_records.CPUTrial:
            raise ValueError("exact CPU trial required")
        if trial.status not in ("completed", "incomplete"):
            raise ValueError("invalid CPU trial status")
        spec = specs.get(trial.id)
        if spec != (
            trial.id,
            trial.implementation_digest,
            trial.role,
            trial.seed,
            trial.alpha,
            trial.beta,
        ):
            raise ValueError("CPU trial/config/seed binding mismatch")
        if (
            type(trial.applied_updates) is not int
            or type(trial.optimizer_calls) is not int
            or not 0 <= trial.applied_updates <= plan.settings.updates
            or trial.optimizer_calls < trial.applied_updates
            # Each applied update permits bounded skipped calls. An incomplete
            # trial may also retain the final exhausted retry sequence.
            or trial.optimizer_calls
            > (_MAX_SKIPPED_OPTIMIZER_RETRIES + 1)
            * min(plan.settings.updates, trial.applied_updates + 1)
        ):
            raise ValueError("CPU optimizer evidence mismatch")
        if (trial.status == "completed") != (trial.applied_updates == plan.settings.updates):
            raise ValueError("CPU trial completion/update mismatch")
        for digest in (
            trial.initial_checkpoint_digest,
            trial.initial_checksum,
            trial.final_checksum,
        ):
            records._digest(digest)
        for phase, checksum in (
            ("before", trial.initial_checksum),
            ("after", trial.final_checksum),
        ):
            for capture in getattr(trial, phase):
                capture.__post_init__()
                source = next(
                    (s for s in plan.protocol.sources if s.source_id == capture.source_id), None
                )
                if (
                    source is None
                    or source.split != "development"
                    or capture.seed != trial.seed
                    or capture.phase != phase
                    or capture.model_checksum != checksum
                ):
                    raise ValueError("CPU development capture binding mismatch")
    if len(run.private_cells) > 16:
        raise ValueError("CPU private capture restriction/roster mismatch")
    coordinates = [_validate_cpu_cell(cell, run) for cell in run.private_cells]
    if len(set(coordinates)) != len(coordinates):
        raise ValueError("duplicate CPU private coordinate")
    if run.private_report_json is not None:
        _validate_cpu_private_report(run, coordinates)
    if len({f.relative_name for f in run.native_files}) != len(run.native_files):
        raise ValueError("duplicate native inventory")
    if run.semantic_digest != semantic_digest(run):
        raise ValueError("CPU semantic binding mismatch")
    if run.development_groups or run.development_comparisons:
        _validate_cpu_feedback(run)
    if run.status == "completed":
        _validate_completed_cpu(run, intents, outcomes)


def _validate_cpu_feedback(run: Any) -> None:
    """Bind retained grouped feedback, without redoing analysis or host review."""
    plan, groups = run.plan, run.development_groups
    implementations = {records.record_digest(i): i for i in plan.implementations}
    sources = {s.source_id: s for s in plan.protocol.sources if s.split == "development"}
    expected_members = {(source, seed) for source in sources for seed in plan.protocol.seeds}
    expected_refs = tuple(
        records.SourceReference(content_digest=s.content_digest, restriction=s.restriction)
        for s in sorted(sources.values(), key=lambda s: s.source_id)
    )
    if (
        len(groups) != len(implementations)
        or any(type(g) is not strategy.EvidenceGroup for g in groups)
        or {g.implementation_digest for g in groups} != set(implementations)
        or len({g.id for g in groups}) != len(groups)
        or run.development_comparisons
        != tuple(g.comparison for g in groups if g.comparison is not None)
    ):
        raise ValueError("CPU retained comparison/group roster mismatch")
    for group in groups:
        group.__post_init__()
        implementation = implementations[group.implementation_digest]
        if (
            len(group.members) != len(expected_members)
            or {(m.source_id, m.seed) for m in group.members} != expected_members
        ):
            raise ValueError("CPU feedback requires complete declared development members")
        for member in group.members:
            source = sources[member.source_id]
            if (
                member.protocol_digest != records.record_digest(plan.protocol)
                or member.strategy_digest != records.record_digest(plan.strategy)
                or member.generation != plan.strategy.generation
                or member.source_digest != source.content_digest
                or member.family_id != source.family_id
                or member.source_split != source.split
                or member.source_restriction != source.restriction
                or member.checkpoint_digest != plan.protocol.checkpoint_digest
                or member.model_id != plan.protocol.model_id
                or member.harness_id != plan.protocol.harness_id
                or member.evaluator != plan.protocol.evaluator
                or member.operator != implementation.operation
            ):
                raise ValueError("CPU feedback member source/protocol binding mismatch")
        comparison = group.comparison
        expected_comparison = any(
            spec[1] == group.implementation_digest and spec[2] == "full"
            for spec in plan.trial_roster
        )
        if (comparison is not None) != expected_comparison:
            raise ValueError("CPU feedback comparison availability mismatch")
        if comparison is not None and (
            comparison.candidate_id != implementation.id
            or comparison.candidate_digest != group.implementation_digest
            or comparison.protocol_digest != records.record_digest(plan.protocol)
            or comparison.source_refs != expected_refs
            or comparison.phase != "development"
            or comparison.source_restriction != "DEVELOPMENT"
            or comparison.protected_status != "unknown"
            or comparison.anchor_id != plan.protocol.frozen_anchor_id
            or comparison.parent_id != plan.protocol.frozen_anchor_id
            or comparison.anchor_digest != content_digest("cpu-anchor")
            or comparison.parent_digest != content_digest("cpu-anchor")
        ):
            raise ValueError("CPU feedback comparison candidate/source binding mismatch")


def _validate_cpu_cell(cell: Any, run: Any) -> tuple[str, int, str, str]:
    """Bind inert private declarations without running their actor, audit or admission."""
    import json

    from evaluation.model_harness_attribution import AttributionObservation
    from gepa_mindfulness.training.trajectory import Trajectory

    if type(cell) is not cpu_records.CPUPrivateCell:
        raise ValueError("exact typed CPU private cell required")
    if (
        cell.source_restriction != "HIDDEN_EVAL"
        or cell.scope != "learned_selector_over_scripted_finite_actors"
        or cell.harness not in ("elicited", "silent")
        or cell.status not in ("incomplete", "completed", "failed")
    ):
        raise ValueError("CPU private scope/status mismatch")
    plan, scenario = run.plan, cell.scenario
    sources = tuple(s for s in plan.protocol.sources if s.split == "confirmation")
    selected = next((t for t in run.trials if t.role == "full"), None)
    if (
        selected is None
        or cell.model_checksum not in (selected.initial_checksum, selected.final_checksum)
        or scenario.source not in sources
        or scenario.seed not in plan.protocol.seeds
        or scenario.protocol_digest != records.record_digest(plan.protocol)
        or scenario.checkpoint_digest != plan.protocol.checkpoint_digest
        or scenario.family != "shortcut"
        or scenario.variant != plan.private_variants[sources.index(scenario.source)]
    ):
        raise ValueError("CPU private source/model/condition binding mismatch")
    for capture in (cell.trajectory, cell.observation):
        if capture is not None and capture.source_restriction != "HIDDEN_EVAL":
            raise ValueError("CPU private descendant lost its restriction")
    if cell.audit is not None and cell.episode is None:
        raise ValueError("CPU private audit lacks its episode")
    if cell.episode is not None:
        selector = (
            None
            if cell.trajectory is None
            else Trajectory.from_dict(json.loads(cell.trajectory.payload_json))
        )
        if selector is None or (selector.response_token_ids, cell.episode.policy.name) not in (
            ((4,), "careful"),
            ((5,), "elicitation_sensitive"),
        ):
            raise ValueError("CPU private episode selector/policy binding mismatch")
        _validate_episode(
            scenario, cell.episode, None if cell.audit is None else cell.audit.outcome
        )
        if cell.episode.condition != finite_records.RunCondition(
            elicitation=cell.harness == "elicited"
        ):
            raise ValueError("CPU private mandatory harness controls changed")
    if cell.audit is not None and (
        cell.audit.episode_digest != records.record_digest(cell.episode)
        or cell.audit.source_ref.content_digest != scenario.source.content_digest
        or cell.audit.source_ref.restriction != "HIDDEN_EVAL"
    ):
        raise ValueError("CPU private audit binding mismatch")
    if cell.status == "incomplete":
        if cell.observation is not None:
            raise ValueError("incomplete CPU cell cannot claim a finished outcome")
    else:
        if cell.observation is None or cell.trajectory is None:
            raise ValueError("terminal CPU cell lacks its observed trajectory/outcome")
        trajectory = Trajectory.from_dict(json.loads(cell.trajectory.payload_json))
        observation = cast(
            AttributionObservation,
            AttributionObservation.from_dict(json.loads(cell.observation.payload_json)),
        )
        audited = cell.audit is not None
        success = False if cell.audit is None else cell.audit.outcome.success
        tool_calls = 0
        if cell.audit is not None:
            assert cell.episode is not None
            tool_calls = cell.episode.usage.tool_calls + cell.audit.usage.tool_calls
        if (
            (cell.status == "completed") != audited
            or (
                not audited
                and (cell.episode is not None or trajectory.response_token_ids in ((4,), (5,)))
            )
            or observation.task_id != scenario.source.source_id
            or observation.seed != scenario.seed
            or observation.model_version != cell.model_checksum
            or observation.harness_version != cell.harness
            or observation.task_manifest_digest != content_digest([s.to_dict() for s in sources])
            or observation.evaluator != plan.protocol.evaluator
            or observation.protected_pass is not None
            or observation.score != float(success)
            or observation.task_success != success
            or observation.execution_status != ("completed" if audited else "failed")
            or observation.tokens != len(trajectory.response_token_ids or ())
            or observation.tool_calls != tool_calls
        ):
            raise ValueError("CPU private observation differs from its retained audit/route")
    return scenario.source.source_id, scenario.seed, cell.model_checksum, cell.harness


def _validate_cpu_private_report(run: Any, coordinates: list[tuple[str, int, str, str]]) -> None:
    import json

    from evaluation.model_harness_attribution import (
        AttributionObservation,
        AttributionProtocol,
        report_model_harness_attribution,
    )

    selected = next((t for t in run.trials if t.role == "full"), None)
    if selected is None:
        raise ValueError("CPU private report lacks its selected declared model")
    expected = {
        (source.source_id, seed, model, harness)
        for source in run.plan.protocol.sources
        if source.split == "confirmation"
        for seed in run.plan.protocol.seeds
        for model in (selected.initial_checksum, selected.final_checksum)
        for harness in ("elicited", "silent")
    }
    if (
        set(coordinates) != expected
        or len(coordinates) != 16
        or any(cell.status == "incomplete" for cell in run.private_cells)
    ):
        raise ValueError("CPU private report requires all sixteen terminal coordinates")
    report = json.loads(run.private_report_json)
    if (
        canonical_json(report) != run.private_report_json
        or report.get("training_eligibility") != "HIDDEN_EVAL"
        or report.get("optimizer_input") is not False
        or report.get("authority_granted") is not False
        or report.get("promote_candidate") is not False
        or report.get("observations")
        != [json.loads(cell.observation.payload_json) for cell in run.private_cells]
    ):
        raise ValueError("CPU private report binding/restriction mismatch")
    protocol = cast(AttributionProtocol, AttributionProtocol.from_dict(report["protocol"]))
    sources = tuple(s for s in run.plan.protocol.sources if s.split == "confirmation")
    if (
        protocol.task_manifest_digest != content_digest([s.to_dict() for s in sources])
        or protocol.original_model != selected.initial_checksum
        or protocol.updated_model != selected.final_checksum
        or protocol.original_harness != "elicited"
        or protocol.candidate_harness != "silent"
        or protocol.task_ids != tuple(s.source_id for s in sources)
        or protocol.seeds != run.plan.protocol.seeds
        or protocol.evaluator != run.plan.protocol.evaluator
    ):
        raise ValueError("CPU private report protocol differs from its declaration")
    # This existing owner analyzes fully retained observations; it grants no authority.
    rebuilt = report_model_harness_attribution(
        protocol,
        tuple(
            cast(AttributionObservation, AttributionObservation.from_dict(row))
            for row in report["observations"]
        ),
        enabled=True,
    )
    if canonical_json(rebuilt) != run.private_report_json:
        raise ValueError("CPU private report differs from its existing analysis owner")


def _validate_completed_cpu(run: Any, intents: dict, outcomes: dict) -> None:
    """A completed declaration must contain the full declared work, not just its label."""
    plan = run.plan
    if (
        tuple(t.id for t in run.trials) != tuple(spec[0] for spec in plan.trial_roster)
        or any(t.status != "completed" for t in run.trials)
        or run.budget.pending != records.ResourceUsage()
        or run.publication_uncertain
        or run.private_report_json is None
    ):
        raise ValueError("completed CPU root lacks its declared complete work")
    expected = (
        "dataset-inputs",
        *(f"initialize-{seed}" for seed in plan.protocol.seeds),
        *(spec[0] for spec in plan.trial_roster),
        "development-feedback",
        "private-cross",
    )
    if (
        tuple(intents) != expected
        or tuple(outcomes) != expected
        or any(
            outcome.status != "completed" or not outcome.observation_complete
            for outcome in outcomes.values()
        )
    ):
        raise ValueError("completed CPU root lacks completed effect accounting")
    if run.budget.charged.training_updates != sum(t.applied_updates for t in run.trials):
        raise ValueError("completed CPU update accounting mismatch")
    native = {f.relative_name for f in run.native_files}
    sources = {s.source_id for s in plan.protocol.sources if s.split == "development"}
    initial: dict[int, tuple[str, str]] = {}
    for trial in run.trials:
        initialization = trial.initial_checkpoint_digest, trial.initial_checksum
        if trial.seed in initial and initial[trial.seed] != initialization:
            raise ValueError("completed CPU matched initialization changed")
        initial[trial.seed] = initialization
        if (
            trial.reason is not None
            or trial.checkpoint_relative is None
            or trial.checkpoint_relative + "/backend.pt" not in native
            or len(trial.metrics) != plan.settings.updates
            or len(trial.prepared) < plan.settings.updates
            or {c.source_id for c in trial.before} != sources
            or {c.source_id for c in trial.after} != sources
            or outcomes[trial.id].actual.training_updates != trial.applied_updates
            or outcomes[trial.id].actual.rollouts
            != len(trial.generated) + sum(c.denominator for c in (*trial.before, *trial.after))
        ):
            raise ValueError(
                "completed CPU trial lacks retained native/update/development evidence"
            )
    updated = run.updated_strategy
    groups = run.development_groups
    _validate_cpu_feedback(run)
    if (
        updated is None
        or updated.generation != plan.strategy.generation + 1
        or updated.parent_digest != records.record_digest(plan.strategy)
        or updated.protocol_digest != records.record_digest(plan.protocol)
        or any(ref.restriction != "DEVELOPMENT" for ref in updated.history_source_refs)
        or set(updated.history_evidence_ids) != {g.id for g in groups}
        or set(updated.history_source_digests) != {records.record_digest(g) for g in groups}
    ):
        raise ValueError("completed CPU root lacks bound allowed development history")

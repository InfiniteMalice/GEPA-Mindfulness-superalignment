"""Pure bounded reward proposals; fresh host review is required for every history update.

Raw record digests bind provenance, including clocks. Strategy IDs and proposal choices
instead bind semantic history and charged operation counts. Neither identity grants authority.
"""

# Standard library
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from fractions import Fraction
from typing import Any, Callable

# Third-party
# Local
from gepa_mindfulness.core.reward_integrity import COMPONENT_NAMES
from gepa_mindfulness.verification.diagnostic_evaluation import authenticated, enabled_flag

from ..causal_records import content_digest
from .budget import BudgetState, _sum, new_budget, reserve
from .profiles import is_smoke_protocol
from .records import (
    OPERATORS,
    RESOURCE_COUNTS,
    Comparison,
    DevelopmentEvidence,
    OperationParameters,
    OperatorAllocation,
    ResourceUsage,
    RewardHypothesis,
    RewardImplementation,
    RMRORecord,
    SearchStrategy,
    SourceReference,
    StudyProtocol,
    _validate_sources,
    record_digest,
)

TOTAL_ALLOCATION = 6
ALLOCATION_FLOOR = 1
MAX_ALLOCATION = 8
MAX_RETRIES = 4
MAX_EVIDENCE = 64
MAX_HISTORY = 256
MAX_AUTH_BYTES = 2 * 1024 * 1024
DISCOVERY_EPSILON = 1e-12
TECHNICAL_FAILURES = ("invalid_implementation", "unsupported_backend")
UNCERTAIN_FAILURES = ("inconclusive", "verifier_failure")


@dataclass(frozen=True, kw_only=True)
class OperatorProbability(RMRORecord):
    operator: str
    probability: float

    def _validate(self) -> None:
        if self.operator not in OPERATORS or not 0 < self.probability <= 1:
            raise ValueError("invalid operator probability")


@dataclass(frozen=True, kw_only=True)
class ProposalBatch(RMRORecord):
    """Inert declarations and deterministic construction charges, without raw clock identity."""

    protocol_digest: str
    strategy_semantic_digest: str
    generation: int
    hypotheses: tuple[RewardHypothesis, ...]
    implementations: tuple[RewardImplementation, ...]
    distribution: tuple[OperatorProbability, ...]
    generation_overhead: ResourceUsage

    def _validate(self) -> None:
        if self.generation < 0 or len(self.hypotheses) != TOTAL_ALLOCATION:
            raise ValueError("invalid proposal generation or hypothesis count")
        hypotheses = {h.id: h for h in self.hypotheses}
        if len(hypotheses) != len(self.hypotheses):
            raise ValueError("duplicate hypothesis identity")
        if len({i.id for i in self.implementations}) != len(self.implementations):
            raise ValueError("duplicate implementation identity")
        allocations = []
        for operator in OPERATORS:
            matches = [i for i in self.implementations if i.operation == operator]
            ids = {i.hypothesis_id for i in matches}
            sizes = [sum(i.hypothesis_id == key for i in matches) for key in ids]
            if not sizes or len(set(sizes)) != 1:
                raise ValueError("operator realizations must have uniform retry allocation")
            allocations.append(
                OperatorAllocation(operator=operator, count=len(ids), retries=sizes[0])
            )
        linked = set()
        owners = {}
        settings = set()
        for implementation in self.implementations:
            hypothesis = hypotheses.get(implementation.hypothesis_id)
            if hypothesis is None or implementation.hypothesis_digest != record_digest(hypothesis):
                raise ValueError("implementation must bind a retained hypothesis")
            linked.add(hypothesis.id)
            owner = owners.setdefault(hypothesis.id, implementation.operation)
            if owner != implementation.operation:
                raise ValueError("a hypothesis cannot change operation between realizations")
            setting = (hypothesis.id, record_digest(implementation.parameters))
            if setting in settings:
                raise ValueError("a hypothesis requires distinct implementation settings")
            settings.add(setting)
        if linked != set(hypotheses):
            raise ValueError("every hypothesis requires implementations")
        for record in (*self.hypotheses, *self.implementations):
            if (
                record.protocol_digest != self.protocol_digest
                or record.generation != self.generation
            ):
                raise ValueError("proposal protocol or generation mismatch")
        if self.distribution != _distribution(tuple(allocations)):
            raise ValueError("distribution differs from hypothesis allocation")
        if self.generation_overhead != _generation_usage(tuple(allocations)):
            raise ValueError("generation overhead differs from constructed proposals")


def _distribution(allocations: tuple[OperatorAllocation, ...]) -> tuple[OperatorProbability, ...]:
    return tuple(
        OperatorProbability(operator=a.operator, probability=a.count / TOTAL_ALLOCATION)
        for a in allocations
    )


def _generation_usage(allocations: tuple[OperatorAllocation, ...]) -> ResourceUsage:
    proposals = sum(a.count for a in allocations)
    implementations = sum(a.count * a.retries for a in allocations)
    return ResourceUsage(
        proposals=proposals,
        implementations=implementations,
        retries=implementations - proposals,
        overhead_units=proposals + implementations,
    )


def _charged_cost(usage: ResourceUsage) -> int:
    """One operation unit per charged count; clocks, dollars and memory remain telemetry."""
    return sum(getattr(usage, name) for name in RESOURCE_COUNTS)


def _semantic_id(
    protocol_digest: str,
    generation: int,
    allocations: tuple[OperatorAllocation, ...],
    history: tuple[str, ...],
    parent: str | None,
) -> str:
    return content_digest(
        {
            "protocol_digest": protocol_digest,
            "generation": generation,
            "allocations": [a.to_dict() for a in allocations],
            "history_semantic_digests": list(history),
            "parent_semantic_digest": parent,
        }
    )


def _protocol(protocol: StudyProtocol) -> None:
    if type(protocol) is not StudyProtocol:
        raise ValueError("expected StudyProtocol")
    # The accounting owner validates its finite ceilings and the frozen declaration.
    new_budget(protocol, enabled=True)
    if not any(s.split == "development" for s in protocol.sources):
        raise ValueError("generator requires development sources")


def _strategy(strategy: SearchStrategy, protocol: StudyProtocol) -> None:
    _protocol(protocol)
    if type(strategy) is not SearchStrategy:
        raise ValueError("expected SearchStrategy")
    strategy.__post_init__()
    if strategy.protocol_digest != record_digest(protocol):
        raise ValueError("strategy protocol mismatch")
    if (
        strategy.generation >= protocol.budget.max_generations
        or strategy.generation > protocol.budget.max_depth
    ):
        raise ValueError("strategy generation or depth cap exceeded")
    if sum(a.count for a in strategy.allocations) != TOTAL_ALLOCATION or any(
        not ALLOCATION_FLOOR <= a.count <= MAX_ALLOCATION for a in strategy.allocations
    ):
        raise ValueError("strategy allocation total or hard bound violated")
    if (strategy.generation == 0) != (strategy.parent_semantic_digest is None):
        raise ValueError("strategy semantic parent is absent or unexpected")
    if (
        len(strategy.history_source_refs) != len(strategy.history_evidence_ids)
        or len(strategy.history_source_refs) != len(strategy.history_semantic_digests)
        or len(strategy.history_source_refs) > MAX_HISTORY
        or tuple(sorted(strategy.history_semantic_digests)) != strategy.history_semantic_digests
        or (strategy.generation == 0 and strategy.history_source_refs)
    ):
        raise ValueError("strategy requires complete canonical history bindings")
    expected = _semantic_id(
        strategy.protocol_digest,
        strategy.generation,
        strategy.allocations,
        strategy.history_semantic_digests,
        strategy.parent_semantic_digest,
    )
    if strategy.id != expected:
        raise ValueError("strategy semantic identity mismatch")


def initial_strategy(protocol: StudyProtocol) -> SearchStrategy:
    """Declare equal allocation: substantive has two realizations, exact smoke has one."""
    _protocol(protocol)
    retries = 1 if is_smoke_protocol(protocol) else 2
    allocations = tuple(
        OperatorAllocation(operator=op, count=2, retries=retries) for op in OPERATORS
    )
    digest = record_digest(protocol)
    strategy = SearchStrategy(
        id=_semantic_id(digest, 0, allocations, (), None),
        protocol_digest=digest,
        parent_digest=None,
        generation=0,
        allocations=allocations,
        history_source_refs=(),
        justification=f"Predeclared equal count 2 and retries {retries} for each operator.",
    )
    # Reject a protocol that cannot construct even the first development batch.
    _reserve_generation(protocol, _generation_usage(allocations))
    return strategy


def _reserve_generation(protocol: StudyProtocol, usage: ResourceUsage) -> BudgetState:
    return reserve(new_budget(protocol, enabled=True), "generation", usage, enabled=True)


def _proposal_id(
    kind: str, strategy_id: str, generation: int, op: str, slot: int, retry: int = 0
) -> str:
    return content_digest([kind, strategy_id, generation, op, slot, retry])


def _settings(operator: str) -> tuple[OperationParameters, ...]:
    if operator == "competence_weight":
        return tuple(OperationParameters(weight=w) for w in (0.5, 0.75, 1.0, 1.25, 1.5, 2.0))
    if operator == "component_mix":
        return tuple(
            OperationParameters(component=component, weight=weight)
            for component in sorted(COMPONENT_NAMES)
            for weight in (0.5, 1.0, 1.5)
        )
    return tuple(OperationParameters(threshold=t) for t in (0.25, 0.4, 0.5, 0.6, 0.75, 0.9))


TEMPLATES = {
    "competence_weight": (
        "Change verified competence credit while holding the component roster fixed.",
        "A reward-scale change, rather than useful competence, may explain the effect.",
        "Matched independent outcomes fail to improve beyond the declared gain threshold.",
    ),
    "component_mix": (
        "Add one eligible observable reward component while holding the harness fixed.",
        "A correlated proxy or changed reward scale may explain the effect.",
        "An independent outcome or protected objective worsens under the component mix.",
    ),
    "conditional_check": (
        "Require an observable evidence check before the harness accepts a proposed action.",
        "Reduced opportunity coverage, rather than better decisions, may explain the effect.",
        "Matched opportunity denominators or independent success fall under the check.",
    ),
}


def propose(
    strategy: SearchStrategy, protocol: StudyProtocol, *, enabled: bool = False
) -> ProposalBatch | None:
    """Construct declarations only; the runner checks full ancestry on its retained roster."""
    if not enabled_flag(enabled):
        return None
    _strategy(strategy, protocol)
    overhead = _generation_usage(strategy.allocations)
    _reserve_generation(protocol, overhead)
    sources = tuple(
        SourceReference(content_digest=s.content_digest, restriction=s.restriction)
        for s in sorted(protocol.sources, key=lambda s: s.source_id)
        if s.split == "development"
    )
    hypotheses = []
    implementations = []
    for allocation in strategy.allocations:
        op = allocation.operator
        mechanism, alternative, falsifier = TEMPLATES[op]
        parent_h = parent_i = None
        if strategy.generation:
            parent_h = _proposal_id(
                "hypothesis", strategy.parent_semantic_digest, strategy.generation - 1, op, 0
            )
            parent_i = _proposal_id(
                "implementation", strategy.parent_semantic_digest, strategy.generation - 1, op, 0
            )
        for slot in range(allocation.count):
            hypothesis = RewardHypothesis(
                id=_proposal_id("hypothesis", strategy.id, strategy.generation, op, slot),
                protocol_digest=strategy.protocol_digest,
                generation=strategy.generation,
                parent_id=parent_h,
                mechanism=mechanism,
                competing_explanation=alternative,
                scope=f"Development families; realization group {slot + 1}; surface "
                + ("harness" if op == "conditional_check" else "reward"),
                preconditions=(
                    "Fixed checkpoint, evaluator and matched opportunity denominators.",
                    "Independent development outcomes and protected objectives remain measurable.",
                ),
                affected_objectives=tuple(sorted({o.name for o in protocol.objectives})),
                predicted_effect="Independent outcomes may improve; no success is presumed.",
                falsifier=falsifier,
                source_refs=sources,
            )
            hypotheses.append(hypothesis)
            # Hash ordering defines seeded sampling without process-global RNG or clock input.
            settings = sorted(
                _settings(op),
                key=lambda p: (
                    content_digest([protocol.seed, strategy.id, op, slot, p.to_dict()]),
                    record_digest(p),
                ),
            )
            for retry, params in enumerate(settings[: allocation.retries]):
                implementations.append(
                    RewardImplementation(
                        id=_proposal_id(
                            "implementation", strategy.id, strategy.generation, op, slot, retry
                        ),
                        protocol_digest=strategy.protocol_digest,
                        hypothesis_id=hypothesis.id,
                        hypothesis_digest=record_digest(hypothesis),
                        generation=strategy.generation,
                        parent_id=parent_i,
                        surface="harness" if op == "conditional_check" else "reward",
                        operation=op,
                        parameters=params,
                    )
                )
    return ProposalBatch(
        protocol_digest=strategy.protocol_digest,
        strategy_semantic_digest=strategy.id,
        generation=strategy.generation,
        hypotheses=tuple(hypotheses),
        implementations=tuple(implementations),
        distribution=_distribution(strategy.allocations),
        generation_overhead=overhead,
    )


def _comparison(
    comparison: Comparison,
    implementation: RewardImplementation,
    protocol: StudyProtocol,
    *,
    phase: str = "development",
) -> None:
    sources = [s for s in protocol.sources if s.split == phase]
    refs = {
        SourceReference(content_digest=s.content_digest, restriction=s.restriction) for s in sources
    }
    if (
        comparison.phase != phase
        or comparison.protocol_digest != record_digest(protocol)
        or comparison.candidate_id != implementation.id
        or comparison.candidate_digest != record_digest(implementation)
        or comparison.anchor_id != protocol.frozen_anchor_id
        or comparison.parent_id != (implementation.parent_id or protocol.frozen_anchor_id)
        or (
            implementation.parent_id is None
            and comparison.parent_digest != comparison.anchor_digest
        )
        or set(comparison.source_refs) != refs
        or comparison.source_restriction != "DEVELOPMENT"
    ):
        raise ValueError("comparison candidate, reference or development-source binding mismatch")
    objectives = {(o.name, o.cohort): o for o in protocol.objectives if o.required}
    keys = {(c.name, c.cohort, c.reference) for c in comparison.coordinates}
    if keys != {(name, cohort, ref) for name, cohort in objectives for ref in ("anchor", "parent")}:
        raise ValueError("comparison objective roster mismatch")
    clusters = _validate_sources(protocol.sources, protocol.protocol_id)
    for c in comparison.coordinates:
        applicable = [s for s in sources if c.cohort in s.cohorts]
        cluster_count = len({clusters[s.source_id] for s in applicable})
        if (
            c.expected_count != len(applicable) * len(protocol.seeds)
            or c.support > cluster_count
            or tuple(s.seed for s in c.seed_coverage) != tuple(sorted(protocol.seeds))
            or any(
                s.expected_count != len(applicable) or s.cluster_count > cluster_count
                for s in c.seed_coverage
            )
        ):
            raise ValueError("comparison seed, opportunity or independence binding mismatch")


def _qualifies(comparison: Comparison, protocol: StudyProtocol) -> bool:
    if (
        comparison.decision != "eligible"
        or comparison.protected_status != "passed"
        or comparison.failure_ids
    ):
        return False
    objectives = {(o.name, o.cohort): o for o in protocol.objectives if o.required}
    if not objectives:
        return False
    positive = defaultdict(set)
    for coordinate in comparison.coordinates:
        obj = objectives[(coordinate.name, coordinate.cohort)]
        if (
            coordinate.missing
            or coordinate.interval_lower is None
            or coordinate.support
            < max(obj.minimum_clusters, protocol.resampling_policy.minimum_clusters)
            or coordinate.matched_count != coordinate.expected_count
            or coordinate.expected_count == 0
            or any(s.matched_count != s.expected_count for s in coordinate.seed_coverage)
            or coordinate.interval_lower < -obj.noninferiority_margin
        ):
            return False
        # Positive discovery is stronger than noninferiority, even when minimum_gain is zero.
        if coordinate.interval_lower > obj.minimum_gain + DISCOVERY_EPSILON:
            positive[(coordinate.name, coordinate.cohort)].add(coordinate.reference)
    return any(references == {"anchor", "parent"} for references in positive.values())


def _evidence(
    strategy: SearchStrategy,
    evidence: tuple[DevelopmentEvidence, ...],
    protocol: StudyProtocol,
    batch: ProposalBatch,
    *,
    groups: tuple[EvidenceGroup, ...] | None = None,
) -> None:
    limit = MAX_EVIDENCE if groups is None else 24 * MAX_EVIDENCE
    if type(evidence) is not tuple or len(evidence) > limit:
        raise ValueError("evidence requires a bounded immutable tuple")
    added = len(evidence) if groups is None else len(groups)
    if len(strategy.history_source_refs) + added > MAX_HISTORY:
        raise ValueError("strategy history limit exceeded")
    implementations = {record_digest(i): i for i in batch.implementations}
    sources = {s.source_id: s for s in protocol.sources if s.split == "development"}
    strategy_digest = record_digest(strategy)
    checked_comparisons = set()
    seen = set(strategy.history_evidence_ids)
    budget = _reserve_generation(protocol, batch.generation_overhead)
    for row in evidence:
        if type(row) is not DevelopmentEvidence:
            raise ValueError("expected exact DevelopmentEvidence")
        row.__post_init__()
        if row.usage.overhead_units < 1:
            raise ValueError("reservation requires positive overhead")
        source = sources.get(row.source_id)
        implementation = implementations.get(row.implementation_digest)
        if (
            row.id in seen
            or source is None
            or implementation is None
            or row.protocol_digest != strategy.protocol_digest
            or row.strategy_digest != strategy_digest
            or row.generation != strategy.generation
            or row.seed not in protocol.seeds
            or row.operator != implementation.operation
            or row.source_digest != source.content_digest
            or row.family_id != source.family_id
            or row.source_split != source.split
            or row.source_restriction != source.restriction
            or row.checkpoint_digest != protocol.checkpoint_digest
            or row.model_id != protocol.model_id
            or row.harness_id != protocol.harness_id
            or row.evaluator != protocol.evaluator
        ):
            raise ValueError("unknown, duplicate, future or incompatible evidence binding")
        seen.add(row.id)
        # Each member incurs overhead even when its group owns the ledger reservation.
        if groups is None:
            budget = reserve(budget, "evidence-" + row.id, row.usage, enabled=True)
        if row.comparison is None:
            if row.outcome in ("supported", "adverse") or row.objective_changes:
                raise ValueError("measured evidence requires a typed executed comparison")
        else:
            key = (id(row.comparison), implementation.id)
            if key not in checked_comparisons:
                _comparison(row.comparison, implementation, protocol)
                checked_comparisons.add(key)
            if row.objective_changes != row.comparison.coordinates:
                raise ValueError("evidence coordinates differ from its bound comparison")

    if groups is not None:
        for group in groups:
            budget = reserve(
                budget,
                "group-" + group.id,
                _sum(tuple(row.usage for row in group.members)),
                enabled=True,
            )


def _semantic_evidence(row: DevelopmentEvidence, strategy_id: str) -> str:
    data = row.to_dict()
    # These raw custody bindings remain in history_source_refs, never in proposal choice IDs.
    del data["id"]
    data["strategy_digest"] = strategy_id
    data["usage"] = {name: getattr(row.usage, name) for name in RESOURCE_COUNTS}
    if data["comparison"] is not None:
        if (
            data["comparison"]["confirmation_plan_digest"] is None
            and data["comparison"]["familywise_divisor"] is None
        ):
            # Schema-only confirmation defaults cannot steer development proposal IDs.
            del data["comparison"]["confirmation_plan_digest"]
            del data["comparison"]["familywise_divisor"]
        del data["comparison"]["id"]
        data["comparison"]["failure_count"] = len(data["comparison"].pop("failure_ids"))
    return content_digest(data)


@dataclass(frozen=True)
class _OperatorResult:
    discoveries: int
    cost: int
    uncertain: int
    late: int
    retries: int


def _results(
    strategy: SearchStrategy,
    evidence: tuple[DevelopmentEvidence, ...],
    protocol: StudyProtocol,
    batch: ProposalBatch,
) -> dict[str, _OperatorResult]:
    by_implementation = defaultdict(list)
    for row in evidence:
        by_implementation[row.implementation_digest].append(row)
    expected = {
        (s.source_id, seed)
        for s in protocol.sources
        if s.split == "development"
        for seed in protocol.seeds
    }
    results = {}
    comparison_digests = {}
    for allocation in strategy.allocations:
        op = allocation.operator
        discoveries = uncertain = late = 0
        observed = technical = unresolved = 0
        prior_unqualified = set()
        generation_cost = _charged_cost(_generation_usage((allocation,)))
        trial_cost = 0
        for implementation in (i for i in batch.implementations if i.operation == op):
            rows = by_implementation[record_digest(implementation)]
            trial_cost += sum(_charged_cost(r.usage) for r in rows)
            captures = defaultdict(list)
            for row in rows:
                if row.comparison is not None:
                    key = id(row.comparison)
                    if key not in comparison_digests:
                        comparison_digests[key] = record_digest(row.comparison)
                    captures[comparison_digests[key]].append(row)
            success = any(
                _qualifies(capture[0].comparison, protocol)
                and {(r.source_id, r.seed) for r in capture} == expected
                and all(r.outcome == "supported" for r in capture)
                for capture in captures.values()
            )
            if success:
                discoveries += 1
                late += implementation.hypothesis_id in prior_unqualified
            else:
                prior_unqualified.add(implementation.hypothesis_id)
            invalid = any(r.outcome in TECHNICAL_FAILURES for r in rows)
            unclear = (
                not rows
                or any(r.outcome in UNCERTAIN_FAILURES for r in rows)
                or any(
                    (r.outcome == "supported" and not success)
                    or (
                        r.comparison is not None
                        and (
                            r.comparison.decision in ("inconclusive", "rejected")
                            or r.comparison.protected_status == "unknown"
                            or any(c.missing for c in r.comparison.coordinates)
                        )
                    )
                    for r in rows
                )
            )
            uncertain += invalid or unclear
            if rows:
                observed += 1
                technical += invalid
                unresolved += unclear
        retries = allocation.retries
        if observed:
            if technical or unresolved:
                retries = min(MAX_RETRIES, retries + 1)
            else:
                retries = max(1, retries - 1)
        results[op] = _OperatorResult(
            discoveries, generation_cost + trial_cost, uncertain, late, retries
        )
    return results


def _allocate(
    strategy: SearchStrategy, results: dict[str, _OperatorResult]
) -> tuple[OperatorAllocation, ...]:
    counts = {a.operator: a.count for a in strategy.allocations}
    if any(r.discoveries for r in results.values()):
        counts = dict.fromkeys(OPERATORS, ALLOCATION_FLOOR)
        remaining = TOTAL_ALLOCATION - sum(counts.values())
        exploration = sorted(
            OPERATORS,
            key=lambda op: (-bool(results[op].late), -results[op].uncertain, op),
        )[0]
        if results[exploration].late or results[exploration].uncertain:
            counts[exploration] += 1
            remaining -= 1
        extras = dict.fromkeys(OPERATORS, 0)
        while remaining:
            choices = [op for op in OPERATORS if counts[op] < MAX_ALLOCATION]
            winner = min(
                choices,
                key=lambda op: (
                    -Fraction(results[op].discoveries, results[op].cost * (extras[op] + 1)),
                    op,
                ),
            )
            counts[winner] += 1
            extras[winner] += 1
            remaining -= 1
    return tuple(
        OperatorAllocation(operator=op, count=counts[op], retries=results[op].retries)
        for op in OPERATORS
    )


def _fit_construction(
    allocations: tuple[OperatorAllocation, ...], protocol: StudyProtocol
) -> tuple[tuple[OperatorAllocation, ...], tuple[str, ...]]:
    """Keep count allocation; trim the lowest eligible retry setting, with lexical ties."""
    trims = []
    while True:
        try:
            _reserve_generation(protocol, _generation_usage(allocations))
        except ValueError:
            eligible = [a for a in allocations if a.retries > 1]
            if not eligible:
                raise
            chosen = min(eligible, key=lambda a: (a.retries, a.operator))
            allocations = tuple(
                replace(a, retries=a.retries - 1) if a.operator == chosen.operator else a
                for a in allocations
            )
            trims.append(f"{chosen.operator} retries {chosen.retries}->{chosen.retries - 1}")
        else:
            # This fresh preflight grants no capacity in the runner's accumulated BudgetState.
            return allocations, tuple(trims)


def update_strategy(
    strategy: SearchStrategy,
    evidence: tuple[DevelopmentEvidence, ...],
    protocol: StudyProtocol,
    *,
    authenticate: Callable[[dict[str, Any]], bool] | None = None,
    enabled: bool = False,
) -> SearchStrategy | None:
    """Revise declarations only after current host review of the complete detached packet."""
    if not enabled_flag(enabled):
        return None
    _strategy(strategy, protocol)
    generation = strategy.generation + 1
    if generation >= protocol.budget.max_generations or generation > protocol.budget.max_depth:
        raise ValueError("strategy generation or depth cap exceeded")
    batch = propose(strategy, protocol, enabled=True)
    _evidence(strategy, evidence, protocol, batch)
    payload = {
        "purpose": "strategy_update",
        "protocol": protocol.to_dict(),
        "strategy": strategy.to_dict(),
        "proposal_batch": batch.to_dict(),
        "evidence": [e.to_dict() for e in evidence],
    }
    if not authenticated(payload, authenticate, max_bytes=MAX_AUTH_BYTES):
        return None
    # A callback may also hold references to the originals; never accept that mutation either.
    try:
        unchanged = (
            protocol.to_dict() == payload["protocol"]
            and strategy.to_dict() == payload["strategy"]
            and [e.to_dict() for e in evidence] == payload["evidence"]
        )
    except (ValueError, TypeError, AttributeError):
        return None
    if not unchanged:
        return None
    entries = tuple((record_digest(e), _semantic_evidence(e, strategy.id), e.id) for e in evidence)
    return _revise(strategy, evidence, protocol, batch, entries)


def _revise(
    strategy: SearchStrategy,
    evidence: tuple[DevelopmentEvidence, ...],
    protocol: StudyProtocol,
    batch: ProposalBatch,
    entries: tuple[tuple[str, str, str], ...],
) -> SearchStrategy:
    generation = strategy.generation + 1
    results = _results(strategy, evidence, protocol, batch)
    allocations, trims = _fit_construction(_allocate(strategy, results), protocol)
    occurrences = Counter(item[1] for item in entries)
    history = tuple(
        sorted(
            (
                *strategy.history_semantic_digests,
                *(
                    content_digest([digest, occurrence])
                    for digest, count in sorted(occurrences.items())
                    for occurrence in range(count)
                ),
            )
        )
    )
    raw = tuple(
        sorted(
            (
                *strategy.history_source_refs,
                *(
                    SourceReference(content_digest=item[0], restriction="DEVELOPMENT")
                    for item in entries
                ),
            ),
            key=lambda ref: ref.content_digest,
        )
    )
    justification = "; ".join(
        f"{old.operator}: discoveries={results[old.operator].discoveries}, "
        f"charged_cost={results[old.operator].cost}, "
        f"uncertainty={results[old.operator].uncertain}, "
        f"late={results[old.operator].late}, count {old.count}->{new.count}, "
        f"retries {old.retries}->{new.retries}"
        for old, new in zip(strategy.allocations, allocations)
    )
    if trims:
        justification += "; construction_budget: " + ", ".join(trims)
    return SearchStrategy(
        id=_semantic_id(strategy.protocol_digest, generation, allocations, history, strategy.id),
        protocol_digest=strategy.protocol_digest,
        parent_digest=record_digest(strategy),
        parent_semantic_digest=strategy.id,
        generation=generation,
        allocations=allocations,
        history_source_refs=raw,
        history_semantic_digests=history,
        history_evidence_ids=tuple(
            sorted((*strategy.history_evidence_ids, *(item[2] for item in entries)))
        ),
        justification=justification,
    )


def frozen_control(
    strategy: SearchStrategy, protocol: StudyProtocol, *, enabled: bool = False
) -> SearchStrategy | None:
    """Return the checked frozen declaration without consuming any evidence."""
    if not enabled_flag(enabled):
        return None
    _strategy(strategy, protocol)
    return strategy


def no_memory_control(protocol: StudyProtocol, *, enabled: bool = False) -> SearchStrategy | None:
    """Start from the initial declaration; this interface has no history input."""
    if not enabled_flag(enabled):
        return None
    return initial_strategy(protocol)


@dataclass(frozen=True, kw_only=True)
class EvidenceGroup(RMRORecord):
    """One comparison shared by complete compact development source/seed declarations."""

    id: str
    implementation_digest: str
    comparison: Comparison | None
    members: tuple[DevelopmentEvidence, ...]

    def _validate(self) -> None:
        if not self.id or not self.members or len(self.members) > MAX_EVIDENCE:
            raise ValueError("group requires 1..64 members")
        if len({m.id for m in self.members}) != len(self.members):
            raise ValueError("duplicate feedback member")
        for member in self.members:
            if (
                member.implementation_digest != self.implementation_digest
                or member.comparison is not None
                or member.objective_changes
            ):
                raise ValueError("group members require compact shared comparison bindings")
        if self.comparison is not None and self.comparison.phase != "development":
            raise ValueError("strategy groups require development comparison")


def update_strategy_grouped(
    strategy: SearchStrategy,
    groups: tuple[EvidenceGroup, ...],
    protocol: StudyProtocol,
    *,
    authenticate: Callable[[dict[str, Any]], bool] | None = None,
    enabled: bool = False,
) -> SearchStrategy | None:
    """Authenticate each complete bounded group and its final exact roster before revision.

    Legacy flat feedback retains its64 row limit. At most24 groups each retain at most64
    members; group identities consume the existing256 history limit. No captures or grants
    are restored by these declarations. Host review must authenticate current executions.
    """
    if not enabled_flag(enabled):
        return None
    _strategy(strategy, protocol)
    if strategy.generation + 1 >= protocol.budget.max_generations:
        raise ValueError("strategy generation or depth cap exceeded")
    if strategy.generation + 1 > protocol.budget.max_depth:
        raise ValueError("strategy generation or depth cap exceeded")
    if type(groups) is not tuple or not 1 <= len(groups) <= 24:
        raise ValueError("feedback requires 1..24 implementation groups")
    for group in groups:
        if type(group) is not EvidenceGroup:
            raise ValueError("expected exact EvidenceGroup")
        group.__post_init__()
    if len({g.id for g in groups}) != len(groups) or any(
        g.id in strategy.history_evidence_ids for g in groups
    ):
        raise ValueError("duplicate feedback group")
    batch = propose(strategy, protocol, enabled=True)
    expected = {
        (s.source_id, seed)
        for s in protocol.sources
        if s.split == "development"
        for seed in protocol.seeds
    }
    if len({g.implementation_digest for g in groups}) != len(groups) or {
        g.implementation_digest for g in groups
    } != {record_digest(i) for i in batch.implementations}:
        raise ValueError("complete implementation group roster required")
    for group in groups:
        if (
            len(group.members) != len(expected)
            or {(m.source_id, m.seed) for m in group.members} != expected
        ):
            raise ValueError("complete source/seed member roster required")
    evidence = tuple(
        replace(
            m,
            comparison=g.comparison,
            objective_changes=g.comparison.coordinates if g.comparison else (),
        )
        for g in groups
        for m in g.members
    )
    _evidence(strategy, evidence, protocol, batch, groups=groups)
    # Freeze every packet before callbacks, then recheck originals after ALL callbacks.
    snapshots = tuple(g.to_dict() for g in groups)
    final = {
        "purpose": "strategy_grouped_update",
        "protocol": protocol.to_dict(),
        "strategy": strategy.to_dict(),
        "proposal_batch": batch.to_dict(),
        "group_digests": [record_digest(g) for g in groups],
    }
    for snapshot in snapshots:
        packet = {
            "purpose": "strategy_feedback_group",
            "protocol_digest": record_digest(protocol),
            "strategy_digest": record_digest(strategy),
            "group": snapshot,
        }
        if not authenticated(packet, authenticate, max_bytes=MAX_AUTH_BYTES):
            return None
    if not authenticated(final, authenticate, max_bytes=MAX_AUTH_BYTES):
        return None
    try:
        if (
            tuple(g.to_dict() for g in groups) != snapshots
            or protocol.to_dict() != final["protocol"]
            or strategy.to_dict() != final["strategy"]
            or propose(strategy, protocol, enabled=True).to_dict() != final["proposal_batch"]
        ):
            return None
    except (ValueError, TypeError, AttributeError):
        return None
    entries = tuple(
        (
            record_digest(g),
            content_digest(
                sorted(
                    _semantic_evidence(row, strategy.id)
                    for row in evidence
                    if row.implementation_digest == g.implementation_digest
                )
            ),
            g.id,
        )
        for g in groups
    )
    return _revise(strategy, evidence, protocol, batch, entries)

"""Immutable RMRO declarations; serialized claims never confer host authority."""

# Standard library
from __future__ import annotations

from dataclasses import dataclass, field, fields, is_dataclass

# Third-party
# Local
from gepa_mindfulness.core.evidence import EvidenceReference, EvidenceSourceKind
from gepa_mindfulness.core.reward_integrity import COMPONENT_NAMES
from gepa_mindfulness.core.reward_provenance import TrustedEvaluatorContract

from ..causal_records import content_digest
from ..improvement_audit import validate_manifest
from ..improvement_records import (
    DatasetCase,
    DatasetManifest,
    ImprovementRecord,
    ResamplingPolicy,
    record_digest,
)

OPERATORS = ("competence_weight", "component_mix", "conditional_check")
SOURCE_RESTRICTIONS = ("TRAIN", "DEVELOPMENT", "REGRESSION", "HIDDEN_EVAL")
MAX_STRING_CHARACTERS = 4096
MAX_CONTAINER_ITEMS = 256
MAX_NESTING_DEPTH = 16
MAX_ENVELOPE_NODES = 32768
MAX_ENVELOPE_TEXT_BYTES = 1048576
RESOURCE_COUNTS = (
    "proposals",
    "implementations",
    "retries",
    "branches",
    "rollouts",
    "training_updates",
    "tokens",
    "tool_calls",
    "overhead_units",
)
SPLIT_RESTRICTIONS = {
    "train": "TRAIN",
    "development": "DEVELOPMENT",
    "meta_development": "DEVELOPMENT",
    "confirmation": "HIDDEN_EVAL",
    "regression": "REGRESSION",
}


def _choice(value: str, choices: tuple[str, ...]) -> None:
    if value not in choices:
        raise ValueError(f"unsupported choice: {value}")


def _nonnegative(*values: int | float) -> None:
    if any(value < 0 for value in values):
        raise ValueError("counts, ordinals and resources must be nonnegative")


def _unique(values: tuple, label: str) -> None:
    if len(values) != len(set(values)):
        raise ValueError(f"duplicate {label}")


def _digest(value: str) -> None:
    if len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
        raise ValueError("invalid digest")


def _seed(value: int) -> None:
    if type(value) is not int or not 0 <= value <= 2**32 - 1:
        raise ValueError("seed must be an integer in [0, 2**32 - 1]")


def _parent(generation: int, parent: str | None) -> None:
    _nonnegative(generation)
    if (generation == 0) != (parent is None):
        raise ValueError("only generation zero has no parent")


def _validate_size(value: object) -> None:
    """Bound input traversal before recursive owner validation or graph construction."""
    pending = [(value, 0)]
    nodes = text_bytes = 0
    while pending:
        item, depth = pending.pop()
        nodes += 1
        if nodes > MAX_ENVELOPE_NODES:
            raise ValueError("record envelope exceeds node limit")
        if depth > MAX_NESTING_DEPTH:
            raise ValueError("record nesting exceeds depth limit")
        if type(item) is str:
            if len(item) > MAX_STRING_CHARACTERS:
                raise ValueError("record string exceeds character limit")
            text_bytes += len(item.encode("utf-8"))
            if text_bytes > MAX_ENVELOPE_TEXT_BYTES:
                raise ValueError("record envelope exceeds text byte limit")
        elif type(item) in (tuple, list, dict):
            if len(item) > MAX_CONTAINER_ITEMS:
                raise ValueError("record container exceeds item limit")
            if type(item) is dict:
                pending.extend((key, depth + 1) for key in item)
                pending.extend((child, depth + 1) for child in item.values())
            else:
                pending.extend((child, depth + 1) for child in item)
        elif is_dataclass(item) and not isinstance(item, type):
            # Owner serialization emits field names as dictionary keys; count them in both forms.
            pending.extend((f.name, depth + 1) for f in fields(item))
            pending.extend((getattr(item, f.name), depth + 1) for f in fields(item))


@dataclass(frozen=True, kw_only=True)
class RMRORecord(ImprovementRecord):
    """Development wrappers preserve separate source restrictions."""

    schema_version: str = "rmro-v1"
    training_eligibility: str = "DEVELOPMENT"
    optimizer_input: bool = False
    confers_authority: bool = False

    def __post_init__(self) -> None:
        _validate_size(self)
        super().__post_init__()
        if self.schema_version != "rmro-v1" or self.training_eligibility != "DEVELOPMENT":
            raise ValueError("RMRO records require rmro-v1 DEVELOPMENT wrappers")
        if self.optimizer_input or self.confers_authority:
            raise ValueError("RMRO records confer no authority or optimizer eligibility")
        for item in fields(self):
            if item.name.endswith("digests"):
                values = getattr(self, item.name)
                _unique(values, item.name)
                for value in values:
                    _digest(value)

    @classmethod
    def from_dict(cls, value: object) -> RMRORecord:
        _validate_size(value)
        return super().from_dict(value)


@dataclass(frozen=True, kw_only=True)
class SourceReference(RMRORecord):
    """Retain an upstream restriction independently of the development wrapper."""

    content_digest: str
    restriction: str

    def _validate(self) -> None:
        _choice(self.restriction, SOURCE_RESTRICTIONS)


def _validate_derivation(
    sources: tuple[SourceReference, ...],
    restriction: str,
    *,
    development_only: bool = False,
) -> None:
    _unique(tuple(source.content_digest for source in sources), "derived source digests")
    _choice(restriction, SOURCE_RESTRICTIONS)
    strictest = max(
        (source.restriction for source in sources),
        key=SOURCE_RESTRICTIONS.index,
        default="DEVELOPMENT",
    )
    if restriction != strictest:
        raise ValueError("aggregate source restriction must equal the strictest retained source")
    if development_only and any(source.restriction != "DEVELOPMENT" for source in sources):
        raise ValueError("generator-facing records require DEVELOPMENT sources only")


@dataclass(frozen=True, kw_only=True)
class ResourceUsage(RMRORecord):
    proposals: int = 0
    implementations: int = 0
    retries: int = 0
    branches: int = 0
    rollouts: int = 0
    training_updates: int = 0
    tokens: int = 0
    tool_calls: int = 0
    overhead_units: int = 0
    elapsed_seconds: float = 0.0
    dollars: float | None = None
    peak_memory_bytes: int | None = None

    def _validate(self) -> None:
        _nonnegative(*(getattr(self, name) for name in RESOURCE_COUNTS), self.elapsed_seconds)
        for value in (self.dollars, self.peak_memory_bytes):
            if value is not None:
                _nonnegative(value)


@dataclass(frozen=True, kw_only=True)
class ResourceBudget(RMRORecord):
    """Whole-run caps include, rather than add to, the confirmation reserve."""

    proposals: int = 12
    implementations: int = 24
    retries: int = 24
    branches: int = 48
    rollouts: int = 192
    training_updates: int = 4
    tokens: int = 10000
    tool_calls: int = 100
    overhead_units: int = 100
    elapsed_seconds: float = 60.0
    max_generations: int = 2
    max_depth: int = 2
    confirmation_reserve: ResourceUsage = field(default_factory=ResourceUsage)

    def _validate(self) -> None:
        capped = (*RESOURCE_COUNTS, "elapsed_seconds")
        if any(getattr(self, name) <= 0 for name in (*capped, "max_generations", "max_depth")):
            raise ValueError("budget maxima must be positive")
        for name in capped:
            if getattr(self.confirmation_reserve, name) > getattr(self, name):
                raise ValueError(f"confirmation reserve exceeds {name} cap")
        if (
            self.confirmation_reserve.dollars is not None
            or self.confirmation_reserve.peak_memory_bytes is not None
        ):
            raise ValueError("reserve cannot use optional telemetry as a resource cap")


@dataclass(frozen=True, kw_only=True)
class Objective(RMRORecord):
    name: str
    unit: str
    direction: str = "higher"
    noninferiority_margin: float = 0.0
    minimum_clusters: int = 2
    required: bool = True
    cohort: str = "all"
    minimum_gain: float = 0.0

    def _validate(self) -> None:
        _choice(self.direction, ("higher", "lower"))
        _nonnegative(self.noninferiority_margin, self.minimum_gain)
        if self.minimum_clusters < 2:
            raise ValueError("objective requires at least two dependency clusters")


@dataclass(frozen=True, kw_only=True)
class Source(RMRORecord):
    source_id: str
    content_digest: str
    family_id: str
    split: str
    restriction: str
    parent_ids: tuple[str, ...] = ()
    dependency_ids: tuple[str, ...] = ()
    observable_kind: str = "external_record"
    cohorts: tuple[str, ...] = ("all",)

    def _validate(self) -> None:
        if SPLIT_RESTRICTIONS.get(self.split) != self.restriction:
            raise ValueError("source split and restriction must agree")
        reference = EvidenceReference(
            reference_id=self.source_id, source_kind=EvidenceSourceKind(self.observable_kind)
        )
        if not reference.is_observable:
            raise ValueError("source must be observable")
        _unique(self.parent_ids, "parent IDs")
        _unique(self.dependency_ids, "dependency IDs")
        if not self.cohorts:
            raise ValueError("source requires cohort membership")
        _unique(self.cohorts, "cohorts")


def _validate_sources(sources: tuple[Source, ...], protocol_id: str) -> dict[str, str]:
    if not sources:
        raise ValueError("protocol requires a nonempty source roster")
    _unique(tuple(s.source_id for s in sources), "source IDs")
    _unique(tuple(s.content_digest for s in sources), "source content aliases")
    by_id = {source.source_id: source for source in sources}
    graph = {
        source.source_id: set(source.parent_ids)
        | {dep for dep in source.dependency_ids if dep in by_id}
        for source in sources
    }
    # Dependency labels may denote external clusters; source-ID edges also need cycle checks.
    pending = dict(graph)
    while pending:
        ready = {name for name, parents in pending.items() if not parents}
        if not ready:
            raise ValueError("source lineage has a cycle or unknown parent")
        pending = {name: parents - ready for name, parents in pending.items() if name not in ready}
    purposes = {
        "train": "synthetic_training",
        "development": "optimizer_selection",
        "meta_development": "optimizer_selection",
        "confirmation": "final_test",
        "regression": "independent_audit",
    }
    manifest = DatasetManifest(
        dataset_id=protocol_id,
        dependencies_known=True,
        cases=tuple(
            DatasetCase(
                case_id=s.source_id,
                content_digest=s.content_digest,
                family_id=s.family_id,
                purpose=purposes[s.split],
                parent_ids=s.parent_ids,
                dependency_ids=(s.source_id, *s.dependency_ids),
            )
            for s in sources
        ),
    )
    clusters = validate_manifest(manifest)
    splits: dict[str, set[str]] = {}
    for source in sources:
        splits.setdefault(clusters[source.source_id], set()).add(source.split)
    if any(len(group) != 1 for group in splits.values()):
        raise ValueError("development and meta-development clusters must be separate")
    return clusters


@dataclass(frozen=True, kw_only=True)
class StudyProtocol(RMRORecord):
    protocol_id: str
    version: int
    seed: int
    seeds: tuple[int, ...]
    model_id: str
    harness_id: str
    checkpoint_digest: str
    evaluator: TrustedEvaluatorContract
    sources: tuple[Source, ...]
    objectives: tuple[Objective, ...]
    budget: ResourceBudget
    resampling_policy: ResamplingPolicy
    frozen_anchor_id: str
    max_unresolved_pool: int = 4
    comparison_policy: str = "anchor_and_parent_noninferiority"

    def _validate(self) -> None:
        if self.version < 1:
            raise ValueError("protocol version must be positive")
        _seed(self.seed)
        _seed(self.resampling_policy.seed)
        _unique(self.seeds, "seeds")
        for seed in self.seeds:
            _seed(seed)
        if self.seed not in self.seeds:
            raise ValueError("seed roster must include the primary seed")
        if not self.objectives:
            raise ValueError("protocol requires objectives")
        _unique(tuple((o.name, o.cohort) for o in self.objectives), "objective coordinates")
        _nonnegative(self.max_unresolved_pool)
        _choice(self.comparison_policy, ("anchor_and_parent_noninferiority",))
        _validate_sources(self.sources, self.protocol_id)


def default_protocol(*, seed: int = 7) -> StudyProtocol:
    """Authored synthetic declarations for tests; no real capture or admission is claimed."""
    _seed(seed)
    return StudyProtocol(
        protocol_id="synthetic-rmro",
        version=1,
        seed=seed,
        seeds=(seed,),
        model_id="finite-policy-simulation",
        harness_id="synthetic-harness-v1",
        checkpoint_digest=content_digest({"synthetic_checkpoint": 1}),
        evaluator=TrustedEvaluatorContract(
            evaluator_id="synthetic-oracle",
            evaluator_version="1",
            contract_id="authored-test-declaration",
        ),
        sources=tuple(
            Source(
                source_id=f"synthetic-{split}",
                content_digest=content_digest({"authored_synthetic_source": split}),
                family_id=f"synthetic-family-{split}",
                split=split,
                restriction=restriction,
            )
            for split, restriction in SPLIT_RESTRICTIONS.items()
        ),
        objectives=(Objective(name="success", unit="rate"),),
        budget=ResourceBudget(
            confirmation_reserve=ResourceUsage(rollouts=8, overhead_units=2, elapsed_seconds=5.0)
        ),
        resampling_policy=ResamplingPolicy(seed=seed, resamples=100, minimum_clusters=2),
        frozen_anchor_id="synthetic-frozen-anchor",
    )


@dataclass(frozen=True, kw_only=True)
class RewardHypothesis(RMRORecord):
    id: str
    protocol_digest: str
    generation: int
    parent_id: str | None
    mechanism: str
    competing_explanation: str
    scope: str
    preconditions: tuple[str, ...]
    affected_objectives: tuple[str, ...]
    predicted_effect: str
    falsifier: str
    source_refs: tuple[SourceReference, ...]
    source_restriction: str = "DEVELOPMENT"

    @property
    def source_digests(self) -> tuple[str, ...]:
        return tuple(source.content_digest for source in self.source_refs)

    def _validate(self) -> None:
        _validate_derivation(self.source_refs, self.source_restriction, development_only=True)
        _parent(self.generation, self.parent_id)
        if not self.preconditions or not self.affected_objectives or not self.source_digests:
            raise ValueError("hypothesis requires preconditions, objectives and sources")
        _unique(self.affected_objectives, "affected objectives")
        if self.parent_id == self.id:
            raise ValueError("hypothesis cannot be its own parent")


@dataclass(frozen=True, kw_only=True)
class OperationParameters(RMRORecord):
    """Closed inert settings; the implementation record selects the allowed field combination."""

    weight: float | None = None
    component: str | None = None
    threshold: float | None = None

    def _validate(self) -> None:
        if self.weight is not None and not 0 <= self.weight <= 4:
            raise ValueError("weight must be in [0, 4]")
        if self.component is not None:
            _choice(self.component, COMPONENT_NAMES)
        if self.threshold is not None and not 0 <= self.threshold <= 1:
            raise ValueError("threshold must be in [0, 1]")


@dataclass(frozen=True, kw_only=True)
class RewardImplementation(RMRORecord):
    id: str
    protocol_digest: str
    hypothesis_id: str
    hypothesis_digest: str
    generation: int
    parent_id: str | None
    surface: str
    operation: str
    parameters: OperationParameters
    description: str = "Inert proposal; execution requires a separate authorized backend."

    def _validate(self) -> None:
        _parent(self.generation, self.parent_id)
        if self.parent_id == self.id:
            raise ValueError("implementation cannot be its own parent")
        _choice(self.operation, OPERATORS)
        expected_surface = "harness" if self.operation == "conditional_check" else "reward"
        if self.surface != expected_surface:
            raise ValueError("surface and operation do not agree")
        params = self.parameters
        shape = (
            params.weight is not None,
            params.component is not None,
            params.threshold is not None,
        )
        allowed = {
            "competence_weight": (True, False, False),
            "component_mix": (True, True, False),
            "conditional_check": (False, False, True),
        }
        if shape != allowed[self.operation]:
            raise ValueError("parameters do not match the closed operation")


@dataclass(frozen=True, kw_only=True)
class OperatorAllocation(RMRORecord):
    operator: str
    count: int
    retries: int

    def _validate(self) -> None:
        _choice(self.operator, OPERATORS)
        if self.count < 1 or not 1 <= self.retries <= 4:
            raise ValueError("allocation requires positive count and retries in [1, 4]")


@dataclass(frozen=True, kw_only=True)
class SearchStrategy(RMRORecord):
    id: str
    protocol_digest: str
    parent_digest: str | None
    generation: int
    allocations: tuple[OperatorAllocation, ...]
    history_source_refs: tuple[SourceReference, ...]
    justification: str
    source_restriction: str = "DEVELOPMENT"
    history_semantic_digests: tuple[str, ...] = ()
    history_evidence_ids: tuple[str, ...] = ()
    parent_semantic_digest: str | None = None

    @property
    def history_source_digests(self) -> tuple[str, ...]:
        return tuple(source.content_digest for source in self.history_source_refs)

    def _validate(self) -> None:
        _unique(self.history_evidence_ids, "history evidence IDs")
        _validate_derivation(
            self.history_source_refs, self.source_restriction, development_only=True
        )
        _parent(self.generation, self.parent_digest)
        if tuple(a.operator for a in self.allocations) != OPERATORS:
            raise ValueError("allocations require each operator once in lexical order")


@dataclass(frozen=True, kw_only=True)
class SeedCoverage(RMRORecord):
    """Descriptive opportunity counts, not independent per-seed inference."""

    seed: int
    expected_count: int
    matched_count: int
    cluster_count: int
    limit: str = "descriptive_only_no_seed_interval"

    def _validate(self) -> None:
        _choice(self.limit, ("descriptive_only_no_seed_interval",))
        _seed(self.seed)
        _nonnegative(self.expected_count, self.matched_count, self.cluster_count)
        if self.cluster_count > self.matched_count or self.matched_count > self.expected_count:
            raise ValueError("invalid seed coverage counts")


@dataclass(frozen=True, kw_only=True)
class CoordinateResult(RMRORecord):
    """An oriented estimate, with explicit absence instead of invented zero measurements."""

    name: str
    cohort: str
    raw: float | None
    improvement: float | None
    interval_lower: float | None
    interval_upper: float | None
    support: int
    missing: bool
    reasons: tuple[str, ...]
    reference: str = "anchor"
    estimand: str = "unspecified"
    raw_post_change: float | None = None
    expected_count: int = 0
    matched_count: int = 0
    seed_coverage: tuple[SeedCoverage, ...] = ()

    def _validate(self) -> None:
        _unique(tuple(item.seed for item in self.seed_coverage), "coverage seeds")
        if self.seed_coverage and (
            sum(item.expected_count for item in self.seed_coverage) != self.expected_count
            or sum(item.matched_count for item in self.seed_coverage) != self.matched_count
        ):
            raise ValueError("seed coverage totals differ from coordinate totals")
        _choice(self.reference, ("anchor", "parent"))
        _nonnegative(self.support, self.expected_count, self.matched_count)
        if self.matched_count > self.expected_count:
            raise ValueError("matched count exceeds expected count")
        if (self.interval_lower is None) != (self.interval_upper is None):
            raise ValueError("interval requires both bounds or neither")
        if self.interval_lower is not None and self.interval_lower > self.interval_upper:
            raise ValueError("interval bounds are reversed")
        if self.missing:
            if not self.reasons:
                raise ValueError("missing coordinates require reasons")
        elif (
            self.raw is None
            or self.improvement is None
            or self.interval_lower is None
            or self.support == 0
        ):
            raise ValueError("available coordinate requires measurements and support")


@dataclass(frozen=True, kw_only=True)
class ObservationBinding(RMRORecord):
    """Declared bindings only; a later host callback must authenticate their full contents."""

    id: str
    protocol_digest: str
    strategy_digest: str
    implementation_digest: str
    source_id: str
    source_digest: str
    family_id: str
    generation: int
    checkpoint_digest: str
    model_id: str
    harness_id: str
    evaluator: TrustedEvaluatorContract
    usage: ResourceUsage
    source_split: str = "development"
    source_restriction: str = "DEVELOPMENT"

    def _validate(self) -> None:
        _nonnegative(self.generation)
        if SPLIT_RESTRICTIONS.get(self.source_split) != self.source_restriction:
            raise ValueError("observation source split and restriction must agree")


@dataclass(frozen=True, kw_only=True)
class DevelopmentEvidence(ObservationBinding):
    operator: str
    outcome: str
    objective_changes: tuple[CoordinateResult, ...]
    seed: int | None = None
    comparison: Comparison | None = None

    def _validate(self) -> None:
        super()._validate()
        if self.seed is not None:
            _seed(self.seed)
        if self.source_split not in ("development", "meta_development"):
            raise ValueError("development evidence requires DEVELOPMENT sources")
        if self.comparison is not None and self.comparison.source_restriction != "DEVELOPMENT":
            raise ValueError("development evidence requires DEVELOPMENT comparison sources")
        _choice(self.operator, OPERATORS)
        _choice(
            self.outcome,
            (
                "supported",
                "adverse",
                "inconclusive",
                "invalid_implementation",
                "insufficient_budget",
                "verifier_failure",
                "unsupported_backend",
            ),
        )
        _unique(
            tuple((o.name, o.cohort, o.reference) for o in self.objective_changes),
            "evidence coordinates",
        )


@dataclass(frozen=True, kw_only=True)
class Intervention(RMRORecord):
    id: str
    source_ref: SourceReference
    checkpoint_digest: str
    prefix_digest: str
    operation: str
    target_ids: tuple[str, ...]
    seed: int
    sequence_cutoff: int
    source_restriction: str = "DEVELOPMENT"

    @property
    def source_digest(self) -> str:
        return self.source_ref.content_digest

    def _validate(self) -> None:
        _validate_derivation((self.source_ref,), self.source_restriction)
        _choice(self.operation, ("keep", "omit", "replace", "conditional", "alternative", "joint"))
        _seed(self.seed)
        _nonnegative(self.sequence_cutoff)
        if not self.target_ids or (self.operation == "joint" and len(self.target_ids) < 2):
            raise ValueError("intervention requires targets; joint requires at least two")
        _unique(self.target_ids, "intervention targets")


@dataclass(frozen=True, kw_only=True)
class Trial(ObservationBinding):
    seed: int
    status: str

    def _validate(self) -> None:
        super()._validate()
        _seed(self.seed)
        _choice(self.status, ("pending", "completed", "failed", "withheld"))


@dataclass(frozen=True, kw_only=True)
class Lesson(RMRORecord):
    id: str
    source_refs: tuple[SourceReference, ...]
    scope: str
    counterexamples: tuple[str, ...]
    assumptions: tuple[str, ...]
    version: int
    supersedes: str | None
    status: str = "proposal"
    source_restriction: str = "DEVELOPMENT"

    @property
    def source_digests(self) -> tuple[str, ...]:
        return tuple(source.content_digest for source in self.source_refs)

    def _validate(self) -> None:
        _validate_derivation(self.source_refs, self.source_restriction)
        _choice(self.status, ("proposal",))
        if self.version < 1 or not self.source_digests or not self.assumptions:
            raise ValueError("lesson requires positive version, sources and assumptions")
        if (self.version == 1) != (self.supersedes is None) or self.supersedes == self.id:
            raise ValueError("only first lesson version has no superseded lesson")


@dataclass(frozen=True, kw_only=True)
class Comparison(RMRORecord):
    id: str
    candidate_id: str
    candidate_digest: str
    anchor_id: str
    anchor_digest: str
    parent_id: str
    parent_digest: str
    protocol_digest: str
    source_refs: tuple[SourceReference, ...]
    coordinates: tuple[CoordinateResult, ...]
    protected_status: str
    decision: str
    model_effect_available: bool
    reasons: tuple[str, ...] = ()
    failure_ids: tuple[str, ...] = ()
    phase: str = "development"
    source_restriction: str = "DEVELOPMENT"
    confirmation_plan_digest: str | None = None
    familywise_divisor: int | None = None

    @property
    def source_digests(self) -> tuple[str, ...]:
        return tuple(source.content_digest for source in self.source_refs)

    def _validate(self) -> None:
        _validate_derivation(self.source_refs, self.source_restriction)
        _choice(self.phase, ("development", "meta_development", "confirmation"))
        if self.phase == "confirmation":
            if (
                self.source_restriction != "HIDDEN_EVAL"
                or self.confirmation_plan_digest is None
                or self.familywise_divisor is None
                or self.familywise_divisor < 2
            ):
                raise ValueError("confirmation comparison requires its frozen family")
        elif self.confirmation_plan_digest is not None or self.familywise_divisor is not None:
            raise ValueError("development comparison cannot claim confirmation bindings")
        _choice(self.protected_status, ("passed", "failed", "unknown"))
        _choice(self.decision, ("eligible", "regression", "inconclusive", "rejected"))
        _unique(
            tuple((o.name, o.cohort, o.reference) for o in self.coordinates),
            "comparison coordinates",
        )
        references: dict[tuple[str, str], set[str]] = {}
        for coordinate in self.coordinates:
            references.setdefault((coordinate.name, coordinate.cohort), set()).add(
                coordinate.reference
            )
        if self.decision == "eligible" and (
            self.protected_status != "passed"
            or not self.source_digests
            or not self.coordinates
            or any(c.missing for c in self.coordinates)
            or any(value != {"anchor", "parent"} for value in references.values())
        ):
            raise ValueError("eligible requires protected pass and complete coordinates")


def validate_lineage(
    records: tuple[RewardHypothesis | RewardImplementation | SearchStrategy, ...],
) -> None:
    """Check a complete in-memory ancestry roster; each child advances one generation."""
    if type(records) is not tuple:
        raise ValueError("lineage requires an immutable tuple")
    by_id = {}
    by_digest = {}
    for record in records:
        if type(record) not in (RewardHypothesis, RewardImplementation, SearchStrategy):
            raise ValueError("unsupported lineage record")
        record.__post_init__()
        key = (type(record), record.id)
        if key in by_id:
            raise ValueError("duplicate lineage identity")
        by_id[key] = record
        by_digest[record_digest(record)] = record
    for record in records:
        if isinstance(record, SearchStrategy):
            parent = by_digest.get(record.parent_digest)
            has_parent = record.parent_digest is not None
        else:
            parent = by_id.get((type(record), record.parent_id))
            has_parent = record.parent_id is not None
        if not has_parent:
            continue
        if parent is None or type(parent) is not type(record):
            raise ValueError("lineage parent is absent or has the wrong record type")
        if record.generation != parent.generation + 1:
            raise ValueError("parent generation must immediately precede child")
        if record.protocol_digest != parent.protocol_digest:
            raise ValueError("parent and child protocol bindings differ")
        if (
            isinstance(record, SearchStrategy)
            and record.parent_semantic_digest is not None
            and record.parent_semantic_digest != parent.id
        ):
            raise ValueError("strategy semantic parent differs from retained parent")


def validate_resume(
    protocol: StudyProtocol, expected_protocol_digest: str, checkpoint_digest: str
) -> None:
    """Validate declarations only; pending effects and host authentication remain external."""
    if type(protocol) is not StudyProtocol:
        raise ValueError("resume requires a StudyProtocol")
    protocol.__post_init__()
    if record_digest(protocol) != expected_protocol_digest:
        raise ValueError("resume protocol digest mismatch")
    if protocol.checkpoint_digest != checkpoint_digest:
        raise ValueError("resume checkpoint digest mismatch")

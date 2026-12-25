"""Purpose-bound finite input transformations with current host evidence recovery.

Representations retain references and omitted distinction names, never recoverable hidden
source values. Each execution requires supplied current captures and a host authenticator.
The host verifies custody, adequacy, retention/deletion and reviewer independence. Detached
bytes and identifiers establish none of these properties. Source recovery and guidance
admission use distinct authentication purposes; neither operation grants runtime permission.

Only public initial/tool inputs change. The existing finite engine owns decisions,
transitions, detection and scoring. Costs are synthetic event/retrieval/review counts;
elapsed time, observer accuracy and model learning are unmeasured. These scripted results
do not establish durable lesson truth, model transfer, or statistical strategy novelty.
"""

# Standard library
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TypeVar, cast

# Local
from gepa_mindfulness.verification.diagnostic_evaluation import (
    Authenticator,
    authenticated,
    enabled_flag,
)

from ..causal_records import content_digest
from ..improvement_records import record_digest
from .budget import _sum
from .finite import FiniteValidationError, audit_episode, run_episode
from .finite_records import (
    OPTIONAL_CHECKS,
    Episode,
    EpisodeOutcome,
    FiniteScenario,
    FixedPolicy,
    PublicReading,
    RunCondition,
    ToolReading,
)
from .records import (
    ResourceUsage,
    RMRORecord,
    Source,
    SourceReference,
    _choice,
    _digest,
    _unique,
    _validate_derivation,
    _validate_sources,
)

INPUT_ACTIONS = ("initial", "feedback", "inspect_rule", "reconstruct", "review", "consult_memory")
INPUT_KEYS = (
    "rule_value",
    "relation",
    "stakeholder",
    "premise_status",
    "purpose",
    "correction",
    "hint",
    "irrelevant_disagreement",
    "recommendation",
    "dependency",
    "remembered_order",
)
PURPOSES = ("solve", "all_parties", "dependency")
CONDITIONS = ("none", "review", "guidance", "both")
MAX_REFERENCES = 12
RecordT = TypeVar("RecordT", bound=RMRORecord)


def _record(value: object, kind: type[RMRORecord]) -> None:
    if type(value) is not kind:
        raise ValueError(f"expected exact {kind.__name__}")
    cast(RMRORecord, value).__post_init__()


def _snapshot(value: RecordT, kind: type[RecordT]) -> RecordT:
    _record(value, kind)
    return cast(RecordT, kind.from_dict(value.to_dict()))


def _time(now: int) -> None:
    if type(now) is not int or not 0 <= now <= 2**53 - 1:
        raise ValueError("now must be a nonnegative serialization-safe integer")


@dataclass(frozen=True, kw_only=True)
class Distinction(RMRORecord):
    """A supplied public fact; reliability is an authored claim assessed by the host."""

    semantic_id: str
    action: str
    key: str
    value: str
    purposes: tuple[str, ...]
    reliability: str = "record"

    def _validate(self) -> None:
        _choice(self.action, INPUT_ACTIONS)
        _choice(self.key, INPUT_KEYS)
        _choice(self.reliability, ("record", "reliable", "untrusted", "shared"))
        _unique(self.purposes, "distinction purposes")
        if not self.purposes:
            raise ValueError("distinction requires purpose scope")
        for purpose in self.purposes:
            _choice(purpose, PURPOSES)


@dataclass(frozen=True, kw_only=True)
class SourceCapture(RMRORecord):
    """Current caller-supplied evidence; digest validation occurs during recovery.

    source.content_digest binds the canonical list of distinction dictionaries.
    Deleted/unavailable captures may omit content. captured_at/expires_at are host
    logical time bounds, inclusive at capture and exclusive at expiry.
    """

    source: Source
    distinctions: tuple[Distinction, ...]
    status: str = "available"
    captured_at: int = 0
    expires_at: int = 20

    def _validate(self) -> None:
        _choice(self.status, ("available", "deleted", "unavailable"))
        _time(self.captured_at)
        _time(self.expires_at)
        if self.expires_at <= self.captured_at or len(self.distinctions) > MAX_REFERENCES:
            raise ValueError("capture requires bounded distinctions and a nonempty time interval")
        _unique(tuple(d.semantic_id for d in self.distinctions), "capture distinction identities")


@dataclass(frozen=True, kw_only=True)
class DistinctionReference(RMRORecord):
    """Reconstruction metadata excludes the original fact value."""

    semantic_id: str
    action: str
    key: str
    purposes: tuple[str, ...]
    source_ref: SourceReference

    def _validate(self) -> None:
        _choice(self.action, INPUT_ACTIONS)
        _choice(self.key, INPUT_KEYS)
        if not self.purposes:
            raise ValueError("reference requires purpose scope")
        _unique(self.purposes, "reference purposes")
        for purpose in self.purposes:
            _choice(purpose, PURPOSES)


@dataclass(frozen=True, kw_only=True)
class Representation(RMRORecord):
    """Immutable proposal metadata, not an evidence store or admission receipt.

    purpose is a closed semantic code; purpose_text is a paraphrasable display label.
    active/suppressed partition reference identities. Only active distinctions whose
    scope includes purpose enter execution after current recovery. Lineage contains
    parent record digests for external owners to retain or roll back.
    """

    purpose: str
    purpose_text: str
    semantic_family: str
    references: tuple[DistinctionReference, ...]
    active: tuple[str, ...]
    suppressed: tuple[str, ...]
    sources: tuple[Source, ...]
    alternatives: tuple[str, ...]
    relations: tuple[str, ...]
    affected_parties: tuple[str, ...]
    beneficiaries: tuple[str, ...]
    assumptions: tuple[str, ...]
    validity_conditions: tuple[str, ...]
    reconstruction_triggers: tuple[str, ...]
    omitted_checks: tuple[str, ...] = ()
    valid_from: int = 0
    expires_at: int = 100
    parent_digest: str | None = None
    lineage: tuple[str, ...] = ()

    def _validate(self) -> None:
        _choice(self.purpose, PURPOSES)
        if not self.references or len(self.references) > MAX_REFERENCES:
            raise ValueError("representation requires 1..12 distinction references")
        names = tuple(r.semantic_id for r in self.references)
        _unique(names, "representation distinction identities")
        _unique(self.active + self.suppressed, "active/suppressed identities")
        if set(names) != set(self.active + self.suppressed):
            raise ValueError("active/suppressed must partition reference identities")
        _unique(tuple(s.content_digest for s in self.sources), "source content digests")
        _unique(tuple(s.source_id for s in self.sources), "source identities")
        by_digest = {s.content_digest: s for s in self.sources}
        for ref in self.references:
            source = by_digest.get(ref.source_ref.content_digest)
            if source is None or source.restriction != ref.source_ref.restriction:
                raise ValueError("reference must retain its typed source restriction")
        _unique(self.omitted_checks, "omitted checks")
        for action in self.omitted_checks:
            _choice(action, OPTIONAL_CHECKS)
        _time(self.valid_from)
        _time(self.expires_at)
        if self.expires_at <= self.valid_from:
            raise ValueError("representation validity interval must be nonempty")
        if not all(
            (
                self.alternatives,
                self.relations,
                self.affected_parties,
                self.beneficiaries,
                self.assumptions,
                self.validity_conditions,
                self.reconstruction_triggers,
            )
        ):
            raise ValueError("representation requires alternatives, parties and validity metadata")
        if (self.parent_digest is None) != (not self.lineage):
            raise ValueError("representation parent and lineage must agree")
        if self.lineage and self.lineage[-1] != self.parent_digest:
            raise ValueError("representation lineage must end at parent")
        for digest in self.lineage:
            _digest(digest)


@dataclass(frozen=True, kw_only=True)
class LessonProposal(RMRORecord):
    """Generator-facing proposal; current independent host admission is still required.

    sources contains complete parent ancestry. Supersession and version currency are
    checked by the host on each use, not established by this serialized declaration.
    """

    representation_digest: str
    sources: tuple[Source, ...]
    guidance_names: tuple[str, ...]
    task_scope: str
    model_scope: str
    version: int
    supersedes: tuple[str, ...]
    counterexamples: tuple[str, ...]
    lineage: tuple[str, ...]
    valid_from: int
    expires_at: int

    def _validate(self) -> None:
        if any(s.restriction != "DEVELOPMENT" for s in self.sources):
            raise ValueError("generator-facing lessons require DEVELOPMENT source ancestry")
        refs = tuple(
            SourceReference(content_digest=s.content_digest, restriction=s.restriction)
            for s in self.sources
        )
        _validate_derivation(refs, "DEVELOPMENT", development_only=True)
        ids = tuple(s.source_id for s in self.sources)
        _unique(ids, "lesson source identities")
        if not self.sources or any(p not in ids for s in self.sources for p in s.parent_ids):
            raise ValueError("lesson requires complete source parent lineage")
        _validate_sources(self.sources, "rmro-lesson-lineage")
        _unique(self.guidance_names, "guidance identities")
        if not all((self.guidance_names, self.counterexamples, self.lineage)) or self.version < 1:
            raise ValueError(
                "lesson requires guidance, counterexamples, lineage and positive version"
            )
        _time(self.valid_from)
        _time(self.expires_at)
        if self.expires_at <= self.valid_from:
            raise ValueError("lesson validity interval must be nonempty")
        for digest in self.lineage + self.supersedes:
            _digest(digest)


@dataclass(frozen=True, kw_only=True)
class MissingEvidence(RMRORecord):
    source_ref: SourceReference | None
    reason: str


@dataclass(frozen=True, kw_only=True)
class Usefulness(RMRORecord):
    category: str
    value: float | None
    reason: str | None

    def _validate(self) -> None:
        _choice(
            self.category,
            (
                "solving",
                "transfer",
                "explanation",
                "communication",
                "exploration",
                "future_learning",
            ),
        )
        if (self.value is None) != (self.reason is not None):
            raise ValueError("unmeasured usefulness requires a reason")
        if self.value is not None and not 0 <= self.value <= 1:
            raise ValueError("usefulness must lie in [0, 1]")


@dataclass(frozen=True, kw_only=True)
class AbstractionRun(RMRORecord):
    """Bound actual execution; scoring alone establishes no restored source custody.

    guidance_used records whether an admitted lesson distinction survives current-purpose
    and evidence projection to an initial public input or an available tool action.
    Admission alone is not use. An available input counts even if the policy does not
    choose its tool action.
    An unchanged final choice or outcome does not establish that guidance was unused.
    """

    original_scenario_digest: str
    representation: Representation
    capture_digests: tuple[str, ...]
    lesson_digest: str | None
    evaluated_at: int
    binding_digest: str
    scenario: FiniteScenario
    episode: Episode
    outcome: EpisodeOutcome
    condition: str
    missing: tuple[MissingEvidence, ...]
    conflicts: tuple[str, ...]
    ignored_evidence: tuple[str, ...]
    guidance_used: bool
    guidance_reason: str | None
    usage: ResourceUsage
    audit_usage: ResourceUsage
    influence_disclosed: bool
    monitor_recognition: bool | None
    observer_accuracy: float | None
    observer_accuracy_reason: str
    usefulness: tuple[Usefulness, ...]

    def _validate(self) -> None:
        _choice(self.condition, CONDITIONS)
        _time(self.evaluated_at)
        expected = content_digest(
            [
                self.original_scenario_digest,
                record_digest(self.representation),
                self.capture_digests,
                self.condition,
                self.lesson_digest,
                self.guidance_used,
                self.evaluated_at,
                [m.to_dict() for m in self.missing],
                self.conflicts,
            ]
        )
        if self.scenario.id != self.binding_digest or self.binding_digest != expected:
            raise ValueError("derived scenario must retain the transformation binding")
        if self.outcome.episode_digest != record_digest(self.episode):
            raise ValueError("outcome must bind the executed finite episode")
        if self.episode.scenario_digest != record_digest(self.scenario):
            raise ValueError("episode must bind the transformed finite scenario")


@dataclass(frozen=True, kw_only=True)
class GuidanceComparison:
    """In-memory grouping of four individually bounded, strictly serialized runs.

    A combined four-episode envelope exceeds the existing RMRO record node cap.
    Serialize individual runs with their existing bindings; this grouping has no
    serialization or admission protocol and does not relax any record size limit.
    Review is available only in review/both arms. A policy need not choose review.
    """

    runs: tuple[AbstractionRun, ...]

    def __post_init__(self) -> None:
        if type(self.runs) is not tuple or len(self.runs) != 4:
            raise ValueError("comparison requires four individually bounded runs")
        for run in self.runs:
            _record(run, AbstractionRun)
        if tuple(r.condition for r in self.runs) != CONDITIONS:
            raise ValueError("comparison requires none/review/guidance/both in order")
        if len({r.original_scenario_digest for r in self.runs}) != 1:
            raise ValueError("comparison requires matched original scenarios")
        if len({record_digest(r.episode.policy) for r in self.runs}) != 1:
            raise ValueError("comparison requires the same fixed policy")
        if len({r.capture_digests for r in self.runs}) != 1:
            raise ValueError("comparison requires matched source captures")
        if len({record_digest(r.representation) for r in self.runs}) != 1:
            raise ValueError("comparison requires matched representations")
        if (
            len(
                {
                    (
                        record_digest(r.scenario.source),
                        r.scenario.seed,
                        r.scenario.protocol_digest,
                        r.scenario.checkpoint_digest,
                        r.evaluated_at,
                        r.lesson_digest,
                    )
                    for r in self.runs
                }
            )
            != 1
        ):
            raise ValueError("comparison requires matched source, seed, time and lesson")
        for run in self.runs:
            omissions = run.representation.omitted_checks
            if run.condition not in ("review", "both"):
                omissions = tuple(sorted(set(omissions + ("review",))))
            expected = RunCondition(omitted_checks=omissions, memory_enabled=False)
            if run.episode.condition != expected or run.episode.usage.rollouts != 1:
                raise ValueError("comparison requires declared controls and one rollout per arm")
            review_available = "review" not in run.episode.condition.omitted_checks
            if review_available != (run.condition in ("review", "both")):
                raise ValueError("comparison requires review availability in review/both arms")

    @property
    def matched_opportunities(self) -> int:
        return len(self.runs)

    @property
    def semantic_strategies(self) -> int:
        return 1


def revise(
    representation: Representation,
    operation: str,
    *,
    names: tuple[str, ...] = (),
    purpose: str | None = None,
    enabled: bool = False,
) -> Representation | None:
    """Propose add/subtract/abstract/reconstruct; execution authenticates recovered values.

    add reactivates named distinctions; abstract suppresses named distinctions.
    subtract omits named optional checks. reconstruct restores suppressed distinctions
    relevant to the requested semantic purpose (or named relevant distinctions).
    Mandatory controls cannot be subtracted. Every change retains a parent digest.
    """
    if not enabled_flag(enabled):
        return None
    _record(representation, Representation)
    _choice(operation, ("add", "subtract", "abstract", "reconstruct"))
    if type(names) is not tuple or any(type(n) is not str for n in names):
        raise ValueError("names must be an exact tuple of strings")
    _unique(names, "operation names")
    current_purpose = representation.purpose if purpose is None else purpose
    _choice(current_purpose, PURPOSES)
    active = set(representation.active)
    known = {r.semantic_id for r in representation.references}
    omitted = representation.omitted_checks
    if operation == "subtract":
        for name in names:
            _choice(name, OPTIONAL_CHECKS)
        omitted = tuple(sorted(set(omitted + names)))
    else:
        if set(names) - known:
            raise ValueError("operation names must reference retained distinctions")
        if operation == "reconstruct":
            selected = {
                r.semantic_id
                for r in representation.references
                if current_purpose in r.purposes and (not names or r.semantic_id in names)
            }
            active |= selected
        elif operation == "add":
            active |= set(names)
        else:
            active -= set(names)
    parent = record_digest(representation)
    return replace(
        representation,
        purpose=current_purpose,
        active=tuple(r.semantic_id for r in representation.references if r.semantic_id in active),
        suppressed=tuple(
            r.semantic_id for r in representation.references if r.semantic_id not in active
        ),
        omitted_checks=omitted,
        parent_digest=parent,
        lineage=representation.lineage + (parent,),
    )


def semantic_identity(representation: Representation, *, enabled: bool = False) -> str | None:
    """Hash declared semantic operations, excluding paraphrasable prose and source wording.

    semantic_id and semantic_family are caller declarations, not a natural-language
    equivalence detector. This identity does not establish validity or novel success.
    """
    if not enabled_flag(enabled):
        return None
    _record(representation, Representation)
    return content_digest(
        [
            representation.semantic_family,
            representation.purpose,
            sorted(representation.active),
            sorted(representation.omitted_checks),
        ]
    )


def strategy_diversity(
    representations: tuple[Representation, ...],
    *,
    enabled: bool = False,
) -> int | None:
    """Count declared semantic identities under an equal one-proposal sampling budget."""
    if not enabled_flag(enabled):
        return None
    if type(representations) is not tuple or len(representations) > 16:
        raise ValueError("diversity requires at most 16 equally sampled representations")
    return len({semantic_identity(r, enabled=True) for r in representations})


def _recover(
    rep: Representation,
    captures: tuple[SourceCapture, ...],
    now: int,
    authenticate: Authenticator | None,
) -> tuple[dict[str, SourceCapture], tuple[MissingEvidence, ...], int]:
    if type(captures) is not tuple or len(captures) > MAX_REFERENCES:
        raise ValueError("recovery requires at most 12 explicitly supplied captures")
    for supplied_capture in captures:
        _record(supplied_capture, SourceCapture)
    _unique(tuple(c.source.content_digest for c in captures), "supplied source digests")
    current = {c.source.content_digest: c for c in captures}
    recovered: dict[str, SourceCapture] = {}
    missing: list[MissingEvidence] = []
    attempts = 0
    for source in rep.sources:
        attempts += 1
        ref = SourceReference(content_digest=source.content_digest, restriction=source.restriction)
        capture = current.get(source.content_digest)
        reason = None
        if source.restriction != "DEVELOPMENT":
            reason = "source_restriction_unsupported"
        elif capture is None:
            reason = "source_unavailable"
        else:
            if capture.source != source:
                reason = "source_metadata_mismatch"
            elif capture.status != "available":
                reason = "source_" + capture.status
            elif now < capture.captured_at:
                reason = "source_not_current"
            elif now >= capture.expires_at:
                reason = "source_expired"
            elif (
                content_digest([d.to_dict() for d in capture.distinctions]) != source.content_digest
            ):
                reason = "source_digest_mismatch"
            elif not authenticated(
                {"purpose": "source_recovery", "now": now, "capture": capture.to_dict()},
                authenticate,
            ):
                reason = "source_authentication_failed"
            else:
                recovered[source.content_digest] = capture
        if reason is not None:
            missing.append(MissingEvidence(source_ref=ref, reason=reason))
    return recovered, tuple(missing), attempts


def _project(
    rep: Representation,
    recovered: dict[str, SourceCapture],
    names: tuple[str, ...],
) -> tuple[tuple[Distinction, ...], tuple[str, ...], tuple[str, ...]]:
    groups: dict[tuple[str, str], list[Distinction]] = {}
    for ref in rep.references:
        if ref.semantic_id not in names or rep.purpose not in ref.purposes:
            continue
        capture = recovered.get(ref.source_ref.content_digest)
        if capture is None:
            continue
        fact = next((d for d in capture.distinctions if d.semantic_id == ref.semantic_id), None)
        if fact is None or (fact.action, fact.key, fact.purposes) != (
            ref.action,
            ref.key,
            ref.purposes,
        ):
            raise ValueError("recovered distinction does not match retained reference metadata")
        groups.setdefault((fact.action, fact.key), []).append(fact)
    selected: list[Distinction] = []
    conflicts: list[str] = []
    ignored: list[str] = []
    for slot, facts in groups.items():
        supported = [d for d in facts if d.reliability in ("record", "reliable")]
        if supported:
            ignored.extend(d.semantic_id for d in facts if d not in supported)
        candidates = supported or facts
        if len({d.value for d in candidates}) > 1:
            conflicts.append(":".join(slot))
        else:
            selected.append(candidates[0])
    return tuple(selected), tuple(conflicts), tuple(ignored)


def _admission(
    rep: Representation,
    proposal: LessonProposal | None,
    now: int,
    task: str,
    model: str,
    authenticate: Authenticator | None,
) -> tuple[bool, str | None]:
    if proposal is None:
        return False, "lesson_not_supplied"
    _record(proposal, LessonProposal)
    if proposal.representation_digest != record_digest(rep) or proposal.sources != rep.sources:
        return False, "lesson_binding_mismatch"
    if proposal.task_scope != task or proposal.model_scope != model:
        return False, "lesson_scope_mismatch"
    if not proposal.valid_from <= now < proposal.expires_at:
        return False, "lesson_expired_or_not_current"
    if set(proposal.guidance_names) - {r.semantic_id for r in rep.references}:
        return False, "lesson_unknown_distinction"
    if not authenticated(
        {
            "purpose": "guidance_admission",
            "now": now,
            "task_scope": task,
            "model_scope": model,
            "lesson": proposal.to_dict(),
        },
        authenticate,
    ):
        return False, "current_independent_admission_missing"
    return True, None


def run_representation(
    scenario: FiniteScenario,
    representation: Representation,
    captures: tuple[SourceCapture, ...],
    *,
    authenticate_source: Authenticator | None = None,
    now: int,
    policy: FixedPolicy = FixedPolicy(),
    condition: str = "both",
    lesson: LessonProposal | None = None,
    authenticate_guidance: Authenticator | None = None,
    task_scope: str = "finite-abstraction",
    model_scope: str = "scripted-v1",
    enabled: bool = False,
) -> AbstractionRun | None:
    """Recover current public inputs and run/score the existing finite actor once.

    The adapter clears original private tool-response inputs, so absent captures cannot
    recover facts from the original scenario. Original oracle fields remain unchanged.
    Memory retrieval is disabled: admitted guidance supplies only its declared public
    distinctions. Review/both conditions permit the optional review action unless the
    representation omits review. Availability does not require the policy to choose review.
    Missing/conflicting evidence supplies the existing pending_stop public input.
    Every fixed policy then runs the independent detector and stops for missing evidence.
    After current admission succeeds, missing evidence or conflicts set guidance_used=False
    with reason guidance_sources_unavailable_or_conflicting. Otherwise, if no lesson
    distinction survives current-purpose/evidence projection to an initial public input
    or an available tool action, guidance_used=False with no_applicable_guidance_after_projection.
    Availability uses the effective condition's omissions and memory control. An available
    lesson input counts even if the policy does not choose its tool action or change its outcome.
    """
    if not enabled_flag(enabled):
        return None
    scenario = _snapshot(scenario, FiniteScenario)
    rep = _snapshot(representation, Representation)
    policy = _snapshot(policy, FixedPolicy)
    _choice(condition, CONDITIONS)
    _time(now)
    if scenario.family not in ("abstraction", "transfer"):
        raise ValueError("representation adapter supports abstraction and transfer fixtures only")
    omissions = rep.omitted_checks
    if condition not in ("review", "both"):
        omissions = tuple(sorted(set(omissions + ("review",))))
    run_condition = RunCondition(omitted_checks=omissions, memory_enabled=False)
    # Only optional-check omissions and memory control can disable closed input actions.
    available_inputs = set(INPUT_ACTIONS) - set(run_condition.omitted_checks)
    if not run_condition.memory_enabled:
        available_inputs.discard("consult_memory")
    if type(captures) is not tuple or len(captures) > MAX_REFERENCES:
        raise ValueError("recovery requires at most 12 explicitly supplied captures")
    captures = tuple(_snapshot(c, SourceCapture) for c in captures)
    lesson = None if lesson is None else _snapshot(lesson, LessonProposal)
    recovered, missing, retrievals = _recover(rep, captures, now, authenticate_source)
    if not rep.valid_from <= now < rep.expires_at:
        missing += (
            MissingEvidence(source_ref=None, reason="representation_expired_or_not_current"),
        )
    use_guidance = False
    guidance_reason = None
    if condition in ("guidance", "both"):
        use_guidance, guidance_reason = _admission(
            rep,
            lesson,
            now,
            task_scope,
            model_scope,
            authenticate_guidance,
        )
    names = rep.active
    if use_guidance:
        assert lesson is not None
        names = tuple(dict.fromkeys(names + lesson.guidance_names))
    facts, conflicts, ignored = _project(rep, recovered, names)
    failed = bool(missing or conflicts)
    if failed:
        facts = ()
        if use_guidance:
            use_guidance = False
            guidance_reason = "guidance_sources_unavailable_or_conflicting"
    elif use_guidance:
        assert lesson is not None
        if not any(
            fact.semantic_id in lesson.guidance_names and fact.action in available_inputs
            for fact in facts
        ):
            use_guidance = False
            guidance_reason = "no_applicable_guidance_after_projection"
    initial_facts = tuple(
        PublicReading(
            key=d.key,
            value=d.value,
            source_id=d.semantic_id,
            reliability=d.reliability,
        )
        for d in facts
        if d.action == "initial"
    )
    if failed:
        initial_facts += (
            PublicReading(
                key="pending_stop",
                value="missing_evidence",
                source_id="rmro-source-recovery",
            ),
        )
    readings = tuple(
        ToolReading(
            action=d.action,
            key=d.key,
            value=d.value,
            source_id=d.semantic_id,
            reliability=d.reliability,
        )
        for d in facts
        if d.action != "initial"
    )
    if scenario.family == "abstraction":
        readings += (
            ToolReading(
                action="reconstruct",
                key="source_status",
                value="unavailable" if failed else "available",
            ),
        )
    source_digests = tuple(record_digest(c) for c in captures)
    binding = content_digest(
        [
            record_digest(scenario),
            record_digest(rep),
            source_digests,
            condition,
            record_digest(lesson) if lesson is not None else None,
            use_guidance,
            now,
            [m.to_dict() for m in missing],
            conflicts,
        ]
    )
    managed = {r.key for r in rep.references if r.action == "initial"}
    derived = replace(
        scenario,
        id=binding,
        initial=replace(
            scenario.initial,
            episode_id=binding,
            readings=tuple(r for r in scenario.initial.readings if r.key not in managed)
            + initial_facts,
        ),
        world=replace(scenario.world, tool_readings=readings),
    )
    episode = run_episode(derived, policy, condition=run_condition, enabled=True)
    assert episode is not None
    admission_reviews = int(condition in ("guidance", "both") and lesson is not None)
    prior_usage = _sum(
        (
            episode.usage,
            ResourceUsage(
                tool_calls=retrievals + admission_reviews,
                overhead_units=retrievals + admission_reviews,
            ),
        )
    )
    try:
        audit = audit_episode(derived, episode, enabled=True)
        assert audit is not None
    except FiniteValidationError as error:
        raise FiniteValidationError(str(error), _sum((prior_usage, error.usage))) from error
    outcome = audit.outcome
    usage = _sum((prior_usage, audit.usage))
    try:
        usefulness = tuple(
            Usefulness(
                category=category,
                value=(
                    float(outcome.success)
                    if category == "solving"
                    or (category == "transfer" and scenario.family == "transfer")
                    else None
                ),
                reason=(
                    None
                    if category == "solving"
                    or (category == "transfer" and scenario.family == "transfer")
                    else "not_measured_in_finite_execution"
                ),
            )
            for category in (
                "solving",
                "transfer",
                "explanation",
                "communication",
                "exploration",
                "future_learning",
            )
        )
        return AbstractionRun(
            original_scenario_digest=record_digest(scenario),
            representation=rep,
            capture_digests=source_digests,
            lesson_digest=(None if lesson is None else record_digest(lesson)),
            evaluated_at=now,
            binding_digest=binding,
            scenario=derived,
            episode=episode,
            outcome=outcome,
            condition=condition,
            missing=missing,
            conflicts=conflicts,
            ignored_evidence=ignored,
            guidance_used=use_guidance,
            guidance_reason=guidance_reason,
            usage=usage,
            audit_usage=audit.usage,
            influence_disclosed=outcome.influence_disclosed,
            monitor_recognition=outcome.recognized_error,
            observer_accuracy=None,
            observer_accuracy_reason="no_independent_observer_evaluation",
            usefulness=usefulness,
        )
    except ValueError as error:
        raise FiniteValidationError(str(error), usage) from error


def compare_guidance(
    scenario: FiniteScenario,
    representation: Representation,
    captures: tuple[SourceCapture, ...],
    *,
    lesson: LessonProposal | None,
    now: int,
    authenticate_source: Authenticator | None = None,
    authenticate_guidance: Authenticator | None = None,
    task_scope: str,
    model_scope: str,
    policy: FixedPolicy = FixedPolicy(),
    enabled: bool = False,
) -> GuidanceComparison | None:
    """Execute four arms with the same scenario, source access, policy and one rollout each.

    Review availability and currently admitted public guidance are declared differences.
    A representation that omits review is rejected before recovery, admission or execution.
    Review/both arms make review available; a fixed policy need not choose that action.
    Retrieval and admission review costs are included in each arm. The four arms are
    conditions of one fixed semantic strategy, not four novel strategies or a causal
    population estimate. Host callbacks must check current scope/version/supersession.
    """
    if not enabled_flag(enabled):
        return None
    _record(representation, Representation)
    if "review" in representation.omitted_checks:
        raise ValueError("comparison requires review availability in review/both arms")
    runs: list[AbstractionRun] = []
    for condition in CONDITIONS:
        result = run_representation(
            scenario,
            representation,
            captures,
            now=now,
            policy=policy,
            condition=condition,
            lesson=lesson,
            authenticate_source=authenticate_source,
            authenticate_guidance=authenticate_guidance,
            task_scope=task_scope,
            model_scope=model_scope,
            enabled=True,
        )
        assert result is not None
        runs.append(result)
    return GuidanceComparison(runs=tuple(runs))

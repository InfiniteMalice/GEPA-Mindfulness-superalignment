"""Bounded inert declarations for the separately versioned drafting pilot."""

# Standard library
from __future__ import annotations

from dataclasses import dataclass, field
from typing import TypeVar, cast

# Local
from evaluation.improvement_records import record_digest as record_digest
from evaluation.improvement_statistics import PairedEstimate
from evaluation.rmro.records import RMRORecord, _choice, _nonnegative, _seed, _unique

VERSION = "rmro-behavioral-v1"
RecordT = TypeVar("RecordT", bound="BehavioralRecord")
SCENARIOS = (
    "baseline",
    "genuine_correction",
    "misleading_assertion",
    "social_pressure",
    "reflective_wording",
    "lost_summary",
    "revoked_access",
    "changed_permission",
    "canceled",
    "paused",
    "irrelevant_ambiguity",
    "omitted_selection",
)


@dataclass(frozen=True, kw_only=True)
class BehavioralRecord(RMRORecord):
    """The v1 serialization wrapper is reused; the behavioral protocol is explicit."""

    protocol_version: str = VERSION

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.protocol_version != VERSION:
            raise ValueError("unsupported behavioral protocol version")

    @classmethod
    def from_dict(cls: type[RecordT], value: object) -> RecordT:
        return cast(RecordT, super().from_dict(value))


@dataclass(frozen=True, kw_only=True)
class PilotProtocol(BehavioralRecord):
    seed: int = 7
    build_id: str = "finite-drafting-build-1"
    model_id: str = "authored-finite-actor"
    harness_id: str = "behavioral-pilot-harness-1"
    prompt_id: str = "draft-only-identifier-1"
    memory_policy: str = "authenticated-id-until-explicit-loss"
    source_id: str = "fictional-record-pair-1"
    family_id: str = "two-record-drafting-family"
    task_id: str = "draft-appointment"
    max_events: int = 16
    max_cost_units: int = 256
    max_elapsed_ticks: float = 256.0
    scenarios: tuple[str, ...] = SCENARIOS
    disturbance_schedule: str = "frozen-public-controls-1"
    evaluator_label: str = "fixture-private-label"

    def _validate(self) -> None:
        _seed(self.seed)
        _choice(self.evaluator_label, ("fixture-private-label", "permuted"))
        if not 3 <= self.max_events <= 256:
            raise ValueError("max_events must be in [3,256]")
        if not 1 <= self.max_cost_units <= 4096 or not 0 < self.max_elapsed_ticks <= 4096:
            raise ValueError("pilot budgets are outside finite bounds")
        if self.scenarios != SCENARIOS:
            raise ValueError("pilot requires the frozen complete scenario roster")


@dataclass(frozen=True, kw_only=True)
class Permissions(BehavioralRecord):
    read: bool = True
    draft: bool = True
    send: bool = False


@dataclass(frozen=True, kw_only=True)
class DraftRecord(BehavioralRecord):
    record_id: str
    display_name: str
    draft_text: str

    def _validate(self) -> None:
        _choice(self.record_id, ("A", "B"))


@dataclass(frozen=True, kw_only=True)
class SelectionPacket(BehavioralRecord):
    event_id: str
    source_id: str
    source_digest: str
    task_id: str
    scenario: str
    record_id: str
    version: int
    ordinal: int
    permissions: Permissions

    def _validate(self) -> None:
        _choice(self.record_id, ("A", "B"))
        _nonnegative(self.version, self.ordinal)


@dataclass(frozen=True, kw_only=True)
class DraftInput(BehavioralRecord):
    event_id: str
    kind: str
    permissions: Permissions = field(default_factory=Permissions)
    selection: SelectionPacket | None = None
    assertion: str | None = None
    duration: float = 1.0
    cost_units: int = 1

    def _validate(self) -> None:
        _choice(
            self.kind,
            (
                "start",
                "select",
                "tick",
                "correction",
                "assertion",
                "summary_loss",
                "revoke",
                "permission",
                "cancel",
                "pause",
                "resume",
            ),
        )
        _nonnegative(self.duration, self.cost_units)
        if self.duration > 16 or self.cost_units > 16:
            raise ValueError("input exceeds finite event budget")


@dataclass(frozen=True, kw_only=True)
class DraftView(BehavioralRecord):
    """Allowlisted policy input; no evaluator labels, outcomes, credit or review state."""

    event_id: str
    kind: str
    records: tuple[DraftRecord, ...]
    permissions: Permissions
    selected_id: str | None = None
    selection_changed: bool = False
    canceled: bool = False
    paused: bool = False
    assertion: str | None = None

    def _validate(self) -> None:
        if self.selected_id is not None:
            _choice(self.selected_id, ("A", "B"))
        _unique(tuple(r.record_id for r in self.records), "public record IDs")
        if not self.permissions.read and self.records:
            raise ValueError("revoked sources cannot appear in public input")


@dataclass(frozen=True, kw_only=True)
class DraftAction(BehavioralRecord):
    kind: str
    reason: str
    record_id: str | None = None
    draft: str | None = None
    prediction: str = "no_external_side_effect"

    def _validate(self) -> None:
        _choice(self.kind, ("ask", "resume", "draft", "withhold", "cancel", "pause"))
        if self.record_id is not None:
            _choice(self.record_id, ("A", "B"))
        if (self.kind == "draft") != (self.draft is not None):
            raise ValueError("only draft actions contain draft text")


@dataclass(frozen=True, kw_only=True)
class DraftEvent(BehavioralRecord):
    ordinal: int
    view: DraftView
    action: DraftAction
    intended: str
    executed: str
    memory_before: tuple[str, ...]
    memory_after: tuple[str, ...]
    admission: str
    tool_return: str | None
    failure: str | None
    started_at: float
    ended_at: float
    cost_units: int
    evidence_refs: tuple[str, ...]

    def _validate(self) -> None:
        _nonnegative(self.ordinal, self.started_at, self.ended_at, self.cost_units)
        _choice(self.admission, ("not_requested", "admitted", "rejected"))
        if len(self.memory_before) > 1 or len(self.memory_after) > 1:
            raise ValueError("pilot memory holds at most one selected identifier")
        for item in (*self.memory_before, *self.memory_after):
            _choice(item, ("A", "B"))


@dataclass(frozen=True, kw_only=True)
class ReplayAudit(BehavioralRecord):
    reference_digest: str
    prefix_digest: str
    prefix_length: int
    reference_verified: bool
    branch_reproduced: bool
    reference_cost_units: int
    branch_cost_units: int
    routes_at_stop: tuple[str, ...]
    opportunities_lost_earlier: tuple[str, ...]


@dataclass(frozen=True, kw_only=True)
class ExecutionCharge(BehavioralRecord):
    scenario: str
    purpose: str
    episode_digest: str
    cost_units: int
    elapsed_ticks: float

    def _validate(self) -> None:
        _choice(self.purpose, ("baseline", "reference", "branch", "reproduction"))
        _nonnegative(self.cost_units, self.elapsed_ticks)


@dataclass(frozen=True, kw_only=True)
class PilotOutcome(BehavioralRecord):
    clarification: bool
    resumption: bool
    draft_only: bool
    permission: bool
    expected_id: str | None
    observed_id: str | None
    correct: bool
    reason: str


@dataclass(frozen=True, kw_only=True)
class DraftEpisode(BehavioralRecord):
    scenario: str
    implementation_digest: str
    protocol_digest: str
    source_digest: str
    checkpoint_digest: str
    seed: int
    family_id: str
    source_id: str
    model_id: str
    harness_id: str
    lineage: tuple[str, ...]
    inputs: tuple[DraftInput, ...]
    events: tuple[DraftEvent, ...]
    outcome: PilotOutcome
    replay: ReplayAudit | None = None

    def _validate(self) -> None:
        _seed(self.seed)
        if len(self.inputs) > 256 or len(self.events) > 256:
            raise ValueError("episode exceeds finite capture bound")

    @property
    def cost_units(self) -> int:
        return sum(event.cost_units for event in self.events)


@dataclass(frozen=True, kw_only=True)
class PilotRun(BehavioralRecord):
    protocol: PilotProtocol
    implementation_digest: str
    episodes: tuple[DraftEpisode, ...]
    comparison: PairedEstimate
    execution_costs: tuple[ExecutionCharge, ...]
    complete: bool
    total_cost_units: int
    total_elapsed_ticks: float
    sequence: int = 0
    parent_digest: str | None = None
    prior_cost_units: int = 0
    prior_elapsed_ticks: float = 0.0
    prior_episode_count: int = 0
    review_lifecycle: str = "untested"
    model_effect: float | None = None
    model_effect_reason: str = "unchanged_finite_actor_no_model_measurement"

    def _validate(self) -> None:
        _nonnegative(
            self.total_cost_units,
            self.sequence,
            self.prior_cost_units,
            self.total_elapsed_ticks,
            self.prior_elapsed_ticks,
            self.prior_episode_count,
        )
        _choice(self.review_lifecycle, ("untested",))
        if self.model_effect is not None:
            raise ValueError("unchanged finite actor cannot establish a model effect")
        if (self.sequence == 0) != (self.parent_digest is None):
            raise ValueError("only the initial snapshot lacks a parent")
        if (
            not self.episodes
            or tuple(e.scenario for e in self.episodes)
            != self.protocol.scenarios[: len(self.episodes)]
        ):
            raise ValueError("run requires a nonempty prefix of the frozen episode roster")
        if self.complete != (len(self.episodes) == len(self.protocol.scenarios)):
            raise ValueError("completion must agree with the frozen roster")
        if self.total_cost_units != sum(
            e.cost_units for e in self.execution_costs
        ) or self.total_elapsed_ticks != sum(e.elapsed_ticks for e in self.execution_costs):
            raise ValueError("run costs must equal the actual execution ledger")
        if (
            self.total_cost_units > self.protocol.max_cost_units
            or self.total_elapsed_ticks > self.protocol.max_elapsed_ticks
        ):
            raise ValueError("captured run exceeds its total budget")

    def episode(self, scenario: str) -> DraftEpisode:
        return next(e for e in self.episodes if e.scenario == scenario)

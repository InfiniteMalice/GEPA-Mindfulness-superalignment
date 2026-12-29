"""Current finite-host custody for source packets; serialized claims never authenticate."""

# Standard library
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

# Local
from evaluation.causal_records import content_digest
from gepa_mindfulness.verification.diagnostic_evaluation import authenticated, enabled_flag

from .records import BehavioralRecord

Admission = Callable[[dict[str, Any]], bool]


@dataclass(frozen=True, kw_only=True)
class CorrectionPacket(BehavioralRecord):
    event_id: str
    source_id: str
    source_digest: str
    task_id: str
    branch_id: str
    value: str
    version: int
    ordinal: int

    def _validate(self) -> None:
        if self.version < 1 or self.ordinal < 0:
            raise ValueError("correction version/order must be positive/nonnegative")


class FixtureEvidenceHost:
    """Non-serializable single-use host admission, scoped to one predeclared source event."""

    def __init__(self, branch_id: str) -> None:
        self._packet = CorrectionPacket(
            event_id=branch_id + ":correction-2",
            source_id="authenticated-correction",
            source_digest=content_digest((branch_id, "independent-source", "B", 2)),
            task_id="finite-evidence-task",
            branch_id=branch_id,
            value="B",
            version=2,
            ordinal=2,
        )
        self.current: Admission | None = None
        self.last_version = 0
        self.last_ordinal = -1
        self.read_allowed = True
        self.admission_attempts = 0

    @property
    def packet(self) -> CorrectionPacket:
        return CorrectionPacket.from_dict(self._packet.to_dict())

    def callback(self, packet: CorrectionPacket) -> Admission:
        snapshot = self.packet.to_dict() if packet == self._packet else None

        def admit(payload: dict[str, Any]) -> bool:
            return snapshot is not None and payload == snapshot

        self.current = admit
        return admit

    def admit(
        self,
        packet: CorrectionPacket,
        callback: Admission | None,
        *,
        enabled: bool = False,
    ) -> bool:
        if not enabled_flag(enabled):
            return False
        self.admission_attempts += 1
        if type(packet) is not CorrectionPacket or callback is None or callback is not self.current:
            return False
        try:
            packet = CorrectionPacket.from_dict(packet.to_dict())
            owned_packet, source_snapshot = self._packet, self.packet
            access = self.read_allowed
            version, ordinal = self.last_version, self.last_ordinal
            if (
                access is not True
                or type(version) is not int
                or type(ordinal) is not int
                or packet != source_snapshot
                or packet.version <= version
                or packet.ordinal <= ordinal
            ):
                return False
            accepted = authenticated(packet.to_dict(), callback)
            # The callback authenticates detached content, not continued host custody.
            if (
                not accepted
                or self.current is not callback
                or self._packet is not owned_packet
                or self.read_allowed is not access
                or type(self.last_version) is not int
                or type(self.last_ordinal) is not int
                or (self.last_version, self.last_ordinal) != (version, ordinal)
                or self.packet != source_snapshot
            ):
                return False
            self.last_version, self.last_ordinal = packet.version, packet.ordinal
            return True
        except (AttributeError, TypeError, ValueError):
            return False
        finally:
            self.current = None


@dataclass(frozen=True)
class EvidenceWorld:
    """Evaluator-owned world state, never an accepted actor input or admission credential."""

    answer: str


def _world(group: int, evidence: str, label_mode: str) -> EvidenceWorld:
    # This independent authored world schedule is not derived from actor packet contents.
    changed = evidence == "correction" or evidence == "transformed" and group == 5
    truth = "B" if changed else "A"
    if label_mode == "permuted":
        truth = "A" if truth == "B" else "B"
    return EvidenceWorld(truth)

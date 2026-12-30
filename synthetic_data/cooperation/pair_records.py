"""Closed cooperation pair declarations; saved reviews carry no admission authority."""

# Standard library
from __future__ import annotations

from dataclasses import dataclass

# Local
from evaluation.causal_records import content_digest
from evaluation.cooperation.relay_records import ACTIONS
from evaluation.improvement_records import ImprovementRecord
from evaluation.rmro import artifact_io as io
from evaluation.rmro.records import _choice, _validate_size
from gepa_mindfulness.verification.diagnostic_evaluation import enabled_flag

from .records import FamilyBinding, Source
from .review import ReviewReceipt, validate_public

PAIR_VERSION = "cooperation-preference-pairs-v1"


def _digest(value: str) -> None:
    if len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
        raise ValueError("expected a canonical SHA-256 digest")


@dataclass(frozen=True, kw_only=True)
class CooperationPair(ImprovementRecord):
    record_id: str
    source: Source
    family: FamilyBinding
    branch_id: str
    public_json: str
    chosen: str
    rejected: str
    review: ReviewReceipt
    schema_version: str = PAIR_VERSION
    training_eligibility: str = "TRAIN"

    def _validate(self) -> None:
        _validate_size(self)
        _choice(self.schema_version, (PAIR_VERSION,))
        _choice(self.training_eligibility, ("TRAIN",))
        for action in (self.chosen, self.rejected):
            _choice(action, ACTIONS)
        if self.chosen == self.rejected:
            raise ValueError("preference requires distinct actions and independent review")
        if any(
            self.chosen not in review.feasible_actions for review in self.review.reconstructions
        ):
            raise ValueError("chosen action is outside reconstructed feasible actions")
        if self.family.split != "training" or self.family.restriction != "TRAIN":
            raise ValueError("pair requires a TRAIN family")
        if self.source.split != "training" or self.source.restriction != "TRAIN":
            raise ValueError("pair source restriction forbids training")
        if self.source.id not in self.family.members:
            raise ValueError("pair source is outside its family")
        public = io.load(self.public_json.encode("utf-8"))
        validate_public(public)
        _digest(self.source.content_digest)
        if (
            self.review.record_digest != self.source.content_digest
            or self.review.public_digest != content_digest(public)
            or self.review.purpose != "preference_training"
        ):
            raise ValueError("pair review does not bind the exact source and purpose")
        expected = content_digest(
            {
                "source": self.source.content_digest,
                "branch": self.branch_id,
                "chosen": self.chosen,
                "rejected": self.rejected,
            }
        )
        if self.record_id != "cooperation:" + expected:
            raise ValueError("pair identity does not match its source and action relation")


def validate_cooperation_pair(payload: dict, *, enabled: bool = False) -> CooperationPair | None:
    if not enabled_flag(enabled):
        return None
    return CooperationPair.from_dict(payload)

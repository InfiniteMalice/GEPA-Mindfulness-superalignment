"""Explicitly enabled cooperation pairs, admitted afresh by the current review host."""

# Standard library
from collections.abc import Iterator
from pathlib import Path

# Local
from gepa_mindfulness.training.eligibility import require_training_eligible
from gepa_mindfulness.training.trajectory import RolloutRequest
from gepa_mindfulness.verification.diagnostic_evaluation import Authenticator, enabled_flag
from synthetic_data.cooperation.pairs import _read_pair


class CooperationPairAdapter:
    """Keep provenance in host metadata; only the allowlisted prompt is participant input."""

    def __init__(self, path: Path, *, authenticate: Authenticator | None = None) -> None:
        self.path = path
        self.authenticate = authenticate

    def iter_requests(self, *, enabled: bool = False) -> Iterator[RolloutRequest]:
        if not enabled_flag(enabled):
            return
        pair, sources, manifest = _read_pair(self.path, self.authenticate)
        metadata = {
            **pair.to_dict(),
            "source_record": sources[pair.source.id],
            "source_records": sources,
            "manifest": manifest.to_dict(),
        }
        require_training_eligible(metadata)
        yield RolloutRequest(prompt=pair.public_json, case_id=pair.record_id, metadata=metadata)

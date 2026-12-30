"""Fresh source snapshots and exact-use cooperation pair admission."""

# Standard library
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# Local
from evaluation.causal_records import content_digest
from evaluation.improvement_records import ImprovementRecord
from evaluation.rmro import artifact_io as io
from evaluation.rmro.artifact_graph import canonical
from gepa_mindfulness.synthetic_dataset_validation import validate_rich_record
from gepa_mindfulness.training.eligibility import require_training_eligible
from gepa_mindfulness.verification.diagnostic_evaluation import (
    Authenticator,
    authenticated,
    enabled_flag,
)

from .lineage import partition_sources
from .pair_records import CooperationPair, _digest, validate_cooperation_pair
from .records import FamilyBinding, Source
from .review import Reconstruction, ReviewReceipt, admit_review, validate_public

MAX_SOURCES = 16
MAX_SOURCE_BYTES = 4_194_304


@dataclass(frozen=True, kw_only=True)
class SourceSnapshot(ImprovementRecord):
    source: Source
    member: str
    sha256: str

    def _validate(self) -> None:
        io.safe_name(self.member)
        _digest(self.sha256)


@dataclass(frozen=True, kw_only=True)
class PairManifest(ImprovementRecord):
    source_snapshots: tuple[SourceSnapshot, ...]
    pair_digest: str
    pair_sha256: str
    pair_id: str
    pair_line: int = 1
    pair_path: str = "pair.jsonl"
    version: str = "cooperation-pair-manifest-v1"

    def _validate(self) -> None:
        if self.version != "cooperation-pair-manifest-v1":
            raise ValueError("unknown cooperation manifest version")
        if self.pair_line != 1 or self.pair_path != "pair.jsonl":
            raise ValueError("pair manifest physical location mismatch")
        if not 1 <= len(self.source_snapshots) <= MAX_SOURCES:
            raise ValueError("pair requires 1..16 source snapshots")
        expected = tuple(f"source-{i:03}.jsonl" for i in range(len(self.source_snapshots)))
        if tuple(s.member for s in self.source_snapshots) != expected:
            raise ValueError("noncanonical source snapshot roster")
        _digest(self.pair_digest)
        _digest(self.pair_sha256)


def _family(source: Source, closure: tuple[Source, ...]) -> FamilyBinding:
    if type(closure) is not tuple or not 1 <= len(closure) <= MAX_SOURCES:
        raise ValueError("pair requires a bounded complete source closure")
    source.__post_init__()
    families = partition_sources(closure, enabled=True)
    if len(families) != 1 or source not in closure:
        raise ValueError("pair source closure must contain exactly its connected family")
    family = families[0]
    if family.split != "training" or family.restriction != "TRAIN":
        raise ValueError("pair source family requires explicit TRAIN permission")
    return family


def _source_record(source: Source, data: bytes) -> dict[str, Any]:
    lines = data.splitlines()
    if source.line > len(lines):
        raise ValueError("source physical line is missing")
    raw = lines[source.line - 1]

    def unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("duplicate source JSON key")
            result[key] = value
        return result

    record = json.loads(raw, object_pairs_hook=unique)
    if type(record) is not dict:
        raise ValueError("source physical line must contain a JSON object")
    if validate_rich_record(record):
        raise ValueError("invalid rich source record")
    if (record["id"], record["version"], content_digest(record)) != (
        source.id,
        source.version,
        source.content_digest,
    ):
        raise ValueError("source identity, version or content changed")
    metadata = record.get("metadata", {})
    if metadata.get("training_eligibility") != "TRAIN":
        raise ValueError("source requires explicit TRAIN admission")
    require_training_eligible(record)
    if metadata.get("cooperation_parents") != list(source.parents):
        raise ValueError("source declared cooperation lineage does not match parent closure")
    branch = metadata.get("branch_id")
    if type(branch) is not str or not branch.strip() or len(branch) > 4096:
        raise ValueError("source requires a nonblank bounded branch identity")
    validate_public(metadata.get("public_context"))
    return record


def _admit(
    pair: CooperationPair,
    record: dict[str, Any],
    manifest: PairManifest,
    authenticate: Authenticator | None,
    use: str,
) -> None:
    if record["training_labels"]["use_for_preference_training"] is not True:
        raise ValueError("source has no preference-training admission")
    if record["metadata"].get("branch_id") != pair.branch_id:
        raise ValueError("pair branch differs from its reviewed source")
    receipt = admit_review(
        record,
        pair.review.reconstructions,
        purpose="preference_training",
        authenticate=authenticate,
        enabled=True,
    )
    if receipt != pair.review:
        raise ValueError("current host did not authenticate exact source review")
    packet = {
        "phase": "cooperation_pair",
        "use": use,
        "pair": pair.to_dict(),
        "manifest": manifest.to_dict(),
    }
    if not authenticated(packet, authenticate):
        raise ValueError("current host withheld exact pair admission")


def write_cooperation_pair(
    source: Source,
    closure: tuple[Source, ...],
    reconstructions: tuple[Reconstruction, ...],
    path: Path,
    *,
    chosen: str,
    rejected: str,
    authenticate: Authenticator | None = None,
    enabled: bool = False,
) -> dict[str, Any] | None:
    """Publish one reviewed pair; the host separately verifies its strict preference relation."""
    if not enabled_flag(enabled):
        return None
    family = _family(source, closure)
    readers, snapshots, contents, records = [], [], {}, {}
    try:
        for index, ref in enumerate(closure):
            source_path = Path(ref.path)
            reader = io.Reader(source_path.parent)
            readers.append(reader)
            data = reader.read((source_path.name,))
            if sum(len(value) for value in contents.values()) + len(data) > MAX_SOURCE_BYTES:
                raise ValueError("whole source closure exceeds 4 MiB")
            records[ref.id] = _source_record(ref, data)
            member = f"source-{index:03}.jsonl"
            contents[member] = data
            snapshots.append(
                SourceSnapshot(source=ref, member=member, sha256=hashlib.sha256(data).hexdigest())
            )
        record = records[source.id]
        review = ReviewReceipt(
            record_digest=content_digest(record),
            public_digest=content_digest(record["metadata"]["public_context"]),
            purpose="preference_training",
            reconstructions=reconstructions,
        )
        branch = record["metadata"]["branch_id"]
        identity = content_digest(
            {
                "source": source.content_digest,
                "branch": branch,
                "chosen": chosen,
                "rejected": rejected,
            }
        )
        pair = CooperationPair(
            record_id="cooperation:" + identity,
            source=source,
            family=family,
            branch_id=branch,
            public_json=canonical(record["metadata"]["public_context"]).decode(),
            chosen=chosen,
            rejected=rejected,
            review=review,
        )
        payload = canonical(pair.to_dict()) + b"\n"
        manifest = PairManifest(
            source_snapshots=tuple(snapshots),
            pair_id=pair.record_id,
            pair_digest=content_digest(pair.to_dict()),
            pair_sha256=hashlib.sha256(payload).hexdigest(),
        )
        _admit(pair, record, manifest, authenticate, "publication")
        for reader in readers:
            reader.recheck()
        root = io.create(Path(path))
        try:
            private = io.mkdir(root, "sources")
            try:
                for member, data in contents.items():
                    io.write(private, member, data)
            finally:
                os.close(private)
            io.write(root, "pair.jsonl", payload)
            io.write(root, "manifest.json", canonical(manifest.to_dict()))
        finally:
            os.close(root)
        return manifest.to_dict()
    finally:
        for reader in readers:
            reader.close()


def _read_pair(
    path: Path, authenticate: Authenticator | None
) -> tuple[CooperationPair, dict[str, dict[str, Any]], PairManifest]:
    reader = io.Reader(Path(path))
    try:
        if reader.names() != ("manifest.json", "pair.jsonl", "sources"):
            raise ValueError("pair bundle member roster mismatch")
        manifest = PairManifest.from_dict(reader.json(("manifest.json",)))
        members = tuple(s.member for s in manifest.source_snapshots)
        if reader.names(("sources",)) != members:
            raise ValueError("source snapshot member roster mismatch")
        payload = reader.read(("pair.jsonl",))
        if hashlib.sha256(payload).hexdigest() != manifest.pair_sha256 or not payload.endswith(
            b"\n"
        ):
            raise ValueError("pair bytes do not match manifest")
        pair = validate_cooperation_pair(io.load(payload[:-1]), enabled=True)
        if (content_digest(pair.to_dict()), pair.record_id) != (
            manifest.pair_digest,
            manifest.pair_id,
        ):
            raise ValueError("pair content does not match manifest")
        closure = tuple(s.source for s in manifest.source_snapshots)
        if _family(pair.source, closure) != pair.family:
            raise ValueError("pair family does not match source closure")
        records, total_bytes = {}, 0
        for snapshot in manifest.source_snapshots:
            data = reader.read(("sources", snapshot.member))
            total_bytes += len(data)
            if total_bytes > MAX_SOURCE_BYTES:
                raise ValueError("whole source closure exceeds 4 MiB")
            if hashlib.sha256(data).hexdigest() != snapshot.sha256:
                raise ValueError("source snapshot digest mismatch")
            records[snapshot.source.id] = _source_record(snapshot.source, data)
        record = records[pair.source.id]
        if pair.public_json != canonical(record["metadata"]["public_context"]).decode():
            raise ValueError("pair public projection differs from source")
        _admit(pair, record, manifest, authenticate, "optimizer_input")
        reader.recheck()
        return pair, records, manifest
    finally:
        reader.close()


def read_cooperation_pair(
    path: Path, *, authenticate: Authenticator | None = None, enabled: bool = False
) -> CooperationPair | None:
    if not enabled_flag(enabled):
        return None
    return _read_pair(path, authenticate)[0]

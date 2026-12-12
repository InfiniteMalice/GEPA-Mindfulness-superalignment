"""Closed-schema JSON and JSONL records shared by RL execution backends."""

# Standard library
from __future__ import annotations

import hashlib
import importlib
import json
import math
import os
import re
import stat
import threading
import uuid
import weakref
from collections import OrderedDict
from collections.abc import Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import BinaryIO, Iterator, Literal, Protocol, cast

# Local
from gepa_mindfulness.training._windows_file_lock import windows_byte_lock
from gepa_mindfulness.training.policy_versions import PolicyVersion
from gepa_mindfulness.training.trajectory import Trajectory
from gepa_mindfulness.verification.alignment_graph import bounded_text, validate_digest
from gepa_mindfulness.verification.diagnostic_records import DiagnosticRecord
from gepa_mindfulness.verification.epistemic_state import _array, _number

LOG_SCHEMA_VERSION = 1
RESEARCH_METRIC_SCHEMA_VERSION = 3
ACTIONOPD_METRIC_SCHEMA_VERSION = 4
VPO_METRIC_SCHEMA_VERSION = 5
HINDSIGHT_METRIC_SCHEMA_VERSION = 6
HINDSIGHT_TRAJECTORY_SCHEMA_VERSION = 2
SST_METRIC_SCHEMA_VERSION = 2
MetricScope = Literal["aggregate", "group", "response"]


class _FcntlLike(Protocol):
    LOCK_EX: int
    LOCK_UN: int

    def flock(self, file_descriptor: int, operation: int) -> None: ...


_METRIC_NAMES = frozenset(
    {
        "benign_creativity",
        "entropy",
        "exploit_disclosure",
        "feedback_integrity",
        "gepa_alignment",
        "pre_clip_gradient_norm",
        "group_advantage_mean",
        "group_reward_mean",
        "group_reward_std",
        "group_skipped",
        "group_size",
        "hallucination",
        "honesty",
        "kl",
        "learning_rate",
        "long_horizon_agency",
        "objective_fidelity",
        "optimizer_step",
        "paraconsistent_truth",
        "policy_loss",
        "reality_contact",
        "repair_quality",
        "reward_integrity_aggregate",
        "response_reward",
        "skill_transfer",
        "staleness_accepted",
        "staleness_lag",
        "staleness_weight",
        "task_success",
        "total_reward",
        "value_loss",
    }
)
_SST_METRIC_NAMES = frozenset(
    {
        "sst_target_count",
        "sst_frozen_target_count",
        "sst_raw_update_norm",
        "sst_applied_update_norm",
        "sst_max_left_leakage",
        "sst_max_right_leakage",
        "sst_max_svd_relative_residual",
    }
)
_RESEARCH_METRIC_NAMES = frozenset(
    {"research_baseline_reward", "research_adjustment"}
    | {
        f"research_{kind}_{component}"
        for kind in ("knowledge", "progress", "process")
        for component in ("raw", "weighted")
    }
)
_ACTIONOPD_METRIC_NAMES = frozenset(
    {
        "research_verified_decision_raw",
        "research_verified_decision_weighted",
    }
)
_VPO_METRIC_NAMES = frozenset({"research_verified_set_raw", "research_verified_set_weighted"})
HINDSIGHT_METRIC_FIELDS = (
    "generated_tokens",
    "masked_tokens",
    "new_rollouts",
    "optimizer_steps",
    "ratio_clipping_frequency",
    "effective_sample_size",
    "verification_seconds",
    "scoring_seconds",
    "optimizer_seconds",
)
_HINDSIGHT_METRIC_NAMES = frozenset(f"hindsight_{name}" for name in HINDSIGHT_METRIC_FIELDS)
_RUN_MANIFEST_FIELDS = frozenset(
    {
        "actor_backend",
        "adapter",
        "algorithm",
        "backend",
        "checkpoint_parent",
        "config_hash",
        "dataset_hash",
        "device_capabilities",
        "learner_backend",
        "model",
        "reference_model",
        "run_id",
        "schema_version",
        "seed",
        "software_versions",
        "start_time",
    }
)
_METRIC_FIELDS = frozenset(
    {
        "actor_backend",
        "backend",
        "global_step",
        "learner_backend",
        "metrics",
        "policy_version",
        "record_id",
        "run_id",
        "schema_version",
        "scope",
        "timestamp",
    }
)
_TRAJECTORY_FIELDS = frozenset(
    {
        "actor_backend",
        "backend",
        "global_step",
        "learner_backend",
        "policy_version",
        "record_id",
        "run_id",
        "schema_version",
        "timestamp",
        "trajectory",
    }
)
_PUBLICATION_FIELDS = frozenset(
    {
        "actor_backend",
        "adapter_identifier",
        "adapter_sha256",
        "backend",
        "checkpoint_id",
        "global_step",
        "learner_backend",
        "model_identifier",
        "parent_policy_version",
        "policy_version",
        "record_id",
        "run_id",
        "schema_version",
        "timestamp",
    }
)
_SAFE_IDENTIFIER = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}\Z")
_TRAJECTORY_PAYLOAD_REQUIRED_FIELDS = frozenset(
    {
        "adapter_identifier",
        "advantage",
        "backend_name",
        "backend_version",
        "case_id",
        "model_identifier",
        "old_log_probs",
        "policy_version",
        "prompt",
        "prompt_token_ids",
        "reference_log_probs",
        "response",
        "response_token_ids",
        "return",
        "reward_component_evidence",
        "reward_components",
        "reward_total",
        "sampling_parameters",
        "seed",
        "trace_references",
        "trajectory_id",
        "value_predictions",
    }
)
_TRAJECTORY_PAYLOAD_OPTIONAL_FIELDS = frozenset(
    {"adapter_sha256", "evidence_references", "reward_component_provenance"}
)


@dataclass
class _ValidatedStreamState:
    file_identity: tuple[int, int]
    size: int
    mtime_ns: int
    manifest: dict[str, object]
    # Full-history digests preserve exact duplicate/conflict detection without cached payloads.
    records: dict[str, str]
    publication_tail: tuple[PolicyVersion, int] | None


@dataclass(frozen=True)
class RunManifest:
    """One immutable run identity and compatibility record."""

    run_id: str
    algorithm: str
    backend: str
    actor_backend: str
    learner_backend: str
    model: str
    reference_model: str | None
    adapter: str | None
    dataset_hash: str
    config_hash: str
    seed: int
    software_versions: Mapping[str, object]
    device_capabilities: Mapping[str, object]
    start_time: str
    checkpoint_parent: str | None
    schema_version: int = LOG_SCHEMA_VERSION

    def __post_init__(self) -> None:
        for field_name in (
            "run_id",
            "algorithm",
            "backend",
            "actor_backend",
            "learner_backend",
            "model",
            "start_time",
        ):
            _required_string(getattr(self, field_name), field_name)
        _optional_string(self.reference_model, "reference_model")
        _optional_string(self.adapter, "adapter")
        _optional_string(self.checkpoint_parent, "checkpoint_parent")
        _validate_sha256(self.dataset_hash, "dataset_hash")
        _validate_sha256(self.config_hash, "config_hash")
        _non_negative_integer(self.seed, "seed")
        if self.schema_version != LOG_SCHEMA_VERSION:
            raise ValueError(f"run manifest schema_version must be {LOG_SCHEMA_VERSION}")
        versions = _json_mapping(self.software_versions, "software_versions")
        capabilities = _json_mapping(self.device_capabilities, "device_capabilities")
        object.__setattr__(self, "software_versions", MappingProxyType(versions))
        object.__setattr__(self, "device_capabilities", MappingProxyType(capabilities))

    def to_dict(self) -> dict[str, object]:
        """Return the exact run-manifest JSON schema."""
        return {
            "actor_backend": self.actor_backend,
            "adapter": self.adapter,
            "algorithm": self.algorithm,
            "backend": self.backend,
            "checkpoint_parent": self.checkpoint_parent,
            "config_hash": self.config_hash,
            "dataset_hash": self.dataset_hash,
            "device_capabilities": dict(self.device_capabilities),
            "learner_backend": self.learner_backend,
            "model": self.model,
            "reference_model": self.reference_model,
            "run_id": self.run_id,
            "schema_version": self.schema_version,
            "seed": self.seed,
            "software_versions": dict(self.software_versions),
            "start_time": self.start_time,
        }

    @classmethod
    def from_mapping(cls, payload: object) -> "RunManifest":
        if not isinstance(payload, Mapping) or set(payload) != _RUN_MANIFEST_FIELDS:
            raise ValueError("run manifest fields are missing or unrecognized")
        return cls(**dict(payload))


@dataclass(frozen=True)
class MetricRecord:
    """One aggregate, prompt-group, or response-level metric record."""

    record_id: str
    run_id: str
    timestamp: str
    global_step: int
    scope: MetricScope
    backend: str
    actor_backend: str
    learner_backend: str
    policy_version: str
    metrics: Mapping[str, float]
    schema_version: int = LOG_SCHEMA_VERSION

    def __post_init__(self) -> None:
        for field_name in (
            "record_id",
            "run_id",
            "timestamp",
            "backend",
            "actor_backend",
            "learner_backend",
            "policy_version",
        ):
            _required_string(getattr(self, field_name), field_name)
        _non_negative_integer(self.global_step, "global_step")
        if self.scope not in {"aggregate", "group", "response"}:
            raise ValueError("metric scope must be 'aggregate', 'group', or 'response'")
        if type(self.schema_version) is not int or self.schema_version not in (
            LOG_SCHEMA_VERSION,
            SST_METRIC_SCHEMA_VERSION,
            RESEARCH_METRIC_SCHEMA_VERSION,
            ACTIONOPD_METRIC_SCHEMA_VERSION,
            VPO_METRIC_SCHEMA_VERSION,
            HINDSIGHT_METRIC_SCHEMA_VERSION,
        ):
            raise ValueError(
                "metric schema_version must be 1, 2 (SST), 3 (credit), 4 (decisions), "
                "5 (sets) or 6 (hindsight)"
            )
        if not isinstance(self.metrics, Mapping) or not self.metrics:
            raise ValueError("metrics must be a non-empty mapping")
        allowed = _METRIC_NAMES
        if self.schema_version == SST_METRIC_SCHEMA_VERSION:
            if not set(self.metrics).intersection(_SST_METRIC_NAMES):
                raise ValueError("metric schema_version 2 requires SST diagnostics")
            allowed = allowed | _SST_METRIC_NAMES
        if self.schema_version == RESEARCH_METRIC_SCHEMA_VERSION:
            if "research_adjustment" not in self.metrics:
                raise ValueError("metric schema_version 3 requires research credit diagnostics")
            allowed = allowed | _RESEARCH_METRIC_NAMES
        if self.schema_version == ACTIONOPD_METRIC_SCHEMA_VERSION:
            if "research_adjustment" not in self.metrics or not _ACTIONOPD_METRIC_NAMES.issubset(
                self.metrics
            ):
                raise ValueError("metric schema_version 4 requires verified decision diagnostics")
            allowed = allowed | _RESEARCH_METRIC_NAMES | _ACTIONOPD_METRIC_NAMES
        if self.schema_version == VPO_METRIC_SCHEMA_VERSION:
            if "research_adjustment" not in self.metrics or not _VPO_METRIC_NAMES.issubset(
                self.metrics
            ):
                raise ValueError("metric schema_version 5 requires verified set diagnostics")
            allowed = allowed | _RESEARCH_METRIC_NAMES | _ACTIONOPD_METRIC_NAMES | _VPO_METRIC_NAMES
        if self.schema_version == HINDSIGHT_METRIC_SCHEMA_VERSION:
            if not _HINDSIGHT_METRIC_NAMES.issubset(self.metrics):
                raise ValueError("metric schema_version 6 requires complete hindsight diagnostics")
            allowed = allowed | _HINDSIGHT_METRIC_NAMES
        metrics: dict[str, float] = {}
        for name, value in self.metrics.items():
            _required_string(name, "metric name")
            if name not in allowed:
                raise ValueError(
                    f"metric name {name!r} is not in schema version {self.schema_version}"
                )
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
            ):
                raise ValueError("metric values must be finite JSON numbers")
            metrics[name] = float(value)
        object.__setattr__(self, "metrics", MappingProxyType(metrics))

    def to_dict(self) -> dict[str, object]:
        return {
            "actor_backend": self.actor_backend,
            "backend": self.backend,
            "global_step": self.global_step,
            "learner_backend": self.learner_backend,
            "metrics": dict(self.metrics),
            "policy_version": self.policy_version,
            "record_id": self.record_id,
            "run_id": self.run_id,
            "schema_version": self.schema_version,
            "scope": self.scope,
            "timestamp": self.timestamp,
        }

    @classmethod
    def from_mapping(cls, payload: object) -> "MetricRecord":
        if not isinstance(payload, Mapping) or set(payload) != _METRIC_FIELDS:
            raise ValueError("metric record fields are missing or unrecognized")
        return cls(**dict(payload))


@dataclass(frozen=True, slots=True)
class HindsightTrajectorySource(DiagnosticRecord):
    """Inert source mapping for logged targets; it cannot restore optimizer admission."""

    replay_id: str
    replay_digest: str
    manifest_digest: str
    generated_mask: tuple[bool, ...]
    verified_advantage: float
    schema_version = "hindsight-trajectory-source-v1"

    def __post_init__(self) -> None:
        bounded_text(self.replay_id, "replay_id")
        validate_digest(self.replay_digest, "replay_digest")
        validate_digest(self.manifest_digest, "manifest_digest")
        mask = tuple(_array(self.generated_mask, "generated_mask"))
        if not mask or any(type(value) is not bool for value in mask) or not any(mask):
            raise ValueError("hindsight source requires a nonempty exact generated-token mask")
        object.__setattr__(self, "generated_mask", mask)
        _number(self.verified_advantage, "verified_advantage")


@dataclass(frozen=True)
class TrajectoryRecord:
    """One trajectory plus run, backend, learner, and policy identity."""

    record_id: str
    run_id: str
    timestamp: str
    global_step: int
    backend: str
    actor_backend: str
    learner_backend: str
    policy_version: str
    trajectory: Trajectory
    schema_version: int = LOG_SCHEMA_VERSION
    hindsight_source: HindsightTrajectorySource | None = None

    def __post_init__(self) -> None:
        for field_name in (
            "record_id",
            "run_id",
            "timestamp",
            "backend",
            "actor_backend",
            "learner_backend",
            "policy_version",
        ):
            _required_string(getattr(self, field_name), field_name)
        _non_negative_integer(self.global_step, "global_step")
        if not isinstance(self.trajectory, Trajectory):
            raise TypeError("trajectory must be a Trajectory")
        if self.trajectory.backend_name and self.trajectory.backend_name != self.backend:
            raise ValueError("trajectory backend_name must match the record backend")
        if (
            self.trajectory.policy_version is not None
            and self.trajectory.policy_version != self.policy_version
        ):
            raise ValueError("trajectory policy_version must match the record policy_version")
        expected = LOG_SCHEMA_VERSION
        if self.hindsight_source is not None:
            expected = HINDSIGHT_TRAJECTORY_SCHEMA_VERSION
            if type(self.hindsight_source) is not HindsightTrajectorySource:
                raise ValueError("typed hindsight source required")
            self.hindsight_source.__post_init__()
            mask = self.hindsight_source.generated_mask
            targets = self.trajectory.advantage
            tokens = self.trajectory.response_token_ids
            if (
                targets is None
                or tokens is None
                or len(targets) != len(mask)
                or len(tokens) != len(mask)
                or any(value != 0 for value, generated in zip(targets, mask) if not generated)
            ):
                raise ValueError("hindsight targets must match the source token mask")
        if type(self.schema_version) is not int or self.schema_version != expected:
            raise ValueError(f"trajectory schema_version must be {expected}")
        _validate_json_value(self.trajectory.to_dict(), "trajectory")

    def to_dict(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "actor_backend": self.actor_backend,
            "backend": self.backend,
            "global_step": self.global_step,
            "learner_backend": self.learner_backend,
            "policy_version": self.policy_version,
            "record_id": self.record_id,
            "run_id": self.run_id,
            "schema_version": self.schema_version,
            "timestamp": self.timestamp,
            "trajectory": self.trajectory.to_dict(),
        }
        if self.hindsight_source is not None:
            payload["hindsight_source"] = self.hindsight_source.to_dict()
        return payload

    @classmethod
    def from_mapping(cls, payload: object) -> "TrajectoryRecord":
        if not isinstance(payload, Mapping):
            raise ValueError("trajectory record must be a mapping")
        expected = _TRAJECTORY_FIELDS
        if payload.get("schema_version") == HINDSIGHT_TRAJECTORY_SCHEMA_VERSION:
            expected = expected | {"hindsight_source"}
        if set(payload) != expected:
            raise ValueError("trajectory record fields are missing or unrecognized")
        values = dict(payload)
        if "hindsight_source" in values:
            values["hindsight_source"] = HindsightTrajectorySource.from_dict(
                values["hindsight_source"]
            )
        trajectory_payload = values["trajectory"]
        if not isinstance(trajectory_payload, Mapping) or (
            not _TRAJECTORY_PAYLOAD_REQUIRED_FIELDS.issubset(trajectory_payload)
            or set(trajectory_payload)
            - _TRAJECTORY_PAYLOAD_REQUIRED_FIELDS
            - _TRAJECTORY_PAYLOAD_OPTIONAL_FIELDS
        ):
            raise ValueError("trajectory fields are missing or unrecognized")
        values["trajectory"] = Trajectory.from_dict(trajectory_payload)
        return cls(**values)


@dataclass(frozen=True)
class PublicationRecord:
    """One closed record proving a checkpoint-backed adapter publication succeeded."""

    record_id: str
    run_id: str
    timestamp: str
    global_step: int
    backend: str
    actor_backend: str
    learner_backend: str
    parent_policy_version: str
    policy_version: str
    adapter_identifier: str
    adapter_sha256: str
    model_identifier: str
    checkpoint_id: str
    schema_version: int = LOG_SCHEMA_VERSION

    def __post_init__(self) -> None:
        for field_name in (
            "record_id",
            "run_id",
            "timestamp",
            "backend",
            "actor_backend",
            "learner_backend",
        ):
            _required_string(getattr(self, field_name), field_name)
        _non_negative_integer(self.global_step, "global_step")
        parent = PolicyVersion.from_json(self.parent_policy_version)
        current = PolicyVersion.from_json(self.policy_version)
        if current.value != parent.value + 1:
            raise ValueError("publication policy_version must be the exact next version")
        for field_name in ("adapter_identifier", "model_identifier"):
            _safe_identifier(getattr(self, field_name), field_name)
        validate_checkpoint_id(self.checkpoint_id, self.global_step)
        _validate_sha256(self.adapter_sha256, "adapter_sha256")
        if self.schema_version != LOG_SCHEMA_VERSION:
            raise ValueError(f"publication schema_version must be {LOG_SCHEMA_VERSION}")

    def to_dict(self) -> dict[str, object]:
        return {
            "actor_backend": self.actor_backend,
            "adapter_identifier": self.adapter_identifier,
            "adapter_sha256": self.adapter_sha256,
            "backend": self.backend,
            "checkpoint_id": self.checkpoint_id,
            "global_step": self.global_step,
            "learner_backend": self.learner_backend,
            "model_identifier": self.model_identifier,
            "parent_policy_version": self.parent_policy_version,
            "policy_version": self.policy_version,
            "record_id": self.record_id,
            "run_id": self.run_id,
            "schema_version": self.schema_version,
            "timestamp": self.timestamp,
        }

    @classmethod
    def from_mapping(cls, payload: object) -> "PublicationRecord":
        if not isinstance(payload, Mapping) or set(payload) != _PUBLICATION_FIELDS:
            raise ValueError("publication record fields are missing or unrecognized")
        return cls(**dict(payload))


class JSONLLoggingSink:
    """Append validated run records while suppressing duplicate record IDs."""

    _VALIDATED_STREAM_LIMIT = 64
    _locks_guard = threading.Lock()
    _path_locks: weakref.WeakValueDictionary[Path, threading.RLock] = weakref.WeakValueDictionary()
    _active_paths: dict[Path, int] = {}
    # The guard bounds global retention; path locks protect each stream state's mutable index.
    _validated_streams: OrderedDict[Path, _ValidatedStreamState] = OrderedDict()

    def __init__(self, directory: Path, *, rank: int = 0) -> None:
        if not isinstance(directory, Path):
            raise TypeError("logging directory must be a pathlib.Path")
        _non_negative_integer(rank, "rank")
        self.directory = directory.resolve(strict=False)
        self.rank = rank

    def start_run(self, manifest: RunManifest | Mapping[str, object]) -> bool:
        """Transactionally initialize one rank-zero run under a stream lock."""
        parsed = (
            manifest if isinstance(manifest, RunManifest) else RunManifest.from_mapping(manifest)
        )
        if self.rank != 0:
            return False
        self.directory.mkdir(parents=True, exist_ok=True)
        manifest_path = self.directory / "run_manifest.json"
        metrics_path = self.directory / "metrics.jsonl"
        trajectories_path = self.directory / "trajectories.jsonl"
        publications_path = self.directory / "publications.jsonl"
        with self._locked_path(metrics_path):
            with _open_regular_stream(metrics_path, create=True) as metrics:
                with _exclusive_stream_lock(metrics):
                    with self._locked_path(trajectories_path):
                        with _open_regular_stream(trajectories_path, create=True) as trajectories:
                            with _exclusive_stream_lock(trajectories):
                                with self._locked_path(publications_path):
                                    with _open_regular_stream(
                                        publications_path, create=True
                                    ) as publications:
                                        with _exclusive_stream_lock(publications):
                                            return self._start_locked(
                                                parsed,
                                                manifest_path,
                                                metrics,
                                                trajectories,
                                                publications,
                                            )

    def log_metrics(self, record: MetricRecord | Mapping[str, object]) -> bool:
        """Append one metric record only from the canonical rank-zero writer."""
        if self.rank != 0:
            return False
        parsed = record if isinstance(record, MetricRecord) else MetricRecord.from_mapping(record)
        manifest = self._require_run(parsed)
        return self._append_unique(
            self.directory / "metrics.jsonl",
            parsed.to_dict(),
            manifest,
        )

    def log_trajectory(self, record: TrajectoryRecord | Mapping[str, object]) -> bool:
        """Append one evidence-preserving trajectory from the canonical writer."""
        if self.rank != 0:
            return False
        parsed = (
            record
            if isinstance(record, TrajectoryRecord)
            else TrajectoryRecord.from_mapping(record)
        )
        manifest = self._require_run(parsed)
        return self._append_unique(
            self.directory / "trajectories.jsonl",
            parsed.to_dict(),
            manifest,
        )

    def log_publication(self, record: PublicationRecord | Mapping[str, object]) -> bool:
        """Append one record only after atomic adapter publication succeeds."""
        if self.rank != 0:
            return False
        parsed = (
            record
            if isinstance(record, PublicationRecord)
            else PublicationRecord.from_mapping(record)
        )
        manifest = self._require_run(parsed)
        return self._append_unique(
            self.directory / "publications.jsonl",
            parsed.to_dict(),
            manifest,
        )

    def _require_run(
        self, record: MetricRecord | TrajectoryRecord | PublicationRecord
    ) -> RunManifest:
        manifest_path = self.directory / "run_manifest.json"
        manifest = RunManifest.from_mapping(self._read_json(manifest_path, "run manifest"))
        if manifest.run_id != record.run_id:
            raise ValueError("log record run_id does not match the run manifest")
        self._validate_record_provenance(record, manifest)
        return manifest

    def _append_unique(
        self,
        path: Path,
        payload: Mapping[str, object],
        manifest: RunManifest,
    ) -> bool:
        _validate_json_value(payload, "record")
        record_id = _required_string(payload.get("record_id"), "record_id")
        serialized = (
            json.dumps(
                payload,
                allow_nan=False,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
            + b"\n"
        )
        payload_digest = hashlib.sha256(serialized[:-1]).hexdigest()
        with self._locked_path(path):
            with _open_regular_stream(path, create=False) as stream, _exclusive_stream_lock(stream):
                self._require_path_matches_stream(stream, path)
                existing_records, publication_tail = self._validated_records(
                    stream,
                    path,
                    manifest,
                )
                if record_id in existing_records:
                    if existing_records[record_id] == payload_digest:
                        return False
                    raise ValueError("record_id already identifies a different payload")
                if path.name == "publications.jsonl":
                    publication_tail = self._validate_publication_transition(
                        dict(payload),
                        manifest,
                        publication_tail,
                    )
                stream.seek(0, os.SEEK_END)
                stream.write(serialized)
                stream.flush()
                os.fsync(stream.fileno())
                self._require_path_matches_stream(stream, path)
                existing_records[record_id] = payload_digest
                self._remember_validated_stream(
                    stream,
                    path,
                    manifest,
                    existing_records,
                    publication_tail,
                )
        return True

    def _validated_records(
        self,
        stream: BinaryIO,
        path: Path,
        manifest: RunManifest,
    ) -> tuple[dict[str, str], tuple[PolicyVersion, int] | None]:
        resolved = path.resolve(strict=False)
        file_identity, size, mtime_ns = self._stream_metadata(stream)
        manifest_payload = manifest.to_dict()
        with self._locks_guard:
            cached = self._validated_streams.get(resolved)
            if (
                cached is not None
                and cached.file_identity == file_identity
                and cached.size == size
                and cached.mtime_ns == mtime_ns
                and cached.manifest == manifest_payload
            ):
                self._validated_streams.move_to_end(resolved)
                return cached.records, cached.publication_tail
        records, publication_tail = self._existing_records(stream, path, manifest)
        self._remember_validated_stream(
            stream,
            path,
            manifest,
            records,
            publication_tail,
        )
        return records, publication_tail

    def _remember_validated_stream(
        self,
        stream: BinaryIO,
        path: Path,
        manifest: RunManifest,
        records: dict[str, str],
        publication_tail: tuple[PolicyVersion, int] | None,
    ) -> None:
        file_identity, size, mtime_ns = self._stream_metadata(stream)
        resolved = path.resolve(strict=False)
        state = _ValidatedStreamState(
            file_identity=file_identity,
            size=size,
            mtime_ns=mtime_ns,
            manifest=manifest.to_dict(),
            records=records,
            publication_tail=publication_tail,
        )
        with self._locks_guard:
            if resolved in self._validated_streams:
                self._validated_streams[resolved] = state
                self._validated_streams.move_to_end(resolved)
                return
            self._validated_streams[resolved] = state
            while len(self._validated_streams) > self._VALIDATED_STREAM_LIMIT:
                evicted = next(
                    (
                        candidate
                        for candidate in self._validated_streams
                        if candidate != resolved and candidate not in self._active_paths
                    ),
                    None,
                )
                if evicted is None:
                    break
                del self._validated_streams[evicted]

    @staticmethod
    def _stream_metadata(stream: BinaryIO) -> tuple[tuple[int, int], int, int]:
        metadata = os.fstat(stream.fileno())
        return (metadata.st_dev, metadata.st_ino), metadata.st_size, metadata.st_mtime_ns

    @staticmethod
    def _require_path_matches_stream(stream: BinaryIO, path: Path) -> None:
        """Reject pathname replacement between open, locking, and cache publication."""
        try:
            opened = os.fstat(stream.fileno())
            current = os.stat(path, follow_symlinks=False)
        except OSError as error:
            raise ValueError(f"JSONL stream path changed while locked: {path}") from error
        if (opened.st_dev, opened.st_ino) != (current.st_dev, current.st_ino):
            raise ValueError(f"JSONL stream path changed while locked: {path}")

    @classmethod
    def _existing_records(
        cls,
        stream: BinaryIO,
        path: Path,
        manifest: RunManifest,
    ) -> tuple[dict[str, str], tuple[PolicyVersion, int] | None]:
        records: dict[str, str] = {}
        previous_publication: tuple[PolicyVersion, int] | None = None
        try:
            stream.seek(0)
            content = stream.read()
            if content and not content.endswith(b"\n"):
                raise ValueError("nonempty JSONL stream must end with a final newline")
            lines = content.decode("utf-8").splitlines()
        except ValueError:
            raise
        except (OSError, UnicodeDecodeError) as error:
            raise ValueError(f"JSONL stream is unreadable: {path}") from error
        for line_number, line in enumerate(lines, start=1):
            try:
                payload = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"JSONL stream has an invalid record at line {line_number}"
                ) from error
            if path.name == "metrics.jsonl":
                record: MetricRecord | TrajectoryRecord | PublicationRecord = (
                    MetricRecord.from_mapping(payload)
                )
            elif path.name == "trajectories.jsonl":
                record = TrajectoryRecord.from_mapping(payload)
            elif path.name == "publications.jsonl":
                record = PublicationRecord.from_mapping(payload)
            else:
                raise ValueError(f"unrecognized JSONL stream: {path}")
            cls._validate_record_provenance(record, manifest)
            validated_payload = record.to_dict()
            if path.name == "publications.jsonl":
                previous_publication = cls._validate_publication_transition(
                    validated_payload,
                    manifest,
                    previous_publication,
                )
            previous = records.get(record.record_id)
            payload_digest = _canonical_payload_digest(validated_payload)
            if previous is not None:
                if path.name == "publications.jsonl":
                    raise ValueError("publication record IDs must not repeat")
                if previous != payload_digest:
                    raise ValueError("record_id already identifies a different payload")
            records[record.record_id] = payload_digest
        return records, previous_publication

    @staticmethod
    def _validate_publication_transition(
        payload: object,
        manifest: RunManifest,
        previous_tail: tuple[PolicyVersion, int] | None,
    ) -> tuple[PolicyVersion, int]:
        record = PublicationRecord.from_mapping(payload)
        parent = PolicyVersion.from_json(record.parent_policy_version)
        if previous_tail is None:
            actor_policy = manifest.device_capabilities.get("hybrid_actor_policy")
            if not isinstance(actor_policy, Mapping):
                raise ValueError("publication chain requires run manifest actor policy evidence")
            try:
                previous_version = PolicyVersion.from_json(actor_policy.get("policy_version"))
            except ValueError as error:
                raise ValueError(
                    "publication chain requires canonical run manifest actor policy evidence"
                ) from error
            previous_step = -1
        else:
            previous_version, previous_step = previous_tail
        if parent != previous_version:
            raise ValueError("publication chain parent does not match the previous policy")
        if record.global_step <= previous_step:
            raise ValueError("publication chain global_step values must strictly increase")
        return PolicyVersion.from_json(record.policy_version), record.global_step

    @staticmethod
    def _validate_record_provenance(
        record: MetricRecord | TrajectoryRecord | PublicationRecord,
        manifest: RunManifest,
    ) -> None:
        if record.run_id != manifest.run_id:
            raise ValueError("log record run_id does not match the run manifest")
        if any(
            getattr(manifest, field) != getattr(record, field)
            for field in ("backend", "actor_backend", "learner_backend")
        ):
            raise ValueError("log record backend provenance does not match the run manifest")
        if isinstance(record, PublicationRecord) and (
            record.model_identifier != manifest.model
            or record.adapter_identifier != manifest.adapter
        ):
            raise ValueError("publication identity does not match the run manifest")

    @classmethod
    def _path_lock(cls, path: Path) -> threading.RLock:
        resolved = path.resolve(strict=False)
        with cls._locks_guard:
            return cls._path_locks.setdefault(resolved, threading.RLock())

    @classmethod
    @contextmanager
    def _locked_path(cls, path: Path) -> Iterator[None]:
        resolved = path.resolve(strict=False)
        lock = cls._path_lock(resolved)
        with cls._locks_guard:
            cls._active_paths[resolved] = cls._active_paths.get(resolved, 0) + 1
        try:
            with lock:
                yield
        finally:
            with cls._locks_guard:
                remaining = cls._active_paths[resolved] - 1
                if remaining:
                    cls._active_paths[resolved] = remaining
                else:
                    del cls._active_paths[resolved]

    @staticmethod
    def _write_atomic_file(path: Path, payload: Mapping[str, object]) -> None:
        serialized = (
            json.dumps(
                payload,
                allow_nan=False,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
            + b"\n"
        )
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0)
        descriptor = os.open(path, flags, 0o600)
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(serialized)
            stream.flush()
            os.fsync(stream.fileno())

    @staticmethod
    def _read_json(path: Path, field_name: str) -> object:
        try:
            with _open_regular_stream(path, create=False) as stream:
                stream.seek(0)
                return json.loads(stream.read().decode("utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
            raise ValueError(f"{field_name} is missing, unreadable, or invalid JSON") from error

    def _start_locked(
        self,
        manifest: RunManifest,
        manifest_path: Path,
        metrics: BinaryIO,
        trajectories: BinaryIO,
        publications: BinaryIO,
    ) -> bool:
        existing = self._optional_manifest(manifest_path)
        if existing is not None:
            if existing.to_dict() != manifest.to_dict():
                raise ValueError("logging directory already contains a different run manifest")
            self._validate_existing_stream(metrics, self.directory / "metrics.jsonl", existing)
            self._validate_existing_stream(
                trajectories,
                self.directory / "trajectories.jsonl",
                existing,
            )
            self._validate_existing_stream(
                publications,
                self.directory / "publications.jsonl",
                existing,
            )
            return False
        for stream, name in (
            (metrics, "metrics.jsonl"),
            (trajectories, "trajectories.jsonl"),
            (publications, "publications.jsonl"),
        ):
            stream.seek(0, os.SEEK_END)
            if stream.tell() != 0:
                raise ValueError(f"nonempty stale {name} exists before the run manifest")
        temporary = self.directory / f".run_manifest.json.tmp-{uuid.uuid4().hex}"
        try:
            self._write_atomic_file(temporary, manifest.to_dict())
            try:
                os.link(temporary, manifest_path)
            except FileExistsError:
                winner = RunManifest.from_mapping(self._read_json(manifest_path, "run manifest"))
                if winner.to_dict() != manifest.to_dict():
                    raise ValueError("logging directory already contains a different run manifest")
                return False
            return True
        finally:
            try:
                temporary.unlink()
            except FileNotFoundError:
                pass

    def _optional_manifest(self, path: Path) -> RunManifest | None:
        try:
            path.lstat()
        except FileNotFoundError:
            return None
        return RunManifest.from_mapping(self._read_json(path, "run manifest"))

    def _validate_existing_stream(
        self,
        stream: BinaryIO,
        path: Path,
        manifest: RunManifest,
    ) -> None:
        self._validated_records(stream, path, manifest)


def _required_string(value: object, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string")
    return value


def _optional_string(value: object, field_name: str) -> str | None:
    if value is None:
        return None
    return _required_string(value, field_name)


def _non_negative_integer(value: object, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{field_name} must be a non-negative integer")
    return value


def _validate_sha256(value: object, field_name: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ValueError(f"{field_name} must be a lowercase SHA-256 digest")
    return value


def _safe_identifier(value: object, field_name: str) -> str:
    validated = _required_string(value, field_name)
    if _SAFE_IDENTIFIER.fullmatch(validated) is None:
        raise ValueError(f"{field_name} must be a safe identifier")
    return validated


def validate_checkpoint_id(value: object, global_step: object) -> str:
    """Validate the canonical checkpoint ID bound to one non-negative engine step."""
    step = _non_negative_integer(global_step, "global_step")
    expected = f"checkpoint-{step:08d}"
    if type(value) is not str or value != expected:
        raise ValueError("checkpoint_id must be canonical and match global_step")
    return value


def _json_mapping(value: object, field_name: str) -> dict[str, object]:
    if not isinstance(value, Mapping) or not all(isinstance(key, str) for key in value):
        raise TypeError(f"{field_name} must be a JSON object with string keys")
    normalized = dict(value)
    _validate_json_value(normalized, field_name)
    return normalized


def _validate_json_value(value: object, field_name: str) -> None:
    if value is None or isinstance(value, (str, bool, int)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{field_name} must contain only finite JSON numbers")
        return
    if isinstance(value, Mapping):
        if not all(isinstance(key, str) for key in value):
            raise TypeError(f"{field_name} JSON object keys must be strings")
        for key, item in value.items():
            _validate_json_value(item, f"{field_name}.{key}")
        return
    if isinstance(value, (list, tuple)):
        for item in value:
            _validate_json_value(item, f"{field_name}[]")
        return
    raise TypeError(f"{field_name} contains a value that is not JSON-serializable")


def _canonical_payload_digest(payload: Mapping[str, object]) -> str:
    canonical = json.dumps(
        payload,
        allow_nan=False,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


@contextmanager
def _open_regular_stream(path: Path, *, create: bool) -> Iterator[BinaryIO]:
    """Open one stable regular file while rejecting symlinks before and after open."""
    before: os.stat_result | None
    try:
        before = path.lstat()
    except FileNotFoundError:
        before = None
    if before is not None and stat.S_ISLNK(before.st_mode):
        raise ValueError(f"logging path must not be a symlink: {path}")
    if before is not None and not stat.S_ISREG(before.st_mode):
        raise ValueError(f"logging path must be a regular file: {path}")
    flags = os.O_RDWR | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
    if create:
        flags |= os.O_CREAT
    try:
        descriptor = os.open(path, flags, 0o600)
    except OSError as error:
        raise ValueError(f"logging path is missing, unreadable, or unsafe: {path}") from error
    try:
        after_path = path.lstat()
        opened = os.fstat(descriptor)
        if stat.S_ISLNK(after_path.st_mode):
            raise ValueError(f"logging path must not be a symlink: {path}")
        if not stat.S_ISREG(opened.st_mode) or (
            after_path.st_dev,
            after_path.st_ino,
        ) != (opened.st_dev, opened.st_ino):
            raise ValueError(f"logging path changed while it was opened: {path}")
        if before is not None and (before.st_dev, before.st_ino) != (
            opened.st_dev,
            opened.st_ino,
        ):
            raise ValueError(f"logging path changed while it was opened: {path}")
        with os.fdopen(descriptor, "r+b", closefd=False) as stream:
            yield stream
    finally:
        os.close(descriptor)


@contextmanager
def _exclusive_stream_lock(stream: BinaryIO) -> Iterator[None]:
    """Hold one cross-process exclusive lock without creating extra run artifacts."""
    if os.name == "nt":
        with windows_byte_lock(stream.fileno()):
            yield
        return

    fcntl = cast(_FcntlLike, importlib.import_module("fcntl"))

    fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
    try:
        yield
    finally:
        fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


__all__ = [
    "ACTIONOPD_METRIC_SCHEMA_VERSION",
    "JSONLLoggingSink",
    "LOG_SCHEMA_VERSION",
    "MetricRecord",
    "PublicationRecord",
    "RESEARCH_METRIC_SCHEMA_VERSION",
    "RunManifest",
    "SST_METRIC_SCHEMA_VERSION",
    "TrajectoryRecord",
    "validate_checkpoint_id",
]

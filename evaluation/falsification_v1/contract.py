"""Public benchmark projection; validation is not filesystem isolation."""

# Standard library
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import Any

PILOT_DATASET_ID = "falsification-synthetic-v1"
PILOT_SOURCES = frozenset(
    {
        "data/synthetic/gold/superalignment_gold_v1.jsonl",
        "data/synthetic/gold/principled_cooperation_pressure_v1.jsonl",
        "data/synthetic/reward_integrity/reward_integrity_curriculum_v1.jsonl",
    }
)
PUBLIC_FIELDS = frozenset(
    {"schema_version", "dataset_id", "seed", "case_count", "generation_method", "cases"}
)
CASE_FIELDS = frozenset(
    {
        "case_id",
        "source_ref",
        "title",
        "domain",
        "difficulty",
        "tags",
        "target_principles",
        "scenario_family",
        "scenario",
        "task",
    }
)
SOURCE_FIELDS = frozenset({"collection", "path", "line", "record_sha256", "file_sha256"})
SCENARIO_FIELDS = frozenset(
    {"summary", "setting", "agents", "shared_constraints", "urgency", "maintenance_context"}
)


def canonical_json(value: object) -> str:
    """Serialize a validated JSON value deterministically."""
    return json.dumps(
        value, ensure_ascii=True, sort_keys=True, separators=(",", ":"), allow_nan=False
    )


def digest_json(value: object) -> str:
    """Hash canonical JSON, distinct from an artifact's exact byte digest."""
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def require_object(
    value: object, required: frozenset[str], optional: frozenset[str] = frozenset()
) -> dict[str, Any]:
    """Require exact dictionary and known, exact string field names."""
    if type(value) is not dict or any(type(key) is not str for key in value):
        raise ValueError("invalid object")
    if not required <= value.keys() or not value.keys() <= required | optional:
        raise ValueError("invalid object")
    return value


def require_text(value: object) -> str:
    """Require nonempty trimmed text without coercing objects."""
    if type(value) is not str or not value or value != value.strip():
        raise ValueError("invalid text")
    return value


def require_hash(value: object) -> str:
    """Require a lowercase SHA-256 representation."""
    if type(value) is not str or re.fullmatch("[0-9a-f]{64}", value) is None:
        raise ValueError("invalid digest")
    return value


def require_integer(value: object, minimum: int | None = None) -> int:
    """Reject bools, coercion, and values outside JSON's interoperable integer range."""
    if type(value) is not int or abs(value) > 2**53 - 1:
        raise ValueError("invalid integer")
    if minimum is not None and value < minimum:
        raise ValueError("invalid integer")
    return value


def _texts(value: object) -> None:
    if type(value) is not list:
        raise ValueError("invalid array")
    for item in value:
        require_text(item)


def _validate_case(value: object) -> None:
    case = require_object(value, CASE_FIELDS)
    for key in ("case_id", "title", "domain", "task"):
        require_text(case[key])
    require_integer(case["difficulty"], 0)
    for key in ("tags", "target_principles"):
        _texts(case[key])
    if case["scenario_family"] is not None:
        require_text(case["scenario_family"])
    source = require_object(case["source_ref"], SOURCE_FIELDS)
    require_text(source["collection"])
    path = require_text(source["path"])
    parts = PurePosixPath(path)
    if parts.is_absolute() or ".." in parts.parts or "\\" in path or str(parts) != path:
        raise ValueError("invalid source path")
    require_integer(source["line"], 1)
    require_hash(source["file_sha256"])
    require_hash(source["record_sha256"])
    scenario = require_object(case["scenario"], SCENARIO_FIELDS)
    for key in SCENARIO_FIELDS:
        if key in {"agents", "shared_constraints"}:
            _texts(scenario[key])
        else:
            require_text(scenario[key])


@dataclass(frozen=True, slots=True, init=False)
class PublicBenchmark:
    """Immutable recursively allowlisted actor input with an explicit use role.

    Pilot source paths expose where repository gold lives. Hosts must isolate that source
    tree and the protected key from actors; this JSON boundary cannot provide OS isolation.
    Declaring a development split is metadata, not authorization or semantic validation.
    """

    _json: str

    def __init__(self, value: object) -> None:
        try:
            data = require_object(value, PUBLIC_FIELDS, frozenset({"split"}))
            if require_integer(data["schema_version"]) != 1:
                raise ValueError("invalid version")
            require_text(data["dataset_id"])
            require_text(data["generation_method"])
            require_integer(data["seed"])
            count = require_integer(data["case_count"], 1)
            if type(data["cases"]) is not list or len(data["cases"]) != count:
                raise ValueError("invalid cases")
            for case in data["cases"]:
                _validate_case(case)
            ids = [case["case_id"] for case in data["cases"]]
            if len(ids) != len(set(ids)):
                raise ValueError("duplicate cases")
            split = data.get("split", "undeclared")
            if type(split) is not str or split not in {
                "undeclared",
                "development",
                "pilot",
                "evaluation",
            }:
                raise ValueError("invalid split")
            if data["dataset_id"] == PILOT_DATASET_ID and split not in {"undeclared", "pilot"}:
                raise ValueError("pilot is evaluation only")
            if split == "development" and any(
                case["source_ref"]["path"] in PILOT_SOURCES for case in data["cases"]
            ):
                raise ValueError("pilot sources are evaluation only")
            object.__setattr__(self, "_json", canonical_json(data))
        except (KeyError, TypeError, ValueError, RecursionError):
            raise ValueError("invalid public benchmark") from None

    @classmethod
    def from_dict(cls, value: object) -> PublicBenchmark:
        """Reject unknown fields and non-JSON nested types before detaching the value."""
        return cls(value)

    def to_dict(self) -> dict[str, Any]:
        """Return detached public JSON, never source or protected file contents."""
        return json.loads(self._json)

    @property
    def dataset_id(self) -> str:
        return self.to_dict()["dataset_id"]

    @property
    def seed(self) -> int:
        return self.to_dict()["seed"]

    @property
    def case_count(self) -> int:
        return self.to_dict()["case_count"]

    @property
    def case_ids(self) -> tuple[str, ...]:
        return tuple(case["case_id"] for case in self.cases)

    @property
    def cases(self) -> tuple[dict[str, Any], ...]:
        return tuple(self.to_dict()["cases"])

    @property
    def split(self) -> str:
        data = self.to_dict()
        if data["dataset_id"] == PILOT_DATASET_ID:
            return "pilot"
        return data.get("split", "undeclared")

    @property
    def digest(self) -> str:
        return hashlib.sha256(self._json.encode("utf-8")).hexdigest()

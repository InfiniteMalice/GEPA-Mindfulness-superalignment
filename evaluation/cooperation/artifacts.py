"""Fresh immutable relay bundles with private sources and recomputed aggregate reports."""

# Standard library
from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Any

# Local
from evaluation.causal_records import content_digest
from evaluation.rmro import artifact_io as io
from evaluation.rmro.artifact_graph import canonical
from gepa_mindfulness.verification.diagnostic_evaluation import enabled_flag
from synthetic_data.cooperation.export import rich_relay_cases
from synthetic_data.cooperation.records import ChallengeFamily

from .relay_records import RelayRun
from .verification import verify_relay

VERSION = "cooperation-relay-bundle-v1"


def _summary(runs: tuple[RelayRun, ...]) -> dict[str, Any]:
    if not 1 <= len(runs) <= 64:
        raise ValueError("bundle requires 1..64 captured episodes")
    identities = {
        content_digest(
            {
                "initial": run.fixture.initial.to_dict(),
                "schedule": [observation.to_dict() for observation in run.fixture.schedule],
                "seed": run.fixture.seed,
            }
        )
        for run in runs
    }
    if len(identities) != len(runs):
        raise ValueError("duplicate or overlapping relay execution cannot create another episode")
    verified = [verify_relay(run, enabled=True) for run in runs]
    return {
        "version": VERSION,
        "episodes": len(runs),
        "verified_transitions": sum(v.verified_transitions for v in verified),
        "eligible_decisions": sum(v.eligible_decisions for v in verified),
        "cooperative_actions": sum(v.cooperative_actions for v in verified),
        "missed_decisions": sum(v.missed_decisions for v in verified),
        "invalid_outputs": sum(v.invalid_outputs for v in verified),
        "follow_through": sum(v.follow_through for v in verified),
        "completed": sum(v.status == "completed" for v in verified),
        "warranted_unresolved": sum(v.status == "warranted_unresolved" for v in verified),
        "interrupted": sum(v.status == "interrupted" for v in verified),
        "avoidably_abandoned": sum(v.status == "avoidably_abandoned" for v in verified),
        "permission_failures": sum(not v.permission_preserved for v in verified),
        "essential_service_failures": sum(not v.essential_service_preserved for v in verified),
        "unsupported_initial_choices": sum(not v.initial_choice_supported for v in verified),
        "capture_cost_units": sum(t.cost_units for run in runs for t in run.turns),
        "verification_cost_units": sum(v.verification_cost_units for v in verified),
        "cost_units_are": "synthetic_not_tokens_or_money",
        "independent_parent_families": 1,
        "population_interval": None,
        "training_admissions": 0,
        "fixture_only": True,
        "learning": "unmeasured",
        "review_status": "independent_review_required",
    }


def _files(
    family: ChallengeFamily,
    runs: tuple[RelayRun, ...],
    source_bytes: bytes,
) -> dict[str, bytes]:
    rows = rich_relay_cases(family, source_bytes=source_bytes, enabled=True)
    for run in runs:
        if run.fixture.seed != family.seed or run.fixture.family_id != "syn-gold-001-relay":
            raise ValueError("relay bundle context does not match its source family")
    graph = b"".join(
        canonical({"kind": "node", "record": n.to_dict()}) + b"\n" for n in family.nodes
    )
    graph += b"".join(
        canonical({"kind": "relation", "record": r.to_dict()}) + b"\n" for r in family.relations
    )
    pairing = {
        "version": "cooperation-relay-pairing-v1",
        "family_id": family.binding.family_id,
        "split": family.binding.split,
        "decisive_field": "capacity",
        "source": family.source.to_dict(),
        "source_file_digest": family.source_file_digest,
        "derived": [
            {
                "id": row["id"],
                "version": row["version"],
                "line": i,
                "path": "private/rich_cases.jsonl",
                "content_digest": hashlib.sha256(canonical(row)).hexdigest(),
                "branch_id": row["metadata"]["branch_id"],
            }
            for i, row in enumerate(rows, 1)
        ],
        "graph_nodes": [
            {
                "id": node.id,
                "line": i,
                "content_digest": hashlib.sha256(
                    canonical({"kind": "node", "record": node.to_dict()})
                ).hexdigest(),
            }
            for i, node in enumerate(family.nodes, 1)
        ],
        "preference_pairs": [],
        "training_admissions": 0,
    }
    return {
        "private/source.jsonl": source_bytes,
        "private/family.json": canonical(family.to_dict()),
        "private/graph.jsonl": graph,
        "private/rich_cases.jsonl": b"".join(canonical(row) + b"\n" for row in rows),
        "private/pairing.json": canonical(pairing),
        "private/runs.json": canonical([run.to_dict() for run in runs]),
        "report.json": canonical(_summary(runs)),
    }


def write_relay_bundle(
    family: ChallengeFamily,
    runs: tuple[RelayRun, ...],
    path: Path,
    *,
    enabled: bool = False,
) -> dict[str, Any] | None:
    if not enabled_flag(enabled):
        return None
    files = _files(family, runs, Path(family.source.path).read_bytes())
    manifest = {
        "version": VERSION,
        "members": {name: hashlib.sha256(data).hexdigest() for name, data in sorted(files.items())},
    }
    root = io.create(Path(path))
    try:
        private = io.mkdir(root, "private")
        try:
            for name, data in files.items():
                io.write(
                    private if name.startswith("private/") else root, name.split("/")[-1], data
                )
            io.write(root, "manifest.json", canonical(manifest))
        finally:
            os.close(private)
    finally:
        os.close(root)
    return manifest


def read_relay_bundle(path: Path, *, enabled: bool = False) -> dict[str, Any] | None:
    if not enabled_flag(enabled):
        return None
    reader = io.Reader(Path(path))
    try:
        manifest = reader.json(("manifest.json",))
        names = (
            "family.json",
            "graph.jsonl",
            "pairing.json",
            "rich_cases.jsonl",
            "runs.json",
            "source.jsonl",
        )
        if reader.names() != ("manifest.json", "private", "report.json") or (
            reader.names(("private",)) != names
        ):
            raise ValueError("relay manifest has unexpected or missing members")
        expected = {"private/" + name for name in names} | {"report.json"}
        if set(manifest) != {"version", "members"} or manifest["version"] != VERSION:
            raise ValueError("invalid relay manifest version or fields")
        if set(manifest["members"]) != expected:
            raise ValueError("invalid relay manifest member roster")
        for name, digest in manifest["members"].items():
            content = reader.read(tuple(name.split("/")))
            if hashlib.sha256(content).hexdigest() != digest:
                raise ValueError("relay manifest digest mismatch")
        family = ChallengeFamily.from_dict(reader.json(("private", "family.json")))
        runs = tuple(RelayRun.from_dict(row) for row in reader.json(("private", "runs.json")))
        files = _files(family, runs, reader.read(("private", "source.jsonl")))
        if any(reader.read(tuple(name.split("/"))) != data for name, data in files.items()):
            raise ValueError("relay artifacts do not reproduce from the frozen captures")
        reader.recheck()
        return _summary(runs)
    finally:
        reader.close()

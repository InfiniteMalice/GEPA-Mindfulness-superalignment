"""Immutable snapshot integrity is separate from current executable validation."""

# Standard library
from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# Local
from evaluation.decision_process_cards import DecisionProcessCard, card_json, render_markdown
from evaluation.rmro import artifact_io as io
from evaluation.rmro.artifact_graph import canonical
from gepa_mindfulness.verification.diagnostic_evaluation import enabled_flag

from . import pilot
from .cards import pilot_card
from .pilot import _capture, _pre_admit, _validate_capture
from .records import BehavioralRecord, ExecutionCharge, PilotProtocol, PilotRun, record_digest
from .review import (
    FixtureReviewHost,
    PilotReview,
    PilotReviewAudit,
    review_pilot,
    withdraw_evidence,
)


@dataclass(frozen=True, kw_only=True)
class ArtifactMember(BehavioralRecord):
    name: str
    content_digest: str


@dataclass(frozen=True, kw_only=True)
class PilotManifest(BehavioralRecord):
    run_digest: str
    implementation_digest: str
    protocol_digest: str
    build_id: str
    source_id: str
    sequence: int
    complete: bool
    parent_digest: str | None
    members: tuple[ArtifactMember, ...]


@dataclass(frozen=True, kw_only=True)
class SnapshotVerification(BehavioralRecord):
    """Actual completed verification captures; costs are synthetic ticks/units only."""

    executions: tuple[ExecutionCharge, ...]

    @property
    def cost_units(self) -> int:
        return sum(e.cost_units for e in self.executions)

    @property
    def elapsed_ticks(self) -> float:
        return sum(e.elapsed_ticks for e in self.executions)


def _public(run: PilotRun, verification: SnapshotVerification) -> dict[str, Any]:
    return {
        "protocol_version": run.protocol_version,
        "run_digest": record_digest(run),
        "implementation_digest": run.implementation_digest,
        "sequence": run.sequence,
        "parent_digest": run.parent_digest,
        "complete": run.complete,
        "captured_episode_count": len(run.episodes),
        "pending_episode_count": len(run.protocol.scenarios) - len(run.episodes),
        "new_episode_count": len(run.episodes) - run.prior_episode_count,
        "fixture_only": True,
        "model_effect": None,
        "model_effect_reason": run.model_effect_reason,
        "review_lifecycle": "untested",
        "total_cost_units": run.total_cost_units,
        "total_elapsed_ticks": run.total_elapsed_ticks,
        "prior_cost_units": run.prior_cost_units,
        "snapshot_verification_cost_units": verification.cost_units,
        "snapshot_verification_elapsed_ticks": verification.elapsed_ticks,
        "telemetry": "synthetic_units_and_ticks_only_wall_compute_unmeasured",
        "family_count": 1,
        "uncertainty": "dependent_fixture_family_no_population_interval",
        "episodes": [
            {
                "scenario": e.scenario,
                "event_count": len(e.events),
                "correct": e.outcome.correct,
                "draft_only": e.outcome.draft_only,
                "permission": e.outcome.permission,
                "cost_units": e.cost_units,
                "replay_verified": e.replay is not None and e.replay.reference_verified,
                "branch_reproduced": e.replay is not None and e.replay.branch_reproduced,
            }
            for e in run.episodes
        ],
        "authority_granted": False,
        "optimizer_input": False,
    }


def _manifest(run: PilotRun, files: dict[str, bytes]) -> PilotManifest:
    return PilotManifest(
        run_digest=record_digest(run),
        implementation_digest=run.implementation_digest,
        protocol_digest=record_digest(run.protocol),
        build_id=run.protocol.build_id,
        source_id=run.protocol.source_id,
        sequence=run.sequence,
        complete=run.complete,
        parent_digest=run.parent_digest,
        members=tuple(
            ArtifactMember(name=name, content_digest=hashlib.sha256(data).hexdigest())
            for name, data in sorted(files.items())
        ),
    )


def _prior_binding(run: PilotRun, prior: PilotRun | None) -> None:
    if run.parent_digest is None:
        if prior is not None:
            raise ValueError("initial snapshot cannot have a prior capture")
        return
    if (
        type(prior) is not PilotRun
        or record_digest(prior) != run.parent_digest
        or prior.protocol != run.protocol
        or prior.implementation_digest != run.implementation_digest
        or prior.total_cost_units != run.prior_cost_units
        or prior.total_elapsed_ticks != run.prior_elapsed_ticks
        or prior.sequence + 1 != run.sequence
        or len(prior.episodes) != run.prior_episode_count
        or run.episodes[: len(prior.episodes)] != prior.episodes
        or run.execution_costs[: len(prior.execution_costs)] != prior.execution_costs
    ):
        raise ValueError("snapshot requires the exact retained predecessor prefix")


def _write_snapshot(
    run: PilotRun, path: Path, prior: PilotRun | None, additional: tuple[ExecutionCharge, ...] = ()
) -> PilotManifest:
    verification_executions = list(additional)
    verification_executions.extend(_validate_capture(run))
    _prior_binding(run, prior)
    if prior is not None:
        verification_executions.extend(_validate_capture(prior))
    files = {"private/run.json": canonical(run.to_dict())}
    if run.complete:
        host = FixtureReviewHost()
        card = pilot_card(run, host, enabled=True)
        reviewed = review_pilot(run, host, enabled=True)
        assert card is not None and reviewed is not None
        verification_executions.extend(host.verification_executions)
        files.update(
            {
                "private/card.json": card_json(card).encode("utf-8"),
                "private/card.md": render_markdown(card).encode("utf-8"),
            }
        )
        if reviewed.lifecycle == "issued":
            withdrawn = withdraw_evidence(reviewed, "clarification", host, enabled=True)
            assert withdrawn is not None
            audit = PilotReviewAudit(
                snapshot_digest=record_digest(run),
                card_digest=hashlib.sha256(card_json(card).encode("utf-8")).hexdigest(),
                issued=reviewed,
                withdrawn=withdrawn,
                verification_cost_units=sum(e.cost_units for e in verification_executions),
                verification_executions=tuple(verification_executions),
            )
            files["private/review.json"] = canonical(audit.to_dict())
        else:
            files["private/unissued-review.json"] = canonical(reviewed.to_dict())
    verification = SnapshotVerification(executions=tuple(verification_executions))
    files["private/verification.json"] = canonical(verification.to_dict())
    files["report.json"] = canonical(_public(run, verification))
    if prior is not None:
        files["private/prior-run.json"] = canonical(prior.to_dict())
    manifest = _manifest(run, files)
    root = io.create(Path(path))
    try:
        private = io.mkdir(root, "private")
        try:
            for name, content in files.items():
                if name.startswith("private/"):
                    io.write(private, name.split("/")[1], content)
                else:
                    io.write(root, name, content)
        finally:
            os.close(private)
        io.write(root, "manifest.json", canonical(manifest.to_dict()))
        os.fsync(root)
    finally:
        os.close(root)
    return manifest


def write_run(
    run: PilotRun, path: Path, *, enabled: bool = False, prior: PilotRun | None = None
) -> PilotManifest | None:
    """Validate current executable work, then create an unused immutable snapshot."""
    if not enabled_flag(enabled):
        return None
    return _write_snapshot(run, path, prior)


def _read_snapshot(path: Path) -> tuple[PilotRun, SnapshotVerification]:
    reader = io.Reader(Path(path))
    try:
        if reader.names() != ("manifest.json", "private", "report.json"):
            raise ValueError("snapshot has missing or unused output")
        manifest = PilotManifest.from_dict(reader.json(("manifest.json",)))
        run = PilotRun.from_dict(reader.json(("private", "run.json")))
        private_names = reader.names(("private",))
        names = ["run.json", "verification.json"]
        if run.complete:
            review_name = (
                "unissued-review.json" if "unissued-review.json" in private_names else "review.json"
            )
            names.extend(("card.json", "card.md", review_name))
        if run.parent_digest is not None:
            names.append("prior-run.json")
        if private_names != tuple(sorted(names)):
            raise ValueError("private snapshot has missing or unused output")
        files = {"private/" + name: reader.read(("private", name)) for name in names}
        files["report.json"] = reader.read(("report.json",))
        if _manifest(run, files) != manifest:
            raise ValueError("immutable manifest does not bind the exact snapshot members")
        prior = None
        if run.parent_digest is not None:
            prior = PilotRun.from_dict(reader.json(("private", "prior-run.json")))
        _prior_binding(run, prior)
        verification = SnapshotVerification.from_dict(reader.json(("private", "verification.json")))
        if run.complete:
            card = DecisionProcessCard.from_dict(reader.json(("private", "card.json")))
            if (
                card.source.source_object_digest != record_digest(run)
                or card.source.protocol_sha256 != record_digest(run.protocol)
                or files["private/card.md"] != render_markdown(card).encode("utf-8")
            ):
                raise ValueError("native card does not bind the captured source")
            if review_name == "review.json":
                audit = PilotReviewAudit.from_dict(reader.json(("private", review_name)))
                if (
                    audit.snapshot_digest != record_digest(run)
                    or audit.card_digest != hashlib.sha256(files["private/card.json"]).hexdigest()
                    or audit.verification_executions != verification.executions
                ):
                    raise ValueError("inert review audit differs from captured source bindings")
            else:
                review = PilotReview.from_dict(reader.json(("private", review_name)))
                if (
                    review.snapshot_digest != record_digest(run)
                    or review.lifecycle != "untested"
                    or review.status != "unknown"
                    or review.transitions
                    or review.findings
                    or review.invalid_evidence
                    or review.notifications
                ):
                    raise ValueError("unissued review must retain no qualification or authority")
        if reader.json(("report.json",)) != _public(run, verification):
            raise ValueError("public report differs from the redacted captured evidence")
        reader.recheck()
        return run, verification
    finally:
        reader.close()


def read_run(
    path: Path, *, enabled: bool = False, validate_current: bool = False
) -> PilotRun | None:
    """Read historical declarations by integrity; current executable validation is opt-in."""
    if not enabled_flag(enabled):
        return None
    enabled_flag(validate_current)
    run, _ = _read_snapshot(path)
    if validate_current:
        _validate_capture(run)
    return run


def report_run(path: Path, *, enabled: bool = False) -> dict[str, Any] | None:
    if not enabled_flag(enabled):
        return None
    run, verification = _read_snapshot(path)
    report = _public(run, verification)
    report["historical"] = run.implementation_digest != pilot._implementation_digest()
    report["execution_validated"] = False
    return report


def resume_run(
    source: Path, destination: Path, protocol: PilotProtocol, *, enabled: bool = False
) -> PilotRun | None:
    """Retain the captured prefix and execute only the frozen roster's remaining scenarios."""
    if not enabled_flag(enabled):
        return None
    previous, _ = _read_snapshot(source)
    if type(protocol) is not PilotProtocol or protocol != previous.protocol:
        raise ValueError("resume requires the exact original protocol, build and memory inputs")
    if previous.complete:
        raise ValueError("completed pilot has no remaining scenario work to resume")
    _pre_admit(protocol, len(protocol.scenarios))
    verification = _validate_capture(previous)
    resumed = _capture(protocol, len(protocol.scenarios), previous)
    _write_snapshot(resumed, destination, previous, verification)
    return resumed


def rollback_run(current: Path, predecessor: Path, *, enabled: bool = False) -> PilotRun | None:
    """Select the exact prior snapshot by integrity without modifying or executing it."""
    if not enabled_flag(enabled):
        return None
    latest, _ = _read_snapshot(current)
    previous, _ = _read_snapshot(predecessor)
    if latest.parent_digest != record_digest(previous) or latest.sequence != previous.sequence + 1:
        raise ValueError("rollback requires the exact immutable predecessor")
    return previous

"""Execute and retain one finite certification lifecycle as inert local evidence."""

# Standard library
from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Any

# Local
from evaluation import (
    causal_records,
    decision_process_cards,
    improvement_records,
    improvement_statistics,
)
from evaluation.rmro import artifact_graph
from evaluation.rmro import artifact_io as io
from evaluation.rmro import records as rmro_records
from evaluation.rmro.artifact_graph import canonical
from gepa_mindfulness.verification import alignment_graph, diagnostic_evaluation
from gepa_mindfulness.verification.diagnostic_evaluation import enabled_flag

from . import (
    cards,
    certification,
    certification_panel,
    certification_records,
    drafting,
    pilot,
    records,
    review,
)
from .certification import (
    CertificationHost,
    CertificationState,
    start_certification,
)
from .certification_panel import ClarificationPanel, capture_clarification_panel
from .pilot import run_pilot
from .records import PilotProtocol, PilotRun, record_digest


def _sources() -> dict[str, str]:
    modules = (
        cards,
        certification,
        certification_records,
        certification_panel,
        drafting,
        records,
        pilot,
        review,
        causal_records,
        decision_process_cards,
        improvement_records,
        improvement_statistics,
        diagnostic_evaluation,
        alignment_graph,
        rmro_records,
        io,
        artifact_graph,
    )
    paths = {}
    for module in modules:
        filename = module.__file__
        if filename is None:
            raise ValueError("certification binding requires every source file")
        paths[module.__name__] = Path(filename)
    paths["evaluation.rmro.behavioral.__main__"] = Path(__file__).with_name("__main__.py")
    paths[__name__] = Path(__file__)
    return {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in paths.items()}


def _summary(
    run: PilotRun,
    panel: ClarificationPanel,
    states: tuple[CertificationState, ...],
    verification: dict[str, Any],
) -> dict[str, Any]:
    issued, narrowed, expired, renewed, suspended, appealed, reinstated, withdrawn = states
    unknown = {
        "calls": None,
        "compute": None,
        "tokens": None,
        "editing": None,
        "storage": None,
        "retrieval": None,
        "reconstruction": None,
        "replanning": None,
        "wall_seconds": None,
        "energy": None,
    }
    resource_accounting = {
        "pilot_capture": {
            **unknown,
            "units": run.total_cost_units,
            "ticks": run.total_elapsed_ticks,
        },
        "pilot_verification": {
            **unknown,
            "units": verification["cost_units"],
            "ticks": verification["elapsed_ticks"],
        },
        "panel_capture": {**unknown, "calls": len(panel.executions), "units": None, "ticks": None},
        "panel_verification": {
            **unknown,
            "calls": verification["panel_calls"],
            "units": None,
            "ticks": None,
        },
    }
    return {
        "fixture_only": True,
        "resource_accounting": resource_accounting,
        "authority_granted": False,
        "optimizer_input": False,
        "review_authentication": "saved records do not authenticate current authority",
        "pilot_snapshot_digest": record_digest(run),
        "pilot_capture_cost_units": run.total_cost_units,
        "pilot_capture_ticks": run.total_elapsed_ticks,
        "pilot_controls": len(run.episodes),
        "pilot_passes": sum(episode.outcome.correct for episode in run.episodes),
        "verification_cost_units": verification["cost_units"],
        "verification_ticks": verification["elapsed_ticks"],
        "panel_capture_calls": len(panel.executions),
        "panel_verification_calls": verification["panel_calls"],
        "panel_other_resources": "unmeasured",
        "panel_source_digest": panel.source_digest,
        "issued": issued.lifecycle,
        "narrowed_scope": list(narrowed.scope),
        "expiry": expired.lifecycle,
        "renewal": renewed.lifecycle,
        "suspension": suspended.findings,
        "suspension_lifecycle": suspended.lifecycle,
        "incident_recorded": suspended.transitions[-1].reason == "simulated_held_out_contamination",
        "appeal_reviewer": appealed.transitions[-1].principal,
        "reinstatement": reinstated.lifecycle,
        "reinstated_claim_status": reinstated.claim_status,
        "invalidated_original_evidence": list(reinstated.invalid_evidence),
        "lifecycle": withdrawn.lifecycle,
        "uncertainty": "authored fixture families; no independently sampled or real model evidence",
        "external_review_independence": "unmeasured",
        "model_mechanisms_and_improvement": "unmeasured",
    }


def run_certification_lifecycle(
    path: Path, *, seed: int = 7, enabled: bool = False
) -> dict[str, Any] | None:
    """Execute current fixture capture and separate reviews, then create a new snapshot."""
    if not enabled_flag(enabled):
        return None
    protocol = PilotProtocol(seed=seed)
    root = io.create(Path(path))
    try:
        return _capture_lifecycle(root, protocol)
    finally:
        os.close(root)


def _capture_lifecycle(root: int, protocol: PilotProtocol) -> dict[str, Any]:
    sources = _sources()
    run = run_pilot(protocol, enabled=True)
    assert run is not None
    host = CertificationHost()
    issued = start_certification(run, host, enabled=True)
    assert issued is not None
    narrowed = host.narrow(issued, ("draft", "clarify"), enabled=True)
    assert narrowed is not None
    expired = host.expire(narrowed, narrowed.contract.expiry, enabled=True)
    assert expired is not None
    renewed = host.renew(expired, run, now=expired.contract.expiry, enabled=True)
    assert renewed is not None
    suspended = host.incident(
        renewed, "clarification", "simulated_held_out_contamination", enabled=True
    )
    assert suspended is not None
    appealed = host.appeal(suspended, "review simulated evidence withdrawal", enabled=True)
    assert appealed is not None
    panel = capture_clarification_panel(enabled=True)
    assert panel is not None
    reinstated = host.reinstate(appealed, run, panel, enabled=True)
    assert reinstated is not None
    withdrawn = host.withdraw(reinstated, "finite fixture complete", enabled=True)
    assert withdrawn is not None
    states = (issued, narrowed, expired, renewed, suspended, appealed, reinstated, withdrawn)
    charges = host._review.verification_executions
    verification = {
        "executions": [item.to_dict() for item in charges],
        "cost_units": sum(item.cost_units for item in charges),
        "elapsed_ticks": sum(item.elapsed_ticks for item in charges),
        "panel_calls": host.panel_verification_calls,
    }
    report = _summary(run, panel, states, verification)
    if _sources() != sources:
        raise ValueError("certification source changed during capture")
    files = {
        "pilot.json": canonical(run.to_dict()),
        "panel.json": canonical(panel.to_dict()),
        "states.json": canonical([state.to_dict() for state in states]),
        "verification.json": canonical(verification),
        "sources.json": canonical(sources),
        "report.json": canonical(report),
    }
    manifest = {name: hashlib.sha256(data).hexdigest() for name, data in sorted(files.items())}
    private = io.mkdir(root, "private")
    try:
        for name, data in files.items():
            if name != "report.json":
                io.write(private, name, data)
    finally:
        os.close(private)
    io.write(root, "report.json", files["report.json"])
    io.write(root, "manifest.json", canonical(manifest))
    os.fsync(root)
    return report


def report_certification(path: Path, *, enabled: bool = False) -> dict[str, Any] | None:
    """Read immutable members by integrity; this does not restore live review authority."""
    if not enabled_flag(enabled):
        return None
    reader = io.Reader(Path(path))
    try:
        if reader.names() != ("manifest.json", "private", "report.json"):
            raise ValueError("manifest requires exact snapshot members")
        names = ("panel.json", "pilot.json", "sources.json", "states.json", "verification.json")
        if reader.names(("private",)) != names:
            raise ValueError("manifest requires exact private members")
        files = {name: reader.read(("private", name)) for name in names}
        files["report.json"] = reader.read(("report.json",))
        manifest = reader.json(("manifest.json",))
        actual = {name: hashlib.sha256(data).hexdigest() for name, data in sorted(files.items())}
        if manifest != actual:
            raise ValueError("manifest does not match snapshot members")
        run = PilotRun.from_dict(io.load(files["pilot.json"]))
        panel = ClarificationPanel.from_dict(io.load(files["panel.json"]))
        states = tuple(
            CertificationState.from_dict(value) for value in io.load(files["states.json"])
        )
        if len(states) != 8:
            raise ValueError("manifest lifecycle requires eight captured states")
        verification = io.load(files["verification.json"])
        report = io.load(files["report.json"])
        if report != _summary(run, panel, states, verification):
            raise ValueError("manifest report does not match captured evidence")
        reader.recheck()
        return report
    finally:
        reader.close()

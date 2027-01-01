"""Whole-invocation work receipts for opt-in native exploration commands."""

# Standard library
from __future__ import annotations

import json
from pathlib import Path

# Local
from .exploration_artifacts import _add, _io_work, _read, _write
from .exploration_replay import ReplayMismatch
from .exploration_study import run_exploration_pilot


def _command(path: Path, *, capture: bool, seed: int = 7) -> int:
    work = _io_work()
    phases = {}
    phase = "capture" if capture else "read_verification"
    report = None
    error_message = None
    try:
        if capture:
            result = run_exploration_pilot(seed=seed, enabled=True)
            phases[phase] = result["report"]["work"].copy()
            _add(work, phases[phase])
            phase = "write_verification"
            _, used = _write(result, path)
            phases[phase] = used
            _add(work, used)
        phase = "read_verification"
        report, used = _read(path)
        phases[phase] = used
        _add(work, used)
    except (ValueError, OSError) as error:
        error_message = str(error)
        failed_work = error.work if isinstance(error, ReplayMismatch) else {}
        _add(work, failed_work)
        phases[phase] = dict(failed_work)
    completed = len(phases) - int(error_message is not None and phase in phases)
    output = dict(
        status="complete" if error_message is None else "rejected",
        invocation_work=dict(
            **work,
            new_captures=int(capture and (error_message is None or phase != "capture")),
            new_report_verifications=completed - int(capture and completed > 0),
            audited_study_passes=completed,
            attempted_study_passes=len(phases),
            native_simulation_cap=13824 * (3 if capture else 1),
            phases=phases,
            wall_seconds=None,
            money=None,
            memory_bytes=None,
        ),
    )
    if error_message is None:
        output["report"] = report
    else:
        output.update(error=error_message, failed_phase=phase)
    print(json.dumps(output, sort_keys=True, indent=2))
    return int(error_message is not None)

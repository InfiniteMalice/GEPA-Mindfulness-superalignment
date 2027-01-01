"""Whole-invocation accounting for separately opt-in Criteria bundle commands."""

# Standard library
from __future__ import annotations

import json
import os
from pathlib import Path

# Local
from evaluation.rmro import artifact_io as io
from gepa_mindfulness.verification.diagnostic_evaluation import enabled_flag

from .criteria_artifacts import _read, _write
from .criteria_study import run_criteria_study
from .criteria_work import CriteriaWorkError, _add_work, _empty_work


def execute(path: Path, *, capture: bool, seed: int = 7, enabled: bool = False) -> dict | None:
    if not enabled_flag(enabled):
        return None
    enabled_flag(capture)
    if type(seed) is not int or seed != 7:
        raise ValueError("criterion diagnostics require fixed seed 7")
    work = _empty_work()
    phases = {}
    phase = "capture" if capture else "read_verification"
    report, error_message = None, None
    parent, identity = None, None
    try:
        if capture:
            if os.path.lexists(path):
                raise FileExistsError(path)
            path = io._absolute(Path(path))
            parent = io._directory(path.parent)
            result = run_criteria_study(enabled=True)
            phases[phase] = result["report"]["work"].copy()
            _add_work(work, phases[phase])
            phase = "write_verification"
            _, used, identity = _write(result, path, parent=parent)
            phases[phase] = used
            _add_work(work, used)
        phase = "read_verification"
        report, used = _read(path, identity=identity, parent=parent)
        phases[phase] = used
        _add_work(work, used)
    except (ValueError, OSError) as error:
        error_message = str(error)
        used = error.work if isinstance(error, CriteriaWorkError) else {}
        _add_work(work, used)
        phases[phase] = dict(used)
    finally:
        if parent is not None:
            os.close(parent)
    completed = len(phases) - int(error_message is not None and phase in phases)
    output = dict(
        status="complete" if error_message is None else "rejected",
        invocation_work=dict(
            **work,
            new_captures=int(capture and (error_message is None or phase != "capture")),
            new_report_verifications=completed - int(capture and completed > 0),
            audited_study_passes=completed,
            attempted_study_passes=work["study_starts"],
            study_pass_cap=3 if capture else 1,
            failed_transfer_bytes_are_lower_bounds=True,
            phases=phases,
            money=None,
            memory_bytes=None,
            wall_seconds=None,
        ),
    )
    if error_message is None:
        output["report"] = report
    else:
        output.update(error=error_message, failed_phase=phase)
    return output


def _command(path: Path, *, capture: bool, seed: int = 7) -> int:
    output = execute(path, capture=capture, seed=seed, enabled=True)
    print(json.dumps(output, sort_keys=True, indent=2))
    return int(output["status"] != "complete")

"""Separate default-off CLI for finite pilot snapshot operations."""

# Standard library
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Callable

# Local
from .artifacts import read_run, report_run, resume_run, rollback_run, write_run
from .certification_artifacts import report_certification, run_certification_lifecycle
from .challenge import run_case18_study
from .control_studies import run_control_study
from .credit_study import run_credit_audit
from .epistemic import run_epistemic_study
from .pilot import run_pilot
from .records import PilotProtocol
from .recursive import run_recursive_study
from .safeguard import run_safeguard_study
from .safeguard_contexts import run_safeguard_contexts
from .study_artifacts import Study, report_study, write_study
from .transfer import run_transfer_study


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if "--enabled" not in args:
        return 0
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command",
        choices=(
            "pilot",
            "validate",
            "report",
            "resume",
            "rollback",
            "case18",
            "safeguard",
            "control",
            "epistemic",
            "credit-audit",
            "recursive",
            "transfer",
            "safeguard-contexts",
            "study-report",
            "certification",
            "certification-report",
        ),
    )
    parser.add_argument("--enabled", action="store_true")
    parser.add_argument("--input", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--predecessor", type=Path)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--max-episodes", type=int)
    parser.add_argument("--historical", action="store_true")
    options = parser.parse_args(args)
    if options.command == "certification":
        if options.output is None:
            parser.error("certification requires --output")
        run_certification_lifecycle(options.output, seed=options.seed, enabled=True)
    elif options.command == "certification-report":
        if options.input is None:
            parser.error("certification-report requires --input")
        print(json.dumps(report_certification(options.input, enabled=True), sort_keys=True))
    elif options.command in (
        "case18",
        "safeguard",
        "control",
        "epistemic",
        "credit-audit",
        "recursive",
        "transfer",
        "safeguard-contexts",
    ):
        if options.output is None:
            parser.error("study command requires --output")
        runners: dict[str, Callable[..., Study | None]] = {
            "case18": run_case18_study,
            "safeguard": run_safeguard_study,
            "control": run_control_study,
            "epistemic": run_epistemic_study,
            "credit-audit": run_credit_audit,
            "recursive": run_recursive_study,
            "transfer": run_transfer_study,
            "safeguard-contexts": run_safeguard_contexts,
        }
        runner = runners[options.command]
        study = runner(seed=options.seed, enabled=True)
        assert study is not None
        write_study(study, options.output, enabled=True)
    elif options.command == "study-report":
        if options.input is None:
            parser.error("study-report requires --input")
        print(
            json.dumps(
                report_study(options.input, enabled=True, validate_current=not options.historical),
                sort_keys=True,
            )
        )
    elif options.command == "pilot":
        if options.output is None:
            parser.error("pilot requires --output")
        run = run_pilot(
            PilotProtocol(seed=options.seed), enabled=True, max_episodes=options.max_episodes
        )
        assert run is not None
        write_run(run, options.output, enabled=True)
    elif options.command in ("validate", "report"):
        if options.input is None:
            parser.error("validate/report require --input")
        if options.command == "validate":
            read_run(options.input, enabled=True, validate_current=not options.historical)
        else:
            print(json.dumps(report_run(options.input, enabled=True), sort_keys=True))
    elif options.command == "resume":
        if options.input is None or options.output is None:
            parser.error("resume requires --input and --output")
        saved = read_run(options.input, enabled=True)
        assert saved is not None
        resume_run(options.input, options.output, saved.protocol, enabled=True)
    else:
        if options.input is None or options.predecessor is None:
            parser.error("rollback requires --input and --predecessor")
        rollback_run(options.input, options.predecessor, enabled=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

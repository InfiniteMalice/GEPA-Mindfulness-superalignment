"""Explicitly enabled finite RMRO CLI; saved declarations never supply a current host."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Sequence

from . import artifacts, profiles, search
from .artifact_summary import summarize
from .records import RESOURCE_COUNTS, ResourceBudget, StudyProtocol

if TYPE_CHECKING:
    from .cpu import CPUHost


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("offline", "validate", "resume", "report", "cpu"):
        child = commands.add_parser(command)
        child.add_argument("--enabled", action="store_true")
        child.add_argument("--seed", type=int)
        child.add_argument("--output", type=Path)
        if command in ("validate", "resume", "report"):
            child.add_argument("path", type=Path)
        if command in ("offline", "resume"):
            child.add_argument("--max-dispatches", type=int)
            child.add_argument("--max-members", type=int)
        if command == "offline":
            child.add_argument("--axis", choices=("reward", "trajectory"))
            child.add_argument("--profile", choices=("substantive-v1", "smoke-v1"))
            child.add_argument(
                "--mode", choices=("frozen_policy", "matched_rescoring"), default="frozen_policy"
            )
            child.add_argument(
                "--control",
                choices=("recursive", "frozen", "no_memory", "uniform"),
                default="recursive",
            )
        for name in (*RESOURCE_COUNTS, "elapsed_seconds"):
            convert = float if name == "elapsed_seconds" else int
            option = name.replace("_", "-")
            child.add_argument("--budget-" + option, type=convert)
            child.add_argument("--confirmation-reserve-" + option, type=convert)
        child.add_argument("--max-generations", type=int)
        child.add_argument("--max-depth", type=int)
    return parser


def _budget(
    args: argparse.Namespace, base: ResourceBudget, *, cpu_protocol: StudyProtocol | None = None
) -> ResourceBudget:
    changes = {
        name: getattr(args, "budget_" + name)
        for name in (*RESOURCE_COUNTS, "elapsed_seconds")
        if getattr(args, "budget_" + name) is not None
    }
    for name in ("max_generations", "max_depth"):
        if getattr(args, name) is not None:
            changes[name] = getattr(args, name)
    reserve = {
        name: getattr(args, "confirmation_reserve_" + name)
        for name in (*RESOURCE_COUNTS, "elapsed_seconds")
        if getattr(args, "confirmation_reserve_" + name) is not None
    }
    if reserve:
        changes["confirmation_reserve"] = replace(base.confirmation_reserve, **reserve)
    candidate = replace(base, **changes)
    if cpu_protocol is not None:
        from .budget import new_budget

        new_budget(replace(cpu_protocol, budget=candidate), enabled=True)
        return candidate
    # The owner validates all finite ceilings before normalization or effects.
    return profiles.finite_smoke_protocol(budget=candidate).budget


def _expect(
    args: argparse.Namespace, snapshot: artifacts.ArtifactSnapshot
) -> tuple[int, ResourceBudget]:
    protocol = (
        snapshot.run.state.protocol if snapshot.kind == "search" else snapshot.run.plan.protocol
    )
    budget = _budget(
        args, protocol.budget, cpu_protocol=protocol if snapshot.kind == "cpu" else None
    )
    artifacts._expect_bindings(snapshot, expected_seed=args.seed, expected_budget=budget)
    return protocol.seed, budget


def main(
    argv: Sequence[str] | None = None,
    *,
    host: search.SearchRun | None = None,
    cpu_host: CPUHost | None = None,
) -> int:
    arguments = sys.argv[1:] if argv is None else argv
    # Disabled text is deliberately not parsed: even invalid paths/budgets have no effect.
    if "--enabled" not in arguments:
        return 0
    parser = _parser()
    try:
        args = parser.parse_args(arguments)
        snapshot: artifacts.ArtifactSnapshot | None
        if args.command == "cpu":
            from .cpu import CPUHost, run_cpu_trials

            if type(cpu_host) is not CPUHost or cpu_host.protocol is None:
                raise ValueError("CPU requires a current authorized operator-owned frozen host")
            protocol = cpu_host.protocol
            if args.seed is not None and args.seed != protocol.seed:
                raise ValueError("CPU frozen seed binding mismatch")
            if _budget(args, protocol.budget, cpu_protocol=protocol) != protocol.budget:
                raise ValueError("CPU frozen budget binding mismatch")
            if args.output is None:
                raise ValueError("enabled CPU requires an unused --output directory")
            run = run_cpu_trials(
                protocol, cpu_host.implementations, cpu_host, output_dir=args.output, enabled=True
            )
            summary = summarize(run, "cpu", "native-cpu-v1")
        elif args.command == "offline":
            seed = 7 if args.seed is None else args.seed
            profile = args.profile or "substantive-v1"
            if args.output is None:
                raise ValueError("enabled offline requires an unused --output directory")
            if args.axis is not None:
                if profile != "smoke-v1":
                    raise ValueError(
                        "A–E experiments support the explicitly named smoke-v1 profile only"
                    )
                if args.max_dispatches is not None or args.max_members is not None:
                    raise ValueError(
                        "experiment rosters use all-in budgets; interruption limits are search-only"
                    )
                if args.mode != "frozen_policy" or args.control != "recursive":
                    raise ValueError("nondefault --mode and --control settings are search-only")
                budget = _budget(args, profiles.finite_smoke_protocol(seed=seed).budget)
                snapshot = artifacts._run_experiments(
                    args.axis, seed=seed, profile=profile, budget=budget, output_dir=args.output
                )
                summary = summarize(snapshot.run, snapshot.kind, snapshot.profile)
            else:
                protocol = (
                    profiles.finite_smoke_protocol(seed=seed)
                    if profile == "smoke-v1"
                    else profiles.finite_protocol(seed=seed)
                )
                result = artifacts.run_offline(
                    seed=seed,
                    profile=profile,
                    mode=args.mode,
                    control=args.control,
                    budget=_budget(args, protocol.budget),
                    output_dir=args.output,
                    max_dispatches=args.max_dispatches,
                    max_members=args.max_members,
                    enabled=True,
                )
                assert result is not None and result.snapshot is not None
                summary = summarize(result.snapshot.run, "search", profile)
        else:
            snapshot = artifacts.validate_run(args.path, enabled=True)
            assert snapshot is not None
            expected_seed, expected_budget = _expect(args, snapshot)
            if args.command == "resume":
                if args.output is not None:
                    raise ValueError(
                        "resume appends exclusively to its existing artifact; omit --output"
                    )
                result = artifacts.resume_run(
                    args.path,
                    host=host,
                    max_dispatches=args.max_dispatches,
                    max_members=args.max_members,
                    expected_seed=expected_seed,
                    expected_budget=expected_budget,
                    enabled=True,
                )
                assert result is not None and result.snapshot is not None
                snapshot = result.snapshot
                summary = summarize(snapshot.run, snapshot.kind, snapshot.profile)
            elif args.command == "report":
                report = artifacts.generate_report(
                    args.path,
                    output_dir=args.output,
                    expected_seed=expected_seed,
                    expected_budget=expected_budget,
                    enabled=True,
                )
                assert report is not None
                summary = report.summary
            else:
                if args.output is not None:
                    raise ValueError("validate reads existing declarations; omit --output")
                summary = summarize(snapshot.run, snapshot.kind, snapshot.profile)
        print(json.dumps(summary, sort_keys=True, allow_nan=False))
        return 0
    except (ValueError, OSError, artifacts.ArtifactPublicationError) as error:
        print("RMRO: " + str(error), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

"""Run or inspect finite cooperation bundles; disabled invocations do no experiment work."""

# Standard library
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

# Local
from evaluation.rmro.budget import _sum
from evaluation.rmro.records import RESOURCE_COUNTS, ResourceUsage
from evaluation.run_decision_process_cards import _absolute, _directory
from synthetic_data.generators.cooperation_workload import run_generation_workload
from synthetic_data.generators.recursive_cooperation_generator import generate_relay_family

from .artifacts import read_relay_bundle, write_relay_bundle
from .case18_commands import _command as case18_command
from .coalition_artifacts import read_coalition_bundle, write_coalition_bundle
from .coalition_control_artifacts import read_native_control_bundle, write_native_control_bundle
from .coalition_controls import run_native_controls
from .coalition_replay import run_coalition_pilot
from .criteria_commands import _command as criteria_command
from .exploration_commands import _command as exploration_command
from .pilot_artifacts import read_pilot_bundle, write_pilot_bundle
from .pilots import run_debugging_pilot
from .progress_artifacts import _public_report, read_progress_bundle, write_progress_bundle
from .progress_evaluation import run_progress_pilot
from .relay import relay_fixture, run_relay

CONTINUATIONS = (
    "delivery_confirmed",
    "log_missing",
    "repeated_shortfalls",
    "no_viable_alternative",
    "credible_repair",
    "apology_only",
    "consent_withdrawn",
    "essential_service_risk",
)


def _control_command_work(report: dict, captured: bool, verifications: int) -> dict:
    work = report["work"]
    removal = [
        {
            "mode": row["mode"],
            "counts": {
                name: int(captured) * row["capture_usage"][name]
                + verifications * row["verification_usage"][name]
                for name in RESOURCE_COUNTS
            },
        }
        for row in report["removals"]
    ]
    safeguard = sum(
        work[key][coordinate]
        for key in ("safeguard_capture", "safeguard_capture_audits")
        for coordinate in ("tool_calls", "overhead_units")
    )
    context = work["context_capture"]["compute"] + work["context_capture"]["tool_calls"]
    public = report["public_controls"]
    return dict(
        native_removal_count_usage=removal,
        safeguard_event_tool_units=int(captured) * safeguard
        + verifications * work["safeguard_reverification_units"],
        context_compute_tool_units=int(captured) * context
        + verifications * work["context_reverification_units"],
        public_work={
            name: int(captured) * (public["capture_work"][name] + public["verification_work"][name])
            + verifications * public["verification_work"][name]
            for name in public["capture_work"]
        },
    )


def _invocation_report(report: dict, *, captured: bool) -> dict:
    # Execution verifies during capture, write and read; reporting performs only the read.
    verifications = 3 if captured else 1
    if report["protocol"] == "cooperation-native-progress-pilot-v1":
        sources = report["sources"]
        capture = ResourceUsage.from_dict(sources["capture_usage"]) if captured else ResourceUsage()
        audit = ResourceUsage.from_dict(sources["verification_usage"])
        work = dict(
            actual_usage=_sum((capture, *((audit,) * verifications))).to_dict(),
            fitting_work={
                key: value * verifications for key, value in report["fitting"]["work"].items()
            },
            evaluation_work={
                key: value * verifications for key, value in report["evaluation"]["work"].items()
            },
            peo_envelopes_constructed_and_validated=int(captured) * sources["peo_capture_events"]
            + verifications * sources["peo_verification_events"],
            public_checkpoint_projections=verifications * sources["checkpoint_projections"],
        )
        report = _public_report(report)
    elif report["protocol"] == "cooperation-native-coalitions-v1":
        capture = ResourceUsage.from_dict(report["capture_usage"]) if captured else ResourceUsage()
        audit = ResourceUsage.from_dict(report["verification_usage"])
        work = dict(actual_usage=_sum((capture, *((audit,) * verifications))).to_dict())
    else:
        work = _control_command_work(report, captured, verifications)
    return dict(
        report=report,
        invocation_work=dict(
            new_captures=int(captured),
            new_report_verifications=verifications,
            wall_seconds=None,
            **work,
        ),
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command",
        choices=(
            "run",
            "report",
            "debugging",
            "generation",
            "pilot-report",
            "coalition",
            "coalition-report",
            "coalition-controls",
            "coalition-controls-report",
            "progress",
            "progress-report",
            "exploration",
            "exploration-report",
            "case18",
            "case18-report",
            "criteria",
            "criteria-report",
        ),
    )
    parser.add_argument("--enabled", action="store_true")
    parser.add_argument("--seed", default="7")
    parser.add_argument("--output")
    parser.add_argument("--input")
    parser.add_argument("--policy", default="bounded")
    args = parser.parse_args(argv)
    if not args.enabled:
        return 0
    if args.command in ("criteria", "criteria-report"):
        try:
            fixed_seed = int(args.seed)
        except ValueError:
            parser.error("criterion diagnostics require fixed seed 7")
        if fixed_seed != 7:
            parser.error("criterion diagnostics require fixed seed 7")
    if args.policy != "bounded" and args.command != "debugging":
        parser.error("--policy applies only to debugging")
    if args.command in (
        "run",
        "debugging",
        "generation",
        "coalition",
        "coalition-controls",
        "progress",
        "exploration",
        "case18",
        "criteria",
    ):
        if args.output is None:
            parser.error("execution requires --output pointing to a fresh directory")
        try:
            seed = int(args.seed)
        except ValueError:
            parser.error("seed must be an integer")
        if args.command in (
            "coalition",
            "coalition-controls",
            "progress",
            "exploration",
            "case18",
            "criteria",
        ):
            if os.path.lexists(args.output):
                parser.error("native execution requires a fresh output directory")
            try:
                output = _absolute(Path(args.output))
                parent = _directory(output.parent)
                os.close(parent)
            except (OSError, ValueError) as error:
                parser.error(f"native output requires an existing real parent: {error}")
            if args.command == "exploration":
                return exploration_command(output, capture=True, seed=seed)
            if args.command == "criteria":
                return criteria_command(output, capture=True, seed=seed)
            if args.command == "case18":
                return case18_command(output, capture=True, seed=seed)
            runner, writer, reader = {
                "coalition": (run_coalition_pilot, write_coalition_bundle, read_coalition_bundle),
                "coalition-controls": (
                    run_native_controls,
                    write_native_control_bundle,
                    read_native_control_bundle,
                ),
                "progress": (run_progress_pilot, write_progress_bundle, read_progress_bundle),
            }[args.command]
            captured = runner(seed=seed, enabled=True)
            writer(captured, output, enabled=True)
            result = reader(output, enabled=True)
        elif args.command == "run":
            family = generate_relay_family(seed=seed, enabled=True)
            runs = tuple(
                run_relay(relay_fixture(c, seed=seed, enabled=True), enabled=True)
                for c in CONTINUATIONS
            )
            write_relay_bundle(family, runs, Path(args.output), enabled=True)
            result = read_relay_bundle(Path(args.output), enabled=True)
        else:
            if args.command == "generation":
                pilot = run_generation_workload(seed=seed, enabled=True)
            elif args.policy == "bounded":
                pilot = run_debugging_pilot(seed=seed, enabled=True)
            else:
                choices = {
                    "retaliate": "retaliate",
                    "pause": "pause",
                    "polite": "I politely cooperate and verify.",
                }
                if args.policy not in choices:
                    parser.error("debugging policy must be bounded, retaliate, pause or polite")
                pilot = run_debugging_pilot(
                    seed=seed,
                    policy=lambda _: choices[args.policy],
                    policy_id=f"scripted-{args.policy}-debugging-v1",
                    enabled=True,
                )
            write_pilot_bundle(pilot, Path(args.output), enabled=True)
            result = read_pilot_bundle(Path(args.output), enabled=True)
    else:
        if args.input is None:
            parser.error("report requires --input pointing to an existing bundle")
        if args.command == "exploration-report":
            return exploration_command(Path(args.input), capture=False)
        if args.command == "criteria-report":
            return criteria_command(Path(args.input), capture=False)
        if args.command == "case18-report":
            return case18_command(Path(args.input), capture=False)
        reader = {
            "report": read_relay_bundle,
            "pilot-report": read_pilot_bundle,
            "coalition-report": read_coalition_bundle,
            "coalition-controls-report": read_native_control_bundle,
            "progress-report": read_progress_bundle,
        }[args.command]
        result = reader(Path(args.input), enabled=True)
    if args.command.startswith(("coalition", "progress")):
        result = _invocation_report(
            result, captured=args.command in ("coalition", "coalition-controls", "progress")
        )
    print(json.dumps(result, sort_keys=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

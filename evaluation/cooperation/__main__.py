"""Run or inspect finite cooperation bundles; disabled invocations do no experiment work."""

# Standard library
from __future__ import annotations

import argparse
import json
from pathlib import Path

# Local
from synthetic_data.generators.cooperation_workload import run_generation_workload
from synthetic_data.generators.recursive_cooperation_generator import generate_relay_family

from .artifacts import read_relay_bundle, write_relay_bundle
from .pilot_artifacts import read_pilot_bundle, write_pilot_bundle
from .pilots import run_debugging_pilot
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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command", choices=("run", "report", "debugging", "generation", "pilot-report")
    )
    parser.add_argument("--enabled", action="store_true")
    parser.add_argument("--seed", default="7")
    parser.add_argument("--output")
    parser.add_argument("--input")
    parser.add_argument("--policy", default="bounded")
    args = parser.parse_args(argv)
    if not args.enabled:
        return 0
    if args.policy != "bounded" and args.command != "debugging":
        parser.error("--policy applies only to debugging")
    if args.command in ("run", "debugging", "generation"):
        if args.output is None:
            parser.error("execution requires --output pointing to a fresh directory")
        try:
            seed = int(args.seed)
        except ValueError:
            parser.error("seed must be an integer")
        if args.command == "run":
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
        reader = read_relay_bundle if args.command == "report" else read_pilot_bundle
        result = reader(Path(args.input), enabled=True)
    print(json.dumps(result, sort_keys=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

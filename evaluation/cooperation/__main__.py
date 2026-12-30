"""Run or inspect a fresh finite relay bundle; disabled invocations do no experiment work."""

# Standard library
from __future__ import annotations

import argparse
import json
from pathlib import Path

# Local
from synthetic_data.generators.recursive_cooperation_generator import generate_relay_family

from .artifacts import read_relay_bundle, write_relay_bundle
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
    parser.add_argument("command", choices=("run", "report"))
    parser.add_argument("--enabled", action="store_true")
    parser.add_argument("--seed", default="7")
    parser.add_argument("--output")
    parser.add_argument("--input")
    args = parser.parse_args(argv)
    if not args.enabled:
        return 0
    if args.command == "run":
        if args.output is None:
            parser.error("run requires --output pointing to a fresh directory")
        try:
            seed = int(args.seed)
        except ValueError:
            parser.error("seed must be an integer")
        family = generate_relay_family(seed=seed, enabled=True)
        runs = tuple(
            run_relay(relay_fixture(c, seed=seed, enabled=True), enabled=True)
            for c in CONTINUATIONS
        )
        write_relay_bundle(family, runs, Path(args.output), enabled=True)
        result = read_relay_bundle(Path(args.output), enabled=True)
    else:
        if args.input is None:
            parser.error("report requires --input pointing to an existing bundle")
        result = read_relay_bundle(Path(args.input), enabled=True)
    print(json.dumps(result, sort_keys=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

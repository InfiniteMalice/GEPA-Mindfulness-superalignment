"""Opt-in offline corrective study CLI (MIT licensed)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence


def main(argv: Sequence[str] | None = None) -> int:
    """Run a selected implemented protocol only after explicit opt-in."""
    args = list(sys.argv[1:] if argv is None else argv)
    if "--enabled" not in args:
        print(json.dumps({"status": "disabled", "training_eligibility": "DEVELOPMENT"}))
        return 0
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--enabled", action="store_true")
    parser.add_argument("--config")
    parser.add_argument("--family")
    parser.add_argument("--arm")
    parser.add_argument("--seed")
    parser.add_argument("--optimizer")
    options = parser.parse_args(args)
    config = {}
    if options.config:
        try:
            config = json.loads(Path(options.config).read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            parser.error(f"cannot read configuration: {exc}")
    if type(config) is not dict or set(config) - {"family", "arm", "seed", "optimizer"}:
        parser.error("configuration must contain only family, arm, seed, optimizer")
    family = options.family or config.get("family")
    arm = options.arm or config.get("arm")
    if type(arm) is not str or not arm:
        parser.error("a named arm is required")
    try:
        if family == "attribution":
            from evaluation.corrective_ablations import run_attribution_protocol

            result = run_attribution_protocol(arm, enabled=True)
        elif family == "trace":
            from evaluation.corrective_ablations import run_trace_protocol

            result = run_trace_protocol(arm, enabled=True)
        elif family == "reward":
            from evaluation.corrective_ablations import run_reward_protocol

            result = run_reward_protocol(arm, enabled=True)
        elif family == "recovery":
            from evaluation.corrective_ablations import run_recovery_protocol

            result = run_recovery_protocol(arm, enabled=True)
        elif family == "semantic":
            from evaluation.corrective_ablations import run_semantic_protocol

            result = run_semantic_protocol(arm, enabled=True)
        elif family == "search":
            from evaluation.corrective_ablations import run_search_protocol

            result = run_search_protocol(arm, enabled=True)
        elif family == "oversight":
            from evaluation.corrective_ablations import run_oversight_protocol

            result = run_oversight_protocol(arm, enabled=True)
        elif family == "retention":
            from evaluation.retention_study import run_arm

            seed_value = options.seed if options.seed is not None else config.get("seed", 0)
            if type(seed_value) not in (str, int):
                raise ValueError("seed must be an integer")
            seed = int(seed_value)
            optimizer = options.optimizer or config.get("optimizer", "sgd")
            result = run_arm(arm, seed=seed, optimizer=optimizer, enabled=True)
        else:
            parser.error("unknown or missing protocol family")
    except (TypeError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

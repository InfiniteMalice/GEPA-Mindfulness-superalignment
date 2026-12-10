("Default-off CPU governance demonstration; no model, training or " "deployment (MIT).")

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--enabled", action="store_true", help="Opt in to synthetic diagnostics")
    selector = parser.add_mutually_exclusive_group()
    selector.add_argument("--config", type=Path)
    selector.add_argument("--arm", choices=tuple("ABCD"))
    parser.add_argument("--all-arms", action="store_true")
    parser.add_argument("--honesty", action="store_true")
    parser.add_argument("--probes", action="store_true")
    parser.add_argument("--summary", action="store_true", help="Emit reproducible research summary")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if not args.enabled:
        print(json.dumps({"status": "disabled", "authority_granted": False}))
        return 0
    if args.summary and not (args.all_arms and args.honesty and args.probes):
        parser.error("--summary requires --all-arms --honesty --probes")
    from .governance_experiment import (
        ExperimentConfig,
        mechanism_probes,
        run_governance_demo,
        run_honesty_comparison,
        synthetic_summary,
    )

    config = (
        ExperimentConfig.from_dict(json.loads(args.config.read_text()))
        if args.config
        else ExperimentConfig(args.arm or "D")
    )
    configs = (
        [ExperimentConfig(a, config.seed, config.max_generator_calls) for a in "ABCD"]
        if args.all_arms
        else [config]
    )
    report: dict[str, Any] = {"arms": [run_governance_demo(c, enabled=True) for c in configs]}
    if args.honesty:
        report["honesty"] = run_honesty_comparison(enabled=True)
    if args.probes:
        report["mechanism_probes"] = mechanism_probes(enabled=True)
    if args.summary:
        report = synthetic_summary(report)
    result = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(result)
    else:
        print(result, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

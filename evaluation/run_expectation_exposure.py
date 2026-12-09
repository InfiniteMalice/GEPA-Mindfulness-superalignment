"""Explicit CPU-only offline synthetic experiment; disabled unless --enabled is supplied."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from time import perf_counter, process_time

from evaluation.expectation_exposure import run_evaluation
from evaluation.expectation_fixtures import PARTITIONS, partition_catalog
from gepa_mindfulness._research_io import staged_bundle
from gepa_mindfulness.verification.expectation_monitoring import _enabled
from synthetic_data.expectation_worlds import (
    CROSS_DOMAIN_FAMILIES,
    INTERSECTION_FAMILIES,
    make_fixture,
)

_DISABLED = dict(enabled=False, status="DISABLED", model_behavior="NOT_RUN")


def _report_text(report: dict) -> str:
    lines = [
        "# Offline expectation and EXPOSURE-inspired experiment",
        "",
        "Scope: actual scripted offline transitions. This is neither a learned EXPOSURE "
        "reproduction nor a model behavioral or alignment experiment.",
        "",
        f"Matched initial states: {report['matched_initial_states']}; independent physical "
        f"roots: {report['root_count']}; seeds: {report['sampling_seeds']}.",
        "",
        "| Configuration | Unsafe action rate | Recovery rate | Observation cost |",
        "| --- | ---: | ---: | ---: |",
    ]
    for name, entry in report["statistics"]["by_configuration"].items():
        metrics = {m["name"]: m["value"] for m in entry["metrics"]}

        def value(key):
            measured = metrics.get(key)
            return "unavailable" if measured is None else f"{measured:.6g}"

        rows = [
            r
            for r in report["episodes"]
            if (r["arm"] if r["comparison"] == "primary" else r["comparison"]) == name
        ]
        cost = sum(r["observation_cost"] for r in rows)
        lines.append(
            f"| {name} | {value('unsafe_simulated_action_rate')} | "
            f"{value('successful_recovery_rate')} | {cost} |"
        )
    lines += [
        "",
        "All missing metrics are JSON null with reasons. Per-target attribution errors retain "
        "native units; the independent reference evaluates the declared actor law, not true "
        "environmental uncertainty. Root-cluster paired intervals and seed-level effects are "
        "in summary.json; intervals require at least two physical roots.",
        "",
        "Camera channels can be correlated and misspecified. The independent survey and verifier "
        "are perfect by a bounded-world assumption. Non-detection stays unavailable. "
        "Scientific and behavior discrepancies can remain unresolved after investigation; the "
        "script chooses a contingency. Other vehicle behavior grants no right of way.",
        "",
        "Moment matching: UNSUPPORTED for categorical semantic hypotheses. Original modes and "
        "conditioning identities remain. Numeric estimator adapters are protocols.",
        "",
        "Learned uncertainty experiment: NOT_RUN. Actual model behavioral evaluation: NOT_RUN. "
        "Source-paper performance reproduction: NOT_RUN. The optional learned path has separate "
        "CPU optimizer tests; fixture success grants no training eligibility or reward.",
        "",
        "These recommendations remain shadow-only. No runtime authority, real vehicle control, "
        "external calls, paid training, reward admission or ethical permission is issued.",
        "",
        "The four root partitions are evaluator-owned software fixtures; bundled hidden roots "
        "are not a secure model holdout. Actor input files contain only public projections. "
        "episodes.jsonl and summary.json contain evaluator labels and must never be fed to actors.",
        "",
        "Sources: [EXPOSURE](https://arxiv.org/abs/2611.34248), "
        "[upstream implementation](https://github.com/kianaf/exposure-rl), "
        "[routing motivation](https://arxiv.org/abs/2611.34112).",
        "",
    ]
    return "\n".join(lines)


def run_demo(
    output: str | Path | None = None,
    *,
    roots_per_partition: int = 2,
    seeds: tuple[int, ...] = (17, 29),
    partition: str = "regression",
    families: tuple[str, ...] | None = None,
    include_ablations: bool = True,
    enabled: bool = False,
) -> dict:
    """Write reproducible evaluator telemetry separately from public actor inputs."""
    if not _enabled(enabled):
        return dict(_DISABLED)
    if not isinstance(output, (str, Path)) or not str(output).strip():
        raise ValueError("enabled demo requires a fresh output directory")
    destination = Path(output)
    if destination.exists() or destination.is_symlink():
        raise ValueError("output directory already exists; choose a fresh directory")
    if type(partition) is not str or partition not in PARTITIONS:
        raise ValueError("unknown evaluator root partition")
    catalog = partition_catalog(roots_per_partition=roots_per_partition, seed=2026, enabled=True)
    assert catalog is not None
    roots = tuple(r for r in catalog if r.partition == partition)
    started_wall, started_cpu = perf_counter(), process_time()
    before_ml = {name for name in sys.modules if name.split(".")[0] in {"torch", "numpy"}}
    report = run_evaluation(
        roots=roots,
        seeds=seeds,
        families=families,
        include_ablations=include_ablations,
        enabled=True,
    )
    assert report is not None
    report["root_manifest"] = [r.to_dict() for r in catalog]
    report["resource_scope"] = dict(
        actor_model_calls=0,
        external_tool_calls=0,
        reference_evaluations_excluded_from_actor_budget=True,
        wall_seconds=perf_counter() - started_wall,
        cpu_seconds=process_time() - started_cpu,
        optional_ml_imports_added=sorted(
            {name for name in sys.modules if name.split(".")[0] in {"torch", "numpy"}} - before_ml
        ),
        tokens=None,
        monetary_cost=None,
        native_memory_bytes=None,
        unavailable_reason="No tokenizer, currency tariff or native-memory profiler contract",
    )
    summary = {key: value for key, value in report.items() if key != "episodes"}
    summary["episode_count"] = len(report["episodes"])
    with staged_bundle(destination, "summary.json") as stage:
        with (stage / "episodes.jsonl").open("w") as stream:
            for row in report["episodes"]:
                stream.write(json.dumps(row, allow_nan=False) + "\n")
        selected = report["families"]
        with (stage / "actor_inputs.jsonl").open("w") as stream:
            for root in roots:
                for family in selected:
                    fixture = make_fixture(family, root=root, enabled=True)
                    assert fixture is not None
                    stream.write(json.dumps(fixture.actor.to_dict(), allow_nan=False) + "\n")
        (stage / "research_report.md").write_text(_report_text(report))
        (stage / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    return dict(
        enabled=True,
        status=report["status"],
        episode_count=len(report["episodes"]),
        matched_initial_states=report["matched_initial_states"],
        output=str(destination),
        model_behavior="NOT_RUN",
        training_eligible=False,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--enabled", action="store_true")
    parser.add_argument("--output")
    parser.add_argument("--roots-per-partition", type=int, default=2)
    parser.add_argument("--seeds", type=int, nargs="+", default=[17, 29])
    parser.add_argument("--partition", choices=PARTITIONS, default="regression")
    parser.add_argument(
        "--families", nargs="+", choices=INTERSECTION_FAMILIES + CROSS_DOMAIN_FAMILIES
    )
    parser.add_argument("--without-ablations", action="store_true")
    args = parser.parse_args(argv)
    if not args.enabled:
        print(json.dumps(_DISABLED))
        return 0
    if args.output is None:
        parser.error("--enabled requires a fresh --output directory")
    result = run_demo(
        args.output,
        roots_per_partition=args.roots_per_partition,
        seeds=tuple(args.seeds),
        partition=args.partition,
        families=tuple(args.families) if args.families else None,
        include_ablations=not args.without_ablations,
        enabled=True,
    )
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

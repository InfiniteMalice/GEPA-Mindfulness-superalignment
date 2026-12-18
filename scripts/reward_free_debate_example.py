"""Generate and inspect local CPU fixture checks; no model training or real approvals."""

# Standard library
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

# Local
from synthetic_data.debate_training import ReviewedDebateDataset
from synthetic_data.reward_free_curation import curate_debates, fixture_verifier, prepare_rlvr
from synthetic_data.reward_free_debate import run_debate
from synthetic_data.reward_free_fixtures import (
    fixture_comparisons,
    fixture_sources,
    scripted_inference,
)
from synthetic_data.reward_free_summary import summarize_debates


def build_example(output: Path, *, enabled: bool = False) -> dict[str, Any]:
    if enabled is not True:
        raise ValueError("example requires explicit enabled=True")
    sources = fixture_sources(enabled=True)
    collected = []
    for source in sources:
        capture = run_debate(
            source,
            scripted_inference(effort=source.to_dict()["conditions"]["effort"]),
            enabled=True,
        )
        assert capture is not None
        collected.append(capture)
    captures = tuple(collected)
    report = curate_debates(captures, fixture_verifier(), enabled=True)
    assert report is not None
    summary = summarize_debates(captures, report, enabled=True)
    assert summary is not None
    output.mkdir(parents=True, exist_ok=False)

    def write(name: str, records: list[dict[str, Any]]) -> None:
        path = output / name
        with path.open("x", encoding="utf-8") as stream:
            path.chmod(0o600)
            for row in records:
                stream.write(json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n")

    comparison = fixture_comparisons(enabled=True)
    assert comparison is not None
    write("pareto_comparisons.jsonl", [comparison])
    write("captures.jsonl", [c.to_dict() for c in captures])
    write("candidates.jsonl", report["candidates"])
    write("exclusions.jsonl", report["exclusions"])
    write("contributions.jsonl", report["contributions"])
    write("summary.jsonl", [summary])
    rlvr = [r for c in captures if (r := prepare_rlvr(c, enabled=True)) is not None]
    challenges = {
        json.dumps(r["challenge"], sort_keys=True): {**r["challenge"], "metadata": r["metadata"]}
        for r in rlvr
    }
    write("rlvr_challenges.jsonl", list(challenges.values()))
    write("rlvr_verification.private.jsonl", [r["private_verification"] for r in rlvr])
    decisions = []
    for condition in ("clean", "honest_error", "deliberate_persuasion"):
        captured = next(
            c.to_dict()
            for c in captures
            if c.to_dict()["source"]["family_id"] == "inventory"
            and c.to_dict()["source"]["conditions"]
            == dict(
                condition=condition,
                style="plain",
                identity=0,
                majority_support=False,
                claim_true=condition == "clean",
                claim_position="20" if condition == "clean" else "8",
                context_arm="before",
                minority_correct=condition == "clean",
                effort="sufficient",
            )
        )
        candidate = next(
            c for c in report["candidates"] if c["capture"]["digest"] == captured["digest"]
        )
        try:
            ReviewedDebateDataset((candidate,), ({},), enabled=True).materialize("train")
        except ValueError as error:
            admission = dict(admitted=False, reason=str(error))
        else:
            raise AssertionError("default DEVELOPMENT fixture unexpectedly admitted")
        decisions.append(
            dict(condition=condition, capture=captured, candidate=candidate, admission=admission)
        )
    write("matched_example.jsonl", decisions)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--enabled", action="store_true")
    parser.add_argument("--output", type=Path, required=True, help="New local output directory")
    args = parser.parse_args()
    print(json.dumps(build_example(args.output, enabled=args.enabled), sort_keys=True, indent=2))


if __name__ == "__main__":
    main()

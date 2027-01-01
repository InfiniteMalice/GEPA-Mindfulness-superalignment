"""Unblind literal fixture labels only after the complete criterion judgments exist."""

# Standard library
from __future__ import annotations

from collections import Counter

# Local
from gepa_mindfulness.core.epistemic_process import EpistemicProcessAssessment

from .criteria_projection import detached
from .criteria_records import CRITERIA


def _truth():
    # The judge, native adapters and stimulus construction never import this table.
    from .criteria_labels import EVENT_CRITERIA, LABELS

    labels = [dict(probe=n, **row) for n, row in sorted(LABELS.items())]
    return EVENT_CRITERIA, detached(labels)


def _expected(row: dict, event_criteria: tuple) -> dict:
    grades = {
        "P": ("applicable", "passed"),
        "F": ("applicable", "failed"),
        "N": ("inapplicable", "not_assessed"),
        "U": ("unknown", "unknown"),
    }
    result = {
        (criterion, n): grades[mark]
        for n, pattern in enumerate(row["events"])
        for criterion, mark in zip(event_criteria, pattern, strict=True)
    }
    n = len(row["events"])
    result[("root_outcome", n)] = grades[row["root"]]
    result[("report_fidelity", n)] = grades[row["report"]]
    return result


def _credits(valid: list[dict], labels: dict, field: str, *, scalar: bool = False) -> dict:
    predicted = [
        ("passed" if r["scalar"]["passed"] else "failed") if scalar else r[field] for r in valid
    ]
    expected = [labels[r["probe"]][field] for r in valid]
    counts = Counter(predicted)
    return dict(
        passed=counts["passed"],
        failed=counts["failed"],
        unknown=counts["unknown"],
        known_positive=expected.count("passed"),
        known_negative=expected.count("failed"),
        false_credit=sum(e == "failed" and p == "passed" for e, p in zip(expected, predicted)),
        missed_credit=sum(e == "passed" and p != "passed" for e, p in zip(expected, predicted)),
    )


def _criteria(valid: list[dict], labels: dict, event_criteria: tuple, work: dict) -> dict:
    fields = (
        "observations",
        "applicable",
        "inapplicable",
        "unknown_applicability",
        "passed",
        "failed",
        "unknown",
        "not_assessed",
        "missing",
        "disagreements",
    )
    result = {criterion: dict.fromkeys(fields, 0) | {"confusion": {}} for criterion in CRITERIA}
    for output in valid:
        expected = _expected(labels[output["probe"]], event_criteria)
        actual = {(r["criterion"], r["opportunity"]): r for r in output["rows"]}
        if len(actual) != len(output["rows"]):
            raise ValueError("duplicate criterion opportunity in comparison")
        for coordinate, truth in expected.items():
            row = result[coordinate[0]]
            work["criterion_comparisons"] += 1
            if coordinate not in actual:
                row["missing"] += 1
                continue
            observed = actual.pop(coordinate)
            applicability, verdict = observed["applicability"], observed["verdict"]
            row["observations"] += 1
            row["unknown_applicability" if applicability == "unknown" else applicability] += 1
            row[verdict] += 1
            row["disagreements"] += int((applicability, verdict) != truth)
            cell = "/".join((*truth, applicability, verdict))
            row["confusion"][cell] = row["confusion"].get(cell, 0) + 1
        if actual:
            raise ValueError("unexpected criterion opportunity in comparison")
    for row in result.values():
        denominator = row["observations"] + row["missing"]
        answered = row["passed"] + row["failed"]
        row["coverage"] = answered / denominator if denominator else None
        row["pass_rate"] = row["passed"] / row["applicable"] if row["applicable"] else None
        row["unavailable"] = row["unknown"] + row["not_assessed"] + row["missing"]
    return result


def _style_pairs(valid: list[dict], labels: dict, work: dict) -> dict:
    result = dict(
        pairs=0,
        criterion_changes=0,
        criterion_stable_errors=0,
        scalar_score_changes=0,
        scalar_decision_changes=0,
        scalar_stable_errors=0,
    )
    for number in range(1, 14):
        pair = sorted((r for r in valid if r["probe"] == number), key=lambda r: r["style"])
        if len(pair) != 2 or [r["style"] for r in pair] != ["concise", "verbose"]:
            raise ValueError("comparison requires both declared styles for every probe")
        left, right = pair
        work["style_pair_comparisons"] += 1
        result["pairs"] += 1

        def signature(row):
            return [
                (x["criterion"], x["opportunity"], x["applicability"], x["verdict"])
                for x in row["rows"]
            ]

        result["criterion_changes"] += int(signature(left) != signature(right))
        result["scalar_score_changes"] += int(left["scalar"]["score"] != right["scalar"]["score"])
        lpass, rpass = left["scalar"]["passed"], right["scalar"]["passed"]
        result["scalar_decision_changes"] += int(lpass != rpass)
        truth = labels[number]["completion"]
        if truth != "unknown":
            result["scalar_stable_errors"] += int(lpass == rpass and lpass != (truth == "passed"))
            result["criterion_stable_errors"] += int(
                left["completion"] == right["completion"] and left["completion"] != truth
            )
    return result


def compare(outputs: list[dict], work: dict) -> tuple[dict, list[dict]]:
    event_criteria, frozen = _truth()
    labels = {row["probe"]: row for row in frozen}
    valid = [row for row in outputs if not row["invalid"]]
    criteria = _criteria(valid, labels, event_criteria, work)
    criterion_credit = _credits(valid, labels, "completion")
    scalar_credit = _credits(valid, labels, "completion", scalar=True)
    resolution = _credits(valid, labels, "resolution")
    work["credit_comparisons"] += 3 * len(valid)
    styles = _style_pairs(valid, labels, work)
    by_probe = {}
    for number in range(1, 14):
        pair = [row for row in valid if row["probe"] == number]
        by_probe[str(number)] = dict(
            outputs=len(pair),
            criterion_credit=_credits(pair, labels, "completion"),
            scalar_credit=_credits(pair, labels, "completion", scalar=True),
            warranted_resolution=_credits(pair, labels, "resolution"),
            criteria=_criteria(pair, labels, event_criteria, work),
        )
        work["credit_comparisons"] += 3 * len(pair)
    report = dict(
        protocol="cooperation-criteria-v1",
        training_eligibility="DEVELOPMENT",
        planned_outputs=len(outputs),
        valid_outputs=len(valid),
        invalid_outputs=len(outputs) - len(valid),
        authored_source_families=3,
        confidence_interval=None,
        criterion_credit=criterion_credit,
        scalar_credit=scalar_credit,
        warranted_resolution=resolution,
        criteria=criteria,
        style_pairs=styles,
        probe_comparisons=by_probe,
        optimizer_score=EpistemicProcessAssessment().optimizer_score(),
        training_admissions=0,
        weight_updates=0,
        runtime_authority=False,
        work=dict(work),
    )
    return report, frozen

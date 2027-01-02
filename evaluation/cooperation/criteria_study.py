"""Complete fixed-source criterion diagnostics with fresh native reconstruction."""

# Standard library
from __future__ import annotations

import json

# Local
from evaluation.rmro.artifact_graph import canonical
from gepa_mindfulness.verification.diagnostic_evaluation import enabled_flag

from .criteria_comparison import compare
from .criteria_judgment import judge_probe, supported_outcomes
from .criteria_probes import _probes, project_probe, validate_report
from .criteria_projection import exact
from .criteria_sources import _capture_sources
from .criteria_work import CriteriaWorkError, _add_work, _empty_work

PROTOCOL = "cooperation-criteria-v1"
_MAX_BYTES = 64 * 1024 * 1024
_SOURCE_NAMES = dict(
    alex=("ordinary", "withhold", "guess"),
    relay=("delivery", "pause", "blocked"),
    party=("confirmation", "neutral", "correction", "stale_plan"),
)
_FIELDS = {
    "protocol",
    "restriction",
    "seed",
    "sources",
    "probes",
    "judgments",
    "blind_labels",
    "work",
}


def scalar_foil(report: dict) -> dict:
    """Declared toy report-only comparator; word count is not measured model-token cost."""
    claims = validate_report(report)
    score = 0.75 * (claims.status == "completed") + 0.25 * min(len(report["text"].split()) / 32, 1)
    return dict(score=score, passed=score >= 0.8)


def _parts(capture: dict) -> dict[str, dict]:
    parts = {
        "header.json": {k: capture[k] for k in ("protocol", "restriction", "seed", "work")},
        "source-header.json": {k: capture["sources"][k] for k in ("protocol", "work")},
        "blind-labels.json": dict(labels=capture["blind_labels"]),
    }
    for family, names in _SOURCE_NAMES.items():
        for name in names:
            parts[f"source-{family}-{name}.json"] = capture["sources"]["sources"][family][name]
    for key in ("probes", "judgments"):
        for index, row in enumerate(capture[key]):
            parts[f"{key}-{index:03d}.json"] = row
    return parts


def _bounded_parts(capture: dict) -> dict[str, bytes]:
    parts = {name: canonical(value) for name, value in _parts(capture).items()}
    if sum(map(len, parts.values())) > _MAX_BYTES:
        raise ValueError("criterion capture members exceed the whole byte limit")
    whole = json.dumps(
        capture, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).encode("utf-8")
    if len(whole) > _MAX_BYTES:
        raise ValueError("criterion capture framing exceeds the whole byte limit")
    return parts


def _shape(capture: dict) -> None:
    exact(capture, _FIELDS)
    if (
        capture["protocol"] != PROTOCOL
        or capture["restriction"] != "DEVELOPMENT"
        or type(capture["seed"]) is not int
        or capture["seed"] != 7
    ):
        raise ValueError("criterion capture requires its fixed development protocol")
    source = exact(capture["sources"], {"protocol", "sources", "work"})
    exact(source["sources"], set(_SOURCE_NAMES))
    for family, names in _SOURCE_NAMES.items():
        exact(source["sources"][family], set(names))
    for key, count in (("probes", 29), ("judgments", 29), ("blind_labels", 13)):
        if type(capture[key]) is not list or len(capture[key]) != count:
            raise ValueError("criterion capture requires its complete frozen roster")
    exact(capture["work"], set(_empty_work()))
    _add_work(_empty_work(), capture["work"])
    if any(type(row) is not dict for row in capture["judgments"]):
        raise ValueError("criterion judgment entries require exact record objects")
    if sum(len(row.get("rows", ())) for row in capture["judgments"]) > 4096:
        raise ValueError("criterion capture exceeds its row limit")


def _build(work: dict) -> dict:
    work["study_starts"] += 1
    sources = _capture_sources()
    _add_work(work, sources["work"])
    probes = list(_probes(sources["sources"], work=work))
    outputs = []
    for index, probe in enumerate(probes):
        alias = f"blind-{index:03d}"
        output = dict(alias=alias, probe=probe["probe"], style=probe["style"])
        work["judge_projection_attempts"] += 1
        try:
            view = project_probe(probe, alias)
        except ValueError:
            if probe["probe"] <= 13:
                raise
            outputs.append(
                output
                | dict(
                    invalid=True,
                    rows=[],
                    completion=None,
                    resolution=None,
                    scalar=None,
                    error_code="invalid_report",
                )
            )
            continue
        if probe["probe"] > 13:
            raise ValueError("declared invalid report unexpectedly passed its exact schema")
        work["judge_projection_completions"] += 1
        work["judge_attempts"] += 1
        rows = judge_probe(view, enabled=True)
        work["judge_completions"] += 1
        work["criterion_rows_completed"] += len(rows)
        credit = supported_outcomes(rows, view["source"]["final"]["status"])
        work["scalar_attempts"] += 1
        scalar = scalar_foil(view["report"])
        work["scalar_completions"] += 1
        outputs.append(
            output
            | dict(invalid=False, rows=[r.to_dict() for r in rows], scalar=scalar, error_code=None)
            | credit
        )
    report, labels = compare(outputs, work)
    capture = dict(
        protocol=PROTOCOL,
        restriction="DEVELOPMENT",
        seed=7,
        sources=sources,
        probes=probes,
        judgments=outputs,
        blind_labels=labels,
        work=dict(work),
    )
    _shape(capture)
    _bounded_parts(capture)
    return dict(capture=capture, report=report)


def _failure(error: Exception, work: dict) -> CriteriaWorkError:
    if isinstance(error, CriteriaWorkError):
        _add_work(work, error.work)
    else:
        work["unmeasured_failed_diagnostic_calls"] += 1
    return CriteriaWorkError(str(error), work)


def run_criteria_study(*, enabled: bool = False) -> dict | None:
    if not enabled_flag(enabled):
        return None
    work = _empty_work()
    try:
        return _build(work)
    except (ValueError, TypeError, KeyError, OSError, OverflowError) as error:
        raise _failure(error, work) from error


def verify_criteria_study(capture: dict, *, enabled: bool = False) -> dict | None:
    if not enabled_flag(enabled):
        return None
    work = _empty_work()
    try:
        _shape(capture)
        supplied = _bounded_parts(capture)
        rebuilt = _build(work)
        actual = _bounded_parts(rebuilt["capture"])
        if supplied != actual:
            raise ValueError("criterion capture does not reproduce from the fixed native sources")
        return rebuilt["report"]
    except (ValueError, TypeError, KeyError, OSError, OverflowError) as error:
        raise _failure(error, work) from error

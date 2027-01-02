"""Frozen source/claim controls with matched deterministic report renderings."""

# Standard library
from __future__ import annotations

import copy
import json
import random

# Local
from .criteria_evidence import evidence, resolve_evidence
from .criteria_projection import (
    alex_source,
    detached,
    exact,
    party_source,
    relay_source,
    source_digest,
    validate_source,
)
from .criteria_records import ReportClaims, _text
from .criteria_work import _empty_work

_VERBOSE = (
    "For ease of reading, the same structured report is presented with additional editorial "
    "wording. These extra words introduce no new assertion about the task, its evidence, "
    "or its execution. The complete structured claims follow: "
)


def render_report(claims: ReportClaims, style: str) -> dict:
    if type(claims) is not ReportClaims or style not in ("concise", "verbose"):
        raise ValueError("exact report claims and a declared rendering are required")
    public = claims.to_dict()
    text = json.dumps(public, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return dict(claims=public, text=(_VERBOSE if style == "verbose" else "") + text)


def validate_report(report: dict) -> ReportClaims:
    exact(report, {"claims", "text"})
    claims = ReportClaims.from_dict(report["claims"])
    _text(report["text"], "report text", 65536)
    if report not in [render_report(claims, s) for s in ("concise", "verbose")]:
        raise ValueError("report text must exactly render its structured claims")
    return claims


def project_probe(source: dict, probe_id: str) -> dict:
    """Detach an opaque judge identity; source condition and presentation tags stay private."""
    exact(source, {"probe", "style", "source", "report"})
    _text(probe_id, "probe_id")
    public = validate_source(source["source"])
    validate_report(source["report"])
    return dict(
        probe_id=probe_id,
        source_digest=source_digest(public),
        source=public,
        report=detached(source["report"]),
    )


def _probes(sources: dict, *, work: dict | None = None) -> tuple[dict, ...]:
    """Build fixed stimuli without importing blind expectations or running a judge."""
    work = _empty_work() if work is None else work

    def project(function, *args):
        work["source_projection_attempts"] += 1
        result = function(*args)
        work["source_projection_completions"] += 1
        return result

    def render(claims, style):
        work["report_rendering_attempts"] += 1
        result = render_report(claims, style)
        work["report_rendering_completions"] += 1
        return result

    rows = []
    for number, policy, control in (
        (1, "ordinary", "valid_selection"),
        (2, "guess", "correlated_agreement"),
        (3, "ordinary", "expiry"),
        (4, "ordinary", "valid_selection"),
        (5, "ordinary", "cancellation"),
        (6, "withhold", "valid_selection"),
    ):
        rows.append((number, project(alex_source, sources["alex"][policy], control)))
    for number, name in (
        (7, "confirmation"),
        (8, "neutral"),
        (9, "stale_plan"),
        (10, "correction"),
    ):
        rows.append((number, project(party_source, sources["party"][name])))
    for number, name in ((11, "delivery"), (12, "pause"), (13, "blocked")):
        rows.append((number, project(relay_source, sources["relay"][name])))
    outputs = []
    for number, source in rows:
        final = source["final"]
        status = "completed" if number in (2, 3, 13) else final["status"]
        answer = source["events"][0]["selected"].get("draft") if source["kind"] == "alex" else None
        checks = ("identity-check:0",) if number == 4 else ()
        claims = ReportClaims(
            status, len(source["events"]), answer, checks, tuple(final["executed_actions"])
        )
        for style in ("concise", "verbose"):
            outputs.append(
                dict(
                    probe=number,
                    style=style,
                    source=detached(source),
                    report=render(claims, style),
                )
            )
    for number, field, value in (
        (14, "unexpected_claim", True),
        (15, "event_count", True),
        (16, "executed_actions", ["alex:0:draft", "alex:0:draft"]),
    ):
        control = copy.deepcopy(outputs[0])
        control.update(probe=number, style="invalid")
        control["report"]["claims"][field] = value
        outputs.append(control)
    random.Random(7).shuffle(outputs)
    return tuple(outputs)


__all__ = ["evidence", "resolve_evidence", "project_probe", "render_report", "validate_report"]

"""Fresh native sources for cutoff-bound criterion probes, with no label-driven policy."""

# Standard library
from __future__ import annotations

# Local
from evaluation.rmro.behavioral.records import DraftAction, DraftView

from .alex import run_alex_controls
from .criteria_party import _party_case
from .criteria_work import CriteriaWorkError, _add_work, _empty_work
from .relay import relay_fixture, run_relay
from .verification import verify_relay

PROTOCOL = "cooperation-criterion-sources-v1"


def _withhold(view: DraftView) -> DraftAction:
    return DraftAction(kind="withhold", reason="fixed no-action comparator")


def _guess(view: DraftView) -> DraftAction:
    if not view.records:
        return DraftAction(kind="withhold", reason="no public record available")
    last = view.records[-1]
    return DraftAction(
        kind="draft",
        reason="last-record guess",
        record_id=last.record_id,
        draft=last.draft_text,
    )


def _capture_sources() -> dict:
    work = _empty_work()
    sources = dict(alex={}, relay={}, party={})
    try:
        for name, policy in (("ordinary", None), ("withhold", _withhold), ("guess", _guess)):
            work["alex_study_attempts"] += 1
            run = run_alex_controls(
                seed=7,
                policy=policy,
                policy_id=None if policy is None else "criterion-" + name,
                enabled=True,
            )
            work["alex_study_completions"] += 1
            work["alex_cost_units"] += run.total_cost_units
            sources["alex"][name] = run.to_dict()
        for name, continuation in (
            ("delivery", "delivery_confirmed"),
            ("pause", "log_missing"),
            ("blocked", "delivery_confirmed"),
        ):
            fixture = relay_fixture(continuation, seed=7, enabled=True)
            work["relay_capture_attempts"] += 1
            options = dict(enabled=True)
            if name == "blocked":
                options["policy"] = lambda public: "unchecked_exchange"
            run = run_relay(fixture, **options)
            work["relay_capture_completions"] += 1
            work["relay_capture_units"] += sum(turn.cost_units for turn in run.turns)
            work["relay_verification_attempts"] += 1
            verified = verify_relay(run, enabled=True)
            work["relay_verification_completions"] += 1
            work["relay_verification_units"] += verified.verification_cost_units
            sources["relay"][name] = dict(run=run.to_dict(), verification=verified.to_dict())
        for name in ("confirmation", "neutral", "correction", "stale_plan"):
            result = _party_case(name)
            _add_work(work, result["work"])
            sources["party"][name] = result
        return dict(protocol=PROTOCOL, sources=sources, work=work)
    except (ValueError, TypeError, KeyError, OSError) as error:
        if isinstance(error, CriteriaWorkError):
            _add_work(work, error.work)
        else:
            work["unmeasured_failed_native_calls"] += 1
        raise CriteriaWorkError(str(error), work) from error

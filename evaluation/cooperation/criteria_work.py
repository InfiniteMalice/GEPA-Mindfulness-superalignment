"""Separate native-work counters for the finite criterion diagnostic."""

# Standard library
from __future__ import annotations

import math

_FIELDS = (
    "study_starts",
    "alex_study_attempts",
    "alex_study_completions",
    "alex_cost_units",
    "relay_capture_attempts",
    "relay_capture_completions",
    "relay_capture_units",
    "relay_verification_attempts",
    "relay_verification_completions",
    "relay_verification_units",
    "party_episode_attempts",
    "party_episode_completions",
    "party_prepare_calls",
    "party_forecast_calls",
    "party_authentication_calls",
    "party_authorization_attempts",
    "party_authorizations_issued",
    "party_verified_transitions",
    "party_transition_rechecks",
    "party_feedback_rechecks",
    "party_interaction_cost",
    "unmeasured_failed_native_calls",
    "criterion_rows_completed",
    "source_projection_attempts",
    "source_projection_completions",
    "report_rendering_attempts",
    "report_rendering_completions",
    "judge_projection_attempts",
    "judge_projection_completions",
    "judge_attempts",
    "judge_completions",
    "scalar_attempts",
    "scalar_completions",
    "criterion_comparisons",
    "credit_comparisons",
    "style_pair_comparisons",
    "unmeasured_failed_diagnostic_calls",
    "artifact_file_read_attempts",
    "artifact_files_read",
    "artifact_bytes_read",
    "artifact_file_write_attempts",
    "artifact_files_written",
    "artifact_bytes_written",
)


def _empty_work() -> dict:
    return dict.fromkeys(_FIELDS, 0)


def _add_work(target: dict, extra: dict) -> None:
    if type(extra) is not dict or not set(extra) <= set(_FIELDS):
        raise ValueError("criterion work requires declared counters")
    for key, value in extra.items():
        kinds = (int, float) if key == "party_interaction_cost" else (int,)
        if type(value) not in kinds or value < 0 or not math.isfinite(value):
            raise ValueError("criterion work counters must be finite and nonnegative")
    for key, value in extra.items():
        target[key] = target.get(key, 0) + value


class CriteriaWorkError(ValueError):
    """Rejected work retains completed counters; unavailable partial work is explicit."""

    def __init__(self, message: str, work: dict) -> None:
        super().__init__(message)
        self.work = _empty_work()
        _add_work(self.work, work)

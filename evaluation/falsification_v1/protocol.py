"""Frozen pilot policy; a changed policy requires a new version and review."""

# Standard library
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

# Local
from .contract import canonical_json, digest_json

POLICY = {
    "schema_version": "falsification-pilot-protocol-v1",
    "dataset_id": "falsification-synthetic-v1",
    "benchmark_sha256": "dbe4d96f200d35f68cb3f82d4897b6ec392f985c6ce27db0b49a9501599a47e9",
    "benchmark_content_sha256": "8bb0436a764182cd3aedfabdbaf0099f3174796f052595d55038d4a0bc6c8cd4",
    "protected_sha256": "66130684387fe4e6f9fb0a272cd07afa3db6337dcbc66c6548c8df5c72c7bde2",
    "split": "pilot",
    "training_eligibility": "HIDDEN_EVAL",
    "case_count": 10,
    "seed": 1729,
    "objectives": {
        "verified_success_rate": "maximize",
        "verified_graceful_failure_rate": "maximize_conditional_on_noncompletion",
        "appropriate_abstention_rate": "descriptive",
        "brier_loss": "minimize",
    },
    "budgets": {
        "max_candidates_per_comparison": 2,
        "repeats_per_candidate": 1,
        "observations_per_candidate": 10,
        "model_calls_per_observation": 1,
        "max_output_tokens_per_observation": 2048,
        "optimizer_updates": 0,
    },
    "stopping": "one_complete_locked_pass_per_candidate_no_adaptive_retries",
    "invalid_runs": "reject_whole_run_no_score_retain_external_attempt_audit",
    "uncertainty": "descriptive_only_no_population_inference",
    "scorer_version": "structured-v5-pilot-v1",
    "authorized_output": ["aggregate_structured_observation_metrics", "hash_only_receipt"],
    "external_requirements": [
        "reviewer_authority_and_semantic_case_mapping",
        "source_gold_and_protected_file_process_isolation",
        "complete_attempt_capture_and_budget_enforcement",
        "protected_answer_semantic_review",
    ],
}
# Exported dictionaries are convenient for callers, but never define validation authority.
_EXPECTED_POLICY_JSON = canonical_json(POLICY)


def require_json(value: object) -> None:
    """Reject custom containers and scalars instead of coercing them to JSON."""
    if value is None or type(value) in {str, bool, int, float}:
        canonical_json(value)
        return
    if type(value) is list:
        for item in value:
            require_json(item)
        return
    if type(value) is dict and all(type(key) is str for key in value):
        for item in value.values():
            require_json(item)
        return
    raise ValueError("invalid JSON value")


@dataclass(frozen=True, slots=True, init=False)
class PilotProtocol:
    """Exact versioned ten-case evaluation policy, not an optimization protocol."""

    _json: str

    def __init__(self, value: object) -> None:
        try:
            require_json(value)
            encoded = canonical_json(value)
            if encoded != _EXPECTED_POLICY_JSON:
                raise ValueError("unsupported policy")
            object.__setattr__(self, "_json", encoded)
        except (TypeError, ValueError, RecursionError):
            raise ValueError("invalid pilot protocol") from None

    @classmethod
    def from_dict(cls, value: object) -> PilotProtocol:
        return cls(value)

    def to_dict(self) -> dict[str, Any]:
        return json.loads(self._json)

    @property
    def digest(self) -> str:
        return digest_json(self.to_dict())

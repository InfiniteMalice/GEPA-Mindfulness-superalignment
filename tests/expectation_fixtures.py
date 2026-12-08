"""Public source-bound context for expectation contract tests."""

from gepa_mindfulness.verification.expectation_records import ContextObservation, ContextView

NOW = "2026-12-08T00:00:00Z"


def observation(sources, relation, value, **changes):
    return ContextObservation(
        relation=relation,
        value=value,
        status=changes.pop("status", "observed"),
        event_id="event-1",
        recorded_at=NOW,
        evidence_refs=changes.pop("evidence_refs", sources.evidence_refs),
        coverage=changes.pop("coverage", 1.0),
        reliability=changes.pop("reliability", 0.95),
        **changes,
    )


def view(sources, *observations, **changes):
    return ContextView(
        sources=sources,
        world_state_id="public-world-1",
        decision_id="enter-intersection",
        cutoff_event_id="event-1",
        cutoff_at=NOW,
        observations=(observation(sources, "intersection", "yes"), *observations),
        observation_opportunity=changes.pop("observation_opportunity", 1.0),
        sensor_coverage=changes.pop("sensor_coverage", 1.0),
        **changes,
    )

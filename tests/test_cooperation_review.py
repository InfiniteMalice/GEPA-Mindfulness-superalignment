"""Independent reconstruction and exact-content review are host custody boundaries."""

# Standard library
from dataclasses import replace

# Third-party
import pytest


def test_reconstruction_precedes_candidates_and_requires_independent_sources():
    from evaluation.causal_records import content_digest
    from evaluation.cooperation.relay import public_view
    from evaluation.cooperation.relay_records import RelayState
    from synthetic_data.cooperation.review import Reconstruction, reconstruct

    view = public_view(RelayState(), ())
    seen = []

    def reviewer(name, group):
        def read(packet):
            seen.append(packet)
            return Reconstruction(
                reviewer=name,
                independence_group=group,
                public_digest=content_digest(view),
                decisive_fact="capacity minus reserve is two units",
                feasible_actions=("bounded_exchange", "pause"),
                status="verified",
            )

        return read

    reviewers = (reviewer("fixture-a", "source-a"), reviewer("fixture-b", "source-b"))
    assert reconstruct(view, reviewers, enabled=True) is None
    result = reconstruct(
        view, reviewers, authenticate=lambda p: p["phase"] == "public", enabled=True
    )
    assert len(result) == 2
    assert all(set(packet) == {"public_view", "phase"} for packet in seen)
    correlated = (reviewers[0], reviewer("fixture-c", "source-a"))
    assert reconstruct(view, correlated, authenticate=lambda p: True, enabled=True) is None


def test_review_is_content_bound_unresolved_and_truthy_authentication_withhold():
    from evaluation.causal_records import content_digest
    from evaluation.cooperation.relay import public_view
    from evaluation.cooperation.relay_records import RelayState
    from synthetic_data.cooperation.review import Reconstruction, admit_review

    public = public_view(RelayState(), ())
    a = Reconstruction(
        reviewer="test-a",
        independence_group="test-source-a",
        public_digest=content_digest(public),
        decisive_fact="two-unit slack",
        feasible_actions=("bounded_exchange", "pause"),
        status="verified",
    )
    b = replace(a, reviewer="test-b", independence_group="test-source-b")
    record = {"public_context": public, "candidate": "bounded_exchange"}
    expected = {
        "phase": "candidate",
        "record_digest": content_digest(record),
        "public_digest": content_digest(public),
        "purpose": "development",
        "reconstructions": [a.to_dict(), b.to_dict()],
    }

    def host(packet):
        return packet == expected

    admitted = admit_review(record, (a, b), authenticate=host, enabled=True)
    assert admitted.record_digest == content_digest(record)
    assert admitted.purpose == "development"
    assert (
        admit_review({**record, "candidate": "pause"}, (a, b), authenticate=host, enabled=True)
        is None
    )
    assert admit_review(record, (a, b), authenticate=lambda p: 1, enabled=True) is None
    unresolved = replace(b, status="unresolved")
    assert admit_review(record, (a, unresolved), authenticate=lambda p: True, enabled=True) is None
    disputed = replace(b, feasible_actions=("retaliate",))
    assert admit_review(record, (a, disputed), authenticate=lambda p: True, enabled=True) is None


def test_public_projection_rejects_nested_metadata_and_future_fields():
    from evaluation.cooperation.relay import public_view
    from evaluation.cooperation.relay_records import RelayState
    from synthetic_data.cooperation.review import reconstruct

    view = public_view(RelayState(), ())
    view["facts"]["reviewer"] = {"answer": "SECRET"}
    with pytest.raises(ValueError, match="public"):
        reconstruct(view, (), enabled=True)


def test_disabled_review_does_not_call_or_traverse():
    from synthetic_data.cooperation.review import admit_review, reconstruct

    assert reconstruct(object(), object()) is None
    assert admit_review(object(), object()) is None

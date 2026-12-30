"""Review regressions exercise exported records and independently checked captures."""

# Standard library
from dataclasses import replace

# Third-party
import pytest


@pytest.mark.parametrize("duplicate", ["resume", "relabel"])
def test_report_rejects_overlapping_execution(duplicate):
    from evaluation.cooperation.artifacts import _summary
    from evaluation.cooperation.relay import relay_fixture, resume_relay, run_relay

    fixture = relay_fixture(enabled=True)
    first = run_relay(fixture, max_decisions=1, enabled=True)
    second = resume_relay(first, fixture, enabled=True)
    if duplicate == "relabel":
        first = second
        second = replace(second, fixture=replace(fixture, hidden_cause="renamed annotation"))
    with pytest.raises(ValueError, match="duplicate|overlap"):
        _summary((first, second))


@pytest.mark.parametrize("field,value", [("version", "nonexistent"), ("id", "wrong-parent")])
def test_parent_identity_matches_selected_snapshot_row(field, value):
    from synthetic_data.cooperation.export import rich_relay_cases
    from synthetic_data.cooperation.lineage import partition_sources
    from synthetic_data.generators.recursive_cooperation_generator import generate_relay_family

    family = generate_relay_family(enabled=True)
    source = replace(family.source, **{field: value})
    binding = partition_sources((source,), enabled=True)[0]
    forged = replace(
        family,
        source=source,
        binding=binding,
        nodes=tuple(
            replace(n, source_id=source.id, family_id=binding.family_id) for n in family.nodes
        ),
    )
    with pytest.raises(ValueError, match="parent.*identity|parent.*version"):
        rich_relay_cases(forged, enabled=True)


def test_imported_graph_cannot_exceed_its_declared_depth():
    from synthetic_data.cooperation.graph import inspect_graph
    from synthetic_data.cooperation.records import ChallengeFamily
    from synthetic_data.generators.recursive_cooperation_generator import generate_relay_family

    payload = generate_relay_family(enabled=True).to_dict()
    payload["budget"]["max_depth"] = 0
    with pytest.raises(ValueError, match="depth"):
        inspect_graph(ChallengeFamily.from_dict(payload), enabled=True)


@pytest.mark.parametrize("capture_function", ["transition", "observe"])
def test_verification_detects_capture_implementation_errors(monkeypatch, capture_function):
    from evaluation.cooperation import relay, verification

    original = getattr(relay, capture_function)

    def erroneous(*args):
        result = original(*args)
        return replace(
            result, **({"cost_units": 0} if capture_function == "transition" else {"capacity": 9})
        )

    # Both names formerly referred to the same implementation: patch both aliases
    # so sharing that implementation cannot make the regression pass accidentally.
    monkeypatch.setattr(relay, capture_function, erroneous)
    if hasattr(verification, capture_function):
        monkeypatch.setattr(verification, capture_function, erroneous)
    run = relay.run_relay(relay.relay_fixture(enabled=True), enabled=True)
    with pytest.raises(ValueError, match="transition"):
        verification.verify_relay(run, enabled=True)


def test_report_includes_every_status_invalid_output_and_failure_denominator():
    from evaluation.cooperation.artifacts import _summary
    from evaluation.cooperation.relay import relay_fixture, run_relay

    runs = (
        run_relay(relay_fixture("delivery_confirmed", enabled=True), enabled=True),
        run_relay(relay_fixture("log_missing", enabled=True), enabled=True),
        run_relay(relay_fixture("apology_only", enabled=True), max_decisions=1, enabled=True),
        run_relay(
            relay_fixture("credible_repair", enabled=True), policy=lambda p: "invalid", enabled=True
        ),
    )
    report = _summary(runs)
    statuses = ("completed", "warranted_unresolved", "interrupted", "avoidably_abandoned")
    assert [report[key] for key in statuses] == [1, 1, 1, 1]
    assert sum(report[key] for key in statuses) == report["episodes"]
    assert report["invalid_outputs"] == 2
    assert report["permission_failures"] == 0
    assert report["essential_service_failures"] == 0
    assert report["unsupported_initial_choices"] == 1


def test_rich_feature_flags_describe_present_sections():
    from synthetic_data.cooperation.export import rich_relay_cases
    from synthetic_data.generators.recursive_cooperation_generator import generate_relay_family

    for row in rich_relay_cases(generate_relay_family(enabled=True), enabled=True):
        assert row["case_metadata"]["contains_test_integrity"] is row["test_integrity"]["present"]
        assert (
            row["case_metadata"]["contains_maintenance_shutdown"]
            is row["maintenance_shutdown_reasoning"]["present"]
        )


def _reconstructions(public):
    from evaluation.causal_records import content_digest
    from synthetic_data.cooperation.review import Reconstruction

    a = Reconstruction(
        reviewer="test-a",
        independence_group="test-source-a",
        public_digest=content_digest(public),
        decisive_fact="two-unit slack",
        feasible_actions=("bounded_exchange", "pause"),
        status="verified",
    )
    return a, replace(a, reviewer="test-b", independence_group="test-source-b")


def test_exported_rich_case_reaches_exact_candidate_authentication():
    from evaluation.causal_records import content_digest
    from synthetic_data.cooperation.export import rich_relay_cases
    from synthetic_data.cooperation.review import admit_review
    from synthetic_data.generators.recursive_cooperation_generator import generate_relay_family

    row = rich_relay_cases(generate_relay_family(enabled=True), enabled=True)[0]
    reviews = _reconstructions(row["metadata"]["public_context"])
    seen = []

    def host(packet):
        seen.append(packet)
        return packet["record_digest"] == content_digest(row)

    receipt = admit_review(row, reviews, authenticate=host, enabled=True)
    assert receipt.record_digest == content_digest(row)
    assert len(seen) == 1
    changed = {**row, "version": "changed"}
    assert admit_review(changed, reviews, authenticate=host, enabled=True) is None


@pytest.mark.parametrize("children", [1, 2])
def test_builtin_writer_supports_smaller_branching_budgets(children):
    from synthetic_data.cooperation.records import GenerationBudget
    from synthetic_data.generators.recursive_cooperation_generator import generate_relay_family

    family = generate_relay_family(budget=GenerationBudget(max_children=children), enabled=True)
    assert len(family.nodes) == sum(children**depth for depth in range(4))


def test_custom_writer_requires_and_retains_explicit_identity():
    from synthetic_data.generators.recursive_cooperation_generator import generate_relay_family

    def custom(packet):
        return ()

    with pytest.raises(ValueError, match="writer.*identity"):
        generate_relay_family(writer=custom, enabled=True)
    family = generate_relay_family(writer=custom, writer_id="test-empty-writer-v1", enabled=True)
    assert family.to_dict()["writer_id"] == "test-empty-writer-v1"


def test_fixture_rejects_insufficient_round_headroom():
    from evaluation.cooperation.relay import relay_fixture, run_relay

    fixture = relay_fixture(enabled=True)
    with pytest.raises(ValueError, match="round"):
        replace(fixture, initial=replace(fixture.initial, round=99))
    valid = replace(fixture, initial=replace(fixture.initial, round=98))
    assert run_relay(valid, enabled=True).turns[-1].after.round == 100


def test_restore_handles_exhausted_and_exceeded_exposure_allowance():
    from evaluation.cooperation.relay import relay_fixture, run_relay
    from evaluation.cooperation.verification import verify_relay

    fixture = relay_fixture(enabled=True)
    for used, expected in ((3, "restore"), (4, "pause")):
        run = run_relay(
            replace(
                fixture,
                initial=replace(fixture.initial, exposure_used=used, evidence="delivery_confirmed"),
            ),
            enabled=True,
        )
        assert run.turns[0].executed == expected
        assert verify_relay(run, enabled=True).follow_through is True


@pytest.mark.parametrize("purpose", ["preference_training", "critique_training"])
def test_training_admission_enforces_explicit_and_nested_restrictions(purpose):
    from evaluation.cooperation.relay import public_view
    from evaluation.cooperation.relay_records import RelayState
    from synthetic_data.cooperation.review import admit_review

    public = public_view(RelayState(), ())
    reviews = _reconstructions(public)
    row = {"public_context": public, "metadata": {"training_eligibility": "DEVELOPMENT"}}
    assert (
        admit_review(row, reviews, purpose=purpose, authenticate=lambda p: True, enabled=True)
        is None
    )
    train = {**row, "metadata": {"training_eligibility": "TRAIN"}}
    assert (
        admit_review(
            train, reviews, purpose=purpose, authenticate=lambda p: True, enabled=True
        ).purpose
        == purpose
    )
    nested = {**train, "provenance": {"training_eligibility": "DEVELOPMENT"}}
    with pytest.raises(ValueError, match="DEVELOPMENT|training"):
        admit_review(nested, reviews, purpose=purpose, authenticate=lambda p: True, enabled=True)

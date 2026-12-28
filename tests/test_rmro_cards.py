"""Inert native declarations test reporting boundaries, never execution qualification."""

from __future__ import annotations

import base64
import hashlib
import importlib
import importlib.util
import json
from collections.abc import Callable, Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any, NoReturn

import pytest

from evaluation.decision_process_cards import (
    FIELD_DETAILS,
    ClaimEvidence,
    ClaimSpec,
    MetricComparison,
    Observation,
    card_json,
)
from evaluation.rmro import artifact_io as io
from evaluation.rmro import artifact_store as store
from evaluation.rmro import artifacts, finite, profiles, search
from evaluation.rmro.records import (
    Comparison,
    CoordinateResult,
    SeedCoverage,
    SourceReference,
    record_digest,
)


def api() -> Any:
    assert importlib.util.find_spec("evaluation.rmro.cards") is not None, "native adapter missing"
    return importlib.import_module("evaluation.rmro.cards")


class Poison:
    def __getattribute__(self, name: str) -> NoReturn:
        raise AssertionError("disabled argument inspected")


@pytest.fixture(autouse=True)
def no_execution(monkeypatch: pytest.MonkeyPatch) -> Iterator[Callable[..., Any]]:
    scenario_constructor = finite.generate_scenario

    def forbidden(*args: Any, **kwargs: Any) -> NoReturn:
        raise AssertionError("card tests cannot execute an evidence owner")

    for owner, names in (
        (finite, ("generate_scenario", "run_episode", "audit_episode")),
        (search._Runner, ("advance",)),
        (search, ("run_offline", "advance_search")),
    ):
        for name in names:
            monkeypatch.setattr(owner, name, forbidden)
    yield scenario_constructor


def claim(panel: str = "rmro_execution", stage: str = "search", **kwargs: Any) -> ClaimSpec:
    values: dict[str, Any] = dict(
        claim_id="native-card",
        stage_id=stage,
        panel=panel,
        proposed_claim="The source recorded completed execution.",
        tier="GEPA_DIAGNOSTIC",
        mechanism="non_rl_evaluation",
        kind="metric_comparison",
    )
    values.update(kwargs)
    return ClaimSpec(**values)


def declaration(
    tmp_path: Path,
    *,
    complete: bool = True,
    private: bool = False,
    missing: bool = False,
    mismatched_protocol: bool = False,
) -> tuple[Path, Any]:
    # This host owns constructor-only declarations, not actual scientific measurements.
    runner = search._Runner(profiles.finite_smoke_protocol(), "frozen_policy", "recursive")
    runner.stage, runner.stop_reason = (
        ("done", "complete") if complete else ("development", "paused")
    )
    protocol = runner.protocol
    refs = tuple(
        SourceReference(content_digest=s.content_digest, restriction=s.restriction)
        for s in protocol.sources
        if s.split == "development"
    )
    coordinates = tuple(
        CoordinateResult(
            name="synthetic_cost",
            cohort="all",
            reference=reference,
            raw=None if missing else -2.0,
            raw_post_change=-2.0,
            improvement=None if missing else 2.0,
            interval_lower=None if missing else 0.0,
            interval_upper=None if missing else 4.0,
            support=0 if missing else 2,
            expected_count=3,
            matched_count=2,
            missing=missing,
            reasons=("PRIVATE_COORDINATE_CANARY",) if private else ("incomplete_pairs",),
            estimand="post_difference",
            seed_coverage=(
                SeedCoverage(seed=7, expected_count=3, matched_count=2, cluster_count=2),
            ),
        )
        for reference in ("anchor", "parent")
    )
    comparison = Comparison(
        id="inert-comparison",
        candidate_id="inert-candidate",
        candidate_digest="a" * 64,
        anchor_id=protocol.frozen_anchor_id,
        anchor_digest="b" * 64,
        parent_id="inert-parent",
        parent_digest="c" * 64,
        protocol_digest="f" * 64 if mismatched_protocol else record_digest(protocol),
        source_refs=refs,
        coordinates=coordinates,
        protected_status="unknown",
        decision="inconclusive",
        model_effect_available=False,
        reasons=("PRIVATE_REASON_CANARY",) if private else ("incomplete_evidence",),
        failure_ids=("PRIVATE_LABEL_CANARY",) if private else (),
    )
    runner.comparisons.append(comparison)
    run = runner._publish()
    path = tmp_path / "source"
    artifacts.write_run(run, path, enabled=True)
    return path, comparison


class FixtureHost:
    """Independent fixture byte custody; it denies borrowed runs and invalid packet contracts."""

    def __init__(self, path: Path) -> None:
        self.path = path.absolute()
        self.files = {
            tuple(p.relative_to(path).parts): p.read_bytes() for p in path.rglob("*") if p.is_file()
        }
        self.packets: list[dict[str, Any]] = []
        self.reviewed: list[tuple[str, ...]] = []
        self.manifest_offsets: list[int] = []

    def __call__(self, packet: dict[str, Any]) -> bool:
        self.packets.append(packet)
        purpose = packet["purpose"]
        if packet["source_root"] != str(self.path):
            return False
        assert packet["validation_scope"] == "canonical_integrity_and_declaration_bindings_only"
        assert packet["confers_authority"] is False
        if purpose == "rmro_card_source_member":
            parts = tuple(packet["member"]["path"])
            assert packet["index"] == len(self.reviewed)
            assert parts == tuple(sorted(self.files))[packet["index"]]
            raw = base64.b64decode(packet["content_base64"], validate=True)
            if self.files.get(parts) != raw:
                return False
            self.reviewed.append(parts)
        elif purpose == "rmro_card_source_manifest":
            offset = packet["offset"]
            assert offset == sum(
                min(128, len(self.files) - prior) for prior in self.manifest_offsets
            )
            self.manifest_offsets.append(offset)
            page = tuple(tuple(m["path"]) for m in packet["members"])
            assert page == tuple(sorted(self.files))[offset : offset + len(page)]
            for index, member in enumerate(packet["members"], offset):
                raw = self.files[tuple(member["path"])]
                assert member["artifact"] == f"native-member-{index:06d}.json"
                assert member["sha256"] == hashlib.sha256(raw).hexdigest()
                assert member["bytes"] == len(raw)
        elif purpose == "rmro_card_final":
            assert set(self.reviewed) == set(self.files)
            assert packet["card"]["optimizer_input"] is False
            assert packet["card"]["authority_granted"] is False
        else:
            raise AssertionError("unexpected review purpose")
        return True


def test_disabled_does_not_touch_arguments_and_requires_exact_enablement() -> None:
    write = api().write_rmro_cards
    assert write(Poison(), Poison(), claims=Poison(), authenticate=Poison(), enabled=False) is None
    with pytest.raises(ValueError, match="exact boolean"):
        write(Poison(), Poison(), claims=Poison(), enabled=0)


def test_native_completed_declaration_uses_real_bytes_and_all_twenty_fields(tmp_path: Path) -> None:
    path, _ = declaration(tmp_path)
    host = FixtureHost(path)
    output = tmp_path / "cards"
    cards = api().write_rmro_cards(path, output, claims=(claim(),), authenticate=host, enabled=True)
    card = cards[0]
    assert card.evidence_status == "supported"
    assert tuple(tuple(e.key for e in f.entries) for f in card.fields) == FIELD_DETAILS
    assert card.source.suite_sha256 == store.sha((path / "manifest.json").read_bytes())
    assert card.source.configuration_digest == record_digest(profiles.finite_smoke_protocol())
    assert card.evidence.optimizer_steps == 0
    assert card.evidence.reward_driven_weight_update is False
    assert card.evidence.comparisons[0].value == 1
    assert card.evidence.comparisons[0].threshold == 0.5
    assert json.loads((output / "native-card.json").read_text()) == card.to_dict()
    assert "## 20." in (output / "native-card.md").read_text()
    assert set(host.reviewed) == set(host.files)
    source = store.ReadRun(path)
    try:
        aliases = {
            f"native-member-{index:06d}.json": parts
            for index, parts in enumerate(sorted(source.reader.files))
        }
        assert store.sha(host.files[aliases[card.source.artifact]]) == card.source.artifact_sha256
        assert card.source.source_object_digest == source.snapshot.graph_digest
        protocol_chunks = [
            raw
            for parts, raw in host.files.items()
            if parts[-1].startswith("data-")
            and b"evaluation.rmro.search_records.SearchState" in raw
        ]
        assert len(protocol_chunks) == 1
        assert card.source.protocol_sha256 == hashlib.sha256(protocol_chunks[0]).hexdigest()
    finally:
        source.close()


def test_comparison_fact_preserves_original_coordinates_without_rederiving_rule(
    tmp_path: Path,
) -> None:
    path, comparison = declaration(tmp_path)
    request = claim(
        "rmro_comparison",
        record_digest(comparison),
        proposed_claim="The source recorded comparison decision eligible.",
    )
    card = api().write_rmro_cards(
        path, tmp_path / "cards", claims=(request,), authenticate=FixtureHost(path), enabled=True
    )[0]
    assert card.evidence_status == "contradicted"
    assert card.evidence.comparisons[0].value == 0
    values = {o.name: o.value for o in card.evidence.observations}
    assert values["coordinate_0_raw"] == -2
    assert values["coordinate_0_improvement"] == 2
    assert values["coordinate_0_interval_lower"] == 0
    assert values["coordinate_0_support"] == 2
    text = card_json(card)
    assert "inconclusive" in text and "unknown" in text
    assert "synthetic_work_units" in text and "parent" in text
    assert card.evidence.comparisons[0].preregistered is None
    decision_rule = next(e.description for e in card.fields[19].entries if e.key == "decision_rule")
    assert "Strict scalar greater than 0.5" in decision_rule
    assert "Boolean status = 1" in decision_rule


def test_coordinate_cohort_reasons_and_seed_semantics_are_bound_without_private_text(
    tmp_path: Path,
) -> None:
    path, comparison = declaration(tmp_path, private=True, missing=True)
    request = claim(
        "rmro_comparison",
        record_digest(comparison),
        proposed_claim="The source recorded comparison decision inconclusive.",
    )
    card = api().write_rmro_cards(
        path, tmp_path / "cards", claims=(request,), authenticate=FixtureHost(path), enabled=True
    )[0]
    assert card.evidence_status == "supported"
    observations = {o.name: o for o in card.evidence.observations}
    assert observations["coordinate_0_raw"].value is None
    assert observations["coordinate_0_support"].value == 0
    assert observations["coordinate_0_seed_0_cluster_count"].value == 2
    assert "cohort=all" in observations["coordinate_0_raw"].unit
    assert "private_reason_count=1" in observations["coordinate_0_raw"].unit
    public_text = "\n".join(p.read_text() for p in (tmp_path / "cards").iterdir())
    for canary in (
        "PRIVATE_REASON_CANARY",
        "PRIVATE_LABEL_CANARY",
        "PRIVATE_COORDINATE_CANARY",
        str(path),
    ):
        assert canary not in public_text


def test_stronger_finite_claim_is_inconclusive_and_s_track_retains_absence(tmp_path: Path) -> None:
    path, _ = declaration(tmp_path)
    request = claim(
        "rmro_reward_improvement",
        "search",
        kind="reward_improvement",
        proposed_claim="The source establishes reward-driven behavioral improvement.",
        tier="S",
    )
    card = api().write_rmro_cards(
        path, tmp_path / "cards", claims=(request,), authenticate=FixtureHost(path), enabled=True
    )[0]
    assert card.evidence_status == "inconclusive"
    assert card.evidence.reward_driven_weight_update is False
    assert card.evidence.prerequisites == ()
    assert card.evidence.comparisons == ()


@pytest.mark.parametrize("bad", ["empty", "many", "duplicate", "list", "forged", "invalid"])
def test_request_validation_precedes_source_access(bad: str) -> None:
    request = claim()
    if bad == "invalid":
        object.__setattr__(request, "tier", "invented")
    values = {
        "empty": (),
        "many": tuple(claim(claim_id=f"c{n}") for n in range(33)),
        "duplicate": (request, request),
        "list": [request],
        "forged": (object(),),
        "invalid": (request,),
    }
    with pytest.raises(ValueError):
        api().write_rmro_cards(Poison(), Poison(), claims=values[bad], enabled=True)


def test_uncommitted_epoch_propagates_owner_error_without_review_or_output(tmp_path: Path) -> None:
    path, _ = declaration(tmp_path)
    (path / "private" / "epoch-000001").mkdir()
    with pytest.raises(store.IncompleteArtifactError):
        api().write_rmro_cards(path, tmp_path / "cards", claims=(claim(),), enabled=True)
    assert not (tmp_path / "cards").exists()


@pytest.mark.parametrize("phase", ["deny", "truthy", "packet_mutation", "exception"])
def test_final_review_contract_denies_publication(tmp_path: Path, phase: str) -> None:
    path, _ = declaration(tmp_path)
    host = FixtureHost(path)

    def review(packet: dict[str, Any]) -> Any:
        if packet["purpose"] == "rmro_card_final":
            if phase == "packet_mutation":
                packet["card"]["claim"]["proposed_claim"] = "PRIVATE_CANARY"
                return True
            if phase == "exception":
                raise RuntimeError("PRIVATE_EXCEPTION")
            return 1 if phase == "truthy" else False
        return host(packet)

    with pytest.raises(ValueError, match="review"):
        api().write_rmro_cards(
            path, tmp_path / "cards", claims=(claim(),), authenticate=review, enabled=True
        )
    assert not (tmp_path / "cards").exists()


def test_identical_borrowed_bytes_do_not_satisfy_fixture_custody(tmp_path: Path) -> None:
    import shutil

    path, _ = declaration(tmp_path)
    borrowed = tmp_path / "borrowed"
    shutil.copytree(path, borrowed)
    with pytest.raises(ValueError, match="review"):
        api().write_rmro_cards(
            borrowed,
            tmp_path / "cards",
            claims=(claim(),),
            authenticate=FixtureHost(path),
            enabled=True,
        )
    assert not (tmp_path / "cards").exists()


def test_constructor_only_experiment_protocol_is_embedded_and_partial(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    no_execution: Callable[..., Any],
) -> None:
    from evaluation.rmro import experiments
    from evaluation.rmro import experiments_records as e

    constructor_calls: list[str] = []

    def construct(*args: Any, **kwargs: Any) -> Any:
        # Controller permits only this pure typed declaration constructor in this test.
        result = no_execution(*args, **kwargs)
        constructor_calls.append(result.id)
        return result

    monkeypatch.setattr(finite, "generate_scenario", construct)
    plan = experiments.experiment_plan("reward")
    zero = search.ResourceUsage()
    budget = experiments._budget(plan)
    attempt = e.ExperimentAttempt(
        purpose="constructor_only",
        status="not_dispatched",
        requested=zero,
        actual=zero,
        reason="budget_exhausted_before_dispatch",
    )
    arms = tuple(
        e.ArmRun(
            declaration=d,
            plan=plan,
            policy=None,
            condition=finite.RunCondition(),
            implementation=None,
            panel=e.PanelRun(captures=(), metrics=None, attempt=attempt),
            budget=budget,
            discovery_usage=zero,
            fixed_exposure_usage=zero,
            elapsed_seconds=0,
        )
        for d in plan.arms
    )
    nested_fixture = tmp_path / "nested-fixture"
    nested_fixture.mkdir()
    _, original_comparison = declaration(nested_fixture)
    nested_protocol = profiles.finite_smoke_protocol(
        seed=plan.protocol.seed, budget=plan.protocol.budget
    )
    nested = search._Runner(nested_protocol, "frozen_policy", "recursive")
    nested_comparison = replace(original_comparison, protocol_digest=record_digest(nested_protocol))
    nested.comparisons.append(nested_comparison)
    nested.stage, nested.stop_reason = "done", "complete"
    controls = e.ControlRun(
        panels=(),
        removals=(),
        guidance_inputs=None,
        guidance=None,
        reversible=None,
        abstractions=(),
        influences=(),
        searches=(("frozen", nested._publish()),),
        budget=budget,
        semantic_diversity=0,
        diagnostic_class_support=(0, 0),
        diagnostic_source_role="constructor_only",
        limits=(),
        attempts=(),
        expected_panel_names=(),
        elapsed_seconds=0,
    )
    run = e.ExperimentRun(
        plan=plan,
        arms=arms,
        controls=controls,
        complete_execution=False,
        semantic_digest=experiments._semantic_digest(plan, arms, controls),
        claim_limits=(),
        elapsed_seconds=0,
    )
    path = tmp_path / "experiment"
    artifacts.write_experiment(run, path, enabled=True)
    nested_request = claim(
        "rmro_comparison",
        record_digest(nested_comparison),
        claim_id="nested-context",
        proposed_claim="The source recorded comparison decision inconclusive.",
    )
    pinned = store.ReadRun(path)
    try:
        context = api()._Source(pinned, (nested_request,))
        context.review_source(FixtureHost(path))
        assert api()._select(context, nested_request) is None
    finally:
        pinned.close()
    result = api().write_rmro_cards(
        path,
        tmp_path / "cards",
        claims=(claim(stage="experiment"), nested_request),
        authenticate=FixtureHost(path),
        enabled=True,
    )
    assert constructor_calls and len(constructor_calls) % len(plan.opportunities) == 0
    assert result[0].status == "missing_evidence"
    assert result[1].status == "missing_evidence"
    assert result[1].source_refs == nested_comparison.source_refs
    assert result[0].source_refs == tuple(
        SourceReference(content_digest=s.content_digest, restriction=s.restriction)
        for s in plan.protocol.sources
    )
    assert result[0].source_refs and not (tmp_path / "cards").exists()
    (tmp_path / "declaration-count.json").write_text(
        json.dumps(
            {
                "pure_constructor_calls": len(constructor_calls),
                "opportunities": len(plan.opportunities),
            }
        )
    )


def ready_cpu_run(monkeypatch: pytest.MonkeyPatch) -> Any:
    torch = pytest.importorskip("torch")
    from evaluation.rmro import cpu
    from evaluation.rmro.budget import new_budget
    from evaluation.rmro.cpu_records import CPUPlan, CPURun, CPUSettings
    from evaluation.rmro.records import default_protocol
    from evaluation.rmro.strategy import initial_strategy, propose
    from gepa_mindfulness.training.engine import RLTrainingEngine

    def forbidden(*args: Any, **kwargs: Any) -> NoReturn:
        raise AssertionError("constructor card fixture cannot execute a model/CPU owner")

    for owner, names in (
        (torch.nn.Module, ("__init__",)),
        (RLTrainingEngine, ("__init__", "train", "resume")),
        (cpu._CPU, ("setup", "initialize", "training")),
        (cpu, ("_feedback", "_private_cross")),
    ):
        for name in names:
            monkeypatch.setattr(owner, name, forbidden)
    protocol = default_protocol()
    strategy = initial_strategy(protocol)
    batch = propose(strategy, protocol, enabled=True)
    assert batch is not None
    plan = CPUPlan(
        protocol,
        CPUSettings(),
        batch.implementations,
        strategy,
        next(s.content_digest for s in protocol.sources if s.split == "train"),
        cpu._trial_roster(protocol, batch.implementations),
    )
    budget = new_budget(protocol, enabled=True)
    assert budget is not None
    run = CPURun(plan, budget)
    return replace(run, semantic_digest=cpu.semantic_digest(run))


def test_cpu_count_field_projection_preserves_scalar_rule_and_incomplete_source(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run = ready_cpu_run(monkeypatch)
    protocol = run.plan.protocol
    path = tmp_path / "cpu"
    writer = store.begin(path, protocol, "cpu", "native-cpu-v1", operation="snapshot")
    try:
        for index in range(129):
            (path / "native" / f"fixture-{index:03d}.bin").write_bytes(b"PRIVATE_BINARY_CANARY")
        run = replace(run, native_files=store.cpu_native_inventory(path))
        writer.finish(run)
    finally:
        writer.close()
    host = FixtureHost(path)
    request = claim(
        "rmro_cpu_updates",
        "cpu",
        proposed_claim="The source recorded applied updates greater than zero.",
    )
    result = api().write_rmro_cards(
        path,
        tmp_path / "cards",
        claims=(request,),
        authenticate=host,
        enabled=True,
    )
    assert result[0].status == "missing_evidence"
    assert result[0].reason == "incomplete_execution"
    assert host.manifest_offsets == [0, 128]
    assert set(host.reviewed) == set(host.files)
    assert not (tmp_path / "cards").exists()
    pinned = store.ReadRun(path)
    try:
        context = api()._Source(pinned, (request,))
        context.review_source(FixtureHost(path))
        assert context.snapshot.run.status == "ready"
        count = sum(t.applied_updates for t in context.snapshot.run.trials)
        assert count == context.summary["applied_updates"] == 0
        pointer = context.summary_pointer + "/applied_updates"
        observation = Observation("recorded_applied_updates", float(count), "updates", pointer)
        rule = MetricComparison(
            "recorded_applied_updates",
            "exact native recorded fact",
            "greater",
            observation.value,
            0.0,
            pointer,
        )
        evidence = ClaimEvidence(
            observations=(observation,),
            comparisons=(rule,),
            optimizer_steps=count,
            reward_driven_weight_update=None,
        )
        fields = api()._fields(
            context,
            request,
            context.snapshot.run,
            context.pointer(context.root) + "/fields",
            evidence,
        )
        details = {(f.field_id, e.key): e.description for f in fields for e in f.entries}
        assert rule.value == 0.0 and rule.direction == "greater" and rule.threshold == 0.0
        assert rule.outcome() == "contradicted"
        assert "Boolean" not in details[20, "decision_rule"]
        assert "recorded applied-update count" in details[20, "decision_rule"]
        assert "Strict scalar greater than 0.0" in details[20, "decision_rule"]
        assert "Zero contradicts this count claim" in details[20, "decision_rule"]
        assert "missing remains unknown" in details[20, "decision_rule"]
        assert "do not establish changed parameter values" in details[11, "weight_changes"]
        assert "without behavioral gain" in details[17, "proxy_failures"]
        assert evidence.reward_driven_weight_update is None
    finally:
        pinned.close()
    assert not (tmp_path / "cards").exists()


@pytest.mark.parametrize("payload", ("metadata", "binary", "graph"))
def test_native_data_names_remain_opaque_to_graph_discovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, payload: str
) -> None:
    run = ready_cpu_run(monkeypatch)
    path = tmp_path / "cpu"
    writer = store.begin(path, run.plan.protocol, "cpu", "native-cpu-v1", operation="snapshot")
    try:
        writer.finish(run)
    finally:
        writer.close()
    protocol_key = (
        "evaluation.rmro.records.StudyProtocol",
        record_digest(run.plan.protocol),
    )
    pinned = store.ReadRun(path)
    try:
        # Retain a real, immutable member from epoch zero in an opaque native payload.
        graph_bytes = store.graph.canonical(
            {"format": store.FORMAT, "members": [pinned.members[protocol_key]]}
        )
        writer = pinned.append(None, None)
    finally:
        pinned.close()
    native_parts = ("native", f"data-{payload}.json")
    raw = {"metadata": b"{}", "binary": b"\x00PRIVATE_BINARY_CANARY\xff", "graph": graph_bytes}[
        payload
    ]
    try:
        path.joinpath(*native_parts).write_bytes(raw)
        run = replace(run, native_files=store.cpu_native_inventory(path))
        writer.finish(run)
    finally:
        writer.close()
    pinned = store.ReadRun(path)
    try:
        assert pinned.snapshot.sequence == 1
        assert pinned.snapshot.run.status == "ready" and not pinned.snapshot.run.trials
        assert pinned.snapshot.run.native_files == run.native_files
        assert pinned.reader.read(native_parts) == raw
    finally:
        pinned.close()
    request = claim(
        "rmro_cpu_updates",
        "cpu",
        proposed_claim="The source recorded applied updates greater than zero.",
    )
    output = tmp_path / "cards"
    host = FixtureHost(path)
    result = api().write_rmro_cards(
        path, output, claims=(request,), authenticate=host, enabled=True
    )
    assert result[0].status == "missing_evidence"
    assert result[0].reason == "incomplete_execution"
    assert set(host.reviewed) == set(host.files) and native_parts in host.reviewed
    assert not output.exists()
    pinned = store.ReadRun(path)
    try:
        context = api()._Source(pinned, (request,))
        assert native_parts not in context.documents
        assert all(parts[0] == "private" for parts, _ in context.locations.values())
        assert context.locations[context.root][0][:2] == ("private", "epoch-000001")
        assert context.protocol_parts[:2] == ("private", "epoch-000000")
        assert context.resolve(context.protocol_pointer) == run.plan.protocol.to_dict()
        assert context.resolve(context.pointer(context.root)) == pinned.members[context.root]
        binding = context.binding(request, context.root)
        protocol_bytes = path.joinpath(*context.protocol_parts).read_bytes()
        assert binding.protocol_sha256 == store.sha(protocol_bytes)
        assert binding.artifact_sha256 == store.sha(
            path.joinpath(*context.locations[context.root][0]).read_bytes()
        )
        assert context.aliases[native_parts] in context.by_alias
    finally:
        pinned.close()


def test_partial_source_and_mixed_unavailable_claims_withhold_whole_request(tmp_path: Path) -> None:
    path, _ = declaration(tmp_path, complete=False)
    output = tmp_path / "cards"
    results = api().write_rmro_cards(
        path, output, claims=(claim(),), authenticate=FixtureHost(path), enabled=True
    )
    assert results[0].status == "missing_evidence" and results[0].reason == "incomplete_execution"
    assert results[0].source_refs and not output.exists()
    path2 = tmp_path / "other"
    path2.mkdir()
    completed, _ = declaration(path2)
    unsupported = claim(claim_id="other", author_notes=("PRIVATE_CANARY",))
    results = api().write_rmro_cards(
        completed,
        output,
        claims=(claim(), unsupported),
        authenticate=FixtureHost(completed),
        enabled=True,
    )
    assert [r.claim_id for r in results] == ["native-card", "other"]
    assert [r.status for r in results] == ["withheld_request", "missing_evidence"]
    assert not output.exists()


def test_valid_unsupported_profile_combinations_are_ordered_and_wholly_withheld(
    tmp_path: Path,
) -> None:
    path, _ = declaration(tmp_path)
    unavailable = (
        claim(claim_id="notes", author_notes=("PRIVATE_NOTES",)),
        claim(claim_id="proposition", proposed_claim="PRIVATE_CLAIM"),
        claim(claim_id="tier", tier="A"),
        claim(claim_id="mechanism", mechanism="reward_driven"),
        claim(claim_id="kind", kind="gradient_geometry"),
        claim(claim_id="stage", stage_id="cpu"),
        claim("rmro_comparison", "f" * 64, claim_id="absent-member"),
    )
    requests = (claim(), *unavailable)
    output = tmp_path / "cards"
    result = api().write_rmro_cards(
        path, output, claims=requests, authenticate=FixtureHost(path), enabled=True
    )
    assert [r.claim_id for r in result] == [c.claim_id for c in requests]
    assert [r.status for r in result] == ["withheld_request"] + ["missing_evidence"] * 7
    assert all(r.source_refs == result[0].source_refs for r in result[:-1])
    assert result[-1].source_refs == ()
    assert not output.exists()


def test_withheld_comparison_keeps_original_member_references(tmp_path: Path) -> None:
    path, comparison = declaration(tmp_path)
    request = claim(
        "rmro_comparison",
        record_digest(comparison),
        proposed_claim="The source recorded comparison decision inconclusive.",
    )
    unsupported = claim(claim_id="unsupported", author_notes=("PRIVATE_NOTES",))
    output = tmp_path / "cards"
    result = api().write_rmro_cards(
        path, output, claims=(request, unsupported), authenticate=FixtureHost(path), enabled=True
    )
    assert [r.claim_id for r in result] == [request.claim_id, unsupported.claim_id]
    assert [r.status for r in result] == ["withheld_request", "missing_evidence"]
    assert result[0].source_refs == comparison.source_refs
    assert all(ref.restriction == "DEVELOPMENT" for ref in result[0].source_refs)
    assert result[1].source_refs == tuple(
        SourceReference(content_digest=s.content_digest, restriction=s.restriction)
        for s in profiles.finite_smoke_protocol().sources
    )
    assert not output.exists()


@pytest.mark.parametrize("answer", [None, False, 1, "yes", "exception", "mutate"])
def test_current_source_review_fails_closed(tmp_path: Path, answer: Any) -> None:
    path, _ = declaration(tmp_path)
    output = tmp_path / "cards"

    def host(packet: dict[str, Any]) -> Any:
        if answer == "exception":
            raise RuntimeError("PRIVATE_EXCEPTION_CANARY")
        if answer == "mutate":
            packet["confers_authority"] = True
            return True
        return answer

    with pytest.raises(ValueError, match="review"):
        api().write_rmro_cards(path, output, claims=(claim(),), authenticate=host, enabled=True)
    assert not output.exists()


@pytest.mark.parametrize(
    "change", ["new_epoch", "extra_entry", "bytes", "replace_file", "root", "live", "roster"]
)
def test_closure_source_mutation_prevents_publication(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, change: str
) -> None:
    path, _ = declaration(tmp_path)
    output = tmp_path / "cards"
    original = store.ReadRun
    opened: list[Any] = []

    def retain(path: Path) -> Any:
        result = original(path)
        opened.append(result)
        return result

    monkeypatch.setattr(store, "ReadRun", retain)
    host = FixtureHost(path)
    changed = False

    def mutate(packet: dict[str, Any]) -> bool:
        nonlocal changed
        answer = host(packet)
        if not changed:
            changed = True
            if change == "new_epoch":
                (path / "private" / "epoch-000001").mkdir()
            elif change == "extra_entry":
                (path / "private" / "epoch-000000" / "extra").write_bytes(b"private")
            elif change == "bytes":
                (path / "manifest.json").write_bytes(b"{}")
            elif change == "replace_file":
                target = path / "manifest.json"
                raw = target.read_bytes()
                target.unlink()
                target.write_bytes(raw)
            elif change == "root":
                path.rename(tmp_path / "old-source")
                path.mkdir()
            elif change == "live":
                object.__setattr__(opened[0].snapshot.run.state, "stop_reason", "paused")
            else:
                opened[0].snapshot.run.members["comparisons"] = ()
        return answer

    with pytest.raises((ValueError, OSError)):
        api().write_rmro_cards(path, output, claims=(claim(),), authenticate=mutate, enabled=True)
    assert not output.exists()


def test_final_review_denial_and_live_card_mutation_prevent_publication(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path, _ = declaration(tmp_path)
    output = tmp_path / "cards"
    module = api()
    original = module.build_card
    built: list[Any] = []

    def retain(*args: Any, **kwargs: Any) -> Any:
        result = original(*args, **kwargs)
        built.append(result)
        return result

    monkeypatch.setattr(module, "build_card", retain)
    host = FixtureHost(path)

    def mutate(packet: dict[str, Any]) -> bool:
        accepted = host(packet)
        if packet["purpose"] == "rmro_card_final":
            object.__setattr__(built[0], "optimizer_input", True)
        return accepted

    with pytest.raises(ValueError):
        module.write_rmro_cards(path, output, claims=(claim(),), authenticate=mutate, enabled=True)
    assert not output.exists()


@pytest.mark.parametrize("bad", ["existing", "inside", "symlink", "traversal"])
def test_destination_is_exclusive_and_outside_source(tmp_path: Path, bad: str) -> None:
    path, _ = declaration(tmp_path)
    output = tmp_path / "cards"
    if bad == "existing":
        output.mkdir()
    elif bad == "inside":
        output = path / "cards"
    elif bad == "symlink":
        output.symlink_to(path, target_is_directory=True)
    else:
        output = tmp_path / ".." / "unsafe-card-output"
    with pytest.raises((ValueError, OSError)):
        api().write_rmro_cards(
            path, output, claims=(claim(),), authenticate=FixtureHost(path), enabled=True
        )
    if bad == "inside":
        assert not output.exists()


def test_actual_io_failure_retains_partial_destination(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path, _ = declaration(tmp_path)
    output = tmp_path / "cards"
    original = io.write
    count = 0

    def fail(descriptor: int, name: str, content: bytes) -> None:
        nonlocal count
        count += 1
        if count == 2:
            raise OSError("injected publication failure")
        original(descriptor, name, content)

    monkeypatch.setattr(io, "write", fail)
    with pytest.raises(OSError, match="injected"):
        api().write_rmro_cards(
            path, output, claims=(claim(),), authenticate=FixtureHost(path), enabled=True
        )
    assert (output / "native-card.json").is_file()
    assert not (output / "native-card.md").exists()


@pytest.mark.parametrize(
    "bad", ["duplicate_json", "nonfinite", "unknown", "source_symlink", "fifo"]
)
def test_malformed_or_nonregular_native_sources_cannot_publish(tmp_path: Path, bad: str) -> None:
    import os

    path, _ = declaration(tmp_path)
    manifest = path / "manifest.json"
    if bad == "duplicate_json":
        manifest.write_bytes(b'{"format":"rmro-artifact-v1","format":"rmro-artifact-v1"}')
    elif bad == "nonfinite":
        manifest.write_bytes(b'{"seed":NaN}')
    elif bad == "unknown":
        value = io.load(manifest.read_bytes())
        value["unknown"] = False
        manifest.write_bytes(api().graph.canonical(value))
    elif bad == "source_symlink":
        alias = tmp_path / "source-alias"
        alias.symlink_to(path, target_is_directory=True)
        path = alias
    else:
        manifest.unlink()
        os.mkfifo(manifest)
    with pytest.raises((ValueError, OSError)):
        api().write_rmro_cards(path, tmp_path / "cards", claims=(claim(),), enabled=True)
    assert not (tmp_path / "cards").exists()


def test_frozen_confirmation_status_keeps_private_scope_and_original_family(tmp_path: Path) -> None:
    from evaluation.causal_records import content_digest
    from evaluation.rmro.confirmation_records import (
        ConfirmationPlan,
        ConfirmationResult,
        FrozenActor,
        FrozenFinalist,
    )

    runner = search._Runner(profiles.finite_smoke_protocol(), "frozen_policy", "recursive")
    protocol = runner.protocol
    sources = tuple(s for s in protocol.sources if s.split == "confirmation")
    refs = tuple(
        SourceReference(content_digest=s.content_digest, restriction=s.restriction) for s in sources
    )
    actor = FrozenActor(
        id="inert-actor",
        digest="a" * 64,
        policy=None,
        implementation=None,
        condition=finite.RunCondition(),
        missing_reason="missing_actor_selection",
    )
    finalist = FrozenFinalist(
        finalist_digest=actor.digest,
        candidate=actor,
        anchor=actor,
        parent=actor,
    )
    zero = search.ResourceUsage()
    plan = ConfirmationPlan(
        protocol_digest=record_digest(protocol),
        finalists=(finalist,),
        source_ids=tuple(s.source_id for s in sources),
        source_refs=refs,
        seeds=protocol.seeds,
        objectives_digest=content_digest([o.to_dict() for o in protocol.objectives]),
        resampling_digest=record_digest(protocol.resampling_policy),
        mode="frozen_policy",
        control="recursive",
        batch_requests=(zero,),
        member_counts=(0,),
        whole_reservation=zero,
    )
    result = ConfirmationResult(
        finalist_digest=actor.digest,
        status="withheld",
        reason="missing_actor_selection",
        usage=zero,
        plan_digest=record_digest(plan),
        source_refs=refs,
        missing_reasons=("PRIVATE_CONFIRMATION_CANARY",),
    )
    runner.stage, runner.stop_reason = "done", "complete"
    runner.finalists = (actor.digest,)
    runner.confirmation_plan = plan
    runner.confirmation = [result]
    path = tmp_path / "confirmation"
    artifacts.write_run(runner._publish(), path, enabled=True)
    request = claim(
        "rmro_confirmation",
        record_digest(result),
        proposed_claim="The source recorded confirmation status withheld.",
    )
    card = api().write_rmro_cards(
        path, tmp_path / "cards", claims=(request,), authenticate=FixtureHost(path), enabled=True
    )[0]
    assert card.evidence_status == "supported"
    text = card_json(card)
    assert "HIDDEN_EVAL" in text and "cannot enter DEVELOPMENT" in text
    assert "PRIVATE_CONFIRMATION_CANARY" not in text
    assert "missing_actor_selection" in text
    assert "familywise" in text
    unsupported = claim(claim_id="unsupported", author_notes=("PRIVATE_NOTES",))
    mixed_output = tmp_path / "withheld"
    mixed = api().write_rmro_cards(
        path,
        mixed_output,
        claims=(request, unsupported),
        authenticate=FixtureHost(path),
        enabled=True,
    )
    assert [r.status for r in mixed] == ["withheld_request", "missing_evidence"]
    assert mixed[0].source_refs == result.source_refs
    assert all(ref.restriction == "HIDDEN_EVAL" for ref in mixed[0].source_refs)
    assert mixed[1].source_refs == tuple(
        SourceReference(content_digest=s.content_digest, restriction=s.restriction)
        for s in protocol.sources
    )
    assert not mixed_output.exists()


def test_current_claim_closure_mutation_is_rejected(tmp_path: Path) -> None:
    path, _ = declaration(tmp_path)
    request = claim()
    host = FixtureHost(path)

    def mutate(packet: dict[str, Any]) -> bool:
        result = host(packet)
        object.__setattr__(request, "proposed_claim", "PRIVATE_CHANGED_CLAIM")
        return result

    with pytest.raises(ValueError, match="changed"):
        api().write_rmro_cards(
            path, tmp_path / "cards", claims=(request,), authenticate=mutate, enabled=True
        )
    assert not (tmp_path / "cards").exists()


def test_root_comparison_protocol_mismatch_is_not_missing_evidence(tmp_path: Path) -> None:
    path, comparison = declaration(tmp_path, mismatched_protocol=True)
    request = claim(
        "rmro_comparison",
        record_digest(comparison),
        proposed_claim="The source recorded comparison decision inconclusive.",
    )
    with pytest.raises(ValueError, match="protocol binding mismatch"):
        api().write_rmro_cards(
            path,
            tmp_path / "cards",
            claims=(request,),
            authenticate=FixtureHost(path),
            enabled=True,
        )
    assert not (tmp_path / "cards").exists()

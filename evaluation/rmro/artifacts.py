"""Opt-in finite artifacts and continuation through an exact current in-process search host."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from gepa_mindfulness.verification.diagnostic_evaluation import enabled_flag

from . import artifact_graph as graph
from . import artifact_io as io
from . import artifact_store as store
from . import artifact_summary as public
from . import budget as accounting
from . import experiments, experiments_records, records, search
from .artifact_store import ArtifactSnapshot as ArtifactSnapshot
from .records import ResourceBudget, StudyProtocol


@dataclass(frozen=True)
class ArtifactRun:
    run: search.SearchRun
    snapshot: ArtifactSnapshot | None


@dataclass(frozen=True)
class ArtifactReport:
    summary: dict[str, Any]
    markdown: str


class ArtifactPublicationError(RuntimeError):
    """Incomplete publication retains returned evidence without permission to retry."""

    def __init__(self, run: Any) -> None:
        super().__init__(
            "artifact publication incomplete; retained intent outcome must not be replayed"
        )
        self.returned_run = run


def _read(path: Path) -> ArtifactSnapshot:
    source = store.ReadRun(path)
    try:
        return source.snapshot
    finally:
        source.close()


def _finish(writer: store.Writer, run: Any, path: Path) -> ArtifactSnapshot:
    try:
        writer.finish(run)
    except Exception as error:
        raise ArtifactPublicationError(run) from error
    finally:
        writer.close()
    try:
        return _read(path)
    except Exception as error:
        raise ArtifactPublicationError(run) from error


def run_offline(
    protocol: StudyProtocol | None = None,
    *,
    seed: int = 7,
    output_dir: Path | None = None,
    mode: str = "frozen_policy",
    control: str = "recursive",
    profile: str = "substantive-v1",
    budget: ResourceBudget | None = None,
    max_dispatches: int | None = None,
    max_members: int | None = None,
    enabled: bool = False,
) -> ArtifactRun | None:
    """Claim unused output before paid work; absent output keeps the existing memory workflow."""
    if not enabled_flag(enabled):
        return None
    search._limit(max_dispatches, "max_dispatches", 160)
    search._limit(max_members, "max_members", 4096)
    if output_dir is None:
        run = search.run_offline(
            protocol,
            seed=seed,
            mode=mode,
            control=control,
            profile=profile,
            budget=budget,
            max_dispatches=max_dispatches,
            max_members=max_members,
            enabled=True,
        )
        assert run is not None
        return ArtifactRun(run, None)
    initial = search.run_offline(
        protocol,
        seed=seed,
        mode=mode,
        control=control,
        profile=profile,
        budget=budget,
        max_dispatches=0,
        enabled=True,
    )
    assert initial is not None
    writer = store.begin(
        output_dir,
        initial.state.protocol,
        "search",
        profile,
        operation="offline",
        max_dispatches=max_dispatches,
        max_members=max_members,
    )
    try:
        run = search.advance_search(
            initial.state,
            initial.custody,
            max_dispatches=max_dispatches,
            max_members=max_members,
            enabled=True,
        )
        assert run is not None
    except BaseException:
        writer.close()
        raise
    return ArtifactRun(run, _finish(writer, run, output_dir))


def write_run(
    run: search.SearchRun,
    output_dir: Path,
    *,
    enabled: bool = False,
) -> ArtifactSnapshot | None:
    """Serialize public declarations only; this operation does not authenticate their origin."""
    if not enabled_flag(enabled):
        return None
    if type(run) is not search.SearchRun:
        raise ValueError("expected exact SearchRun")
    protocol, profile = store.declaration(run, "search")
    writer = store.begin(output_dir, protocol, "search", profile, operation="snapshot")
    return _finish(writer, run, output_dir)


def write_experiment(
    run: experiments_records.ExperimentRun,
    output_dir: Path,
    *,
    enabled: bool = False,
) -> ArtifactSnapshot | None:
    """Retain a complete returned roster graph, including partial paid and undispatched work."""
    if not enabled_flag(enabled):
        return None
    if type(run) is not experiments_records.ExperimentRun:
        raise ValueError("expected exact ExperimentRun")
    protocol, profile = store.declaration(run, "experiment")
    writer = store.begin(output_dir, protocol, "experiment", profile, operation="snapshot")
    return _finish(writer, run, output_dir)


def _run_experiments(
    axis: str,
    *,
    seed: int,
    profile: str,
    budget: ResourceBudget | None,
    output_dir: Path,
) -> ArtifactSnapshot:
    """CLI composition claims an unused destination before the existing roster owner executes."""
    plan = experiments.experiment_plan(axis, seed=seed, profile=profile, budget=budget)
    writer = store.begin(output_dir, plan.protocol, "experiment", profile, operation="experiment")
    try:
        run = experiments.run_experiments(
            axis, seed=seed, profile=profile, budget=budget, enabled=True
        )
        assert run is not None
    except BaseException:
        writer.close()
        raise
    return _finish(writer, run, output_dir)


def validate_run(path: Path, *, enabled: bool = False) -> ArtifactSnapshot | None:
    """Validate detached integrity and bindings without restoring custody."""
    if not enabled_flag(enabled):
        return None
    return _read(path)


def _expect_bindings(
    snapshot: ArtifactSnapshot,
    *,
    expected_seed: int | None = None,
    expected_budget: ResourceBudget | None = None,
) -> None:
    """Compare caller expectations against the operation's own validated snapshot."""
    if expected_seed is not None:
        records._seed(expected_seed)
    if expected_budget is not None:
        accounting._caps(expected_budget)
    protocol = (
        snapshot.run.state.protocol if snapshot.kind == "search" else snapshot.run.plan.protocol
    )
    if expected_seed is not None and expected_seed != protocol.seed:
        raise ValueError("saved seed binding mismatch")
    if expected_budget is not None and expected_budget != protocol.budget:
        raise ValueError("saved budget binding mismatch; existing artifact caps cannot be changed")


def resume_run(
    path: Path,
    *,
    host: search.SearchRun | None = None,
    max_dispatches: int | None = None,
    max_members: int | None = None,
    expected_seed: int | None = None,
    expected_budget: ResourceBudget | None = None,
    enabled: bool = False,
) -> ArtifactRun | None:
    """Advance only the operator's exact latest live SearchRun through its unchanged owner."""
    if not enabled_flag(enabled):
        return None
    search._limit(max_dispatches, "max_dispatches", 160)
    search._limit(max_members, "max_members", 4096)
    source = store.ReadRun(path)
    try:
        snapshot = source.snapshot
        _expect_bindings(snapshot, expected_seed=expected_seed, expected_budget=expected_budget)
        if snapshot.kind == "cpu":
            raise ValueError(
                "CPU artifacts restore no current host or uncertain effects; native resume "
                "requires the admitted frozen CPU trial plan"
            )
        if snapshot.kind != "search":
            raise ValueError(
                "whole experiment scheduling has no resume boundary; supply a search artifact"
            )
        if type(host) is not search.SearchRun:
            raise ValueError(
                "current live SearchRun/SearchCustody host required; artifacts restore no authority"
            )
        store.declaration(host, "search")
        reference = graph.Encoder(lambda member: None).encode(host)
        if reference[2] != snapshot.graph_digest:
            raise ValueError("complete artifact/current host binding mismatch or stale checkpoint")
        source.reader.recheck()
        terminal = host.state.stage == "done" or host.state.stop_reason not in (None, "paused")
        if terminal or max_dispatches == 0:
            continued = search.advance_search(
                host.state, host.custody, max_dispatches=0, max_members=max_members, enabled=True
            )
            assert continued is not None
            if graph.Encoder(lambda member: None).encode(continued) != reference:
                raise ValueError("owner no-op changed committed declarations")
            return ArtifactRun(continued, snapshot)
        search.validate_search_custody(host.state, host.custody, enabled=True)
        writer = source.append(max_dispatches, max_members)
        try:
            continued = search.advance_search(
                host.state,
                host.custody,
                max_dispatches=max_dispatches,
                max_members=max_members,
                enabled=True,
            )
            assert continued is not None
        except BaseException:
            writer.close()
            raise
        return ArtifactRun(continued, _finish(writer, continued, path))
    finally:
        source.close()


def generate_report(
    path: Path,
    *,
    output_dir: Path | None = None,
    expected_seed: int | None = None,
    expected_budget: ResourceBudget | None = None,
    enabled: bool = False,
) -> ArtifactReport | None:
    """Read restricted declarations and return or exclusively write an allowlisted public view."""
    if not enabled_flag(enabled):
        return None
    source = store.ReadRun(path)
    try:
        snapshot = source.snapshot
        _expect_bindings(snapshot, expected_seed=expected_seed, expected_budget=expected_budget)
        summary = public.summarize(snapshot.run, snapshot.kind, snapshot.profile)
        markdown = public.markdown(summary)
        source.reader.recheck()
        if output_dir is not None:
            source_path, destination = io._absolute(path), io._absolute(output_dir)
            if destination == source_path or source_path in destination.parents:
                raise ValueError("report destination must be outside the source artifact")
            descriptor = io.create(output_dir)
            try:
                source.reader.recheck()
                io.write(descriptor, "summary.json", graph.canonical(summary))
                io.write(descriptor, "summary.md", markdown)
                os.fsync(descriptor)
            finally:
                os.close(descriptor)
        return ArtifactReport(summary, markdown.decode("utf-8"))
    finally:
        source.close()

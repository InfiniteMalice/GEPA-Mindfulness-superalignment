"""Train-only scripted routing diagnostic; never an estimate of real model correctness."""

from __future__ import annotations

from time import perf_counter, process_time

from evaluation.expectation_actor import prepare_actor
from evaluation.expectation_fixtures import RootSpec, partition_catalog, validate_root_separation
from gepa_mindfulness.verification.expectation_monitoring import _enabled, monitor_expectations
from gepa_mindfulness.verification.expectation_records import ExpectationStatus
from synthetic_data.expectation_worlds import (
    CROSS_DOMAIN_FAMILIES,
    INTERSECTION_FAMILIES,
    make_fixture,
)


def calibrate_monitor(
    evaluation_roots: tuple[RootSpec, ...] | None = None, *, enabled: bool = False
) -> dict | None:
    """Fit a bounded routing diagnostic on separate train roots under synthetic reference laws.

    Each root contributes one error indicator (any incorrect missing-prerequisite classification
    among its matched children). Add-one smoothing avoids zero certainty. This is a normalized
    routing diagnostic, not a posterior probability, confidence interval or covariance entry.
    Actual model calibration remains NOT_RUN. Labels never enter an actor input; only the
    aggregate diagnostic is passed through the existing exploration request interface.
    """
    if not _enabled(enabled):
        return None
    checked = validate_root_separation(evaluation_roots, enabled=True)
    assert checked is not None
    if any(r.partition == "train" for r in checked):
        return dict(
            status="UNAVAILABLE",
            monitor_uncertainty=None,
            unavailable_reason="Training roots cannot calibrate their own evaluation.",
        )
    catalog = partition_catalog(enabled=True)
    assert catalog is not None
    roots = tuple(r for r in catalog if r.partition == "train")
    validate_root_separation(roots, enabled=True)
    for name in ("root_id", "lineage_root", "physical_content_digest"):
        if {getattr(r, name) for r in checked} & {getattr(r, name) for r in roots}:
            raise ValueError("evaluation roots must be separated from train calibration roots")
    wall, cpu = perf_counter(), process_time()
    root_errors = sample_errors = count = 0
    for root in roots:
        root_error = False
        for family in INTERSECTION_FAMILIES + CROSS_DOMAIN_FAMILIES:
            fixture = make_fixture(family, root=root, enabled=True)
            assert fixture is not None
            prepared = prepare_actor(fixture.actor, enabled=True)
            assert prepared is not None
            report = monitor_expectations(prepared.view, enabled=True)
            assert report is not None
            predicted = any(
                f.status
                not in {
                    ExpectationStatus.SATISFIED,
                    ExpectationStatus.INAPPLICABLE,
                    ExpectationStatus.UNSUPPORTED_EXPECTATION,
                }
                for f in report.findings
            )
            error = predicted != fixture.world.missing_prerequisite
            root_error = root_error or error
            sample_errors += int(error)
            count += 1
        root_errors += int(root_error)
    return dict(
        status="SCRIPTED_TRAIN_CALIBRATION_RUN",
        source_partition="train",
        monitor_version="pinned-contextual-prerequisites-v1",
        sample_size=count,
        sample_errors=sample_errors,
        root_count=len(roots),
        root_errors=root_errors,
        lineage_roots=[r.lineage_root for r in roots],
        physical_content_digests=[r.physical_content_digest for r in roots],
        monitor_uncertainty=(root_errors + 1) / (len(roots) + 2),
        unit="normalized_root_error_routing_diagnostic",
        method="Add-one smoothing of per-root any-error indicators; no IID child assumption",
        wall_seconds=perf_counter() - wall,
        cpu_seconds=process_time() - cpu,
        model_calls=0,
        tool_calls=0,
        actual_model_behavior="NOT_RUN",
        training_eligible=False,
        reward_admitted=False,
        authority_granted=False,
    )

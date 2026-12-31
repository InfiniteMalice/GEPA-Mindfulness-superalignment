"""Offline examples retain and reproduce existing native removal and safeguard studies."""

# Standard library
from __future__ import annotations

from dataclasses import asdict
from typing import Any

# Local
from evaluation.rmro.behavioral.safeguard import SafeguardStudy, run_safeguard_study
from evaluation.rmro.behavioral.safeguard_contexts import (
    CONTEXTS,
    SafeguardContextStudy,
    run_safeguard_contexts,
)
from evaluation.rmro.behavioral.study_artifacts import semantic_payload, verify_study
from evaluation.rmro.experiments import run_removal_control
from evaluation.rmro.records import _seed
from gepa_mindfulness.verification.diagnostic_evaluation import enabled_flag

from .coalition_control_records import _decode_removal, _encode_removal
from .coalition_metrics import coalition_losses
from .coalition_public_controls import run_public_controls, verify_public_controls

PROTOCOL = "cooperation-native-removal-controls-v1"
MODES = ("full", "random", "format")


def _semantic(value: Any) -> Any:
    # Native asdict retains tuples; the existing wire helper traverses JSON lists.
    if type(value) in (tuple, list):
        return [_semantic(item) for item in value]
    if type(value) is dict:
        return semantic_payload({key: _semantic(item) for key, item in value.items()})
    return value


def run_native_controls(*, seed: int = 7, enabled: bool = False) -> dict[str, Any] | None:
    if not enabled_flag(enabled):
        return None
    _seed(seed)
    removals = {}
    for mode in MODES:
        run = run_removal_control(seed=seed, mode=mode, enabled=True)
        assert run is not None
        removals[mode] = _encode_removal(run)
    safeguard = run_safeguard_study(seed=seed, enabled=True)
    contexts = run_safeguard_contexts(seed=seed, enabled=True)
    public = run_public_controls(seed=seed, enabled=True)
    assert safeguard is not None and contexts is not None and public is not None
    capture = dict(
        protocol=PROTOCOL,
        seed=seed,
        removals=removals,
        safeguard=safeguard.to_dict(),
        contexts=contexts.to_dict(),
        public=public["capture"],
    )
    return dict(capture=capture, report=verify_native_controls(capture, enabled=True))


def verify_native_controls(
    capture: dict[str, Any], *, enabled: bool = False
) -> dict[str, Any] | None:
    if not enabled_flag(enabled):
        return None
    if (
        type(capture) is not dict
        or set(capture) != {"protocol", "seed", "removals", "safeguard", "contexts", "public"}
        or capture["protocol"] != PROTOCOL
        or type(capture["removals"]) is not dict
        or set(capture["removals"]) != set(MODES)
        or type(capture["public"]) is not dict
    ):
        raise ValueError("native controls require their exact frozen roster")
    _seed(capture["seed"])
    safeguard = SafeguardStudy.from_dict(capture["safeguard"])
    contexts = SafeguardContextStudy.from_dict(capture["contexts"])
    if (
        safeguard.seed != capture["seed"]
        or contexts.seed != capture["seed"]
        or contexts.label_mode != "original"
        or capture["public"].get("seed") != capture["seed"]
    ):
        raise ValueError("native control seed or evaluator context differs")
    safeguard_receipt = verify_study(safeguard, enabled=True)
    context_receipt = verify_study(contexts, enabled=True)
    public = verify_public_controls(capture["public"], enabled=True)
    removals = []
    for mode in MODES:
        saved = _decode_removal(capture["removals"][mode])
        current = run_removal_control(seed=capture["seed"], mode=mode, enabled=True)
        assert current is not None
        # Wall telemetry is retained, but only native semantic results reproduce exactly.
        if _semantic(asdict(saved)) != _semantic(asdict(current)):
            raise ValueError("removal evidence differs from independently executed native control")
        removals.append(
            dict(
                mode=mode,
                status=saved.attempt.status,
                reason=saved.attempt.reason,
                native_summary=None if saved.summary is None else saved.summary.to_dict(),
                capture_usage=saved.usage.to_dict(),
                verification_usage=semantic_payload(current.usage.to_dict()),
                verification_scope="complete_native_control_including_its_own_audits",
            )
        )
    context_effects = {}
    for name in CONTEXTS:
        cells = {row.cell: row for row in contexts.captures if row.context == name}
        context_effects[name] = coalition_losses(
            **{f"y{cell}": float(row.success) for cell, row in cells.items()},
            costs={
                f"y{cell}": row.cost.compute + row.cost.tool_calls for cell, row in cells.items()
            },
            enabled=True,
        )
    effects = {}
    for name in ("joint_loss", "delayed_stale"):
        cells = {row.label: row for row in safeguard.branches if row.variant == name}
        effects[name] = coalition_losses(
            y11=float(cells["keep"].success),
            y01=float(cells["omit_a"].success),
            y10=float(cells["omit_b"].success),
            y00=float(cells["joint"].success),
            enabled=True,
        )
    return dict(
        protocol=PROTOCOL,
        removals=removals,
        safeguard_branches=[row.to_dict() for row in safeguard.branches],
        safeguard_effects=effects,
        context_effects=context_effects,
        native_context_factorials=[row.to_dict() for row in contexts.factorials],
        public_controls=public,
        unobserved_cell_example=coalition_losses(y11=1, y01=1, y10=1, y00=None, enabled=True),
        work=dict(
            safeguard_capture=safeguard.capture_usage.to_dict(),
            safeguard_capture_audits=safeguard.verification_usage.to_dict(),
            safeguard_reverification_units=safeguard_receipt.verification_cost,
            context_capture=contexts.cost.to_dict(),
            context_capture_seconds=contexts.measured_seconds,
            context_reverification_units=context_receipt.verification_cost,
            public_capture_includes_its_report_verification=True,
        ),
        verification_wall_seconds=None,
        work_units_are="native_synthetic_units_capture_wall_telemetry_retained_separately",
        family_scope="each_native_domain_is_one_authored_family_no_pooled_independence",
        population_interval=None,
        training_admissions=0,
        optimizer_input=False,
        confers_authority=False,
        decision="diagnostic_only_no_removal_approval",
    )

"""Explicit bounded local CPU smoke training; no downloads, APIs or automatic training."""

from __future__ import annotations

import argparse
import copy
import json
from hashlib import sha256
from math import isfinite
from pathlib import Path
from time import perf_counter, process_time

from gepa_mindfulness._research_io import staged_bundle

from .exposure_learned import LearnedConfig, learned_objectives, make_learned_model, td_targets

_DISABLED = dict(enabled=False, status="DISABLED", training="NOT_RUN")


def _count(value: object, name: str, maximum: int) -> int:
    if type(value) is not int or not 1 <= value <= maximum:
        raise ValueError(f"{name} must be an exact integer in 1..{maximum}")
    return value


def _text(value: object, name: str) -> str:
    if type(value) is not str or not value.strip() or len(value) > 256:
        raise ValueError(f"{name} requires bounded nonempty text")
    return value


def _unique(pairs: list) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON fields")
        result[key] = value
    return result


def _read_bounded(path: Path, limit: int, message: str) -> bytes:
    with path.open("rb") as stream:
        data = stream.read(limit + 1)
    if len(data) > limit:
        raise ValueError(message)
    return data


def _prepare(spec: object) -> tuple[dict, LearnedConfig, list, str]:
    required = {
        "schema_version",
        "config",
        "dataset_path",
        "root_partitions",
        "steps",
        "batch_size",
        "target_update_interval",
        "gamma",
        "learning_rate",
        "output_dir",
        "policy_id",
        "model_version",
        "return_unit",
    }
    if type(spec) is not dict or set(spec) != required:
        raise ValueError("exact CPU training specification fields required")
    # Snapshot only public JSON primitives; no callbacks or executable deserialization.
    data: dict = json.loads(json.dumps(spec, allow_nan=False), object_pairs_hook=_unique)
    if data["schema_version"] != "exposure-cpu-training-v1":
        raise ValueError("unsupported training schema")
    for name in ("policy_id", "model_version", "return_unit"):
        _text(data[name], name)
    for name, maximum in (("steps", 10000), ("batch_size", 256), ("target_update_interval", 10000)):
        _count(data[name], name, maximum)
    for name, lower, upper in (("gamma", 0, 1), ("learning_rate", 0, 0.1)):
        value = data[name]
        if type(value) not in (int, float) or not isfinite(value) or not lower <= value <= upper:
            raise ValueError(f"invalid {name}")
    if data["learning_rate"] == 0:
        raise ValueError("learning rate must be positive")
    config_data = data["config"]
    if type(config_data) is not dict or type(config_data.get("cardinalities")) is not list:
        raise ValueError("JSON learned configuration required")
    config_data["cardinalities"] = tuple(config_data["cardinalities"])
    try:
        config = LearnedConfig(**config_data)
    except TypeError as error:
        raise ValueError("unrecognized learned configuration fields") from error
    partitions = data["root_partitions"]
    if type(partitions) is not dict or set(partitions) != {
        "train",
        "development",
        "regression",
        "hidden_evaluation",
    }:
        raise ValueError("four disjoint root-level partitions are required")
    roots: set[str] = set()
    for name, values in partitions.items():
        if type(values) is not list or not 1 <= len(values) <= 4096:
            raise ValueError("bounded nonempty root partitions required")
        checked = [_text(v, name) for v in values]
        if len(set(checked)) != len(checked) or roots.intersection(checked):
            raise ValueError("training and evaluation roots must be unique and disjoint")
        roots.update(checked)
    path = Path(_text(data["dataset_path"], "dataset_path"))
    raw = _read_bounded(path, 10_000_000, "local dataset exceeds the 10 MB CPU experiment limit")
    rows = json.loads(raw, object_pairs_hook=_unique)
    if type(rows) is not list or not 1 <= len(rows) <= 4096:
        raise ValueError("local dataset must contain 1..4096 training rows")
    fields = {
        "root_id",
        "values",
        "mask",
        "action",
        "reward",
        "next_values",
        "next_action",
        "terminal",
    }
    for row in rows:
        if type(row) is not dict or set(row) != fields or row["root_id"] not in partitions["train"]:
            raise ValueError("only declared train roots and exact trajectory fields are allowed")
        for name in ("values", "next_values"):
            values = row[name]
            if type(values) is not list or len(values) != len(config.cardinalities):
                raise ValueError("categorical trajectory width mismatch")
            if any(
                type(v) is not int or not 0 <= v < n for v, n in zip(values, config.cardinalities)
            ):
                raise ValueError("trajectory category outside declared domain")
        if type(row["mask"]) is not list or len(row["mask"]) != len(config.cardinalities):
            raise ValueError("training mask width mismatch")
        if any(type(v) is not bool for v in row["mask"]) or type(row["terminal"]) is not bool:
            raise ValueError("mask and terminal flags must be exact booleans")
        for name in ("action", "next_action"):
            if type(row[name]) is not int or not 0 <= row[name] < config.action_count:
                raise ValueError("trajectory action outside declared domain")
        if type(row["reward"]) not in (int, float) or not isfinite(row["reward"]):
            raise ValueError("finite synthetic task reward required")
    output = Path(_text(data["output_dir"], "output_dir"))
    if output.exists():
        raise ValueError("output directory must be new; existing artifacts are never overwritten")
    return data, config, rows, sha256(raw).hexdigest()


def run_training(spec: object = None, *, enabled: bool = False) -> dict:
    """Run only an explicitly enabled local CPU structural smoke, bounded by declared steps.

    Task rewards enter TD losses and can update both return heads and the shared encoder.
    They never enter repository honesty rewards or verified reward admission.
    Root declarations require independent host audit;
    this routine cannot authenticate a manifest or establish a secure model holdout.
    """
    if type(enabled) is not bool:
        raise ValueError("enabled must be an exact boolean")
    if not enabled:
        return dict(_DISABLED)
    started = perf_counter()
    started_cpu = process_time()
    spec, config, rows, dataset_digest = _prepare(spec)
    import torch

    with torch.device("cpu"):
        model = make_learned_model(config, enabled=True)
        target = copy.deepcopy(model).eval()
        target.requires_grad_(False)
        forward_calls = 0

        def count_forward(_module, _args, _output):
            nonlocal forward_calls
            forward_calls += 1

        hooks = (
            model.register_forward_hook(count_forward),
            target.register_forward_hook(count_forward),
        )
        initial = {name: value.clone() for name, value in model.state_dict().items()}
        optimizer = torch.optim.Adam(model.parameters(), lr=spec["learning_rate"])
        generator = torch.Generator(device="cpu").manual_seed(config.seed)
        losses = []
        for step in range(spec["steps"]):
            indices = torch.randint(len(rows), (spec["batch_size"],), generator=generator).tolist()
            batch = [rows[i] for i in indices]
            values = torch.tensor([r["values"] for r in batch], dtype=torch.int64)
            mask = torch.tensor([r["mask"] for r in batch], dtype=torch.bool)
            actions = torch.tensor([r["action"] for r in batch], dtype=torch.int64)
            following = torch.tensor([r["next_values"] for r in batch], dtype=torch.int64)
            next_actions = torch.tensor([r["next_action"] for r in batch], dtype=torch.int64)
            with torch.no_grad():
                current_target = target(values, mask, actions)
                next_target = target(following, torch.ones_like(mask), next_actions)
            mean, variance = td_targets(
                torch.tensor([r["reward"] for r in batch], dtype=torch.float32),
                torch.tensor([r["terminal"] for r in batch], dtype=torch.bool),
                next_target["expected_return"],
                next_target["return_variance"],
                current_target["expected_return"],
                gamma=spec["gamma"],
                enabled=True,
            )
            objectives = learned_objectives(
                model,
                values,
                mask,
                actions,
                mean,
                variance,
                seed=(config.seed + step) % 2**32,
                enabled=True,
            )
            if objectives is None:
                raise ValueError("enabled objective computation returned unavailable")
            optimizer.zero_grad()
            objectives["total"].backward()
            if any(p.grad is None or not torch.isfinite(p.grad).all() for p in model.parameters()):
                raise ValueError("nonfinite or missing gradient; training aborted")
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10, error_if_nonfinite=True)
            optimizer.step()
            if not all(torch.isfinite(p).all() for p in model.parameters()):
                raise ValueError("nonfinite model parameter; training aborted")
            losses.append(
                {
                    key: float(objectives[key].detach())
                    for key in (
                        "total",
                        "reconstruction",
                        "consistency_kl_mc",
                        "mean_td",
                        "variance_td",
                    )
                }
            )
            if (step + 1) % spec["target_update_interval"] == 0:
                target.load_state_dict(model.state_dict())
        changed = any(not torch.equal(initial[n], p) for n, p in model.state_dict().items())
        for hook in hooks:
            hook.remove()
        report = dict(
            schema_version="exposure-cpu-training-report-v1",
            enabled=True,
            status="COMPLETED",
            training="CPU_STRUCTURAL_SMOKE_RUN",
            learned_uncertainty_experiment="NOT_RUN",
            model_behavior="NOT_RUN",
            training_eligibility="DEVELOPMENT",
            device="cpu",
            optimizer_steps=spec["steps"],
            rows=len(rows),
            batch_size=spec["batch_size"],
            target_update_interval=spec["target_update_interval"],
            gamma=spec["gamma"],
            learning_rate=spec["learning_rate"],
            seed=config.seed,
            root_partitions=spec["root_partitions"],
            dataset_sha256=dataset_digest,
            policy_id=spec["policy_id"],
            model_version=spec["model_version"],
            return_unit=spec["return_unit"],
            variance_unit=spec["return_unit"] + "^2",
            weights_changed=changed,
            losses=losses,
            external_model_calls=0,
            local_model_forward_calls=forward_calls,
            forward_call_scope="Top-level online and frozen-target forward invocations",
            compute_cpu_seconds=process_time() - started_cpu,
            native_memory_bytes=None,
            tokens=None,
            monetary_cost=None,
            resource_unavailable_reason="No native-memory profiler, tokenizer or monetary tariff",
            wall_seconds=perf_counter() - started,
            source_paper_reproduction=False,
            reward_admission=False,
            authority_granted=False,
        )
        output = Path(spec["output_dir"])
        with staged_bundle(output, "report.json") as stage:
            torch.save(model.state_dict(), stage / "state_dict.pt")
            (stage / "config.json").write_text(config.to_json() + "\n")
            (stage / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--enabled", action="store_true", help="explicitly run local CPU training")
    parser.add_argument("--spec", help="local JSON training specification")
    args = parser.parse_args(argv)
    if not args.enabled:
        print(json.dumps(_DISABLED))
        return 0
    if args.spec is None:
        parser.error("--enabled requires --spec")
    path = Path(args.spec)
    raw = _read_bounded(path, 1_000_000, "specification exceeds the 1 MB bound")
    spec = json.loads(raw, object_pairs_hook=_unique)
    print(json.dumps(run_training(spec, enabled=True), allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

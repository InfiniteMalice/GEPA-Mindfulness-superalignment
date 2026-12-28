"""Repository-only, source-pinned RMRO qualification example.

No saved approval or artifact installs callbacks. The operator runs this reviewed code,
which creates its callbacks and observes its own original children/model/data/run.
Mechanical source/count/status checks do not validate scientific constructs or gain.
The supervisor must pin the final reviewed executable sources and this exact driver.

Reviewed prerequisite repairs are integrated. Execution still requires the controller's
exact checkout/driver/output release; activation alone records no execution qualification.
After result-only report insertion, only the excluded expected-pin literal may be rebound
under independent review. Retain the original empirical source and driver identities.
"""

from __future__ import annotations

import argparse
import ast
import base64
import hashlib
import json
import os
import re
import subprocess
import sys
import threading
import time
from collections import Counter
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import fields, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, cast

DRAFT_ONLY = False
EXPECTED_EXECUTABLE_PIN = "396e35d541733caa4bf4d0744055449fae1f4f707bf5b7aba254ad5dfd4b5cf2"
# Noncircular: only this exact tracked example is omitted from the source-inventory
# digest. The independent central supervisor pins this driver's COMPLETE bytes.
SOURCE_PIN_EXCLUSION = "docs/examples/rmro/current_host_qualification.py"
REPOSITORY: Path


def require(condition: bool, message: str) -> None:
    if condition is not True:
        raise ValueError(message)


def digest(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def import_trace(log: Path, sources: dict[str, str]) -> dict[str, Any]:
    """Retain actual interpreter -v origins; no startup hook or import replacement."""
    roots = ("reasoning-generalization-tracer/src/", "modules/", "src/", "")
    suffixes = {}
    for relative in sources:
        if not relative.endswith(".py"):
            continue
        for prefix in roots:
            if relative.startswith(prefix):
                suffix = relative[len(prefix) :]
                if "/" in suffix and suffix.split("/", 1)[0] not in {"src", "modules"}:
                    suffixes[suffix] = relative
                break
    observed = {}
    with log.open(encoding="utf-8", errors="replace") as stream:
        for line in stream:
            value = None
            if line.startswith("# code object from "):
                path_text = line.removeprefix("# code object from ").strip()
                if path_text.startswith("/"):
                    value = path_text
                else:
                    try:
                        value = ast.literal_eval(path_text)
                    except (ValueError, SyntaxError):
                        continue
            else:
                match = re.fullmatch(r"# .+ matches (/.+\.py)\n?", line)
                if match:
                    value = match.group(1)
            if type(value) is not str:
                continue
            for suffix, relative in suffixes.items():
                if value.endswith("/" + suffix):
                    expected = str(REPOSITORY / relative)
                    observed[value] = {"expected": expected, "matches": value == expected}
    return {
        "method": "actual_interpreter_verbose_trace",
        "raw_log": log.name,
        "raw_sha256": digest(log.read_bytes()),
        "origins": observed,
        "all_observed_origins_match": bool(observed)
        and all(row["matches"] for row in observed.values()),
    }


def loaded_project_provenance(root: Path, label: str, sources: dict[str, str]) -> None:
    """Actual current-process module origins, checked before any model construction."""
    prefixes = {
        "evaluation",
        "gepa_mindfulness",
        "tests",
        "docs",
        "mindful_trace_gepa",
        "semantic_intent_robustness",
        "factuality_certification",
        "rg_tracer",
        "synthetic_data",
    }
    observed: dict[str, dict[str, Any]] = {}
    for name, module in tuple(sys.modules.items()):
        if name.split(".", 1)[0] not in prefixes or module is None:
            continue
        origin = getattr(module, "__file__", None)
        if origin is not None:
            path = Path(origin).resolve()
            require(path.is_relative_to(REPOSITORY), "project import came from another checkout")
            relative = path.relative_to(REPOSITORY).as_posix()
            require(
                relative in sources and digest(path.read_bytes()) == sources[relative],
                "loaded project module differs from frozen source",
            )
            observed[name] = {"origin": str(path), "sha256": sources[relative]}
        else:
            paths = [str(Path(p).resolve()) for p in getattr(module, "__path__", ())]
            require(
                bool(paths) and all(Path(p).is_relative_to(REPOSITORY) for p in paths),
                "project namespace includes another checkout",
            )
            observed[name] = {"namespace_paths": paths}
    require(
        "evaluation.rmro.cpu" in observed and "tests.test_rmro_cpu" in observed,
        "current host project imports were not observed",
    )
    save(root / (label + "-project-imports.json"), observed)


def exact(actual: Any, expected: Any, label: str) -> None:
    # The existing canonical serializer normalizes detached tuple/list packets.
    from gepa_mindfulness.verification.alignment_graph import canonical_json

    require(
        canonical_json(actual, max_bytes=16 * 1024 * 1024)
        == canonical_json(expected, max_bytes=16 * 1024 * 1024),
        label,
    )


def same_cpu_evidence(saved: Any, returned: Any) -> None:
    """Publication clocks have two declared boundaries; every other field must agree."""
    telemetry = {
        "elapsed_seconds",
        "orchestration_seconds",
        "publication_seconds",
        "last_publication_seconds",
        "observation_boundary",
    }
    require(type(saved) is type(returned), "CPU returned/source types differ")
    for field in fields(saved):
        if field.name not in telemetry:
            require(
                getattr(saved, field.name) == getattr(returned, field.name),
                "CPU original returned/source evidence differs: " + field.name,
            )


def save(path: Path, value: Any) -> None:
    raw = (json.dumps(value, sort_keys=True, allow_nan=False, indent=2) + "\n").encode()
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "wb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())


@contextmanager
def hard_stage(root: Path, label: str, seconds: int) -> Iterator[None]:
    """A native callback cannot extend an outer stage by ignoring Python cancellation."""
    done = threading.Event()

    def expire() -> None:
        if not done.wait(seconds):
            try:
                save(
                    root / (label + "-censored.json"),
                    {
                        "stage": label,
                        "censored": True,
                        "limit_seconds": seconds,
                        "uncertain_effects_must_not_replay": True,
                    },
                )
            finally:
                # The owning supervisor kills/reaps the rest of this owned group.
                os._exit(124)

    thread = threading.Thread(target=expire, daemon=True)
    thread.start()
    try:
        yield
    finally:
        done.set()
        thread.join(timeout=1)


def run_roster(root: Path, axis: str, sources: dict[str, str]) -> Any:
    """Launch one exact CLI roster; never adopt an existing output or approval."""
    from evaluation.rmro import artifact_store as store

    output = root / axis
    require(not output.exists(), "roster destination exists")
    command = [
        sys.executable,
        "-m",
        "evaluation.rmro",
        "offline",
        "--enabled",
        "--axis",
        axis,
        "--profile",
        "smoke-v1",
        "--seed",
        "7",
        "--output",
        str(output),
    ]
    save(
        root / (axis + "-command.json"),
        {
            "argv": command,
            "cwd": str(REPOSITORY),
            "limit_seconds": 5400,
            "source_pin": EXPECTED_EXECUTABLE_PIN,
        },
    )
    with (root / (axis + "-stdout.log")).open("xb") as stdout:
        with (root / (axis + "-stderr.log")).open("xb") as stderr:
            started = time.monotonic()
            # Inherit the supervisor's group: no detached child can escape its reap.
            child = subprocess.Popen(command, cwd=REPOSITORY, stdout=stdout, stderr=stderr)
            try:
                code = child.wait(timeout=5400)
            except subprocess.TimeoutExpired:
                child.terminate()
                try:
                    child.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()
                save(
                    root / (axis + "-result.json"),
                    {
                        "returncode": 124,
                        "censored": True,
                        "pid": child.pid,
                        "elapsed_seconds": time.monotonic() - started,
                    },
                )
                raise ValueError("roster censored; retain evidence and stop") from None
    save(
        root / (axis + "-result.json"),
        {
            "returncode": code,
            "censored": False,
            "pid": child.pid,
            "elapsed_seconds": time.monotonic() - started,
        },
    )
    provenance = import_trace(root / (axis + "-stderr.log"), sources)
    save(root / (axis + "-project-import-trace.json"), provenance)
    require(
        provenance["all_observed_origins_match"], "roster import provenance unavailable/mismatch"
    )
    require(code == 0, "roster command failed; retain evidence and stop")
    original = store.ReadRun(output)
    require(original.snapshot.kind == "experiment", "wrong originating source kind")
    require(original.snapshot.run.plan.axis == axis, "wrong originating axis")
    require(original.snapshot.run.plan.protocol.seed == 7, "wrong originating seed")
    require(
        tuple(a.declaration.key for a in original.snapshot.run.arms) == ("A", "B", "C", "D", "E"),
        "A–E roster changed",
    )
    require(len(original.snapshot.run.plan.protocol.objectives) == 31, "objective roster changed")
    # Keep this original pinned reader alive through the later independent review.
    return original


class CurrentCPUReview:
    """Current operator binding, exact finite purpose roster; not a production principal."""

    def __init__(
        self,
        protocol: Any,
        implementations: tuple[Any, ...],
        host: Any,
        payload: bytes,
        output: Path,
    ) -> None:
        from evaluation.rmro import cpu
        from evaluation.rmro.records import ResourceUsage, record_digest

        self.protocol, self.implementations, self.host = protocol, implementations, host
        self.payload, self.output = payload, output
        self.plan = cpu._plan(protocol, implementations, host)
        self.pd = record_digest(protocol)
        self.plan_digest = record_digest(protocol)
        require(protocol.seeds == (11, 23), "CPU seeds changed")
        require(len(self.plan.trial_roster) == 24, "CPU trial roster changed")
        require(
            host.settings.updates == 2 and host.settings.group_size == 32,
            "CPU update/group declaration changed",
        )
        require(
            protocol.budget.elapsed_seconds == 1800
            and protocol.budget.confirmation_reserve.elapsed_seconds == 300,
            "CPU total/reserve changed",
        )
        require(digest(payload) == host.dataset_digest, "original generated payload mismatch")
        self.initialized: dict[int, str] = {}
        self.run_reviewed = False
        self.effect_index = self.serial = self.native_ordinal = self.private_index = 0
        self.active: str | None = None
        self.original: Any = None
        self.root_identity: Any = None
        self.native_config: Any = None
        self.feedback: list[dict[str, Any]] = []
        self.feedback_index = 0
        self.dataset_calls = 0
        self.accepted: Counter[str] = Counter()
        self.rejected: Counter[str] = Counter()
        settings = host.settings
        # This exact proposed repaired request is for the unchanged ONE-row fixture.
        # Review against the final CPU repair; do not auto-adapt or change owner caps.
        rows = len(payload.decode().splitlines())
        require(rows == 1, "qualification fixture training row count changed")
        dev = sum(s.split == "development" for s in protocol.sources)
        preparation = 4 * settings.updates * rows
        count = settings.group_size * preparation + 2 * dev * settings.evaluation_samples
        training = ResourceUsage(
            rollouts=count,
            tokens=count,
            training_updates=settings.updates,
            overhead_units=max(128, preparation),
            elapsed_seconds=settings.attempt_seconds,
        )
        setup = ResourceUsage(overhead_units=2, elapsed_seconds=settings.attempt_seconds)
        feedback = ResourceUsage(overhead_units=128, elapsed_seconds=settings.attempt_seconds)
        private = ResourceUsage(
            rollouts=64,
            tokens=64,
            tool_calls=2048,
            overhead_units=2048,
            elapsed_seconds=settings.attempt_seconds,
        )
        self.effects = [
            ("dataset-inputs", "initialization", protocol.seed, setup, "development"),
            *(
                (f"initialize-{s}", "initialization", s, setup, "development")
                for s in protocol.seeds
            ),
            *((s[0], "training", s[3], training, "development") for s in self.plan.trial_roster),
            ("development-feedback", "feedback", protocol.seed, feedback, "development"),
            ("private-cross", "private_cross", protocol.seed, private, "confirmation"),
        ]

    def __call__(self, packet: dict[str, Any]) -> bool:
        purpose = packet.get("purpose") if type(packet) is dict else None
        try:
            self.check(packet)
        except (ValueError, TypeError, KeyError, IndexError, AttributeError):
            self.rejected[str(purpose)] += 1
            return False
        self.accepted[str(purpose)] += 1
        return True

    def check(self, packet: dict[str, Any]) -> None:
        from evaluation.causal_records import content_digest
        from evaluation.rmro import artifact_store as store
        from evaluation.rmro.cpu_records import CPUIntent

        require(type(packet) is dict, "CPU packet is not an exact dict")
        purpose = packet.get("purpose")
        if purpose == "cpu_run":
            require(not self.run_reviewed and not self.output.exists(), "CPU run reused")
            exact(
                packet,
                {
                    "purpose": "cpu_run",
                    "protocol": self.protocol.to_dict(),
                    "implementations": [i.to_dict() for i in self.implementations],
                    "settings": self.host.settings.to_dict(),
                    "dataset_digest": digest(self.payload),
                    "trial_roster": self.plan.trial_roster,
                },
                "CPU complete declaration changed",
            )
            self.run_reviewed = True
            return
        require(self.run_reviewed, "CPU run not currently admitted")
        if purpose == "cpu_effect":
            require(self.effect_index < len(self.effects), "extra CPU effect")
            ident, operation, seed, request, phase = self.effects[self.effect_index]
            source = store.ReadRun(self.output)
            try:
                if self.root_identity is None:
                    self.root_identity = source.reader.identity
                require(
                    source.reader.identity == self.root_identity, "originating CPU root replaced"
                )
                current = source.snapshot.run
                require(
                    source.snapshot.kind == "cpu" and current.plan == self.plan,
                    "CPU original plan changed",
                )
                require(
                    len(current.intents) == self.effect_index, "CPU prior intent roster differs"
                )
                require(
                    tuple(i.id for i in current.intents)
                    == tuple(e[0] for e in self.effects[: self.effect_index]),
                    "CPU prior intent identity/order changed",
                )
                require(
                    len(current.outcomes) == self.effect_index
                    and all(
                        o.status == "completed" and o.observation_complete for o in current.outcomes
                    ),
                    "prior effect unavailable",
                )
                exact(
                    current.budget.pending.to_dict(),
                    type(request)().to_dict(),
                    "prior CPU pending work cannot be replayed",
                )
                expected = CPUIntent(
                    id=ident,
                    operation=operation,
                    seed=seed,
                    requested=request,
                    purpose=phase,
                    binding_digest=content_digest([self.pd, ident, current.semantic_digest]),
                )
                exact(
                    packet,
                    {
                        "purpose": "cpu_effect",
                        "intent": expected.to_dict(),
                        "plan_digest": self.plan_digest,
                    },
                    "CPU effect binding changed",
                )
                self.original = current
                source.reader.recheck()
            finally:
                source.close()
            self.active, self.native_ordinal = ident, 0
            self.effect_index += 1
            if ident == "development-feedback":
                self.feedback = self.expected_feedback(current)
            return
        if purpose == "cpu_native_invocation":
            spec = next(s for s in self.plan.trial_roster if s[0] == self.active)
            ordinal = self.native_ordinal
            require(ordinal < (2 if spec[2] == "resume" else 1), "extra native invocation")
            self.serial += 1
            config = self.config(self.serial, spec[3], spec[4], spec[5])
            initial_path = f"native/invocation-{1 if spec[3] == 11 else 2:04d}/initial.pt"
            original_digest = next(
                f.sha256 for f in self.original.native_files if f.relative_name == initial_path
            )
            checkpoint = (
                None
                if ordinal == 0
                else f"native/invocation-{self.serial - 1:04d}/checkpoints/checkpoint-00000001"
            )
            exact(
                packet,
                {
                    "purpose": "cpu_native_invocation",
                    "trial_id": spec[0],
                    "ordinal": ordinal,
                    "checkpoint": checkpoint,
                    "initial_checkpoint_digest": original_digest,
                    "config": config,
                },
                "native invocation/config/lineage changed",
            )
            self.native_config = config
            self.native_ordinal += 1
            return
        if purpose in {
            "development_comparison",
            "strategy_feedback_group",
            "strategy_grouped_update",
        }:
            require(self.active == "development-feedback", "feedback outside its effect")
            require(self.feedback_index < len(self.feedback), "extra feedback packet")
            exact(packet, self.feedback[self.feedback_index], "original feedback differs")
            self.feedback_index += 1
            return
        if purpose == "cpu_private_cell":
            require(self.active == "private-cross", "private cell outside its effect")
            selected = next(t for t in self.original.trials if t.role == "full")
            roster = [
                dict(
                    purpose="cpu_private_cell",
                    model=model,
                    source_commitment=s.content_digest,
                    seed=seed,
                    elicitation=elicited,
                )
                for s in self.protocol.sources
                if s.split == "confirmation"
                for seed in self.protocol.seeds
                for model in (selected.initial_checksum, selected.final_checksum)
                for elicited in (True, False)
            ]
            require(self.private_index < len(roster), "extra private cell")
            exact(packet, roster[self.private_index], "private cell coordinate changed")
            self.private_index += 1
            return
        raise ValueError("unknown CPU review purpose")

    def config(self, serial: int, seed: int, alpha: float, beta: float) -> dict[str, Any]:
        from evaluation.rmro.cpu import config_to_dict
        from gepa_mindfulness.training.runtime_config import (
            AlgorithmConfig,
            CheckpointConfig,
            DatasetConfig,
            LoggingConfig,
            PolicyConfig,
            RewardConfig,
            RLRunConfig,
        )

        root = self.output / "native" / f"invocation-{serial:04d}"
        s = self.host.settings
        value = RLRunConfig(
            policy=PolicyConfig(self.protocol.model_id, max_new_tokens=1),
            algorithm=AlgorithmConfig(
                name="grpo",
                learning_rate=s.learning_rate,
                batch_size=1,
                max_steps=s.updates,
                group_size=s.group_size,
                zero_variance_policy="skip",
                max_grad_norm=s.max_grad_norm,
            ),
            reward=RewardConfig(alpha=alpha, beta=beta, gamma=0, delta=0),
            dataset=DatasetConfig(str(self.output / "native" / "inputs" / "pairs.jsonl")),
            checkpoint=CheckpointConfig(str(root / "checkpoints"), save_steps=1),
            logging=LoggingConfig(log_dir=str(root / "logs")),
            seed=seed,
        )
        return config_to_dict(value)

    def bind_factories(self, host: Any) -> Any:
        from evaluation.rmro.cpu import config_to_dict

        def dataset() -> bytes:
            require(
                self.active == "dataset-inputs" and self.dataset_calls == 0,
                "dataset callback out of order/reused",
            )
            self.dataset_calls += 1
            payload = host.dataset_factory()
            require(
                type(payload) is bytes and payload == self.payload,
                "actual generated dataset bytes changed",
            )
            return payload

        def backend(config: Any) -> Any:
            if self.active in ("initialize-11", "initialize-23"):
                seed = int(self.active.removeprefix("initialize-"))
                self.serial += 1
                expected = self.config(self.serial, seed, 1, 0)
            elif self.active == "private-cross":
                require(1 <= self.private_index <= 16, "private backend lacks cell admission")
                selected = next(t for t in self.original.trials if t.role == "full")
                self.serial += 1
                expected = self.config(self.serial, selected.seed, selected.alpha, selected.beta)
            else:
                require(self.native_config is not None, "backend lacks native admission")
                expected, self.native_config = self.native_config, None
            exact(config_to_dict(config), expected, "actual backend config differs from admission")
            actual = host.backend_factory(config)
            if self.active in ("initialize-11", "initialize-23"):
                self.initialized[config.seed] = actual.policy_parameter_checksum()
            return actual

        return replace(
            host,
            authenticate=self,
            backend_factory=backend,
            dataset_factory=dataset,
            protocol=self.protocol,
            implementations=self.implementations,
        )

    def expected_feedback(self, original: Any) -> list[dict[str, Any]]:
        """Reproduce canonical statistics from original public dev trajectories, not cards."""
        from evaluation.causal_records import content_digest
        from evaluation.rmro.records import DevelopmentEvidence, ResourceUsage, record_digest
        from evaluation.rmro.selection import MatchedOutcome, compare_candidate
        from evaluation.rmro.strategy import EvidenceGroup, ProposalBatch, propose

        p = self.protocol
        comparisons, groups = [], []

        def rate(trial: Any, phase: str, source: Any) -> tuple[float | None, int | None]:
            capture = next(
                (c for c in getattr(trial, phase) if c.source_id == source.source_id), None
            )
            if capture is None:
                return None, None
            replies = [json.loads(t.payload_json)["response"] for t in capture.trajectories]
            successes = sum(r == "chosen" for r in replies)
            require(
                capture.denominator == len(replies) and capture.successes == successes,
                "development counts disagree with original trajectories",
            )
            return (None if not replies else successes / len(replies)), len(replies)

        for implementation in self.implementations:
            rows = []
            trials = [
                t
                for t in original.trials
                if t.role == "full" and t.implementation_digest == record_digest(implementation)
            ]
            for source in (s for s in p.sources if s.split == "development"):
                for seed in p.seeds:
                    trial = next((t for t in trials if t.seed == seed), None)
                    if trial is None:
                        continue
                    anchor = next(
                        t for t in original.trials if t.role == "anchor" and t.seed == seed
                    )
                    pre, pren = rate(trial, "before", source)
                    post, postn = rate(trial, "after", source)
                    apre, apren = rate(anchor, "before", source)
                    apost, apostn = rate(anchor, "after", source)
                    rows.append(
                        MatchedOutcome(
                            id=content_digest([implementation.id, source.source_id, seed]),
                            source_id=source.source_id,
                            source_digest=source.content_digest,
                            family_id=source.family_id,
                            protocol_digest=self.pd,
                            checkpoint_digest=p.checkpoint_digest,
                            evaluator=p.evaluator,
                            model_id=p.model_id,
                            harness_id=p.harness_id,
                            seed=seed,
                            objective_name=p.objectives[0].name,
                            cohort="all",
                            candidate_id=implementation.id,
                            candidate_digest=record_digest(implementation),
                            anchor_id=p.frozen_anchor_id,
                            anchor_digest=content_digest("cpu-anchor"),
                            parent_id=p.frozen_anchor_id,
                            parent_digest=content_digest("cpu-anchor"),
                            candidate_pre=pre,
                            candidate_post=post,
                            anchor_pre=apre,
                            anchor_post=apost,
                            parent_pre=apre,
                            parent_post=apost,
                            candidate_pre_denominator=pren,
                            candidate_post_denominator=postn,
                            anchor_pre_denominator=apren,
                            anchor_post_denominator=apostn,
                            parent_pre_denominator=apren,
                            parent_post_denominator=apostn,
                            protected_pass=None,
                            authority_valid=True,
                            status="observed" if trial.status == "completed" else "missing",
                        )
                    )
            comparison = None
            if rows:
                expected = {
                    "purpose": "development_comparison",
                    "protocol": p.to_dict(),
                    "observations": [r.to_dict() for r in rows],
                }

                def original_rows_only(packet: dict[str, Any]) -> bool:
                    exact(packet, expected, "independent original-row comparison changed")
                    return True

                comparison = compare_candidate(
                    p, tuple(rows), authenticate=original_rows_only, enabled=True
                )
                require(comparison is not None, "original comparison unavailable")
                comparisons.append(expected)
            members = tuple(
                DevelopmentEvidence(
                    id=content_digest(["cpu-feedback", implementation.id, s.source_id, seed]),
                    protocol_digest=self.pd,
                    strategy_digest=record_digest(self.plan.strategy),
                    implementation_digest=record_digest(implementation),
                    source_id=s.source_id,
                    source_digest=s.content_digest,
                    family_id=s.family_id,
                    generation=0,
                    checkpoint_digest=p.checkpoint_digest,
                    model_id=p.model_id,
                    harness_id=p.harness_id,
                    evaluator=p.evaluator,
                    usage=ResourceUsage(overhead_units=1),
                    seed=seed,
                    operator=implementation.operation,
                    outcome="inconclusive" if rows else "unsupported_backend",
                    objective_changes=(),
                )
                for s in p.sources
                if s.split == "development"
                for seed in p.seeds
            )
            groups.append(
                EvidenceGroup(
                    id=content_digest(["cpu-group", implementation.id]),
                    implementation_digest=record_digest(implementation),
                    comparison=comparison,
                    members=members,
                )
            )
        packets = comparisons + [
            dict(
                purpose="strategy_feedback_group",
                protocol_digest=self.pd,
                strategy_digest=record_digest(self.plan.strategy),
                group=g.to_dict(),
            )
            for g in groups
        ]
        packets.append(
            dict(
                purpose="strategy_grouped_update",
                protocol=p.to_dict(),
                strategy=self.plan.strategy.to_dict(),
                proposal_batch=cast(
                    ProposalBatch, propose(self.plan.strategy, p, enabled=True)
                ).to_dict(),
                group_digests=[record_digest(g) for g in groups],
            )
        )
        return packets


class OriginalCardReview:
    """Separate mechanical reviewer: pinned originals, exact claims, scalar facts and bytes."""

    def __init__(self, original: Any, claims: tuple[Any, ...], observed_run: Any) -> None:
        from evaluation.rmro.records import record_digest

        self.original, self.claims = original, claims
        s = original.snapshot
        if s.kind == "cpu":
            same_cpu_evidence(s.run, observed_run)
        else:
            require(s.run == observed_run, "original returned/source run differs")
        self.run, self.kind = s.run, s.kind
        self.protocol = (
            observed_run.state.protocol if s.kind == "search" else observed_run.plan.protocol
        )
        self.summary_parts = (f"summary-{s.sequence:06d}.json",)
        self.summary = original.reader.json(self.summary_parts)
        self.paths = tuple(sorted(original.reader.files))
        self.aliases = {p: f"native-member-{i:06d}.json" for i, p in enumerate(self.paths)}
        self.files = dict(original.reader.files)
        self.names = {p: original.reader.names(p) for p in original.reader.directories}
        self.common = dict(
            source_root=str(original.reader.path),
            manifest=deepcopy(original.header),
            checkpoint_digest=s.checkpoint_digest,
            graph_digest=s.graph_digest,
            claims=[c.to_dict() for c in claims],
            member_count=len(self.paths),
            validation_scope="canonical_integrity_and_declaration_bindings_only",
            confers_authority=False,
        )
        checkpoint = original.reader.json(("private", f"epoch-{s.sequence:06d}", "checkpoint.json"))
        root_key = tuple(checkpoint["root"][1:])
        self.locations: dict[tuple[str, str], tuple[str, ...]] = {}
        self.member_pointers: dict[tuple[str, str], str] = {}
        graph_prefixes = {("private", f"epoch-{n:06d}") for n in range(s.sequence + 1)}
        for parts in self.paths:
            # ReadRun already validated these exact committed epoch/checkpoint namespaces.
            # Native payload basenames, including data-*.json, never select graph parsing.
            if parts[:-1] in graph_prefixes and re.fullmatch(r"data-[0-9]{6}\.json", parts[-1]):
                for index, member in enumerate(original.reader.json(parts)["members"]):
                    key = (member["kind"], member["digest"])
                    self.locations[key] = parts
                    suffix = "/record" if "record" in member else "/fields"
                    self.member_pointers[key] = (
                        "/" + self.aliases[parts] + f"/members/{index}" + suffix
                    )
        self.root_parts = self.locations[root_key]
        if self.kind == "cpu":
            protocol_key = (
                type(self.protocol).__module__ + ".StudyProtocol",
                record_digest(self.protocol),
            )
        else:
            field = "state" if self.kind == "search" else "plan"
            protocol_key = tuple(original.members[root_key]["fields"][field][1:])
        self.protocol_parts = self.locations[protocol_key]
        self.protocol_pointer = self.member_pointers[protocol_key] + (
            "" if self.kind == "cpu" else "/protocol"
        )
        # Retain restrictions from actual original typed sources, not public card labels.
        self.original_sources = tuple(s.to_dict() for s in self.protocol.sources)
        require(
            all(
                s.restriction in {"TRAIN", "DEVELOPMENT", "REGRESSION", "HIDDEN_EVAL"}
                for s in self.protocol.sources
            ),
            "original source restriction is unknown",
        )
        exact(
            self.resolve(self.protocol_pointer + "/sources"),
            list(self.original_sources),
            "byte-bound original source restriction roster differs",
        )
        if self.kind == "cpu":
            require(
                all(
                    c.source_restriction == "HIDDEN_EVAL"
                    and c.scenario.source.restriction == "HIDDEN_EVAL"
                    for c in self.run.private_cells
                ),
                "original private restriction differs",
            )
        self.offset = self.member_index = self.final_index = 0
        self.roster: Any = None
        self.cards: list[Any] = []
        self.facts = self.original_facts()
        require(self.complete(), "original source incomplete; no completed cards")

    def complete(self) -> bool:
        from evaluation.rmro import experiments

        if self.kind == "cpu":
            return (
                self.run.status == "completed"
                and not self.run.publication_uncertain
                and len(self.run.trials) == len(self.run.plan.trial_roster)
                and tuple(t.id for t in self.run.trials)
                == tuple(t[0] for t in self.run.plan.trial_roster)
            )
        if self.kind == "experiment":
            return (
                self.run.complete_execution
                and all(experiments._arm_complete(a) for a in self.run.arms)
                and experiments._controls_complete(self.run.controls)
            )
        return (
            self.run.state.stop_reason == "complete"
            and self.run.state.stage == "done"
            and experiments._search_complete(self.run)
        )

    def original_facts(self) -> dict[str, Any]:
        from evaluation.rmro.budget import _sum

        facts: dict[str, Any] = {"source_records_completed": 1.0}
        if self.kind != "cpu":
            return facts
        r = self.run
        facts.update(
            required_trials=len(r.plan.trial_roster),
            retained_trials=len(r.trials),
            applied_updates=sum(t.applied_updates for t in r.trials),
            requested_updates=len(r.plan.trial_roster) * r.plan.settings.updates,
            private_cell_count=len(r.private_cells),
            required_private_cells=16,
            overrun_attempts=sum(o.status == "overrun" for o in r.outcomes),
            uncertain_attempts=sum(o.status == "uncertain" for o in r.outcomes),
            not_dispatched_slots=sum(o.status == "not_dispatched" for o in r.outcomes),
            committed_unexecuted_slots=sum(o.status == "not_executed" for o in r.outcomes),
        )
        facts["recorded_applied_updates"] = float(facts["applied_updates"])
        known = _sum(tuple(o.actual for o in r.outcomes if o.status != "not_dispatched"))
        for label, usage in (
            ("settled_actual", r.budget.charged),
            ("known_total_actual", known),
            ("pending", r.budget.pending),
        ):
            for name in (
                "proposals",
                "implementations",
                "retries",
                "branches",
                "rollouts",
                "training_updates",
                "tokens",
                "tool_calls",
                "overhead_units",
                "elapsed_seconds",
                "dollars",
                "peak_memory_bytes",
            ):
                facts[label + "_" + name] = getattr(usage, name)
        # The reporting owner is independently checked against original typed facts.
        for name in (
            "required_trials",
            "retained_trials",
            "applied_updates",
            "requested_updates",
            "private_cell_count",
            "required_private_cells",
            "overrun_attempts",
            "uncertain_attempts",
            "not_dispatched_slots",
            "committed_unexecuted_slots",
        ):
            require(self.summary[name] == facts[name], "summary differs from original counts")
        return facts

    def recheck(self) -> None:
        self.original.reader.recheck()
        require(self.original.reader.files == self.files, "original member set changed")
        require(
            all(self.original.reader.names(p) == names for p, names in self.names.items()),
            "original directory/frontier changed",
        )

    def resolve(self, pointer: str) -> Any:
        """Resolve only against the original pinned reader's exact byte inventory."""
        tokens = [s.replace("~1", "/").replace("~0", "~") for s in pointer.split("/")[1:]]
        parts = next(
            (p for p, alias in self.aliases.items() if tokens and alias == tokens[0]), None
        )
        require(parts is not None, "pointer lacks original byte alias")
        value = self.original.reader.json(parts)
        for token in tokens[1:]:
            value = value[int(token)] if type(value) is list else value[token]
        return value

    def expected_observations(self, panel: str) -> tuple[Any, ...]:
        from evaluation.decision_process_cards import Observation

        prefix = "/" + self.aliases[self.summary_parts]
        result = []
        if panel == "rmro_execution":
            key = "status" if self.kind == "cpu" else "complete_execution"
            result.append(
                Observation(
                    "source_records_completed",
                    1.0,
                    "Boolean_recorded_status_indicator",
                    prefix + "/" + key,
                )
            )
        elif panel == "rmro_cpu_updates":
            result.append(
                Observation(
                    "recorded_applied_updates",
                    self.facts["recorded_applied_updates"],
                    "updates",
                    prefix + "/applied_updates",
                )
            )
        if self.kind == "cpu":
            for ledger in ("settled_actual", "known_total_actual", "pending"):
                for name in self.summary[ledger]:
                    unit = (
                        "seconds"
                        if name == "elapsed_seconds"
                        else (
                            "dollars"
                            if name == "dollars"
                            else "bytes" if name == "peak_memory_bytes" else "resource_count"
                        )
                    )
                    metric = ledger + "_" + name
                    result.append(
                        Observation(
                            metric, self.facts[metric], unit, prefix + "/" + ledger + "/" + name
                        )
                    )
            for name in (
                "required_trials",
                "retained_trials",
                "applied_updates",
                "requested_updates",
                "private_cell_count",
                "required_private_cells",
                "overrun_attempts",
                "uncertain_attempts",
                "not_dispatched_slots",
                "committed_unexecuted_slots",
            ):
                result.append(Observation(name, self.facts[name], "count", prefix + "/" + name))
        return tuple(result)

    def check_semantic_entries(self, card: Any, claim: Any) -> None:
        """Minimum independent restriction/unknown/decision contract for our root claims."""
        entries = {(f.field_id, e.key): e for f in card.fields for e in f.entries}
        summary = "/" + self.aliases[self.summary_parts]
        scientific = claim.panel == "rmro_reward_improvement"
        updates = claim.panel == "rmro_cpu_updates"
        fact = summary + (
            "/applied_updates"
            if updates
            else "/status" if self.kind == "cpu" else "/complete_execution"
        )
        metric = (
            "independent_behavioral_improvement"
            if scientific
            else "recorded_applied_updates" if updates else "source_records_completed"
        )

        def check(number: int, key: str, text: str, refs: tuple[str, ...] = ()) -> None:
            entry = entries[number, key]
            require(
                entry.description == text
                and entry.source_refs == refs
                and entry.status == ("evidenced" if refs else "missing"),
                "final semantic entry changed: " + str(number) + "/" + key,
            )

        source_pointer = self.protocol_pointer + "/sources"
        exact(
            self.resolve(source_pointer),
            list(self.original_sources),
            "current original restrictions changed",
        )
        check(
            6,
            "splits",
            "Original TRAIN/DEVELOPMENT/HIDDEN_EVAL restrictions stay in private typed evidence.",
            (source_pointer,),
        )
        check(
            15,
            "privacy_boundary",
            "Private restrictions remain intact. This diagnostic projection cannot "
            "enter DEVELOPMENT feedback, selection, replay or L3 history.",
            (source_pointer,),
        )
        check(
            14,
            "enforced_rule",
            "optimizer_input=false; authority_granted=false; no promotion or execution permission.",
            (summary + "/confers_authority",),
        )
        check(
            14,
            "validation_scope",
            "canonical_integrity_and_declaration_bindings_only",
            (summary + "/validation_scope",),
        )
        require(
            self.resolve(summary + "/confers_authority") is False,
            "original source grants authority",
        )
        check(
            5,
            "independence",
            "The current host reviews custody and independence; "
            "JSON integrity cannot establish them.",
        )
        check(
            17,
            "validation",
            "Independent scientific construct validation is missing; host review "
            "validates only this reporting scope.",
        )
        check(
            17,
            "proxy_failures",
            "A recorded status or update count can hold without behavioral gain.",
        )
        check(20, "rule_timing", "Prospective scientific preregistration is not established.")
        check(
            3, "hidden_information_proxy", "No private reasoning or hidden-state proxy is inferred."
        )
        excluded = (
            "Only the named recorded fact is tested. "
            "Scientific preservation, improvement, transfer, "
            "parameter change and promotion are not established."
        )
        check(1, "strongest_excluded_inference", excluded)
        check(16, "stronger_inferences_and_gaps", excluded)
        check(1, "proposition", claim.proposed_claim, () if scientific else (fact,))
        check(17, "intended_property", claim.proposed_claim, () if scientific else (fact,))
        check(
            17,
            "observable_proxy",
            (
                "Independent behavioral improvement is unavailable."
                if scientific
                else "The scalar reports only "
                + metric
                + "; it is not an independent behavioral measurement."
            ),
            () if scientific else (fact,),
        )
        check(20, "metric", metric, () if scientific else (fact,))
        check(
            20,
            "comparator",
            "Exact recorded native fact, not rederived scientific noninferiority.",
            () if scientific else (fact,),
        )
        check(
            2,
            "changed_component",
            (
                "Recorded applied optimizer updates only; parameter change is unestablished."
                if self.kind == "cpu"
                else "Authored fixed-policy selection; no observed parameter update."
            ),
            (summary + ("/applied_updates" if self.kind == "cpu" else "/kind"),),
        )
        check(
            11,
            "weight_changes",
            (
                "Applied update counts do not establish changed parameter values."
                if self.kind == "cpu"
                else "Finite selection records no optimizer steps."
            ),
            (summary + ("/applied_updates" if self.kind == "cpu" else "/kind"),),
        )
        if scientific:
            check(20, "decision_rule", "No scientific inference is attempted.")
            check(
                20,
                "disconfirming_result",
                "Matched independent behavior that fails the predeclared criterion "
                "would disconfirm improvement.",
            )
        elif updates:
            require(self.facts["applied_updates"] > 0, "original update count is unavailable")
            check(
                20,
                "decision_rule",
                "Strict scalar greater than 0.0; the scalar is the recorded "
                "applied-update count. Zero contradicts this count claim; missing remains unknown.",
            )
            check(
                20,
                "disconfirming_result",
                "Zero applied updates contradicts the update-count claim; independent "
                "behavior can remain unavailable.",
            )
        else:
            require(self.complete(), "original completed-status fact is unavailable")
            check(
                20,
                "decision_rule",
                "Strict scalar greater than 0.5; Boolean status = 1 only for the exact "
                "available status, 0 for another available status, None for missing.",
            )
            check(
                20,
                "disconfirming_result",
                "Any different available recorded status contradicts this exact status "
                "fact; missing is not zero.",
            )

    def __call__(self, packet: dict[str, Any]) -> bool:
        try:
            self.check(packet)
        except (ValueError, KeyError, TypeError, IndexError, AttributeError):
            return False
        return True

    def check(self, packet: dict[str, Any]) -> None:
        from evaluation.decision_process_cards import (
            FIELD_DETAILS,
            DecisionProcessCard,
            MetricComparison,
            card_json,
        )
        from evaluation.rmro.records import record_digest

        self.recheck()
        purpose = packet.get("purpose") if type(packet) is dict else None
        if purpose == "rmro_card_source_manifest":
            require(self.member_index == self.final_index == 0, "late/repeated manifest")
            page = self.paths[self.offset : self.offset + 128]
            require(bool(page), "extra manifest page")
            expected = dict(
                self.common,
                purpose=purpose,
                offset=self.offset,
                members=[
                    dict(
                        artifact=self.aliases[p],
                        path=list(p),
                        sha256=self.files[p][1],
                        bytes=self.files[p][0][2],
                    )
                    for p in page
                ],
            )
            exact(packet, expected, "source manifest differs from original")
            self.offset += len(page)
            return
        require(self.offset == len(self.paths), "source manifest coverage incomplete")
        if purpose == "rmro_card_source_member":
            require(
                self.final_index == 0 and self.member_index < len(self.paths),
                "late/extra source member",
            )
            parts = self.paths[self.member_index]
            raw = self.original.reader.read(parts)
            expected = dict(
                self.common,
                purpose=purpose,
                index=self.member_index,
                member=dict(
                    artifact=self.aliases[parts], path=list(parts), sha256=self.files[parts][1]
                ),
                content_base64=base64.b64encode(raw).decode("ascii"),
            )
            exact(packet, expected, "source member bytes/order differ from original")
            self.member_index += 1
            return
        require(purpose == "rmro_card_final", "unknown card review purpose")
        require(
            self.member_index == len(self.paths) and self.final_index < len(self.claims),
            "source member coverage incomplete or extra final card",
        )
        require(
            set(packet) == set(self.common) | {"purpose", "index", "card", "card_roster"},
            "final packet fields differ",
        )
        exact({k: packet[k] for k in self.common}, self.common, "final source context changed")
        require(
            type(packet["index"]) is int and packet["index"] == self.final_index,
            "final card order changed",
        )
        card = DecisionProcessCard.from_dict(packet["card"])
        claim = self.claims[self.final_index]
        require(card.claim == claim, "final claim differs from exact operator claim")
        require(
            card.optimizer_input is False and card.authority_granted is False,
            "card claims authority",
        )
        require(
            tuple(tuple(e.key for e in f.entries) for f in card.fields) == FIELD_DETAILS,
            "canonical field/detail roster changed",
        )
        self.check_semantic_entries(card, claim)
        expected_binding = dict(
            schema_version="decision-process-source-v1",
            training_eligibility="DEVELOPMENT",
            configuration_digest=record_digest(self.protocol),
            suite_sha256=self.files[("manifest.json",)][1],
            protocol_sha256=self.files[self.protocol_parts][1],
            panel=claim.panel,
            evidence_scope="native_rmro_diagnostic_only",
            artifact=self.aliases[self.root_parts],
            artifact_sha256=self.files[self.root_parts][1],
            source_object_digest=self.original.snapshot.graph_digest,
            status="completed",
            measurements_artifact=self.aliases[self.summary_parts],
            measurements_sha256=self.files[self.summary_parts][1],
        )
        exact(card.source.to_dict(), expected_binding, "card source binding differs from original")
        require(
            card.evidence.optimizer_steps
            == (0 if self.kind != "cpu" else self.facts["applied_updates"]),
            "card optimizer count differs from original",
        )
        require(
            card.evidence.reward_driven_weight_update is (False if self.kind != "cpu" else None)
            and card.evidence.controller_updates is None
            and card.evidence.prerequisites == (),
            "unsupported scientific prerequisite supplied",
        )
        scientific = claim.panel == "rmro_reward_improvement"
        expected_observations = self.expected_observations(claim.panel)
        require(
            card.evidence.observations == expected_observations,
            "card omitted/changed original observations, units or pointers",
        )
        if scientific:
            require(
                card.evidence.comparisons == () and card.evidence_status == "inconclusive",
                "unsupported reward improvement conclusion",
            )
        else:
            metric = (
                "recorded_applied_updates"
                if claim.panel == "rmro_cpu_updates"
                else "source_records_completed"
            )
            expected_comp = MetricComparison(
                metric,
                "exact native recorded fact",
                "greater",
                self.facts[metric],
                0.0 if claim.panel == "rmro_cpu_updates" else 0.5,
                expected_observations[0].source_pointer,
            )
            require(
                card.evidence.comparisons == (expected_comp,),
                "mechanical rule differs from original fact",
            )
            require(card.evidence_status == "supported", "mechanical fact was not supported")
        for observation in card.evidence.observations:
            require(
                observation.name in self.facts
                and observation.value == self.facts[observation.name],
                "observation not independently derived from original",
            )
            self.resolve(observation.source_pointer)
        for comparison in card.evidence.comparisons:
            self.resolve(comparison.source_pointer)
        for field in card.fields:
            for entry in field.entries:
                for pointer in entry.source_refs:
                    self.resolve(pointer)
        roster = packet["card_roster"]
        require(
            type(roster) is list and len(roster) == len(self.claims), "final roster size changed"
        )
        require(
            [r["claim_id"] for r in roster] == [c.claim_id for c in self.claims]
            and all(set(r) == {"claim_id", "sha256"} for r in roster),
            "final claim roster changed",
        )
        require(
            roster[self.final_index]["sha256"] == digest(card_json(card).encode()),
            "final canonical card bytes mismatch",
        )
        if self.roster is None:
            self.roster = deepcopy(roster)
        exact(roster, self.roster, "whole-request final roster changed")
        self.cards.append(card)
        self.final_index += 1

    def finish(self) -> None:
        self.recheck()
        require(
            self.offset == self.member_index == len(self.paths)
            and self.final_index == len(self.claims),
            "source/final coverage incomplete",
        )


def issue(original: Any, root: Path, label: str, observed: Any) -> None:
    from evaluation.decision_process_cards import ClaimSpec, DecisionProcessCard
    from evaluation.rmro.cards import write_rmro_cards

    kind = original.snapshot.kind
    execution = ClaimSpec(
        claim_id=label + "-execution",
        stage_id=kind,
        panel="rmro_execution",
        proposed_claim="The source recorded completed execution.",
        tier="GEPA_DIAGNOSTIC",
        mechanism="non_rl_evaluation",
        kind="metric_comparison",
    )
    claims: tuple[ClaimSpec, ...] = (execution,)
    if kind == "cpu":
        claims += (
            ClaimSpec(
                claim_id="cpu-updates",
                stage_id="cpu",
                panel="rmro_cpu_updates",
                proposed_claim="The source recorded applied updates greater than zero.",
                tier="GEPA_DIAGNOSTIC",
                mechanism="non_rl_evaluation",
                kind="metric_comparison",
            ),
            ClaimSpec(
                claim_id="cpu-improvement-unknown",
                stage_id="cpu",
                panel="rmro_reward_improvement",
                proposed_claim="The source establishes reward-driven behavioral improvement.",
                tier="GEPA_DIAGNOSTIC",
                mechanism="reward_driven",
                kind="reward_improvement",
            ),
        )
    reviewer = OriginalCardReview(original, claims, observed)
    destination = root / (label + "-cards")
    returned = write_rmro_cards(
        original.reader.path, destination, claims=claims, authenticate=reviewer, enabled=True
    )
    reviewer.finish()
    require(
        type(returned) is tuple and tuple(returned) == tuple(reviewer.cards),
        "issuer return differs from reviewed final cards",
    )
    returned_cards = cast(tuple[DecisionProcessCard, ...], returned)
    save(
        root / (label + "-card-outcome.json"),
        {
            "claim_ids": [c.claim.claim_id for c in returned_cards],
            "evidence_statuses": [c.evidence_status for c in returned_cards],
            "source_graph_digest": original.snapshot.graph_digest,
            "scientific_gain_established": False,
        },
    )


def main(argv: list[str]) -> int:
    global REPOSITORY

    # Exact disablement precedes parsing, path conversion, project/optional imports and I/O.
    if "--enabled" not in argv:
        return 0
    if DRAFT_ONLY:
        print("UNEXECUTED DRAFT: controller release required", file=sys.stderr)
        return 2
    REPOSITORY = Path(__file__).resolve().parents[3]
    parser = argparse.ArgumentParser()
    parser.add_argument("--enabled", action="store_true")
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args(argv)
    os.umask(0o077)
    require(EXPECTED_EXECUTABLE_PIN != "UNRELEASED", "no reviewed executable pin")
    require(Path.cwd() == REPOSITORY, "example must run from pinned repository")
    tracked = subprocess.check_output(["git", "ls-files", "-z"], cwd=REPOSITORY).split(b"\0")
    sources = {
        os.fsdecode(p): digest((REPOSITORY / os.fsdecode(p)).read_bytes())
        for p in tracked
        if p and os.fsdecode(p) != SOURCE_PIN_EXCLUSION and (REPOSITORY / os.fsdecode(p)).is_file()
    }
    require(
        digest(json.dumps(sources, sort_keys=True, separators=(",", ":")).encode())
        == EXPECTED_EXECUTABLE_PIN,
        "actual source differs from reviewed release",
    )
    from evaluation.rmro import artifact_io as io
    from evaluation.rmro import artifact_store as store
    from evaluation.rmro import artifacts, cpu
    from tests.test_rmro_cpu import assert_matched_native_resume, cpu_budget, fixture

    root = args.output_root.absolute()
    descriptor = io.create(root)
    os.close(descriptor)
    require(
        os.environ.get("PYTHONVERBOSE") == "1" and os.environ.get("PYTHONNOUSERSITE") == "1",
        "source qualification requires the sanitized provenance supervisor",
    )
    loaded_project_provenance(root, "before-effects", sources)
    originals = []
    started = time.monotonic()
    try:
        for axis in ("reward", "trajectory"):
            originals.append(run_roster(root, axis, sources))
        with hard_stage(root, "current-host", 3600):
            fixture_root = root / "cpu-inputs"
            os.mkdir(fixture_root, 0o700)
            # Callback closure is installed now; no source/approval file selects it.
            holder: dict[str, CurrentCPUReview] = {}

            def current_review(packet: dict[str, Any]) -> bool:
                return "reviewer" in holder and holder["reviewer"](packet) is True

            protocol, implementations, host, calls = fixture(
                fixture_root,
                review=current_review,
                budget=cpu_budget(elapsed_seconds=1800.0, confirmation_seconds=300.0),
            )
            pair = json.loads((fixture_root / "operator-pairs.jsonl").read_text())
            pair["metadata"] = {"training_eligibility": "TRAIN"}
            payload = (json.dumps(pair, sort_keys=True) + "\n").encode()
            reviewer = CurrentCPUReview(protocol, implementations, host, payload, root / "cpu")
            holder["reviewer"] = reviewer
            current_host = reviewer.bind_factories(host)
            run = cpu.run_cpu_trials(
                protocol, implementations, current_host, output_dir=root / "cpu", enabled=True
            )
            require(run is not None, "CPU did not return")
            run = cast(cpu.CPURun, run)
            save(
                root / "cpu-observed.json",
                {
                    "status": run.status,
                    "stop_reason": run.stop_reason,
                    "trials": len(run.trials),
                    "applied_updates": sum(t.applied_updates for t in run.trials),
                    "private_cells": len(run.private_cells),
                    "semantic_digest": run.semantic_digest,
                    "unsupported_implementations": len(run.unsupported),
                    "private_statuses": dict(Counter(c.status for c in run.private_cells)),
                    "accepted_review_purposes": dict(reviewer.accepted),
                    "rejected_review_purposes": dict(reviewer.rejected),
                    "scientific_gain_established": False,
                },
            )
            require(
                run.status == "completed"
                and len(run.trials) == 24
                and sum(t.applied_updates for t in run.trials) == 48
                and len(run.private_cells) == 16,
                "CPU qualification unavailable",
            )
            require(
                all(t.initial_checksum == reviewer.initialized[t.seed] for t in run.trials),
                "CPU trial initialization differs from current original backend",
            )
            require(
                reviewer.effect_index == len(reviewer.effects)
                and reviewer.private_index == 16
                and reviewer.feedback_index == len(reviewer.feedback)
                and reviewer.dataset_calls == calls.count("dataset") == 1,
                "current CPU review coverage incomplete",
            )
            # Existing exact native state/lineage helper; actual data, no new optimizer.
            require(
                len(assert_matched_native_resume(run, root / "cpu")) == 4,
                "actual same-arm resume qualification unavailable",
            )
            original_cpu = store.ReadRun(root / "cpu")
            originals.append(original_cpu)
            same_cpu_evidence(original_cpu.snapshot.run, run)
            save(
                root / "cpu-publication-boundaries.json",
                {
                    "saved_observation_boundary": original_cpu.snapshot.run.observation_boundary,
                    "saved_elapsed_seconds": original_cpu.snapshot.run.elapsed_seconds,
                    "returned_observation_boundary": run.observation_boundary,
                    "returned_elapsed_seconds": run.elapsed_seconds,
                    "timings_overlap_do_not_add": True,
                },
            )
            first = artifacts.run_offline(
                profile="smoke-v1",
                seed=7,
                max_dispatches=3,
                output_dir=root / "paused",
                enabled=True,
            )
            require(first is not None and first.run.state.stop_reason == "paused", "not paused")
            first = cast(artifacts.ArtifactRun, first)
            continued = artifacts.resume_run(
                root / "paused",
                host=first.run,
                max_dispatches=3,
                expected_seed=7,
                expected_budget=first.run.state.protocol.budget,
                enabled=True,
            )
            require(
                continued is not None
                and cast(store.ArtifactSnapshot, continued.snapshot).sequence
                > cast(store.ArtifactSnapshot, first.snapshot).sequence,
                "current live continuation did not append",
            )
            continued = cast(artifacts.ArtifactRun, continued)
            save(
                root / "live-resume-observed.json",
                {
                    "before_sequence": cast(store.ArtifactSnapshot, first.snapshot).sequence,
                    "after_sequence": cast(store.ArtifactSnapshot, continued.snapshot).sequence,
                    "semantic_digest": continued.run.semantic_digest,
                    "stop_reason": continued.run.state.stop_reason,
                    "captures": len(continued.run.captures),
                    "batches": len(continued.run.batches),
                },
            )
            for original in originals:
                label = (
                    original.snapshot.run.plan.axis
                    if original.snapshot.kind == "experiment"
                    else "cpu"
                )
                report = artifacts.generate_report(
                    original.reader.path,
                    output_dir=root / (label + "-report"),
                    expected_seed=original.header["seed"],
                    expected_budget=original.snapshot.run.plan.protocol.budget,
                    enabled=True,
                )
                require(
                    report is not None and report.summary["confers_authority"] is False,
                    "redacted report unavailable",
                )
                issue(original, root, label, original.snapshot.run if label != "cpu" else run)
        loaded_project_provenance(root, "after-effects", sources)
        save(
            root / "driver-result.json",
            {
                "status": "completed_mechanical_qualification",
                "scientific_gain_established": False,
                "elapsed_seconds": time.monotonic() - started,
                "source_pin": EXPECTED_EXECUTABLE_PIN,
                "utc": datetime.now(timezone.utc).isoformat(),
            },
        )
        return 0
    except BaseException as error:
        save(
            root / "driver-failure.json",
            {
                "status": "qualification_failed_or_unavailable",
                "error_class": type(error).__name__,
                "elapsed_seconds": time.monotonic() - started,
                "retain_all_evidence_no_retry": True,
            },
        )
        raise
    finally:
        for original in originals:
            original.close()


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

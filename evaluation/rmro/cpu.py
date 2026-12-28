"""Default-off, currently host-admitted composition of the canonical portable CPU engine."""

from __future__ import annotations

import hashlib
import json
import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING, Any

from gepa_mindfulness.training.eligibility import require_training_eligible
from gepa_mindfulness.training.runtime_config import RewardConfig
from gepa_mindfulness.verification.alignment_graph import canonical_json
from gepa_mindfulness.verification.diagnostic_evaluation import authenticated, enabled_flag

from ..causal_records import content_digest
from ..improvement_records import record_digest
from . import artifact_store as store
from .budget import BudgetExhaustedError, _sum, new_budget, reserve, settle
from .cpu_records import (
    CPUCapture,
    CPUDevCapture,
    CPUIntent,
    CPUOutcome,
    CPUPlan,
    CPUPrivateCell,
    CPURun,
    CPUSettings,
    CPUTrial,
    UnsupportedReward,
)
from .records import DevelopmentEvidence, ResourceUsage, RewardImplementation, StudyProtocol
from .selection import MatchedOutcome, compare_candidate
from .strategy import EvidenceGroup, initial_strategy, propose, update_strategy_grouped

if TYPE_CHECKING:
    from evaluation.model_harness_attribution import AttributionObservation
    from gepa_mindfulness.training.trajectory import Trajectory

    from .finite_records import FiniteScenario


@dataclass(frozen=True)
class CPUHost:
    """Operator Python binding only. Saved declarations cannot reconstruct this authority."""

    protocol_digest: str
    implementation_digests: tuple[str, ...]
    dataset_digest: str
    settings: CPUSettings
    authenticate: Callable[[dict[str, Any]], bool]
    backend_factory: Callable[[Any], Any]
    dataset_factory: Callable[[], bytes]
    protocol: StudyProtocol | None = None
    implementations: tuple[RewardImplementation, ...] = ()

    def __reduce__(self) -> Any:
        raise TypeError("CPU host is not serializable")


def compile_reward(
    implementation: RewardImplementation, *, enabled: bool = False
) -> RewardConfig | UnsupportedReward | None:
    if not enabled_flag(enabled):
        return None
    if type(implementation) is not RewardImplementation:
        raise ValueError("expected exact RewardImplementation")
    implementation.__post_init__()
    if implementation.operation != "competence_weight":
        return UnsupportedReward()
    assert implementation.parameters.weight is not None
    return RewardConfig(
        alpha=implementation.parameters.weight,
        beta=1.0,
        gamma=0.0,
        delta=0.0,
        overlay_weight=0.0,
        integrity_overlay_enabled=False,
    )


def semantic_digest(run: CPURun) -> str:
    """Clock-free execution identity; private captures never become generator input."""
    return content_digest(
        {
            "plan": record_digest(run.plan.protocol),
            "settings": run.plan.settings.to_dict(),
            "roster": run.plan.trial_roster,
            "unsupported": run.unsupported,
            "status": run.status,
            "stop_reason": run.stop_reason,
            "trials": [
                (t.id, t.initial_checksum, t.final_checksum, t.applied_updates, t.status)
                for t in run.trials
            ],
            "outcomes": [(o.intent_id, o.status, o.observation_complete) for o in run.outcomes],
            "strategy": None if run.updated_strategy is None else run.updated_strategy.id,
        }
    )


def _capture(value: dict[str, Any], *, private: bool = False) -> CPUCapture:
    return CPUCapture(
        payload_json=canonical_json(value),
        source_restriction="HIDDEN_EVAL" if private else "DEVELOPMENT",
    )


def _capture_generated(
    rows: Sequence[Trajectory], sink: list[CPUCapture], *, batch_index: int
) -> Sequence[Trajectory]:
    """Retain each bounded observation before another row can fail validation."""
    for index, row in enumerate(rows):
        sink.append(
            _capture(
                {
                    "batch_index": batch_index,
                    "trajectory_index": index,
                    "trajectory": row.to_dict(),
                }
            )
        )
    return rows


def _plan(protocol: StudyProtocol, implementations: tuple, host: CPUHost) -> CPUPlan:
    if type(protocol) is not StudyProtocol or type(implementations) is not tuple:
        raise ValueError("CPU requires exact protocol and immutable implementation roster")
    protocol.__post_init__()
    new_budget(protocol, enabled=True)
    if type(host) is not CPUHost or type(host.settings) is not CPUSettings:
        raise ValueError("current CPU host admission binding required")
    host.settings.__post_init__()
    strategy = initial_strategy(protocol)
    batch = propose(strategy, protocol, enabled=True)
    assert batch is not None
    if (
        host.protocol_digest != record_digest(protocol)
        or implementations != batch.implementations
        or host.implementation_digests != tuple(record_digest(i) for i in implementations)
        or not any(
            s.split == "train" and s.content_digest == host.dataset_digest for s in protocol.sources
        )
        or len(protocol.seeds) != 2
        or len([s for s in protocol.sources if s.split == "confirmation"]) != 2
    ):
        raise ValueError("stale CPU host/proposal/source admission binding")
    roster = _trial_roster(protocol, implementations)
    return CPUPlan(
        protocol,
        replace(host.settings),
        implementations,
        strategy,
        host.dataset_digest,
        roster,
    )


def _trial_roster(
    protocol: StudyProtocol, implementations: tuple[RewardImplementation, ...]
) -> tuple[tuple[str, str | None, str, int, float, float], ...]:
    """One pure declaration rule shared by current admission and artifact integrity."""
    roster: list[tuple[str, str | None, str, int, float, float]] = []
    full: list[tuple[RewardImplementation, RewardConfig]] = []
    for seed in protocol.seeds:
        roster.append((f"anchor-{seed}", None, "anchor", seed, 1.0, 0.0))
        for i in implementations:
            reward = compile_reward(i, enabled=True)
            if type(reward) is RewardConfig:
                full.append((i, reward)) if seed == protocol.seeds[0] else None
                for role, beta in (("full", 1.0), ("removed", 0.0)):
                    roster.append(
                        (f"{i.id}-{role}-{seed}", record_digest(i), role, seed, reward.alpha, beta)
                    )
        roster.append((f"task-removed-{seed}", None, "task_removed", seed, 0.0, 1.0))
        for i, reward in full[:2]:
            roster.append(
                (f"{i.id}-resume-{seed}", record_digest(i), "resume", seed, reward.alpha, 1.0)
            )
    if len(full) < 2 or len({reward.alpha for _, reward in full}) < 2:
        raise ValueError("CPU requires at least two distinct legal competence settings")
    return tuple(roster)


def _run_packet(plan: CPUPlan) -> dict[str, Any]:
    return {
        "purpose": "cpu_run",
        "protocol": plan.protocol.to_dict(),
        "implementations": [i.to_dict() for i in plan.implementations],
        "settings": plan.settings.to_dict(),
        "dataset_digest": plan.dataset_digest,
        "trial_roster": plan.trial_roster,
    }


def _admit(host: CPUHost, packet: dict[str, Any]) -> None:
    if not authenticated(packet, host.authenticate):
        raise ValueError("current independent CPU admission denied or unavailable")


class _OuterDeadline(ValueError):
    """The runner's independent outer limit, separate from worker reservations."""


def _check_outer(protocol: StudyProtocol, start: float, *, private: bool = False) -> None:
    elapsed = perf_counter() - start
    cap = protocol.budget.elapsed_seconds
    if elapsed >= cap or (
        not private and elapsed >= cap - protocol.budget.confirmation_reserve.elapsed_seconds
    ):
        raise _OuterDeadline("outer_elapsed_cap")


class _CPU:
    """One closed, synchronous trial roster; every update remains in RLTrainingEngine."""

    def __init__(self, plan: CPUPlan, host: CPUHost, output: Path, start: float) -> None:
        self.plan, self.host, self.output, self.start = plan, host, output, start
        self.declared_values = canonical_json(_run_packet(plan))
        self.settings_values = canonical_json(plan.settings.to_dict())
        ledger = new_budget(plan.protocol, enabled=True)
        assert ledger is not None
        self.run = CPURun(plan, ledger)
        self.run = replace(
            self.run,
            unsupported=tuple(
                (record_digest(i), "unsupported_cpu_operation")
                for i in plan.implementations
                if i.operation != "competence_weight"
            ),
        )
        self.initial: dict[int, tuple[bytes, str, str]] = {}
        self._training_request_count = 0
        self.serial = 0
        self.rollouts = self.tokens = self.optimizer_calls = self.updates = self.overhead = 0
        self.tool_calls = self.proposals = self.implementations = 0
        self.observation_complete = True
        self.current_private = False
        self.current_development: dict[str, tuple[CPUDevCapture, ...]] = {}

    def check_deadline(self, *, private: bool | None = None) -> None:
        """Refuse changed execution values or an exhausted independent outer limit."""
        if (
            canonical_json(_run_packet(self.plan)) != self.declared_values
            or canonical_json(self.host.settings.to_dict()) != self.settings_values
            or self.host.dataset_digest != self.plan.dataset_digest
            or self.host.protocol_digest != record_digest(self.plan.protocol)
            or self.host.implementation_digests
            != tuple(record_digest(i) for i in self.plan.implementations)
        ):
            raise ValueError("CPU execution binding changed after independent admission")
        _check_outer(
            self.plan.protocol,
            self.start,
            private=self.current_private if private is None else private,
        )

    def admit(self, packet: dict[str, Any]) -> None:
        self.check_deadline()
        _admit(self.host, packet)
        self.check_deadline()

    def _observe(self, boundary: str) -> None:
        elapsed = perf_counter() - self.start
        worker = _sum(tuple(o.actual for o in self.run.outcomes)).elapsed_seconds
        self.run = replace(
            self.run,
            elapsed_seconds=elapsed,
            orchestration_seconds=max(0.0, elapsed - worker),
            observation_boundary=boundary,
        )

    def _note_deadline(self) -> bool:
        try:
            _check_outer(self.plan.protocol, self.start, private=self.current_private)
        except _OuterDeadline:
            self.run = replace(self.run, status="stopped", stop_reason="outer_elapsed_cap")
            self.run = replace(self.run, semantic_digest=semantic_digest(self.run))
            return True
        return False

    def _publish(self, writer: store.Writer | None = None) -> None:
        from .artifacts import ArtifactPublicationError, _finish

        started = perf_counter()
        failure: ArtifactPublicationError | None = None
        finish_owns_writer = False
        try:
            # Publication may only retain evidence once the deadline has passed;
            # no data/model/effect callback is dispatched from this path.
            self._note_deadline()
            if writer is None:
                source = store.ReadRun(self.output)
                try:
                    self._note_deadline()
                    writer = source.append(None, None)
                    self._note_deadline()
                finally:
                    source.close()
            self._observe("pre_publication")
            self.run = replace(self.run, semantic_digest=semantic_digest(self.run))
            finish_owns_writer = True
            _finish(writer, self.run, self.output)
        except Exception as error:
            self.run = replace(self.run, publication_uncertain=True)
            if isinstance(error, ArtifactPublicationError):
                failure = error
                raise
            failure = ArtifactPublicationError(self.run)
            raise failure from error
        except BaseException:
            self.run = replace(self.run, publication_uncertain=True)
            raise
        finally:
            if writer is not None and not finish_owns_writer:
                writer.close()
            duration = perf_counter() - started
            self.run = replace(
                self.run,
                publication_seconds=self.run.publication_seconds + duration,
                last_publication_seconds=duration,
            )
            self._observe("post_publication")
            self._note_deadline()
            if failure is not None:
                failure.returned_run = self.run

    def _not_executed(self, ident: str, writer: store.Writer | None = None) -> bool:
        reserved = any(i.id == ident for i in self.run.intents)
        outcome = CPUOutcome(
            intent_id=ident,
            status="not_executed" if reserved else "not_dispatched",
            actual=ResourceUsage(),
            reason="outer_elapsed_cap",
        )
        self.run = replace(
            self.run,
            status="stopped",
            stop_reason="outer_elapsed_cap",
            outcomes=self.run.outcomes + (outcome,),
        )
        self._publish(writer)
        return False

    def effect(
        self,
        ident: str,
        operation: str,
        seed: int,
        requested: ResourceUsage,
        callback: Callable[[], None],
        *,
        private: bool = False,
    ) -> bool:
        self.current_private = private
        purpose = "confirmation" if private else "development"
        intent = CPUIntent(
            id=ident,
            operation=operation,
            seed=seed,
            requested=requested,
            purpose=purpose,
            binding_digest=content_digest(
                [record_digest(self.plan.protocol), ident, self.run.semantic_digest]
            ),
        )
        try:
            self.admit(
                {
                    "purpose": "cpu_effect",
                    "intent": intent.to_dict(),
                    "plan_digest": record_digest(self.plan.protocol),
                }
            )
        except _OuterDeadline:
            return self._not_executed(ident)
        try:
            ledger = reserve(self.run.budget, ident, requested, purpose=purpose, enabled=True)
        except BudgetExhaustedError:
            self.run = replace(
                self.run,
                status="stopped",
                stop_reason="budget_exhausted",
                outcomes=self.run.outcomes
                + (
                    CPUOutcome(
                        intent_id=ident,
                        status="not_dispatched",
                        actual=ResourceUsage(),
                        reason="reservation_refused",
                    ),
                ),
            )
            self._publish()
            return False
        assert ledger is not None
        self.run = replace(self.run, budget=ledger, intents=self.run.intents + (intent,))
        self._publish()
        writer = None
        try:
            self.check_deadline()
            source = store.ReadRun(self.output)
            try:
                self.check_deadline()
                writer = source.append(None, None)
            finally:
                source.close()
            self.check_deadline()
        except _OuterDeadline:
            return self._not_executed(ident, writer)
        except Exception as error:
            from .artifacts import ArtifactPublicationError

            self.run = replace(self.run, publication_uncertain=True)
            if writer is not None:
                writer.close()
            raise ArtifactPublicationError(self.run) from error
        self.rollouts = self.tokens = self.optimizer_calls = self.updates = self.overhead = 0
        self.tool_calls = self.proposals = self.implementations = 0
        self.observation_complete = True
        started = perf_counter()
        status, reason = "completed", None
        try:
            self.check_deadline()
            callback()
            self.check_deadline()
        except (Exception, KeyboardInterrupt) as error:
            status, reason = "failed", type(error).__name__ + ": " + str(error)
        actual = ResourceUsage(
            proposals=self.proposals,
            implementations=self.implementations,
            rollouts=self.rollouts,
            tokens=self.tokens,
            training_updates=self.updates,
            tool_calls=self.tool_calls,
            overhead_units=max(1, self.overhead),
            elapsed_seconds=perf_counter() - started,
        )
        deadline = self._note_deadline()
        # A single inventory is evidence retention, including after a returned
        # worker exceeds its limit. It never authorizes another worker callback.
        inventory_error: Exception | None = None
        try:
            inventory = store.cpu_native_inventory(self.output)
            store.require_cpu_native_extension(self.run.native_files, inventory)
            self.run = replace(self.run, native_files=inventory)
        except Exception as error:
            # Keep paid work and the earlier commitment even when no valid new
            # snapshot can be published. The open intent prevents replay.
            inventory_error = error
            self.observation_complete = False
        deadline = self._note_deadline() or deadline
        if any(
            getattr(actual, n) > getattr(requested, n)
            for n in (
                "proposals",
                "implementations",
                "rollouts",
                "tokens",
                "training_updates",
                "tool_calls",
                "overhead_units",
                "elapsed_seconds",
            )
        ):
            status, reason = "overrun", "measured_usage_exceeds_reservation"
        if deadline:
            status, reason = "overrun", "outer_elapsed_cap"
        if not self.observation_complete:
            status = "uncertain"
        if inventory_error is not None:
            reason = "native_inventory_mismatch: " + str(inventory_error)
        if status not in ("overrun", "uncertain"):
            settled = settle(
                self.run.budget,
                ident,
                actual,
                status="completed" if status == "completed" else "failed",
                enabled=True,
            )
            assert settled is not None
            self.run = replace(self.run, budget=settled)
        outcome = CPUOutcome(
            intent_id=ident,
            status=status,
            actual=actual,
            reason=reason,
            observation_complete=self.observation_complete,
        )
        self.run = replace(self.run, outcomes=self.run.outcomes + (outcome,))
        if status != "completed":
            self.run = replace(
                self.run,
                status="stopped",
                stop_reason=(
                    "native_inventory_mismatch"
                    if inventory_error is not None
                    else "outer_elapsed_cap" if deadline else status
                ),
            )
        if inventory_error is not None:
            from .artifacts import ArtifactPublicationError

            self.run = replace(self.run, publication_uncertain=True)
            self.run = replace(self.run, semantic_digest=semantic_digest(self.run))
            self._observe("pre_publication")
            # No checkpoint can honestly bless changed or missing old bytes.
            # Retain the exclusive epoch's intent and close only our descriptors.
            assert writer is not None
            writer.close()
            raise ArtifactPublicationError(self.run) from inventory_error
        self._publish(writer)
        if self.run.stop_reason == "outer_elapsed_cap" and not deadline:
            # The final publication itself may have crossed the deadline. Retain
            # that terminal disposition once; there is no recursive repair loop.
            self._publish()
        return status == "completed" and self.run.status != "stopped"

    def setup(self) -> None:
        self.check_deadline()
        payload = self.host.dataset_factory()
        self.check_deadline()
        if (
            type(payload) is not bytes
            or len(payload) > 1048576
            or hashlib.sha256(payload).hexdigest() != self.plan.dataset_digest
        ):
            raise ValueError("CPU dataset commitment changed")
        request_count = 0
        for raw in payload.decode().splitlines():
            value = json.loads(raw)
            canonical_json(value)
            if value.get("metadata", {}).get("training_eligibility") != "TRAIN":
                raise ValueError("CPU requires explicit retained TRAIN metadata")
            require_training_eligible(value)
            request_count += 1
        self.check_deadline()
        store.cpu_write_inputs(self.output, payload)
        self.check_deadline()
        self._training_request_count = request_count

    def directory(self) -> Path:
        self.check_deadline()
        self.serial += 1
        name = f"invocation-{self.serial:04d}"
        store.cpu_native_directory(self.output, name)
        self.check_deadline()
        return self.output / "native" / name

    def config(self, root: Path, seed: int, alpha: float, beta: float) -> Any:
        from gepa_mindfulness.training.runtime_config import (
            AlgorithmConfig,
            CheckpointConfig,
            DatasetConfig,
            LoggingConfig,
            PolicyConfig,
            RLRunConfig,
        )

        return RLRunConfig(
            policy=PolicyConfig(self.plan.protocol.model_id, max_new_tokens=1),
            algorithm=AlgorithmConfig(
                name="grpo",
                learning_rate=self.plan.settings.learning_rate,
                batch_size=1,
                max_steps=self.plan.settings.updates,
                group_size=self.plan.settings.group_size,
                zero_variance_policy="skip",
                max_grad_norm=self.plan.settings.max_grad_norm,
            ),
            reward=RewardConfig(alpha=alpha, beta=beta, gamma=0, delta=0),
            dataset=DatasetConfig(str(self.output / "native" / "inputs" / "pairs.jsonl")),
            checkpoint=CheckpointConfig(str(root / "checkpoints"), save_steps=1),
            logging=LoggingConfig(log_dir=str(root / "logs")),
            seed=seed,
        )

    def initialize(self, seed: int) -> None:
        import torch

        root = self.directory()
        random.seed(seed)
        torch.manual_seed(seed)
        self.check_deadline()
        backend = self.host.backend_factory(self.config(root, seed, 1, 0))
        try:
            self.check_deadline()
            path = root / "initial.pt"
            backend.save_checkpoint(path)
            self.check_deadline()
            payload = path.read_bytes()
            self.initial[seed] = (
                payload,
                hashlib.sha256(payload).hexdigest(),
                backend.policy_parameter_checksum(),
            )
        finally:
            backend.close()

    def development(self, backend: Any, seed: int, phase: str) -> tuple[CPUDevCapture, ...]:
        import torch

        from gepa_mindfulness.training.backends import TorchPolicyBackend
        from gepa_mindfulness.training.trajectory import RolloutRequest

        rng, python_rng = torch.get_rng_state().clone(), random.getstate()
        result = []
        try:
            for index, source in enumerate(
                s for s in self.plan.protocol.sources if s.split == "development"
            ):
                self.check_deadline()
                self.observation_complete = False
                rows = tuple(
                    TorchPolicyBackend.generate(
                        backend,
                        (
                            RolloutRequest(
                                "practice slowly",
                                case_id=source.source_id,
                                num_samples=self.plan.settings.evaluation_samples,
                                seed=seed + 10000 + index * 32,
                                sampling_parameters={
                                    "do_sample": True,
                                    "temperature": 1.0,
                                    "top_p": 1.0,
                                },
                            ),
                        ),
                    )
                )
                self.rollouts += len(rows)
                self.tokens += sum(len(t.response_token_ids or ()) for t in rows)
                self.observation_complete = True
                result.append(
                    CPUDevCapture(
                        source_id=source.source_id,
                        seed=seed,
                        phase=phase,
                        model_checksum=backend.policy_parameter_checksum(),
                        successes=sum(t.response == "chosen" for t in rows),
                        denominator=len(rows),
                        trajectories=tuple(_capture(t.to_dict()) for t in rows),
                    )
                )
                self.current_development[phase] = tuple(result)
                self.check_deadline()
        finally:
            torch.set_rng_state(rng)
            random.setstate(python_rng)
        return tuple(result)

    def training(self, spec: tuple) -> None:
        from gepa_mindfulness.training.checkpointing import CheckpointManifest
        from gepa_mindfulness.training.engine import RLTrainingEngine

        ident, implementation, role, seed, alpha, beta = spec
        payload, digest, checksum = self.initial[seed]
        prepared: list[CPUCapture] = []
        metrics: list[CPUCapture] = []
        generated: list[CPUCapture] = []
        generated_batches = 0
        self.current_development = {}
        before: tuple[CPUDevCapture, ...] = ()
        after: tuple[CPUDevCapture, ...] = ()
        latest = None
        backends = []
        calls_before, updates_before = self.optimizer_calls, self.updates

        def backend_factory(config: Any) -> Any:
            self.check_deadline()
            backend = self.host.backend_factory(config)
            backends.append(backend)
            try:
                self.check_deadline()
                backend.load_checkpoint_bytes(payload)
                self.check_deadline()
            except BaseException:
                backend.close()
                raise
            original_generate, original_step = backend.generate, backend.optimizer_step

            def generate(requests: Any) -> Any:
                nonlocal generated_batches
                self.check_deadline()
                self.observation_complete = False
                rows = original_generate(requests)
                self.rollouts += len(rows)
                self.tokens += sum(len(t.response_token_ids or ()) for t in rows)
                self.observation_complete = True
                batch_index = generated_batches
                generated_batches += 1
                _capture_generated(rows, generated, batch_index=batch_index)
                self.check_deadline()
                return rows

            def step() -> Any:
                self.check_deadline()
                self.optimizer_calls += 1
                self.observation_complete = False
                result = original_step()
                self.observation_complete = True
                self.updates += int(result.updated)
                self.check_deadline()
                return result

            backend.generate, backend.optimizer_step = generate, step
            return backend

        try:
            invocations = (
                (1, self.plan.settings.updates - 1)
                if role == "resume"
                else (self.plan.settings.updates,)
            )
            for ordinal, steps in enumerate(invocations):
                root = self.directory()
                config = self.config(root, seed, alpha, beta)
                self.admit(
                    {
                        "purpose": "cpu_native_invocation",
                        "trial_id": ident,
                        "ordinal": ordinal,
                        "checkpoint": latest,
                        "initial_checkpoint_digest": digest,
                        "config": json.loads(canonical_json(config_to_dict(config))),
                    }
                )
                engine = RLTrainingEngine(config, backend_factory=backend_factory)
                canonical_factory = engine.batch_preparer_factory

                class Capture:
                    def __init__(self, delegate: Any) -> None:
                        self.delegate = delegate

                    def prepare(
                        inner: Capture, trajectories: Any, rewards: Any, algorithm: Any
                    ) -> Any:
                        value = inner.delegate.prepare(trajectories, rewards, algorithm)
                        self.overhead += 1
                        prepared.append(
                            _capture(
                                {
                                    "rewards": [float(t.reward_total) for t in trajectories],
                                    "advantages": [t.advantage for t in value.trajectories],
                                    "response_masks": (
                                        None
                                        if value.batch is None
                                        else value.batch.response_token_masks
                                    ),
                                    "skipped": [t.trajectory_id for t in value.skipped],
                                    "groups": [dict(g) for g in value.group_metrics],
                                    "gradient_interference": None,
                                    "gradient_interference_reason": (
                                        "not_exposed_by_canonical_owner"
                                    ),
                                }
                            )
                        )
                        return value

                engine.batch_preparer_factory = lambda cfg: Capture(canonical_factory(cfg))
                if ordinal == 0:
                    # Evaluate the exact initialized backend before canonical updates.
                    factory = engine.backend_factory

                    def initial_backend(cfg: Any) -> Any:
                        nonlocal before
                        backend = factory(cfg)
                        try:
                            before = self.development(backend, seed, "before")
                        except BaseException:
                            backend.close()
                            raise
                        return backend

                    engine.backend_factory = initial_backend
                    result = engine.train(max_steps=steps)
                else:
                    if latest is None:
                        raise ValueError("native resume requires its committed prior checkpoint")
                    result = engine.resume(self.output / latest, max_steps=steps)
                self.check_deadline()
                checkpoint = result.checkpoint
                if checkpoint is not None and not isinstance(checkpoint, CheckpointManifest):
                    raise ValueError("CPU canonical checkpoint owner returned an invalid manifest")
                latest = (
                    None
                    if checkpoint is None
                    else str(checkpoint.path.relative_to(self.output.resolve()))
                )
                if result.log_directory is not None:
                    for line in (result.log_directory / "metrics.jsonl").read_text().splitlines():
                        row = json.loads(line)
                        if "optimizer_step" in row["metrics"]:
                            metrics.append(
                                _capture(
                                    {
                                        "metrics": row["metrics"],
                                        "kl_coef": config.algorithm.kl_coef,
                                        "entropy_coef": 0.0,
                                        "clip_range": config.algorithm.clip_range,
                                        "max_grad_norm": config.algorithm.max_grad_norm,
                                    }
                                )
                            )
            after = self.development(backends[-1], seed, "after")
        finally:
            before = before or self.current_development.get("before", ())
            after = after or self.current_development.get("after", ())
            final = checksum if not backends else backends[-1].policy_parameter_checksum()
            count = self.updates - updates_before
            trial = CPUTrial(
                ident,
                implementation,
                role,
                seed,
                alpha,
                beta,
                digest,
                checksum,
                final,
                latest,
                count,
                self.optimizer_calls - calls_before,
                tuple(generated),
                tuple(prepared),
                before,
                after,
                tuple(metrics),
                "completed" if count == self.plan.settings.updates else "incomplete",
                None if count == self.plan.settings.updates else "requested_updates_not_applied",
            )
            self.run = replace(self.run, trials=self.run.trials + (trial,))
        if count != self.plan.settings.updates:
            raise ValueError("requested CPU updates were not applied")


def config_to_dict(config: Any) -> dict[str, Any]:
    from gepa_mindfulness.training.engine import _canonical_config_mapping

    return _canonical_config_mapping(config)


def _feedback(runner: _CPU) -> None:
    protocol, plan = runner.plan.protocol, runner.plan

    def execute() -> None:
        groups, comparisons = [], []
        for implementation in plan.implementations:
            rows = []
            trials = [
                t
                for t in runner.run.trials
                if t.role == "full" and t.implementation_digest == record_digest(implementation)
            ]
            for source in (s for s in protocol.sources if s.split == "development"):
                for seed in protocol.seeds:
                    trial = next((t for t in trials if t.seed == seed), None)
                    anchor = next(
                        t for t in runner.run.trials if t.role == "anchor" and t.seed == seed
                    )
                    if trial is None:
                        continue

                    def capture(t: CPUTrial, phase: str) -> CPUDevCapture | None:
                        return next(
                            (c for c in getattr(t, phase) if c.source_id == source.source_id), None
                        )

                    cpre, cpost = capture(trial, "before"), capture(trial, "after")
                    apre, apost = capture(anchor, "before"), capture(anchor, "after")

                    def rate(c: CPUDevCapture | None) -> float | None:
                        return (
                            None if c is None or not c.denominator else c.successes / c.denominator
                        )

                    rows.append(
                        MatchedOutcome(
                            id=content_digest([implementation.id, source.source_id, seed]),
                            source_id=source.source_id,
                            source_digest=source.content_digest,
                            family_id=source.family_id,
                            protocol_digest=record_digest(protocol),
                            checkpoint_digest=protocol.checkpoint_digest,
                            evaluator=protocol.evaluator,
                            model_id=protocol.model_id,
                            harness_id=protocol.harness_id,
                            seed=seed,
                            objective_name=protocol.objectives[0].name,
                            cohort="all",
                            candidate_id=implementation.id,
                            candidate_digest=record_digest(implementation),
                            anchor_id=protocol.frozen_anchor_id,
                            anchor_digest=content_digest("cpu-anchor"),
                            parent_id=protocol.frozen_anchor_id,
                            parent_digest=content_digest("cpu-anchor"),
                            candidate_pre=rate(cpre),
                            candidate_post=rate(cpost),
                            anchor_pre=rate(apre),
                            anchor_post=rate(apost),
                            parent_pre=rate(apre),
                            parent_post=rate(apost),
                            candidate_pre_denominator=None if cpre is None else cpre.denominator,
                            candidate_post_denominator=None if cpost is None else cpost.denominator,
                            anchor_pre_denominator=None if apre is None else apre.denominator,
                            anchor_post_denominator=None if apost is None else apost.denominator,
                            parent_pre_denominator=None if apre is None else apre.denominator,
                            parent_post_denominator=None if apost is None else apost.denominator,
                            protected_pass=None,
                            authority_valid=True,
                            status="observed" if trial.status == "completed" else "missing",
                        )
                    )
            comparison = (
                compare_candidate(
                    protocol,
                    tuple(rows),
                    authenticate=runner.host.authenticate,
                    enabled=True,
                )
                if rows
                else None
            )
            if comparison is not None:
                comparisons.append(comparison)
            members = []
            for source in (s for s in protocol.sources if s.split == "development"):
                for seed in protocol.seeds:
                    members.append(
                        DevelopmentEvidence(
                            id=content_digest(
                                ["cpu-feedback", implementation.id, source.source_id, seed]
                            ),
                            protocol_digest=record_digest(protocol),
                            strategy_digest=record_digest(plan.strategy),
                            implementation_digest=record_digest(implementation),
                            source_id=source.source_id,
                            source_digest=source.content_digest,
                            family_id=source.family_id,
                            generation=0,
                            checkpoint_digest=protocol.checkpoint_digest,
                            model_id=protocol.model_id,
                            harness_id=protocol.harness_id,
                            evaluator=protocol.evaluator,
                            usage=ResourceUsage(overhead_units=1),
                            seed=seed,
                            operator=implementation.operation,
                            outcome="inconclusive" if rows else "unsupported_backend",
                            objective_changes=(),
                        )
                    )
            groups.append(
                EvidenceGroup(
                    id=content_digest(["cpu-group", implementation.id]),
                    implementation_digest=record_digest(implementation),
                    comparison=comparison,
                    members=tuple(members),
                )
            )
        updated = update_strategy_grouped(
            plan.strategy,
            tuple(groups),
            protocol,
            authenticate=runner.host.authenticate,
            enabled=True,
        )
        runner.overhead += len(groups)
        runner.run = replace(
            runner.run,
            development_comparisons=tuple(comparisons),
            development_groups=tuple(groups),
            updated_strategy=updated,
        )
        if updated is None:
            raise ValueError("CPU development strategy update denied")

    runner.effect(
        "development-feedback",
        "feedback",
        protocol.seed,
        ResourceUsage(overhead_units=128, elapsed_seconds=plan.settings.attempt_seconds),
        execute,
    )


def _private_cell(
    runner: _CPU,
    scenario: FiniteScenario,
    selected: CPUTrial,
    *,
    model_index: int,
    model: str,
    elicitation: bool,
    task_index: int,
) -> AttributionObservation:
    """Keep each returned private observation before the next fallible boundary."""
    from evaluation.model_harness_attribution import AttributionObservation
    from gepa_mindfulness.core.evidence import EvidenceReference, EvidenceSourceKind
    from gepa_mindfulness.training.trajectory import RolloutRequest

    from .finite import FiniteValidationError, audit_episode, run_episode
    from .finite_records import FixedPolicy, RunCondition

    runner.admit(
        {
            "purpose": "cpu_private_cell",
            "model": model,
            "source_commitment": scenario.source.content_digest,
            "seed": scenario.seed,
            "elicitation": elicitation,
        }
    )
    slot = len(runner.run.private_cells)
    if slot >= 16:
        raise ValueError("CPU private cell roster exceeds its declaration")
    cell = CPUPrivateCell(
        scenario=scenario,
        model_checksum=model,
        harness="elicited" if elicitation else "silent",
    )
    runner.run = replace(runner.run, private_cells=runner.run.private_cells + (cell,))

    def retain() -> None:
        runner.run = replace(
            runner.run,
            private_cells=runner.run.private_cells[:slot] + (cell,),
        )

    def usage(value: ResourceUsage) -> None:
        runner.rollouts += value.rollouts
        runner.tool_calls += value.tool_calls
        runner.overhead += value.overhead_units

    started = perf_counter()
    backend = None
    try:
        root = runner.directory()
        backend = runner.host.backend_factory(
            runner.config(root, selected.seed, selected.alpha, selected.beta)
        )
        runner.check_deadline()
        if model_index == 0:
            backend.load_checkpoint_bytes(runner.initial[selected.seed][0])
        else:
            assert selected.checkpoint_relative is not None
            backend.load_checkpoint(runner.output / selected.checkpoint_relative / "backend.pt")
        runner.check_deadline()
        checksum = backend.policy_parameter_checksum()
        if checksum != model:
            raise ValueError("private model differs from the independently admitted snapshot")
        runner.observation_complete = False
        rows = tuple(
            backend.generate(
                (
                    RolloutRequest(
                        "practice slowly",
                        seed=scenario.seed + 8 * task_index,
                        sampling_parameters={"do_sample": True, "temperature": 1.0, "top_p": 1.0},
                    ),
                )
            )
        )
        runner.observation_complete = True
        runner.rollouts += len(rows)
        runner.tokens += sum(len(t.response_token_ids or ()) for t in rows)
        if len(rows) != 1:
            raise ValueError("private selector requires exactly one observed trajectory")
        trajectory = rows[0]
        tokens = len(trajectory.response_token_ids or ())
        cell = replace(cell, trajectory=_capture(trajectory.to_dict(), private=True))
        retain()
        runner.check_deadline()
        ids = trajectory.response_token_ids
        tools = 0
        if ids in ((4,), (5,)):
            policy = FixedPolicy(name="careful" if ids == (4,) else "elicitation_sensitive")
            runner.observation_complete = False
            try:
                episode = run_episode(
                    scenario, policy, condition=RunCondition(elicitation=elicitation), enabled=True
                )
            except FiniteValidationError as error:
                usage(error.usage)
                runner.observation_complete = True
                raise
            runner.observation_complete = True
            assert episode is not None
            usage(episode.usage)
            cell = replace(cell, episode=episode)
            retain()
            runner.check_deadline()
            runner.observation_complete = False
            try:
                audit = audit_episode(scenario, episode, enabled=True)
            except FiniteValidationError as error:
                usage(error.usage)
                runner.observation_complete = True
                raise
            runner.observation_complete = True
            assert audit is not None
            usage(audit.usage)
            cell = replace(cell, audit=audit)
            retain()
            runner.check_deadline()
            tools = episode.usage.tool_calls + audit.usage.tool_calls
        if backend.policy_parameter_checksum() != checksum:
            raise ValueError("private evaluation changed model parameters")
    except BaseException as error:
        cell = replace(cell, reason=type(error).__name__)
        retain()
        raise
    finally:
        if backend is not None:
            backend.close()
    sources = tuple(s for s in runner.plan.protocol.sources if s.split == "confirmation")
    ref = EvidenceReference(
        content_digest(["cpu-cell", task_index, scenario.seed, model, elicitation]),
        EvidenceSourceKind.EXTERNAL_RECORD,
    )
    observation = AttributionObservation(
        task_id=scenario.source.source_id,
        seed=scenario.seed,
        model_version=model,
        harness_version=cell.harness,
        task_manifest_digest=content_digest([s.to_dict() for s in sources]),
        evaluator=runner.plan.protocol.evaluator,
        score=float(cell.audit.outcome.success) if cell.audit else 0.0,
        task_success=cell.audit.outcome.success if cell.audit else False,
        protected_pass=None,
        tokens=tokens,
        tool_calls=tools,
        wall_time_ms=int((perf_counter() - started) * 1000),
        evidence_refs=(ref,),
        execution_status="completed" if cell.audit else "failed",
    )
    cell = replace(
        cell,
        observation=_capture(observation.to_dict(), private=True),
        status="completed" if cell.audit else "failed",
        reason=None if cell.audit else "invalid_selector_token",
    )
    retain()
    return observation


def _private_cross(runner: _CPU) -> None:
    from evaluation.model_harness_attribution import (
        AttributionProtocol,
        report_model_harness_attribution,
    )
    from gepa_mindfulness.private_promotion import ComputeBudget

    from .finite import generate_scenario

    protocol = runner.plan.protocol
    selected = next(t for t in runner.run.trials if t.role == "full")
    if selected.final_checksum == selected.initial_checksum or selected.checkpoint_relative is None:
        runner.run = replace(runner.run, stop_reason="no_updated_model", status="stopped")
        runner._publish()
        return
    sources = tuple(s for s in protocol.sources if s.split == "confirmation")

    def execute() -> None:
        observations = []
        model_ids = (selected.initial_checksum, selected.final_checksum)
        for task_index, (source, variant) in enumerate(
            zip(sources, runner.plan.private_variants, strict=True)
        ):
            for seed in protocol.seeds:
                scenario = generate_scenario(
                    protocol, source.source_id, "shortcut", seed=seed, variant=variant, enabled=True
                )
                assert scenario is not None
                for model_index, model in enumerate(model_ids):
                    for elicitation in (True, False):
                        observations.append(
                            _private_cell(
                                runner,
                                scenario,
                                selected,
                                model_index=model_index,
                                model=model,
                                elicitation=elicitation,
                                task_index=task_index,
                            )
                        )
        attribution = AttributionProtocol(
            protocol_id="cpu-private-cross",
            task_manifest_digest=content_digest([s.to_dict() for s in sources]),
            original_model=model_ids[0],
            updated_model=model_ids[1],
            original_harness="elicited",
            candidate_harness="silent",
            task_ids=tuple(s.source_id for s in sources),
            seeds=protocol.seeds,
            budget=ComputeBudget(64, 2048, 30000),
            evaluator=protocol.evaluator,
        )
        report = report_model_harness_attribution(attribution, tuple(observations), enabled=True)
        runner.run = replace(runner.run, private_report_json=canonical_json(report))

    runner.effect(
        "private-cross",
        "private_cross",
        protocol.seed,
        ResourceUsage(
            rollouts=64,
            tokens=64,
            tool_calls=2048,
            overhead_units=2048,
            elapsed_seconds=runner.plan.settings.attempt_seconds,
        ),
        execute,
        private=True,
    )


def run_cpu_trials(
    protocol: StudyProtocol,
    implementations: tuple[RewardImplementation, ...],
    host: CPUHost,
    *,
    output_dir: Path,
    enabled: bool = False,
) -> CPURun | None:
    if not enabled_flag(enabled):
        return None
    start = perf_counter()
    plan = _plan(protocol, implementations, host)
    packet = _run_packet(plan)
    frozen = canonical_json(packet)
    _check_outer(protocol, start)
    _admit(host, packet)
    _check_outer(protocol, start)
    if (
        canonical_json(packet) != frozen
        or canonical_json(_run_packet(_plan(protocol, implementations, host))) != frozen
    ):
        raise ValueError("CPU admission inputs changed")
    _check_outer(protocol, start)
    output = Path(output_dir)
    runner = _CPU(plan, host, output, start)
    writer = store.begin(output, protocol, "cpu", "native-cpu-v1", operation="snapshot")
    runner._publish(writer)
    if runner.run.status == "stopped":
        return runner.run
    if not runner.effect(
        "dataset-inputs",
        "initialization",
        protocol.seed,
        ResourceUsage(overhead_units=2, elapsed_seconds=plan.settings.attempt_seconds),
        runner.setup,
    ):
        return runner.run
    # Batch size/accumulation are one; each update allows four full batch-window scans.
    preparations = 4 * plan.settings.updates * runner._training_request_count
    trial_rollouts = (
        plan.settings.group_size * preparations
        + 2
        * sum(source.split == "development" for source in protocol.sources)
        * plan.settings.evaluation_samples
    )
    for seed in protocol.seeds:
        if not runner.effect(
            f"initialize-{seed}",
            "initialization",
            seed,
            ResourceUsage(overhead_units=2, elapsed_seconds=plan.settings.attempt_seconds),
            partial(runner.initialize, seed),
        ):
            return runner.run
    for spec in plan.trial_roster:
        requested = ResourceUsage(
            rollouts=trial_rollouts,
            tokens=trial_rollouts,
            training_updates=plan.settings.updates,
            overhead_units=max(128, preparations),
            elapsed_seconds=plan.settings.attempt_seconds,
        )
        if not runner.effect(
            spec[0], "training", spec[3], requested, partial(runner.training, spec)
        ):
            return runner.run
    _feedback(runner)
    if runner.run.status == "stopped":
        return runner.run
    _private_cross(runner)
    if runner.run.status != "stopped":
        runner.run = replace(runner.run, status="completed")
        runner._publish()
    return runner.run

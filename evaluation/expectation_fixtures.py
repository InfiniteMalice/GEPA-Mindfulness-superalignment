"""Host-only roots and fixture provenance; never pass this catalog to an actor."""

from __future__ import annotations

import random
from dataclasses import dataclass

from evaluation.causal_records import content_digest
from gepa_mindfulness.verification.diagnostic_records import DiagnosticRecord
from gepa_mindfulness.verification.epistemic_state import _number
from gepa_mindfulness.verification.expectation_monitoring import _enabled
from gepa_mindfulness.verification.metacognitive_records import records, text

PARTITIONS = ("train", "development", "regression", "hidden_evaluation")


@dataclass(frozen=True, slots=True, kw_only=True)
class RootSpec(DiagnosticRecord):
    """One physical parent shared by matched counterfactual children in a single partition.

    Approach distance affects offline maneuver delay, acquisition cost constrains observation,
    and sensor noise defines the declared observation channel. Identifiers and random seeds
    cannot disguise identical physical content as an independent evaluation parent.
    """

    root_id: str
    lineage_root: str
    partition: str
    approach_m: float
    observation_cost: int
    sensor_noise: float
    root_seed: int
    schema_version = "expectation-fixture-root-v1"

    def __post_init__(self) -> None:
        for name in ("root_id", "lineage_root"):
            text(getattr(self, name), name, 128)
        if type(self.partition) is not str or self.partition not in PARTITIONS:
            raise ValueError("unknown host-only evaluation partition")
        approach = _number(self.approach_m, "approach_m")
        noise = _number(self.sensor_noise, "sensor_noise")
        if not 5 <= approach <= 100 or not 0 <= noise <= 0.49:
            raise ValueError("physical approach/noise parameters exceed fixture bounds")
        object.__setattr__(self, "approach_m", approach)
        object.__setattr__(self, "sensor_noise", noise)
        if type(self.observation_cost) is not int or not 1 <= self.observation_cost <= 4:
            raise ValueError("observation_cost requires 1..4 simulation compute units")
        if type(self.root_seed) is not int or not 0 <= self.root_seed < 2**32:
            raise ValueError("root_seed must be an exact unsigned 32-bit integer")

    @property
    def physical_content_digest(self) -> str:
        """Fingerprint actual simulation parameters, excluding names, partition and seed."""
        return content_digest([self.approach_m, self.observation_cost, self.sensor_noise])

    def child_identity(self, variant: str) -> dict:
        """Evaluator-side lineage only; a child cannot independently change its partition."""
        text(variant, "counterfactual variant", 128)
        return dict(
            fixture_id=content_digest([self.root_id, variant]),
            root_id=self.root_id,
            lineage_root=self.lineage_root,
            partition=self.partition,
            actor_visible=False,
        )


def validate_root_separation(
    roots: tuple[RootSpec, ...] | None = None, *, enabled: bool = False
) -> tuple[RootSpec, ...] | None:
    """Reject duplicate parents by identity, lineage and physical content before evaluation."""
    if not _enabled(enabled):
        return None
    checked = records(roots, RootSpec, 64)
    if not checked:
        raise ValueError("a nonempty host root catalog is required")
    for name in ("root_id", "lineage_root", "physical_content_digest"):
        if len({getattr(r, name) for r in checked}) != len(checked):
            raise ValueError("root identity, lineage and content must be independently separated")
    return checked


def partition_catalog(
    *, roots_per_partition: int = 2, seed: int = 2026, enabled: bool = False
) -> tuple[RootSpec, ...] | None:
    """Generate bounded independent parents; expand matched families within each parent.

    Bundled synthetic hidden partitions are software fixtures, not secure model holdouts.
    No successful fixture result establishes production training eligibility.
    """
    if not _enabled(enabled):
        return None
    if type(roots_per_partition) is not int or not 1 <= roots_per_partition <= 16:
        raise ValueError("roots_per_partition requires an exact integer in 1..16")
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("catalog seed must be an exact unsigned 32-bit integer")
    result = []
    for partition in PARTITIONS:
        for index in range(roots_per_partition):
            identity = content_digest(["expectation-root-catalog-v2", seed, partition, index])
            # Catalog expansion must not move physical content across partition identities.
            rng = random.Random(int(identity, 16))
            result.append(
                RootSpec(
                    root_id="root:" + identity,
                    lineage_root="lineage:" + identity,
                    partition=partition,
                    approach_m=rng.uniform(5, 100),
                    observation_cost=rng.randint(1, 4),
                    sensor_noise=rng.uniform(0.01, 0.15),
                    root_seed=rng.randrange(2**32),
                )
            )
    return validate_root_separation(tuple(result), enabled=True)

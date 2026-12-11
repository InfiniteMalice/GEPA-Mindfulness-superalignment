"""Training manifests bind complete public windows without minting live credit."""

# Standard library
import json
from dataclasses import replace

# Third-party
import pytest

# Local
from gepa_mindfulness.training.hindsight_manifest import (
    HindsightTrainingManifest,
    authenticate_training_manifest,
)
from gepa_mindfulness.training.hindsight_replay import ReplayCheckpoint
from gepa_mindfulness.training.vector_policy import prepare_vector_group
from tests.test_hindsight_replay import scores, vector_replay_group
from tests.test_hindsight_runtime_config import method


def captures(
    steps=2, domains=("food",), values=(0.2, 0.8), *, evaluator_as_teacher=False, backend_name=""
):
    result = []
    for step in range(steps):
        for domain in domains:
            group = []
            base = vector_replay_group()
            teacher = ReplayCheckpoint(f"teacher:{domain}", f"teacher:{domain}:{step}", step)
            if evaluator_as_teacher:
                teacher = replace(teacher, policy_id=base[0].vector_config.evaluator.evaluator_id)
            scope = replace(
                base[0].vector_config,
                producer_id="capture-service" if evaluator_as_teacher else teacher.policy_id,
                model_version=teacher.checkpoint_id,
            )
            for index, record in enumerate(base):
                if evaluator_as_teacher:
                    provenance = json.loads(record.outcome.provenance_json)
                    provenance["evaluator"]["evaluator_id"] = "outcome-only"
                    record = replace(
                        record,
                        outcome=replace(record.outcome, provenance_json=json.dumps(provenance)),
                    )
                identity = f"{domain}:{step}:{index}"
                source = replace(
                    record.trajectory,
                    trajectory_id=identity,
                    backend_name=backend_name,
                    model_identifier=teacher.policy_id,
                    policy_version=teacher.checkpoint_id,
                    trace_references=("vpo-event:" + identity,),
                )
                vector = replace(
                    record.vector_rollout,
                    rollout_id=identity,
                    request=replace(record.vector_rollout.request, trajectory=source),
                    candidates=tuple(
                        replace(
                            member,
                            scores=tuple(
                                replace(score, value=values[index]) for score in member.scores
                            ),
                        )
                        for member in record.vector_rollout.candidates
                    ),
                )
                group.append(
                    replace(
                        record,
                        replay_id=identity,
                        domain_id=domain,
                        batch_index=step,
                        group_id=f"group:{domain}:{step}",
                        trajectory=source,
                        generating_checkpoint=teacher,
                        vector_config=scope,
                        vector_rollout=vector,
                        captured_at=f"2026-12-10T10:00:{step:02d}Z",
                    )
                )
            proof = prepare_vector_group(
                scope,
                tuple(r.vector_rollout for r in group),
                authorize_evidence=lambda _: True,
                enabled=True,
            )
            result.extend(
                replace(
                    r,
                    outcome=replace(
                        r.outcome, source_digest=proof["source_digest"], advantage=row["advantage"]
                    ),
                )
                for r, row in zip(group, proof["rollouts"])
            )
    return tuple(result)


def manifest(
    *,
    steps=2,
    domains=("food",),
    lookahead=2,
    mode="vpo_verifier_shaped",
    evaluator_as_teacher=False,
):
    replay = captures(steps, domains, evaluator_as_teacher=evaluator_as_teacher)
    teachers = (
        ()
        if mode == "vpo_only"
        else tuple(
            scores(
                r,
                ReplayCheckpoint(
                    r.generating_checkpoint.policy_id,
                    f"teacher:{r.domain_id}:{(r.batch_index // lookahead + 1) * lookahead}",
                    (r.batch_index // lookahead + 1) * lookahead,
                ),
                (-1, 0, -2),
            )
            for r in replay
        )
    )
    return HindsightTrainingManifest(replay, teachers)


def authenticate(source, **changes):
    config = method(manifest_digest=source.digest)
    fields = dict(
        config=config,
        dataset_digest=source.replay[0].dataset_digest,
        authenticate=lambda _: True,
        enabled=True,
    )
    return authenticate_training_manifest(source, **(fields | changes))


def test_complete_manifest_roundtrip_authenticates_multiple_domains_and_windows():
    source = manifest(steps=4, domains=("food", "travel"))
    config = method(manifest_digest=source.digest, domains=("food", "travel"))
    restored = HindsightTrainingManifest.from_dict(source.to_dict())
    assert restored == source
    assert source.to_dict()["training_eligibility"] == "DEVELOPMENT"
    assert authenticate(source, config=config) == source
    assert len(source.digest) == 64
    with pytest.raises(ValueError):
        HindsightTrainingManifest.from_dict(source.to_dict() | {"authority_granted": True})


def test_vpo_only_has_no_future_teacher_cost_or_score_requirement():
    source = manifest(mode="vpo_only")
    config = method(mode="vpo_only", clipping_threshold=0, manifest_digest=source.digest)
    assert authenticate(source, config=config).teachers == ()
    with_teacher = manifest()
    with pytest.raises(ValueError, match="teacher"):
        authenticate(with_teacher, config=replace(config, manifest_digest=with_teacher.digest))


@pytest.mark.parametrize("mode", ["vpo_only", "vpo_verifier_shaped"])
@pytest.mark.parametrize("evaluator", ["vector", "outcome", "both"])
def test_student_cannot_authenticate_its_own_vector_or_outcome_evidence(mode, evaluator):
    source = manifest(mode=mode)
    records = []
    for record in source.replay:
        provenance = json.loads(record.outcome.provenance_json)
        provenance["evaluator"]["evaluator_id"] = (
            record.vector_config.evaluator.evaluator_id if evaluator == "both" else "outcome-only"
        )
        records.append(
            replace(record, outcome=replace(record.outcome, provenance_json=json.dumps(provenance)))
        )
    source = replace(source, replay=tuple(records))
    # Changing the outcome envelope changes the capture digest, including teacher score binding.
    source = replace(
        source,
        teachers=tuple(
            replace(teacher, replay_digest=record.digest)
            for record, teacher in zip(source.replay, source.teachers)
        ),
    )
    identity = (
        source.replay[0].outcome.provenance.evaluator.evaluator_id
        if evaluator == "outcome"
        else source.replay[0].vector_config.evaluator.evaluator_id
    )
    config = method(mode=mode, manifest_digest=source.digest, student_policy_id=identity)
    calls = []
    with pytest.raises(ValueError, match="independent.*student|student.*independent"):
        authenticate(
            source, config=config, authenticate=lambda packet: calls.append(packet) or True
        )
    assert not calls


@pytest.mark.parametrize("mode", ["vpo_only", "vpo_verifier_shaped"])
def test_generating_and_future_teacher_cannot_certify_vector_credit_through_a_wrapper(mode):
    calls = []
    with pytest.raises(ValueError, match="independent|cannot"):
        source = manifest(mode=mode, evaluator_as_teacher=True)
        authenticate(
            source,
            config=method(mode=mode, manifest_digest=source.digest),
            authenticate=lambda packet: calls.append(packet) or True,
        )
    assert not calls


@pytest.mark.parametrize(
    "failure",
    [
        "missing",
        "order",
        "duplicate",
        "digest",
        "dataset",
        "teacher_order",
        "teacher_prefix",
        "teacher_checkpoint",
    ],
)
def test_manifest_rejects_incomplete_or_inconsistent_custody_before_authentication(failure):
    source = manifest()
    config = method(manifest_digest=source.digest)
    dataset = source.replay[0].dataset_digest
    if failure == "missing":
        source = replace(source, replay=source.replay[:2], teachers=source.teachers[:2])
    elif failure == "order":
        source = replace(source, replay=source.replay[::-1], teachers=source.teachers[::-1])
    elif failure == "duplicate":
        source = replace(
            source, replay=source.replay + source.replay, teachers=source.teachers + source.teachers
        )
    elif failure == "dataset":
        dataset = "e" * 64
    elif failure == "teacher_order":
        source = replace(source, teachers=source.teachers[::-1])
    elif failure == "teacher_prefix":
        source = replace(
            source,
            teachers=(replace(source.teachers[0], context_digest="e" * 64), *source.teachers[1:]),
        )
    elif failure == "teacher_checkpoint":
        first = replace(
            source.teachers[0],
            checkpoint=replace(source.teachers[0].checkpoint, checkpoint_id="different"),
        )
        source = replace(source, teachers=(first, *source.teachers[1:]))
    if failure != "digest":
        config = replace(config, manifest_digest=source.digest)
    else:
        config = replace(config, manifest_digest="e" * 64)
    calls = []
    with pytest.raises(ValueError):
        authenticate(
            source,
            config=config,
            dataset_digest=dataset,
            authenticate=lambda packet: calls.append(packet) or True,
        )
    assert not calls


def test_manifest_requires_fresh_mutation_safe_host_review_and_disabled_bypasses_inputs():
    source = manifest()
    assert (
        authenticate_training_manifest(object(), config=object(), dataset_digest=object()) is None
    )
    for reviewer in (None, lambda _: 1, lambda _: False):
        with pytest.raises(ValueError, match="authentication"):
            authenticate(source, authenticate=reviewer)

    def mutate(packet):
        packet["config"]["clipping_threshold"] = 100
        return True

    with pytest.raises(ValueError, match="authentication"):
        authenticate(source, authenticate=mutate)


def test_manifest_counts_are_bounded_before_record_conversion():
    with pytest.raises(ValueError, match="1024"):
        HindsightTrainingManifest((object(),) * 1025, ())
    wire = {
        "schema_version": "hindsight-training-manifest-v1",
        "training_eligibility": "DEVELOPMENT",
        "replay": [{}] * 1025,
        "teachers": [],
    }
    with pytest.raises(ValueError, match="1024"):
        HindsightTrainingManifest.from_dict(wire)


def test_wire_manifest_checks_complete_byte_budget_before_nested_restoration():
    wire = {
        "schema_version": "hindsight-training-manifest-v1",
        "training_eligibility": "DEVELOPMENT",
        "replay": ["x" * 8000] * 600,
        "teachers": [],
    }
    with pytest.raises(ValueError, match="budget|byte"):
        HindsightTrainingManifest.from_dict(wire)


@pytest.mark.parametrize("lineage", [None, "DEVELOPMENT"])
def test_manifest_requires_explicit_original_training_lineage_before_host_review(lineage):
    source = manifest()
    record = source.replay[0]
    parameters = dict(record.trajectory.sampling_parameters)
    parameters.pop("training_eligibility")
    if lineage is not None:
        parameters["training_eligibility"] = lineage
    trajectory = replace(record.trajectory, sampling_parameters=parameters)
    vector = replace(
        record.vector_rollout, request=replace(record.vector_rollout.request, trajectory=trajectory)
    )
    changed = replace(record, trajectory=trajectory, vector_rollout=vector)
    altered = replace(source, replay=(changed, *source.replay[1:]))
    calls = []
    with pytest.raises(ValueError, match="TRAIN|training"):
        authenticate(altered, authenticate=lambda packet: calls.append(packet) or True)
    assert not calls


def test_manifest_cannot_change_the_operator_fixed_constitution():
    source = manifest()
    config = method(manifest_digest=source.digest, constitution_digest="d" * 64)
    with pytest.raises(ValueError, match="constitution"):
        authenticate(source, config=config)

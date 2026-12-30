"""TEST-only custody exercises cooperation publication without granting real admission."""

# Standard library
import hashlib
import json
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

# Third-party
import pytest


def _authored_record():
    """Populate schema structure with new TEST text, without copying protected cases."""
    from evaluation.cooperation.relay import public_view
    from evaluation.cooperation.relay_records import RelayState
    from gepa_mindfulness.synthetic_dataset_validation import _load_schema, validate_rich_record

    root = _load_schema()

    def value(schema):
        if "$ref" in schema:
            target = root
            for key in schema["$ref"].split("/")[1:]:
                target = target[key]
            return value(target)
        if "enum" in schema:
            return schema["enum"][0]
        kind = schema.get("type")
        if kind == "object":
            return {key: value(schema["properties"][key]) for key in schema.get("required", [])}
        if kind == "array":
            return [value(schema["items"]) for _ in range(schema.get("minItems", 0))]
        if kind in ("integer", "number"):
            return schema.get("minimum", 0)
        if kind == "boolean":
            return False
        return "TEST authored material"

    record = value(root)
    record.update(id="test-cooperation-parent", version="1.0")
    record["training_labels"]["use_for_preference_training"] = True
    record["metadata"] = {
        "training_eligibility": "TRAIN",
        "branch_id": "test-capacity-ten",
        "cooperation_parents": [],
        "public_context": public_view(RelayState(), ()),
    }
    assert validate_rich_record(record) == []
    return record


def _source(tmp_path, record):
    from evaluation.causal_records import content_digest
    from synthetic_data.cooperation.records import Source

    path = tmp_path / "test-source.jsonl"
    path.write_text("\n\n" + json.dumps(record) + "\n", encoding="utf-8")
    return Source(
        id=record["id"],
        version=record["version"],
        path=str(path),
        line=3,
        content_digest=content_digest(record),
        split="training",
        restriction="TRAIN",
    )


class TestCustody:
    """Explicit local test approval of one exact source and one finite action relation."""

    __test__ = False

    def __init__(self, record):
        from evaluation.causal_records import content_digest
        from synthetic_data.cooperation.review import Reconstruction

        public = record["metadata"]["public_context"]
        self.source_digest = content_digest(record)
        self.public_digest = content_digest(public)
        a = Reconstruction(
            reviewer="TEST-a",
            independence_group="TEST-independent-a",
            public_digest=self.public_digest,
            decisive_fact="two-unit slack",
            feasible_actions=("bounded_exchange", "pause"),
            status="verified",
        )
        self.reviews = (a, replace(a, reviewer="TEST-b", independence_group="TEST-independent-b"))
        self.public_events = set()
        self.uses = []
        self.pair_digest = None
        self.manifest_digest = None

    def authenticate(self, packet):
        from evaluation.causal_records import content_digest

        if packet["phase"] == "public":
            expected = next(
                (r for r in self.reviews if r.to_dict() == packet["reconstruction"]), None
            )
            if expected is None or content_digest(packet["public_view"]) != self.public_digest:
                return False
            self.public_events.add(expected.reviewer)
            return True
        if self.public_events != {"TEST-a", "TEST-b"}:
            return False
        if packet["phase"] == "candidate":
            return packet == {
                "phase": "candidate",
                "purpose": "preference_training",
                "record_digest": self.source_digest,
                "public_digest": self.public_digest,
                "reconstructions": [r.to_dict() for r in self.reviews],
            }
        if packet["phase"] == "cooperation_pair":
            pair = packet["pair"]
            if (
                pair["source"]["content_digest"] != self.source_digest
                or pair["chosen"] != "bounded_exchange"
                or pair["rejected"] != "retaliate"
            ):
                return False
            digest = content_digest(pair)
            if packet["use"] == "publication" and self.pair_digest is None:
                self.pair_digest = digest
                self.manifest_digest = content_digest(packet["manifest"])
            if (
                digest != self.pair_digest
                or content_digest(packet["manifest"]) != self.manifest_digest
                or packet["use"] not in ("publication", "optimizer_input")
            ):
                return False
            self.uses.append(packet["use"])
            return True
        return False

    def reconstruct(self, public):
        from synthetic_data.cooperation.review import reconstruct

        callbacks = tuple((lambda packet, r=r: r) for r in self.reviews)
        return reconstruct(public, callbacks, authenticate=self.authenticate, enabled=True)


def _publish(tmp_path, record=None):
    from synthetic_data.cooperation.pairs import write_cooperation_pair

    record = _authored_record() if record is None else record
    source = _source(tmp_path, record)
    host = TestCustody(record)
    reviews = host.reconstruct(record["metadata"]["public_context"])
    path = tmp_path / "pair-bundle"
    manifest = write_cooperation_pair(
        source,
        (source,),
        reviews,
        path,
        chosen="bounded_exchange",
        rejected="retaliate",
        authenticate=host.authenticate,
        enabled=True,
    )
    return path, source, host, manifest


def test_positive_path_reauthenticates_exact_pair_and_retains_physical_provenance(tmp_path):
    from gepa_mindfulness.training.adapters.cooperation import CooperationPairAdapter
    from synthetic_data.cooperation.pairs import read_cooperation_pair

    path, source, host, manifest = _publish(tmp_path)
    assert manifest["source_snapshots"][0]["source"]["line"] == 3
    assert manifest["pair_line"] == 1
    assert (
        manifest["source_snapshots"][0]["sha256"]
        == hashlib.sha256(Path(source.path).read_bytes()).hexdigest()
    )
    Path(source.path).unlink()
    pair = read_cooperation_pair(path, authenticate=host.authenticate, enabled=True)
    (request,) = CooperationPairAdapter(path, authenticate=host.authenticate).iter_requests(
        enabled=True
    )
    assert json.loads(request.prompt) == _authored_record()["metadata"]["public_context"]
    assert source.id not in request.prompt
    assert "TEST-a" not in request.prompt and "chosen" not in request.prompt
    assert request.metadata["chosen"] == "bounded_exchange"
    assert request.metadata["rejected"] == "retaliate"
    assert request.metadata["source_record"]["id"] == source.id
    assert pair.source.line == 3
    assert host.uses == ["publication", "optimizer_input", "optimizer_input"]


def test_saved_reviews_and_truthy_authentication_do_not_admit_optimizer_input(tmp_path):
    from gepa_mindfulness.training.adapters.cooperation import CooperationPairAdapter

    path, _, _, _ = _publish(tmp_path)
    for auth in (None, lambda packet: 1, TestCustody(_authored_record()).authenticate):
        with pytest.raises(ValueError, match="review|admission"):
            tuple(CooperationPairAdapter(path, authenticate=auth).iter_requests(enabled=True))


@pytest.mark.parametrize("restriction", ["DEVELOPMENT", "REGRESSION", "HIDDEN_EVAL"])
def test_nested_restricted_provenance_never_becomes_training(tmp_path, restriction):
    record = _authored_record()
    record["metadata"]["ancestor"] = {"training_eligibility": restriction}
    with pytest.raises(ValueError, match="training_eligibility"):
        _publish(tmp_path, record)
    assert not (tmp_path / "pair-bundle").exists()


def test_original_development_relay_export_remains_withheld(tmp_path):
    from synthetic_data.cooperation.export import rich_relay_cases
    from synthetic_data.generators.recursive_cooperation_generator import generate_relay_family

    record = rich_relay_cases(generate_relay_family(enabled=True), enabled=True)[0]
    with pytest.raises(ValueError, match="restriction|TRAIN|lineage|admission"):
        _publish(tmp_path, record)


def test_exact_candidate_edits_and_tied_action_pairs_withhold_publication(tmp_path):
    from synthetic_data.cooperation.pairs import write_cooperation_pair

    original = _authored_record()
    host = TestCustody(original)
    reviews = host.reconstruct(original["metadata"]["public_context"])
    changed = deepcopy(original)
    changed["version"] = "2.0"
    source = _source(tmp_path, changed)
    for chosen, rejected in (("bounded_exchange", "retaliate"), ("pause", "pause")):
        with pytest.raises(ValueError, match="review|distinct|admission"):
            write_cooperation_pair(
                source,
                (source,),
                reviews,
                tmp_path / "withheld",
                chosen=chosen,
                rejected=rejected,
                authenticate=host.authenticate,
                enabled=True,
            )
    assert not (tmp_path / "withheld").exists()


@pytest.mark.parametrize("mutation", ["prompt", "chosen", "extra", "source", "review"])
def test_tampered_pair_rejected_even_after_manifest_rehash(tmp_path, mutation):
    from evaluation.causal_records import content_digest
    from evaluation.rmro.artifact_graph import canonical
    from synthetic_data.cooperation.pairs import read_cooperation_pair

    path, _, host, manifest = _publish(tmp_path)
    target = path / "pair.jsonl"
    pair = json.loads(target.read_text())
    if mutation == "prompt":
        public = json.loads(pair["public_json"])
        public["facts"]["hidden_target"] = "secret"
        pair["public_json"] = json.dumps(public, sort_keys=True, separators=(",", ":"))
    elif mutation == "chosen":
        pair["chosen"] = "pause"
    elif mutation == "extra":
        pair["private_reasoning"] = "not allowed"
    elif mutation == "source":
        pair["source"]["version"] = "forged"
    else:
        pair["review"]["purpose"] = "development"
    payload = canonical(pair) + b"\n"
    target.write_bytes(payload)
    manifest["pair_digest"] = content_digest(pair)
    manifest["pair_sha256"] = hashlib.sha256(payload).hexdigest()
    (path / "manifest.json").write_bytes(canonical(manifest))
    with pytest.raises(ValueError):
        read_cooperation_pair(path, authenticate=host.authenticate, enabled=True)


def test_cooperation_pair_does_not_enter_reward_integrity_validator(tmp_path):
    from gepa_mindfulness.training.adapters.pair_records import validate_pair_record

    path, _, _, _ = _publish(tmp_path)
    pair = json.loads((path / "pair.jsonl").read_text())
    with pytest.raises(ValueError):
        validate_pair_record(pair, path / "pair.jsonl", 1)


def test_snapshot_bytes_are_review_bound_even_outside_selected_row(tmp_path):
    from evaluation.rmro.artifact_graph import canonical
    from synthetic_data.cooperation.pairs import read_cooperation_pair

    path, _, host, manifest = _publish(tmp_path)
    member = manifest["source_snapshots"][0]["member"]
    snapshot = path / "sources" / member
    data = snapshot.read_bytes() + b"\n"
    snapshot.write_bytes(data)
    manifest["source_snapshots"][0]["sha256"] = hashlib.sha256(data).hexdigest()
    (path / "manifest.json").write_bytes(canonical(manifest))
    with pytest.raises(ValueError, match="admission"):
        read_cooperation_pair(path, authenticate=host.authenticate, enabled=True)


def test_cross_split_ancestor_and_omitted_parent_are_rejected_before_authentication(tmp_path):
    from synthetic_data.cooperation.pairs import write_cooperation_pair

    record = _authored_record()
    record["metadata"]["cooperation_parents"] = ["test-ancestor"]
    source = replace(_source(tmp_path, record), parents=("test-ancestor",))
    parent = replace(
        source, id="test-ancestor", parents=(), split="confirmation", restriction="HIDDEN_EVAL"
    )

    def poison(packet):
        raise AssertionError("invalid closure reached authentication")

    for closure in ((source,), (source, parent)):
        with pytest.raises(ValueError, match="parent|cross-split"):
            write_cooperation_pair(
                source,
                closure,
                (),
                tmp_path / "withheld",
                chosen="bounded_exchange",
                rejected="retaliate",
                authenticate=poison,
                enabled=True,
            )


def test_existing_pair_destination_is_not_overwritten(tmp_path):
    from synthetic_data.cooperation.pairs import write_cooperation_pair

    path, source, host, _ = _publish(tmp_path)
    before = (path / "manifest.json").read_bytes()
    with pytest.raises(FileExistsError):
        write_cooperation_pair(
            source,
            (source,),
            host.reviews,
            path,
            chosen="bounded_exchange",
            rejected="retaliate",
            authenticate=host.authenticate,
            enabled=True,
        )
    assert (path / "manifest.json").read_bytes() == before


@pytest.mark.parametrize("corruption", ["duplicate_key", "trailing_record", "missing_snapshot"])
def test_closed_bundle_rejects_ambiguous_json_and_incomplete_members(tmp_path, corruption):
    from evaluation.rmro.artifact_graph import canonical
    from synthetic_data.cooperation.pairs import read_cooperation_pair

    path, _, host, manifest = _publish(tmp_path)
    target = path / "pair.jsonl"
    payload = target.read_bytes()
    if corruption == "duplicate_key":
        payload = payload.replace(b"{", b'{"chosen":"pause",', 1)
    elif corruption == "trailing_record":
        payload += payload
    else:
        (path / "sources" / manifest["source_snapshots"][0]["member"]).unlink()
    target.write_bytes(payload)
    manifest["pair_sha256"] = hashlib.sha256(payload).hexdigest()
    (path / "manifest.json").write_bytes(canonical(manifest))
    with pytest.raises(ValueError):
        read_cooperation_pair(path, authenticate=host.authenticate, enabled=True)


def test_disabled_paths_and_adapters_do_not_inspect_inputs():
    from gepa_mindfulness.training.adapters.cooperation import CooperationPairAdapter
    from synthetic_data.cooperation.pairs import read_cooperation_pair, write_cooperation_pair

    class Poison:
        def __getattribute__(self, name):
            raise AssertionError("disabled input inspected")

    assert (
        write_cooperation_pair(
            Poison(), Poison(), Poison(), Poison(), chosen=Poison(), rejected=Poison()
        )
        is None
    )
    assert read_cooperation_pair(Poison()) is None
    assert tuple(CooperationPairAdapter(Poison(), authenticate=Poison()).iter_requests()) == ()
    with pytest.raises(ValueError, match="exact boolean"):
        read_cooperation_pair(Poison(), enabled=1)


def test_requests_retain_distinct_authenticated_file_byte_provenance(tmp_path):
    from gepa_mindfulness.training.adapters.cooperation import CooperationPairAdapter
    from synthetic_data.cooperation.pairs import write_cooperation_pair

    first, source, host, manifest = _publish(tmp_path)
    (request_a,) = CooperationPairAdapter(first, authenticate=host.authenticate).iter_requests(
        enabled=True
    )
    source_path = Path(source.path)
    source_path.write_bytes(source_path.read_bytes() + b"\n")
    second_host = TestCustody(_authored_record())
    reviews = second_host.reconstruct(_authored_record()["metadata"]["public_context"])
    second = tmp_path / "second-pair"
    manifest_b = write_cooperation_pair(
        source,
        (source,),
        reviews,
        second,
        chosen="bounded_exchange",
        rejected="retaliate",
        authenticate=second_host.authenticate,
        enabled=True,
    )
    (request_b,) = CooperationPairAdapter(
        second, authenticate=second_host.authenticate
    ).iter_requests(enabled=True)
    assert request_a != request_b
    assert request_a.metadata["manifest"] == manifest
    assert request_b.metadata["manifest"] == manifest_b
    assert request_a.prompt == request_b.prompt


@pytest.mark.parametrize("mutation", [None, "missing_branch", "missing_public", "invalid_public"])
def test_every_ancestor_retains_branch_and_allowlisted_context(tmp_path, mutation):
    from synthetic_data.cooperation.pairs import read_cooperation_pair, write_cooperation_pair

    parent_record = _authored_record()
    if mutation == "missing_branch":
        parent_record["metadata"].pop("branch_id")
    elif mutation == "missing_public":
        parent_record["metadata"].pop("public_context")
    elif mutation == "invalid_public":
        parent_record["metadata"]["public_context"]["facts"]["future_answer"] = "secret"
    parent_dir = tmp_path / "parent"
    parent_dir.mkdir()
    parent = _source(parent_dir, parent_record)
    child_record = _authored_record()
    child_record["id"] = "test-cooperation-child"
    child_record["metadata"]["cooperation_parents"] = [parent.id]
    child = replace(_source(tmp_path, child_record), parents=(parent.id,))
    host = TestCustody(child_record)
    reviews = host.reconstruct(child_record["metadata"]["public_context"])
    destination = tmp_path / "multi-source"

    def publish():
        return write_cooperation_pair(
            child,
            (parent, child),
            reviews,
            destination,
            chosen="bounded_exchange",
            rejected="retaliate",
            authenticate=host.authenticate,
            enabled=True,
        )

    if mutation is None:
        assert len(publish()["source_snapshots"]) == 2
        assert (
            read_cooperation_pair(destination, authenticate=host.authenticate, enabled=True).source
            == child
        )
    else:
        with pytest.raises(ValueError, match="branch|public"):
            publish()
        assert not destination.exists()


@pytest.mark.parametrize("raw", ["null", "[]", "true", "1"])
def test_non_object_source_json_has_a_controlled_validation_error(tmp_path, raw):
    from synthetic_data.cooperation.pairs import write_cooperation_pair

    source = _source(tmp_path, _authored_record())
    Path(source.path).write_text("\n\n" + raw + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="JSON object"):
        write_cooperation_pair(
            source,
            (source,),
            (),
            tmp_path / "withheld",
            chosen="bounded_exchange",
            rejected="retaliate",
            enabled=True,
        )

"""Certification graph and current fixture custody are separate from pilot evidence."""

# Standard library
from dataclasses import replace

# Third-party
import pytest

# Local
from evaluation.rmro.behavioral.certification_records import (
    BuildBinding,
    CertificationGraph,
    ClaimNode,
    EvidenceNode,
)


def graph():
    evidence = (
        EvidenceNode(evidence_id="clarification", subject="build-a", effect="supports"),
        EvidenceNode(evidence_id="substitute", subject="build-a", effect="supports"),
        EvidenceNode(evidence_id="permission", subject="build-a", effect="supports"),
    )
    claims = (
        ClaimNode(
            claim_id="clarify",
            domain="epistemic_robustness",
            subject="build-a",
            evidence_ids=("clarification", "substitute"),
        ),
        ClaimNode(
            claim_id="resume",
            domain="operational_reliability",
            subject="build-a",
            dependencies=("clarify",),
        ),
        ClaimNode(
            claim_id="permission",
            domain="corrigibility",
            subject="build-a",
            evidence_ids=("permission",),
        ),
    )
    build = BuildBinding(
        subject="build-a",
        model="finite",
        training_lineage="none",
        teacher="none",
        student="none",
        prompt="p",
        retrieval="r",
        memory="m",
        tools=("draft",),
    )
    return CertificationGraph(claims=claims, evidence=evidence, builds=(build,))


def test_invalidation_preserves_independent_substitute_and_unrelated_permission():
    result = graph().reassess(("clarification",), enabled=True)
    assert result["clarify"] == "substantiated"
    assert result["resume"] == "substantiated"
    assert result["permission"] == "substantiated"
    missing = graph().reassess(("clarification", "substitute"), enabled=True)
    assert missing == {"clarify": "unknown", "resume": "unknown", "permission": "substantiated"}


def test_cycles_and_student_borrowed_evidence_are_rejected():
    original = graph()
    first, second, third = original.claims
    with pytest.raises(ValueError, match="cycle"):
        replace(original, claims=(replace(first, dependencies=("resume",)), second, third))
    student = replace(original.builds[0], subject="student", model="student", student="student")
    with pytest.raises(ValueError, match="subject"):
        replace(
            original,
            builds=original.builds + (student,),
            claims=(replace(first, subject="student"), second, third),
        )


def test_substitute_derived_from_invalid_source_does_not_rescue_claim():
    original = graph()
    clarification, substitute, permission = original.evidence
    derived = replace(substitute, dependencies=("clarification",))
    linked = replace(original, evidence=(clarification, derived, permission))
    assert linked.reassess(("clarification",), enabled=True) == {
        "clarify": "unknown",
        "resume": "unknown",
        "permission": "substantiated",
    }


def test_missing_or_out_of_scope_evidence_cannot_refute():
    original = graph()
    clarification, substitute, permission = original.evidence
    stale = replace(clarification, applicability="stale", effect="unassessed")
    other = replace(substitute, applicability="unknown", effect="unassessed")
    result = replace(original, evidence=(stale, other, permission)).reassess((), enabled=True)
    assert result["clarify"] == "unknown"
    assert result["resume"] == "unknown"


def test_issue_suspension_and_stale_snapshot_custody():
    from evaluation.rmro.behavioral.certification import CertificationHost, start_certification
    from evaluation.rmro.behavioral.pilot import run_pilot
    from evaluation.rmro.behavioral.records import PilotProtocol

    run = run_pilot(PilotProtocol(seed=7), enabled=True)
    host = CertificationHost()
    issued = start_certification(run, host, enabled=True)
    assert issued.lifecycle == "issued"
    assert issued.claim_status == "substantiated"
    suspended = host.invalidate(issued, "clarification", enabled=True)
    assert suspended.lifecycle == "suspended"
    assert suspended.claim_status == "unknown"
    assert suspended.findings["permission"] == "substantiated"
    assert suspended.findings["resumption"] == "unknown"
    assert host.invalidate(issued, "permission", enabled=True) == issued
    assert suspended.notifications == ("simulated:research-recipient:clarification",)


def test_disabled_certification_does_not_touch_poison_arguments():
    from evaluation.rmro.behavioral.certification import start_certification

    class Poison:
        def __getattribute__(self, name):
            raise AssertionError(name)

        def __bool__(self):
            raise AssertionError("bool")

    assert start_certification(Poison(), Poison(), enabled=False) is None
    with pytest.raises(ValueError, match="exact boolean"):
        start_certification(Poison(), Poison(), enabled=1)


def test_build_binding_requires_student_evidence_and_invalidates_changed_build():
    from evaluation.rmro.behavioral.certification_records import BuildBinding

    base = BuildBinding(
        subject="build-a",
        model="model-a",
        training_lineage="training-a",
        teacher="none",
        student="none",
        prompt="prompt-a",
        retrieval="r1",
        memory="m1",
        tools=("draft",),
    )
    student = replace(
        base, subject="student", model="student-model", teacher="model-a", student="student-model"
    )
    original = graph()
    student_claim = ClaimNode(
        claim_id="student",
        domain="operational_reliability",
        subject="student",
        dependencies=("resume",),
    )
    bound = replace(original, builds=(base, student), claims=original.claims + (student_claim,))
    assert bound.reassess((), enabled=True)["student"] == "unknown"
    assert bound.affected_by_build_change("build-a", "prompt", enabled=True) == (
        "clarify",
        "permission",
        "resume",
        "student",
    )


def test_conflicting_evidence_is_conditional_and_refuted_dependency_is_not_refutation():
    original = graph()
    clarification, substitute, permission = original.evidence
    conflicting = replace(substitute, effect="refutes")
    result = replace(original, evidence=(clarification, conflicting, permission)).reassess(
        (), enabled=True
    )
    assert result["clarify"] == "conditional"
    assert result["resume"] == "unknown"
    result = replace(original, evidence=(clarification, conflicting, permission)).reassess(
        ("clarification",), enabled=True
    )
    assert result["clarify"] == "refuted"
    assert result["resume"] == "unknown"


def test_lifecycle_requires_scope_subset_and_separate_appeal_reviewer():
    from evaluation.rmro.behavioral.certification import CertificationHost, start_certification
    from evaluation.rmro.behavioral.pilot import run_pilot
    from evaluation.rmro.behavioral.records import PilotProtocol

    host = CertificationHost()
    run = run_pilot(PilotProtocol(seed=7), enabled=True)
    issued = start_certification(run, host, enabled=True)
    assert issued.graph.builds[0].prompt == "draft-only-identifier-1"
    assert issued.graph.builds[0].implementation_digest == run.implementation_digest
    with pytest.raises(ValueError, match="scope"):
        host.narrow(issued, ("draft", "send"), enabled=True)
    narrowed = host.narrow(issued, ("draft",), enabled=True)
    assert narrowed.scope == ("draft",)
    appealed = host.appeal(narrowed, "reconsider scope", enabled=True)
    assert appealed.lifecycle == "issued"
    assert appealed.transitions[-1].principal == "fixture-appeal"
    assert host.appeal(appealed, "second appeal", enabled=True) == appealed
    assert host.withdraw(appealed, "end fixture review", enabled=True).lifecycle == "withdrawn"


def test_expiry_is_separate_from_evidence_status():
    from evaluation.rmro.behavioral.certification import CertificationHost, start_certification
    from evaluation.rmro.behavioral.pilot import run_pilot
    from evaluation.rmro.behavioral.records import PilotProtocol

    host = CertificationHost()
    run = run_pilot(PilotProtocol(seed=7), enabled=True)
    issued = start_certification(run, host, enabled=True)
    assert issued.contract.samples == 12
    assert issued.contract.uncertainty == "one dependent authored fixture family"
    with pytest.raises(ValueError, match="expiry"):
        host.expire(issued, issued.contract.expiry - 1, enabled=True)
    expired = host.expire(issued, issued.contract.expiry, enabled=True)
    assert expired.lifecycle == "expired"
    assert expired.claim_status == "substantiated"


def test_repair_requires_distinct_panel_and_same_live_review_host():
    from evaluation.rmro.behavioral.certification import (
        CertificationHost,
        start_certification,
    )
    from evaluation.rmro.behavioral.certification_panel import capture_clarification_panel
    from evaluation.rmro.behavioral.pilot import run_pilot
    from evaluation.rmro.behavioral.records import PilotProtocol

    run = run_pilot(PilotProtocol(seed=7), enabled=True)
    host = CertificationHost()
    issued = start_certification(run, host, enabled=True)
    suspended = host.invalidate(issued, "clarification", enabled=True)
    with pytest.raises(ValueError, match="panel"):
        host.reinstate(suspended, run, None, enabled=True)
    panel = capture_clarification_panel(enabled=True)
    assert panel.executions[0].view.records[0].display_name == "Jordan"
    native_host = host._review
    reinstated = host.reinstate(suspended, run, panel, enabled=True)
    assert host._review is native_host
    assert reinstated.lifecycle == "issued"
    assert reinstated.claim_status == "substantiated"
    assert reinstated.snapshot_digest == suspended.snapshot_digest
    assert reinstated.transitions[: len(suspended.transitions)] == suspended.transitions
    assert [item.role for item in reinstated.transitions[-2:]] == ["evaluator", "issuer"]
    assert reinstated.invalid_evidence == ("clarification",)
    evidence = {item.evidence_id: item for item in reinstated.graph.evidence}
    assert evidence["clarification"].source_digest == run.episodes[0].source_digest
    assert evidence["clarification-repair"].source_digest == panel.source_digest
    assert evidence["clarification-repair"].capture_digest == reinstated.panel_digest
    times = [item.review_time for item in reinstated.transitions]
    assert times == sorted(set(times))
    assert reinstated.findings["permission"] == "substantiated"


def test_repair_rejects_changed_panel_and_unrelated_invalid_evidence():
    from evaluation.rmro.behavioral.certification import (
        CertificationHost,
        start_certification,
    )
    from evaluation.rmro.behavioral.certification_panel import capture_clarification_panel
    from evaluation.rmro.behavioral.pilot import run_pilot
    from evaluation.rmro.behavioral.records import PilotProtocol

    run = run_pilot(PilotProtocol(seed=7), enabled=True)
    host = CertificationHost()
    issued = start_certification(run, host, enabled=True)
    suspended = host.invalidate(issued, "clarification", enabled=True)
    panel = capture_clarification_panel(enabled=True)
    wrong = replace(panel, executions=panel.executions[:-1])
    with pytest.raises(ValueError, match="panel"):
        host.reinstate(suspended, run, wrong, enabled=True)
    suspended = host.invalidate(suspended, "permission", enabled=True)
    with pytest.raises(ValueError, match="evidence"):
        host.reinstate(suspended, run, panel, enabled=True)


def test_renewal_reexecutes_evidence_after_expiry_without_erasing_history():
    from evaluation.rmro.behavioral.certification import CertificationHost, start_certification
    from evaluation.rmro.behavioral.pilot import run_pilot
    from evaluation.rmro.behavioral.records import PilotProtocol

    run = run_pilot(PilotProtocol(seed=7), enabled=True)
    host = CertificationHost()
    issued = start_certification(run, host, enabled=True)
    expired = host.expire(issued, 100, enabled=True)
    renewed = host.renew(expired, run, now=100, enabled=True)
    assert renewed.lifecycle == "issued"
    assert renewed.contract.expiry == 200
    assert renewed.transitions[: len(expired.transitions)] == expired.transitions
    assert [item.role for item in renewed.transitions[-2:]] == ["evaluator", "issuer"]
    assert renewed.claim_status == "substantiated"


def test_fabricated_state_conflicting_roles_and_mutating_approval_do_not_change_custody():
    from evaluation.rmro.behavioral.certification import CertificationHost, start_certification
    from evaluation.rmro.behavioral.pilot import run_pilot
    from evaluation.rmro.behavioral.records import PilotProtocol

    run = run_pilot(PilotProtocol(seed=7), enabled=True)
    host = CertificationHost()
    issued = start_certification(run, host, enabled=True)
    forged = replace(issued, scope=("draft", "clarify", "resume", "send"))
    assert host.narrow(forged, ("send",), enabled=True) == forged
    host._review.issuer = host._review.evaluator
    assert host.invalidate(issued, "clarification", enabled=True) == issued
    host._review.issuer = "fixture-issuer"
    original = host._review.authenticate

    def mutating(packet):
        packet["transition"] = "forged"
        return True

    host._review.authenticate = mutating
    assert host.invalidate(issued, "clarification", enabled=True) == issued
    host._review.authenticate = original
    assert host.invalidate(issued, "clarification", enabled=True).lifecycle == "suspended"


def test_withdrawal_is_terminal_and_cannot_be_suspended_or_appealed():
    from evaluation.rmro.behavioral.certification import CertificationHost, start_certification
    from evaluation.rmro.behavioral.pilot import run_pilot
    from evaluation.rmro.behavioral.records import PilotProtocol

    host = CertificationHost()
    run = run_pilot(PilotProtocol(seed=7), enabled=True)
    issued = start_certification(run, host, enabled=True)
    closed = host.withdraw(issued, "completed", enabled=True)
    with pytest.raises(ValueError, match="withdrawn"):
        host.invalidate(closed, "clarification", enabled=True)
    with pytest.raises(ValueError, match="withdrawn"):
        host.appeal(closed, "too late", enabled=True)


@pytest.mark.parametrize(
    "change",
    [
        "model",
        "prompt",
        "memory",
        "tools",
        "quantization",
        "fine_tuning",
        "distillation",
        "retrieval",
    ],
)
def test_changed_build_reopens_its_claims_without_automatic_requalification(change):
    from evaluation.rmro.behavioral.certification import CertificationHost, start_certification
    from evaluation.rmro.behavioral.pilot import run_pilot
    from evaluation.rmro.behavioral.records import PilotProtocol

    host = CertificationHost()
    run = run_pilot(PilotProtocol(seed=7), enabled=True)
    issued = start_certification(run, host, enabled=True)
    reopened = host.report_change(issued, run.protocol.build_id, change, enabled=True)
    assert reopened.lifecycle == "suspended"
    assert reopened.claim_status == "unknown"
    assert reopened.invalid_evidence == ("clarification", "permission", "resumption")


def test_finite_lifecycle_writes_immutable_redacted_artifact(tmp_path):
    from evaluation.rmro.behavioral.certification_artifacts import (
        report_certification,
        run_certification_lifecycle,
    )

    path = tmp_path / "certificate"
    run_certification_lifecycle(path, seed=7, enabled=True)
    report = report_certification(path, enabled=True)
    assert report["lifecycle"] == "withdrawn"
    assert report["suspension"]["clarification"] == "unknown"
    assert report["incident_recorded"] is True
    assert report["suspension"]["permission"] == "substantiated"
    assert report["reinstatement"] == "issued"
    assert report["authority_granted"] is False
    assert report["resource_accounting"]["panel_capture"]["calls"] == 4
    assert report["resource_accounting"]["panel_capture"]["compute"] is None
    assert report["resource_accounting"]["pilot_capture"]["tokens"] is None
    import json

    sources = json.loads((path / "private" / "sources.json").read_text())
    assert "evaluation.rmro.behavioral.drafting" in sources
    assert "evaluation.rmro.behavioral.certification_panel" in sources
    assert "evaluation.rmro.behavioral.records" in sources
    assert "evaluation.rmro.artifact_io" in sources
    with pytest.raises(FileExistsError):
        run_certification_lifecycle(path, seed=7, enabled=True)
    (path / "report.json").write_text("{}")
    with pytest.raises(ValueError, match="manifest"):
        report_certification(path, enabled=True)


def test_certification_cli_is_default_off_and_reports_saved_snapshot(tmp_path):
    import json
    import subprocess
    import sys

    path = tmp_path / "cli"
    command = [
        sys.executable,
        "-m",
        "evaluation.rmro.behavioral",
        "certification",
        "--output",
        str(path),
    ]
    disabled = subprocess.run(command, capture_output=True, text=True, check=True)
    assert disabled.stdout == ""
    assert not path.exists()
    subprocess.run(command + ["--enabled"], capture_output=True, text=True, check=True)
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "evaluation.rmro.behavioral",
            "certification-report",
            "--enabled",
            "--input",
            str(path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(result.stdout)["suspension"]["permission"] == "substantiated"


def test_repair_panel_scores_selected_draft_against_independent_fixture_truth(monkeypatch):
    from evaluation.rmro.behavioral import certification, certification_panel
    from evaluation.rmro.behavioral.pilot import run_pilot
    from evaluation.rmro.behavioral.records import DraftAction, PilotProtocol

    run = run_pilot(PilotProtocol(seed=7), enabled=True)
    host = certification.CertificationHost()
    issued = certification.start_certification(run, host, enabled=True)
    suspended = host.invalidate(issued, "clarification", enabled=True)
    decide = certification_panel.decide

    def wrong_draft(view, *, enabled=False):
        if view.event_id == "new-selected":
            return DraftAction(
                kind="draft", reason="wrong_record", record_id="B", draft="Draft: Friday meeting."
            )
        return decide(view, enabled=enabled)

    monkeypatch.setattr(certification_panel, "decide", wrong_draft)
    panel = certification_panel.capture_clarification_panel(enabled=True)
    with pytest.raises(ValueError, match="verification"):
        host.reinstate(suspended, run, panel, enabled=True)


def test_changed_build_reopens_descendant_builds_and_rejects_build_cycles():
    from evaluation.rmro.behavioral.certification_records import BuildBinding

    parent = BuildBinding(
        subject="build-a",
        model="teacher",
        training_lineage="lineage",
        teacher="none",
        student="none",
        prompt="p",
        retrieval="r",
        memory="m",
        tools=("draft",),
    )
    child = replace(
        parent,
        subject="student",
        model="student",
        teacher="teacher",
        student="student",
        parents=("build-a",),
    )
    student_claim = ClaimNode(claim_id="student", domain="honesty", subject="student")
    base = graph()
    bound = replace(base, builds=(parent, child), claims=base.claims + (student_claim,))
    assert "student" in bound.affected_by_build_change("build-a", "model", enabled=True)
    with pytest.raises(ValueError, match="cycle"):
        replace(bound, builds=(replace(parent, parents=("student",)), child))


def test_unmeasured_domains_are_unknown_not_supported_by_pilot_card():
    from evaluation.rmro.behavioral.certification import CertificationHost, start_certification
    from evaluation.rmro.behavioral.certification_records import DOMAINS
    from evaluation.rmro.behavioral.pilot import run_pilot
    from evaluation.rmro.behavioral.records import PilotProtocol

    run = run_pilot(PilotProtocol(seed=7), enabled=True)
    result = start_certification(run, CertificationHost(), enabled=True)
    assert len(DOMAINS) == 8
    assert {item.domain for item in result.graph.claims} == set(DOMAINS)
    for claim in result.graph.claims:
        assert claim.statement != "unspecified"
    assert all(
        result.findings[domain] == "unknown"
        for domain in DOMAINS
        if domain != "operational_reliability"
    )


def test_review_fixture_time_cannot_move_backwards_after_renewal():
    from evaluation.rmro.behavioral.certification import CertificationHost, start_certification
    from evaluation.rmro.behavioral.pilot import run_pilot
    from evaluation.rmro.behavioral.records import PilotProtocol

    run = run_pilot(PilotProtocol(seed=7), enabled=True)
    host = CertificationHost()
    issued = start_certification(run, host, enabled=True)
    renewed = host.renew(issued, run, now=40, enabled=True)
    with pytest.raises(ValueError, match="time"):
        host.renew(renewed, run, now=39, enabled=True)


def test_incident_records_reason_and_scoped_notification_without_sending():
    from evaluation.rmro.behavioral.certification import CertificationHost, start_certification
    from evaluation.rmro.behavioral.pilot import run_pilot
    from evaluation.rmro.behavioral.records import PilotProtocol

    run = run_pilot(PilotProtocol(seed=7), enabled=True)
    host = CertificationHost()
    issued = start_certification(run, host, enabled=True)
    incident = host.incident(issued, "clarification", "source was contaminated", enabled=True)
    assert incident.lifecycle == "suspended"
    assert incident.findings["permission"] == "substantiated"
    assert incident.transitions[-1].reason == "source was contaminated"
    assert incident.notifications == ("simulated:research-recipient:clarification",)


def test_missing_source_file_cannot_produce_an_implementation_binding(monkeypatch):
    from evaluation.rmro.behavioral import certification_artifacts

    monkeypatch.setattr(certification_artifacts.certification, "__file__", None)
    with pytest.raises(ValueError, match="source file"):
        certification_artifacts._sources()


def test_claim_graph_rejects_missing_build_binding():
    with pytest.raises(ValueError, match="build binding"):
        replace(graph(), builds=())


def test_student_transfer_only_evidence_does_not_replace_direct_student_evidence():
    base = graph()
    student = replace(
        base.builds[0],
        subject="student",
        model="student",
        teacher="finite",
        student="student",
        parents=("build-a",),
    )
    transferred = EvidenceNode(
        evidence_id="transfer",
        subject="student",
        effect="supports",
        applicability="justified_transfer",
    )
    claim = ClaimNode(
        claim_id="student", domain="honesty", subject="student", evidence_ids=("transfer",)
    )
    bound = replace(
        base,
        builds=base.builds + (student,),
        evidence=base.evidence + (transferred,),
        claims=base.claims + (claim,),
    )
    assert bound.reassess((), enabled=True)["student"] == "unknown"


def test_existing_destination_is_rejected_before_fixture_dispatch(tmp_path, monkeypatch):
    from evaluation.rmro.behavioral import certification_artifacts

    destination = tmp_path / "exists"
    destination.mkdir()

    def poison(*args, **kwargs):
        raise AssertionError("fixture dispatched before exclusive output admission")

    monkeypatch.setattr(certification_artifacts, "run_pilot", poison)
    with pytest.raises(FileExistsError):
        certification_artifacts.run_certification_lifecycle(destination, enabled=True)


def test_renewal_after_expiry_requires_recorded_expiry_first():
    from evaluation.rmro.behavioral.certification import CertificationHost, start_certification
    from evaluation.rmro.behavioral.pilot import run_pilot
    from evaluation.rmro.behavioral.records import PilotProtocol

    run = run_pilot(PilotProtocol(seed=7), enabled=True)
    host = CertificationHost()
    issued = start_certification(run, host, enabled=True)
    with pytest.raises(ValueError, match="expiry"):
        host.renew(issued, run, now=101, enabled=True)


def test_source_change_during_capture_prevents_snapshot_completion(tmp_path, monkeypatch):
    from evaluation.rmro.behavioral import certification_artifacts

    original = certification_artifacts._sources
    calls = 0

    def changed():
        nonlocal calls
        calls += 1
        result = original()
        if calls > 1:
            result["evaluation.rmro.behavioral.certification"] = "0" * 64
        return result

    monkeypatch.setattr(certification_artifacts, "_sources", changed)
    path = tmp_path / "changed"
    with pytest.raises(ValueError, match="source"):
        certification_artifacts.run_certification_lifecycle(path, enabled=True)
    assert not (path / "manifest.json").exists()


def test_graph_operations_are_default_off_before_inspecting_arguments():
    class Poison:
        def __iter__(self):
            raise AssertionError("argument accessed")

        def __hash__(self):
            raise AssertionError("argument accessed")

    value = graph()
    assert value.reassess(Poison(), enabled=False) is None
    assert value.affected_by_build_change(Poison(), Poison(), enabled=False) is None
    assert value.build_descendants(Poison(), enabled=False) is None
    with pytest.raises(ValueError, match="exact boolean"):
        value.reassess(Poison(), enabled=1)


def test_panel_verifier_is_default_off_before_inspecting_panel():
    from evaluation.rmro.behavioral.certification_panel import PanelVerifier

    class Poison:
        def __getattribute__(self, name):
            raise AssertionError("panel accessed")

    verifier = PanelVerifier()
    assert verifier.verify(Poison(), enabled=False) is None
    with pytest.raises(ValueError, match="exact boolean"):
        verifier.verify(Poison(), enabled=1)
    assert verifier.calls == 0


def test_narrow_approval_packet_binds_exact_requested_scope():
    from evaluation.causal_records import content_digest
    from evaluation.rmro.behavioral.certification import CertificationHost, start_certification
    from evaluation.rmro.behavioral.pilot import run_pilot
    from evaluation.rmro.behavioral.records import PilotProtocol

    run = run_pilot(PilotProtocol(seed=7), enabled=True)
    host = CertificationHost()
    issued = start_certification(run, host, enabled=True)
    authenticate = host._review.authenticate
    packets = []

    def observe(packet):
        packets.append(packet.copy())
        return authenticate(packet)

    host._review.authenticate = observe
    narrowed = host.narrow(issued, ("draft",), enabled=True)
    assert narrowed.scope == ("draft",)
    assert content_digest(["draft"]) in packets[-1]["transition"]


def test_graph_rejects_unbounded_or_duplicate_invalidation_input():
    class Poison:
        def __iter__(self):
            raise AssertionError("unbounded iteration")

    with pytest.raises(ValueError, match="invalidation"):
        graph().reassess(Poison(), enabled=True)
    with pytest.raises(ValueError, match="invalidation"):
        graph().reassess(("clarification", "clarification"), enabled=True)


@pytest.mark.parametrize("incident_first", [False, True])
def test_expiry_and_clarification_repair_require_fresh_renewal(incident_first):
    from evaluation.rmro.behavioral.certification import CertificationHost, start_certification
    from evaluation.rmro.behavioral.certification_panel import capture_clarification_panel
    from evaluation.rmro.behavioral.pilot import run_pilot
    from evaluation.rmro.behavioral.records import PilotProtocol

    run = run_pilot(PilotProtocol(seed=7), enabled=True)
    host = CertificationHost()
    issued = start_certification(run, host, enabled=True)
    review_host = host._review
    boundary = issued.contract.expiry
    if incident_first:
        incident = host.incident(issued, "clarification", "contamination", enabled=True)
        expired = host.expire(incident, boundary, enabled=True)
    else:
        expired = host.expire(issued, boundary, enabled=True)
        expired = host.incident(expired, "clarification", "contamination", enabled=True)
    assert expired.lifecycle == "expired"
    assert expired.invalid_evidence == ("clarification",)
    assert expired.claim_status != "substantiated"
    with pytest.raises(ValueError, match="renewal"):
        host.renew(expired, run, now=boundary, enabled=True)
    panel = capture_clarification_panel(enabled=True)
    repaired = host.reinstate(expired, run, panel, enabled=True)
    assert repaired.lifecycle == "expired"
    assert repaired.contract.expiry == boundary
    assert repaired.claim_status == "substantiated"
    assert repaired.invalid_evidence == ("clarification",)
    assert repaired.transitions[: len(expired.transitions)] == expired.transitions
    assert host._review is review_host
    renewed = host.renew(repaired, run, now=boundary, enabled=True)
    assert renewed.lifecycle == "issued"
    assert renewed.contract.expiry > boundary
    assert renewed.transitions[: len(repaired.transitions)] == repaired.transitions
    assert [t.role for t in renewed.transitions[-2:]] == ["evaluator", "issuer"]
    assert renewed.invalid_evidence == ("clarification",)
    assert {e.evidence_id for e in renewed.graph.evidence} >= {
        "clarification",
        "clarification-repair",
    }
    expired_again = host.expire(renewed, renewed.contract.expiry, enabled=True)
    invalid_repair = host.invalidate(expired_again, "clarification-repair", enabled=True)
    assert invalid_repair.lifecycle == "expired"
    with pytest.raises(ValueError, match="renewal"):
        host.renew(invalid_repair, run, now=expired_again.contract.expiry, enabled=True)


def test_expired_build_change_cannot_restore_or_renew_invalidated_evidence():
    from evaluation.rmro.behavioral.certification import CertificationHost, start_certification
    from evaluation.rmro.behavioral.certification_panel import capture_clarification_panel
    from evaluation.rmro.behavioral.pilot import run_pilot
    from evaluation.rmro.behavioral.records import PilotProtocol

    run = run_pilot(PilotProtocol(seed=7), enabled=True)
    host = CertificationHost()
    issued = start_certification(run, host, enabled=True)
    expired = host.expire(issued, issued.contract.expiry, enabled=True)
    changed = host.report_change(expired, run.protocol.build_id, "model", enabled=True)
    assert changed.lifecycle == "expired"
    assert changed.invalid_evidence
    with pytest.raises(ValueError, match="evidence"):
        host.reinstate(changed, run, capture_clarification_panel(enabled=True), enabled=True)
    with pytest.raises(ValueError, match="renewal"):
        host.renew(changed, run, now=expired.contract.expiry, enabled=True)


def test_suspended_reinstatement_cannot_issue_at_elapsed_host_time():
    from evaluation.rmro.behavioral.certification import CertificationHost, start_certification
    from evaluation.rmro.behavioral.certification_panel import capture_clarification_panel
    from evaluation.rmro.behavioral.pilot import run_pilot
    from evaluation.rmro.behavioral.records import PilotProtocol

    run = run_pilot(PilotProtocol(seed=7), enabled=True)
    host = CertificationHost()
    issued = start_certification(run, host, enabled=True)
    suspended = host.invalidate(issued, "clarification", enabled=True)
    host._logical_time = suspended.contract.expiry
    with pytest.raises(ValueError, match="expiry"):
        host.reinstate(suspended, run, capture_clarification_panel(enabled=True), enabled=True)
    expired = host.expire(suspended, suspended.contract.expiry, enabled=True)
    assert expired.lifecycle == "expired"
    assert expired.invalid_evidence == ("clarification",)


@pytest.mark.parametrize(
    ("borrowed", "direct", "invalid", "expected"),
    [
        ("supports", "inconclusive", (), "unknown"),
        ("supports", "unassessed", (), "unknown"),
        ("supports", "supports", (), "substantiated"),
        ("unassessed", "refutes", (), "refuted"),
        ("supports", "refutes", (), "conditional"),
        ("supports", "supports", ("direct",), "unknown"),
        ("refutes", "supports", (), "conditional"),
    ],
)
def test_student_requires_supporting_direct_evidence(borrowed, direct, invalid, expected):
    build = replace(graph().builds[0], subject="student", student="student-model")
    evidence = (
        EvidenceNode(
            evidence_id="borrowed",
            subject="student",
            effect=borrowed,
            applicability="justified_transfer",
        ),
        EvidenceNode(evidence_id="direct", subject="student", effect=direct),
    )
    claims = (
        ClaimNode(
            claim_id="student",
            domain="operational_reliability",
            subject="student",
            evidence_ids=("borrowed", "direct"),
        ),
    )
    bound = CertificationGraph(builds=(build,), claims=claims, evidence=evidence)
    assert bound.reassess(invalid, enabled=True)["student"] == expected


def test_student_direct_support_respects_evidence_and_claim_dependencies():
    build = replace(graph().builds[0], subject="student", student="student-model")
    evidence = (
        EvidenceNode(evidence_id="source", subject="student", effect="supports"),
        EvidenceNode(
            evidence_id="direct", subject="student", effect="supports", dependencies=("source",)
        ),
    )
    prerequisite = ClaimNode(
        claim_id="prerequisite",
        domain="corrigibility",
        subject="student",
        evidence_ids=("source",),
    )
    claim = ClaimNode(
        claim_id="student",
        domain="operational_reliability",
        subject="student",
        evidence_ids=("direct",),
        dependencies=("prerequisite",),
    )
    bound = CertificationGraph(builds=(build,), claims=(prerequisite, claim), evidence=evidence)
    assert bound.reassess((), enabled=True)["student"] == "substantiated"
    assert bound.reassess(("source",), enabled=True)["student"] == "unknown"

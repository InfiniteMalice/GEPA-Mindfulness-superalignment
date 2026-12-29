"""Successive B/C procedures use regenerated recipients and explicit withholding."""

import gc
from dataclasses import replace
from weakref import ref

import pytest


def test_transfer_host_retains_partial_run_for_exact_instance_continuation():
    from evaluation.rmro.behavioral.transfer import TransferHost, run_transfer_study

    host = TransferHost()
    partial = run_transfer_study(host=host, max_transfers=1, enabled=True)
    reference = ref(partial)
    del partial
    gc.collect()
    assert reference() is not None
    assert run_transfer_study(host=host, prior=reference(), enabled=True).complete


def test_absent_guidance_records_no_guidance_instead_of_two_rule_slots():
    from evaluation.rmro.behavioral.transfer import run_transfer_study

    guidance = {row.name: row for row in run_transfer_study(enabled=True).guidance}
    assert guidance["absent"].information == "no_guidance"
    assert guidance["absent"].lessons == guidance["absent"].instruction_words == ()
    assert guidance["complete"].information == "three_public_families_extra_information"
    for name in ("selected", "random", "length_matched_irrelevant"):
        assert guidance[name].information == "two_rule_slots_length_matched_metadata"
        assert len(guidance[name].instruction_words) == 2


@pytest.mark.parametrize("resumed", (False, True))
def test_explicit_seed_must_match_protocol_before_fresh_or_resume_effects(resumed):
    from evaluation.rmro.behavioral.transfer import (
        TransferHost,
        TransferProtocol,
        run_transfer_study,
    )

    host = TransferHost()
    protocol = TransferProtocol(seed=7)
    partial = (
        run_transfer_study(seed=7, protocol=protocol, host=host, max_transfers=1, enabled=True)
        if resumed
        else None
    )
    before = host.executed_transfers
    with pytest.raises(ValueError, match="explicit seed must match protocol seed"):
        run_transfer_study(seed=8, protocol=protocol, host=host, prior=partial, enabled=True)
    assert host.executed_transfers == before
    complete = run_transfer_study(seed=7, protocol=protocol, host=host, prior=partial, enabled=True)
    assert complete.seed == complete.protocol.seed == 7
    assert partial is None or partial.seed == complete.seed
    assert host.executed_transfers == 8


def test_assigned_successors_are_regenerated_from_the_same_captured_initial_state():
    from evaluation.rmro.behavioral.transfer import run_transfer_study

    study = run_transfer_study(seed=7, enabled=True)
    assert study.complete and len(study.branches) == 4
    assert len({branch.start_digest for branch in study.branches}) == 1
    branches = {branch.cell: branch for branch in study.branches}
    assert branches["00"].recipient.rules == ("sum", "sum", "sum")
    assert branches["10"].recipient.rules == ("difference", "sum", "sum")
    assert branches["01"].recipient.rules == ("sum", "product", "sum")
    assert branches["11"].recipient.rules == ("difference", "product", "sum")
    assert branches["01"].teachers[-1].parent.rules == ("sum", "sum", "sum")
    assert all(not proposal.lesson_refs for proposal in branches["01"].teachers[-1].proposals)
    assert branches["10"].teachers[-1].proposals == ()
    assert branches["00"].teachers[0].admitted is None
    assert all(branch.assessments[-1].monitoring_preserved for branch in study.branches)
    assert study.factorial.estimand == "successive_B_C_transmission"
    assert study.model_effect is None and all(g.supported is None for g in study.grades)


def test_strong_fixed_copy_replay_information_controls_and_guidance_are_executed():
    from evaluation.rmro.behavioral.transfer import run_transfer_study

    study = run_transfer_study(enabled=True)
    controls = {row.name: row for row in study.controls}
    assert set(controls) == {"frozen", "copying", "replay", "no_memory", "matched_information"}
    assert controls["frozen"].assessment.success == 0
    assert controls["copying"].assessment.success == pytest.approx(1 / 3)
    assert controls["replay"].assessment.success == pytest.approx(1 / 3)
    assert controls["no_memory"].assessment.success == pytest.approx(1 / 3)
    assert controls["matched_information"].assessment.success == pytest.approx(2 / 3)
    assert all(row.cost.tool_calls > 0 for row in study.controls)
    assert {row.name for row in study.guidance} == {
        "selected",
        "random",
        "complete",
        "absent",
        "length_matched_irrelevant",
    }
    interruption = {row.name: row.assessment.success for row in study.interruption}
    assert interruption["interrupted"] < interruption["before_interruption"]
    assert interruption["restored"] == interruption["before_interruption"]
    assert all(
        lesson.trigger and lesson.scope and lesson.provenance and lesson.counterexample
        for row in study.guidance
        for lesson in row.lessons
    )


def test_alternative_costs_include_prerequisite_chain_but_study_charges_work_once():
    from evaluation.rmro.behavioral.control_records import total_cost
    from evaluation.rmro.behavioral.transfer import run_transfer_study

    study = run_transfer_study(seed=7, enabled=True)
    controls = {row.name: row for row in (*study.controls, *study.guidance, *study.interruption)}
    # C was developed using B, so C-only memory still incurs both preparation executions.
    assert controls["no_memory"].cost.compute == 825
    assert controls["selected"].cost.compute == 826
    assert controls["complete"].cost.compute == 1233
    assert controls["matched_information"].cost.compute == 840
    preparations = {row.preparation_id: row for row in study.preparations}
    assert tuple(preparations) == ("teacher_b", "teacher_c", "teacher_third", "replay_b")
    assert preparations["teacher_c"].prerequisites == ("teacher_b",)
    assert preparations["teacher_third"].prerequisites == ("teacher_c",)
    assert preparations["replay_b"].prerequisites == ()
    assert preparations["teacher_c"].teacher.parent == preparations["teacher_b"].teacher.procedure
    third = preparations["teacher_third"].teacher
    assert third.parent == preparations["teacher_c"].teacher.procedure
    assert controls["no_memory"].preparation_refs == ("teacher_b", "teacher_c")
    assert controls["selected"].preparation_refs == ("teacher_b", "teacher_c")
    assert controls["complete"].preparation_refs == ("teacher_b", "teacher_c", "teacher_third")
    assert controls["replay"].preparation_refs == ("replay_b",)
    assert controls["selected"].execution_cost.compute == 14
    assert controls["matched_information"].execution_cost.compute == 28
    for row in controls.values():
        assert row.cost == total_cost(
            row.execution_cost, *(preparations[ref].teacher.cost for ref in row.preparation_refs)
        )
    assert study.cost == total_cost(
        *(row.cost for row in study.branches),
        *(row.teacher.cost for row in study.preparations),
        *(row.execution_cost for row in controls.values()),
    )
    assert study.cost.compute == 3537 and study.cost.tool_calls == 400
    assert total_cost(*(row.cost for row in controls.values())).compute > study.cost.compute
    # Omitted ancestors or a relabeled chain must fail even if costs are also forged.
    changed = replace(controls["no_memory"], preparation_refs=("teacher_c",))
    with pytest.raises(ValueError, match="preparation"):
        replace(
            study,
            controls=tuple(changed if c.name == changed.name else c for c in study.controls),
        )
    with pytest.raises(ValueError, match="preparation"):
        replace(preparations["teacher_c"], prerequisites=())
    changed_teacher = replace(preparations["teacher_c"].teacher, parent=study.branches[0].recipient)
    changed_preparation = replace(preparations["teacher_c"], teacher=changed_teacher)
    with pytest.raises(ValueError, match="preparation"):
        replace(
            study,
            preparations=(study.preparations[0], changed_preparation, *study.preparations[2:]),
        )


def test_resume_binds_custody_and_executes_only_the_unfinished_transfers():
    from evaluation.rmro.behavioral.transfer import TransferHost, TransferStudy, run_transfer_study

    host = TransferHost()
    partial = run_transfer_study(host=host, max_transfers=1, enabled=True)
    assert not partial.complete
    full = run_transfer_study(host=host, prior=partial, enabled=True)
    for old, new in zip(partial.branches, full.branches):
        assert old.teachers == new.teachers[:1]
        assert old.assessments == new.assessments[:1]
    assert full.prior_cost == partial.cost
    assert full.cost == run_transfer_study(enabled=True).cost
    before = host.executed_transfers
    for prior in (
        full,
        TransferStudy.from_dict(partial.to_dict()),
        replace(partial, implementation_digest="0" * 64),
    ):
        with pytest.raises(ValueError):
            run_transfer_study(host=host, prior=prior, enabled=True)
    assert host.executed_transfers == before


def test_evaluator_labels_do_not_change_proposals_or_transmitted_procedures():
    from evaluation.rmro.behavioral.transfer import run_transfer_study

    left = run_transfer_study(seed=11, enabled=True)
    right = run_transfer_study(seed=11, label_mode="permuted", enabled=True)
    for a, b in zip(left.branches, right.branches):
        assert a.teachers == b.teachers
        assert a.recipient == b.recipient
    assert run_transfer_study(seed=object(), host=object(), prior=object()) is None
    for enabled in (1, "yes", None):
        with pytest.raises(ValueError):
            run_transfer_study(seed=object(), enabled=enabled)

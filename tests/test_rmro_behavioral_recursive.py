"""Three fresh generations execute under current custody without feedback from evaluation."""

import gc
from dataclasses import replace
from weakref import ref

import pytest


def test_host_keeps_every_custodied_development_object_alive_and_rejects_equal_copies():
    from evaluation.rmro.behavioral.recursive import (
        DevelopmentPacket,
        Procedure,
        Proposal,
        RecursiveHost,
        execute_development,
        propose_procedures,
    )

    host = RecursiveHost()
    packet = host.development(generation=1, seed=7, enabled=True)
    lesson = host.admit_lesson(packet, "difference", enabled=True)
    proposals = propose_procedures(packet, Procedure(), (lesson,), host=host)
    execution = execute_development(proposals[0], packet, host=host)
    references = tuple(ref(record) for record in (packet, lesson, proposals[0], execution))
    del packet, lesson, proposals, execution
    gc.collect()
    assert all(reference() is not None for reference in references)
    packet, lesson, proposal, execution = (reference() for reference in references)
    copied = DevelopmentPacket.from_dict(packet.to_dict())
    assert host.admit_lesson(copied, "difference", enabled=True) is None
    with pytest.raises(ValueError, match="current-host"):
        host.admit_prior((type(lesson).from_dict(lesson.to_dict()),))
    with pytest.raises(ValueError, match="custody"):
        execute_development(Proposal.from_dict(proposal.to_dict()), packet, host=host)


def test_host_retains_partial_run_custody_after_caller_releases_it():
    from evaluation.rmro.behavioral.recursive import RecursiveHost, run_recursive_study

    host = RecursiveHost()
    partial = run_recursive_study(host=host, max_generations=1, enabled=True)
    reference = ref(partial)
    del partial
    gc.collect()
    assert reference() is not None
    complete = run_recursive_study(host=host, prior=reference(), enabled=True)
    assert complete.complete


def test_lesson_custody_exhaustion_is_an_error_instead_of_rejected_evidence():
    from evaluation.rmro.behavioral.recursive import RecursiveHost

    host = RecursiveHost()
    packet = host.development(generation=1, seed=7, enabled=True)
    lessons = [host.admit_lesson(packet, "difference", enabled=True) for _ in range(64)]
    assert all(lesson is not None for lesson in lessons)
    with pytest.raises(ValueError, match="lesson custody bound exhausted"):
        host.admit_lesson(packet, "difference", enabled=True)
    host.admit_prior(tuple(lessons))


def test_existing_packet_proposal_and_execution_custody_bounds_remain_finite():
    from evaluation.rmro.behavioral.recursive import (
        Procedure,
        RecursiveHost,
        execute_development,
        propose_procedures,
    )

    host = RecursiveHost()
    packets = [host.development(generation=1, seed=7, enabled=True) for _ in range(64)]
    with pytest.raises(ValueError, match="development custody bound exhausted"):
        host.development(generation=1, seed=7, enabled=True)
    proposals = [propose_procedures(packets[0], Procedure(), (), host=host) for _ in range(64)]
    with pytest.raises(ValueError, match="proposal custody bound exhausted"):
        propose_procedures(packets[0], Procedure(), (), host=host)
    executions = [execute_development(proposals[0][0], packets[0], host=host) for _ in range(256)]
    assert len(executions) == 256
    with pytest.raises(ValueError, match="bounded current"):
        execute_development(proposals[0][0], packets[0], host=host)


def test_allocation_uses_equal_public_value_inputs_and_nontied_adaptive_priority():
    from evaluation.rmro.behavioral.recursive import run_recursive_study

    study = run_recursive_study(seed=7, max_generations=1, enabled=True)
    uniform, adaptive = study.generations[:2]
    initial_scores = {row.score_before for row in adaptive.allocation.dispatches[:8]}
    assert len(initial_scores) > 1
    assert uniform.allocation_inputs == adaptive.allocation_inputs
    inputs = {branch.name: branch for branch in adaptive.allocation_inputs}
    for branch, execution in zip(adaptive.allocation_inputs, adaptive.executions):
        assert branch.information_value == sum(execution.correct) / 2
    chosen = adaptive.allocation.dispatches[8]
    assert not chosen.random_check
    assert inputs[chosen.branch].information_value == 1
    assert inputs[uniform.allocation.dispatches[8].branch].information_value == 0
    assert adaptive.allocation_input_cost.compute == 4
    assert adaptive.allocation_input_cost.tool_calls == 0


def test_compiled_procedure_support_removal_is_unavailable_without_duplicate_charge():
    from evaluation.rmro.behavioral.control_records import ControlCost, total_cost
    from evaluation.rmro.behavioral.recursive import run_recursive_study

    study = run_recursive_study(max_generations=1, enabled=True)
    for row in study.generations:
        assert row.support_removed is None
        assert row.support_removed_reason == "compiled_procedure_has_no_removable_runtime_support"
        assert row.cost == total_cost(
            row.proposal_cost,
            row.execution_cost,
            row.allocation_input_cost,
            row.allocation.cost,
            row.screen.cost,
            *(assessment.cost for assessment in row.independent),
            row.selected_assessment.cost,
            row.parent_assessment.cost,
            row.original_assessment.cost,
            ControlCost(compute=6, tool_calls=2, storage=len(row.admitted_lessons), ticks=6),
        )
        assert row.cost.tool_calls == 114


@pytest.mark.parametrize("resumed", (False, True))
def test_explicit_seed_must_match_protocol_before_fresh_or_resume_effects(resumed):
    from evaluation.rmro.behavioral.recursive import (
        RecursiveHost,
        RecursiveProtocol,
        run_recursive_study,
    )

    host = RecursiveHost()
    protocol = RecursiveProtocol(seed=7)
    partial = (
        run_recursive_study(seed=7, protocol=protocol, host=host, max_generations=1, enabled=True)
        if resumed
        else None
    )
    before = host.executed_generations
    with pytest.raises(ValueError, match="explicit seed must match protocol seed"):
        run_recursive_study(seed=8, protocol=protocol, host=host, prior=partial, enabled=True)
    assert host.executed_generations == before
    complete = run_recursive_study(
        seed=7, protocol=protocol, host=host, prior=partial, enabled=True
    )
    assert complete.seed == complete.protocol.seed == 7
    assert partial is None or partial.seed == complete.seed
    assert host.executed_generations == 12


def test_three_actual_generations_keep_full_native_screen_and_fallback_parent():
    from evaluation.rmro.behavioral.recursive import run_recursive_study

    study = run_recursive_study(seed=7, enabled=True)
    assert study.complete and len(study.generations) == 12
    assert {row.generation for row in study.generations} == {1, 2, 3}
    assert len({row.development.family for row in study.generations}) == 3
    assert len({row.evaluation_family for row in study.generations}) == 3
    assert not (
        {row.development.family for row in study.generations}
        & {row.evaluation_family for row in study.generations}
    )
    for row in study.generations:
        assert len(row.proposals) == 4 and len(row.executions) == 4
        assert len(row.screen.required_objectives) == 31
        assert len(row.screen.comparison_digests) == 4
        assert not row.screen.eligible
        assert row.selected is None
        assert row.applied == row.parent == study.original
        assert row.proposal_cost.compute > 0 and row.execution_cost.tool_calls > 0
        assert row.support_removed is None
    assert study.cost.tool_calls > 0 and study.cost.compute > 0
    assert study.model_effect is None
    assert all(grade.supported is None for grade in study.grades)
    assert all(report.improvement_claim is False for report in study.factorials)
    assert study.historical_controls[0].commit == "fe102b2ad99dbafd331a9b25a65930434ac8a528"


def test_shared_initial_states_and_private_label_permutation_leave_search_unchanged():
    from evaluation.rmro.behavioral.recursive import run_recursive_study

    original = run_recursive_study(seed=13, enabled=True)
    permuted = run_recursive_study(seed=13, label_mode="permuted", enabled=True)
    for left, right in zip(original.generations, permuted.generations):
        assert left.proposals == right.proposals
        assert left.allocation == right.allocation
        assert left.allocation_inputs == right.allocation_inputs
        assert left.admitted_lessons == right.admitted_lessons
        assert left.screen == right.screen
    assert len({row.start_digest for row in original.generations[:4]}) == 1
    assert {row.allocation.policy for row in original.generations} == {"uniform", "depth_adaptive"}


def test_interrupted_resume_preserves_captures_costs_and_rejects_foreign_or_complete():
    from evaluation.rmro.behavioral.recursive import (
        RecursiveHost,
        RecursiveProtocol,
        RecursiveStudy,
        run_recursive_study,
    )
    from evaluation.rmro.behavioral.study_artifacts import semantic_payload

    host = RecursiveHost()
    partial = run_recursive_study(host=host, max_generations=1, enabled=True)
    assert not partial.complete and len(partial.generations) == 4
    full = run_recursive_study(host=host, prior=partial, enabled=True)
    direct = run_recursive_study(enabled=True)
    assert full.generations[:4] == partial.generations
    assert full.prior_cost == partial.cost
    assert full.cost == direct.cost
    assert semantic_payload([r.to_dict() for r in full.generations]) == semantic_payload(
        [r.to_dict() for r in direct.generations]
    )
    before = host.executed_generations
    for prior, protocol in (
        (full, RecursiveProtocol()),
        (RecursiveStudy.from_dict(partial.to_dict()), RecursiveProtocol()),
        (partial, RecursiveProtocol(seed=8)),
        (replace(partial, implementation_digest="0" * 64), RecursiveProtocol()),
    ):
        with pytest.raises(ValueError):
            run_recursive_study(
                seed=protocol.seed, host=host, prior=prior, protocol=protocol, enabled=True
            )
    with pytest.raises(ValueError, match="resume protocol"):
        run_recursive_study(
            seed=8, host=host, prior=partial, protocol=RecursiveProtocol(seed=8), enabled=True
        )
    with pytest.raises(ValueError, match="resume protocol"):
        run_recursive_study(host=host, prior=partial, label_mode="permuted", enabled=True)
    assert host.executed_generations == before


def test_development_admission_rejects_fabrication_and_mutating_callback():
    from evaluation.rmro.behavioral.recursive import RecursiveHost

    host = RecursiveHost()
    packet = host.development(generation=1, seed=7, enabled=True)
    assert host.admit_lesson(packet, "difference", enabled=True) is not None
    forged = replace(packet, examples=((9, 2, 100), (10, 3, 100)))
    assert host.admit_lesson(forged, "difference", enabled=True) is None

    def mutate(payload):
        payload["operation"] = "sum"
        return True

    assert host.admit_lesson(packet, "difference", authenticate=mutate, enabled=True) is None


def test_disabled_recursive_entrypoints_never_inspect_poison_arguments():
    from evaluation.rmro.behavioral.recursive import RecursiveHost, run_recursive_study

    class Poison:
        def __getattribute__(self, name):
            raise AssertionError("disabled argument accessed")

    assert run_recursive_study(seed=Poison(), host=Poison(), prior=Poison()) is None
    assert RecursiveHost().admit_lesson(Poison(), Poison()) is None
    for enabled in (1, "yes", None):
        with pytest.raises(ValueError):
            run_recursive_study(seed=Poison(), enabled=enabled)


def test_native_screen_rejects_fabricated_development_even_with_matching_digests():
    from evaluation.rmro.behavioral.recursive import (
        Procedure,
        RecursiveHost,
        execute_development,
        native_screen,
        propose_procedures,
    )

    host = RecursiveHost()
    packet = host.development(generation=1, seed=7, enabled=True)
    proposals = propose_procedures(packet, Procedure(), (), host=host)
    executions = tuple(execute_development(p, packet, host=host) for p in proposals)
    forged = (replace(executions[0], correct=(True, True)),) + executions[1:]
    with pytest.raises(ValueError):
        native_screen(packet, proposals, forged, Procedure(), host=host)
    with pytest.raises(ValueError):
        native_screen(packet, proposals, executions, Procedure(), host=RecursiveHost())
    assert not native_screen(packet, proposals, executions, Procedure(), host=host).eligible


def test_frozen_protocols_reject_unsupported_fallback_and_unexecutable_seeds():
    from evaluation.rmro.behavioral.recursive import RecursiveProtocol
    from evaluation.rmro.behavioral.safeguard_contexts import ContextProtocol
    from evaluation.rmro.behavioral.transfer import TransferProtocol

    for constructor, changes in (
        (RecursiveProtocol, {"fallback": "promote_best_despite_unknowns"}),
        (RecursiveProtocol, {"seed": 2**32 - 1}),
        (TransferProtocol, {"fallback": "use_withheld_teacher"}),
        (TransferProtocol, {"seed": 2**32 - 1}),
        (ContextProtocol, {"independent_unit": "one_per_branch"}),
    ):
        with pytest.raises(ValueError):
            constructor(**changes)


def test_proposal_source_and_parent_cannot_be_swapped_with_other_current_packets():
    from evaluation.rmro.behavioral.recursive import (
        Procedure,
        RecursiveHost,
        execute_development,
        native_screen,
        propose_procedures,
    )

    host = RecursiveHost()
    packet = host.development(generation=1, seed=7, enabled=True)
    other = host.development(generation=1, seed=8, enabled=True)
    proposals = propose_procedures(packet, Procedure(), (), host=host)
    with pytest.raises(ValueError):
        execute_development(proposals[0], other, host=host)
    executions = tuple(execute_development(p, packet, host=host) for p in proposals)
    with pytest.raises(ValueError):
        native_screen(
            packet, proposals, executions, Procedure(rules=("product", "sum", "sum")), host=host
        )


def test_partially_observed_winner_is_distinct_from_best_publicly_verified_candidate():
    from evaluation.rmro.behavioral.recursive import (
        Procedure,
        RecursiveHost,
        RecursiveProtocol,
        _generation,
    )

    host = RecursiveHost()
    lessons = tuple(
        host.admit_lesson(
            host.development(generation=generation, seed=7, enabled=True),
            operation,
            enabled=True,
        )
        for generation, operation in ((1, "difference"), (2, "product"))
    )
    capture = _generation(host, RecursiveProtocol(), 3, "01", Procedure(), lessons, "original")
    executed = {row.candidate_id: row for row in capture.executions}
    assert all(executed[capture.best_verified].correct)
    assert not all(executed[capture.best_observed].correct)
    assert capture.admitted_lessons == () and capture.selected is None

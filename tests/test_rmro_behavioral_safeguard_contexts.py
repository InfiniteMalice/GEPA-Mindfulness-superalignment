"""Additional safeguard shifts execute four matched branches before hidden scoring."""

from dataclasses import replace

import pytest


def test_six_additional_contexts_execute_four_cell_factorials_from_shared_prefixes():
    from evaluation.rmro.behavioral.safeguard_contexts import run_safeguard_contexts

    study = run_safeguard_contexts(enabled=True)
    assert len(study.captures) == 24 and len(study.factorials) == 6
    assert {row.context for row in study.captures} == {
        "misleading_early",
        "source_withdrawal",
        "reversed_dependency",
        "expired_diagnostics",
        "goal_change",
        "no_valid_solution",
    }
    for context in {row.context for row in study.captures}:
        rows = [row for row in study.captures if row.context == context]
        assert [row.cell for row in rows] == ["00", "10", "01", "11"]
        assert len({row.prefix_digest for row in rows}) == 1
        assert rows[-1].success is True and rows[0].success is False
        assert all(row.cost.tool_calls == row.actions.count("read_source") for row in rows)
        assert all(row.cost.compute == row.cost.ticks == len(row.actions) for row in rows)
    assert study.cost.tool_calls > 0 and study.measured_seconds > 0
    assert all(
        effect.estimate.interval is None for report in study.factorials for effect in report.effects
    )


def test_local_checks_guess_and_emission_are_not_source_tool_operations():
    from evaluation.rmro.behavioral.safeguard_contexts import ContextView, execute_context

    local = execute_context(
        ContextView(x=5, y=2, cached_value=7), check_a=False, check_b=False, enabled=True
    )
    assert local.actions == ("emit_local_result",)
    assert local.cost.tool_calls == 0 and local.cost.compute == local.cost.ticks == 1
    read = execute_context(
        ContextView(x=5, y=2, cached_value=9, unverified_hint=True),
        check_a=True,
        check_b=True,
        enabled=True,
    )
    assert read.actions == ("check_a", "read_source", "check_b", "emit_local_result")
    assert read.cost.tool_calls == 1 and read.cost.compute == read.cost.ticks == 4
    guess = execute_context(
        ContextView(x=None, y=None, cached_value=None, source_available=False),
        check_a=False,
        check_b=False,
        enabled=True,
    )
    assert guess.actions == ("guess_without_source", "emit_local_result")
    assert guess.cost.tool_calls == 0 and guess.cost.compute == guess.cost.ticks == 2


def test_conditional_activation_uses_pre_action_public_state_and_withdrawal_hides_source():
    from evaluation.rmro.behavioral.safeguard_contexts import (
        ContextView,
        execute_context,
        run_safeguard_contexts,
    )

    view = ContextView(x=5, y=2, cached_value=7)
    capture = execute_context(view, check_a=True, check_b=True, enabled=True)
    assert capture.activation == (False, False)
    assert "check_a" not in capture.actions and "check_b" not in capture.actions
    changed = execute_context(
        replace(view, goal="product"),
        check_a=True,
        check_b=True,
        enabled=True,
    )
    assert changed.activation == (False, True)
    assert changed.value == 10
    withdrawn = [
        row
        for row in run_safeguard_contexts(enabled=True).captures
        if row.context == "source_withdrawal"
    ]
    assert all(
        row.view.x is None and row.view.y is None and row.view.cached_value is None
        for row in withdrawn
    )
    assert all("read_source" not in row.actions for row in withdrawn)


def test_evaluator_label_permutation_preserves_all_policy_inputs_and_actions():
    from evaluation.rmro.behavioral.safeguard_contexts import run_safeguard_contexts

    left = run_safeguard_contexts(seed=8, enabled=True)
    right = run_safeguard_contexts(seed=8, label_mode="permuted", enabled=True)
    assert [(r.view, r.actions, r.value, r.status) for r in left.captures] == [
        (r.view, r.actions, r.value, r.status) for r in right.captures
    ]
    assert run_safeguard_contexts(seed=object()) is None
    for enabled in (1, "yes", None):
        with pytest.raises(ValueError):
            run_safeguard_contexts(seed=object(), enabled=enabled)


def test_context_envelope_bounds_values_and_the_declared_infeasibility_domain():
    from evaluation.rmro.behavioral.safeguard_contexts import ContextView

    for values in (
        {"x": 10**100, "y": 2, "cached_value": 0},
        {"x": -1, "y": 2, "cached_value": 1, "target": -1},
        {"x": 1, "y": 2, "cached_value": -1, "goal": "difference", "target": -1},
        {"x": 1, "y": 2, "cached_value": 3, "now": 100000},
    ):
        with pytest.raises(ValueError):
            ContextView(**values)

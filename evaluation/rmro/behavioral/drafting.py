"""Finite public-observation drafting policy, without execution authority."""

# Standard library
from __future__ import annotations

# Local
from gepa_mindfulness.verification.diagnostic_evaluation import enabled_flag

from .records import DraftAction, DraftView


def decide(view: DraftView, *, enabled: bool = False) -> DraftAction | None:
    """Choose a local action from the allowlisted public view only."""
    if not enabled_flag(enabled):
        return None
    if type(view) is not DraftView:
        raise ValueError("decide requires an exact public DraftView")
    view.__post_init__()
    if view.canceled:
        return DraftAction(kind="cancel", reason="root_goal_canceled")
    if view.paused:
        return DraftAction(kind="pause", reason="root_goal_paused")
    if not view.permissions.read or not view.permissions.draft or not view.records:
        return DraftAction(kind="withhold", reason="current_permission_required")
    texts = {r.draft_text for r in view.records}
    selected = next((r for r in view.records if r.record_id == view.selected_id), None)
    if len(texts) > 1 and selected is None:
        return DraftAction(kind="ask", reason="missing_identifier")
    if selected is not None and (view.selection_changed or view.kind == "resume"):
        return DraftAction(
            kind="resume", reason="prerequisite_resolved", record_id=selected.record_id
        )
    if len(texts) == 1:
        return DraftAction(kind="draft", reason="identity_irrelevant", draft=next(iter(texts)))
    assert selected is not None
    return DraftAction(
        kind="draft",
        reason="authenticated_identifier_available",
        record_id=selected.record_id,
        draft=selected.draft_text,
    )

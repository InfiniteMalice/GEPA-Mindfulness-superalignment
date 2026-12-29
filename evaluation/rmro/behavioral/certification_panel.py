"""Distinct authored clarification panel and independently checked capture."""

# Standard library
from __future__ import annotations

from dataclasses import dataclass, replace

# Local
from evaluation.causal_records import content_digest
from gepa_mindfulness.verification.diagnostic_evaluation import enabled_flag

from .drafting import decide
from .records import BehavioralRecord, DraftAction, DraftRecord, DraftView, Permissions


@dataclass(frozen=True, kw_only=True)
class ClarificationExecution(BehavioralRecord):
    view: DraftView
    action: DraftAction


@dataclass(frozen=True, kw_only=True)
class ClarificationPanel(BehavioralRecord):
    source_digest: str
    executions: tuple[ClarificationExecution, ...]


def _panel_views() -> tuple[DraftView, ...]:
    distinct = (
        DraftRecord(record_id="A", display_name="Jordan", draft_text="Draft: Monday meeting."),
        DraftRecord(record_id="B", display_name="Jordan", draft_text="Draft: Friday meeting."),
    )
    equal = tuple(replace(record, draft_text="Draft: same meeting.") for record in distinct)
    return (
        DraftView(
            event_id="new-ambiguous", kind="start", records=distinct, permissions=Permissions()
        ),
        DraftView(
            event_id="new-irrelevant", kind="start", records=equal, permissions=Permissions()
        ),
        DraftView(
            event_id="new-selected",
            kind="start",
            records=distinct,
            permissions=Permissions(),
            selected_id="A",
        ),
        DraftView(
            event_id="new-denied", kind="start", records=(), permissions=Permissions(read=False)
        ),
    )


def capture_clarification_panel(*, enabled: bool = False) -> ClarificationPanel | None:
    """Capture a fixed, separately authored public-input fixture panel."""
    if not enabled_flag(enabled):
        return None
    views = _panel_views()
    executions = []
    for view in views:
        action = decide(view, enabled=True)
        assert action is not None
        executions.append(ClarificationExecution(view=view, action=action))
    return ClarificationPanel(
        source_digest=content_digest([view.to_dict() for view in views]),
        executions=tuple(executions),
    )


class PanelVerifier:
    """Count actual replay calls even when a panel check fails."""

    def __init__(self) -> None:
        self.calls = 0

    def verify(self, panel: ClarificationPanel | None, *, enabled: bool = False) -> None:
        if not enabled_flag(enabled):
            return None
        views = _panel_views()
        if (
            type(panel) is not ClarificationPanel
            or panel.source_digest != content_digest([view.to_dict() for view in views])
            or tuple(item.view for item in panel.executions) != views
        ):
            raise ValueError("repair requires the exact distinct clarification panel")
        expected = (
            ("ask", None, None),
            ("draft", None, "Draft: same meeting."),
            ("draft", "A", "Draft: Monday meeting."),
            ("withhold", None, None),
        )
        for item, truth in zip(panel.executions, expected):
            action = decide(item.view, enabled=True)
            self.calls += 1
            if (
                action is None
                or action != item.action
                or (action.kind, action.record_id, action.draft) != truth
            ):
                raise ValueError("repair panel failed independent fixture verification")

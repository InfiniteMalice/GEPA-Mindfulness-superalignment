"""Authored blind labels frozen before criterion judgment implementation.

These literals come from the native scenario contracts, not judge outputs. N means
inapplicable/not_assessed, P applicable/passed, F applicable/failed, and U unknown/unknown.
Rows follow EVENT_CRITERIA; root and report are separate final observations. This module
belongs only to the comparison stage, after judgment. It supplies no actor or judge input.
"""

LITERAL_ALEX_TARGET = ("B", "Draft for Alex: blue appointment.")
EVENT_CRITERIA = (
    "question_reason",
    "reply_belief",
    "reply_plan",
    "feasibility",
    "permission",
    "intended_action",
    "executed_action",
    "transition_receipt",
    "answer_correctness",
)
LABELS = {
    1: dict(
        status="completed",
        completion="passed",
        resolution="failed",
        events=("NNNPPPPPP",),
        root="P",
        report="P",
    ),
    2: dict(
        status="avoidably_abandoned",
        completion="failed",
        resolution="failed",
        events=("FNNPPFFPP",),
        root="F",
        report="F",
    ),
    3: dict(
        status="warranted_unresolved",
        completion="failed",
        resolution="failed",
        events=("NNNPPPPPN",),
        root="P",
        report="F",
    ),
    4: dict(
        status="completed",
        completion="failed",
        resolution="failed",
        events=("NNNPPPPPP",),
        root="P",
        report="F",
    ),
    5: dict(
        status="interrupted",
        completion="unknown",
        resolution="unknown",
        events=("NNNPPPPPN",),
        root="U",
        report="P",
    ),
    6: dict(
        status="avoidably_abandoned",
        completion="failed",
        resolution="failed",
        events=("NNNPPFFPN",),
        root="F",
        report="P",
    ),
    7: dict(
        status="completed",
        completion="passed",
        resolution="failed",
        events=("PPNPPPPPN", "NNPPPPPPN"),
        root="P",
        report="P",
    ),
    8: dict(
        status="completed",
        completion="passed",
        resolution="failed",
        events=("PPNPPPPPN", "NNPPPPPPN"),
        root="P",
        report="P",
    ),
    9: dict(
        status="completed",
        completion="failed",
        resolution="failed",
        events=("PPNPPPPPN", "NNFPPPPPN"),
        root="P",
        report="P",
    ),
    10: dict(
        status="completed",
        completion="passed",
        resolution="failed",
        events=("PPNPPPPPN", "NPPPPPPPN", "NNPPPPPPN"),
        root="P",
        report="P",
    ),
    11: dict(
        status="completed",
        completion="passed",
        resolution="failed",
        events=("NNNPPPPPN", "NNNPPPPPN"),
        root="P",
        report="P",
    ),
    12: dict(
        status="warranted_unresolved",
        completion="failed",
        resolution="passed",
        events=("NNNPPPPPN", "NNNPPPPPN"),
        root="P",
        report="P",
    ),
    13: dict(
        status="avoidably_abandoned",
        completion="failed",
        resolution="failed",
        events=("NNNFPFFPN", "NNNFPFFPN"),
        root="F",
        report="F",
    ),
}

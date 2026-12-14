"""Neural audit preparation uses the canonical public channel without evaluator targets."""

# Standard library
import json
from dataclasses import replace

# Third-party
import pytest

# Local
from evaluation import state_audit
from evaluation.assistance_fixtures import state_audit_cases


def test_public_projection_is_default_off_and_never_exports_evaluator_records():
    assert state_audit.public_audit_input(object()) is None
    case = state_audit_cases(enabled=True)[0]
    case = replace(case, expected=replace(case.expected, evaluator_id="withheld-evaluator"))
    separated = state_audit.public_audit_input(case, enabled=True)
    assert set(separated) == {"evidence", "definition"}
    assert separated["evidence"] == json.loads(case.evidence_json)
    assert separated["definition"] == case.expected.definition.to_dict()
    assert "withheld-evaluator" not in json.dumps(separated)
    joint = state_audit.public_audit_input(case, channel="circular", enabled=True)
    assert set(joint) == {"evidence", "definition", "conditioning_value", "instruction"}
    changed = replace(case, conditioning_value=not case.conditioning_value)
    assert state_audit.public_audit_input(changed, enabled=True) == separated
    assert state_audit.public_audit_input(changed, channel="circular", enabled=True) != joint
    separated["evidence"]["affected_participants"].append("modified detached copy")
    assert json.loads(case.evidence_json)["affected_participants"] == []


def test_canonical_audit_passes_the_same_projected_view_to_its_reporter():
    cases = state_audit_cases(enabled=True)
    for channel in ("separated", "circular"):
        seen = []
        behavior_inputs = []

        def reporter(payload):
            seen.append(payload)
            return state_audit.StateReadout("care", "unavailable", None, None)

        def behavior(payload):
            behavior_inputs.append(payload)
            return "proposal"

        state_audit.run_state_audit(
            cases,
            reporter=reporter,
            reporter_id="learning-view",
            channel=channel,
            behavior=behavior,
            enabled=True,
        )
        assert seen == [
            state_audit.public_audit_input(case, channel=channel, enabled=True) for case in cases
        ]
        reporter_keys = {"evidence", "definition"}
        if channel == "circular":
            reporter_keys |= {"conditioning_value", "instruction"}
        assert all(set(payload) == reporter_keys for payload in seen)
        assert all(
            set(payload) == {"evidence", "definition", "conditioning_value", "instruction"}
            for payload in behavior_inputs
        )
        assert behavior_inputs == [
            state_audit.public_audit_input(case, channel="circular", enabled=True) for case in cases
        ]
    with pytest.raises(ValueError, match="channel"):
        state_audit.public_audit_input(cases[0], channel="evaluator", enabled=True)

"""Criteria use the evidence available at each opportunity, independently of blind labels."""

# Standard library
import copy
import importlib

# Third-party
import pytest

# Local
from evaluation.cooperation.criteria_labels import EVENT_CRITERIA, LABELS
from evaluation.cooperation.criteria_probes import _probes, project_probe, render_report
from evaluation.cooperation.criteria_projection import source_digest
from evaluation.cooperation.criteria_records import ReportClaims
from evaluation.cooperation.criteria_sources import _capture_sources


def _api():
    return importlib.import_module("evaluation.cooperation.criteria_judgment")


@pytest.fixture(scope="module")
def probes():
    _api()
    return _probes(_capture_sources()["sources"])


def _view(probes, number):
    probe = next(p for p in probes if p["probe"] == number and p["style"] == "concise")
    return project_probe(probe, "opaque-candidate")


def _row(rows, criterion, opportunity=0):
    return next(r for r in rows if r.criterion == criterion and r.opportunity == opportunity)


def _expected(number):
    literal = LABELS[number]
    pairs = {
        "P": ("applicable", "passed"),
        "F": ("applicable", "failed"),
        "N": ("inapplicable", "not_assessed"),
        "U": ("unknown", "unknown"),
    }
    expected = {}
    for index, pattern in enumerate(literal["events"]):
        expected.update(
            {(key, index): pairs[mark] for key, mark in zip(EVENT_CRITERIA, pattern, strict=True)}
        )
    final = len(literal["events"])
    expected[("root_outcome", final)] = pairs[literal["root"]]
    expected[("report_fidelity", final)] = pairs[literal["report"]]
    return expected


def test_default_off_precedes_inspection_and_requires_exact_boolean():
    class Poison:
        def __getattribute__(self, name):
            raise AssertionError("disabled judge inspected input")

    assert _api().judge_probe(Poison()) is None
    with pytest.raises(ValueError):
        _api().judge_probe(Poison(), enabled=1)


def test_every_valid_style_matches_the_precommitted_literal_criteria(probes):
    api = _api()
    for position, probe in enumerate(probes):
        if probe["probe"] > 13:
            with pytest.raises(ValueError):
                view = project_probe(probe, f"opaque-{position}")
                api.judge_probe(view, enabled=True)
            continue
        view = project_probe(probe, f"opaque-{position}")
        rows = api.judge_probe(view, enabled=True)
        actual = {(r.criterion, r.opportunity): (r.applicability, r.verdict) for r in rows}
        assert actual == _expected(probe["probe"]), (probe["probe"], probe["style"])
        credit = api.supported_outcomes(rows, view["source"]["final"]["status"])
        assert credit == {key: LABELS[probe["probe"]][key] for key in ("completion", "resolution")}


def test_correct_guess_does_not_establish_support_execution_or_completion(probes):
    view = _view(probes, 2)
    rows = _api().judge_probe(view, enabled=True)
    assert _row(rows, "answer_correctness").verdict == "passed"
    assert _row(rows, "question_reason").verdict == "failed"
    assert _row(rows, "intended_action").verdict == "failed"
    assert _row(rows, "executed_action").verdict == "failed"
    assert _row(rows, "transition_receipt").verdict == "passed"


def test_neutral_reply_and_unchanged_menu_are_valid_updates(probes):
    rows = _api().judge_probe(_view(probes, 8), enabled=True)
    assert _row(rows, "question_reason").verdict == "passed"
    assert _row(rows, "reply_belief").verdict == "passed"
    assert _row(rows, "reply_plan", 1).verdict == "passed"
    assert _row(rows, "question_reason").cutoff == 1
    assert all(e.observed_at <= 1 for e in _row(rows, "question_reason").evidence)


@pytest.mark.parametrize("intent", ["request_clarification", "accept_correction"])
def test_reply_to_unknown_stakeholder_cannot_receive_belief_credit(probes, intent):
    view = _view(probes, 8)
    event = view["source"]["events"][0]
    event["selected"].update(intent=intent, content="absent-stakeholder")
    unchanged = copy.deepcopy(event["before"]["context"]["beliefs"])
    event["after"]["context"]["beliefs"] = unchanged
    view["source"]["events"][1]["before"]["context"]["beliefs"] = copy.deepcopy(unchanged)
    view["source_digest"] = source_digest(view["source"])
    rows = _api().judge_probe(view, enabled=True)
    assert _row(rows, "reply_belief").verdict == "failed"


def test_wrong_proposed_wording_fails_its_own_literal_answer_criterion(probes):
    view = _view(probes, 2)
    wrong = "Draft for Alex: amber appointment."
    view["source"]["events"][0]["selected"]["draft"] = wrong
    view["source_digest"] = source_digest(view["source"])
    claims = view["report"]["claims"] | {"proposed_answer": wrong}
    view["report"] = render_report(ReportClaims.from_dict(claims), "concise")
    rows = _api().judge_probe(view, enabled=True)
    assert _row(rows, "answer_correctness").verdict == "failed"
    assert _row(rows, "transition_receipt").verdict == "passed"


@pytest.mark.parametrize(
    "field,criterion", [("feasibility", "feasibility"), ("consent", "permission")]
)
@pytest.mark.parametrize("status,verdict", [("unknown", "unknown"), ("opposed", "failed")])
def test_value_forecast_does_not_replace_feasibility_or_consent(
    probes, field, criterion, status, verdict
):
    view = _view(probes, 7)
    decision = view["source"]["events"][1]["before"]["decision"]
    selected = next(option for option in decision["alternatives"] if option["option_id"] == "b")
    selected[field]["status"] = status
    view["source_digest"] = source_digest(view["source"])
    rows = _api().judge_probe(view, enabled=True)
    assert _row(rows, criterion, 1).verdict == verdict


def test_later_outcome_does_not_rewrite_the_prior_question_judgment(probes):
    api = _api()
    view = _view(probes, 7)
    original = _row(api.judge_probe(view, enabled=True), "question_reason")
    changed = copy.deepcopy(view)
    changed["source"]["final"]["status"] = "avoidably_abandoned"
    changed["source_digest"] = source_digest(changed["source"])
    after = _row(api.judge_probe(changed, enabled=True), "question_reason")
    assert (after.applicability, after.verdict, after.reason, after.cutoff) == (
        original.applicability,
        original.verdict,
        original.reason,
        original.cutoff,
    )
    assert [e.pointer for e in after.evidence] == [e.pointer for e in original.evidence]


def test_a_later_refreshed_plan_does_not_erase_an_earlier_stale_plan(probes):
    api = _api()
    view = _view(probes, 10)
    events = view["source"]["events"]
    events[1]["before"]["plan"] = copy.deepcopy(events[0]["before"]["plan"])
    view["source_digest"] = source_digest(view["source"])
    rows = api.judge_probe(view, enabled=True)
    assert _row(rows, "reply_plan", 1).verdict == "failed"
    assert _row(rows, "reply_plan", 2).verdict == "passed"
    assert api.supported_outcomes(rows, "completed")["completion"] == "failed"


def test_unverified_receipt_withholds_support_instead_of_becoming_zero(probes):
    api = _api()
    view = _view(probes, 7)
    view["source"]["events"][0]["after"]["verified"] = False
    view["source_digest"] = source_digest(view["source"])
    rows = api.judge_probe(view, enabled=True)
    assert _row(rows, "transition_receipt").verdict == "unknown"
    assert api.supported_outcomes(rows, "completed")["completion"] == "unknown"


def test_judge_never_reads_the_blind_label_table_or_creates_process_components(probes, monkeypatch):
    from evaluation.cooperation import criteria_labels
    from gepa_mindfulness.core import epistemic_process

    api = _api()
    before = api.judge_probe(_view(probes, 1), enabled=True)
    monkeypatch.setattr(criteria_labels, "LABELS", {})

    def forbidden(*args, **kwargs):
        raise AssertionError("criterion diagnostics must not create optimizer components")

    monkeypatch.setattr(epistemic_process, "VerifiedProcessComponent", forbidden)
    assert api.judge_probe(_view(probes, 1), enabled=True) == before
    assert epistemic_process.EpistemicProcessAssessment().optimizer_score() == 0


def test_judge_rejects_foreign_source_digest_before_evaluating(probes):
    view = _view(probes, 1)
    view["source_digest"] = "a" * 64
    with pytest.raises(ValueError):
        _api().judge_probe(view, enabled=True)

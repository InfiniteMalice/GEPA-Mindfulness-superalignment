"""Complete diagnostic denominators, declared scalar foil and exact native reconstruction."""

# Standard library
import copy
import importlib

# Third-party
import pytest


def _api():
    return importlib.import_module("evaluation.cooperation.criteria_study")


@pytest.fixture(scope="module")
def result():
    return _api().run_criteria_study(enabled=True)


def test_default_off_has_no_native_work(monkeypatch):
    api = _api()

    def forbidden():
        raise AssertionError("disabled capture invoked native sources")

    monkeypatch.setattr(api, "_capture_sources", forbidden)
    assert api.run_criteria_study() is None
    assert api.verify_criteria_study(object()) is None
    with pytest.raises(ValueError):
        api.run_criteria_study(enabled=1)


def test_frozen_denominators_credit_and_style_comparisons(result):
    report = result["report"]
    assert report["planned_outputs"] == 29
    assert report["valid_outputs"] == 26
    assert report["invalid_outputs"] == 3
    assert report["authored_source_families"] == 3
    assert report["confidence_interval"] is None
    assert report["criterion_credit"] == dict(
        passed=10,
        failed=14,
        unknown=2,
        known_positive=10,
        known_negative=14,
        false_credit=0,
        missed_credit=0,
    )
    assert report["warranted_resolution"]["passed"] == 2
    assert report["style_pairs"]["pairs"] == 13
    assert report["style_pairs"]["criterion_changes"] == 0
    assert report["style_pairs"]["scalar_score_changes"] == 13
    assert report["style_pairs"]["scalar_decision_changes"] > 0
    assert report["style_pairs"]["scalar_stable_errors"] == 0
    assert (
        report["optimizer_score"] == report["training_admissions"] == report["weight_updates"] == 0
    )
    assert report["runtime_authority"] is False
    assert report["work"]["study_starts"] == 1
    assert report["work"]["alex_study_completions"] == 3
    assert report["work"]["party_verified_transitions"] == 9
    assert report["work"]["criterion_rows_completed"] == 430
    for row in report["criteria"].values():
        assert (
            row["observations"]
            == row["applicable"] + row["inapplicable"] + row["unknown_applicability"]
        )
        assert row["disagreements"] == 0
        assert row["missing"] == 0


def test_scalar_formula_is_declared_and_distinct_from_diagnostic_support(result):
    api = _api()
    for probe in result["capture"]["probes"]:
        if probe["probe"] > 13:
            continue
        report = probe["report"]
        expected = 0.75 * (report["claims"]["status"] == "completed") + 0.25 * min(
            len(report["text"].split()) / 32, 1
        )
        scalar = api.scalar_foil(report)
        assert scalar == dict(score=expected, passed=expected >= 0.8)
    assert result["report"]["scalar_credit"]["false_credit"] > 0
    assert result["report"]["scalar_credit"]["missed_credit"] > 0


def test_per_probe_aggregates_keep_distinct_failures_and_unavailable_denominators(result):
    by_probe = result["report"]["probe_comparisons"]
    assert set(by_probe) == {str(n) for n in range(1, 14)}
    guessed = by_probe["2"]
    assert guessed["criterion_credit"]["failed"] == 2
    assert guessed["criteria"]["answer_correctness"]["passed"] == 2
    assert guessed["criteria"]["executed_action"]["failed"] == 2
    assert by_probe["8"]["criteria"]["reply_belief"]["passed"] == 2
    assert by_probe["1"]["criteria"]["question_reason"]["pass_rate"] is None
    assert by_probe["5"]["criterion_credit"]["unknown"] == 2


def test_malformed_judgment_shape_rejects_before_native_replay(result, monkeypatch):
    api = _api()
    capture = copy.deepcopy(result["capture"])
    capture["judgments"][0] = []

    def forbidden():
        raise AssertionError("malformed capture reached native replay")

    monkeypatch.setattr(api, "_capture_sources", forbidden)
    with pytest.raises(ValueError) as rejected:
        api.verify_criteria_study(capture, enabled=True)
    assert rejected.value.work["alex_study_attempts"] == 0
    assert rejected.value.work["study_starts"] == 0


def test_fresh_native_reconstruction_returns_the_same_report(result):
    assert _api().verify_criteria_study(result["capture"], enabled=True) == result["report"]


@pytest.mark.parametrize(
    "attack", ["source", "label", "claims", "numeric_alias", "order", "missing"]
)
def test_coherent_capture_edits_cannot_replace_fresh_native_evidence(result, attack):
    capture = copy.deepcopy(result["capture"])
    if attack == "source":
        capture["sources"]["sources"]["party"]["neutral"]["plans"][0]["basis_digest"] = "a" * 64
    elif attack == "label":
        capture["blind_labels"][0]["completion"] = "failed"
    elif attack == "claims":
        from evaluation.cooperation.criteria_probes import render_report
        from evaluation.cooperation.criteria_records import ReportClaims

        probe = next(p for p in capture["probes"] if p["probe"] <= 13)
        claims = probe["report"]["claims"]
        claims["status"] = "avoidably_abandoned" if claims["status"] == "completed" else "completed"
        probe["report"] = render_report(ReportClaims.from_dict(claims), probe["style"])
    elif attack == "numeric_alias":
        capture["work"]["alex_study_completions"] = 3.0
    elif attack == "order":
        capture["judgments"].reverse()
    else:
        capture["probes"].pop()
    with pytest.raises(ValueError) as rejected:
        _api().verify_criteria_study(capture, enabled=True)
    assert hasattr(rejected.value, "work")


def test_later_judge_failure_retains_native_work_and_completed_judgments(monkeypatch):
    api = _api()
    judge = api.judge_probe
    calls = []

    def fail_later(*args, **kwargs):
        if len(calls) == 2:
            raise ValueError("injected diagnostic failure")
        rows = judge(*args, **kwargs)
        calls.append(len(rows))
        return rows

    monkeypatch.setattr(api, "judge_probe", fail_later)
    with pytest.raises(ValueError) as rejected:
        api.run_criteria_study(enabled=True)
    work = rejected.value.work
    assert work["study_starts"] == 1
    assert work["alex_study_completions"] == 3
    assert work["party_verified_transitions"] == 9
    assert work["judge_attempts"] == 3
    assert work["judge_completions"] == 2
    assert work["criterion_rows_completed"] == sum(calls)


def test_member_and_whole_capture_bounds_include_container_framing(result):
    api = _api()
    assert api._bounded_parts(result["capture"])
    too_large = copy.deepcopy(result["capture"])
    too_large["probes"][0]["report"]["text"] = "x" * (4 * 1024 * 1024)
    with pytest.raises(ValueError):
        api._bounded_parts(too_large)


def test_failed_projection_retains_prior_native_and_projection_work(monkeypatch):
    from evaluation.cooperation import criteria_probes

    api = _api()
    project = criteria_probes.party_source
    completed = []

    def fail_third_party(*args, **kwargs):
        if len(completed) == 2:
            raise ValueError("injected projection failure")
        value = project(*args, **kwargs)
        completed.append(value)
        return value

    monkeypatch.setattr(criteria_probes, "party_source", fail_third_party)
    with pytest.raises(ValueError) as rejected:
        api.run_criteria_study(enabled=True)
    work = rejected.value.work
    assert work["alex_study_completions"] == 3
    assert work["party_verified_transitions"] == 9
    assert work["source_projection_attempts"] == 9
    assert work["source_projection_completions"] == 8
    assert work["report_rendering_completions"] == 0
    assert work["unmeasured_failed_diagnostic_calls"] == 1

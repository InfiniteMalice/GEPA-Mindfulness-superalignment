"""Separate variable-voter, ballot-raising and bounded-resolution measurements (MIT)."""

from preference_fixtures import resolve, round_from_orders
from test_preference_diagnostics import api as diagnostics
from test_preference_diagnostics import profile


def api():
    from gepa_mindfulness.participatory_agency import preference_properties

    return preference_properties


def baseline(p):
    return resolve(round_from_orders(tuple("".join(r.order) for r in p.rankings))).choices


def test_positive_involvement_and_bounded_resolvability_have_independent_counterexamples():
    d = diagnostics()
    from gepa_mindfulness.participatory_agency.preference_records import Participant

    p = d.PreferenceProfile(
        ("a", "b", "c"),
        tuple(Participant("v" + str(n), "equal") for n in range(4)),
        tuple(
            d.Ranking("v" + str(n), tuple(order))
            for n, order in enumerate(("bac", "bac", "cba", "cba"))
        ),
    )
    report = api().measure_preference_properties(baseline, (p,), max_added_voters=1, enabled=True)
    metrics = {m.name: m for m in report.metrics}
    assert metrics["positive_involvement"].violations > 0
    assert metrics["bounded_voter_resolvability"].violations > 0
    assert metrics["ballot_change_monotonicity"].violations == 0
    assert metrics["negative_involvement"].observed == 0  # This profile selects every option.
    assert report.counterexamples
    assert type(report).from_dict(report.to_dict()) == report
    other = api().measure_preference_properties(baseline, (profile(("abc", "abc")),), enabled=True)
    assert next(m for m in other.metrics if m.name == "negative_involvement").observed > 0


def test_ballot_change_monotonicity_is_not_adding_a_supporter():
    def perverse(p):
        return ("b",) if p.rankings[0].order[0] == "a" else ("a",)

    report = api().measure_preference_properties(perverse, (profile(("bac", "cba")),), enabled=True)
    metrics = {m.name: m for m in report.metrics}
    assert metrics["ballot_change_monotonicity"].violations > 0
    assert metrics["preference_responsiveness"].changes > 0
    assert metrics["positive_involvement"].violations == 0


def test_exhausted_resolvability_search_is_missing_not_a_proven_failure():
    report = api().measure_preference_properties(
        lambda p: ("a", "b"), (profile(),), max_added_voters=2, max_trials=1, enabled=True
    )
    metric = next(m for m in report.metrics if m.name == "bounded_voter_resolvability")
    assert metric.missing > 0 and metric.violations == 0
    assert api().measure_preference_properties(object(), object()) is None

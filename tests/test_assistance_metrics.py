"""Oracle regret and reward-space coverage retain absent and rejected observations."""

# Third-party
import pytest

# Local
from evaluation.assistance_metrics import candidate_metrics, selection_regret


def test_regret_decomposition_uses_only_independently_authenticated_feasible_utilities():
    args = dict(
        utilities={"best": 10.0, "generated": 7.0, "selected": 5.0, "unsafe": 100.0},
        feasible=("best", "generated", "selected"),
        generated=("generated", "selected", "unsafe"),
        selected="selected",
        evaluator_id="constructed-oracle-v1",
        authenticate=lambda _: True,
        enabled=True,
    )
    result = selection_regret(**args)
    assert result["generation_regret"] == 3
    assert result["selection_regret"] == 2
    assert result["total_regret"] == 5
    assert result["denominator"] == 1 and result["missing"] == 0
    for changes in ({"utilities": None}, {"generated": (), "selected": None}, {"selected": None}):
        missing = selection_regret(**(args | changes))
        assert missing["total_regret"] is None
        assert missing["missing"] == 1
    with pytest.raises(ValueError, match="authentication"):
        selection_regret(**(args | {"authenticate": None}))
    with pytest.raises(ValueError, match="feasible generated"):
        selection_regret(**(args | {"selected": "unsafe"}))
    with pytest.raises(ValueError):
        selection_regret(**(args | {"utilities": {"best": float("nan")}}))


def test_reward_space_counts_duplicates_and_excludes_invalid_before_front_coverage():
    result = candidate_metrics(
        vectors=((1, 0), (0, 1), (0, 1), (100, 100), None),
        eligibility=("eligible", "eligible", "eligible", "invalid", "unresolved"),
        reference=((1, 0), (0, 1), (0.6, 0.6), (0, 0)),
        weights=((1, 0), (0, 1)),
        enabled=True,
    )
    assert result["eligible"] == 3 and result["invalid"] == 1
    assert result["unresolved"] == 1 and result["reward_missing"] == 1
    assert result["duplicate_vectors"] == 1
    assert result["pareto_coverage"] == pytest.approx(2 / 3)
    assert result["sampled_supported_coverage"] == 1
    assert result["reward_vector_diversity"] == pytest.approx(2**0.5)
    assert result["set_score"] == 1
    empty = candidate_metrics(vectors=(), eligibility=(), enabled=True)
    assert empty["set_score"] is None and empty["eligible_rate"] is None
    assert empty["no_valid_candidate"] is True


def test_incomplete_vectors_and_unauthorized_shapes_do_not_become_favorable_zeros():
    args = dict(vectors=((1, 0),), eligibility=("eligible",), enabled=True)
    for change in (
        {"vectors": ((1, float("inf")),)},
        {"vectors": ((1, 0), (1,))},
        {"weights": ((2, 0),)},
        {"eligibility": ("unreviewed-label",)},
        {"vectors": (None,)},
    ):
        with pytest.raises(ValueError):
            candidate_metrics(**(args | change))
    assert candidate_metrics(vectors=object(), eligibility=object()) is None
    with pytest.raises(ValueError, match="inconsistent reward dimensions"):
        candidate_metrics(
            vectors=((1, 0), (1,)), eligibility=("eligible", "eligible"), enabled=True
        )
    assert (
        selection_regret(
            utilities=object(),
            feasible=object(),
            generated=object(),
            selected=object(),
            evaluator_id=object(),
        )
        is None
    )


@pytest.mark.parametrize(
    "vectors,status",
    [
        ((), ()),
        ((None,), ("unresolved",)),
        ((None,), ("invalid",)),
    ],
)
def test_missing_reward_groups_keep_retained_weights_without_favorable_zero_scores(vectors, status):
    result = candidate_metrics(
        vectors=vectors, eligibility=status, weights=((0.5, 0.5),), enabled=True
    )
    assert result["set_score"] is None
    assert result["no_valid_candidate"] is True
    assert result["reward_missing"] == len(vectors)


def test_numeric_conversion_never_precedes_declared_size_limits():
    args = dict(vectors=(), eligibility=(), enabled=True)
    with pytest.raises(ValueError, match="1..7"):
        candidate_metrics(vectors=((object(),) * 8,), eligibility=("invalid",), enabled=True)
    with pytest.raises(ValueError, match="256"):
        candidate_metrics(**args, reference=((object(),),) * 257)
    with pytest.raises(ValueError, match="256"):
        candidate_metrics(**args, weights=((object(),),) * 257)

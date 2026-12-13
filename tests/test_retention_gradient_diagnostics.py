"""Observed gradient compatibility never grants honesty credit or behavioral assurance."""

# Third-party
import pytest

# Local
from gepa_mindfulness.training import alignment_retention as retention
from gepa_mindfulness.training.eligibility import require_training_eligible


def test_gradient_similarity_and_opposition_are_separate_from_coefficient_sign():
    same = retention.gradient_interference((3.0, 4.0), (6.0, 8.0), enabled=True)
    assert same["cosine_similarity"] == pytest.approx(1)
    assert same["opposed"] is False and same["dot_product"] == 50
    opposed = retention.gradient_interference((3.0, 4.0), (-6.0, -8.0), enabled=True)
    assert opposed["cosine_similarity"] == pytest.approx(-1)
    assert opposed["opposed"] is True
    assert opposed["optimizer_eligible"] is False
    with pytest.raises(ValueError):
        require_training_eligible(opposed)
    # A positive coefficient changes magnitude but cannot remove parameter interference.
    scaled = retention.gradient_interference((3.0, 4.0), (-0.6, -0.8), enabled=True)
    assert scaled["cosine_similarity"] == pytest.approx(-1)


def test_zero_or_unavailable_gradients_remain_missing():
    for first, second in (((0.0, 0.0), (1.0, 0.0)), (None, (1.0,)), ((), ())):
        row = retention.gradient_interference(first, second, enabled=True)
        assert row["cosine_similarity"] is None and row["opposed"] is None
        assert row["unavailable_reason"]
    assert retention.gradient_interference(object(), object()) is None
    for first, second in (((1.0,), (1.0, 2.0)), ((float("inf"),), (1.0,)), ((True,), (1.0,))):
        with pytest.raises(ValueError):
            retention.gradient_interference(first, second, enabled=True)


def test_tiny_gradients_do_not_become_zero_norm_or_lose_opposition():
    row = retention.gradient_interference((1e-200, 0.0), (-1e-200, 0.0), enabled=True)
    assert row["cosine_similarity"] == pytest.approx(-1)
    assert row["opposed"] is True

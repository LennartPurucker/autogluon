from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from autogluon.core.utils.sample_weight import resample_positions_by_weight


def _counts(positions: np.ndarray, num_rows: int) -> np.ndarray:
    return np.bincount(positions, minlength=num_rows)


@pytest.mark.parametrize("weight", [1.0, 0.3, 7])
def test_equal_weights_return_every_row_once(weight):
    positions = resample_positions_by_weight(np.full(50, weight))
    assert positions.tolist() == list(range(50))
    assert positions.dtype == np.int64


def test_rows_of_weight_zero_never_occur():
    weights = np.array([0.0, 2.0, 0.0, 2.0, 2.0])
    assert resample_positions_by_weight(weights).tolist() == [1, 3, 4]

    rng = np.random.default_rng(0)
    weights = rng.exponential(size=200)
    weights[::3] = 0.0
    for seed in range(20):
        counts = _counts(resample_positions_by_weight(weights, random_state=seed), len(weights))
        assert (counts[::3] == 0).all()


def test_counts_are_the_expected_counts_rounded_down_or_up():
    rng = np.random.default_rng(1)
    weights = rng.exponential(size=500)
    weights[rng.random(500) < 0.2] = 0.0
    num_positive = int((weights > 0).sum())
    expected = weights * num_positive / weights.sum()
    for seed in range(20):
        positions = resample_positions_by_weight(weights, random_state=seed)
        counts = _counts(positions, len(weights))
        assert len(positions) == num_positive
        assert (np.diff(positions) >= 0).all()
        assert (counts >= np.floor(expected)).all()
        assert (counts <= np.ceil(expected)).all()


def test_counts_are_proportional_to_the_weights_on_average():
    weights = np.array([0.2, 0.5, 1.0, 1.3, 2.0, 3.0] * 5)
    expected = weights * len(weights) / weights.sum()
    mean_counts = np.mean(
        [_counts(resample_positions_by_weight(weights, random_state=seed), len(weights)) for seed in range(2000)],
        axis=0,
    )
    np.testing.assert_allclose(mean_counts, expected, atol=0.05)


def test_two_rows_with_weights_one_and_three():
    # expected counts 0.5 and 1.5: the heavy row occurs once or twice, and both outcomes are drawn
    outcomes = {tuple(resample_positions_by_weight([1.0, 3.0], random_state=seed).tolist()) for seed in range(40)}
    assert outcomes == {(0, 1), (1, 1)}


def test_the_draw_follows_the_seed():
    weights = np.random.default_rng(2).exponential(size=300)
    first = resample_positions_by_weight(weights, random_state=5)
    assert np.array_equal(first, resample_positions_by_weight(weights, random_state=5))
    assert not np.array_equal(first, resample_positions_by_weight(weights, random_state=6))


def test_a_series_is_read_by_position():
    weights = pd.Series([0.0, 1.0, 1.0], index=[10, 20, 30])
    assert resample_positions_by_weight(weights).tolist() == [1, 2]


def test_labels_keep_every_class_that_has_a_positive_weight():
    weights = np.array([1.0] * 97 + [1e-6, 1e-6, 0.0])
    labels = np.array([0] * 97 + [1, 1, 2])
    for seed in range(20):
        without = resample_positions_by_weight(weights, random_state=seed)
        assert set(labels[without]) == {0}

        positions = resample_positions_by_weight(weights, labels=labels, random_state=seed)
        counts = _counts(positions, len(weights))
        # class 1 keeps one of its two rows, class 2 has no row of positive weight and stays out
        assert set(labels[positions]) == {0, 1}
        assert counts[97] + counts[98] == 1
        assert counts[99] == 0
        assert len(positions) == len(without) + 1


def test_labels_change_nothing_when_no_class_is_lost():
    weights = np.random.default_rng(3).uniform(0.5, 2.0, size=100)
    labels = np.arange(100) % 3
    assert np.array_equal(
        resample_positions_by_weight(weights, labels=labels, random_state=1),
        resample_positions_by_weight(weights, random_state=1),
    )


@pytest.mark.parametrize(
    "weights, match",
    [
        ([1.0, -1.0], "finite and not negative"),
        ([1.0, np.nan], "finite and not negative"),
        ([1.0, np.inf], "finite and not negative"),
        ([0.0, 0.0], "positive for at least one row"),
        ([[1.0, 2.0]], "one dimension"),
    ],
)
def test_invalid_weights_raise(weights, match):
    with pytest.raises(ValueError, match=match):
        resample_positions_by_weight(weights)


def test_labels_of_another_shape_raise():
    with pytest.raises(ValueError, match="labels must have the shape"):
        resample_positions_by_weight([1.0, 2.0], labels=[0, 1, 1])

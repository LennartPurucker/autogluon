"""A metric that needs the rows it scores (`needs_rows`): how a call finds its rows, and binding."""

from __future__ import annotations

import copy
import pickle

import numpy as np
import pandas as pd
import pytest

from autogluon.core.metrics import compute_metric, log_loss, make_scorer, root_mean_squared_error

NUM_ROWS = 50
# one weight per row of the data, by the index of the row
WEIGHTS = pd.Series(np.linspace(0.1, 5.0, NUM_ROWS), index=np.arange(NUM_ROWS) + 1000)


def _weighted_absolute_error(y_true, y_pred, rows, sample_weight=None):
    weights = WEIGHTS.loc[rows].to_numpy()
    if sample_weight is not None:
        weights = weights * np.asarray(sample_weight)
    return float(np.sum(weights * np.abs(np.asarray(y_true) - np.asarray(y_pred))) / np.sum(weights))


def _one(y_true, y_pred):
    return 1.0


def _scorer():
    return make_scorer(
        "row_weighted_absolute_error", _weighted_absolute_error, optimum=0, greater_is_better=False, needs_rows=True
    )


@pytest.fixture
def data():
    rng = np.random.default_rng(0)
    y_true = pd.Series(rng.normal(size=NUM_ROWS), index=WEIGHTS.index)
    y_pred = y_true.to_numpy() + rng.normal(size=NUM_ROWS)
    return y_true, y_pred


def _expected(y_true: pd.Series, y_pred: np.ndarray) -> float:
    weights = WEIGHTS.loc[y_true.index].to_numpy()
    return float(np.sum(weights * np.abs(y_true.to_numpy() - y_pred)) / np.sum(weights))


def test_needs_rows_is_off_by_default():
    assert _scorer().needs_rows is True
    assert make_scorer("plain", _weighted_absolute_error).needs_rows is False
    assert log_loss.needs_rows is False
    assert root_mean_squared_error.needs_rows is False


def test_labels_with_an_index_name_their_rows(data):
    y_true, y_pred = data
    scorer = _scorer()
    assert scorer(y_true, y_pred) == pytest.approx(-_expected(y_true, y_pred))
    assert scorer.error(y_true, y_pred) == pytest.approx(_expected(y_true, y_pred))
    # a part of the rows, in another order
    part = np.array([7, 3, 40, 21])
    assert scorer(y_true.iloc[part], y_pred[part]) == pytest.approx(-_expected(y_true.iloc[part], y_pred[part]))
    assert scorer.rows_of(y_true.iloc[part]).tolist() == (part + 1000).tolist()


def test_labels_without_an_index_raise_while_unbound(data):
    y_true, y_pred = data
    with pytest.raises(ValueError, match="bound to no rows"):
        _scorer()(y_true.to_numpy(), y_pred)


def test_bound_scorer_scores_plain_labels_on_the_bound_rows(data):
    y_true, y_pred = data
    scorer = _scorer()
    val = np.arange(10, 30)
    scorer.bind(y_true.iloc[val])

    assert scorer(y_true.to_numpy()[val], y_pred[val]) == pytest.approx(-_expected(y_true.iloc[val], y_pred[val]))
    # labels of another float precision are the same labels
    assert scorer(y_true.to_numpy()[val].astype(np.float32), y_pred[val]) == pytest.approx(
        -_expected(y_true.iloc[val], y_pred[val])
    )
    # the index of the labels wins over the binding
    other = np.arange(5)
    assert scorer(y_true.iloc[other], y_pred[other]) == pytest.approx(-_expected(y_true.iloc[other], y_pred[other]))

    with pytest.raises(ValueError, match="21 labels that carry no row index while the scorer is bound to 20 rows"):
        scorer(y_true.to_numpy()[10:31], y_pred[10:31])
    with pytest.raises(ValueError, match="are not those of the 20 rows"):
        scorer(y_true.to_numpy()[val][::-1], y_pred[val][::-1])

    scorer.unbind()
    with pytest.raises(ValueError, match="bound to no rows"):
        scorer(y_true.to_numpy()[val], y_pred[val])


def test_bound_scorer_with_class_labels():
    def weighted_accuracy(y_true, y_pred, rows):
        weights = WEIGHTS.loc[rows].to_numpy()
        return float(np.sum(weights * (np.asarray(y_true) == np.asarray(y_pred))) / np.sum(weights))

    scorer = make_scorer("row_weighted_accuracy", weighted_accuracy, needs_class=True, needs_rows=True)
    y_true = pd.Series(np.arange(NUM_ROWS) % 3, index=WEIGHTS.index)
    y_pred = np.zeros(NUM_ROWS, dtype=int)
    expected = WEIGHTS[(y_true == 0).to_numpy()].sum() / WEIGHTS.sum()
    scorer.bind(y_true)
    assert scorer(y_true.to_numpy(), y_pred) == pytest.approx(expected)
    with pytest.raises(ValueError, match="are not those of"):
        scorer(np.roll(y_true.to_numpy(), 1), y_pred)


def test_a_copy_or_a_pickle_is_not_bound(data):
    y_true, y_pred = data
    scorer = _scorer()
    scorer.bind(y_true)
    for other in (pickle.loads(pickle.dumps(scorer)), copy.deepcopy(scorer)):
        assert other.needs_rows is True
        assert other._bound is None
        with pytest.raises(ValueError, match="bound to no rows"):
            other(y_true.to_numpy(), y_pred)
    # the scorer itself stays bound
    assert scorer(y_true.to_numpy(), y_pred) == pytest.approx(-_expected(y_true, y_pred))


def test_scorer_of_an_older_version_does_not_need_rows():
    """A model saved by a version without `needs_rows` holds scorers without the attributes."""
    scorer = make_scorer("plain", _one)
    del scorer.__dict__["_needs_rows"]
    del scorer.__dict__["_bound"]
    assert scorer.needs_rows is False
    assert pickle.loads(pickle.dumps(scorer))(np.zeros(3), np.zeros(3)) == 1.0


def test_compute_metric_passes_weights_and_does_not_retry(data):
    y_true, y_pred = data
    sample_weight = np.linspace(1.0, 2.0, NUM_ROWS)
    weights = WEIGHTS.to_numpy() * sample_weight
    expected = float(np.sum(weights * np.abs(y_true.to_numpy() - y_pred)) / np.sum(weights))
    error = compute_metric(y=y_true, y_pred=y_pred, metric=_scorer(), weights=sample_weight, as_error=True)
    assert error == pytest.approx(expected)

    # labels without an index: the error is raised, and not turned into a retry without weights
    with pytest.raises(ValueError, match="bound to no rows"):
        compute_metric(y=y_true.to_numpy(), y_pred=y_pred, metric=_scorer(), weights=sample_weight)

    # a metric that does not need rows and does not take weights is retried without them, as before
    plain = make_scorer("plain", _one)
    assert compute_metric(y=y_true.to_numpy(), y_pred=y_pred, metric=plain, weights=sample_weight) == 1.0

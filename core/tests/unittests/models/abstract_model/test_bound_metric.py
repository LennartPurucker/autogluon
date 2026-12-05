"""`AbstractModel.fit` binds a metric that needs the rows it scores to the validation rows, for the length of `_fit`."""

from __future__ import annotations

import pickle

import numpy as np
import pandas as pd
import pytest

from autogluon.core.metrics import make_scorer, root_mean_squared_error
from autogluon.core.models import AbstractModel, BaggedEnsembleModel

NUM_ROWS = 80
# one weight per row of the data, by the index of the row
WEIGHTS = pd.Series(np.linspace(0.1, 5.0, NUM_ROWS), index=np.arange(NUM_ROWS) + 1000)
# the rows of every call of the metric, and whether its labels had an index
CALLS: list[tuple[str, tuple[int, ...]]] = []


def _weighted_absolute_error(y_true, y_pred, rows):
    CALLS.append(("series" if isinstance(y_true, pd.Series) else "array", tuple(rows)))
    weights = WEIGHTS.loc[rows].to_numpy()
    return float(np.sum(weights * np.abs(np.asarray(y_true) - np.asarray(y_pred))) / np.sum(weights))


def _metric(name="row_weighted_absolute_error"):
    return make_scorer(name, _weighted_absolute_error, optimum=0, greater_is_better=False, needs_rows=True)


class _LoopModel(AbstractModel):
    """Predicts the mean of its training labels, and scores its validation rows the way a training loop does."""

    def _validation_labels(self, y_val) -> np.ndarray:
        # a training loop holds its labels as a plain array
        return np.asarray(y_val)

    def _fit(self, X, y, X_val=None, y_val=None, **kwargs):
        self.model = float(np.mean(y))
        self.bound_in_fit = [metric._bound is not None for metric in (self.eval_metric, self.stopping_metric)]
        self.loop_scores = []
        if X_val is not None:
            labels = self._validation_labels(y_val)
            for shift in (0.0, 0.5, 1.0):
                self.loop_scores.append(self.stopping_metric(labels, np.full(len(labels), self.model + shift)))
        # what a checkpoint written during the fit would hold
        self.metric_pickled_in_fit = pickle.dumps(self.eval_metric)

    def _predict_proba(self, X, **kwargs):
        return np.full(len(X), self.model, dtype=np.float32)

    def _preprocess(self, X, **kwargs):
        return X


class _ReorderingModel(_LoopModel):
    def _validation_labels(self, y_val) -> np.ndarray:
        return np.asarray(y_val)[::-1]


class _FailingModel(_LoopModel):
    def _fit(self, **kwargs):
        super()._fit(**kwargs)
        raise RuntimeError("the fit failed")


class _ScoresTrainRowsModel(_LoopModel):
    def _fit(self, X, y, **kwargs):
        self.stopping_metric(np.asarray(y), np.zeros(len(y)))


@pytest.fixture
def data():
    CALLS.clear()
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"x": rng.normal(size=NUM_ROWS)}, index=WEIGHTS.index)
    y = pd.Series(rng.normal(size=NUM_ROWS), index=WEIGHTS.index)
    return X, y


def _model(model_cls, tmp_path, eval_metric, **hyperparameters):
    return model_cls(
        path=str(tmp_path),
        name=model_cls.__name__,
        problem_type="regression",
        eval_metric=eval_metric,
        hyperparameters=hyperparameters,
    )


def _expected_scores(y_fit: pd.Series, y_val: pd.Series) -> list[float]:
    weights = WEIGHTS.loc[y_val.index].to_numpy()
    scores = []
    for shift in (0.0, 0.5, 1.0):
        error = np.abs(y_val.to_numpy() - (float(np.mean(y_fit)) + shift))
        scores.append(-float(np.sum(weights * error) / np.sum(weights)))
    return scores


@pytest.mark.parametrize("labels_as_array", [False, True])
def test_fit_binds_the_metric_to_the_validation_rows(data, tmp_path, labels_as_array):
    X, y = data
    X_fit, y_fit, X_val, y_val = X.iloc[:60], y.iloc[:60], X.iloc[60:], y.iloc[60:]
    model = _model(_LoopModel, tmp_path, _metric()).fit(
        X=X_fit, y=y_fit, X_val=X_val, y_val=y_val.to_numpy() if labels_as_array else y_val
    )

    assert model.eval_metric is model.stopping_metric
    assert model.bound_in_fit == [True, True]
    # the calls of the loop had plain labels and were scored on the validation rows
    assert CALLS == [("array", tuple(X_val.index))] * 3
    assert model.loop_scores == pytest.approx(_expected_scores(y_fit, y_val))

    # after the fit the metric is bound to nothing, and neither is a copy pickled during the fit
    assert model.eval_metric._bound is None
    assert pickle.loads(model.metric_pickled_in_fit)._bound is None
    with pytest.raises(ValueError, match="bound to no rows"):
        model.eval_metric(y_val.to_numpy(), np.zeros(len(y_val)))
    # labels with an index need no binding
    assert model.score(X=X_val, y=y_val) == pytest.approx(_expected_scores(y_fit, y_val)[0])


def test_eval_metric_and_stopping_metric_are_both_bound(data, tmp_path):
    X, y = data
    stopping_metric = _metric("another_row_metric")
    model = _model(_LoopModel, tmp_path, _metric(), **{"ag.stopping_metric": stopping_metric}).fit(
        X=X.iloc[:60], y=y.iloc[:60], X_val=X.iloc[60:], y_val=y.iloc[60:]
    )
    assert model.eval_metric is not model.stopping_metric
    assert model.stopping_metric.name == "another_row_metric"
    assert model.bound_in_fit == [True, True]
    assert model.eval_metric._bound is None
    assert model.stopping_metric._bound is None


def test_metric_that_does_not_need_rows_is_not_bound(data, tmp_path):
    X, y = data
    model = _model(_LoopModel, tmp_path, "root_mean_squared_error").fit(
        X=X.iloc[:60], y=y.iloc[:60], X_val=X.iloc[60:], y_val=y.iloc[60:]
    )
    assert model.bound_in_fit == [False, False]
    assert root_mean_squared_error._bound is None
    assert len(model.loop_scores) == 3


def test_metric_is_unbound_when_the_fit_fails(data, tmp_path):
    X, y = data
    model = _model(_FailingModel, tmp_path, _metric())
    with pytest.raises(RuntimeError, match="the fit failed"):
        model.fit(X=X.iloc[:60], y=y.iloc[:60], X_val=X.iloc[60:], y_val=y.iloc[60:])
    assert model.bound_in_fit == [True, True]
    assert model.eval_metric._bound is None


def test_model_that_reorders_its_validation_rows_raises(data, tmp_path):
    X, y = data
    with pytest.raises(ValueError, match="are not those of the 20 rows"):
        _model(_ReorderingModel, tmp_path, _metric()).fit(
            X=X.iloc[:60], y=y.iloc[:60], X_val=X.iloc[60:], y_val=y.iloc[60:]
        )


def test_plain_labels_of_other_rows_raise(data, tmp_path):
    X, y = data
    # without validation data nothing is bound
    with pytest.raises(ValueError, match="bound to no rows"):
        _model(_ScoresTrainRowsModel, tmp_path / "a", _metric()).fit(X=X, y=y)
    # the training rows are not the bound rows
    with pytest.raises(ValueError, match="60 labels that carry no row index while the scorer is bound to 20 rows"):
        _model(_ScoresTrainRowsModel, tmp_path / "b", _metric()).fit(
            X=X.iloc[:60], y=y.iloc[:60], X_val=X.iloc[60:], y_val=y.iloc[60:]
        )


def test_bag_binds_each_fold_model_to_its_own_validation_rows(data, tmp_path):
    X, y = data
    bag = BaggedEnsembleModel(
        model_base=_model(_LoopModel, tmp_path, _metric()),
        path=str(tmp_path),
        name="Loop_BAG",
        hyperparameters={"fold_fitting_strategy": "sequential_local"},
    ).fit(X=X, y=y, k_fold=4)

    # three calls of the loop per fold model, each on the rows the fold holds out
    loop_rows = [rows for kind, rows in CALLS if kind == "array"]
    assert len(loop_rows) == 12
    folds = [loop_rows[3 * k] for k in range(4)]
    assert all(loop_rows[3 * k : 3 * k + 3] == [folds[k]] * 3 for k in range(4))
    assert sorted(row for fold in folds for row in fold) == list(X.index)
    # the validation score of each fold model: labels with their index, on the same rows
    assert sorted(rows for kind, rows in CALLS if kind == "series") == sorted(folds)

    children = [bag.load_child(name) for name in bag.models]
    assert all(child.eval_metric._bound is None for child in children)
    weights = WEIGHTS.to_numpy()
    expected = -float(np.sum(weights * np.abs(y.to_numpy() - bag.predict_proba_oof())) / np.sum(weights))
    assert bag.score_with_oof(y=y) == pytest.approx(expected)

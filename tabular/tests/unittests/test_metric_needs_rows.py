"""A predictor fit under a metric that needs the rows it scores (`make_scorer(..., needs_rows=True)`)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from autogluon.core.metrics import make_scorer
from autogluon.tabular import TabularPredictor

NUM_ROWS = 600
INDEX = pd.RangeIndex(5000, 5000 + NUM_ROWS)
# one weight per row of the data, by the index of the row; a few rows carry most of the weight
WEIGHTS = pd.Series(np.random.default_rng(1).exponential(size=NUM_ROWS) ** 3, index=INDEX)
# of every call of the metric: whether its labels had an index, its rows, its value
CALLS: list[tuple[str, tuple[int, ...], float]] = []


def _row_weighted_log_loss(y_true, y_pred, rows, sample_weight=None):
    weights = WEIGHTS.loc[rows].to_numpy()
    kind = "series" if isinstance(y_true, pd.Series) else "array"
    labels = np.asarray(y_true)
    proba = np.clip(np.asarray(y_pred, dtype=np.float64), 1e-15, 1 - 1e-15)
    losses = -(labels * np.log(proba) + (1 - labels) * np.log(1 - proba))
    value = float(np.sum(weights * losses) / np.sum(weights))
    CALLS.append((kind, tuple(rows), value))
    return value


def _metric():
    return make_scorer(
        "row_weighted_log_loss",
        _row_weighted_log_loss,
        optimum=0,
        greater_is_better=False,
        needs_proba=True,
        needs_rows=True,
    )


@pytest.fixture
def train_data():
    CALLS.clear()
    rng = np.random.default_rng(0)
    X = pd.DataFrame({name: rng.normal(size=NUM_ROWS) for name in ["a", "b", "c"]}, index=INDEX)
    return X.assign(label=(X["a"] + 1.5 * rng.normal(size=NUM_ROWS) > 0).astype(int))


@pytest.mark.parametrize(
    ("key", "hyperparameters", "trained"),
    [
        ("GBM", {"num_boost_round": 200, "learning_rate": 0.1}, "num_boost_round"),
        ("XGB", {"n_estimators": 200, "learning_rate": 0.1}, "n_estimators"),
        ("NN_TORCH", {"num_epochs": 20}, "num_epochs"),
    ],
)
def test_early_stopping_follows_the_metric(train_data, tmp_path, key, hyperparameters, trained):
    """The training loop calls the metric with plain labels once per round, on the validation rows."""
    predictor = TabularPredictor(label="label", eval_metric=_metric(), path=str(tmp_path), verbosity=0).fit(
        train_data,
        hyperparameters={key: hyperparameters},
        fit_weighted_ensemble=False,
        calibrate=False,
        raise_on_model_failure=True,
    )
    loop_calls = [call for call in CALLS if call[0] == "array"]
    assert len(loop_calls) >= 20
    # every call of the loop is on the same rows: the holdout of the fit
    val_rows = loop_calls[0][1]
    assert all(rows == val_rows for _, rows, _ in loop_calls)
    assert 0 < len(val_rows) < NUM_ROWS

    model = predictor._trainer.load_model(predictor.model_names()[0])
    best_call = 1 + int(np.argmin([value for _, _, value in loop_calls]))
    assert model.params_trained[trained] == best_call
    # the validation score is the metric on the same rows, called with labels that carry their index
    assert ("series", val_rows, pytest.approx(-model.val_score)) in CALLS
    assert model.eval_metric._bound is None


def test_bagged_fit_with_weighted_ensemble_and_calibration(train_data, tmp_path):
    predictor = TabularPredictor(label="label", eval_metric=_metric(), path=str(tmp_path), verbosity=0).fit(
        train_data,
        hyperparameters={"GBM": {"num_boost_round": 30}, "KNN": {}},
        num_bag_folds=3,
        ag_args_ensemble={"fold_fitting_strategy": "sequential_local"},
        calibrate=True,
        raise_on_model_failure=True,
    )
    assert set(predictor.model_names()) == {"LightGBM_BAG_L1", "KNeighbors_BAG_L1", "WeightedEnsemble_L2"}
    assert len(predictor.model_failures()) == 0

    # LightGBM's rounds were scored on the validation rows of each fold, and the three folds cover every row
    folds = {rows for kind, rows, _ in CALLS if kind == "array"}
    assert len(folds) == 3
    assert sorted(row for fold in folds for row in fold) == list(INDEX)

    # scoring new predictions needs no binding: the labels carry their index
    CALLS.clear()
    scores = predictor.evaluate(train_data, silent=True)
    proba = predictor.predict_proba(train_data)[1].to_numpy()
    labels = train_data["label"].to_numpy()
    losses = -(labels * np.log(proba) + (1 - labels) * np.log(1 - proba))
    expected = float(np.sum(WEIGHTS.to_numpy() * losses) / WEIGHTS.sum())
    assert scores["row_weighted_log_loss"] == pytest.approx(-expected, rel=1e-5)
    assert [kind for kind, _, _ in CALLS] == ["series"]

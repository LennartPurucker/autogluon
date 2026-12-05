import numpy as np
import pandas as pd
import pytest

from autogluon.core.metrics import get_metric
from autogluon.tabular.models.xgboost.xgboost_model import XGBoostModel
from autogluon.tabular.testing import FitHelper

toy_model_params = {"n_estimators": 10}


def test_xgboost():
    model_cls = XGBoostModel
    model_hyperparameters = toy_model_params

    FitHelper.verify_model(model_cls=model_cls, model_hyperparameters=model_hyperparameters)


def test_xgboost_binary_enable_categorical():
    fit_args = dict(
        hyperparameters={XGBoostModel: {"enable_categorical": True}},
    )
    dataset_name = "toy_binary"
    FitHelper.fit_and_validate_dataset(dataset_name=dataset_name, fit_args=fit_args, refit_full=False)


def test_xgboost_enable_categorical_predict_time_categories():
    """Prediction with enable_categorical=True must handle categories that fit never observed.

    xgboost >= 3.3 records the fit-time categories and rejects predict-time values outside
    them, so the model's ordinal encoding must put fit and predict frames in one shared
    category space: declared-but-unobserved levels stay predictable, and truly novel
    categories or NaN are treated as missing.
    """
    rng = np.random.default_rng(0)
    n = 100
    levels = ["a", "b", "c", "rare"]
    X_train = pd.DataFrame(
        {
            "num": rng.normal(size=n),
            # "rare" is a declared level that never occurs in the training rows
            "cat": pd.Categorical(rng.choice(["a", "b", "c"], size=n), categories=levels),
        }
    )
    y_train = pd.Series(rng.integers(0, 2, size=n))
    model = XGBoostModel(
        name="XGB",
        path="",
        problem_type="binary",
        eval_metric=get_metric("log_loss", problem_type="binary"),
        hyperparameters={"enable_categorical": True, "n_estimators": 10},
    )
    model.fit(X=X_train, y=y_train)

    X_test = pd.DataFrame(
        {
            "num": rng.normal(size=4),
            "cat": pd.Categorical(["a", "rare", None, "b"], categories=levels),
        }
    )
    y_pred_proba = model.predict_proba(X_test)
    assert len(y_pred_proba) == len(X_test)

    # a category the fit never declared is treated as missing rather than raising
    X_test_novel = X_test.copy()
    X_test_novel["cat"] = pd.Categorical(["z"] * len(X_test))
    y_pred_proba_novel = model.predict_proba(X_test_novel)
    assert len(y_pred_proba_novel) == len(X_test_novel)


def _weighted_validation_data(problem_type: str):
    """Train rows, and validation rows in two halves: A follows the signal, B has noise for labels."""
    rng = np.random.default_rng(0)
    n_train, n_half = 300, 100
    X = pd.DataFrame(rng.normal(size=(n_train + 2 * n_half, 3)), columns=["a", "b", "c"])
    signal = 2.0 * X["a"] - X["b"]
    if problem_type == "regression":
        y = signal + rng.normal(scale=0.1, size=len(X))
        y.iloc[n_train + n_half :] = rng.normal(scale=5.0, size=n_half)
    else:
        y = (signal > 0).astype(int)
        y.iloc[n_train + n_half :] = rng.integers(0, 2, size=n_half)
    train = slice(0, n_train)
    val_a = slice(n_train, n_train + n_half)
    val_ab = slice(n_train, n_train + 2 * n_half)
    return X, y, train, val_a, val_ab, n_half


def _validation_curve(problem_type, metric, X, y, train, val, sample_weight_val=None) -> list[float]:
    """The values per round of the metric that early stopping reads on the validation rows."""
    if isinstance(metric, str):
        metric = get_metric(metric, problem_type=problem_type)
    model = XGBoostModel(
        name="XGB",
        path="",
        problem_type=problem_type,
        eval_metric=metric,
        hyperparameters={"n_estimators": 20, "ag.early_stop": 1000},
    )
    model.fit(
        X=X.iloc[train],
        y=y.iloc[train],
        X_val=X.iloc[val],
        y_val=y.iloc[val],
        sample_weight=np.ones(len(X.iloc[train])),
        sample_weight_val=sample_weight_val,
    )
    curves = model.model.evals_result()["validation_0"]
    # an AutoGluon scorer is reported under its name with a leading underscore, next to the metric of the objective
    custom = [name for name in curves if name.startswith("_")]
    assert len(curves) == 1 or len(custom) == 1, list(curves)
    return curves[custom[0]] if custom else next(iter(curves.values()))


@pytest.mark.parametrize(
    "problem_type, metric",
    [
        ("binary", "log_loss"),  # a metric of XGBoost itself
        ("binary", "f1"),  # an AutoGluon scorer called by XGBoost, which passes it the weights
        ("regression", "root_mean_squared_error"),
        ("regression", "r2"),
    ],
)
def test_xgboost_early_stopping_uses_validation_weights(problem_type, metric):
    """The metric that early stopping reads is weighted with `sample_weight_val`.

    Validation rows with weight 0 do not count: the curve over rows A and B with weight 0 on B is the curve over
    A alone, and differs from the unweighted curve over A and B.
    """
    X, y, train, val_a, val_ab, n_half = _weighted_validation_data(problem_type)
    weights = np.concatenate([np.ones(n_half), np.zeros(n_half)])

    only_a = _validation_curve(problem_type, metric, X, y, train, val_a)
    b_weighted_out = _validation_curve(problem_type, metric, X, y, train, val_ab, sample_weight_val=weights)
    unweighted = _validation_curve(problem_type, metric, X, y, train, val_ab)

    np.testing.assert_allclose(b_weighted_out, only_a, rtol=1e-5, atol=1e-6)
    assert not np.allclose(unweighted, only_a, rtol=1e-3, atol=1e-4)


def test_xgboost_validation_weights_with_a_metric_that_takes_none():
    """A scorer without `sample_weight` support is computed unweighted and does not fail the fit."""
    from autogluon.core.metrics import make_scorer

    def error_rate(y_true, y_pred):
        return float(np.mean(np.asarray(y_true) != np.asarray(y_pred)))

    metric = make_scorer("error_rate", error_rate, optimum=0, greater_is_better=False)
    X, y, train, _, val_ab, n_half = _weighted_validation_data("binary")
    weights = np.concatenate([np.ones(n_half), np.zeros(n_half)])
    curves = [
        _validation_curve("binary", metric, X, y, train, val_ab, sample_weight_val=sample_weight_val)
        for sample_weight_val in (weights, None)
    ]
    np.testing.assert_allclose(curves[0], curves[1])

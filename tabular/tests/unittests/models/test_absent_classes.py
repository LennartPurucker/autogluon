"""Models fit on training labels that lack a class of the problem, and the learner's `keep_rare_classes`."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from autogluon.tabular import TabularPredictor
from autogluon.tabular.learner import DefaultLearner
from autogluon.tabular.registry import ag_model_registry

NUM_ROWS = 300

# hyperparameters that keep the fit short
MODELS = {
    "GBM": {"num_boost_round": 20},
    "CAT": {"iterations": 20},
    "XGB": {"n_estimators": 20},
    "RF": {"n_estimators": 20},
    "XT": {"n_estimators": 20},
    "KNN": {},
    "LR": {},
    "NN_TORCH": {"num_epochs": 3},
    "FASTAI": {"epochs": 3},
    "DUMMY": {},
    "EBM": {"max_rounds": 30, "outer_bags": 1, "interactions": 0},
    "TABM": {"n_epochs": 2},
    "REALMLP": {"n_epochs": 2},
}
# models that return a column for every class by themselves
HANDLE_ABSENT_CLASSES = {"GBM", "NN_TORCH", "TABM"}
# models that learn the toy problem within the short fit
LEARN_THE_TOY_PROBLEM = {"GBM", "CAT", "XGB", "RF", "XT", "KNN", "LR"}


def _data(num_classes: int) -> tuple[pd.DataFrame, pd.Series]:
    """Classes of equal size that follow the feature `a`."""
    rng = np.random.default_rng(0)
    X = pd.DataFrame({name: rng.normal(size=NUM_ROWS) for name in ["a", "b", "c"]})
    score = X["a"] + 0.1 * rng.normal(size=NUM_ROWS)
    y = pd.Series(np.digitize(score, np.quantile(score, np.arange(1, num_classes) / num_classes)))
    return X, y


def test_models_that_declare_the_tag():
    declared = {
        key
        for key, model_cls in ag_model_registry.key_to_cls_map().items()
        if model_cls._get_class_tags()["handles_absent_classes"]
    }
    # TabPrep's LightGBM is LightGBM with other preprocessing, and the features of the weighted ensembles are
    # the predictions of other models
    assert declared - {"GBM_PREP", "ENS_WEIGHTED", "SIMPLE_ENS_WEIGHTED"} == HANDLE_ABSENT_CLASSES


@pytest.mark.parametrize("key", list(MODELS))
@pytest.mark.parametrize(("num_classes", "absent"), [(4, 2), (3, 1)], ids=["three_of_four", "two_of_three"])
def test_model_fit_without_a_class(tmp_path, key, num_classes, absent):
    X, y = _data(num_classes)
    fit_rows = y != absent
    model_cls = ag_model_registry.key_to_cls(key)
    model = model_cls(
        path=str(tmp_path),
        name=key,
        problem_type="multiclass",
        eval_metric="accuracy",
        hyperparameters=MODELS[key],
    )
    try:
        model.fit(X=X[fit_rows], y=y[fit_rows], X_val=X.iloc[:60], y_val=y.iloc[:60], num_classes=num_classes)
    except ImportError as error:
        pytest.skip(f"{key} is not installed: {error}")

    y_pred_proba = model.predict_proba(X)
    assert y_pred_proba.shape == (NUM_ROWS, num_classes)
    np.testing.assert_allclose(y_pred_proba.sum(axis=1), 1.0, atol=1e-4)
    if key in HANDLE_ABSENT_CLASSES:
        assert "absent_classes" not in model.get_info()
    else:
        assert (y_pred_proba[:, absent] == 0).all()
        assert model.get_info()["absent_classes"] == [absent]
    assert absent not in set(model.predict(X))
    if key in LEARN_THE_TOY_PROBLEM:
        assert (model.predict(X[fit_rows]) == y[fit_rows]).mean() > 0.7


def _rare_class_data() -> pd.DataFrame:
    """Two classes that follow `a`, one class of a single row and one of two rows."""
    rng = np.random.default_rng(0)
    num_rows = 120
    X = pd.DataFrame({"a": rng.normal(size=num_rows), "b": rng.normal(size=num_rows)})
    y = np.where(X["a"] > 0, "pos", "neg").astype(object)
    y[5] = "rare1"
    y[[10, 60]] = "rare2"
    return X.assign(label=y)


def _three_folds(num_rows: int) -> list[tuple[np.ndarray, np.ndarray]]:
    fold = np.arange(num_rows) % 3
    return [(np.flatnonzero(fold != k), np.flatnonzero(fold == k)) for k in range(3)]


ALL_CLASSES = ["neg", "pos", "rare1", "rare2"]
BAGGED_MODELS = {"GBM": {"num_boost_round": 20}, "XGB": {"n_estimators": 20}, "KNN": {}}


def _assert_fit_on_every_row(predictor: TabularPredictor, train_data: pd.DataFrame) -> None:
    assert list(predictor.class_labels) == ALL_CLASSES
    # the classes the models are fit on
    assert len(predictor.class_labels_internal) == len(ALL_CLASSES)
    assert len(predictor.model_failures()) == 0
    model_names = predictor.model_names()
    assert {"LightGBM_BAG_L1", "XGBoost_BAG_L1", "KNeighbors_BAG_L1"} <= set(model_names)
    for model_name in model_names:
        y_pred_proba_oof = predictor.predict_proba_oof(model=model_name)
        assert y_pred_proba_oof.index.equals(train_data.index)
        assert list(y_pred_proba_oof.columns) == ALL_CLASSES
        assert np.isfinite(y_pred_proba_oof.to_numpy()).all()
    y_pred_proba = predictor.predict_proba(train_data)
    assert y_pred_proba.shape == (len(train_data), len(ALL_CLASSES))


@pytest.mark.parametrize("eval_metric", ["accuracy", "log_loss"])
def test_explicit_splits_keep_every_row(tmp_path, eval_metric):
    """The fold that holds out the single row of `rare1` fits its models without that class."""
    train_data = _rare_class_data()
    predictor = TabularPredictor(label="label", eval_metric=eval_metric, path=str(tmp_path), verbosity=0).fit(
        train_data,
        hyperparameters=BAGGED_MODELS,
        ag_args_ensemble={
            "custom_splits": _three_folds(len(train_data)),
            "fold_fitting_strategy": "sequential_local",
        },
        num_bag_folds=3,
    )
    _assert_fit_on_every_row(predictor, train_data)
    assert "WeightedEnsemble_L2" in predictor.model_names()


def test_explicit_splits_of_one_model_keep_every_row(tmp_path):
    train_data = _rare_class_data()
    hyperparameters = {
        key: {**params, "ag.ens.custom_splits": _three_folds(len(train_data))} if key == "XGB" else params
        for key, params in BAGGED_MODELS.items()
    }
    predictor = TabularPredictor(label="label", eval_metric="accuracy", path=str(tmp_path), verbosity=0).fit(
        train_data,
        hyperparameters=hyperparameters,
        ag_args_ensemble={"fold_fitting_strategy": "sequential_local"},
        num_bag_folds=3,
    )
    _assert_fit_on_every_row(predictor, train_data)


@pytest.mark.parametrize("eval_metric", ["accuracy", "log_loss"])
def test_keep_rare_classes(tmp_path, eval_metric):
    train_data = _rare_class_data()
    predictor = TabularPredictor(
        label="label",
        eval_metric=eval_metric,
        path=str(tmp_path),
        verbosity=0,
        learner_kwargs={"keep_rare_classes": True},
    ).fit(
        train_data,
        hyperparameters=BAGGED_MODELS,
        ag_args_ensemble={"fold_fitting_strategy": "sequential_local"},
        num_bag_folds=3,
    )
    _assert_fit_on_every_row(predictor, train_data)


def test_rare_classes_are_dropped_by_default(tmp_path):
    train_data = _rare_class_data()
    predictor = TabularPredictor(label="label", eval_metric="accuracy", path=str(tmp_path), verbosity=0).fit(
        train_data,
        hyperparameters={"GBM": {"num_boost_round": 20}},
        ag_args_ensemble={"fold_fitting_strategy": "sequential_local"},
        num_bag_folds=3,
        fit_weighted_ensemble=False,
    )
    # the models are fit on the two frequent classes and on the rows of these
    assert len(predictor.class_labels_internal) == 2
    assert len(predictor.predict_proba_oof()) == len(train_data) - 3


def test_passes_custom_splits():
    splits = _three_folds(12)
    passes = DefaultLearner._passes_custom_splits
    assert passes({"core_kwargs": {"ag_args_ensemble": {"custom_splits": splits}}})
    assert passes({"hyperparameters": {"GBM": {"ag_args_ensemble": {"custom_splits": splits}}}})
    assert passes({"hyperparameters": {"GBM": [{}, {"ag.ens.custom_splits": splits}]}})
    # hyperparameters by stack level
    assert passes({"hyperparameters": {1: {"GBM": {"ag.ens.custom_splits": splits}}, 2: {"GBM": {}}}})

    assert not passes({})
    assert not passes({"core_kwargs": None, "hyperparameters": "default"})
    assert not passes(
        {
            "core_kwargs": {"ag_args_ensemble": {"custom_splits": None, "fold_fitting_strategy": "sequential_local"}},
            "hyperparameters": {"GBM": [{"num_boost_round": 20}], "XGB": {"ag_args_ensemble": {}}},
        }
    )

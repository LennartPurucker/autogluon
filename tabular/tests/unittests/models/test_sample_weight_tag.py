"""The class tag `supports_sample_weight` on the registered models, and `ag.sample_weight_fallback` on real fits."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from autogluon.core.models import DummyModel
from autogluon.tabular import TabularPredictor
from autogluon.tabular.models import KNNModel
from autogluon.tabular.registry import ag_model_registry

NUM_ROWS = 400

# models that declare `supports_sample_weight=True`, with hyperparameters that keep the fit short
WEIGHTED_MODELS = {
    "GBM": {"num_boost_round": 30},
    "CAT": {"iterations": 30},
    "XGB": {"n_estimators": 30},
    "RF": {"n_estimators": 30},
    "XT": {"n_estimators": 30},
    "LR": {},
    "EBM": {"max_rounds": 50, "outer_bags": 1, "interactions": 0},
}


@pytest.fixture
def data():
    """Two halves with opposite relations between `x` and the label, and weights that switch the second half off."""
    rng = np.random.default_rng(0)
    x = rng.normal(size=NUM_ROWS)
    first_half = np.arange(NUM_ROWS) < NUM_ROWS // 2
    X = pd.DataFrame({"x": x, "noise": rng.normal(size=NUM_ROWS)})
    y = pd.Series(np.where(first_half, x, -x) + rng.normal(scale=0.05, size=NUM_ROWS))
    weights = first_half.astype(float)
    return X, y, weights


def _fit(model_cls, path, X, y, hyperparameters=None, **fit_kwargs):
    model = model_cls(
        path=str(path),
        name=model_cls.__name__,
        problem_type="regression",
        eval_metric="root_mean_squared_error",
        hyperparameters=hyperparameters,
    )
    return model.fit(X=X, y=y, **fit_kwargs)


def test_every_registered_model_declares_the_tag():
    undeclared = [
        model_cls.__name__
        for model_cls in ag_model_registry.model_cls_list
        if not isinstance(model_cls._get_class_tags().get("supports_sample_weight"), bool)
    ]
    assert not undeclared, f"Models without the class tag `supports_sample_weight`: {undeclared}"


def test_the_weighted_models_are_the_models_that_declare_support():
    declared = {
        key
        for key, model_cls in ag_model_registry.key_to_cls_map().items()
        if model_cls._get_class_tags()["supports_sample_weight"]
    }
    # TabPrep's LightGBM is LightGBM with other preprocessing, and the weighted ensembles combine the predictions
    # of other models: the weights go into the score they select by
    assert declared - {"GBM_PREP", "ENS_WEIGHTED", "SIMPLE_ENS_WEIGHTED"} == set(WEIGHTED_MODELS)


@pytest.mark.parametrize("key", list(WEIGHTED_MODELS))
def test_a_model_that_declares_support_fits_by_the_weights(data, tmp_path, key):
    X, y, weights = data
    first_half = weights > 0
    # a small weight in place of zero, which EBM refuses
    weights = np.where(first_half, 1.0, 1e-4)
    model_cls = ag_model_registry.key_to_cls(key)
    hyperparameters = WEIGHTED_MODELS[key]
    weighted = _fit(model_cls, tmp_path / "w", X, y, hyperparameters, sample_weight=weights)
    plain = _fit(model_cls, tmp_path / "p", X, y, hyperparameters)

    # new rows that follow the relation of the first half
    rng = np.random.default_rng(1)
    X_new = pd.DataFrame({"x": rng.normal(size=NUM_ROWS), "noise": rng.normal(size=NUM_ROWS)})

    def rmse(model) -> float:
        return float(np.sqrt(np.mean((model.predict(X_new) - X_new["x"]) ** 2)))

    # with the weights the model learns the first half; without them the two halves cancel out
    assert rmse(weighted) < 0.4
    assert rmse(plain) > 0.7
    assert "sample_weight_fallback" not in weighted.get_info()


@pytest.mark.parametrize("model_cls", [KNNModel, DummyModel])
def test_resample_makes_a_model_without_support_fit_by_the_weights(data, tmp_path, model_cls):
    X, y, weights = data
    assert model_cls._get_class_tags()["supports_sample_weight"] is False
    resample = {"ag.sample_weight_fallback": "resample"}
    resampled = _fit(model_cls, tmp_path / "r", X, y, resample, sample_weight=weights)
    ignored = _fit(model_cls, tmp_path / "i", X, y, sample_weight=weights)
    plain = _fit(model_cls, tmp_path / "p", X, y)
    kept = weights > 0
    only_kept = _fit(model_cls, tmp_path / "k", X[kept].reset_index(drop=True), y[kept].reset_index(drop=True))

    # weights of zero and one: the resampled rows are the rows of weight one, once each
    np.testing.assert_array_equal(resampled.predict(X), only_kept.predict(X))
    np.testing.assert_array_equal(ignored.predict(X), plain.predict(X))
    assert not np.array_equal(resampled.predict(X), plain.predict(X))
    assert resampled.get_info()["sample_weight_fallback"] == "resample"
    assert ignored.get_info()["sample_weight_fallback"] == "ignore"


def _train_data(data) -> pd.DataFrame:
    X, y, weights = data
    return X.assign(label=y, weight=weights)


def _predictor(tmp_path, name: str) -> TabularPredictor:
    return TabularPredictor(
        label="label", sample_weight="weight", problem_type="regression", path=str(tmp_path / name), verbosity=0
    )


def test_predictor_resamples_only_the_models_without_support(data, tmp_path):
    predictor = _predictor(tmp_path, "resample").fit(
        _train_data(data),
        hyperparameters={"KNN": {}, "GBM": WEIGHTED_MODELS["GBM"], "DUMMY": {}},
        ag_args_fit={"sample_weight_fallback": "resample"},
        fit_weighted_ensemble=False,
    )
    info = {name: predictor._trainer.load_model(name).get_info() for name in predictor.model_names()}
    assert len(info) == 3
    fallback = {name: model_info.get("sample_weight_fallback") for name, model_info in info.items()}
    assert fallback == {"KNeighbors": "resample", "LightGBM": None, "Dummy": "resample"}

    X = data[0]
    # every model learned the half the weights point at
    for name in ("KNeighbors", "LightGBM"):
        assert np.corrcoef(predictor.predict(X, model=name), X["x"])[0, 1] > 0.8, name


def test_predictor_bag_of_knn_fits_folds_when_it_resamples(data, tmp_path):
    train_data = _train_data(data)
    fit_kwargs = dict(
        num_bag_folds=3, fit_weighted_ensemble=False, ag_args_ensemble={"fold_fitting_strategy": "sequential_local"}
    )

    # KNN's bag takes the out-of-fold predictions from one model fitted on all rows
    ignore = _predictor(tmp_path, "ignore").fit(train_data, hyperparameters={"KNN": {}}, **fit_kwargs)
    bag = ignore._trainer.load_model("KNeighbors_BAG_L1")
    assert len(bag.models) == 1
    assert bag._child_oof

    # resampled rows have no such predictions for the rows of the bag, so every fold is fitted
    resample = _predictor(tmp_path, "resample").fit(
        train_data, hyperparameters={"KNN": {"ag.sample_weight_fallback": "resample"}}, **fit_kwargs
    )
    bag = resample._trainer.load_model("KNeighbors_BAG_L1")
    assert len(bag.models) == 3
    assert not bag._child_oof
    oof = resample.predict_oof()
    assert len(oof) == len(train_data)
    assert oof.notna().all()
    assert np.corrcoef(resample.predict(data[0]), data[0]["x"])[0, 1] > 0.8

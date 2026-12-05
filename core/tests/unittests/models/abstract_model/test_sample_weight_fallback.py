"""What a model that cannot use sample weights is fitted on: the class tag `supports_sample_weight` and
`ag.sample_weight_fallback`."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from autogluon.core.models import AbstractModel, BaggedEnsembleModel


class _UndeclaredModel(AbstractModel):
    """Predicts the mean of the labels it was fitted on, and keeps what `_fit` received."""

    def _fit(self, X, y, X_val=None, y_val=None, sample_weight=None, sample_weight_val=None, **kwargs):
        self.seen = dict(
            X=X, y=y, X_val=X_val, y_val=y_val, sample_weight=sample_weight, sample_weight_val=sample_weight_val
        )
        if self.problem_type == "regression":
            self.model = float(np.mean(y))
        else:
            self.model = float(np.mean(np.asarray(y) == 1))

    def _predict_proba(self, X, **kwargs):
        return np.full(len(X), self.model, dtype=np.float32)

    def _preprocess(self, X, **kwargs):
        return X


class _NoWeightsModel(_UndeclaredModel):
    @classmethod
    def _class_tags(cls) -> dict:
        return {"supports_sample_weight": False}


class _WeightsModel(_UndeclaredModel):
    @classmethod
    def _class_tags(cls) -> dict:
        return {"supports_sample_weight": True}


class _OwnOofModel(_NoWeightsModel):
    """A model whose own out-of-fold predictions a bag may use instead of folds."""

    def predict_proba_oof(self, X, **kwargs):
        return self.predict_proba(X)

    def _more_tags(self) -> dict:
        return {"valid_oof": True}


NUM_ROWS = 200


@pytest.fixture
def data():
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"row": np.arange(NUM_ROWS), "noise": rng.normal(size=NUM_ROWS)})
    X.index = X.index + 1000  # positions and index labels differ
    y = pd.Series(X["row"].to_numpy(dtype=float), index=X.index)
    weights = rng.exponential(size=NUM_ROWS)
    weights[::10] = 0.0
    return X, y, weights


def _model(model_cls, tmp_path, fallback=None, problem_type="regression", **kwargs):
    hyperparameters = {} if fallback is None else {"ag.sample_weight_fallback": fallback}
    return model_cls(
        path=str(tmp_path),
        name=model_cls.__name__,
        problem_type=problem_type,
        eval_metric="root_mean_squared_error" if problem_type == "regression" else "accuracy",
        hyperparameters=hyperparameters,
        **kwargs,
    )


def test_class_tag_default_and_declaration():
    assert AbstractModel._get_class_tags()["supports_sample_weight"] is None
    assert _UndeclaredModel._get_class_tags()["supports_sample_weight"] is None
    assert _NoWeightsModel._get_class_tags()["supports_sample_weight"] is False
    assert _WeightsModel._get_class_tags()["supports_sample_weight"] is True
    # a bag passes the weights on to its fold models
    assert BaggedEnsembleModel._get_class_tags()["supports_sample_weight"] is True


def test_default_passes_everything_on(data, tmp_path):
    X, y, weights = data
    model = _model(_NoWeightsModel, tmp_path).fit(X=X, y=y, sample_weight=weights)
    assert model.seen["X"].index.equals(X.index)
    assert model.seen["y"].equals(y)
    assert model.seen["sample_weight"] is weights
    assert model.get_info()["sample_weight_fallback"] == "ignore"


def test_resample_fits_on_rows_repeated_by_weight(data, tmp_path):
    X, y, weights = data
    X_val, y_val, weights_val = X.iloc[:20], y.iloc[:20], weights[:20]
    model = _model(_NoWeightsModel, tmp_path, fallback="resample").fit(
        X=X, y=y, X_val=X_val, y_val=y_val, sample_weight=weights, sample_weight_val=weights_val
    )
    seen = model.seen
    assert seen["sample_weight"] is None
    num_positive = int((weights > 0).sum())
    assert len(seen["X"]) == len(seen["y"]) == num_positive
    assert seen["X"].index.equals(pd.RangeIndex(num_positive))
    assert seen["y"].index.equals(pd.RangeIndex(num_positive))
    # features and labels stay aligned: the label of a row is its number
    assert (seen["y"].to_numpy() == seen["X"]["row"].to_numpy()).all()
    assert list(seen["X"].columns) == list(X.columns)
    assert seen["X"].dtypes.equals(X.dtypes)

    counts = np.bincount(seen["X"]["row"].to_numpy(), minlength=NUM_ROWS)
    expected = weights * num_positive / weights.sum()
    assert (counts[weights == 0] == 0).all()
    assert (counts >= np.floor(expected)).all()
    assert (counts <= np.ceil(expected)).all()
    # what the model learns from the repeated rows is close to the weighted answer
    assert model.model == pytest.approx(np.average(y, weights=weights), abs=1.5)
    assert abs(model.model - np.average(y, weights=weights)) < abs(float(y.mean()) - np.average(y, weights=weights))

    # the validation data is what was passed in
    assert seen["X_val"] is X_val
    assert seen["y_val"] is y_val
    assert seen["sample_weight_val"] is weights_val
    assert model.get_info()["sample_weight_fallback"] == "resample"


@pytest.mark.parametrize("model_cls", [_WeightsModel, _UndeclaredModel])
@pytest.mark.parametrize("fallback", ["resample", "raise"])
def test_fallback_leaves_other_models_alone(data, tmp_path, model_cls, fallback):
    X, y, weights = data
    model = _model(model_cls, tmp_path, fallback=fallback).fit(X=X, y=y, sample_weight=weights)
    assert model.seen["X"].index.equals(X.index)
    assert model.seen["sample_weight"] is weights
    assert "sample_weight_fallback" not in model.get_info()


@pytest.mark.parametrize("fallback", ["ignore", "resample", "raise"])
def test_fallback_does_nothing_without_weights(data, tmp_path, fallback):
    X, y, _ = data
    model = _model(_NoWeightsModel, tmp_path, fallback=fallback).fit(X=X, y=y)
    assert model.seen["X"].index.equals(X.index)
    assert "sample_weight_fallback" not in model.get_info()


def test_equal_weights_keep_the_rows(data, tmp_path):
    X, y, _ = data
    model = _model(_NoWeightsModel, tmp_path, fallback="resample").fit(X=X, y=y, sample_weight=np.full(NUM_ROWS, 0.3))
    assert model.seen["X"]["row"].tolist() == list(range(NUM_ROWS))
    assert model.seen["sample_weight"] is None


def test_raise(data, tmp_path):
    X, y, weights = data
    model = _model(_NoWeightsModel, tmp_path, fallback="raise")
    with pytest.raises(ValueError, match="_NoWeightsModel does not support sample_weight"):
        model.fit(X=X, y=y, sample_weight=weights)


def test_unknown_fallback_is_refused(data, tmp_path):
    X, y, weights = data
    model = _model(_NoWeightsModel, tmp_path, fallback="resmaple")
    with pytest.raises(ValueError, match="ag.sample_weight_fallback"):
        model.fit(X=X, y=y)


def test_the_draw_follows_the_random_seed(data, tmp_path):
    X, y, weights = data

    def rows(seed: int, name: str) -> list[int]:
        model = _model(_NoWeightsModel, tmp_path / name, fallback="resample")
        return model.fit(X=X, y=y, sample_weight=weights, random_seed=seed).seen["X"]["row"].tolist()

    assert rows(3, "a") == rows(3, "b")
    assert rows(3, "c") != rows(4, "d")


def test_a_class_with_little_weight_keeps_a_row(tmp_path):
    X = pd.DataFrame({"row": np.arange(NUM_ROWS)})
    y = pd.Series((np.arange(NUM_ROWS) >= NUM_ROWS - 3).astype(int))
    weights = np.where(y == 1, 1e-6, 1.0)
    model = _model(_NoWeightsModel, tmp_path, fallback="resample", problem_type="binary")
    model.fit(X=X, y=y, sample_weight=weights)
    assert sorted(model.seen["y"].unique()) == [0, 1]
    assert int((model.seen["y"] == 1).sum()) == 1


def _bag(model_cls, tmp_path, fallback, **hyperparameters):
    return BaggedEnsembleModel(
        model_base=_model(model_cls, tmp_path, fallback=fallback),
        path=str(tmp_path),
        name=f"{model_cls.__name__}_BAG",
        hyperparameters={"fold_fitting_strategy": "sequential_local", **hyperparameters},
    )


def test_bag_resamples_the_fit_rows_of_each_fold_only(data, tmp_path):
    X, y, weights = data
    X, y = X.reset_index(drop=True), y.reset_index(drop=True)
    bag = _bag(_NoWeightsModel, tmp_path, fallback="resample").fit(X=X, y=y, k_fold=4, sample_weight=weights)
    children = [bag.load_child(name) for name in bag.models]
    assert len(children) == 4
    held_out = []
    for child in children:
        seen = child.seen
        fit_rows, val_rows = seen["X"]["row"].to_numpy(), seen["X_val"]["row"].to_numpy()
        assert seen["sample_weight"] is None
        # no copy of a fit row is in the held-out rows, and the held-out rows are not resampled
        assert not set(fit_rows) & set(val_rows)
        assert len(set(val_rows)) == len(val_rows) == NUM_ROWS // 4
        assert (weights[fit_rows] > 0).all()
        np.testing.assert_array_equal(seen["sample_weight_val"], weights[val_rows])
        assert child.get_info()["sample_weight_fallback"] == "resample"
        held_out.extend(val_rows)
    assert sorted(held_out) == list(range(NUM_ROWS))
    assert bag.predict_proba_oof().shape == (NUM_ROWS,)


def test_bag_does_not_use_the_own_oof_of_a_resampled_child(data, tmp_path):
    X, y, weights = data
    X, y = X.reset_index(drop=True), y.reset_index(drop=True)

    ignore = _bag(_OwnOofModel, tmp_path / "ignore", fallback="ignore", use_child_oof=True)
    ignore.fit(X=X, y=y, k_fold=4, sample_weight=weights)
    assert len(ignore.models) == 1
    assert ignore._child_oof

    # the child's own predictions would be for the resampled rows, so the bag fits folds
    resample = _bag(_OwnOofModel, tmp_path / "resample", fallback="resample", use_child_oof=True)
    resample.fit(X=X, y=y, k_fold=4, sample_weight=weights)
    assert len(resample.models) == 4
    assert not resample._child_oof
    assert resample.predict_proba_oof().shape == (NUM_ROWS,)

    # without weights nothing is resampled and the option stays
    plain = _bag(_OwnOofModel, tmp_path / "plain", fallback="resample", use_child_oof=True)
    plain.fit(X=X, y=y, k_fold=4)
    assert len(plain.models) == 1

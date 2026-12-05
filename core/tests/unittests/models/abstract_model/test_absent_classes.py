"""A multiclass model whose training labels lack a class of the problem: the class tag `handles_absent_classes`
and the fit on the classes present."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from autogluon.core.models import AbstractModel, BaggedEnsembleModel
from autogluon.core.models.greedy_ensemble.greedy_weighted_ensemble_model import (
    GreedyWeightedEnsembleModel,
    SimpleWeightedEnsembleModel,
)

NUM_CLASSES = 4
ABSENT = 2
NUM_ROWS = 80


class _FrequencyModel(AbstractModel):
    """Predicts the class frequencies of its training labels, and keeps what `_fit` received.

    Like XGBoost, it refuses training labels other than `0..num_classes-1` with every class present.
    """

    def _fit(self, X, y, X_val=None, y_val=None, sample_weight_val=None, **kwargs):
        self.seen = dict(
            X=X, y=y, X_val=X_val, y_val=y_val, sample_weight_val=sample_weight_val, num_classes=self.num_classes
        )
        labels = np.asarray(y)
        if self.problem_type != "multiclass":
            self.model = float(np.mean(labels))
            return
        if not self._get_class_tags()["handles_absent_classes"]:
            assert np.array_equal(np.unique(labels), np.arange(self.num_classes))
        self.model = np.bincount(labels, minlength=self.num_classes) / len(labels)
        if X_val is not None:
            # a model scores its own validation rows during the fit, for example to stop early
            self.seen["val_score"] = self.score(X=X_val, y=y_val)

    def _predict_proba(self, X, **kwargs):
        if self.problem_type != "multiclass":
            return np.full(len(X), self.model, dtype=np.float32)
        return np.tile(self.model, (len(X), 1)).astype(np.float32)

    def _preprocess(self, X, **kwargs):
        return X


class _HandlesModel(_FrequencyModel):
    @classmethod
    def _class_tags(cls) -> dict:
        return {"handles_absent_classes": True}


class _SklearnModel(AbstractModel):
    """A scikit-learn classifier behind the default `_predict_proba`."""

    def _fit(self, X, y, **kwargs):
        from sklearn.linear_model import LogisticRegression

        self.model = LogisticRegression().fit(X, y)

    def _preprocess(self, X, **kwargs):
        return X


@pytest.fixture
def data():
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"row": np.arange(NUM_ROWS), "noise": rng.normal(size=NUM_ROWS)})
    X.index = X.index + 1000  # positions and index labels differ
    y = pd.Series(np.arange(NUM_ROWS) % NUM_CLASSES, index=X.index, name="label")
    return X, y


def _model(model_cls, tmp_path, problem_type="multiclass"):
    return model_cls(
        path=str(tmp_path),
        name=model_cls.__name__,
        problem_type=problem_type,
        eval_metric="root_mean_squared_error" if problem_type == "regression" else "accuracy",
    )


def test_class_tag():
    assert AbstractModel._get_class_tags()["handles_absent_classes"] is False
    assert _FrequencyModel._get_class_tags()["handles_absent_classes"] is False
    assert _HandlesModel._get_class_tags()["handles_absent_classes"] is True
    # a bag passes its labels on to its fold models, and an ensemble's features hold a column per class
    assert BaggedEnsembleModel._get_class_tags()["handles_absent_classes"] is True
    assert GreedyWeightedEnsembleModel._get_class_tags()["handles_absent_classes"] is True
    assert SimpleWeightedEnsembleModel._get_class_tags()["handles_absent_classes"] is True


def test_fit_on_the_classes_present(data, tmp_path):
    X, y = data
    fit_rows = (y != ABSENT).to_numpy()
    X_fit, y_fit = X[fit_rows], y[fit_rows]
    y_fit_before = y_fit.copy()
    X_val, y_val = X.iloc[:20], y.iloc[:20]
    weights_val = np.arange(20, dtype=float)

    model = _model(_FrequencyModel, tmp_path).fit(
        X=X_fit, y=y_fit, X_val=X_val, y_val=y_val, sample_weight_val=weights_val, num_classes=NUM_CLASSES
    )

    # the model was fit on three classes numbered 0..2, class 3 of the problem being its class 2
    seen = model.seen
    assert seen["num_classes"] == model.num_classes == NUM_CLASSES - 1
    assert seen["X"] is X_fit
    assert seen["y"].index.equals(y_fit.index)
    assert seen["y"].name == "label"
    assert seen["y"].tolist() == [{0: 0, 1: 1, 3: 2}[label] for label in y_fit]
    assert y_fit.equals(y_fit_before)

    # the validation rows of the absent class are left out, with their weights
    val_rows = (y_val != ABSENT).to_numpy()
    assert seen["X_val"].index.equals(X_val.index[val_rows])
    assert seen["y_val"].index.equals(y_val.index[val_rows])
    assert seen["y_val"].tolist() == [{0: 0, 1: 1, 3: 2}[label] for label in y_val[val_rows]]
    assert seen["sample_weight_val"].tolist() == weights_val[val_rows].tolist()
    # the model's own validation score during the fit: it predicts its class 0 for 5 of the 15 rows
    assert seen["val_score"] == pytest.approx(1 / 3)

    # every class of the problem has a column, the absent one with a probability of zero
    y_pred_proba = model.predict_proba(X)
    assert y_pred_proba.shape == (NUM_ROWS, NUM_CLASSES)
    assert y_pred_proba.dtype == np.float32
    assert (y_pred_proba[:, ABSENT] == 0).all()
    np.testing.assert_allclose(np.delete(y_pred_proba, ABSENT, axis=1), 1 / 3, rtol=1e-6)
    assert ABSENT not in set(model.predict(X))
    # scored against the labels of the problem: the model predicts class 0, a quarter of the rows
    assert model.score(X=X, y=y) == pytest.approx(0.25)

    assert model.get_info()["absent_classes"] == [ABSENT]
    assert model.get_fit_metadata()["absent_classes"] == [ABSENT]


def test_every_class_present_changes_nothing(data, tmp_path):
    X, y = data
    model = _model(_FrequencyModel, tmp_path).fit(X=X, y=y, X_val=X, y_val=y, num_classes=NUM_CLASSES)
    assert model.seen["y"] is y
    assert model.seen["y_val"] is y
    assert model.seen["num_classes"] == model.num_classes == NUM_CLASSES
    assert "absent_classes" not in model.get_info()
    np.testing.assert_allclose(model.predict_proba(X), 0.25)


def test_model_that_handles_absent_classes_is_left_alone(data, tmp_path):
    X, y = data
    fit_rows = (y != ABSENT).to_numpy()
    X_fit, y_fit = X[fit_rows], y[fit_rows]
    model = _model(_HandlesModel, tmp_path).fit(X=X_fit, y=y_fit, X_val=X, y_val=y, num_classes=NUM_CLASSES)
    assert model.seen["y"] is y_fit
    assert model.seen["y_val"] is y
    assert model.seen["num_classes"] == model.num_classes == NUM_CLASSES
    assert "absent_classes" not in model.get_info()
    assert model.predict_proba(X).shape == (NUM_ROWS, NUM_CLASSES)


def test_validation_rows_of_absent_classes_only(data, tmp_path):
    X, y = data
    fit_rows = (y != ABSENT).to_numpy()
    val_rows = (y == ABSENT).to_numpy()
    model = _model(_FrequencyModel, tmp_path).fit(
        X=X[fit_rows],
        y=y[fit_rows],
        X_val=X[val_rows],
        y_val=y[val_rows],
        sample_weight_val=np.ones(val_rows.sum()),
        num_classes=NUM_CLASSES,
    )
    assert model.seen["X_val"] is None
    assert model.seen["y_val"] is None
    assert model.seen["sample_weight_val"] is None
    assert model.get_fit_metadata()["val_in_fit"] is False


def test_numpy_labels(data, tmp_path):
    X, y = data
    fit_rows = (y != ABSENT).to_numpy()
    model = _model(_FrequencyModel, tmp_path).fit(
        X=X[fit_rows], y=y[fit_rows].to_numpy(), X_val=X, y_val=y.to_numpy(), num_classes=NUM_CLASSES
    )
    assert isinstance(model.seen["y"], np.ndarray)
    assert set(model.seen["y"]) == {0, 1, 2}
    assert len(model.seen["X_val"]) == len(model.seen["y_val"]) == NUM_ROWS * 3 // 4
    assert model.predict_proba(X).shape == (NUM_ROWS, NUM_CLASSES)


def test_single_class_raises(data, tmp_path):
    X, y = data
    fit_rows = (y == 1).to_numpy()
    with pytest.raises(ValueError, match="hold a single class"):
        _model(_FrequencyModel, tmp_path).fit(X=X[fit_rows], y=y[fit_rows], num_classes=NUM_CLASSES)


def test_not_restricted_without_num_classes(data, tmp_path):
    """Without `num_classes`, the model takes the classes from its labels, as before."""
    X, y = data
    fit_rows = (y != ABSENT).to_numpy()
    y_fit = y[fit_rows]
    model = _model(_HandlesModel, tmp_path).fit(X=X[fit_rows], y=y_fit)
    assert model.seen["y"] is y_fit
    assert "absent_classes" not in model.get_info()


def test_not_restricted_when_initialized_before_fit(data, tmp_path):
    X, y = data
    fit_rows = (y != ABSENT).to_numpy()
    y_fit = y[fit_rows]
    model = _model(_HandlesModel, tmp_path)
    model.initialize(X=X, y=y, num_classes=NUM_CLASSES)
    model.fit(X=X[fit_rows], y=y_fit, num_classes=NUM_CLASSES)
    assert model.seen["y"] is y_fit
    assert model.num_classes == NUM_CLASSES


@pytest.mark.parametrize("problem_type", ["binary", "regression"])
def test_other_problem_types_are_left_alone(data, tmp_path, problem_type):
    X, y = data
    y_fit = pd.Series(np.ones(NUM_ROWS, dtype=int), index=X.index)
    num_classes = 2 if problem_type == "binary" else None
    model = _model(_FrequencyModel, tmp_path, problem_type=problem_type).fit(X=X, y=y_fit, num_classes=num_classes)
    assert model.seen["y"] is y_fit
    assert model.predict_proba(X).shape == (NUM_ROWS,)


def test_two_classes_of_three(tmp_path):
    """A multiclass model fit on two of the classes returns two columns, which become three."""
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"a": rng.normal(size=120), "b": rng.normal(size=120)})
    y = pd.Series(np.where(X["a"] > 0, 2, 0))
    model = _model(_SklearnModel, tmp_path).fit(X=X, y=y, num_classes=3)
    y_pred_proba = model.predict_proba(X)
    assert y_pred_proba.shape == (120, 3)
    assert (y_pred_proba[:, 1] == 0).all()
    np.testing.assert_allclose(y_pred_proba.sum(axis=1), 1.0, rtol=1e-6)
    assert set(model.predict(X)) == {0, 2}
    assert model.score(X=X, y=y) > 0.95


def test_saved_model_keeps_the_absent_classes(data, tmp_path):
    X, y = data
    fit_rows = (y != ABSENT).to_numpy()
    model = _model(_FrequencyModel, tmp_path).fit(X=X[fit_rows], y=y[fit_rows], num_classes=NUM_CLASSES)
    expected = model.predict_proba(X)
    model.save()
    loaded = _FrequencyModel.load(model.path)
    np.testing.assert_array_equal(loaded.predict_proba(X), expected)
    assert loaded.get_info()["absent_classes"] == [ABSENT]


def test_bag_with_a_fold_that_lacks_a_class(data, tmp_path):
    X, y = data
    X, y = X.reset_index(drop=True), y.reset_index(drop=True)
    # three folds; every row of class 2 is held out in the first fold, so its model is fit on three classes
    fold = np.where(y == ABSENT, 0, np.arange(NUM_ROWS) % 3)
    splits = [(np.flatnonzero(fold != k), np.flatnonzero(fold == k)) for k in range(3)]
    bag = BaggedEnsembleModel(
        model_base=_model(_FrequencyModel, tmp_path),
        path=str(tmp_path),
        name="Frequency_BAG",
        hyperparameters={"fold_fitting_strategy": "sequential_local", "custom_splits": splits},
    ).fit(X=X, y=y, k_fold=3, num_classes=NUM_CLASSES)

    children = [bag.load_child(name) for name in bag.models]
    assert [child.get_info().get("absent_classes") for child in children] == [[ABSENT], None, None]
    assert [child.num_classes for child in children] == [3, 4, 4]

    y_pred_proba_oof = bag.predict_proba_oof()
    assert y_pred_proba_oof.shape == (NUM_ROWS, NUM_CLASSES)
    # the rows of the absent class were predicted by the model that never saw the class
    assert (y_pred_proba_oof[fold == 0, ABSENT] == 0).all()
    assert (y_pred_proba_oof[fold != 0, ABSENT] > 0).all()
    np.testing.assert_allclose(y_pred_proba_oof.sum(axis=1), 1.0, rtol=1e-6)

    y_pred_proba = bag.predict_proba(X)
    assert y_pred_proba.shape == (NUM_ROWS, NUM_CLASSES)
    expected = np.mean([child.predict_proba(X) for child in children], axis=0)
    np.testing.assert_allclose(y_pred_proba, expected, rtol=1e-6)
    assert (y_pred_proba[:, ABSENT] > 0).all()

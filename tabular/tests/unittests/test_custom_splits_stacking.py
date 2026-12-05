"""Stacking and `custom_splits` that leave rows unvalidated.

Forward-chaining splits passed as `custom_splits` train on rows that no split validates. A bagged model has no
out-of-fold prediction for those rows, so a stacker model on top of it would be fit on missing values. `TabularPredictor.fit` refuses the combination before any model is fit, as it does for a
`validation_structure` with the same property, and the trainer refuses a stack layer whose base models miss rows.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from autogluon.tabular import TabularPredictor

N_ROWS = 120


@pytest.fixture
def data() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    frame = pd.DataFrame({"a": rng.normal(size=N_ROWS), "b": rng.normal(size=N_ROWS)})
    frame["y"] = 2.0 * frame["a"] - frame["b"] + rng.normal(scale=0.1, size=N_ROWS)
    return frame


def _forward_chaining_splits() -> list[tuple[np.ndarray, np.ndarray]]:
    """Three windows that validate rows 30 to 119; rows 0 to 29 are only ever trained on."""
    return [(np.arange(0, end - 30), np.arange(end - 30, end)) for end in (60, 90, 120)]


def _k_fold_splits() -> list[tuple[np.ndarray, np.ndarray]]:
    """Three folds that validate every row once."""
    rows = np.arange(N_ROWS)
    return [(rows[rows % 3 != fold], rows[rows % 3 == fold]) for fold in range(3)]


def _fit(data: pd.DataFrame, tmp_path, **fit_kwargs) -> TabularPredictor:
    fit_kwargs.setdefault("hyperparameters", {"DUMMY": {}})
    fit_kwargs.setdefault("fit_weighted_ensemble", False)
    return TabularPredictor(label="y", problem_type="regression", path=str(tmp_path), verbosity=0).fit(
        data, num_bag_folds=3, num_bag_sets=1, **fit_kwargs
    )


@pytest.mark.parametrize(
    "stacking, named",
    [
        ({"num_stack_levels": 1, "dynamic_stacking": False}, "num_stack_levels=1"),
        ({"num_stack_levels": 1, "dynamic_stacking": True}, "num_stack_levels=1, dynamic_stacking=True"),
    ],
    ids=["stack_levels", "dynamic_stacking"],
)
@pytest.mark.parametrize("through", ["ag_args_ensemble", "core_kwargs"])
def test_custom_splits_with_unvalidated_rows_refuse_stacking(data, tmp_path, stacking, named, through):
    ensemble_args = {"custom_splits": _forward_chaining_splits()}
    splits_kwargs = (
        {"ag_args_ensemble": ensemble_args}
        if through == "ag_args_ensemble"
        else {"core_kwargs": {"ag_args_ensemble": ensemble_args}}
    )
    message = (
        rf"`custom_splits` leaves some rows without.*combined with {named}:.*or pass splits that validate every row"
    )
    with pytest.raises(ValueError, match=message):
        _fit(data, tmp_path, **splits_kwargs, **stacking)
    # refused before a model was fit
    assert not (tmp_path / "models").exists()


def test_custom_splits_that_validate_every_row_stack(data, tmp_path):
    predictor = _fit(
        data,
        tmp_path,
        num_stack_levels=1,
        dynamic_stacking=False,
        ag_args_ensemble={"custom_splits": _k_fold_splits()},
    )
    assert any(name.endswith("_L2") for name in predictor.model_names())


def test_custom_splits_with_unvalidated_rows_fit_without_stacking(data, tmp_path):
    """Without stacking the splits are fine: the rows they leave out have no out-of-fold prediction."""
    predictor = _fit(
        data,
        tmp_path,
        num_stack_levels=0,
        dynamic_stacking=False,
        fit_weighted_ensemble=True,
        ag_args_ensemble={"custom_splits": _forward_chaining_splits()},
    )
    base = next(name for name in predictor.model_names() if "WeightedEnsemble" not in name)
    oof = np.asarray(predictor._trainer.get_model_oof(base), dtype=float)
    assert np.isnan(oof[:30]).all()
    assert not np.isnan(oof[30:]).any()


def test_splits_of_one_model_are_refused_at_the_stack_layer(data, tmp_path):
    """Splits in the hyperparameters of one model reach only the trainer, which names the model."""
    with pytest.raises(ValueError, match=r"Cannot fit stack level 2: 30 of 120 rows.*\['Dummy_BAG_L1'\]"):
        _fit(
            data,
            tmp_path,
            hyperparameters={"DUMMY": {"ag_args_ensemble": {"custom_splits": _forward_chaining_splits()}}},
            num_stack_levels=1,
            dynamic_stacking=False,
        )


def test_fit_extra_on_base_models_with_unvalidated_rows_is_refused(data, tmp_path):
    predictor = _fit(
        data,
        tmp_path,
        num_stack_levels=0,
        dynamic_stacking=False,
        ag_args_ensemble={"custom_splits": _forward_chaining_splits()},
    )
    base = predictor.model_names()
    with pytest.raises(ValueError, match="Cannot fit stack level 2: 30 of 120 rows"):
        predictor.fit_extra(hyperparameters={"DUMMY": {}}, base_model_names=base, fit_weighted_ensemble=False)

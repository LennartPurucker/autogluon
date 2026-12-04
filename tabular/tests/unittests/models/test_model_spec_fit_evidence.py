"""Evidence for the pull request, not kept on master: a model that states its facts in `ag_spec` is fitted exactly
like the same model that states them one by one."""

from __future__ import annotations

import numpy as np
import pytest

from autogluon.core.models import AbstractModel, ModelSpec
from autogluon.tabular import TabularPredictor
from autogluon.tabular.testing import FitHelper

SEEDS_SEEN: dict[str, list] = {}


class _LinearBase(AbstractModel):
    def _preprocess(self, X, **kwargs):
        X = super()._preprocess(X, **kwargs)
        return X.select_dtypes("number").fillna(0).to_numpy(dtype=np.float32)

    def _fit(self, X, y, **kwargs):
        from sklearn.linear_model import SGDClassifier

        params = self._get_model_params()
        SEEDS_SEEN.setdefault(type(self).__name__, []).append(params.get("random_state"))
        self.model = SGDClassifier(loss="log_loss", max_iter=20, tol=None, **params).fit(self.preprocess(X), y)


class _SeparateLinear(_LinearBase):
    ag_key = "EVIDENCE_SEPARATE"
    ag_name = "Evidence"
    ag_priority = 7
    seed_name = "random_state"
    _supported_problem_types = ["binary", "multiclass"]
    default_resources_physical_cores_only = True
    _default_auxiliary_params_extra = {"max_rows": 5000, "max_classes": 3}
    _default_ag_args_ensemble_extra = {
        "fold_fitting_strategy": "sequential_local",
        "vary_seed_across_folds": True,
        "refit_folds": True,
    }

    def _more_tags(self) -> dict:
        return {"can_refit_full": True}


class _SpecLinear(_LinearBase):
    ag_spec = ModelSpec(
        key="EVIDENCE_SPEC",
        name="Evidence",
        priority=7,
        problem_types=("binary", "multiclass"),
        seed_param="random_state",
        physical_cores_only=True,
        max_rows=5000,
        max_classes=3,
        parallel_folds=False,
        seed_per_child=True,
        refit_folds=True,
        can_refit_full=True,
    )


def _fit(model_cls, tmp_path, dataset: str, **fit_kwargs):
    train_data, test_data, info = FitHelper.load_dataset(dataset)
    predictor = TabularPredictor(label=info["label"], path=str(tmp_path / model_cls.__name__), verbosity=0).fit(
        train_data,
        hyperparameters={model_cls: {}},
        fit_weighted_ensemble=False,
        raise_on_model_failure=True,
        **fit_kwargs,
    )
    bag_infos = {}
    for name in predictor.model_names():
        model = predictor._trainer.load_model(name)
        bag_infos[name] = {
            "is_bag": hasattr(model, "_get_tags_child"),
            "params": {k: v for k, v in model.params.items() if k not in ("model_type",)},
            "tags": model._get_tags(),
            "child_tags": model._get_tags_child() if hasattr(model, "_get_tags_child") else None,
        }
    return predictor, predictor.predict_proba(test_data), bag_infos


@pytest.mark.parametrize("fit_kwargs", [dict(num_bag_folds=3), dict(num_bag_folds=3, num_bag_sets=2), dict()])
@pytest.mark.parametrize("dataset", ["toy_binary_10", "toy_multiclass_30"])
def test_spec_model_is_fitted_like_separate_statements(tmp_path, dataset, fit_kwargs):
    SEEDS_SEEN.clear()
    separate, proba_separate, info_separate = _fit(_SeparateLinear, tmp_path, dataset, **fit_kwargs)
    spec, proba_spec, info_spec = _fit(_SpecLinear, tmp_path, dataset, **fit_kwargs)
    if not fit_kwargs:
        spec.refit_full()
        separate.refit_full()
        proba_separate = separate.predict_proba(FitHelper.load_dataset(dataset)[1], model="Evidence_FULL")
        proba_spec = spec.predict_proba(FitHelper.load_dataset(dataset)[1], model="Evidence_FULL")

    assert spec.model_names() == separate.model_names()
    assert info_spec == info_separate
    assert SEEDS_SEEN["_SpecLinear"] == SEEDS_SEEN["_SeparateLinear"]
    assert len(set(SEEDS_SEEN["_SpecLinear"])) > 1 or not fit_kwargs
    np.testing.assert_array_equal(proba_spec.to_numpy(), proba_separate.to_numpy())
    leaderboards = [p.leaderboard(silent=True)[["model", "score_val", "fit_order"]] for p in (spec, separate)]
    assert leaderboards[0].equals(leaderboards[1])


class _SeparateLinearTiny(_SeparateLinear):
    _default_auxiliary_params_extra = {"max_rows": 1}


class _SpecLinearTiny(_SpecLinear):
    ag_spec = _SpecLinear.ag_spec.replace(max_rows=1)


@pytest.mark.parametrize("model_cls", [_SeparateLinear, _SpecLinear, _SeparateLinearTiny, _SpecLinearTiny])
def test_spec_limit_skips_the_model_like_a_separate_statement(tmp_path, model_cls):
    train_data, _, info = FitHelper.load_dataset("toy_binary_10")
    predictor = TabularPredictor(label=info["label"], path=str(tmp_path), verbosity=0).fit(
        train_data,
        hyperparameters={model_cls: {}},
        fit_weighted_ensemble=False,
        raise_on_no_models_fitted=False,
    )
    assert predictor.model_names() == ([] if "Tiny" in model_cls.__name__ else ["Evidence"])

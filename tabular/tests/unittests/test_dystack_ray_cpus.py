"""The Ray that a DyStack sub-fit starts has the CPUs of the fit."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from autogluon.tabular import TabularPredictor


def _train(rows: int = 400) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    frame = pd.DataFrame(rng.normal(size=(rows, 4)), columns=list("abcd"))
    frame["y"] = (frame["a"] + rng.normal(scale=0.5, size=rows) > 0).astype(int)
    return frame


@pytest.mark.parametrize("enable_ray_logging", [True, False])
def test_the_ray_of_a_dystack_sub_fit_has_the_cpus_of_the_fit(enable_ray_logging, tmp_path):
    ray = pytest.importorskip("ray")
    if ray.is_initialized():
        ray.shutdown()
    try:
        predictor = TabularPredictor(label="y", path=str(tmp_path), verbosity=0).fit(
            _train(),
            hyperparameters={"GBM": {"num_boost_round": 5}},
            num_bag_folds=2,
            num_bag_sets=1,
            num_stack_levels=1,
            dynamic_stacking=True,
            ds_args={"memory_safe_fits": True, "enable_ray_logging": enable_ray_logging},
            num_cpus=2,
            num_gpus=0,
        )
        assert ray.is_initialized()
        assert ray.cluster_resources()["CPU"] == 2
        # the folds of the bags ran on that Ray, inside the sub-fit and after it
        assert predictor.model_names()
        strategies = {
            predictor._trainer.load_model(name)._child_oof for name in predictor.model_names() if "BAG" in name
        }
        assert strategies == {False}
    finally:
        ray.shutdown()

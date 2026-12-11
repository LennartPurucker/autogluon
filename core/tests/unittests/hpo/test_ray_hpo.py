import os
import sys
import tempfile
import time
import uuid

import pytest

if sys.platform == "win32" and sys.version_info >= (3, 13):
    pytest.skip("No ray support on Windows with Python 3.13", allow_module_level=True)

from ray import tune

from autogluon.core.hpo.ray_hpo import AutommRayTuneAdapter, RayTuneAdapter, TabularRayTuneAdapter, run
from autogluon.core.hpo.ray_tune_constants import SCHEDULER_PRESETS, SEARCHER_PRESETS


class DummyAdapter(RayTuneAdapter):
    supported_searchers = list(SEARCHER_PRESETS.keys())
    supported_schedulers = list(SCHEDULER_PRESETS.keys())

    @property
    def adapter_type(self):
        return "dummy"

    def get_resource_calculator(self, **kwargs):
        pass

    def get_resources_per_trial(self, total_resources, num_samples, **kwargs):
        return {"cpu": 1}

    def trainable_args_update_method(self, trainable_args):
        return {}


DUMMY_SEARCH_SPACE = {"a": tune.uniform(0, 1), "b": tune.uniform(0, 20)}


def _dummy_objective(x, a, b):
    return a * (x**0.5) + b


def _dummy_trainable(config):
    for x in range(20):
        score = _dummy_objective(x, config["a"], config["b"])

        tune.report({"score": score})


def test_invalid_searcher():
    hyperparameter_tune_kwargs = dict(
        searcher="abc",
        scheduler="FIFO",
        num_trials=1,
    )
    with tempfile.TemporaryDirectory() as root:
        with pytest.raises(Exception) as e_info:
            run(
                trainable=_dummy_trainable,
                trainable_args=dict(),
                search_space=DUMMY_SEARCH_SPACE,
                hyperparameter_tune_kwargs=hyperparameter_tune_kwargs,
                metric="score",
                mode="min",
                save_dir=root,
                ray_tune_adapter=DummyAdapter(),
            )


def test_invalid_scheduler():
    hyperparameter_tune_kwargs = dict(
        searcher="random",
        scheduler="abc",
        num_trials=1,
    )
    with tempfile.TemporaryDirectory() as root:
        with pytest.raises(Exception) as e_info:
            run(
                trainable=_dummy_trainable,
                trainable_args=dict(),
                search_space=DUMMY_SEARCH_SPACE,
                hyperparameter_tune_kwargs=hyperparameter_tune_kwargs,
                metric="score",
                mode="min",
                save_dir=root,
                ray_tune_adapter=DummyAdapter(),
            )


def test_invalid_preset():
    hyperparameter_tune_kwargs = "abc"
    with tempfile.TemporaryDirectory() as root:
        with pytest.raises(Exception) as e_info:
            run(
                trainable=_dummy_trainable,
                trainable_args=dict(),
                search_space=DUMMY_SEARCH_SPACE,
                hyperparameter_tune_kwargs=hyperparameter_tune_kwargs,
                metric="score",
                mode="min",
                save_dir=root,
                ray_tune_adapter=DummyAdapter(),
            )


def test_empty_search_space():
    hyperparameter_tune_kwargs = dict(
        searcher="random",
        scheduler="FIFO",
        num_trials=1,
    )
    with tempfile.TemporaryDirectory() as root:
        with pytest.raises(Exception) as e_info:
            run(
                trainable=_dummy_trainable,
                trainable_args=dict(),
                search_space=dict(),
                hyperparameter_tune_kwargs=hyperparameter_tune_kwargs,
                metric="score",
                mode="min",
                save_dir=root,
                ray_tune_adapter=DummyAdapter(),
            )


@pytest.mark.platform
@pytest.mark.parametrize("searcher", list(SEARCHER_PRESETS.keys()))
@pytest.mark.parametrize("scheduler", list(SCHEDULER_PRESETS.keys()))
def test_run(searcher, scheduler):
    hyperparameter_tune_kwargs = dict(
        searcher=searcher,
        scheduler=scheduler,
        num_trials=2,
    )
    with tempfile.TemporaryDirectory() as root:
        analysis = run(
            trainable=_dummy_trainable,
            trainable_args=dict(),
            search_space=DUMMY_SEARCH_SPACE,
            hyperparameter_tune_kwargs=hyperparameter_tune_kwargs,
            metric="score",
            mode="min",
            save_dir=root,
            ray_tune_adapter=DummyAdapter(),
        )
        assert analysis is not None
        assert analysis.best_result is not None
        assert analysis.best_result["score"] is not None


class PlannedAdapter(DummyAdapter):
    """An adapter with a plan of trials of 1 CPU at a time, as a fit plans them for its CPUs."""

    def __init__(self, trials_at_a_time: int):
        super().__init__()
        self.trials_at_a_time = trials_at_a_time

    def get_resources_per_trial(self, total_resources, num_samples, **kwargs):
        self.num_parallel_jobs = self.trials_at_a_time
        return {"cpu": 1}

    def trainable_args_update_method(self, trainable_args):
        return trainable_args


def _slow_trainable(config, log_dir):
    start = time.time()
    time.sleep(4.0)  # Tune hands the trials of a searcher out about 2 seconds apart: shorter ones never overlap
    with open(os.path.join(log_dir, uuid.uuid4().hex), "w") as file:
        file.write(f"{start} {time.time()}")
    tune.report({"score": config["a"]})


@pytest.mark.parametrize("searcher", list(SEARCHER_PRESETS.keys()))
@pytest.mark.parametrize(("planned", "given"), [(1, None), (3, 1)], ids=["planned", "given by the caller"])
def test_the_trials_at_a_time_are_the_ones_planned(searcher, planned, given, tmp_path, monkeypatch):
    """A Ray with 4 CPUs has room for all three trials of 1 CPU. One runs at a time where that is the plan of
    the fit, and where the caller gives it as the limit (`max_concurrent_trials`) next to a plan of three."""
    import ray

    monkeypatch.delenv("RAY_ADDRESS", raising=False)
    if ray.is_initialized():
        ray.shutdown()  # the test is about a Ray with more CPUs than the plan uses, so it starts its own
    log_dir = tmp_path / "trials"
    log_dir.mkdir()
    try:
        ray.init(num_cpus=4, log_to_driver=False, logging_level="ERROR")
        analysis = run(
            trainable=_slow_trainable,
            trainable_args=dict(log_dir=str(log_dir)),
            search_space=DUMMY_SEARCH_SPACE,
            hyperparameter_tune_kwargs=dict(searcher=searcher, scheduler="FIFO", num_trials=3),
            metric="score",
            mode="min",
            save_dir=str(tmp_path / "run"),
            ray_tune_adapter=PlannedAdapter(planned),
            tune_config_kwargs={"max_concurrent_trials": given} if given else None,
        )
    finally:
        ray.shutdown()
    assert analysis.best_result is not None
    spans = sorted(tuple(map(float, file.read_text().split())) for file in log_dir.iterdir())
    assert len(spans) == 3
    assert max(sum(start <= at < end for start, end in spans) for at, _ in spans) == 1


@pytest.mark.parametrize(("num_cpus", "cpus_per_trial"), [(4, 1), (6, 1), (7, 1), (10, 2), (16, 4)])
def test_the_memory_of_the_fit_limits_the_trials_at_a_time(num_cpus, cpus_per_trial, tmp_path, monkeypatch):
    """Memory for 4 trials: a trial gets whole CPUs, so 6 CPUs make trials of 1 CPU, and the CPUs alone would run
    6 of them at a time. The executor hands the 4 on to the run, below a higher limit of the caller."""
    import pandas as pd

    from autogluon.common.utils.resource_utils import ResourceManager
    from autogluon.core.hpo import ray_hpo
    from autogluon.core.hpo.executors import RayHpoExecutor
    from autogluon.core.models import AbstractModel

    class Model(AbstractModel):
        def get_minimum_resources(self, **kwargs):
            return {"num_cpus": 1, "num_gpus": 0}

        def estimate_memory_usage(self, **kwargs):
            return 10

    monkeypatch.setattr(ResourceManager, "get_available_virtual_mem", staticmethod(lambda *args, **kwargs: 45))
    X, y = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0]}), pd.Series([1.0, 2.0, 3.0, 4.0])
    model = Model(path=str(tmp_path), name="m", hyperparameters={})
    model.initialize(X=X, y=y)
    executor = RayHpoExecutor()
    executor.initialize({"scheduler": "FIFO", "searcher": "random", "num_trials": 20})
    executor.register_resources(model, num_cpus=num_cpus, num_gpus=0, X=X, y=y)
    assert executor.hyperparameter_tune_kwargs["resources_per_trial"]["num_cpus"] == cpus_per_trial
    assert executor.max_trials_in_parallel_with_mem == 4
    runs = []
    monkeypatch.setattr(ray_hpo, "run", lambda **kwargs: runs.append(kwargs))
    for given, limit in [(None, 4), (8, 4), (2, 2)]:
        executor.execute(
            model_trial=None,
            train_fn_kwargs={},
            directory=str(tmp_path),
            minimum_cpu_per_trial=1,
            minimum_gpu_per_trial=0,
            model_estimate_memory_usage=10,
            adapter_type="tabular",
            tune_config_kwargs={"max_concurrent_trials": given} if given else None,
        )
        assert runs[-1]["tune_config_kwargs"] == {"max_concurrent_trials": limit}

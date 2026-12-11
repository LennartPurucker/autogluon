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
    """An adapter whose plan is one trial at a time with 1 CPU, as a fit with memory for one trial plans."""

    def get_resources_per_trial(self, total_resources, num_samples, **kwargs):
        self.num_parallel_jobs = 1
        return {"cpu": 1}

    def trainable_args_update_method(self, trainable_args):
        return trainable_args


def _slow_trainable(config, log_dir):
    start = time.time()
    time.sleep(2.0)
    with open(os.path.join(log_dir, uuid.uuid4().hex), "w") as file:
        file.write(f"{start} {time.time()}")
    tune.report({"score": config["a"]})


@pytest.mark.parametrize("searcher", list(SEARCHER_PRESETS.keys()))
def test_the_trials_at_a_time_are_the_ones_planned(searcher, tmp_path):
    """A Ray with 4 CPUs has room for all three trials of 1 CPU. The plan is one at a time, and one runs."""
    import ray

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
            ray_tune_adapter=PlannedAdapter(),
        )
    finally:
        ray.shutdown()
    assert analysis.best_result is not None
    spans = sorted(tuple(map(float, file.read_text().split())) for file in log_dir.iterdir())
    assert len(spans) == 3
    assert max(sum(start <= at < end for start, end in spans) for at, _ in spans) == 1

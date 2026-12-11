import os
import sys
import tempfile
import time
import uuid

import pandas as pd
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
    time.sleep(4.0)
    with open(os.path.join(log_dir, uuid.uuid4().hex), "w") as file:
        file.write(f"{start} {time.time()}")
    tune.report({"score": config["a"]})


@pytest.mark.parametrize(("planned", "given"), [(1, None), (3, 1)], ids=["planned", "given by the caller"])
def test_the_trials_at_a_time_are_the_ones_planned(planned, given, tmp_path):
    """A Ray with 4 CPUs has room for all three trials of 1 CPU. One runs at a time where that is the plan of
    the fit, and where the caller gives it as the limit (`max_concurrent_trials`) next to a plan of three.

    With the random searcher, which hands out its trials at once. Another searcher hands them out seconds
    apart, more so on a loaded machine, so its trials can run one at a time without a limit: what `run` gives
    Tune for it is tested without a run (`test_the_limit_tune_gets_is_the_lowest_one`)."""
    import ray

    if ray.is_initialized():
        ray.shutdown()  # the test is about a Ray with more CPUs than the plan uses, so it starts its own
    log_dir = tmp_path / "trials"
    log_dir.mkdir()
    try:
        # "local": a Ray of its own, also where `RAY_ADDRESS` or a head node on this machine names a cluster
        ray.init(address="local", num_cpus=4, log_to_driver=False, logging_level="ERROR")
        analysis = run(
            trainable=_slow_trainable,
            trainable_args=dict(log_dir=str(log_dir)),
            search_space=DUMMY_SEARCH_SPACE,
            hyperparameter_tune_kwargs=dict(searcher="random", scheduler="FIFO", num_trials=3),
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


class _TunerThatReturns:
    """Stands for `tune.Tuner` where a test needs a run that ends: `fit` records the limit the searcher has
    while the trials would run."""

    limits_in_fit: list = []

    def __init__(self, *args, tune_config, **kwargs):
        self.search_alg = tune_config.search_alg

    def fit(self):
        from types import SimpleNamespace

        self.limits_in_fit.append(getattr(self.search_alg, "max_concurrent", None))
        return SimpleNamespace(_experiment_analysis="analysis")


class _TunerReached(Exception):
    pass


def _given_to_tune(monkeypatch, tmp_path, searcher, planned, given):
    """What `run` gives Tune for a plan of the fit and a limit of the caller, without a run: the
    `max_concurrent_trials` of the config, the limit of the searcher, and the searcher."""
    from autogluon.core.hpo import ray_hpo

    seen = {}

    def tuner(*args, tune_config, **kwargs):
        seen["config"] = tune_config.max_concurrent_trials
        seen["searcher"] = getattr(tune_config.search_alg, "max_concurrent", None)
        seen["search_alg"] = tune_config.search_alg
        raise _TunerReached

    monkeypatch.setattr(ray_hpo.tune, "Tuner", tuner)
    monkeypatch.setattr(ray_hpo.ray, "is_initialized", lambda: True)  # no Ray is started for this
    with pytest.raises(_TunerReached):
        run(
            trainable=_dummy_trainable,
            trainable_args=dict(),
            search_space=DUMMY_SEARCH_SPACE,
            hyperparameter_tune_kwargs=dict(searcher=searcher, scheduler="FIFO", num_trials=3),
            metric="score",
            mode="min",
            save_dir=str(tmp_path / "run"),
            ray_tune_adapter=PlannedAdapter(planned),
            tune_config_kwargs=None if given is None else {"max_concurrent_trials": given, "reuse_actors": False},
        )
    return seen


@pytest.mark.parametrize("searcher", list(SEARCHER_PRESETS.keys()))
@pytest.mark.parametrize(
    ("planned", "given", "limit"),
    [
        (1, None, 1),
        (3, 1, 1),  # the limit of the caller below the plan
        (2, 5, 2),  # the plan below the limit of the caller, as with the trials the memory holds
        (None, 2, 2),
        (3, 0, 3),  # 0 is no limit for Tune
        (3.3333, None, 3),  # a GPU share per trial plans a float
        (2.9999999999999996, None, 3),
        (0.5, None, 1),
        (4, 2.5, 2),
        (None, None, None),
        (None, 0, None),
    ],
)
def test_the_limit_tune_gets_is_the_lowest_one(searcher, planned, given, limit, tmp_path, monkeypatch):
    """Tune limits a searcher through `max_concurrent_trials`. The random searcher has a limit of its own, which
    Tune does not set from that key."""
    seen = _given_to_tune(monkeypatch, tmp_path, searcher, planned, given)
    if searcher == "random":
        assert seen["config"] is None and seen["searcher"] == (limit or 0)
    else:
        assert seen["config"] == limit and type(seen["config"]) in (int, type(None))


@pytest.mark.parametrize("searcher", list(SEARCHER_PRESETS.keys()))
@pytest.mark.parametrize("given", [-1, 0.5])
def test_a_limit_of_the_caller_below_one_is_an_error(searcher, given, tmp_path, monkeypatch):
    """As in Tune. It is not read as a limit of one trial at a time, and the run does not start."""
    from autogluon.core.hpo import ray_hpo

    monkeypatch.setattr(ray_hpo.ray, "is_initialized", lambda: True)
    monkeypatch.setattr(ray_hpo.tune, "Tuner", _TunerThatReturns)  # without the check the run would return
    with pytest.raises(ValueError, match="max_concurrent_trials must be greater or equal than 1"):
        run(
            trainable=_dummy_trainable,
            trainable_args=dict(),
            search_space=DUMMY_SEARCH_SPACE,
            hyperparameter_tune_kwargs=dict(searcher=searcher, scheduler="FIFO", num_trials=3),
            metric="score",
            mode="min",
            save_dir=str(tmp_path / "run"),
            ray_tune_adapter=PlannedAdapter(4),
            tune_config_kwargs={"max_concurrent_trials": given},
        )


@pytest.mark.parametrize(("own", "planned", "in_the_run"), [(1, 3, 1), (5, 2, 2), (0, 2, 2), (5, None, 5)])
def test_a_random_searcher_of_the_caller_keeps_its_own_limit(own, planned, in_the_run, tmp_path, monkeypatch):
    """A lower limit on the object holds in the run, a higher one is lowered for the run only: the object has
    the limit it came with after it, where the run raises and where it returns."""
    from ray.tune.search import BasicVariantGenerator

    from autogluon.core.hpo import ray_hpo

    searcher = BasicVariantGenerator(max_concurrent=own)
    seen = _given_to_tune(monkeypatch, tmp_path, searcher, planned, None)
    assert seen["search_alg"] is searcher and seen["config"] is None
    assert seen["searcher"] == in_the_run
    assert searcher.max_concurrent == own
    monkeypatch.setattr(ray_hpo.tune, "Tuner", _TunerThatReturns)
    monkeypatch.setattr(_TunerThatReturns, "limits_in_fit", [])
    for _ in range(2):  # the object of the caller in two runs
        analysis = run(
            trainable=_dummy_trainable,
            trainable_args=dict(),
            search_space=DUMMY_SEARCH_SPACE,
            hyperparameter_tune_kwargs=dict(searcher=searcher, scheduler="FIFO", num_trials=3),
            metric="score",
            mode="min",
            save_dir=str(tmp_path / "run"),
            ray_tune_adapter=PlannedAdapter(planned),
        )
        assert analysis == "analysis" and searcher.max_concurrent == own
    assert _TunerThatReturns.limits_in_fit == [in_the_run, in_the_run]


def _memory_for_four_jobs(monkeypatch):
    from autogluon.common.utils.resource_utils import ResourceManager

    monkeypatch.setattr(ResourceManager, "get_available_virtual_mem", staticmethod(lambda *args, **kwargs: 45))
    # the CPUs of a trial are at most the ones of the machine, which is not what these tests are about
    monkeypatch.setattr(ResourceManager, "get_cpu_count", staticmethod(lambda *args, **kwargs: 64))


def _model_that_needs_ten_bytes(tmp_path, hyperparameters=None):
    from autogluon.core.models import AbstractModel

    class Model(AbstractModel):
        def get_minimum_resources(self, **kwargs):
            return {"num_cpus": 1, "num_gpus": 0}

        def estimate_memory_usage(self, **kwargs):
            return 10

    return Model(path=str(tmp_path / "m"), name="m", hyperparameters=hyperparameters or {})


def _executor():
    from autogluon.core.hpo.executors import RayHpoExecutor

    executor = RayHpoExecutor()
    executor.initialize({"scheduler": "FIFO", "searcher": "random", "num_trials": 20})
    return executor


HPO_X, HPO_Y = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0]}), pd.Series([1.0, 2.0, 3.0, 4.0])


@pytest.mark.parametrize(("num_cpus", "cpus_per_trial"), [(4, 1), (6, 1), (7, 1), (10, 2), (16, 4)])
def test_the_memory_of_the_fit_limits_the_trials_at_a_time(num_cpus, cpus_per_trial, tmp_path, monkeypatch):
    """Memory for 4 trials: a trial gets whole CPUs, so 6 CPUs make trials of 1 CPU, and the CPUs alone would run
    6 of them at a time. The executor hands the 4 on to the run, below a higher limit of the caller."""
    from autogluon.core.hpo import ray_hpo

    _memory_for_four_jobs(monkeypatch)
    X, y = HPO_X, HPO_Y
    model = _model_that_needs_ten_bytes(tmp_path)
    model.initialize(X=X, y=y)
    executor = _executor()
    executor.register_resources(model, num_cpus=num_cpus, num_gpus=0, X=X, y=y)
    assert executor.hyperparameter_tune_kwargs["resources_per_trial"]["num_cpus"] == cpus_per_trial
    assert executor.max_trials_in_parallel_with_mem == 4
    # the resources of a trial stay as they were planned in a second call, and the trials the memory holds too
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


def _bag(tmp_path, child=None, bag=None):
    from autogluon.core.models import BaggedEnsembleModel

    model = BaggedEnsembleModel(
        _model_that_needs_ten_bytes(tmp_path, child), path=str(tmp_path / "b"), name="b", hyperparameters=bag or {}
    )
    model.initialize(X=HPO_X, y=HPO_Y)
    model.estimate_memory_usage = lambda **kwargs: 10  # of one fold
    return model


@pytest.mark.parametrize(("k_fold", "cpus_per_trial", "trials"), [(2, 8, 2), (4, 16, 1), (8, 16, 1)])
def test_the_memory_of_the_fit_limits_the_bags_at_a_time(k_fold, cpus_per_trial, trials, tmp_path, monkeypatch):
    """Memory for 4 folds: a bag fits its folds at a time, so the memory holds 2 bags of 2 folds, and one bag
    where a bag has more folds than the memory holds."""
    _memory_for_four_jobs(monkeypatch)
    executor = _executor()
    executor.register_resources(_bag(tmp_path), num_cpus=16, num_gpus=0, k_fold=k_fold, X=HPO_X, y=HPO_Y)
    assert executor.hyperparameter_tune_kwargs["resources_per_trial"]["num_cpus"] == cpus_per_trial
    assert executor.max_trials_in_parallel_with_mem == trials


def test_the_folds_the_user_plans_are_not_limited_by_the_memory_of_whole_bags(tmp_path, monkeypatch):
    """With CPUs per fold from the user a trial fits the folds these CPUs hold, not all of its folds, so the
    count of whole bags the memory holds does not apply (16 CPUs, 5 per fold: 3 folds at a time)."""
    _memory_for_four_jobs(monkeypatch)
    executor = _executor()
    planned = _bag(tmp_path, bag={"ag.num_gpus": 0})
    executor.register_resources(planned, num_cpus=16, num_gpus=0, k_fold=2, X=HPO_X, y=HPO_Y)
    assert executor.max_trials_in_parallel_with_mem == 2
    executor = _executor()
    by_the_user = _bag(tmp_path, child={"ag.num_cpus": 5}, bag={"ag.num_gpus": 0})
    executor.register_resources(by_the_user, num_cpus=16, num_gpus=0, k_fold=8, X=HPO_X, y=HPO_Y)
    assert executor.hyperparameter_tune_kwargs["resources_per_trial"]["num_cpus"] == 15
    assert executor.max_trials_in_parallel_with_mem is None


def test_the_memory_of_one_node_does_not_limit_the_trials_of_a_cluster(tmp_path, monkeypatch):
    """In distributed mode the CPUs are the ones of the cluster and the memory is the one of this node."""
    from autogluon.common.utils.distribute_utils import DistributedContext

    _memory_for_four_jobs(monkeypatch)
    model = _model_that_needs_ten_bytes(tmp_path)
    model.initialize(X=HPO_X, y=HPO_Y)
    executor = _executor()
    executor.register_resources(model, num_cpus=16, num_gpus=0, X=HPO_X, y=HPO_Y)
    assert executor.max_trials_in_parallel_with_mem == 4
    monkeypatch.setattr(DistributedContext, "is_distributed_mode", staticmethod(lambda: True))
    executor = _executor()
    executor.register_resources(model, num_cpus=16, num_gpus=0, X=HPO_X, y=HPO_Y)
    assert executor.max_trials_in_parallel_with_mem is None


def test_a_plan_without_a_memory_estimate_has_no_count_from_an_earlier_one(tmp_path, monkeypatch):
    _memory_for_four_jobs(monkeypatch)
    model = _model_that_needs_ten_bytes(tmp_path)
    model.initialize(X=HPO_X, y=HPO_Y)
    executor = _executor()
    executor.register_resources(model, num_cpus=16, num_gpus=0, X=HPO_X, y=HPO_Y)
    assert executor.max_trials_in_parallel_with_mem == 4
    executor.initialize({"scheduler": "FIFO", "searcher": "random", "num_trials": 20})  # a new plan
    model.estimate_memory_usage = lambda **kwargs: None
    executor.register_resources(model, num_cpus=16, num_gpus=0, X=HPO_X, y=HPO_Y)
    assert executor.max_trials_in_parallel_with_mem is None

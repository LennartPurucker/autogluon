"""A model class states its facts in one `ModelSpec`, and `get_ag_spec` reads them back for any class."""

from __future__ import annotations

from dataclasses import dataclass

import pytest

from autogluon.core.models import AbstractModel, ModelSpec

SPEC = ModelSpec(
    key="SPEC",
    name="SpecModel",
    priority=5,
    problem_types=["binary", "regression"],
    seed_param="seed",
    gpus=1,
    min_gpus=0.5,
    physical_cores_only=True,
    max_rows=1000,
    max_features=50,
    max_cells=20_000,
    max_classes=10,
    parallel_folds=False,
    seed_per_child=False,
    refit_folds=True,
    can_refit_full=True,
)


class _SpecModel(AbstractModel):
    ag_spec = SPEC


class _SeparateModel(AbstractModel):
    """The facts of `SPEC`, each stated in the place AutoGluon reads it from."""

    ag_key = "SPEC"
    ag_name = "SpecModel"
    ag_priority = 5
    seed_name = "seed"
    _supported_problem_types = ["binary", "regression"]
    default_num_gpus = 1
    minimum_num_gpus = 0.5
    default_resources_physical_cores_only = True
    _default_auxiliary_params_extra = {"max_rows": 1000, "max_features": 50, "max_cells": 20_000, "max_classes": 10}
    _default_ag_args_ensemble_extra = {
        "fold_fitting_strategy": "sequential_local",
        "vary_seed_across_folds": False,
        "refit_folds": True,
    }

    def _more_tags(self) -> dict:
        return {"can_refit_full": True}


def _read_by_autogluon(model_cls: type[AbstractModel]) -> dict:
    """Every place AutoGluon reads one of the facts from."""
    model = model_cls(path="", name="model")
    return {
        "class attributes": (
            model_cls.ag_key,
            model_cls.ag_name,
            model_cls.get_ag_priority(),
            model_cls.seed_name,
            model_cls.default_num_gpus,
            model_cls.minimum_num_gpus,
            model_cls.default_resources_physical_cores_only,
        ),
        "ag_args": model_cls._get_default_ag_args(),
        "ag_args_ensemble": model_cls._get_default_ag_args_ensemble(),
        "params_aux": model._get_params_aux(),
        "tags": model._get_tags(),
    }


def test_spec_is_read_like_separate_statements():
    assert _read_by_autogluon(_SpecModel) == _read_by_autogluon(_SeparateModel)
    assert _SpecModel.get_ag_spec() == SPEC
    assert _SeparateModel.get_ag_spec() == SPEC


def test_spec_defaults_are_those_of_abstract_model():
    class _DefaultModel(AbstractModel):
        ag_spec = ModelSpec()

    assert AbstractModel.get_ag_spec() == ModelSpec()
    assert _read_by_autogluon(_DefaultModel) == _read_by_autogluon(AbstractModel)


@pytest.mark.parametrize("base_cls", [_SpecModel, _SeparateModel])
def test_subclass_inherits_or_states_all_facts_anew(base_cls):
    class _Inherits(base_cls):
        pass

    class _CpuVariant(base_cls):
        ag_spec = base_cls.get_ag_spec().replace(key="CPU", gpus=0, min_gpus=0)

    class _Reset(base_cls):
        ag_spec = ModelSpec(key="RESET", seed_per_child=True)

    assert _Inherits.get_ag_spec() == SPEC
    assert _read_by_autogluon(_Inherits) == _read_by_autogluon(base_cls)

    assert _CpuVariant.get_ag_spec() == SPEC.replace(key="CPU", gpus=0, min_gpus=0)
    assert (_CpuVariant.default_num_gpus, _CpuVariant.minimum_num_gpus) == (0, 0)
    assert _CpuVariant(path="", name="model")._get_tags()["can_refit_full"] is True

    # A spec is the complete statement of its class: what it leaves out is the default, not the value of the base.
    assert _Reset.get_ag_spec() == ModelSpec(key="RESET", seed_per_child=True)
    read = _read_by_autogluon(_Reset)
    assert read["ag_args"] == {}
    assert read["ag_args_ensemble"] == {
        "fold_fitting_strategy": "auto",
        "vary_seed_across_folds": True,
        "refit_folds": False,
    }
    assert [read["params_aux"][limit] for limit in ("max_rows", "max_features", "max_cells", "max_classes")] == [
        None
    ] * 4
    assert read["tags"]["can_refit_full"] is False


def test_subclass_of_a_spec_may_state_a_fact_the_older_way():
    class _Older(_SpecModel):
        seed_name = "random_state"
        _default_auxiliary_params_extra = {"max_rows": 5}
        _default_ag_args_ensemble_extra = {"refit_folds": False}

        def _more_tags(self) -> dict:
            return {"can_refit_full": False}

    expected = SPEC.replace(seed_param="random_state", max_rows=5, refit_folds=False, can_refit_full=False)
    assert _Older.get_ag_spec() == expected
    assert _Older(path="", name="model")._get_tags()["can_refit_full"] is False


def test_fields_of_a_spec_subclass_are_carried_along():
    @dataclass(frozen=True, kw_only=True)
    class _ExtendedSpec(ModelSpec):
        physical_cores_only: bool = True
        warmup_modules: tuple[str, ...] = ()

    class _ExtendedModel(AbstractModel):
        ag_spec = _ExtendedSpec(key="EXT", warmup_modules=("torch",))

    class _Variant(_ExtendedModel):
        ag_priority = 3

    assert _ExtendedModel.default_resources_physical_cores_only is True
    assert _ExtendedModel.get_ag_spec() == _ExtendedModel.ag_spec
    assert _Variant.get_ag_spec() == _ExtendedSpec(key="EXT", priority=3, warmup_modules=("torch",))


class _FixedBagOptions(AbstractModel):
    @classmethod
    def _get_default_ag_args_ensemble(cls, **kwargs) -> dict:
        return {**super()._get_default_ag_args_ensemble(**kwargs), "refit_folds": False}


class _FixedProblemTypes(AbstractModel):
    @classmethod
    def supported_problem_types(cls) -> list[str]:
        return ["binary"]


@pytest.mark.parametrize(
    ["field", "base_cls", "body"],
    [
        ("seed_param", AbstractModel, {"seed_name": "random_state"}),
        ("problem_types", AbstractModel, {"_supported_problem_types": ["binary"]}),
        ("max_rows", AbstractModel, {"_default_auxiliary_params_extra": {"max_rows": 5}}),
        ("parallel_folds", AbstractModel, {"_default_ag_args_ensemble_extra": {"fold_fitting_strategy": "auto"}}),
        ("refit_folds", _FixedBagOptions, {}),
        ("problem_types", _FixedProblemTypes, {}),
        ("seed_per_child", _SeparateModel, {"ag_spec": ModelSpec(key="SPEC")}),
        ("ModelSpec", AbstractModel, {"ag_spec": SPEC.to_dict()}),
    ],
)
def test_second_statement_with_another_value_is_refused_at_definition(field, base_cls, body):
    with pytest.raises(TypeError, match=field):
        type("_Twice", (base_cls,), {"ag_spec": SPEC, **body})


def test_second_statement_through_an_instance_method_is_refused_when_read():
    class _TagTwice(AbstractModel):
        ag_spec = SPEC

        def _more_tags(self) -> dict:
            return {"valid_oof": True, "can_refit_full": False}

    class _LimitTwice(AbstractModel):
        ag_spec = SPEC

        def _get_default_auxiliary_params(self) -> dict:
            return {**super()._get_default_auxiliary_params(), "max_rows": 5}

    for model_cls, field in [(_TagTwice, "can_refit_full"), (_LimitTwice, "max_rows")]:
        with pytest.raises(TypeError, match=field):
            model_cls.get_ag_spec()
    with pytest.raises(TypeError, match="can_refit_full"):
        _TagTwice(path="", name="model")._get_tags()


def test_refit_folds_states_that_the_class_can_be_refitted():
    assert ModelSpec(refit_folds=True).can_refit_full
    assert ModelSpec().replace(refit_folds=True).can_refit_full
    assert not ModelSpec().can_refit_full
    assert not ModelSpec(can_refit_full=True).refit_folds

    class _Spec(AbstractModel):
        ag_spec = ModelSpec(key="ONCE", name="Once", refit_folds=True)

    class _Older(AbstractModel):
        """A class without a spec states the bag option alone."""

        _default_ag_args_ensemble_extra = {"refit_folds": True}

    class _OlderOnASpec(AbstractModel):
        ag_spec = ModelSpec(key="BASE", name="Base")

    class _OlderOnASpecRefits(_OlderOnASpec):
        _default_ag_args_ensemble_extra = {"refit_folds": True}

    for model_cls in (_Spec, _Older, _OlderOnASpecRefits):
        assert model_cls(path="", name="model")._get_tags()["can_refit_full"] is True
        spec = model_cls.get_ag_spec()
        assert (spec.refit_folds, spec.can_refit_full) == (True, True)
    assert not _OlderOnASpec(path="", name="model")._get_tags()["can_refit_full"]

    class _Contradicts(AbstractModel):
        ag_spec = ModelSpec(key="NO", name="No", refit_folds=True)

        def _more_tags(self) -> dict:
            return {"can_refit_full": False}

    with pytest.raises(TypeError, match="can_refit_full"):
        _Contradicts(path="", name="model")._get_tags()


def test_same_value_stated_twice_is_accepted():
    class _Twice(AbstractModel):
        ag_spec = SPEC
        seed_name = "seed"
        _default_auxiliary_params_extra = {"max_rows": 1000, "max_batch_size": 64}
        _default_ag_args_ensemble_extra = {"refit_folds": True, "use_child_oof": True}

        def _more_tags(self) -> dict:
            return {"valid_oof": True, "can_refit_full": True}

    assert _Twice.get_ag_spec() == SPEC
    read = _read_by_autogluon(_Twice)
    assert read["params_aux"]["max_batch_size"] == 64
    assert read["ag_args_ensemble"]["use_child_oof"] is True
    assert read["tags"]["valid_oof"] is True

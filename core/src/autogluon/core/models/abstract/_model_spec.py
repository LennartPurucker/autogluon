"""The facts a model class states about itself, as one typed object.

A model class states a number of fixed facts that AutoGluon reads before it fits anything: the key
and name it is registered under, the problem types it supports, the hyperparameter that takes its
random seed, its default resources, the size limits of its input, how its folds are fitted in a bag,
and whether it can be refit on all rows. Each fact has a place of its own on ``AbstractModel``: a
class attribute, an entry of ``_default_ag_args_ensemble_extra`` or
``_default_auxiliary_params_extra``, or the ``can_refit_full`` tag.

:class:`ModelSpec` holds the same facts in one object. A class that sets ``ag_spec`` has them
written to those places when the class is defined, so every reader keeps reading them where it does
today. ``AbstractModel.get_ag_spec()`` returns the facts of any class, whichever way it stated them.

A spec is fixed when the class is written. That sets it apart from the two other kinds of values a
model has: a hyperparameter belongs to one config, and a :class:`ClassSettings` knob is set by a
user for a whole process.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Any

from typing_extensions import Self


@dataclass(frozen=True, kw_only=True)
class ModelSpec:
    """What a model class states about itself. Every default is the default of ``AbstractModel``.

    Set it as the ``ag_spec`` class attribute::

        class MyModel(AbstractModel):
            ag_spec = ModelSpec(key="MY", name="MyModel", seed_param="random_state", can_refit_full=True)

    A spec is the complete statement of its class: a field that is left out takes its default, not
    the value of a base class. A subclass that changes one fact copies the facts of its base::

        class MyModelCPU(MyModel):
            ag_spec = MyModel.get_ag_spec().replace(key="MY_CPU", name="MyModelCPU", gpus=0)

    A subclass of this dataclass may add fields. AutoGluon reads the fields listed here and carries
    the others along, so ``get_ag_spec()`` returns them too.
    """

    key: str | None = None
    """The key the model is registered under and named by in ``hyperparameters`` (``ag_key``)."""
    name: str | None = None
    """The name fitted models of the class get by default (``ag_name``)."""
    priority: int = 0
    """The order models are fitted in, highest first (``ag_priority``). A priority per problem type
    stays in ``ag_priority_by_problem_type``."""
    problem_types: tuple[str, ...] | None = None
    """The problem types the model supports (``_supported_problem_types``). None leaves them
    unspecified, and the model is then never filtered by problem type."""
    seed_param: str | None = None
    """The hyperparameter that takes the model's random seed (``seed_name``), or None for a model
    without one."""

    gpus: int = 0
    """The number of CUDA GPUs a fit uses by default when they are available (``default_num_gpus``).
    0 fits on CPU by default."""
    min_gpus: float = 0
    """The smallest GPU share the model can fit with when a GPU is available (``minimum_num_gpus``).
    A fraction lets the model share a GPU with other jobs, and 0 means it also fits on CPU."""
    physical_cores_only: bool = False
    """Whether the default CPU count is the physical cores instead of the logical ones
    (``default_resources_physical_cores_only``)."""

    max_rows: int | None = None
    """The most rows a fit accepts (the auxiliary parameter of the same name). None is no limit."""
    max_features: int | None = None
    """The most features a fit accepts (the auxiliary parameter of the same name)."""
    max_cells: int | None = None
    """The most cells, rows times features, a fit accepts (the auxiliary parameter of the same name)."""
    max_classes: int | None = None
    """The most classes a fit accepts (the auxiliary parameter of the same name)."""

    parallel_folds: bool = True
    """Whether the fold models of a bag may be fitted in parallel. False fits them one after the
    other (``fold_fitting_strategy="sequential_local"`` in ``ag_args_ensemble``)."""
    seed_per_child: bool | None = None
    """Whether each fold model of a bag gets a seed of its own (``vary_seed_across_folds`` in
    ``ag_args_ensemble``). None states nothing, and a bag then keeps one seed across its folds."""
    refit_folds: bool = False
    """Whether a bag refits one model on all rows right after its folds and predicts with it
    (``refit_folds`` in ``ag_args_ensemble``). A class that states it has stated ``can_refit_full``
    too."""
    can_refit_full: bool = False
    """Whether the model can be fitted again on all rows without validation data (the
    ``can_refit_full`` tag). Without it, a refit copies a fitted model. True for every class with
    ``refit_folds``, which need not state it."""

    def __post_init__(self) -> None:
        if self.problem_types is not None and not isinstance(self.problem_types, tuple):
            object.__setattr__(self, "problem_types", tuple(self.problem_types))
        if self.refit_folds:
            # A bag that refits on all rows fits the model on them, so the one statement covers both.
            object.__setattr__(self, "can_refit_full", True)

    def replace(self, **changes: Any) -> Self:
        """A copy with ``changes`` applied; an unknown field raises ``TypeError``."""
        return dataclasses.replace(self, **changes)

    def to_dict(self) -> dict[str, Any]:
        return {f.name: getattr(self, f.name) for f in dataclasses.fields(self)}


_SEQUENTIAL = "sequential_local"

#: spec field -> the class attribute that states the same fact
_ATTRIBUTES: dict[str, str] = {
    "key": "ag_key",
    "name": "ag_name",
    "priority": "ag_priority",
    "seed_param": "seed_name",
    "gpus": "default_num_gpus",
    "min_gpus": "minimum_num_gpus",
    "physical_cores_only": "default_resources_physical_cores_only",
}
#: spec field -> the `ag_args_ensemble` option that states the same fact
_BAG_OPTIONS: dict[str, str] = {
    "parallel_folds": "fold_fitting_strategy",
    "seed_per_child": "vary_seed_across_folds",
    "refit_folds": "refit_folds",
}
#: spec fields that are auxiliary parameters of the same name
_LIMITS: tuple[str, ...] = ("max_rows", "max_features", "max_cells", "max_classes")

#: spec field -> the names a class can state the fact through without a spec. `get_ag_spec` uses it to
#: tell a subclass that states a fact again from a second statement that contradicts a spec.
_OTHER_STATEMENTS: dict[str, tuple[str, ...]] = {
    **{field: (attribute,) for field, attribute in _ATTRIBUTES.items()},
    "problem_types": ("_supported_problem_types", "supported_problem_types"),
    **{field: ("_default_ag_args_ensemble_extra", "_get_default_ag_args_ensemble") for field in _BAG_OPTIONS},
    **{field: ("_default_auxiliary_params_extra", "_get_default_auxiliary_params") for field in _LIMITS},
    "can_refit_full": ("_more_tags", "_default_ag_args_ensemble_extra", "_get_default_ag_args_ensemble"),
}


def spec_fields() -> list[str]:
    """The fields AutoGluon reads, without those a subclass of :class:`ModelSpec` adds."""
    return [f.name for f in dataclasses.fields(ModelSpec)]


def _bag_facts(ag_args_ensemble: dict) -> dict[str, Any]:
    return {
        "parallel_folds": ag_args_ensemble.get("fold_fitting_strategy", "auto") != _SEQUENTIAL,
        "seed_per_child": ag_args_ensemble.get("vary_seed_across_folds"),
        "refit_folds": ag_args_ensemble.get("refit_folds", False),
    }


def _bag_option_value(spec: ModelSpec, field: str) -> Any:
    if field == "parallel_folds":
        return "auto" if spec.parallel_folds else _SEQUENTIAL
    return getattr(spec, field)


def _stated_twice(cls: type, field: str, spec: ModelSpec, other: Any, where: str) -> TypeError:
    return TypeError(
        f"{cls.__name__} states `{field}` twice with different values: `ag_spec` says "
        f"{getattr(spec, field)!r} and {where} says {other!r}. State it once, in `ag_spec`."
    )


def apply_model_spec(cls: type, spec: ModelSpec) -> None:
    """Write the facts of ``spec`` to the places ``AbstractModel`` reads them from, on ``cls``.

    Called when a class that sets ``ag_spec`` is defined. Raises ``TypeError`` when the class body
    states one of the facts a second way with another value, or when a classmethod that the class
    inherits or overrides (``supported_problem_types``, ``_get_default_ag_args_ensemble``) resolves a
    fact to another value than the spec states.
    """
    if not isinstance(spec, ModelSpec):
        raise TypeError(f"`{cls.__name__}.ag_spec` must be a ModelSpec, got {type(spec).__name__}.")
    body = vars(cls)

    for field, attribute in _ATTRIBUTES.items():
        value = getattr(spec, field)
        if attribute in body and body[attribute] != value:
            raise _stated_twice(cls, field, spec, body[attribute], f"the class attribute `{attribute}`")
        setattr(cls, attribute, value)

    problem_types = None if spec.problem_types is None else list(spec.problem_types)
    if "_supported_problem_types" in body and body["_supported_problem_types"] != problem_types:
        other = body["_supported_problem_types"]
        raise _stated_twice(cls, "problem_types", spec, other, "the class attribute `_supported_problem_types`")
    cls._supported_problem_types = problem_types
    resolved = cls.supported_problem_types()
    if (None if resolved is None else list(resolved)) != problem_types:
        raise _stated_twice(cls, "problem_types", spec, resolved, "`supported_problem_types()`")

    # Limits. An entry is written only where the bases of the class resolve to another value, so a
    # class that leaves a limit out adds nothing to its auxiliary parameters.
    own = dict(body.get("_default_auxiliary_params_extra") or {})
    inherited: dict[str, Any] = {}
    for klass in reversed(cls.__mro__[1:]):
        inherited.update(vars(klass).get("_default_auxiliary_params_extra") or {})
    for field in _LIMITS:
        value = getattr(spec, field)
        if field in own and own[field] != value:
            raise _stated_twice(cls, field, spec, own[field], "`_default_auxiliary_params_extra`")
        if field not in own and inherited.get(field) != value:
            own[field] = value
    if own != (body.get("_default_auxiliary_params_extra") or {}):
        cls._default_auxiliary_params_extra = own

    # Bag options, written the same way.
    own = dict(body.get("_default_ag_args_ensemble_extra") or {})
    wanted = {field: getattr(spec, field) for field in _BAG_OPTIONS}
    stated = _bag_facts(own)
    for field, option in _BAG_OPTIONS.items():
        if option in own and stated[field] != wanted[field]:
            raise _stated_twice(cls, field, spec, own[option], f"`_default_ag_args_ensemble_extra[{option!r}]`")
    resolved = _bag_facts(cls._get_default_ag_args_ensemble())
    for field, option in _BAG_OPTIONS.items():
        if resolved[field] == wanted[field]:
            continue
        if wanted[field] is None:
            raise TypeError(
                f"{cls.__name__} leaves `seed_per_child` out of `ag_spec`, and a base class states "
                f"{resolved[field]!r}. A spec does not take the facts of a base class: state it in `ag_spec`."
            )
        own[option] = _bag_option_value(spec, field)
    if own != (body.get("_default_ag_args_ensemble_extra") or {}):
        cls._default_ag_args_ensemble_extra = own
    resolved = _bag_facts(cls._get_default_ag_args_ensemble())
    for field in _BAG_OPTIONS:
        if resolved[field] != wanted[field]:
            raise _stated_twice(cls, field, spec, resolved[field], "`_get_default_ag_args_ensemble()`")


def _stated_facts(cls: type) -> dict[str, Any]:
    """The facts of ``cls`` as AutoGluon reads them, from the places it reads them."""
    # A tag and an auxiliary parameter can be stated through an instance method (`_more_tags`, an
    # override of `_get_default_auxiliary_params`), so both are read from a model built with defaults.
    # Building one neither creates files nor imports the model's library.
    try:
        model = cls(path="", name=cls.__name__)
    except Exception as err:
        raise TypeError(
            f"`{cls.__name__}.get_ag_spec()` builds the model without arguments to read its tags and "
            f"auxiliary parameters, and that failed: {err}"
        ) from err
    aux = model._get_default_auxiliary_params()
    problem_types = cls.supported_problem_types()

    facts = {field: getattr(cls, attribute) for field, attribute in _ATTRIBUTES.items()}
    facts["problem_types"] = None if problem_types is None else tuple(problem_types)
    facts.update({field: aux.get(field) for field in _LIMITS})
    facts.update(_bag_facts(cls._get_default_ag_args_ensemble()))
    facts["can_refit_full"] = model._get_tags().get("can_refit_full", False)
    return facts


def resolve_model_spec(cls: type) -> ModelSpec:
    """The facts of ``cls`` as a :class:`ModelSpec`, whichever way the class states them.

    The statement of the most derived class decides, as it does for a class attribute: a subclass of
    a class with a spec may state a fact again the older way. What is refused is a second statement
    with another value that no such subclass made, which is an override of a method next to the spec.
    """
    owner = next((klass for klass in cls.__mro__ if vars(klass).get("ag_spec") is not None), None)
    facts = _stated_facts(cls)
    if owner is None:
        return ModelSpec(**facts)

    spec = vars(owner)["ag_spec"]
    subclasses = cls.__mro__[: cls.__mro__.index(owner)]
    for field, value in facts.items():
        if value == getattr(spec, field):
            continue
        if not any(name in vars(klass) for klass in subclasses for name in _OTHER_STATEMENTS[field]):
            where = " or ".join(f"`{name}`" for name in _OTHER_STATEMENTS[field])
            raise _stated_twice(owner, field, spec, value, f"an override of {where}")
    return dataclasses.replace(spec, **facts)

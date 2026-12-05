from __future__ import annotations

import importlib
import inspect
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ImportTarget:
    module: str
    qualname: str  # e.g. "MyCustomFE" or "Outer.Inner"


def parse_import_target(s: str) -> ImportTarget:
    # Accept "pkg.mod:Class" (preferred) and "pkg.mod.Class" (optional)
    if ":" in s:
        module, qualname = s.split(":", 1)
        return ImportTarget(module=module, qualname=qualname)
    # dotted fallback: split last token as qualname
    parts = s.split(".")
    if len(parts) < 2:
        raise ValueError(f"Invalid import target: {s!r}")
    return ImportTarget(module=".".join(parts[:-1]), qualname=parts[-1])


def import_by_target(target: ImportTarget) -> Any:
    mod = importlib.import_module(target.module)
    obj = mod
    for attr in target.qualname.split("."):
        obj = getattr(obj, attr)
    return obj


def is_generator_spec(value: Any) -> bool:
    """
    Whether a value in a nested list of feature generators names a single generator.

    A single generator is a pair of the generator and the keyword arguments of its constructor.
    The generator is a class, a key of the feature generator registry, or an import target such as `"pkg.mod:Class"`.
    The keyword arguments are a dict, or None for no arguments.
    The pair is written as a tuple or as a list:

        (MyFeatureGenerator, {"max_features": 100})
        [MyFeatureGenerator, {"max_features": 100}]
        ["GroupByFeatureGenerator", {"max_features": 100}]

    A tuple is always read as a single generator. Any other list is a list of such values, which can be nested.

    Parameters
    ----------
    value
        The value to check.

    Returns
    -------
    bool
        True if `value` names a single generator, False if it is a list of values or not a valid value.
    """
    if isinstance(value, tuple):
        return True
    return (
        isinstance(value, list)
        and len(value) == 2
        and isinstance(value[0], (str, type))
        and (value[1] is None or isinstance(value[1], dict))
    )


def resolve_fg_class(
    name: str,
    *,
    registry: dict[str, type] | None = None,
    base_class: type | None = None,  # e.g. FeatureGenerator
) -> type:
    # 1) registry
    if registry and name in registry:
        cls = registry[name]
    else:
        # 2) direct import target (optional convenience)
        if ":" in name or (name.count(".") >= 1 and name[0].isalpha()):
            target = parse_import_target(name)
            cls = import_by_target(target)
        else:
            raise KeyError(f"Unknown feature generator {name!r}. Known registry keys: {sorted(registry or {})}... ")

    if not inspect.isclass(cls):
        raise TypeError(f"Resolved {name!r} to non-class object: {cls!r}")
    if base_class is not None and not issubclass(cls, base_class):
        raise TypeError(f"{cls} is not a subclass of {base_class}")
    return cls

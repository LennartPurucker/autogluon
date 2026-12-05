"""The values `ag.model_specific_feature_generator_kwargs` accepts for `feature_generators`.

One generator is a pair of the generator (a class or a registered name) and the keyword arguments of its
constructor, written as a tuple or as a list. The list form is what a config has after a round trip through JSON or
YAML, so a class in a list has to be read like a class in a tuple and not as a list of two generators.
"""

import pandas as pd
import pytest

from autogluon.core.models import AbstractModel
from autogluon.features.generators import (
    AbstractFeatureGenerator,
    BulkFeatureGenerator,
    FillNaFeatureGenerator,
    IdentityFeatureGenerator,
)
from autogluon.features.registry.parse_custom_generator import is_generator_spec


class _ScaleFeatureGenerator(AbstractFeatureGenerator):
    """Multiplies every feature by a factor, to see the keyword arguments arrive."""

    def __init__(self, factor: float = 1.0, **kwargs):
        super().__init__(**kwargs)
        self.factor = factor

    def _fit_transform(self, X: pd.DataFrame, **kwargs):
        return self._transform(X), dict()

    def _transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return X * self.factor

    @staticmethod
    def get_default_infer_features_in_args() -> dict:
        return dict()


def _model(feature_generators) -> AbstractModel:
    model = AbstractModel(
        path="unused",
        name="model",
        problem_type="regression",
        hyperparameters={"ag.model_specific_feature_generator_kwargs": {"feature_generators": feature_generators}},
    )
    model.initialize()
    return model


@pytest.mark.parametrize(
    "spec, expected",
    [
        ((_ScaleFeatureGenerator, {}), True),
        ((_ScaleFeatureGenerator, None), True),
        ([_ScaleFeatureGenerator, {}], True),
        ([_ScaleFeatureGenerator, None], True),
        (["IdentityFeatureGenerator", {}], True),
        (("IdentityFeatureGenerator", {}), True),
        (["pkg.mod:Class", {"a": 1}], True),
        # lists of generators
        ([], False),
        ([[_ScaleFeatureGenerator, {}]], False),
        ([[_ScaleFeatureGenerator, {}], ["IdentityFeatureGenerator", {}]], False),
        ([(_ScaleFeatureGenerator, {}), (_ScaleFeatureGenerator, {})], False),
        (
            [["IdentityFeatureGenerator", {}], ["IdentityFeatureGenerator", {}], ["IdentityFeatureGenerator", {}]],
            False,
        ),
        # two classes or two names are not a generator and its keyword arguments
        ([_ScaleFeatureGenerator, _ScaleFeatureGenerator], False),
        (["IdentityFeatureGenerator", "IdentityFeatureGenerator"], False),
        # not a valid value at all
        (_ScaleFeatureGenerator, False),
        ("IdentityFeatureGenerator", False),
        ({}, False),
    ],
)
def test_is_generator_spec(spec, expected):
    assert is_generator_spec(spec) is expected


@pytest.mark.parametrize(
    "spec, expected_cls",
    [
        ((_ScaleFeatureGenerator, {"factor": 3.0}), _ScaleFeatureGenerator),
        ([_ScaleFeatureGenerator, {"factor": 3.0}], _ScaleFeatureGenerator),
        (("IdentityFeatureGenerator", {}), IdentityFeatureGenerator),
        (["IdentityFeatureGenerator", {}], IdentityFeatureGenerator),
        ([_ScaleFeatureGenerator, None], _ScaleFeatureGenerator),
    ],
    ids=["tuple_class", "list_class", "tuple_name", "list_name", "list_class_no_kwargs"],
)
@pytest.mark.parametrize("in_list", [True, False])
def test_single_generator_forms(spec, expected_cls, in_list):
    """A single generator is used as is, whether its pair is a tuple or a list, and inside a list or on its own."""
    preprocessor = _model([spec] if in_list else spec).get_preprocessor()
    assert type(preprocessor) is expected_cls
    if expected_cls is _ScaleFeatureGenerator:
        assert preprocessor.factor == (3.0 if spec[1] else 1.0)


def test_list_form_matches_tuple_form_on_data():
    X = pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": [4.0, 5.0, 6.0]})
    as_tuple = _model([(_ScaleFeatureGenerator, {"factor": 2.0})]).get_preprocessor().fit_transform(X)
    as_list = _model([[_ScaleFeatureGenerator, {"factor": 2.0}]]).get_preprocessor().fit_transform(X)
    pd.testing.assert_frame_equal(as_list, as_tuple)
    pd.testing.assert_frame_equal(as_list, X * 2.0)


def test_init_kwargs_are_not_shared_with_the_hyperparameters():
    """The generator gets a copy of the keyword arguments, so a fit cannot change the model's hyperparameters."""
    kwargs = {"factor": 2.0}
    model = _model([[_ScaleFeatureGenerator, kwargs]])
    model.get_preprocessor()
    assert kwargs == {"factor": 2.0}


@pytest.mark.parametrize(
    "feature_generators",
    [
        [[_ScaleFeatureGenerator, {"factor": 2.0}], [FillNaFeatureGenerator, {}]],
        [(_ScaleFeatureGenerator, {"factor": 2.0}), (FillNaFeatureGenerator, {})],
        [[_ScaleFeatureGenerator, {"factor": 2.0}], ["FillNaFeatureGenerator", {}]],
    ],
    ids=["lists", "tuples", "mixed"],
)
def test_two_generators_are_two_stages(feature_generators):
    """A list of two pairs stays a list of two generators: its first element is a pair and not a class or a name."""
    model = _model(feature_generators)
    built = model._recursive_init_preprocessors(feature_generators)
    assert [type(g) for g in built] == [_ScaleFeatureGenerator, FillNaFeatureGenerator]

    preprocessor = model.get_preprocessor()
    assert isinstance(preprocessor, BulkFeatureGenerator)
    stages = [[type(g) for g in stage] for stage in preprocessor.generators]
    assert [_ScaleFeatureGenerator] in stages
    assert [FillNaFeatureGenerator] in stages
    assert stages.index([_ScaleFeatureGenerator]) < stages.index([FillNaFeatureGenerator])


def test_nested_lists_with_classes():
    """One stage with two generators in list form, then a second stage."""
    feature_generators = [
        [
            [_ScaleFeatureGenerator, {"factor": 2.0, "name_prefix": "double_"}],
            [_ScaleFeatureGenerator, {"factor": 3.0, "name_prefix": "triple_"}],
        ],
        [[FillNaFeatureGenerator, {}]],
    ]
    model = _model(feature_generators)
    built = model._recursive_init_preprocessors(feature_generators)
    assert [[type(g) for g in stage] for stage in built] == [
        [_ScaleFeatureGenerator, _ScaleFeatureGenerator],
        [FillNaFeatureGenerator],
    ]
    assert [g.factor for g in built[0]] == [2.0, 3.0]


@pytest.mark.parametrize(
    "feature_generators",
    [
        [_ScaleFeatureGenerator, _ScaleFeatureGenerator],
        [[_ScaleFeatureGenerator, {}], _ScaleFeatureGenerator],
        [["IdentityFeatureGenerator", {}], "IdentityFeatureGenerator"],
    ],
    ids=["two_classes", "pair_and_class", "pair_and_name"],
)
def test_generator_without_kwargs_names_the_expected_form(feature_generators):
    with pytest.raises(ValueError, match=r"Invalid feature generator specification.*\[MyFeatureGenerator, \{\}\]"):
        _model(feature_generators).get_preprocessor()

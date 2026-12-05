from autogluon.features.generators import ArithmeticFeatureGenerator, OOFTargetEncodingFeatureGenerator
from autogluon.tabular.models.tabprep.prep_lgb_model import PrepLGBModel
from autogluon.tabular.models.tabprep.prep_mixin import _recursive_expand_prep_param
from autogluon.tabular.testing import FitHelper


def test_lightgbm():
    model_cls = PrepLGBModel
    model_hyperparameters = {
        "ag.prep_params": [
            [
                ["ArithmeticFeatureGenerator", {}],
                [
                    ["CategoricalInteractionFeatureGenerator", {"passthrough": True}],
                    ["OOFTargetEncodingFeatureGenerator", {}],
                ],
            ],
        ],
        "ag.prep_params.passthrough_types": {"invalid_raw_types": ["category", "object"]},
    }
    """Additionally tests that all metrics work"""
    FitHelper.verify_model(model_cls=model_cls, model_hyperparameters=model_hyperparameters, extra_metrics=True)


def test_prep_params_accept_a_class_in_list_form():
    """A generator class in a two-element list is one generator, like its registered name or a tuple."""
    prep_params = [
        [
            [ArithmeticFeatureGenerator, {}],
            [
                ["CategoricalInteractionFeatureGenerator", {"passthrough": True}],
                (OOFTargetEncodingFeatureGenerator, {}),
            ],
        ],
    ]
    assert _recursive_expand_prep_param(prep_params) == [
        [ArithmeticFeatureGenerator, {}],
        ["CategoricalInteractionFeatureGenerator", {"passthrough": True}],
        (OOFTargetEncodingFeatureGenerator, {}),
    ]

    model = PrepLGBModel(
        path="unused", name="model", problem_type="binary", hyperparameters={"ag.prep_params": prep_params}
    )
    model.initialize()
    built = model._recursive_init_preprocessors(prep_params)
    assert type(built[0][0]) is ArithmeticFeatureGenerator
    assert type(built[0][1][1]) is OOFTargetEncodingFeatureGenerator

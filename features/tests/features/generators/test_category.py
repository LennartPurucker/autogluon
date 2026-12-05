import numpy as np
import pandas as pd
import pytest

from autogluon.features.generators import CategoryFeatureGenerator


def test_category_feature_generator(generator_helper, data_helper):
    # Given
    input_data = data_helper.generate_multi_feature_standard()

    generator_1 = CategoryFeatureGenerator(minimum_cat_count=None)
    generator_2 = CategoryFeatureGenerator(minimum_cat_count=None, maximum_num_cat=2)
    generator_3 = CategoryFeatureGenerator(minimum_cat_count=3)
    generator_4 = CategoryFeatureGenerator(minimum_cat_count=None, cat_order="count")
    generator_5 = CategoryFeatureGenerator(minimum_cat_count=None, fillna="mode")
    generator_6 = CategoryFeatureGenerator(minimum_cat_count=None, fillna="rare")
    generator_7 = CategoryFeatureGenerator(minimum_cat_count=3, fillna="rare")
    generator_8 = CategoryFeatureGenerator(minimum_cat_count=4)
    generator_9 = CategoryFeatureGenerator(minimum_cat_count=4, fillna="rare")

    expected_feature_metadata_in_full = {
        ("object", ()): ["obj"],
        ("category", ()): ["cat"],
    }
    expected_feature_metadata_full = {("category", ()): ["obj", "cat"]}

    expected_cat_categories_lst = [
        [0, 1, 2, 3],
        [0, 1],
        [0],
        [0, 1, 2, 3],
        [0, 1, 2, 3],
        [0, 1, 2, 3, 4],
        [0, 1],
        [],
        [],
    ]

    expected_cat_values_lst = [
        [0, 1, 0, 3, 3, 3, 2, np.nan, np.nan],
        [0, np.nan, 0, 1, 1, 1, np.nan, np.nan, np.nan],
        [np.nan, np.nan, np.nan, 0, 0, 0, np.nan, np.nan, np.nan],
        [2, 0, 2, 3, 3, 3, 1, np.nan, np.nan],
        [0, 1, 0, 3, 3, 3, 2, 3, 3],
        [0, 1, 0, 3, 3, 3, 2, 4, 4],
        [1, 1, 1, 0, 0, 0, 1, 1, 1],
        [np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan],
        [np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan],
    ]

    expected_cat_codes_lst = [
        [0, 1, 0, 3, 3, 3, 2, -1, -1],
        [0, -1, 0, 1, 1, 1, -1, -1, -1],
        [-1, -1, -1, 0, 0, 0, -1, -1, -1],
        [2, 0, 2, 3, 3, 3, 1, -1, -1],
        [0, 1, 0, 3, 3, 3, 2, 3, 3],
        [0, 1, 0, 3, 3, 3, 2, 4, 4],
        [1, 1, 1, 0, 0, 0, 1, 1, 1],
        [-1, -1, -1, -1, -1, -1, -1, -1, -1],
        [-1, -1, -1, -1, -1, -1, -1, -1, -1],
    ]

    # When
    output_datas = []
    for generator in [
        generator_1,
        generator_2,
        generator_3,
        generator_4,
        generator_5,
        generator_6,
        generator_7,
        generator_8,
        generator_9,
    ]:
        output_data = generator_helper.fit_transform_assert(
            input_data=input_data,
            generator=generator,
            expected_feature_metadata_in_full=expected_feature_metadata_in_full,
            expected_feature_metadata_full=expected_feature_metadata_full,
        )
        output_datas.append(output_data)

    # Therefore
    for i in range(len(output_datas)):
        output_data = output_datas[i]
        for col in ["obj", "cat"]:
            assert output_data[col].dtype.name == "category"
            assert list(output_data[col].cat.categories) == expected_cat_categories_lst[i]
            assert list(output_data[col]) == expected_cat_values_lst[i]
            assert list(output_data[col].cat.codes) == expected_cat_codes_lst[i]


def test_category_feature_generator_no_op(generator_helper, data_helper):
    # Given
    input_data = data_helper.generate_multi_feature_standard()
    category_input_data = input_data[["obj", "cat"]].astype("category")

    generator = CategoryFeatureGenerator(minimum_cat_count=None, minimize_memory=False)

    expected_feature_metadata_in_full = {
        ("object", ()): ["obj"],
        ("category", ()): ["cat"],
    }
    expected_feature_metadata_full = {("category", ()): ["obj", "cat"]}

    output_data = generator_helper.fit_transform_assert(
        input_data=input_data,
        generator=generator,
        expected_feature_metadata_in_full=expected_feature_metadata_in_full,
        expected_feature_metadata_full=expected_feature_metadata_full,
    )
    assert category_input_data.equals(output_data)


def test_category_feature_generator_fillna_rare_integer_categories():
    """`fillna="rare"` must keep integer categories integral.

    A category index is normally backed by a numpy dtype, so its elements are numpy integers rather
    than Python ints. Detecting integer categories with `isinstance(c, int)` alone misses them and
    sends the column down the string branch, leaving it with mixed-type categories.
    """
    input_data = pd.DataFrame({"int": pd.Series([1, 1, 2, 2, 3, 3, np.nan, np.nan], dtype="Int64").astype("category")})

    generator = CategoryFeatureGenerator(minimum_cat_count=None, fillna="rare", minimize_memory=False)
    output_data = generator.fit_transform(input_data)

    categories = list(output_data["int"].cat.categories)
    assert categories == [1, 2, 3, 4], f"expected a new integer category, got {categories}"
    assert len({type(category) for category in categories}) == 1, (
        f"categories must share a single type, got {[type(c) for c in categories]}"
    )
    assert list(output_data["int"]) == [1, 1, 2, 2, 3, 3, 4, 4]


def test_category_feature_generator_fillna_rare_object_categories():
    """Non-integer categories fall back to a reserved `'_NaN_'` category."""
    input_data = pd.DataFrame({"obj": pd.Series(["a", "a", "b", "b", "c", "c", np.nan, np.nan]).astype("category")})

    generator = CategoryFeatureGenerator(minimum_cat_count=None, fillna="rare", minimize_memory=False)
    output_data = generator.fit_transform(input_data)

    assert list(output_data["obj"].cat.categories) == ["a", "b", "c", "_NaN_"]
    assert list(output_data["obj"]) == ["a", "a", "b", "b", "c", "c", "_NaN_", "_NaN_"]

    # Categories unseen at fit time are also grouped into the rare category.
    test_data = pd.DataFrame({"obj": pd.Series(["a", "unseen", np.nan]).astype("category")})
    assert list(generator.transform(test_data)["obj"]) == ["a", "_NaN_", "_NaN_"]


def test_category_feature_generator_invalid_fillna():
    with pytest.raises(ValueError, match="is not a valid value"):
        CategoryFeatureGenerator(fillna="not_a_method")


def test_category_feature_generator_mixed_type_categories():
    """Categories of mixed types are ranked without comparing their values, which raised a TypeError.

    A boolean column with missing values, as `pd.read_csv` returns for True/False/empty cells, has such categories once
    `FillNaFeatureGenerator` fills the missing values with "".
    """
    values = [True, False, "", True, False, "", True, ""]
    input_data = pd.DataFrame({"flag": pd.Series(values, dtype=object)})

    output_data = CategoryFeatureGenerator(minimize_memory=False).fit_transform(input_data)

    assert list(output_data["flag"].astype(object)) == values


def test_category_feature_generator_count_ties_keep_category_order():
    """Categories with the same count are ranked in the order of their categories, not of their values."""
    categories = ["d", "c", "b", "a"]
    input_data = pd.DataFrame({"cat": pd.Categorical(["b", "a", "b", "a", "c", "c", "d"], categories=categories)})

    generator = CategoryFeatureGenerator(minimum_cat_count=None, maximum_num_cat=2, minimize_memory=False)
    output_data = generator.fit_transform(input_data)

    # c, b and a all occur twice: the last two in category order are kept
    assert list(output_data["cat"].cat.categories) == ["b", "a"]


LEVELS = ["low", "mid", "high", "top"]


def _ordered_frame() -> pd.DataFrame:
    """An ordered feature where "mid" occurs once and "top" never, next to the same values without an order."""
    values = ["low", "low", "low", "mid", "high", "high", "high", None]
    return pd.DataFrame(
        {
            "ordinal": pd.Categorical(values, categories=LEVELS, ordered=True),
            "nominal": pd.Categorical(values, categories=LEVELS),
        }
    )


def test_category_feature_generator_ordered_keeps_order_and_all_categories():
    X = _ordered_frame()
    generator = CategoryFeatureGenerator()  # minimum_cat_count=2
    X_out = generator.fit_transform(X)

    # every category of the order is kept, so the integer values are the positions in the order
    assert X_out["ordinal"].cat.ordered
    assert list(X_out["ordinal"].cat.categories) == [0, 1, 2, 3]
    assert X_out["ordinal"].cat.codes.tolist() == [0, 0, 0, 1, 2, 2, 2, -1]
    assert list(generator.category_map["ordinal"]) == LEVELS

    # the unordered feature loses the category that occurs once and the one that never occurs
    assert not X_out["nominal"].cat.ordered
    assert list(generator.category_map["nominal"]) == ["low", "high"]
    assert X_out["nominal"].cat.codes.tolist() == [0, 0, 0, -1, 1, 1, 1, -1]

    # new data: a category that was rare or absent in the training data keeps its place, an unknown value is missing
    X_new = pd.DataFrame(
        {
            "ordinal": pd.Categorical(["top", "mid", "low", "other"], categories=[*LEVELS, "other"], ordered=True),
            "nominal": pd.Categorical(["top", "mid", "low", "other"], categories=[*LEVELS, "other"]),
        }
    )
    X_new_out = generator.transform(X_new)
    assert X_new_out["ordinal"].cat.codes.tolist() == [3, 1, 0, -1]
    assert X_new_out["nominal"].cat.codes.tolist() == [-1, -1, 0, -1]
    # fit and transform give the same dtype
    assert X_new_out["ordinal"].dtype == X_out["ordinal"].dtype
    assert X_new_out["nominal"].dtype == X_out["nominal"].dtype
    assert generator.transform(X)["ordinal"].dtype == X_out["ordinal"].dtype
    assert (X_new_out["ordinal"] > 0).tolist() == [True, True, False, False]


@pytest.mark.parametrize(
    "kwargs",
    [dict(cat_order="count"), dict(cat_order="alphanumeric"), dict(maximum_num_cat=1), dict(minimum_cat_count=3)],
    ids=["count_order", "alphanumeric_order", "maximum_num_cat", "minimum_cat_count"],
)
def test_category_feature_generator_ordered_ignores_order_and_count_rules(kwargs):
    generator = CategoryFeatureGenerator(**kwargs)
    X_out = generator.fit_transform(_ordered_frame())
    assert X_out["ordinal"].cat.ordered
    assert list(generator.category_map["ordinal"]) == LEVELS
    assert X_out["ordinal"].cat.codes.tolist() == [0, 0, 0, 1, 2, 2, 2, -1]


def test_category_feature_generator_ordered_without_memory_minimization_keeps_labels():
    generator = CategoryFeatureGenerator(minimize_memory=False)
    X_out = generator.fit_transform(_ordered_frame())
    assert X_out["ordinal"].dtype == pd.CategoricalDtype(LEVELS, ordered=True)
    assert generator.transform(_ordered_frame())["ordinal"].dtype == pd.CategoricalDtype(LEVELS, ordered=True)


def test_category_feature_generator_keep_ordered_false_treats_ordered_as_unordered():
    X = _ordered_frame()
    generator = CategoryFeatureGenerator(keep_ordered=False)
    X_out = generator.fit_transform(X)
    assert not X_out["ordinal"].cat.ordered
    assert list(generator.category_map["ordinal"]) == ["low", "high"]
    assert X_out["ordinal"].cat.codes.tolist() == X_out["nominal"].cat.codes.tolist()
    X_again = generator.transform(X)
    assert not X_again["ordinal"].cat.ordered
    assert X_again["ordinal"].dtype == X_out["ordinal"].dtype


def test_category_feature_generator_ordered_fillna():
    """`fillna` chooses among the categories that satisfy the count rules, also for an ordered feature."""
    X = _ordered_frame()

    mode = CategoryFeatureGenerator(fillna="mode", minimize_memory=False)
    X_out = mode.fit_transform(X)
    # "low" and "high" both occur three times; the most frequent category is the last of the tie in category order
    assert X_out["ordinal"].tolist()[-1] == "high"
    assert X_out["ordinal"].cat.ordered

    # one missing value is below `minimum_cat_count`, so it joins the rarest category that satisfies the count:
    # "low", and not "top", which never occurs, or "mid", which occurs once
    rare = CategoryFeatureGenerator(fillna="rare", minimize_memory=False)
    X_out = rare.fit_transform(X)
    assert X_out["ordinal"].tolist()[-1] == "low"
    assert list(X_out["ordinal"].cat.categories) == LEVELS


def test_category_feature_generator_ordered_fillna_rare_integer_category_is_new():
    """The dedicated category for missing values is above every category of the order, kept or rare."""
    values = [1, 1, 2, 2, 3, 3, 4, 4, 5, None, None]
    X = pd.DataFrame({"ordinal": pd.Categorical(values, categories=[1, 2, 3, 4, 5], ordered=True)})
    generator = CategoryFeatureGenerator(fillna="rare", minimize_memory=False)
    X_out = generator.fit_transform(X)
    # 5 occurs once: it stays a category of the order, so the new category is 6 and not 5
    assert list(X_out["ordinal"].cat.categories) == [1, 2, 3, 4, 5, 6]
    assert X_out["ordinal"].tolist() == [1, 1, 2, 2, 3, 3, 4, 4, 5, 6, 6]
    assert X_out["ordinal"].cat.ordered


def test_category_feature_generator_ordered_survives_pickle_and_feature_removal():
    import pickle

    X = _ordered_frame()
    generator = CategoryFeatureGenerator()
    X_out = generator.fit_transform(X)

    loaded = pickle.loads(pickle.dumps(generator))
    assert loaded.transform(X)["ordinal"].dtype == X_out["ordinal"].dtype

    # a generator pickled without `_ordered_features` takes the flag from the data it transforms, as it did then
    old = pickle.loads(pickle.dumps(generator))
    del old._ordered_features
    assert old.transform(X)["ordinal"].cat.ordered
    assert not old.transform(X.assign(ordinal=X["ordinal"].cat.as_unordered()))["ordinal"].cat.ordered
    # the flag was decided during fit otherwise
    assert loaded.transform(X.assign(ordinal=X["ordinal"].cat.as_unordered()))["ordinal"].cat.ordered

    loaded._remove_features_in(["ordinal"])
    assert loaded._ordered_features == set()


def test_category_feature_generator_ordered_through_the_default_pipeline():
    from autogluon.features.generators import AutoMLPipelineFeatureGenerator

    rng = np.random.default_rng(0)
    n = 60
    X = pd.DataFrame(
        {
            "ordinal": pd.Categorical(rng.choice(LEVELS[:3], size=n), categories=LEVELS, ordered=True),
            "nominal": pd.Categorical(rng.choice(["a", "b", "c"], size=n)),
            "number": rng.normal(size=n),
        }
    )
    generator = AutoMLPipelineFeatureGenerator()
    X_out = generator.fit_transform(X)
    assert X_out["ordinal"].cat.ordered
    assert len(X_out["ordinal"].cat.categories) == 4
    assert not X_out["nominal"].cat.ordered

    X_new = X.head(5).copy()
    X_new["ordinal"] = pd.Categorical(["top", "low", "mid", "high", "top"], categories=LEVELS, ordered=True)
    X_new_out = generator.transform(X_new)
    assert X_new_out["ordinal"].dtype == X_out["ordinal"].dtype
    assert X_new_out["ordinal"].cat.codes.tolist() == [3, 0, 1, 2, 3]

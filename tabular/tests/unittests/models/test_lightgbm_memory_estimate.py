"""The memory estimate of LightGBM counts what a fit holds for its data. While LightGBM builds its dataset from a
frame: the codes of the category columns in pandas, the dense array, the binned data, the sample the bins are
found from, and the copies of the frame. While it trains: the binned data, the copies, and what it holds per row."""

from __future__ import annotations

import gc
import time
import types
import weakref

import numpy as np
import pandas as pd
import pytest

from autogluon.common.utils.pandas_utils import get_approximate_df_mem_usage
from autogluon.tabular.models.lgb import lgb_model
from autogluon.tabular.models.lgb.lgb_model import LGBModel, columns_stored_sparse, dataset_construction_bytes

ROWS = 200
PER_VALUE = lgb_model._BIN_SAMPLE_BYTES_PER_VALUE
ROW, ROW_PER_TREE = lgb_model._ROW_BYTES, lgb_model._ROW_BYTES_PER_TREE_PYTHON_METRIC
ROW_PER_TREE_OF_LIGHTGBM = lgb_model._ROW_BYTES_PER_TREE
ROW_PER_TREE_IN_PYTHON = lgb_model._ROW_BYTES_PER_TREE_PYTHON_METRIC_ROW
GENERATOR_FRAMES = lgb_model._GENERATOR_FRAMES
LEVEL = lgb_model._CATEGORY_LEVEL_BYTES
SPARSE_VALUE = lgb_model._SPARSE_BIN_BYTES_PER_VALUE
RENEWAL, RENEWAL_PER_THREAD = lgb_model._ROW_BYTES_LEAF_RENEWAL, lgb_model._LEAF_RENEWAL_BYTES_PER_THREAD_AND_ROW
PYTHON_OBJECTIVE = lgb_model._ROW_BYTES_PER_TREE_PYTHON_OBJECTIVE
PREDICTED = lgb_model._ROW_BYTES_PER_LEVEL_PREDICTED


def _model(leaves: int = 31, rounds: int = 10_000, trees: int = 1) -> int:
    """The booster of a fit as the estimate counts it: 100 bytes per leaf a tree may have, for at most 5,000
    rounds."""
    return min(rounds, 5_000) * trees * leaves * 100


def _kept(leaves: int = 31, rounds: int = 10_000) -> int:
    """A further level of a fit for quantiles, of trees that have `leaves` leaves."""
    return _model(leaves, rounds)


# the booster of a fit of the default rounds and 31 leaves a tree, and a further level of a fit for quantiles
BOOSTER = _model()
KEPT = _kept()


def dense_bytes(X: pd.DataFrame) -> int:
    return dataset_construction_bytes(X)["dense"]


def bin_sample_bytes(X: pd.DataFrame, **kwargs) -> int:
    return dataset_construction_bytes(X, **kwargs)["sample"]


def _construction(X: pd.DataFrame) -> int:
    """What a fit holds for the data while LightGBM builds its dataset: the peak of that, two copies of the frame
    and the rows."""
    held = dataset_construction_bytes(X)
    return held["peak"] + held["levels"] + 2 * get_approximate_df_mem_usage(X).sum() + len(X) * ROW


def dataset_construction_peak_bytes(X: pd.DataFrame, **kwargs) -> int:
    return dataset_construction_bytes(X, **kwargs)["peak"]


def _frame(**columns: object) -> pd.DataFrame:
    return pd.DataFrame({name: pd.Series(values) for name, values in columns.items()})


def _narrow(dtype: str, n: int = 30) -> dict:
    rng = np.random.default_rng(0)
    return {f"g{i}": rng.integers(0, 3, size=ROWS).astype(dtype) for i in range(n)}


def _bins(X: pd.DataFrame, bytes_per_bin: int = 1) -> int:
    """A bin per cell, or 24 bytes per cell with another value in a column that one value fills."""
    per_row = 0.0
    for name in X:
        share = X[name].value_counts(normalize=True, dropna=False).iloc[0]
        per_row += max(bytes_per_bin, SPARSE_VALUE * (1 - share) if share >= 0.65 else 0)
    return round(len(X) * per_row)


def _first_row_missing(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    frame.iloc[0, :] = pd.NA
    return frame


def _category(missing: bool, levels: int = 5) -> pd.Categorical:
    values = np.random.default_rng(1).integers(0, levels, size=ROWS).astype(object)
    values[:levels] = np.arange(levels)
    if missing:
        values[-1] = None
    return pd.Categorical(values)


FRAMES = {
    "uint8": (_frame(**_narrow("uint8")), 4),
    "bool": (_frame(**_narrow("bool")), 4),
    "uint16": (_frame(**_narrow("uint16")), 4),
    "float32": (_frame(**_narrow("float32")), 4),
    "int32": (_frame(**_narrow("int32")), 8),
    "int64": (_frame(**_narrow("int64")), 8),
    "uint8 and one float64": (_frame(**_narrow("uint8"), f=np.linspace(0, 1, ROWS)), 8),
    "uint8 and a category": (_frame(**_narrow("uint8"), c=_category(missing=False)), 4),
    "uint8 and a category with a missing value": (_frame(**_narrow("uint8"), c=_category(missing=True)), 8),
    "uint8 and two categories": (
        _frame(**_narrow("uint8"), c=_category(missing=False), d=_category(missing=False)),
        4,
    ),
    "uint8 and a category with int16 codes": (_frame(**_narrow("uint8"), c=_category(missing=False, levels=150)), 4),
    "nullable Int8": (_frame(**_narrow("int8")).astype("Int8"), 4),
    "nullable Int8 with a missing value": (_first_row_missing(_frame(**_narrow("int8")).astype("Int8")), 4),
    "nullable Int64": (_frame(**_narrow("int64")).astype("Int64"), 8),
    "nullable boolean": (_frame(**_narrow("bool")).astype("boolean"), 4),
    "sparse uint8": (_frame(**_narrow("uint8")).astype(pd.SparseDtype("uint8", 0)), 4),
    "sparse float64": (_frame(**_narrow("float64")).astype(pd.SparseDtype("float64", 0.0)), 8),
}


def test_a_category_with_many_levels_has_wider_codes():
    """int32 codes make the array float64: a category with more than 32,767 levels."""
    levels = 40_000
    X = pd.DataFrame({"g": np.zeros(levels, dtype="uint8"), "c": pd.Categorical(np.arange(levels))})
    assert X["c"].cat.codes.dtype == np.int32
    assert dense_bytes(X) == levels * 2 * 8


@pytest.mark.parametrize("name", FRAMES)
def test_the_dense_array_and_the_bins_follow_the_dtype_of_the_array(name):
    X, itemsize = FRAMES[name]
    held = dataset_construction_bytes(X)
    assert held["dense"] == X.shape[0] * X.shape[1] * itemsize
    # a bin per cell; the bool columns are True in two of three rows, which counts as stored sparse
    assert held["bins"] == _bins(X)
    assert (held["bins"] == X.shape[0] * X.shape[1]) is ("bool" not in name)


@pytest.mark.parametrize(("max_bin", "bytes_per_bin"), [(63, 1), (255, 1), (256, 2), (65_535, 2), (65_536, 4)])
def test_the_bins_are_wider_with_more_of_them(max_bin, bytes_per_bin):
    X, _ = FRAMES["uint8"]
    assert dataset_construction_bytes(X, max_bin=max_bin)["bins"] == X.shape[0] * X.shape[1] * bytes_per_bin
    static = LGBModel._estimate_memory_usage_static(X=_ones(), hyperparameters={"max_bin": max_bin})
    assert static - LGBModel._estimate_memory_usage_static(X=_ones()) == _ones().size * (bytes_per_bin - 1)


def test_a_column_wider_than_float64_counts_as_float64():
    X = pd.DataFrame({"g": np.ones(ROWS, dtype="uint8"), "w": np.ones(ROWS, dtype=np.longdouble)})
    assert X["w"].dtype.itemsize > 8
    assert dense_bytes(X) == ROWS * 2 * 8
    assert dataset_construction_bytes(X)["frame"] == ROWS * (1 + 8)
    assert dataset_construction_bytes(X, rows=ROWS)["frame"] == ROWS * (1 + 8)
    assert lgb_model.frame_bytes_per_row(X.dtypes) == 1 + 8


def test_the_codes_of_a_category_are_as_wide_as_pandas_makes_them():
    for levels, itemsize in [(0, 1), (126, 1), (127, 2), (32_766, 2), (32_767, 4), (2**31 - 2, 4), (2**31 - 1, 8)]:
        assert lgb_model._codes_itemsize(levels) == itemsize, levels
    for levels in [1, 126, 127, 128, 32_766, 32_767, 32_768]:
        codes = pd.Categorical.from_codes(np.zeros(2, dtype="int64"), categories=np.arange(levels)).codes
        assert codes.itemsize == lgb_model._codes_itemsize(levels), levels


def test_the_bytes_of_a_row_of_a_frame_are_those_of_the_columns_lightgbm_takes():
    frame = pd.DataFrame(
        {
            "bool": np.ones(2, dtype=bool),
            "int16": np.ones(2, dtype="int16"),
            "float64": np.ones(2),
            "few": pd.Categorical(["a", "b"]),
            "many": pd.Categorical.from_codes([0, 1], categories=np.arange(200)),
            "text": pd.Series(["a", "b"], dtype=object),
            "time": pd.date_range("2020-01-01", periods=2),
        }
    )
    assert lgb_model.frame_bytes_per_row(frame.dtypes) == 1 + 2 + 8 + 1 + 2
    assert lgb_model.frame_bytes_per_row(pd.Series({"c": pd.CategoricalDtype()})) == 1  # no categories yet
    assert lgb_model.frame_bytes_per_row(frame.iloc[:, :0].dtypes) == 0


@pytest.mark.parametrize(
    "column",
    [
        pd.Series(["a", "b"] * (ROWS // 2), dtype=object),
        pd.Series(pd.date_range("2020-01-01", periods=ROWS)),
        pd.Series(pd.to_timedelta(np.arange(ROWS), unit="s")),
        pd.Series(["a", "b"] * (ROWS // 2), dtype="string"),
    ],
    ids=["object", "datetime", "timedelta", "string"],
)
def test_a_column_the_model_does_not_take_is_left_out(column):
    """The model takes numeric, bool and category columns, so no other one reaches LightGBM: next to 30 uint8
    columns it neither makes the array float64 nor adds cells."""
    X, _ = FRAMES["uint8"]
    assert dataset_construction_bytes(X.assign(other=column)) == dataset_construction_bytes(X)
    assert dataset_construction_bytes(X.assign(other=column)[["other"]]) == dict.fromkeys(
        ["dense", "bins", "sample", "pandas", "pandas_held", "frame", "levels", "raw", "peak"], 0
    )


def test_a_column_of_unsigned_64_bit_integers_makes_the_array_float64_and_a_complex_one_is_left_out():
    X, _ = FRAMES["uint8"]
    assert dense_bytes(X.assign(u=np.ones(ROWS, dtype="uint64"))) == ROWS * 31 * 8
    assert dataset_construction_bytes(X.assign(z=np.ones(ROWS, dtype="complex128"))) == dataset_construction_bytes(X)


@pytest.mark.parametrize("name", FRAMES)
def test_the_dtype_is_the_one_lightgbm_converts_to(name, monkeypatch):
    lightgbm = pytest.importorskip("lightgbm")
    X, itemsize = FRAMES[name]
    seen = []
    convert = getattr(lightgbm.basic, "_pandas_to_numpy", None)

    def recording(data, target_dtype):
        seen.append(np.dtype(target_dtype))
        return convert(data, target_dtype=target_dtype)

    assert convert is not None, "LightGBM converts a frame in another function: check the dtype rule against it"
    monkeypatch.setattr(lightgbm.basic, "_pandas_to_numpy", recording)
    y = np.arange(ROWS) % 2
    lightgbm.Dataset(X, label=y).construct()
    assert [dtype.itemsize for dtype in seen] == [itemsize]


def test_a_frame_of_narrow_columns_is_estimated_by_its_dense_array():
    X, _ = FRAMES["uint8 and one float64"]
    data = get_approximate_df_mem_usage(X).sum()
    estimate = LGBModel._estimate_memory_usage_static(X=X)
    without = LGBModel._estimate_memory_usage_common(num_features=X.shape[1], data_mem_usage=data)
    held = _construction(X)
    assert held == X.shape[0] * X.shape[1] * 9 + bin_sample_bytes(X) + 2 * data + ROWS * ROW
    assert held > data * 5.25
    assert estimate - without == pytest.approx(held - data * 5.25, abs=2)


def test_a_frame_of_float64_columns_keeps_its_estimate_or_nearly():
    """Five times the frame, the estimate without the terms of the frame, covers float64 columns of which a
    third is zero. Where no value is zero the sample of the bins adds a little."""
    X = _frame(**_narrow("float64"))
    data = get_approximate_df_mem_usage(X).sum()
    without = LGBModel._estimate_memory_usage_common(num_features=X.shape[1], data_mem_usage=data)
    assert LGBModel._estimate_memory_usage_static(X=X) == without
    assert without < LGBModel._estimate_memory_usage_static(X=X + 1) < 1.1 * without


def test_the_estimate_without_a_frame_is_unchanged_where_the_cells_hold_more_than_the_rows():
    lite = LGBModel._estimate_memory_usage_static_lite(num_samples=1000, num_features=50)
    assert lite == LGBModel._estimate_memory_usage_common(num_features=50, data_mem_usage=1000 * 50 * 4)


@pytest.mark.parametrize(("num_classes", "trees"), [(None, 1), (2, 1), (3, 3), (30, 30)])
def test_many_rows_of_few_columns_are_estimated_by_their_rows(num_classes, trees):
    """A fit holds 96 bytes per row and up to 44 more per row and tree of an iteration, whatever the columns
    (44 is the case of a metric that is computed in Python, which a call without the metric counts with).
    Measured on 5 million rows of 2 uint8 columns and 30 classes: 2.7 GB, where the cells are 10 MB."""
    assert (ROW, ROW_PER_TREE, ROW_PER_TREE_OF_LIGHTGBM) == (96, 44, 24)
    rows = 100_000
    X = pd.DataFrame(np.ones((rows, 2), dtype="uint8"), columns=["a", "b"])
    data = get_approximate_df_mem_usage(X).sum()
    without = LGBModel._estimate_memory_usage_common(num_features=2, data_mem_usage=data, num_classes=num_classes)
    crude = data * 5 + data / 4 * (num_classes or 1)
    training = 2 * data + rows * 2 + rows * (ROW + ROW_PER_TREE * trees)
    construction = _construction(X)
    assert LGBModel._estimate_memory_usage_static(X=X, num_classes=num_classes) - without == pytest.approx(
        max(training, construction) - crude, abs=2
    )
    # the same without the frame, where the cells count as float32, the frame is copied once more by the feature
    # generator of the model, and only the training side is known
    lite_data = rows * 2 * 4
    lite_without = LGBModel._estimate_memory_usage_common(
        num_features=2, data_mem_usage=lite_data, num_classes=num_classes
    )
    lite = LGBModel._estimate_memory_usage_static_lite(num_samples=rows, num_features=2, num_classes=num_classes)
    lite_crude = lite_data * 5 + lite_data / 4 * (num_classes or 1)
    assert lite - lite_without == pytest.approx(
        3 * lite_data + rows * 2 + rows * (ROW + ROW_PER_TREE * trees) - lite_crude, abs=2
    )
    assert (training > construction) == (trees > 1), "with more classes the rows hold the most while it trains"


def _wide(rows: int, share_not_zero: float, columns: int = 40) -> pd.DataFrame:
    rng = np.random.default_rng(2)
    values = (rng.random((rows, columns)) < share_not_zero) * rng.integers(1, 6, size=(rows, columns))
    return pd.DataFrame(values.astype("uint8"), columns=[f"g{i}" for i in range(columns)])


def _ones(rows: int = ROWS, columns: int = 30) -> pd.DataFrame:
    return pd.DataFrame(np.ones((rows, columns), dtype="uint8"), columns=[f"g{i}" for i in range(columns)])


def test_the_bin_sample_counts_every_value_that_is_not_zero():
    X = _wide(rows=2_000, share_not_zero=1.0)
    assert PER_VALUE == 18
    assert bin_sample_bytes(X) == 2_000 * 40 * PER_VALUE
    assert bin_sample_bytes(_wide(rows=2_000, share_not_zero=0.0)) == 0
    assert bin_sample_bytes(X.iloc[:0]) == 0 and bin_sample_bytes(X.iloc[:, :0]) == 0
    assert bin_sample_bytes(X.astype(bool)) == 2_000 * 40 * PER_VALUE, "True is not zero"
    assert bin_sample_bytes(_wide(rows=2_000, share_not_zero=0.0).astype(bool)) == 0
    assert bin_sample_bytes(-X.astype("int8")) == 2_000 * 40 * PER_VALUE, "a negative value is not zero"


def test_a_frame_has_one_estimate():
    """The rows that are read for the share of values that are not zero are the same in every call."""
    X = _wide(rows=20_000, share_not_zero=0.3)
    assert len({bin_sample_bytes(X) for _ in range(3)}) == 1
    assert len({LGBModel._estimate_memory_usage_static(X=X) for _ in range(3)}) == 1


@pytest.mark.parametrize("share", [0.02, 0.3, 0.7])
def test_the_bin_sample_follows_the_share_of_values_that_are_not_zero(share):
    X = _wide(rows=20_000, share_not_zero=share)
    exact = np.count_nonzero(X.to_numpy()) * PER_VALUE
    assert bin_sample_bytes(X) == pytest.approx(exact, rel=0.1)


@pytest.mark.parametrize(
    "rows_not_zero", ["every hundredth", "all but every hundredth", "the first tenth", "the last tenth"]
)
def test_the_rows_that_are_read_for_the_share_do_not_follow_a_pattern_of_the_data(rows_not_zero):
    """100,000 rows are read at 1,000 of them. Read at a fixed step, those are rows 0, 100, 200 and so on, which
    are all zero or all not zero in data with that period; read from the top, they are the first rows."""
    rows = 100_000
    not_zero = np.zeros(rows, dtype=bool)
    if "hundredth" in rows_not_zero:
        not_zero[::100] = True
        not_zero = ~not_zero if rows_not_zero.startswith("all but") else not_zero
    else:
        not_zero[: rows // 10] = True
        not_zero = not_zero[::-1] if rows_not_zero.startswith("the last") else not_zero
    X = pd.DataFrame({f"g{i}": not_zero.astype("uint8") for i in range(4)})
    exact = int(not_zero.sum()) * 4 * PER_VALUE
    assert bin_sample_bytes(X) == pytest.approx(exact, rel=0.5, abs=0.005 * rows * 4 * PER_VALUE)
    assert bin_sample_bytes(X) > 0


def test_the_bin_sample_stops_at_the_rows_lightgbm_reads():
    X = _wide(rows=250_000, share_not_zero=1.0, columns=40)
    assert bin_sample_bytes(X) == 200_000 * 40 * PER_VALUE
    assert bin_sample_bytes(X, bin_sample_rows=50_000) == 50_000 * 40 * PER_VALUE
    params = {"bin_construct_sample_cnt": 50_000}
    static = LGBModel._estimate_memory_usage_static(X=X, hyperparameters=params)
    assert LGBModel._estimate_memory_usage_static(X=X) - static == 150_000 * 40 * PER_VALUE


def test_the_parameters_of_lightgbm_are_read_with_their_alias_and_none_as_the_default():
    X = _ones()
    no_histogram = {"histogram_pool_size": 0}  # `max_bins` is also read for the histograms
    default = LGBModel._estimate_memory_usage_static(X=X, hyperparameters=no_histogram)
    for name in ["max_bin", "max_bins"]:
        wide = LGBModel._estimate_memory_usage_static(X=X, hyperparameters={name: 1023, **no_histogram})
        assert wide - default == X.size
    both = {"max_bin": 255, "max_bins": 1023, **no_histogram}
    assert LGBModel._estimate_memory_usage_static(X=X, hyperparameters=both) == default, "the name before the alias"
    # a value that is not a number, such as None or a search space that was not resolved, is the default
    for number in [np.int64(1023), 1023.0, np.float32(1023)]:
        wide = LGBModel._estimate_memory_usage_static(X=X, hyperparameters={"max_bin": number, **no_histogram})
        assert wide - default == X.size, type(number)
    assert LGBModel._bin_parameters({"bin_construct_sample_cnt": np.int64(7)})["bin_sample_rows"] == 7
    assert dataset_construction_bytes(X, bin_sample_rows=np.int64(50))["sample"] == 50 * 30 * PER_VALUE
    # a bool is not a number of bins or of rows
    assert dataset_construction_bytes(X, max_bin=True, bin_sample_rows=True) == dataset_construction_bytes(X)
    assert LGBModel._bin_parameters({"max_bin": True, "max_bins": 1023})["max_bin"] == 1023
    for unset in [None, "255", [63, 255], object()]:
        params = {"max_bin": unset, "bin_construct_sample_cnt": unset}
        assert LGBModel._estimate_memory_usage_static(X=X, hyperparameters=params) == (
            LGBModel._estimate_memory_usage_static(X=X)
        )
        assert dataset_construction_bytes(X, max_bin=unset, bin_sample_rows=unset) == dataset_construction_bytes(X)
        alias = {"max_bin": unset, "max_bins": 1023, **no_histogram}
        assert LGBModel._estimate_memory_usage_static(X=X, hyperparameters=alias) - default == X.size


def test_the_rows_lightgbm_reads_for_the_bins_are_read_with_their_alias():
    """Measured with `subsample_for_bin=5000000` on 5 million rows of 30 float32 columns: 3.5 GB held, where the
    estimate with the default of 200,000 rows is 3.4 GB and the one with the rows that are read 5.2 GB."""
    assert LGBModel._bin_parameters(None) == {"max_bin": None, "bin_sample_rows": None, "linear_tree": False}
    assert LGBModel._bin_parameters({"subsample_for_bin": 50})["bin_sample_rows"] == 50
    both = {"bin_construct_sample_cnt": 70, "subsample_for_bin": 50}
    assert LGBModel._bin_parameters(both)["bin_sample_rows"] == 70, "the name before the alias"
    assert (
        LGBModel._bin_parameters({"bin_construct_sample_cnt": None, "subsample_for_bin": 50})["bin_sample_rows"] == 50
    )
    X = _wide(200_000, share_not_zero=1.0)
    for name in ["bin_construct_sample_cnt", "subsample_for_bin"]:
        fewer = LGBModel._estimate_memory_usage_static(X=X, hyperparameters={name: 50_000})
        assert LGBModel._estimate_memory_usage_static(X=X) - fewer == 150_000 * 40 * PER_VALUE, name


@pytest.mark.parametrize(
    ("hyperparameters", "linear_tree"),
    [
        ({}, False),
        ({"linear_tree": True}, True),
        ({"linear_trees": True}, True),
        ({"linear_tree": np.True_}, True),
        ({"linear_tree": 1}, True),
        ({"linear_tree": False}, False),
        ({"linear_tree": np.False_}, False),
        ({"linear_tree": 0}, False),
        ({"linear_tree": None}, False),
        ({"linear_tree": False, "linear_trees": True}, False),  # the name before the alias
        ({"linear_tree": [True, False]}, True),  # a search space that was not resolved counts as set
    ],
)
def test_linear_trees_keep_the_values_next_to_the_bins(hyperparameters, linear_tree):
    """With `linear_tree` LightGBM keeps every value as a float for the linear models of the leaves, from the
    time it bins the data until the training ends. Measured on 2 million rows of 100 uint8 columns: 1.8 GB
    held, where the estimate without the values is 1.7 GB."""
    assert LGBModel._bin_parameters(hyperparameters)["linear_tree"] is linear_tree
    X = _ones()
    raw = X.size * 4 if linear_tree else 0
    held, plain = dataset_construction_bytes(X, linear_tree=linear_tree), dataset_construction_bytes(X)
    assert held["raw"] == raw and held["peak"] - plain["peak"] == raw
    same = [key for key in plain if key not in ("peak", "raw")]
    assert [held[key] for key in same] == [plain[key] for key in same]
    static = LGBModel._estimate_memory_usage_static(X=X, hyperparameters=hyperparameters)
    assert static - LGBModel._estimate_memory_usage_static(X=X) == raw, "while the dataset is built"
    for num_classes in [2, 30]:  # the dataset is the peak with two classes, the training with thirty
        lite = {"num_samples": 100_000, "num_features": 30, "X_sample": X, "num_classes": num_classes}
        added = LGBModel._estimate_memory_usage_static_lite(**lite, hyperparameters=hyperparameters) - (
            LGBModel._estimate_memory_usage_static_lite(**lite)
        )
        assert added == (100_000 * 30 * 4 if linear_tree else 0)
    shape = {"num_samples": 100_000, "num_features": 30, "num_classes": 30}
    added = LGBModel._estimate_memory_usage_static_lite(**shape, hyperparameters=hyperparameters) - (
        LGBModel._estimate_memory_usage_static_lite(**shape)
    )
    assert added == (100_000 * 30 * 4 if linear_tree else 0)


def _mostly(value: object, other: object, rows_of_other: int, dtype: str = "uint8") -> np.ndarray:
    values = np.full(ROWS, value, dtype=dtype)
    values[:rows_of_other] = other
    return values


def test_a_column_that_one_value_fills_is_stored_sparse(monkeypatch):
    """LightGBM stores a feature sparse where 70% of the values it samples fall into one bin: the rows with
    another value, and not a bin per row. Measured on 2 million rows of 100 uint8 columns in a fold of a bag:
    1.2 GB held where 32% of the cells are not zero (a bin per row), and 1.9 GB with 28%, 1.7 GB with 20% and
    1.4 GB with 10%, where the estimate with a bin per row is 1.8 GB."""
    assert (lgb_model._SPARSE_BIN_MODE_SHARE, SPARSE_VALUE) == (0.65, 24)
    level = pd.Categorical(["a"] * 160 + ["b", "c"] * 20)
    columns = {
        "dense": (np.arange(ROWS) % 7).astype("uint8"),  # no value fills it
        "few": _mostly(0, 1, 8),  # 24 bytes for 4% of the cells are less than the bin per row
        "fifth": _mostly(0, 1, 40),
        "edge": _mostly(0, 1, 70),  # 65% of the rows have one value
        "below": _mostly(0, 1, 71),
        "seven": _mostly(7, 0, 40),  # the value that fills the column is not zero
        "missing": _mostly(np.nan, 1.5, 40, dtype="float64"),
        "level": level,
        "no level": pd.Categorical([None] * 160 + ["b", "c"] * 20),
        "flag": _mostly(False, True, 40, dtype="bool"),
    }
    X = pd.DataFrame(columns)
    fifth = 0.2 * SPARSE_VALUE
    per_row = {"dense": 1, "few": 1, "fifth": fifth, "edge": 0.35 * SPARSE_VALUE, "below": 1, "seven": fifth}
    per_row.update({"missing": fifth, "level": fifth, "no level": fifth, "flag": fifth})
    for name, expected in per_row.items():
        assert dataset_construction_bytes(X[[name]])["bins"] == pytest.approx(ROWS * expected, abs=1), name
    assert dataset_construction_bytes(X)["bins"] == pytest.approx(ROWS * sum(per_row.values()), abs=1)
    assert dataset_construction_bytes(X)["bins"] == _bins(X)
    # two bytes per bin are more than 24 bytes for 4% of the cells, and less than for 20%
    assert dataset_construction_bytes(X[["few", "fifth"]], max_bin=300)["bins"] == round(ROWS * (2 + fifth))
    stored = columns_stored_sparse(X)
    sparse = ["few", "fifth", "edge", "seven", "missing", "level", "no level", "flag"]
    assert list(stored) == sparse
    assert [stored[name][0] for name in ["few", "fifth", "edge", "seven", "level", "flag"]] == [0, 0, 0, 7, 0, 0]
    assert np.isnan(stored["missing"][0]) and np.isnan(stored["no level"][0])
    # a category column comes with its dtype, for the levels of a frame next to the fit
    assert {name: dtype for name, (_, dtype) in stored.items() if dtype is not None} == {
        "level": X["level"].dtype,
        "no level": X["no level"].dtype,
    }
    assert columns_stored_sparse(X.iloc[:0]) == {} == columns_stored_sparse(X[[]])
    # columns that do not reach LightGBM, before and after the ones that do: the names are those of the frame
    others = pd.DataFrame({"text": ["a"] * ROWS, "when": pd.Timestamp("2024-01-01")})
    for with_others in [pd.concat([others, X], axis=1), pd.concat([X, others], axis=1)]:
        assert list(columns_stored_sparse(with_others)) == sparse
        assert dataset_construction_bytes(with_others)["bins"] == dataset_construction_bytes(X)["bins"]
        next_to = dataset_construction_bytes(with_others, stored_sparse=stored)
        assert next_to["bins"] == dataset_construction_bytes(X, stored_sparse=stored)["bins"] == _bins(X)
    # the column in front shifts the places: every cell of `few` has another value here
    ones = pd.concat([others, X.assign(few=np.ones(ROWS, dtype="uint8"))], axis=1)
    assert dataset_construction_bytes(ones, stored_sparse=stored)["bins"] == _bins(X) + ROWS * (SPARSE_VALUE - 1)
    # more rows than are read: the share of a thousand of them
    wide = _wide(50_000, share_not_zero=0.2)
    assert dataset_construction_bytes(wide)["bins"] == pytest.approx(50_000 * 40 * SPARSE_VALUE * 0.2, rel=0.05)
    assert dataset_construction_bytes(_wide(50_000, share_not_zero=0.5))["bins"] == 50_000 * 40
    # the estimate holds what the columns hold
    held = dataset_construction_bytes(wide)
    estimate = LGBModel._estimate_memory_usage_static(X=wide)
    monkeypatch.setattr(lgb_model, "_SPARSE_BIN_BYTES_PER_VALUE", 0)
    assert dataset_construction_bytes(wide)["bins"] == 50_000 * 40
    assert estimate - LGBModel._estimate_memory_usage_static(X=wide) == held["bins"] - 50_000 * 40


def test_a_frame_next_to_the_fit_is_read_by_its_own_values():
    """LightGBM builds the dataset of a validation frame with the bins of the data of the fit: a column that
    is stored sparse there is stored sparse here, with every cell that has another value. Measured with as
    many validation rows as rows of the fit: 2 million rows of 100 uint8 columns, 5% of the cells of the fit
    not zero and all of the validation frame, 5.0 GB held where the validation cells counted like those of
    the fit give 2.5 GB; a million rows of 100 category columns, a missing value in the validation frame only,
    2.8 GB held against 1.9 GB."""
    rows = 20_000
    fit, full = _wide(rows, share_not_zero=0.05), _wide(rows, share_not_zero=1.0)
    stored_sparse = columns_stored_sparse(fit)
    assert list(stored_sparse) == list(fit.columns) and set(stored_sparse.values()) == {(0.0, None)}
    held = dataset_construction_bytes(fit)
    like_the_fit = dataset_construction_bytes(fit, stored_sparse=stored_sparse)
    assert like_the_fit["bins"] == held["bins"] and like_the_fit["dense"] == held["dense"]
    assert like_the_fit["sample"] == 0 < held["sample"], "the bins are those of the fit"
    assert like_the_fit["peak"] == like_the_fit["dense"] + like_the_fit["bins"]
    not_zero = dataset_construction_bytes(full, stored_sparse=stored_sparse)
    assert not_zero["bins"] == rows * 40 * SPARSE_VALUE and not_zero["sample"] == 0
    assert dataset_construction_bytes(full, stored_sparse={})["bins"] == rows * 40, "a bin per row in the fit"
    renamed = full.rename(columns={"g0": "other"})
    assert dataset_construction_bytes(renamed, stored_sparse=stored_sparse)["bins"] == rows * (39 * SPARSE_VALUE + 1)
    zero = pd.DataFrame(np.zeros((rows, 40), dtype="uint8"), columns=fit.columns)
    assert dataset_construction_bytes(zero, stored_sparse=stored_sparse)["bins"] == rows * 40
    assert dataset_construction_bytes(zero.iloc[:0], stored_sparse=stored_sparse)["bins"] == 0
    # a value that is missing in most rows of the fit
    assert dataset_construction_bytes(full, stored_sparse=dict.fromkeys(fit.columns, (np.nan, None)))["bins"] == (
        rows * 40 * SPARSE_VALUE
    )
    missing = pd.DataFrame({"g0": np.full(rows, np.nan)})
    assert dataset_construction_bytes(missing, stored_sparse={"g0": (np.nan, None)})["bins"] == rows
    assert dataset_construction_bytes(missing, stored_sparse={"g0": (0.0, None)})["bins"] == rows * SPARSE_VALUE
    # the estimate: the dataset of the frame next to the fit on top of the binned data of the fit
    cells = LGBModel._cell_terms(held, frames=0, val_share=1, held_next=[not_zero])
    assert cells == {
        "construction_mem_usage": held["bins"] + not_zero["peak"],
        "training_mem_usage": held["bins"] + not_zero["bins"],
    }
    # a second dataset of as many rows on top of the bins is more than the dataset of the fit with its sample
    assert held["bins"] + not_zero["peak"] > held["bins"] + like_the_fit["peak"] > held["peak"]
    # two frames: LightGBM builds their datasets one after the other, the second on top of the bins of the
    # first, and the test data of learning curves before the validation data: the order that holds the most
    for order in [[not_zero, like_the_fit], [like_the_fit, not_zero]]:
        two = LGBModel._cell_terms(held, frames=0, val_share=2, held_next=order)
        assert two["training_mem_usage"] == held["bins"] + not_zero["bins"] + like_the_fit["bins"]
        assert two["construction_mem_usage"] == held["bins"] + like_the_fit["bins"] + not_zero["peak"]
    made_up = {"peak": 10, "bins": 4, "raw": 1, "pandas": 7, "dense": 3, "pandas_held": 2}
    first, second = {"peak": 50, "bins": 6, "raw": 2}, {"peak": 45, "bins": 1, "raw": 1}
    for order in [[first, second], [second, first]]:
        assert LGBModel._cell_terms(made_up, frames=100, val_share=2, held_next=order) == {
            "construction_mem_usage": 100 + (4 + 1) + max((1 + 1) + 50, (6 + 2) + 45),
            "training_mem_usage": 100 + (4 + 1) + (6 + 2) + (1 + 1),
        }
    assert LGBModel._cell_terms(made_up, frames=100, val_share=0, held_next=[]) == {
        "construction_mem_usage": 100 + 10,
        "training_mem_usage": 100 + (4 + 1),
    }

    def static(**frames: object) -> int:
        return LGBModel._estimate_memory_usage_static(X=fit, metric_in_python=False, **frames)

    assert static(X_val=full) - static(X_val=fit) == not_zero["peak"] - like_the_fit["peak"]
    assert static(X_val=fit, X_test=full) - static(X_val=fit, X_test=fit) == not_zero["peak"] - like_the_fit["peak"]
    # a frame that is not a frame has its rows counted, as rows like those of the fit
    assert static(X_val=full.to_numpy()) == static(X_val=list(range(rows))) == static(X_val=fit)
    # and with it all frames next to the fit, as one dataset: its array on top of all the bins
    assert static(X_val=fit, X_test=full.to_numpy()) - static(X_val=fit, X_test=fit) == like_the_fit["dense"]
    assert static(X_val=full.iloc[:0]) == static()
    # a missing value in a category column of the frame next to the fit only
    levels = pd.Categorical(np.arange(rows) % 50)
    with_missing = pd.Categorical(np.where(np.arange(rows) % 20 == 0, np.nan, np.arange(rows) % 50))
    fit = pd.DataFrame({f"c{i}": levels for i in range(100)})
    val = pd.DataFrame({f"c{i}": with_missing for i in range(100)})
    held = dataset_construction_bytes(fit)
    held_val = dataset_construction_bytes(val, stored_sparse=columns_stored_sparse(fit))
    cells = rows * 100
    assert (held["pandas"], held["dense"]) == (cells * 4, cells * 4)
    assert (held_val["pandas"], held_val["pandas_held"], held_val["dense"]) == (cells * 25, cells * 8, cells * 8)
    like_the_fit = dataset_construction_bytes(fit, stored_sparse=columns_stored_sparse(fit))
    more = LGBModel._estimate_memory_usage_static(X=fit, X_val=val) - (
        LGBModel._estimate_memory_usage_static(X=fit, X_val=fit)
    )
    assert (held_val["peak"], like_the_fit["peak"]) == (cells * 25, cells * 5)
    assert more == held["bins"] + held_val["peak"] - held["peak"] > 0


def test_a_category_of_a_frame_next_to_the_fit_is_read_with_the_levels_of_the_fit():
    """LightGBM sets the levels of the data of the fit on a category column of a validation frame before it
    reads its codes: a level that the data of the fit does not have is a missing value there."""
    rows = 1_000  # all of them are read
    of_the_fit = pd.CategoricalDtype(["a", "b", "c"])
    fit = pd.DataFrame({"c": pd.Categorical(["a"] * 1_800 + ["b", "c"] * 100, dtype=of_the_fit)})
    stored_sparse = columns_stored_sparse(fit)
    assert stored_sparse == {"c": (0.0, of_the_fit)}

    def bins(values: list, levels: list) -> int:
        frame = pd.DataFrame({"c": pd.Categorical(values, categories=levels)})
        return dataset_construction_bytes(frame, stored_sparse=stored_sparse)["bins"]

    # the level that is not stored, with another code in the frame next to the fit
    assert bins(["a"] * rows, ["c", "b", "a"]) == bins(["a"] * rows, ["a", "b", "c"]) == rows
    # another level with the code that the level has in the data of the fit
    assert bins(["c"] * rows, ["c", "b", "a"]) == bins(["c"] * rows, ["a", "b", "c"]) == rows * SPARSE_VALUE
    # a level the data of the fit does not have, and a missing value
    assert bins(["z"] * rows, ["z", "a"]) == bins([None] * rows, ["a", "b", "c"]) == rows * SPARSE_VALUE
    assert bins(["a"] * (rows // 2) + ["z"] * (rows // 2), ["z", "a"]) == rows * SPARSE_VALUE // 2
    # a category in the data of the fit only counts every cell of a frame next to it, also the zeros
    zeros = pd.DataFrame({"c": np.zeros(rows, dtype="uint8")})
    assert dataset_construction_bytes(zeros, stored_sparse=stored_sparse)["bins"] == rows * SPARSE_VALUE
    # where a missing value is the one that is not stored, a level the data of the fit does not have is one too
    mostly_missing = pd.DataFrame({"c": pd.Categorical([None] * 1_800 + ["b", "c"] * 100, dtype=of_the_fit)})
    stored_sparse = columns_stored_sparse(mostly_missing)
    assert np.isnan(stored_sparse["c"][0]) and stored_sparse["c"][1] == of_the_fit
    assert bins(["z"] * rows, ["z", "a"]) == bins([None] * rows, ["a"]) == rows
    assert bins(["a"] * rows, ["z", "a"]) == rows * SPARSE_VALUE
    # a category in one of the two frames only counts every cell
    numbers = pd.DataFrame({"c": np.zeros(rows, dtype="uint8")})
    assert dataset_construction_bytes(numbers, stored_sparse=stored_sparse)["bins"] == rows * SPARSE_VALUE
    stored_sparse = columns_stored_sparse(numbers)
    assert stored_sparse == {"c": (0.0, None)}
    assert bins(["a"] * rows, ["a", "b", "c"]) == rows * SPARSE_VALUE
    assert dataset_construction_bytes(numbers, stored_sparse=stored_sparse)["bins"] == rows


def test_the_frames_next_to_the_fit_are_read_with_the_parameters_of_the_fit(monkeypatch):
    """`max_bin`, `linear_tree` and the dtypes the generator is given count for the datasets next to the fit
    as for the one of the fit, and the data of the fit is probed once."""
    import inspect

    rows = 20_000
    fit, full = _wide(rows, share_not_zero=0.05), _wide(rows, share_not_zero=1.0)
    real, calls = lgb_model._dataset_construction, []

    def recording(*args, **kwargs):
        calls.append(inspect.signature(real).bind(*args, **kwargs).arguments)
        return real(*args, **kwargs)

    monkeypatch.setattr(lgb_model, "_dataset_construction", recording)
    hyperparameters = {"max_bin": 300, "linear_tree": True, "bin_construct_sample_cnt": 5_000}
    estimate = LGBModel._estimate_memory_usage_static(X=fit, X_val=full, X_test=fit, hyperparameters=hyperparameters)
    assert [call["X"] is frame for call, frame in zip(calls, [fit, full, fit], strict=True)] == [True] * 3
    for call in calls:
        assert (call["max_bin"], call["linear_tree"], call["bin_sample_rows"]) == (300, True, 5_000)
    assert "stored_sparse" not in calls[0] and calls[1]["stored_sparse"] is calls[2]["stored_sparse"]
    assert list(calls[1]["stored_sparse"]) == list(fit.columns)
    # the values LightGBM keeps for its linear models, for every frame, while the datasets are built and after
    held = dataset_construction_bytes(fit, **{"max_bin": 300, "linear_tree": True, "bin_sample_rows": 5_000})
    assert held["raw"] == rows * 40 * 4 and held["bins"] == rows * 40 * 2
    without = LGBModel._estimate_memory_usage_static(
        X=fit, X_val=full, X_test=fit, hyperparameters={**hyperparameters, "linear_tree": False}
    )
    assert estimate - without == 3 * held["raw"]
    calls.clear()
    before = fit.dtypes
    LGBModel._estimate_memory_usage_static_lite(
        num_samples=rows,
        num_features=40,
        X_sample=fit.iloc[:ROWS],
        dtypes_before=before,
        X_sample_next=[(full.iloc[:ROWS], 5_000), (fit.iloc[:ROWS], 3_000)],
        num_samples_val=8_000,
        hyperparameters=hyperparameters,
    )
    assert [call["rows"] for call in calls] == [rows, 5_000, 3_000]
    for call in calls:
        assert (call["max_bin"], call["linear_tree"], call["bin_sample_rows"]) == (300, True, 5_000)
        assert call["dtypes_before"] is before
    assert "stored_sparse" not in calls[0] and list(calls[1]["stored_sparse"]) == list(fit.columns)


def test_a_sample_of_the_frames_next_to_the_fit_is_read_on_the_path_with_a_sample(tmp_path):
    rows = 20_000
    fit, full = _wide(rows, share_not_zero=0.05), _wide(rows, share_not_zero=1.0)
    lite = {"num_samples": rows, "num_features": 40, "X_sample": fit.iloc[:ROWS], "num_samples_val": rows}

    def estimate(**kwargs: object) -> int:
        return LGBModel._estimate_memory_usage_static_lite(**{**lite, **kwargs}, metric_in_python=False)

    rows_only = estimate()
    assert estimate(X_sample_next=[(fit.iloc[:ROWS], rows)]) == rows_only, "a frame like the data of the fit"
    held = dataset_construction_bytes(fit.iloc[:ROWS], rows=rows)
    stored_sparse = columns_stored_sparse(fit.iloc[:ROWS])
    like_the_fit = dataset_construction_bytes(fit.iloc[:ROWS], rows=rows, stored_sparse=stored_sparse)
    not_zero = dataset_construction_bytes(full.iloc[:ROWS], rows=rows, stored_sparse=stored_sparse)
    assert not_zero["bins"] == rows * 40 * SPARSE_VALUE and not_zero["dense"] == rows * 40 * 8
    more = max(held["peak"], held["bins"] + not_zero["peak"]) - max(held["peak"], held["bins"] + like_the_fit["peak"])
    assert estimate(X_sample_next=[(full.iloc[:ROWS], rows)]) - rows_only == more > 0
    # samples that come without the rows of the frames bring them
    assert estimate(num_samples_val=None, X_sample_next=[(full.iloc[:ROWS], rows)]) == (
        estimate(X_sample_next=[(full.iloc[:ROWS], rows)])
    )
    assert estimate(num_samples_val=None) == estimate(num_samples_val=0) < rows_only
    halves = [(full.iloc[:ROWS], rows // 2), (fit.iloc[:ROWS], rows // 2)]
    assert rows_only < estimate(X_sample_next=halves) < estimate(X_sample_next=[(full.iloc[:ROWS], rows)])
    assert estimate(num_samples_val=None, X_sample_next=halves) == estimate(X_sample_next=halves)
    uneven = [(full.iloc[:ROWS], rows // 4), (fit.iloc[:ROWS], rows - rows // 4)]
    assert estimate(num_samples_val=None, X_sample_next=uneven) == estimate(X_sample_next=uneven)
    assert estimate(X_sample_next=uneven) < estimate(X_sample_next=halves)
    # an entry that is no pair of a frame and its rows is left out
    sample = full.iloc[:ROWS]
    odd_entries = [
        [(None, 5)],
        [(sample, None)],
        [(sample, "500")],
        [(sample, True)],
        [(sample, float("inf"))],
        [(sample, float("nan"))],
        [(sample, 10**400)],
        [(sample, -5)],
        [(sample, 0)],
        [(sample, 0.0)],
        [5],
        [None],
        [(sample, rows, 1)],
        [(sample.to_numpy(), rows)],
        [sample],
        "xy",
        5,
        {"a": 1},
    ]
    for odd in odd_entries:
        assert estimate(X_sample_next=odd) == rows_only, odd
        assert estimate(num_samples_val=None, X_sample_next=odd) == estimate(num_samples_val=0), odd
        assert LGBModel._samples_with_rows({"X_sample_next": odd}) == [], odd
    assert estimate(X_sample_next=[(None, 5), (sample, rows)]) == estimate(X_sample_next=[(sample, rows)])
    assert estimate(X_sample_next=[(sample, 0), (sample, rows)]) == estimate(X_sample_next=[(sample, rows)])
    assert [n for _, n in LGBModel._samples_with_rows({"X_sample_next": [(sample, 0), (sample, 7.0)]})] == [7]
    # frames that a caller passes count before the rows its samples come with
    frames = {"X_val": full.iloc[: rows // 2], "X_test": fit.iloc[: rows // 4]}
    whole = [(full.iloc[:ROWS], rows)]
    assert estimate(num_samples_val=None, **frames, X_sample_next=whole) == (
        estimate(num_samples_val=rows // 2 + rows // 4, **frames, X_sample_next=whole)
    )
    assert estimate(num_samples_val=None, **frames, X_sample_next=whole) != (
        estimate(num_samples_val=rows, **frames, X_sample_next=whole)
    )
    assert estimate(num_samples_val=None, **frames, X_sample_next=whole) != (
        estimate(num_samples_val=rows + rows // 2 + rows // 4, **frames, X_sample_next=whole)
    )
    assert estimate(X_sample_next=[(sample, float(rows))]) == estimate(X_sample_next=[(sample, rows)])
    # without a sample of every frame the rows count like those of the fit
    for samples in [None, [], [(full.iloc[:ROWS], rows // 2)], [(full.iloc[:ROWS], 0)]]:
        assert estimate(X_sample_next=samples) == rows_only
    assert estimate(X_sample=None, X_sample_next=[(full.iloc[:ROWS], rows)]) == estimate(X_sample=None)

    # the core takes the sample: a thousand rows of each frame through the generator that was fitted on the sample
    class Doubling:
        def transform(self, X):
            return X * 2

    class Failing:
        def transform(self, X):
            raise ValueError("a level the sample did not have")

    samples = LGBModel._samples_next_to_the_fit([full, full.iloc[:300]], Doubling())
    assert [(sample.shape, rows_of) for sample, rows_of in samples] == [((1_000, 40), rows), ((300, 40), 300)]
    assert samples[0][0].index.is_monotonic_increasing and samples[0][0].index.max() > 1_000
    assert (samples[1][0] == full.iloc[:300] * 2).all().all()
    assert LGBModel._samples_next_to_the_fit([], Doubling()) == []
    assert LGBModel._samples_next_to_the_fit([full], Failing()) is None
    # a frame that is not a pandas frame has no sample, and its rows are counted
    assert LGBModel._samples_next_to_the_fit([full, full.to_numpy()], Doubling()) is None
    y = pd.Series(np.linspace(0, 1, rows))
    model = LGBModel(path=str(tmp_path), name="m", problem_type="regression", hyperparameters=dict(GENERATOR))
    model.initialize(X=fit, y=y)
    as_array = model.estimate_memory_usage(X=fit, y=y, X_val=full.to_numpy())
    assert as_array == model.estimate_memory_usage(X=fit, y=y, X_val=np.zeros((rows, 1)))
    assert as_array == pytest.approx(model.estimate_memory_usage(X=fit, y=y, X_val=fit), rel=0.001)
    assert as_array < model.estimate_memory_usage(X=fit, y=y, X_val=full)


def test_a_missing_value_is_not_zero_and_the_first_level_of_a_category_is():
    X = pd.DataFrame({"f": np.zeros(ROWS), "g": np.zeros(ROWS, dtype="uint8")})
    assert bin_sample_bytes(X) == 0
    X["f"] = np.nan
    assert bin_sample_bytes(X) == ROWS * PER_VALUE
    assert bin_sample_bytes(X.astype({"g": "Int8"})) == ROWS * PER_VALUE
    assert bin_sample_bytes(_first_row_missing(X.astype({"g": "Int8"})[["g"]])) == PER_VALUE
    # LightGBM gets the codes of a category column: the first level is 0, a missing value is NaN
    levels = pd.Categorical.from_codes(np.arange(ROWS) % 4, categories=list("abcd"))
    assert bin_sample_bytes(pd.DataFrame({"c": levels})) == ROWS * 3 / 4 * PER_VALUE
    one_level = pd.Categorical.from_codes(np.zeros(ROWS, dtype=int), categories=["a"])
    assert bin_sample_bytes(pd.DataFrame({"c": one_level})) == 0
    with_missing = pd.Categorical.from_codes(np.where(np.arange(ROWS) < 20, -1, 0), categories=["a"])
    assert bin_sample_bytes(pd.DataFrame({"c": with_missing})) == 20 * PER_VALUE


@pytest.mark.parametrize(("codes_dtype", "levels"), [("int8", 20), ("int16", 300)])
def test_category_columns_with_a_missing_value_are_estimated_by_their_codes_in_pandas(codes_dtype, levels):
    """LightGBM makes the codes of such a column float64 in pandas before the array exists: 24 bytes and the
    codes per cell at the most, 8 of them held while the array is made. Measured on 300,000 rows of 300 such
    columns: 25.0 bytes per cell (26.0 with int16 codes), where the array and the bins are 9. A column without
    a missing value takes three times its codes and a byte. LightGBM keeps a pointer per level of each column."""
    rng = np.random.default_rng(4)
    codes = rng.integers(0, levels, size=(ROWS, 6))
    codes[0, :3] = -1  # three columns with a missing value, three without
    categories = [f"v{level}" for level in range(levels)]
    X = pd.DataFrame({f"c{i}": pd.Categorical.from_codes(codes[:, i], categories=categories) for i in range(6)})
    itemsize = np.dtype(codes_dtype).itemsize
    assert X["c0"].cat.codes.dtype == codes_dtype
    held = dataset_construction_bytes(X)
    assert held["dense"] == ROWS * 6 * 8
    assert held["pandas"] == ROWS * (3 * (24 + itemsize) + 3 * (3 * itemsize + 1))
    assert held["pandas_held"] == ROWS * (3 * 8 + 3 * itemsize)
    assert LEVEL == 128 and held["levels"] == 6 * levels * LEVEL
    assert held["frame"] == ROWS * 6 * itemsize
    only_missing = X[["c0", "c1", "c2"]]
    in_pandas = ROWS * 3 * (24 + itemsize)
    assert dataset_construction_bytes(only_missing)["pandas"] == in_pandas
    # without the sample, as for the rows past the ones LightGBM reads, the step in pandas is the peak
    assert dataset_construction_peak_bytes(only_missing, bin_sample_rows=0) == in_pandas
    no_rows = dataset_construction_bytes(X.iloc[:0])
    assert no_rows["peak"] == no_rows["pandas"] == no_rows["dense"] == 0 and no_rows["levels"] == 6 * levels * LEVEL


def test_a_missing_value_in_the_last_category_column_is_found():
    """Every category column is read, also after a column made the array float64."""
    X = pd.DataFrame({"f": np.ones(ROWS), "c": _category(missing=False), "d": _category(missing=True)})
    held = dataset_construction_bytes(X)
    assert held["pandas"] == ROWS * (3 * 1 + 1 + 24 + 1)
    assert held["pandas_held"] == ROWS * (1 + 8) and held["levels"] == 2 * 5 * LEVEL


def test_the_peak_is_the_largest_of_the_three_steps():
    missing = pd.Categorical.from_codes(np.where(np.arange(ROWS) < 20, -1, 0), categories=["a"])
    zeros = {f"g{i}": np.zeros(ROWS, dtype="uint8") for i in range(7)}
    # the codes in pandas: every column is a category with a missing value, and little of it is not zero
    held = dataset_construction_bytes(pd.DataFrame({"c": missing, "d": missing}))
    assert held["peak"] == held["pandas"] == ROWS * 2 * 25
    assert held["pandas"] > max(held["dense"] + held["bins"] + held["sample"], held["dense"] + held["pandas_held"])
    # the array with what pandas still holds: three such columns next to seven of zeros
    held = dataset_construction_bytes(pd.DataFrame({"c": missing, "d": missing, "e": missing, **zeros}))
    assert held["peak"] == held["dense"] + held["pandas_held"] == ROWS * (10 * 8 + 3 * 8)
    assert held["peak"] > held["dense"] + held["bins"] + held["sample"] and held["peak"] > held["pandas"]
    # the array with the sample and the bins: values that are not zero
    held = dataset_construction_bytes(_ones())
    assert held["peak"] == held["dense"] + held["bins"] + held["sample"] == _ones().size * (4 + 1 + PER_VALUE)
    assert held["pandas"] == held["pandas_held"] == 0


def test_narrow_columns_that_are_not_zero_are_estimated_above_their_dense_array():
    """What a fit held on 100,000 rows of 2,000 such columns and one float64 column was 4.6 GB, where the dense
    array and the binned data are 1.8 GB."""
    X = _frame(**{f"g{i}": np.arange(ROWS, dtype="uint8") % 5 + 1 for i in range(30)}, f=np.linspace(1, 2, ROWS))
    held = dataset_construction_bytes(X)
    assert held["dense"] + held["bins"] == ROWS * 31 * 9 and held["sample"] == ROWS * 31 * PER_VALUE
    data = get_approximate_df_mem_usage(X).sum()
    without = LGBModel._estimate_memory_usage_common(num_features=X.shape[1], data_mem_usage=data)
    added = ROWS * 31 * (9 + PER_VALUE) + 2 * data + ROWS * ROW
    assert LGBModel._estimate_memory_usage_static(X=X) - without == pytest.approx(added - data * 5.25, abs=2)


def test_the_estimate_never_goes_below_the_one_without_the_frame_terms():
    rng = np.random.default_rng(3)
    for _ in range(40):
        dtypes = rng.choice(["uint8", "bool", "int16", "float32", "float64", "int64"], size=rng.integers(1, 12))
        X = _frame(**{f"c{i}": rng.integers(0, 3, size=ROWS).astype(dtype) for i, dtype in enumerate(dtypes)})
        data = get_approximate_df_mem_usage(X).sum()
        without = LGBModel._estimate_memory_usage_common(num_features=X.shape[1], data_mem_usage=data)
        assert LGBModel._estimate_memory_usage_static(X=X) >= without


def _initialized(X: pd.DataFrame, tmp_path, hyperparameters: dict | None = None) -> tuple[LGBModel, pd.Series]:
    y = pd.Series(np.arange(len(X)) % 2)
    model = LGBModel(
        path=str(tmp_path), name="m", problem_type="binary", eval_metric="roc_auc", hyperparameters=hyperparameters
    )
    model.initialize(X=X, y=y)
    return model, y


def test_a_model_estimates_with_the_frame_it_is_fitted_on(tmp_path):
    """The path a fit takes: the estimate of an initialized model holds what the frame adds."""
    X = _frame(**{f"g{i}": np.arange(ROWS, dtype="uint8") % 5 + 1 for i in range(30)}, f=np.linspace(1, 2, ROWS))
    model, y = _initialized(X, tmp_path)
    data = get_approximate_df_mem_usage(X).sum()
    without = LGBModel._estimate_memory_usage_common(
        num_features=X.shape[1], data_mem_usage=data, hyperparameters=model._get_model_params(), num_classes=2
    )
    assert _construction(X) > data * 5.25 + data / 4 * 2
    assert model.estimate_memory_usage(X=X, y=y) - without == pytest.approx(
        _construction(X) - (data * 5 + data / 4 * 2), abs=2
    )


GENERATOR = {"ag.model_specific_feature_generator_kwargs": {"feature_generators": [["IdentityFeatureGenerator", {}]]}}


def _from_sample(X_sample: pd.DataFrame, rows: int, dtypes_before: pd.Series | None = None, **kwargs) -> int:
    """The estimate for a frame of `rows` rows of which `X_sample` is a sample, put together from its terms."""
    held = dataset_construction_bytes(X_sample, rows=rows, dtypes_before=dtypes_before)
    frames = 3 * held["frame"] + held["levels"]
    before = held["frame"] if dtypes_before is None else rows * lgb_model.frame_bytes_per_row(dtypes_before)
    return LGBModel._estimate_memory_usage_common(
        num_features=X_sample.shape[1],
        data_mem_usage=rows * X_sample.shape[1] * 4,
        num_samples=rows,
        construction_mem_usage=max(frames + held["peak"], GENERATOR_FRAMES * before),
        training_mem_usage=frames + held["bins"],
        **kwargs,
    )


def test_a_model_with_a_feature_generator_of_its_own_is_estimated_from_what_the_generator_makes_of_a_sample(tmp_path):
    """Such a model is estimated before its generator ran on the frame. What the generator makes of a sample of
    the rows shows the dtypes and the values the fit will hold, and the fit holds a third copy of the frame."""
    X = _frame(**{f"g{i}": np.arange(ROWS, dtype="uint8") % 5 + 1 for i in range(30)}, f=np.linspace(1, 2, ROWS))
    model, y = _initialized(X, tmp_path, GENERATOR)
    params = model._get_model_params()
    estimate = model.estimate_memory_usage(X=X, y=y)
    assert estimate == _from_sample(X, rows=ROWS, hyperparameters=params, num_classes=2)
    shape_only = LGBModel._estimate_memory_usage_static_lite(
        num_samples=ROWS, num_features=X.shape[1], hyperparameters=params, num_classes=2
    )
    held = dataset_construction_bytes(X, rows=ROWS)
    assert held["frame"] == ROWS * (30 + 8) and held["peak"] == ROWS * 31 * (8 + 1 + PER_VALUE)
    cells = ROWS * 31 * 4  # the cells as the estimate from the shape counts them: five and a half times
    assert estimate - shape_only == 3 * held["frame"] + held["peak"] + ROWS * ROW - (cells * 5 + cells / 4 * 2)
    # never below the estimate from the shape: a frame of zeros holds less than its cells at four bytes
    zeros = pd.DataFrame(np.zeros((ROWS, 31), dtype="uint8"))
    assert LGBModel._estimate_memory_usage_static_lite(num_samples=ROWS, num_features=31, X_sample=zeros) == (
        LGBModel._estimate_memory_usage_static_lite(num_samples=ROWS, num_features=31)
    )


def test_the_sample_is_what_the_generator_makes_of_a_thousand_rows(tmp_path, monkeypatch):
    """The estimate gets the output of the generator for 1,000 of the rows, the dtypes of the frame before
    the generator, and the rows of the whole frame. A generator that makes a column of two values a bool shows
    that the output is passed on: the sample has the column as int8, the frame before has it as int64."""
    rows = 5_000
    X = pd.DataFrame(np.arange(rows * 4).reshape(rows, 4) % 7, columns=list("abcd")).astype("uint8")
    X["two"] = (np.arange(rows) % 2).astype("int64")
    as_type = {"ag.model_specific_feature_generator_kwargs": {"feature_generators": [["AsTypeFeatureGenerator", {}]]}}
    model, y = _initialized(X, tmp_path, as_type)
    seen = {}
    lite = LGBModel._estimate_memory_usage_static_lite.__func__

    def recording(cls, **kwargs):
        seen.update(kwargs)
        return lite(cls, **kwargs)

    monkeypatch.setattr(LGBModel, "_estimate_memory_usage_static_lite", classmethod(recording))
    estimate = model.estimate_memory_usage(X=X, y=y)
    assert seen["X_sample"].shape == (1_000, 5) and seen["num_samples"] == rows
    assert seen["X_sample"]["two"].dtype == np.int8 and X["two"].dtype == np.int64
    assert seen["dtypes_before"].equals(X.dtypes) and seen["num_samples_val"] == 0
    params = model._get_model_params()
    assert estimate == _from_sample(seen["X_sample"], rows, X.dtypes, hyperparameters=params, num_classes=2)
    assert estimate > _from_sample(seen["X_sample"], rows, hyperparameters=params, num_classes=2)


def test_the_cheap_dtypes_after_preprocessing_are_the_feature_metadata(tmp_path):
    from autogluon.common.features.feature_metadata import FeatureMetadata

    X = _frame(**_narrow("uint8", n=3))
    model, y = _initialized(X, tmp_path, GENERATOR)
    generator = model.get_preprocessor()
    metadata = model._estimate_dtypes_after_preprocessing_cheap(X=X, y=y, feature_generator=generator)
    assert isinstance(metadata, FeatureMetadata) and metadata.get_features() == list(X.columns)


def test_a_sample_is_read_for_the_frame_it_was_taken_from():
    """The bytes grow with the rows of the frame, the sample of the bins stops at the rows LightGBM reads, and
    the levels of a category column are counted once."""
    codes = np.arange(ROWS) % 4
    X = pd.DataFrame(
        {
            "g": np.where(np.arange(ROWS) % 2, 3, 0).astype("uint8"),
            "c": pd.Categorical.from_codes(codes, categories=list("abcd")),
        }
    )
    rows = 1_000_000
    held = dataset_construction_bytes(X, rows=rows, dtypes_before=X.dtypes)
    assert held["frame"] == rows * 2 and held["dense"] == rows * 2 * 8 and held["bins"] == rows * 2
    assert held["sample"] == 200_000 * 2 * (1 / 2 + 3 / 4) / 2 * PER_VALUE
    assert held["pandas"] == rows * 25 and held["pandas_held"] == rows * 8 and held["levels"] == 4 * LEVEL
    assert dataset_construction_bytes(X, rows=ROWS)["sample"] == ROWS * 2 * (1 / 2 + 3 / 4) / 2 * PER_VALUE


def test_a_sample_does_not_show_that_the_array_is_float32_or_that_a_category_has_no_missing_value():
    """A column with a missing value in one of a million rows has none in most samples, and a feature generator
    that sees two values in a column makes it a bool, so the sample is read for the worse case."""
    X = pd.DataFrame({"g": np.ones(ROWS, dtype="uint8"), "c": _category(missing=False)})
    whole, sample = dataset_construction_bytes(X), dataset_construction_bytes(X, rows=ROWS, dtypes_before=X.dtypes)
    assert whole["dense"] == ROWS * 2 * 4 and sample["dense"] == ROWS * 2 * 8
    assert whole["pandas"] == ROWS * 4 and sample["pandas"] == ROWS * 25
    assert sample["pandas_held"] == ROWS * 8
    assert dataset_construction_bytes(_ones(), rows=ROWS)["dense"] == _ones().size * 8


def test_a_sample_does_not_show_how_many_levels_a_category_has():
    """A generator that fits the categories again finds few levels in a thousand rows. The levels of the column
    before the generator are the bound, and without such a column the codes are as wide as the rows allow."""
    rows = 1_000_000
    sample = pd.DataFrame({"c": pd.Categorical.from_codes(np.arange(ROWS) % 100, categories=np.arange(100))})
    assert sample["c"].cat.codes.dtype == np.int8
    for levels, itemsize in [(100, 1), (126, 1), (127, 2), (5_000, 2), (40_000, 4)]:
        before = pd.DataFrame({"c": pd.Categorical([0], categories=np.arange(levels))}).dtypes
        held = dataset_construction_bytes(sample, rows=rows, dtypes_before=before)
        assert held["frame"] == rows * itemsize and held["pandas"] == rows * (24 + itemsize)
        assert held["levels"] == levels * LEVEL
    for before in [None, pd.Series({"c": np.dtype(object)}), pd.Series({"other": np.dtype("int64")})]:
        held = dataset_construction_bytes(sample, rows=rows, dtypes_before=before)
        assert held["frame"] == rows * 4 and held["pandas"] == rows * 28 and held["levels"] == 100 * LEVEL
    assert dataset_construction_bytes(sample, rows=100)["frame"] == 100
    assert dataset_construction_bytes(sample, rows=30_000)["frame"] == 30_000 * 2
    # the sample is never read as narrower than it is: more levels than the column before has, and codes that
    # are wider than the rows of the frame need (levels that no row has)
    fewer_before = pd.DataFrame({"c": pd.Categorical([0], categories=np.arange(2))}).dtypes
    held = dataset_construction_bytes(sample, rows=rows, dtypes_before=fewer_before)
    assert held["levels"] == 100 * LEVEL and held["frame"] == rows
    unused = pd.DataFrame({"c": pd.Categorical.from_codes(np.arange(100) % 3, categories=np.arange(200))})
    assert unused["c"].cat.codes.dtype == np.int16
    assert dataset_construction_bytes(unused, rows=100)["frame"] == 100 * 2
    assert dataset_construction_bytes(unused, rows=100, dtypes_before=fewer_before)["frame"] == 100 * 2
    # a category dtype without categories, which a frame never has, is one without levels
    no_levels = pd.Series({"c": pd.CategoricalDtype()})
    assert dataset_construction_bytes(sample, rows=rows, dtypes_before=no_levels)["levels"] == 100 * LEVEL
    # the frame itself is read as it is
    assert dataset_construction_bytes(sample)["frame"] == ROWS


def test_a_sample_does_not_show_the_dtype_a_generator_gives_a_column_by_its_values():
    """A column of two values in a thousand rows becomes a bool there, and stays int64 where a third value is in
    the other rows. It counts with the dtype it had before the generator, and its values as never zero."""
    sample = pd.DataFrame({"two": (np.arange(ROWS) % 2).astype("int8"), "g": np.zeros(ROWS, dtype="uint8")})
    rows = 100_000
    narrow = dataset_construction_bytes(sample, rows=rows)
    assert narrow["frame"] == rows * 2 and narrow["sample"] == rows * 2 * (1 / 4) * PER_VALUE
    for before in ["int64", "float64"]:
        held = dataset_construction_bytes(sample, rows=rows, dtypes_before=pd.Series({"two": np.dtype(before)}))
        assert held["frame"] == rows * (8 + 1) and held["sample"] == rows * 2 * (1 / 2) * PER_VALUE
    # a column that is as wide or wider than before, or that was no number before, is read as the sample has it
    for before in ["int8", "bool", "object", "datetime64[ns]", "timedelta64[ns]"]:
        same = dataset_construction_bytes(sample, rows=rows, dtypes_before=pd.Series({"two": np.dtype(before)}))
        assert same == narrow, before
    # the frame itself is read as it is
    for before in [pd.Series({"two": np.dtype("int64")}), pd.DataFrame({"two": pd.Categorical(["a"])}).dtypes]:
        assert dataset_construction_bytes(sample, dtypes_before=before) == dataset_construction_bytes(sample)


def test_a_sample_does_not_show_that_a_generator_leaves_a_column_a_category():
    """`AsTypeFeatureGenerator` makes a category column with two values in a thousand rows an int8 column. With
    a third value in the other rows, such as a missing one, it stays a category in the fit. Measured on a
    million rows of 300 such columns: 7.5 GB held, where the columns read as int8 give 6.7 GB. Such a column
    counts as the category it was, with a missing value and none of its values as zero."""
    sample = pd.DataFrame({"two": (np.arange(ROWS) % 2).astype("int8"), "g": np.zeros(ROWS, dtype="uint8")})
    rows = 100_000
    narrow = dataset_construction_bytes(sample, rows=rows)
    for levels, itemsize in [(0, 1), (3, 1), (200, 2), (40_000, 4)]:
        before = pd.Series({"two": pd.CategoricalDtype(np.arange(levels) if levels else None)})
        held = dataset_construction_bytes(sample, rows=rows, dtypes_before=before)
        assert held["frame"] == rows * (itemsize + 1) and held["levels"] == levels * LEVEL
        assert held["pandas"] == rows * (24 + itemsize) and held["pandas_held"] == rows * 8
        assert held["sample"] == rows * 2 * (1 / 2) * PER_VALUE, "no value of the column is zero"
        assert held["dense"] == narrow["dense"] and held["bins"] == narrow["bins"]
    # where the generator does make a number of every such column, the frame holds the wider of the two
    before = pd.Series({"two": pd.CategoricalDtype(np.arange(3))})
    for dtype in ["float64", np.longdouble]:  # a value in the array of LightGBM has 8 bytes at the most
        wide = sample.astype({"two": dtype})
        assert dataset_construction_bytes(wide, rows=rows, dtypes_before=before)["frame"] == rows * (8 + 1)
    # the estimate of 300 such columns is the one of 300 category columns with a missing value
    columns = [f"c{i}" for i in range(300)]
    as_int8 = pd.DataFrame(np.arange(ROWS * 300).reshape(ROWS, 300) % 2, columns=columns).astype("int8")
    as_category = as_int8.astype("category")
    lite = {"num_samples": 1_000_000, "num_features": 300, "dtypes_before": as_category.dtypes}
    read_as_category = LGBModel._estimate_memory_usage_static_lite(**lite, X_sample=as_int8)
    assert read_as_category == LGBModel._estimate_memory_usage_static_lite(**lite, X_sample=as_category)
    assert read_as_category > LGBModel._estimate_memory_usage_static_lite(
        num_samples=1_000_000, num_features=300, X_sample=as_int8, dtypes_before=as_int8.dtypes
    )


def test_a_fit_holds_more_while_the_generator_of_the_model_runs_than_for_the_dataset_of_wide_columns():
    """Measured on 500,000 rows of 600 float64 columns that are zero in all but one of 2,000 rows, with the
    generators TabArena gives a model: 12.0 GB held before LightGBM builds its dataset, five frames of 2.4 GB,
    where the dataset with the three copies of the frame comes to 10.1 GB."""
    assert GENERATOR_FRAMES == 6
    rows = 500_000
    sample = pd.DataFrame(np.zeros((ROWS, 60)), columns=[f"g{i}" for i in range(60)])
    lite = {"num_samples": rows, "num_features": 60, "X_sample": sample}
    held = dataset_construction_bytes(sample, rows=rows, dtypes_before=sample.dtypes)
    dataset = 3 * held["frame"] + held["peak"]
    generator = GENERATOR_FRAMES * rows * 60 * 8
    assert generator > dataset == rows * 60 * (3 * 8 + 8 + 1)
    without = LGBModel._estimate_memory_usage_common(num_features=60, data_mem_usage=0)
    crude = rows * 60 * 4 * (5 + 1 / 4)
    for before in [sample.dtypes, None]:  # without the dtypes before, the frame is the one of the sample
        estimate = LGBModel._estimate_memory_usage_static_lite(**lite, dtypes_before=before)
        assert estimate - without == generator + rows * ROW and generator + rows * ROW > crude
        assert estimate == _from_sample(sample, rows, before)
    # the frame the generator is given counts, not the one it makes
    narrow_before = sample.astype("float32").dtypes
    estimate = LGBModel._estimate_memory_usage_static_lite(**lite, dtypes_before=narrow_before)
    assert estimate - without == dataset + rows * ROW and dataset > GENERATOR_FRAMES * rows * 60 * 4
    # the frames next to the fit are held as they came while the generator runs on the data of the fit
    half = LGBModel._estimate_memory_usage_static_lite(**lite, dtypes_before=sample.dtypes, num_samples_val=rows // 2)
    assert half - without == (GENERATOR_FRAMES + 0.5) * rows * 60 * 8 + 1.5 * rows * ROW


def test_the_levels_of_the_category_columns_are_held_until_the_training_ends():
    """Measured with 20 columns of a million levels on 2 million rows: 2.3 GB held, where the cells are 0.2 GB."""
    levels = 50_000
    codes = np.arange(levels)
    X = pd.DataFrame({"c": pd.Categorical.from_codes(codes, categories=codes)})
    X = X.assign(**{f"g{i}": np.ones(levels, dtype="uint8") for i in range(4)})
    few = X.assign(c=pd.Categorical.from_codes(codes % 100, categories=codes[:100]))
    held, held_few = dataset_construction_bytes(X), dataset_construction_bytes(few)
    assert held["levels"] == levels * LEVEL and held_few["levels"] == 100 * LEVEL
    for num_classes in [2, 30]:  # the dataset is the peak with two classes, the training with thirty
        added = LGBModel._estimate_memory_usage_static(X=X, num_classes=num_classes) - (
            LGBModel._estimate_memory_usage_static(X=few, num_classes=num_classes)
        )
        cells = 2 * (get_approximate_df_mem_usage(X).sum() - get_approximate_df_mem_usage(few).sum())
        steps = 0 if num_classes == 30 else held["peak"] - held_few["peak"]
        assert added == pytest.approx((levels - 100) * LEVEL + cells + steps, abs=2)
    sample = X.iloc[:ROWS]
    lite = LGBModel._estimate_memory_usage_static_lite(num_samples=levels, num_features=5, X_sample=sample)
    assert lite == _from_sample(sample, levels)
    assert dataset_construction_bytes(sample, rows=levels)["levels"] == levels * LEVEL


def test_the_estimate_from_a_sample_reads_the_parameters_and_the_classes():
    X = _ones(columns=4)
    rows = 1_000_000
    default = LGBModel._estimate_memory_usage_static_lite(num_samples=rows, num_features=4, X_sample=X)
    assert default == _from_sample(X, rows)

    def lite(**hyperparameters: object) -> int:
        return LGBModel._estimate_memory_usage_static_lite(
            num_samples=rows, num_features=4, X_sample=X, hyperparameters=hyperparameters
        )

    assert lite(max_bin=1023, histogram_pool_size=0) - lite(histogram_pool_size=0) == rows * 4
    # with eight columns the dataset is the peak with either sample
    eight = {"num_samples": rows, "num_features": 8, "X_sample": _ones(columns=8)}
    fewer = LGBModel._estimate_memory_usage_static_lite(**eight, hyperparameters={"bin_construct_sample_cnt": 50_000})
    assert LGBModel._estimate_memory_usage_static_lite(**eight) - fewer == 150_000 * 8 * PER_VALUE
    # with 30 classes the training is the peak: the copies of the frame, the bins, and the rows with their trees
    held = dataset_construction_bytes(X, rows=rows)
    many = LGBModel._estimate_memory_usage_static_lite(num_samples=rows, num_features=4, X_sample=X, num_classes=30)
    without = LGBModel._estimate_memory_usage_common(num_features=4, data_mem_usage=rows * 4 * 4, num_classes=30)
    crude = rows * 4 * 4 * (5 + 30 / 4)
    training = 3 * held["frame"] + held["bins"] + rows * (ROW + 30 * ROW_PER_TREE)
    assert training > 3 * held["frame"] + held["peak"] + rows * ROW
    assert many - without == pytest.approx(training - crude, abs=2)


def test_without_a_sample_the_estimate_is_the_one_of_the_shape():
    rows = 100_000
    shape_only = LGBModel._estimate_memory_usage_static_lite(num_samples=rows, num_features=30)
    wide = pd.DataFrame(np.ones((ROWS, 30)), columns=[f"g{i}" for i in range(30)])  # float64: more than the shape
    for empty in [None, wide.iloc[:0], wide.iloc[:, :0]]:
        assert LGBModel._estimate_memory_usage_static_lite(num_samples=rows, num_features=30, X_sample=empty) == (
            shape_only
        )
    assert LGBModel._estimate_memory_usage_static_lite(num_samples=rows, num_features=30, X_sample=wide) > shape_only
    # no rows: nothing to take a share of the rows next to the fit of
    for sample in [None, wide]:
        none = LGBModel._estimate_memory_usage_static_lite(num_samples=0, num_features=30, X_sample=sample)
        assert LGBModel._estimate_memory_usage_static_lite(
            num_samples=0, num_features=30, X_sample=sample, num_samples_val=1_000
        ) - none == 1_000 * (ROW + ROW_PER_TREE_IN_PYTHON)


def test_the_model_with_preprocessing_of_its_own_keeps_its_estimate():
    """`PrepLGBModel` doubles its estimate, a factor that was set for the estimate from the shape."""
    from autogluon.tabular.models.tabprep.prep_lgb_model import PrepLGBModel

    shape_only = LGBModel._estimate_memory_usage_static_lite(num_samples=ROWS, num_features=30, num_classes=30)
    assert PrepLGBModel._estimate_memory_usage_static_lite(
        num_samples=ROWS,
        num_features=30,
        num_classes=30,
        X_sample=_ones(),
        dtypes_before=_ones().dtypes,
        metric_in_python=False,
    ) == (2 * shape_only)
    # the frames next to the fit count by their rows, with or without a sample of them
    with_rows = LGBModel._estimate_memory_usage_static_lite(
        num_samples=ROWS, num_features=30, num_classes=30, num_samples_val=50
    )
    for samples in [{}, {"X_sample_next": [(_ones(), 50)]}]:
        assert PrepLGBModel._estimate_memory_usage_static_lite(
            num_samples=ROWS, num_features=30, num_classes=30, X_sample=_ones(), num_samples_val=50, **samples
        ) == (2 * with_rows)
    assert with_rows > shape_only


def test_the_model_with_preprocessing_of_its_own_passes_what_it_knows(tmp_path, monkeypatch):
    """`PrepLGBModel` estimates from the shape its generators give the frame. Its levels, its learning curves
    and the CPUs of the caller reach the estimate as they do for `LGBModel`."""
    from autogluon.tabular.models.tabprep.prep_lgb_model import PrepLGBModel

    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.random((400, 3)), columns=list("abc"))
    y = X["a"] + pd.Series(rng.random(400))
    seen = []
    common = LGBModel._estimate_memory_usage_common.__func__

    def recording(cls, **kwargs):
        seen.append(kwargs)
        return common(cls, **kwargs)

    monkeypatch.setattr(LGBModel, "_estimate_memory_usage_common", classmethod(recording))
    estimates = {}
    for levels in [[0.5], [0.1, 0.5, 0.9]]:
        model = PrepLGBModel(
            path=str(tmp_path / str(len(levels))),
            name="p",
            problem_type="quantile",
            eval_metric="pinball_loss",
            hyperparameters={"ag.quantile_levels": levels},
        )
        model.initialize(X=X, y=y)
        del seen[:]
        estimates[len(levels)] = model.estimate_memory_usage(X=X, y=y, num_cpus=2)
        (kwargs,) = seen
        assert (kwargs["num_quantile_levels"], kwargs["num_cpus"]) == (len(levels), 2)
        assert (kwargs["num_samples"], kwargs["metric_in_python"], kwargs["metric_on_fit_rows"]) == (400, True, False)
        # a keyword of the caller comes first
        del seen[:]
        model.estimate_memory_usage(X=X, y=y, num_cpus=2, num_quantile_levels=7, metric_on_fit_rows=True)
        assert (seen[0]["num_quantile_levels"], seen[0]["metric_on_fit_rows"]) == (7, True)
    # the factor of the Prep model on the two further levels; 400 rows give a tree 20 leaves, and half of
    # them are predicted
    assert estimates[3] - estimates[1] == 2 * (2 * _kept(20) + 2 * 200 * PREDICTED)


def _multiclass(X: pd.DataFrame, tmp_path, eval_metric: str, hyperparameters: dict | None = None) -> LGBModel:
    y = pd.Series(np.arange(len(X)) % 30)
    model = LGBModel(
        path=str(tmp_path),
        name="m",
        problem_type="multiclass",
        eval_metric=eval_metric,
        hyperparameters=hyperparameters,
    )
    model.initialize(X=X, y=y)
    return model


def _rows_only(**kwargs: object) -> int:
    """The estimate of a fit that holds nothing but its rows, without the terms that do not come from them."""
    common = {"num_features": 2, "data_mem_usage": 0, "training_mem_usage": 1, **kwargs}
    return LGBModel._estimate_memory_usage_common(**common) - LGBModel._estimate_memory_usage_common(
        num_features=2, data_mem_usage=0, num_classes=kwargs.get("num_classes", 1)
    )


def test_the_rows_next_to_the_fit_are_counted_where_the_caller_has_them():
    """A fit that is not part of a bag gets its validation data as a frame of its own. Measured on 2 million
    rows of 2 uint8 columns with 10 classes, balanced_accuracy and a validation frame of 4 million rows:
    2.6 GB held, where the estimate from the rows of the fit alone is 1.1 GB. A metric in Python holds 64
    bytes per validation row and tree, and 24 per row of the fit."""
    assert (ROW_PER_TREE_OF_LIGHTGBM, ROW_PER_TREE, ROW_PER_TREE_IN_PYTHON) == (24, 44, 64)
    fit, val = 100_000, 250_000
    for trees, num_classes in [(1, 2), (10, 10)]:
        rows = {"num_samples": fit, "num_classes": num_classes}
        both = (fit + val) * ROW + 1
        assert _rows_only(**rows) == fit * (ROW + trees * ROW_PER_TREE) + 1
        assert _rows_only(**rows, num_samples_val=val) == both + trees * (
            fit * ROW_PER_TREE_OF_LIGHTGBM + val * ROW_PER_TREE_IN_PYTHON
        )
        assert _rows_only(**rows, num_samples_val=val, metric_in_python=False) == both + trees * (
            (fit + val) * ROW_PER_TREE_OF_LIGHTGBM
        )
        # with learning curves the metrics are computed on the rows of the fit too
        assert _rows_only(**rows, num_samples_val=val, metric_on_fit_rows=True) == both + trees * (
            (fit + val) * ROW_PER_TREE_IN_PYTHON
        )
        assert _rows_only(**rows, metric_on_fit_rows=True) == fit * (ROW + trees * ROW_PER_TREE_IN_PYTHON) + 1
        assert _rows_only(**rows, metric_on_fit_rows=True, metric_in_python=False) == (
            fit * (ROW + trees * ROW_PER_TREE_OF_LIGHTGBM) + 1
        )


def test_the_frames_next_to_the_fit_count_with_their_share_of_its_cells():
    """The validation data is a frame with the columns of the data of the fit: the fit holds its copies and its
    binned data, and builds its dataset while the binned data of the fit is held."""
    X = _wide(20_000, share_not_zero=1.0)
    data, held = get_approximate_df_mem_usage(X).sum(), dataset_construction_bytes(X)
    without = LGBModel._estimate_memory_usage_common(num_features=40, data_mem_usage=data)
    crude = data * (5 + 1 / 4)
    for val_rows, test_rows in [(5_000, None), (20_000, None), (20_000, 10_000), (0, 20_000)]:
        frames = {"X_val": X.iloc[:val_rows] if val_rows else None}
        if test_rows:
            frames["X_test"] = X.iloc[:test_rows]
        next_to = val_rows + (test_rows or 0)
        share = next_to / 20_000
        # a dataset next to the fit takes its bins from the one of the fit: its array and its bins, no sample
        next_to_the_fit = held["dense"] + held["bins"]
        assert held["peak"] == next_to_the_fit + held["sample"] and held["sample"] > 0
        construction = (1 + share) * 2 * data + max(held["peak"], held["bins"] + share * next_to_the_fit)
        estimate = LGBModel._estimate_memory_usage_static(X=X, **frames)
        assert estimate - without == pytest.approx(construction + (20_000 + next_to) * ROW - crude, abs=2)
        assert LGBModel._rows_next_to_the_fit(frames) == next_to
    assert LGBModel._rows_next_to_the_fit({}) == 0
    assert LGBModel._estimate_memory_usage_static(X=X, X_val=None) == LGBModel._estimate_memory_usage_static(X=X)
    assert LGBModel._estimate_memory_usage_static(X=X.iloc[:0], X_val=X) > 0  # no rows to take a share of
    # while it trains: the copies and the binned data of both
    many = LGBModel._estimate_memory_usage_static(X=X, X_val=X, num_classes=300, metric_in_python=False)
    without = LGBModel._estimate_memory_usage_common(num_features=40, data_mem_usage=data, num_classes=300)
    training = 2 * (2 * data + held["bins"]) + 2 * 20_000 * (ROW + 300 * ROW_PER_TREE_OF_LIGHTGBM)
    assert many - without == pytest.approx(training - data * (5 + 300 / 4), abs=2)
    # the same from a sample: three copies of each frame
    sample = X.iloc[:ROWS]
    lite = {"num_samples": 20_000, "num_features": 40, "X_sample": sample, "num_classes": 300}
    sampled = dataset_construction_bytes(sample, rows=20_000)
    many = LGBModel._estimate_memory_usage_static_lite(**lite, num_samples_val=20_000, metric_in_python=False)
    without = LGBModel._estimate_memory_usage_common(num_features=40, data_mem_usage=20_000 * 40 * 4, num_classes=300)
    training = 2 * (3 * sampled["frame"] + sampled["bins"]) + 2 * 20_000 * (ROW + 300 * ROW_PER_TREE_OF_LIGHTGBM)
    assert many - without == pytest.approx(training - 20_000 * 40 * 4 * (5 + 300 / 4), abs=2)
    # and from the shape alone
    shape = {"num_samples": 20_000, "num_features": 40, "num_classes": 300, "metric_in_python": False}
    cells = 20_000 * 40
    training = 2 * (3 * cells * 4 + cells) + 2 * 20_000 * (ROW + 300 * ROW_PER_TREE_OF_LIGHTGBM)
    assert LGBModel._estimate_memory_usage_static_lite(**shape, num_samples_val=20_000) - without == pytest.approx(
        training - cells * 4 * (5 + 300 / 4), abs=2
    )
    assert LGBModel._estimate_memory_usage_static_lite(**shape, num_samples_val=None) == (
        LGBModel._estimate_memory_usage_static_lite(**shape)
    )


def test_the_datasets_next_to_the_fit_are_built_while_the_binned_data_of_the_fit_is_held():
    """With more rows next to the fit than it has itself, their datasets are the peak of the construction: the
    largest of the three steps of a dataset without a sample, for their share of the rows, on top of the
    binned data of the fit."""
    held = {"peak": 10, "bins": 4, "raw": 1, "pandas": 7, "dense": 3, "pandas_held": 2, "sample": 9, "levels": 0}
    cells = LGBModel._cell_terms
    assert cells(held, frames=100, val_share=0) == {"construction_mem_usage": 110, "training_mem_usage": 105}
    # the array and the bins of the frames next to the fit: 3 + (4 + 1), three times
    assert cells(held, frames=100, val_share=3) == {
        "construction_mem_usage": 100 + (4 + 1) + 3 * 8,
        "training_mem_usage": 100 + 4 * (4 + 1),
    }
    # a small share leaves the dataset of the fit as the peak
    assert cells(held, frames=100, val_share=0.5)["construction_mem_usage"] == 110
    # the codes in pandas, and the array with what pandas still holds
    assert cells({**held, "pandas": 20}, frames=100, val_share=3)["construction_mem_usage"] == 100 + 5 + 3 * 20
    assert cells({**held, "pandas_held": 9}, frames=100, val_share=3)["construction_mem_usage"] == 100 + 5 + 3 * 12
    # on a frame: validation data of five times the rows of the fit (the sample of the fit is 18 bytes a value)
    X = _wide(20_000, share_not_zero=1.0)
    data, real = get_approximate_df_mem_usage(X).sum(), dataset_construction_bytes(X)
    next_to_the_fit = real["bins"] + 5 * (real["dense"] + real["bins"])
    assert next_to_the_fit > real["peak"]
    without = LGBModel._estimate_memory_usage_common(num_features=40, data_mem_usage=data)
    estimate = LGBModel._estimate_memory_usage_static(X=X, X_val=pd.concat([X] * 5), metric_in_python=False)
    crude = data * (5 + 1 / 4)
    assert estimate - without == pytest.approx(6 * 2 * data + next_to_the_fit + 120_000 * ROW - crude, abs=2)


@pytest.mark.parametrize("generator", [{}, GENERATOR], ids=["frame", "sample"])
def test_a_keyword_of_the_caller_comes_before_what_the_model_knows(tmp_path, generator):
    rows = 100_000
    X = pd.DataFrame((np.arange(rows * 2).reshape(rows, 2) % 3 + 1).astype("uint8"), columns=["a", "b"])
    y = pd.Series(np.arange(rows) % 30)
    model = _multiclass(X, tmp_path, "log_loss", generator)
    assert model._estimate_memory_usage_static_kwargs()["metric_in_python"] is False
    estimate = model.estimate_memory_usage(X=X, y=y)
    assert model.estimate_memory_usage(X=X, y=y, metric_in_python=False) == estimate
    in_python = model.estimate_memory_usage(X=X, y=y, metric_in_python=True)
    assert in_python - estimate == rows * 30 * (ROW_PER_TREE - ROW_PER_TREE_OF_LIGHTGBM)
    with_levels = model.estimate_memory_usage(X=X, y=y, num_quantile_levels=2, num_cpus=3)
    # the rows, three threads, the trees of a second level with the 30 trees of an iteration, and the
    # predictions of two levels for half of the rows
    assert with_levels - estimate == (
        rows * (RENEWAL + 3 * RENEWAL_PER_THREAD) + 30 * KEPT + 2 * (rows // 2) * PREDICTED
    )


@pytest.mark.parametrize("generator", [{}, GENERATOR], ids=["frame", "sample"])
def test_a_fit_passes_its_validation_data_to_the_estimate(tmp_path, monkeypatch, generator):
    rows = 5_000
    X = pd.DataFrame((np.arange(rows * 2).reshape(rows, 2) % 3 + 1).astype("uint8"), columns=["a", "b"])
    y = pd.Series(np.arange(rows) % 30)
    model = _multiclass(X, tmp_path, "balanced_accuracy", dict(generator))
    seen = {}
    name = "_estimate_memory_usage_static_lite" if generator else "_estimate_memory_usage_static"
    static = getattr(LGBModel, name).__func__

    def recording(cls, **kwargs):
        seen.update(kwargs)
        return static(cls, **kwargs)

    monkeypatch.setattr(LGBModel, name, classmethod(recording))
    alone = model.estimate_memory_usage(X=X, y=y)
    with_val = model.estimate_memory_usage(X=X, y=y, X_val=X.iloc[:3_000], y_val=y.iloc[:3_000])
    if generator:
        assert seen["num_samples_val"] == 3_000
        ((sample, rows_of_frame),) = seen["X_sample_next"]
        assert (sample.shape, rows_of_frame, list(sample.columns)) == ((1_000, 2), 3_000, ["a", "b"])
    else:
        assert len(seen["X_val"]) == 3_000
    # a row of the fit holds less per tree where the validation rows are known, and a validation row more
    per_tree = rows * (ROW_PER_TREE_OF_LIGHTGBM - ROW_PER_TREE) + 3_000 * ROW_PER_TREE_IN_PYTHON
    # the copies of the frame, three of its cells from a sample and two of the frame as it is, and the bins
    copies = 3 * rows * 2 if generator else 2 * get_approximate_df_mem_usage(X).sum()
    cells = 3_000 / rows * (copies + rows * 2)
    assert with_val - alone == pytest.approx(3_000 * ROW + 30 * per_tree + cells, abs=2)
    both = model.estimate_memory_usage(X=X, y=y, X_val=X.iloc[:3_000], X_test=X.iloc[:1_000])
    assert both - with_val == pytest.approx(1_000 * ROW + 30 * 1_000 * ROW_PER_TREE_IN_PYTHON + cells / 3, abs=2)


def test_a_metric_of_lightgbm_holds_less_per_row_and_tree_than_one_computed_in_python():
    """Measured on 5 million rows of 2 uint8 columns and 30 classes with log_loss, which LightGBM computes:
    2.7 GB. A metric in Python holds copies of the predictions, 44 bytes per row and tree against 24."""
    rows = 100_000
    X = pd.DataFrame(np.ones((rows, 2), dtype="uint8"), columns=["a", "b"])
    saved = rows * 30 * (ROW_PER_TREE - ROW_PER_TREE_OF_LIGHTGBM)
    in_python = LGBModel._estimate_memory_usage_static(X=X, num_classes=30)
    assert LGBModel._estimate_memory_usage_static(X=X, num_classes=30, metric_in_python=True) == in_python
    assert in_python - LGBModel._estimate_memory_usage_static(X=X, num_classes=30, metric_in_python=False) == saved
    lite = {"num_samples": rows, "num_features": 2, "num_classes": 30}
    for sample in [None, X.iloc[:ROWS]]:
        lite_in_python = LGBModel._estimate_memory_usage_static_lite(**lite, X_sample=sample)
        assert lite_in_python - LGBModel._estimate_memory_usage_static_lite(
            **lite, X_sample=sample, metric_in_python=False
        ) == (saved)
    # one tree per iteration: the difference is the one of the rows, where the training is the peak
    common = {"num_features": 2, "data_mem_usage": 0, "num_samples": rows, "training_mem_usage": 1}
    assert LGBModel._estimate_memory_usage_common(**common) - LGBModel._estimate_memory_usage_common(
        **common, metric_in_python=False
    ) == rows * (ROW_PER_TREE - ROW_PER_TREE_OF_LIGHTGBM)


@pytest.mark.parametrize(
    ("eval_metric", "extra", "in_python"),
    [
        ("log_loss", {}, False),
        ("accuracy", {}, False),
        ("balanced_accuracy", {}, True),
        ("log_loss", {"ag.generate_curves": True}, True),
        ("log_loss", {"ag.generate_curves": False}, False),
    ],
)
@pytest.mark.parametrize("generator", [{}, GENERATOR], ids=["frame", "sample"])
def test_an_initialized_model_estimates_with_where_its_metric_is_computed(
    tmp_path, monkeypatch, eval_metric, extra, in_python, generator
):
    """The model knows its metric, a static call does not: the model passes on whether LightGBM computes it,
    and whether it is computed on the rows of the fit too (learning curves), on the path with the frame and on
    the one with a sample of it."""
    rows = 100_000
    X = pd.DataFrame((np.arange(rows * 2).reshape(rows, 2) % 3 + 1).astype("uint8"), columns=["a", "b"])
    model = _multiclass(X, tmp_path, eval_metric, {**extra, **generator})
    curves = extra.get("ag.generate_curves", False)
    assert model._metric_in_python() is in_python
    assert model._estimate_memory_usage_static_kwargs() == {
        "metric_in_python": in_python,
        "metric_on_fit_rows": curves,
        "num_quantile_levels": 0,
        "soft_labels": False,
        "num_cpus": None,
    }
    seen = {}
    name = "_estimate_memory_usage_static_lite" if generator else "_estimate_memory_usage_static"
    static = getattr(LGBModel, name).__func__

    def recording(cls, **kwargs):
        seen.update(kwargs)
        return static(cls, **kwargs)

    monkeypatch.setattr(LGBModel, name, classmethod(recording))
    estimate = model.estimate_memory_usage(X=X, y=pd.Series(np.arange(rows) % 30))
    assert seen["metric_in_python"] is in_python and seen["num_classes"] == 30
    assert seen["metric_on_fit_rows"] is curves
    per_tree = ROW_PER_TREE_IN_PYTHON if curves else ROW_PER_TREE if in_python else ROW_PER_TREE_OF_LIGHTGBM
    assert seen.pop("num_quantile_levels") == 0
    seen.pop("metric_in_python"), seen.pop("metric_on_fit_rows")
    # a static call that knows neither counts a metric in Python on the validation rows
    assert static(LGBModel, **seen) - estimate == rows * 30 * (ROW_PER_TREE - per_tree)


def test_a_model_without_a_metric_of_lightgbm_for_its_problem_counts_the_metric_in_python(tmp_path):
    X = _frame(**_narrow("uint8", n=3))
    y = pd.Series(np.arange(ROWS) % 2)
    for problem_type, eval_metric, in_python in [
        ("binary", "roc_auc", False),
        ("binary", "f1", True),
        ("regression", "root_mean_squared_error", False),
        ("regression", "r2", True),
    ]:
        model = LGBModel(path=str(tmp_path), name="m", problem_type=problem_type, eval_metric=eval_metric)
        model.initialize(X=X, y=y)
        assert model._metric_in_python() is in_python, (problem_type, eval_metric)
    # the metric a fit stops on is the one it computes at every iteration, not the one the model is scored with
    for eval_metric, stopping_metric, in_python in [("f1", "log_loss", False), ("roc_auc", "f1", True)]:
        model = LGBModel(
            path=str(tmp_path),
            name="m",
            problem_type="binary",
            eval_metric=eval_metric,
            hyperparameters={"ag.stopping_metric": stopping_metric},
        )
        model.initialize(X=X, y=y)
        assert (model.eval_metric.name, model.stopping_metric.name) == (eval_metric, stopping_metric)
        assert model._metric_in_python() is in_python, (eval_metric, stopping_metric)
    model.stopping_metric = None  # a model that does not know its metric counts the case that holds more
    assert model._metric_in_python() is True


@pytest.mark.parametrize("generator", [{}, GENERATOR], ids=["frame", "sample"])
def test_a_fit_that_renews_its_leaves_holds_more_per_row_and_thread(tmp_path, monkeypatch, generator):
    """For a quantile objective LightGBM renews the leaf outputs of each tree from the residuals of the rows of
    its leaves, in a buffer per thread that glibc keeps. Measured with LightGBM alone above a regression fit, in
    bytes per row in two sets of runs: 75 and 46 to 55 with 8 threads, 121 and 66 to 80 with 16, 281 and 102 to
    165 with 32, where the terms count 96, 160 and 288. A fit for quantiles keeps a booster per level. The model
    passes the number of its levels on, and the caller the CPUs of the fit."""
    assert (RENEWAL, RENEWAL_PER_THREAD, lgb_model._LEAF_RENEWAL_BYTES_PER_THREAD_MAX) == (32, 8, 64 * 2**20)
    assert [RENEWAL + threads * RENEWAL_PER_THREAD for threads in (1, 8, 16, 32)] == [40, 96, 160, 288]
    monkeypatch.setattr(lgb_model.ResourceManager, "get_cpu_count", staticmethod(lambda: 6))
    fit, val = 100_000, 20_000

    def more(**kwargs: object) -> int:
        return _rows_only(num_samples=fit, num_samples_val=val, **kwargs) - (
            _rows_only(num_samples=fit, num_samples_val=val)
        )

    rows = RENEWAL * (fit + val)
    # a fit for quantiles: the rows, and the predictions of a level for the rows next to the fit
    one_level = rows + val * PREDICTED
    for levels in [1, 3, 19]:
        assert more(num_quantile_levels=levels, num_cpus=4) == rows + 4 * RENEWAL_PER_THREAD * fit + (
            (levels - 1) * KEPT + levels * val * PREDICTED
        )
    assert more(num_quantile_levels=0, num_cpus=4) == 0 == more(num_cpus=4)

    def no_rows(**kwargs: object) -> int:
        return LGBModel._estimate_memory_usage_common(num_features=0, data_mem_usage=0, num_cpus=1, **kwargs)

    overhead = no_rows() - BOOSTER
    assert overhead == 50e6
    for levels in [0, 1, 2, 19]:  # a booster per level
        assert no_rows(num_quantile_levels=levels) == overhead + BOOSTER + (max(levels, 1) - 1) * KEPT
    # a tree of a level has no more leaves than the rows of the fit give it
    wide_trees = {"num_leaves": 1024}

    def trees(num_samples: int, **hyperparameters: object) -> int:
        common = {"num_features": 0, "data_mem_usage": 0, "num_cpus": 1, "num_samples": num_samples}
        hyperparameters = {**wide_trees, **hyperparameters}
        levels = {
            levels: LGBModel._estimate_memory_usage_common(
                **common, num_quantile_levels=levels, hyperparameters=hyperparameters
            )
            for levels in (1, 3)
        }
        # the trees of two further levels, without the predictions of these levels for half of the rows
        return levels[3] - levels[1] - 2 * (num_samples // 2) * PREDICTED

    assert no_rows(num_quantile_levels=3, hyperparameters=wide_trees) == (
        overhead + _model(leaves=1024) + 2 * _kept(1024)
    )
    assert trees(1_000_000) == 2 * _kept(1024)
    assert trees(1_000) == 2 * _kept(1_000 // 20), "20 rows per leaf, the default of LightGBM"
    assert trees(1_000, min_child_samples=5) == trees(1_000, min_data_in_leaf=5) == 2 * _kept(200)
    assert trees(1_000, min_data_in_leaf=5, min_child_samples=500) == 2 * _kept(200), "the name before its alias"
    for one_row_per_leaf in [0, 1, -3, "auto", None, float("nan")]:
        assert trees(1_000, min_data_in_leaf=one_row_per_leaf) == 2 * _kept(1_000), one_row_per_leaf
    assert trees(10) == 2 * _kept(1), "a tree has a leaf"
    assert trees(1_000, num_leaves=-1) == 2 * _kept(1), "a tree has a leaf"
    assert trees(1_019) == 2 * _kept(50), "whole leaves"
    # of several names that are set, the one LightGBM reads: the parameter, the shortest alias, the alphabet
    order = ["min_data_in_leaf", "min_data", "min_samples_leaf", "min_child_samples", "min_data_per_leaf"]
    for position, first in enumerate(order):
        for later in order[position + 1 :]:
            assert LGBModel._min_data_in_leaf({later: 1_000, first: 7}) == 7, (first, later)
            assert LGBModel._min_data_in_leaf({first: 7, later: 1_000}) == 7, (first, later)
    # the rows of the fit give a tree its leaves, not the rows next to it
    with_val = {"num_features": 0, "data_mem_usage": 0, "num_cpus": 1, "num_samples": 1_000, "num_samples_val": 3_000}
    assert LGBModel._estimate_memory_usage_common(
        **with_val, num_quantile_levels=3, hyperparameters=wide_trees
    ) - LGBModel._estimate_memory_usage_common(**with_val, num_quantile_levels=1, hyperparameters=wide_trees) == (
        2 * _kept(50) + 2 * 3_000 * PREDICTED
    )
    assert trees(1_000, num_boost_round=100) == 2 * _kept(50, rounds=100)
    # the threads: `num_threads`, else the CPUs of the fit, else those of the machine
    per_thread = RENEWAL_PER_THREAD * fit
    assert more(num_quantile_levels=1, num_cpus=1) == one_level + per_thread
    assert more(num_quantile_levels=1, num_cpus=8, hyperparameters={"num_threads": 2}) == one_level + 2 * per_thread
    for unknown in [{}, {"num_cpus": None}, {"num_cpus": 0}, {"num_cpus": "auto"}, {"num_cpus": True}]:
        assert more(num_quantile_levels=1, **unknown) == one_level + 6 * per_thread, unknown
    # LightGBM reads a `num_threads` of 0 or below as every CPU, whatever the CPUs of the fit are
    for every_cpu in [0, -1, np.int64(0), -1.0]:
        hyperparameters = {"num_threads": every_cpu}
        assert more(num_quantile_levels=1, num_cpus=8, hyperparameters=hyperparameters) == one_level + 6 * per_thread
        assert more(num_quantile_levels=1, num_cpus=2, hyperparameters=hyperparameters) == one_level + 6 * per_thread
    for not_set in [None, "auto", True, float("nan"), float("inf"), 10**400, -(10**400)]:
        hyperparameters = {"num_threads": not_set}
        assert more(num_quantile_levels=1, num_cpus=8, hyperparameters=hyperparameters) == one_level + 8 * per_thread
    for no_count in [float("nan"), float("inf"), -float("inf"), 10**400]:
        assert more(num_quantile_levels=1, num_cpus=no_count) == one_level + 6 * per_thread
    # an int that numpy does not take as a number is a count where a float holds it
    assert lgb_model._is_count(2**64) and lgb_model._is_count(-(2**70)) and not lgb_model._is_count(10**400)
    for many in [2**64, 10**30]:
        assert more(num_quantile_levels=1, num_cpus=many) == one_level + 31 * per_thread, (
            "one thread per leaf at the most"
        )
        assert more(num_quantile_levels=1, hyperparameters={"num_threads": many}) == one_level + 31 * per_thread
    assert LGBModel._num_threads({"num_threads": np.int64(5)}, 8) == 5 and LGBModel._num_threads({}, 8.0) == 8
    # a tree has no more leaves to renew than `num_leaves`, one per thread at the most
    assert more(num_quantile_levels=1, num_cpus=64) == one_level + 31 * per_thread
    few_leaves = more(num_quantile_levels=1, num_cpus=64, hyperparameters={"num_leaves": 4}) - (
        more(hyperparameters={"num_leaves": 4})
    )
    assert few_leaves == one_level + 4 * per_thread
    for no_leaf in [1, 0, -5]:  # a tree has a leaf
        hyperparameters = {"num_leaves": no_leaf}
        assert more(num_quantile_levels=1, num_cpus=64, hyperparameters=hyperparameters) - (
            more(hyperparameters=hyperparameters)
        ) == (one_level + per_thread)
    # glibc keeps no more than 64 MiB per thread
    large = 10_000_000
    kept = _rows_only(num_samples=large, num_quantile_levels=1, num_cpus=8) - _rows_only(num_samples=large)
    threads = kept - RENEWAL * large - (large // 2) * PREDICTED
    assert threads == 8 * 64 * 2**20 < 8 * RENEWAL_PER_THREAD * large
    # the objectives that renew the leaves of a regression
    names = {"quantile", "regression_l1", "l1", "mean_absolute_error", "mae", "mape", "mean_absolute_percentage_error"}
    assert lgb_model._OBJECTIVES_THAT_RENEW_LEAVES == names
    for objective in sorted(names):
        assert more(num_cpus=4, hyperparameters={"objective": objective}) == rows + 4 * per_thread, objective
    # LightGBM reads a name in lower case and without the blanks after it; with a blank before it, it trains
    # a plain regression
    for objective in ["MAE", "L1", "Quantile", "MAPE", "l1 ", "l1\n", "Regression_L1  "]:
        assert more(num_cpus=4, hyperparameters={"objective": objective}) == rows + 4 * per_thread, objective
    for objective in ["regression", "l2", "huber", "REGRESSION", "l1x", " l1", "\tmape", None, ["l1"]]:
        assert more(num_cpus=4, hyperparameters={"objective": objective}) == 0, objective
    # a function as the objective is computed in Python, on copies of the scores of the rows of the fit
    assert more(num_cpus=4, hyperparameters={"objective": lambda preds, train_data: None}) == fit * PYTHON_OBJECTIVE

    X = pd.DataFrame((np.arange(fit * 2).reshape(fit, 2) % 3 + 1).astype("uint8"), columns=["a", "b"])
    y = pd.Series(np.linspace(0, 1, fit))
    regression = LGBModel(path=str(tmp_path / "r"), name="r", problem_type="regression", hyperparameters=generator)
    regression.initialize(X=X, y=y)
    assert regression._estimate_memory_usage_static_kwargs()["num_quantile_levels"] == 0
    estimates = {0: regression.estimate_memory_usage(X=X, y=y)}
    assert regression.estimate_memory_usage(X=X, y=y, num_cpus=4) == estimates[0]
    for levels in [1, 3, 19]:
        hyperparameters = {"ag.quantile_levels": [round(q, 3) for q in np.linspace(0.05, 0.95, levels)], **generator}
        model = LGBModel(
            path=str(tmp_path / str(levels)),
            name="q",
            problem_type="quantile",
            eval_metric="pinball_loss",
            hyperparameters=hyperparameters,
        )
        model.initialize(X=X, y=y)
        assert model._estimate_memory_usage_static_kwargs() == {
            "metric_in_python": False,
            "metric_on_fit_rows": False,
            "num_quantile_levels": levels,
            "soft_labels": False,
            "num_cpus": None,
        }
        estimates[levels] = model.estimate_memory_usage(X=X, y=y, num_cpus=4)
        assert estimates[levels] - estimates[0] == fit * (RENEWAL + 4 * RENEWAL_PER_THREAD) + (
            (levels - 1) * KEPT + levels * (fit // 2) * PREDICTED
        )
        # without the CPUs of the fit, those of the machine
        assert model.estimate_memory_usage(X=X, y=y) - estimates[levels] == 2 * per_thread
    # the levels of a model can be an array, as a predictor passes them
    for levels in [np.array([0.1, 0.5, 0.9]), [0.1, 0.5, 0.9], (0.1, 0.5, 0.9), np.array([]), None]:
        model = LGBModel(path=str(tmp_path / "a"), name="a", problem_type="quantile", eval_metric="pinball_loss")
        model.quantile_levels = levels
        assert model._num_quantile_levels() == (0 if levels is None else len(levels))
        model.problem_type = "regression"
        assert model._num_quantile_levels() == 0
    # a static call without the levels is the one of a regression
    for static in [
        lambda **kwargs: LGBModel._estimate_memory_usage_static(X=X, **kwargs),
        lambda **kwargs: LGBModel._estimate_memory_usage_static_lite(num_samples=fit, num_features=2, **kwargs),
        lambda **kwargs: LGBModel._estimate_memory_usage_static_lite(
            num_samples=fit, num_features=2, X_sample=X.iloc[:ROWS], **kwargs
        ),
    ]:
        assert static(num_quantile_levels=None) == static(problem_type="regression") == static() == static(num_cpus=4)
        nine = fit * (RENEWAL + 6 * RENEWAL_PER_THREAD) + 8 * KEPT + 9 * (fit // 2) * PREDICTED
        assert static(num_quantile_levels=9) - static() == nine
        assert static(num_quantile_levels=9) - static(num_quantile_levels=9, num_cpus=4) == 2 * per_thread
        # a quantile problem without the number of its levels counts nine of them
        assert lgb_model._QUANTILE_LEVELS_UNKNOWN == 9
        for unknown in [{}, {"num_quantile_levels": None}]:
            assert static(problem_type="quantile", **unknown) == static(num_quantile_levels=9)
        assert static(problem_type="quantile", num_quantile_levels=2) == static(num_quantile_levels=2)
        assert static(problem_type="quantile", num_quantile_levels=0) == static(num_quantile_levels=-3) == static()


def test_a_fit_for_quantiles_counts_the_predictions_of_the_rows_next_to_it():
    """After its training a fold of a bag predicts its validation rows and is scored on them. Measured in the
    fold workers of bags of 9 to 99 levels: 39 to 40 bytes per validation row and level above what the fold
    holds when the prediction starts, where a bag of 99 levels and 2 folds held 7.6 times its estimate without
    the term."""
    assert PREDICTED == 40

    def estimate(**kwargs: object) -> int:
        return LGBModel._estimate_memory_usage_common(num_features=2, data_mem_usage=0, num_cpus=1, **kwargs)

    def predictions(levels: int, **kwargs: object) -> int:
        """What a fit of `levels` levels counts above one of a level, without the trees of the further levels."""
        return (
            estimate(num_quantile_levels=levels, **kwargs)
            - estimate(num_quantile_levels=1, **kwargs)
            - ((levels - 1) * KEPT)
        )

    fit, val = 100_000, 30_000
    for levels in [2, 9, 99]:
        # the rows next to the fit where the caller has them, else half of the rows, which is the most a bag
        # holds out of them
        assert predictions(levels, num_samples=fit, num_samples_val=val) == (levels - 1) * val * PREDICTED
        assert predictions(levels, num_samples=fit) == (levels - 1) * (fit // 2) * PREDICTED
        assert predictions(levels, num_samples=fit, num_samples_val=0) == (levels - 1) * (fit // 2) * PREDICTED
        assert predictions(levels, num_samples=fit + 1) == (levels - 1) * (fit // 2) * PREDICTED, "whole rows"
        assert predictions(levels) == 0, "no rows"
    # one level counts its predictions too, and a fit that is not for quantiles counts none
    one = estimate(num_quantile_levels=1, num_samples=fit, num_samples_val=val, hyperparameters={"objective": "l1"})
    none = estimate(num_quantile_levels=0, num_samples=fit, num_samples_val=val, hyperparameters={"objective": "l1"})
    assert one - none == val * PREDICTED
    assert estimate(num_quantile_levels=-2, num_samples=fit, num_samples_val=val) == estimate(
        num_samples=fit, num_samples_val=val
    )
    # the predictions come after the training and on top of what it holds: the term is added to the largest
    # of the terms of the data, whichever that is
    for data in [{"data_mem_usage": 10**9}, {"construction_mem_usage": 10**9}, {"training_mem_usage": 10**9}]:
        kwargs = {"num_features": 2, "num_cpus": 1, "num_samples": fit, "num_samples_val": val, "data_mem_usage": 0}
        kwargs.update(data)
        with_levels = LGBModel._estimate_memory_usage_common(**kwargs, num_quantile_levels=2)
        one_level = LGBModel._estimate_memory_usage_common(**kwargs, num_quantile_levels=1)
        assert with_levels - one_level == KEPT + val * PREDICTED, data


def test_a_fit_estimates_with_its_validation_data_and_its_cpus(tmp_path, monkeypatch):
    """A fit checks its memory with the arguments it was given: the validation frame, and the CPUs it trains
    with."""
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.random((600, 3)), columns=list("abc"))
    y = X["a"] + pd.Series(rng.random(600))
    seen = []
    static = LGBModel._estimate_memory_usage_static.__func__

    def recording(cls, **kwargs):
        seen.append(kwargs)
        return static(cls, **kwargs)

    monkeypatch.setattr(LGBModel, "_estimate_memory_usage_static", classmethod(recording))
    model = LGBModel(
        path=str(tmp_path),
        name="q",
        problem_type="quantile",
        eval_metric="pinball_loss",
        hyperparameters={"ag.quantile_levels": [0.25, 0.75], "num_boost_round": 5},
    )
    trained_with = []
    train = lgb_model.train_lgb_model

    def training(**kwargs):
        trained_with.append(kwargs["params"]["num_threads"])
        return train(**kwargs)

    monkeypatch.setattr(lgb_model, "train_lgb_model", training)
    model.fit(X=X.iloc[:500], y=y.iloc[:500], X_val=X.iloc[500:], y_val=y.iloc[500:])
    (kwargs,) = seen
    assert kwargs["X"].shape == (500, 3) and kwargs["X_val"].shape == (100, 3)
    assert (kwargs["num_quantile_levels"], kwargs["problem_type"]) == (2, "quantile")
    assert [kwargs["num_cpus"]] == trained_with and kwargs["num_cpus"] >= 1
    assert model._memory_usage_estimate == static(LGBModel, **kwargs)
    threads = min(kwargs["num_cpus"], 31)  # no more threads than leaves
    one_thread = static(LGBModel, **{**kwargs, "num_cpus": 1})
    assert model._memory_usage_estimate - one_thread == (threads - 1) * RENEWAL_PER_THREAD * 500
    assert model.predict(X.iloc[500:]).shape == (100, 2)


def test_a_call_that_leaves_out_what_a_model_knows_is_estimated_for_the_case_that_holds_more():
    """The public static estimate and the estimate of a bag in distributed mode pass the problem type and no
    metric, and the Prep models pass the frames next to the fit and not their rows."""
    unknown = {
        "metric_in_python": True,
        "metric_on_fit_rows": False,
        "num_quantile_levels": 0,
        "soft_labels": False,
        "num_cpus": None,
    }
    assert LGBModel._what_a_model_knows({}) == unknown
    assert LGBModel._what_a_model_knows(
        {"metric_in_python": None, "metric_on_fit_rows": None, "num_quantile_levels": None, "problem_type": "quantile"}
    ) == {**unknown, "num_quantile_levels": 9}
    assert LGBModel._what_a_model_knows(
        {
            "metric_in_python": False,
            "metric_on_fit_rows": True,
            "num_quantile_levels": 3,
            "problem_type": "quantile",
            "num_cpus": 4,
        }
    ) == {**unknown, "metric_in_python": False, "metric_on_fit_rows": True, "num_quantile_levels": 3, "num_cpus": 4}
    # a softclass problem has soft labels, where the caller does not say otherwise
    assert LGBModel._what_a_model_knows({"problem_type": "softclass"}) == {**unknown, "soft_labels": True}
    assert LGBModel._what_a_model_knows({"problem_type": "softclass", "soft_labels": None})["soft_labels"] is True
    assert LGBModel._what_a_model_knows({"problem_type": "softclass", "soft_labels": False})["soft_labels"] is False
    assert LGBModel._what_a_model_knows({"problem_type": "multiclass", "soft_labels": 1})["soft_labels"] is True
    fit = 100_000
    X = pd.DataFrame(np.ones((fit, 2), dtype="uint8"), columns=["a", "b"])
    y = pd.Series(np.linspace(0, 1, fit))
    for static in [
        lambda **kwargs: LGBModel._estimate_memory_usage_static(X=X, **kwargs),
        lambda **kwargs: LGBModel._estimate_memory_usage_static_lite(num_samples=fit, num_features=2, **kwargs),
        lambda **kwargs: LGBModel._estimate_memory_usage_static_lite(
            num_samples=fit, num_features=2, X_sample=X.iloc[:ROWS], **kwargs
        ),
    ]:
        assert static(metric_in_python=None) == static(metric_in_python=True) == static()
        # 20 bytes per row and tree less, with the 30 trees of an iteration
        assert static(num_classes=30) - static(num_classes=30, metric_in_python=False) == fit * 30 * (44 - 24)
    public = LGBModel.estimate_memory_usage_static(X=X, y=y, problem_type="quantile", num_cpus=4)
    assert public - LGBModel.estimate_memory_usage_static(X=X, y=y, problem_type="regression") == (
        fit * (RENEWAL + 4 * RENEWAL_PER_THREAD) + 8 * KEPT + 9 * (fit // 2) * PREDICTED
    )
    # the frames next to the fit in place of their rows, as the Prep models pass them
    for lite in [
        lambda **kwargs: LGBModel._estimate_memory_usage_static_lite(num_samples=fit, num_features=2, **kwargs),
        lambda **kwargs: LGBModel._estimate_memory_usage_static_lite(
            num_samples=fit, num_features=2, X_sample=X.iloc[:ROWS], **kwargs
        ),
    ]:
        rows = lite(num_samples_val=30_000)
        assert lite(X_val=X.iloc[:30_000]) == lite(X_val=X.iloc[:10_000], X_test=X.iloc[:20_000]) == rows
        assert lite(X_val=None, num_samples_val=None) == lite()
        # the rows of the caller count before the frames
        assert lite(X_val=X, num_samples_val=30_000) == rows
        assert lite(X_val=X, num_samples_val=0) == lite()


def test_the_core_passes_nothing_for_a_model_that_names_nothing():
    from autogluon.core.models import AbstractModel

    assert AbstractModel._estimate_memory_usage_static_kwargs(object()) == {}


def test_the_boosters_of_the_quantile_levels_train_on_one_dataset(monkeypatch):
    """A fit for quantiles trains one booster per level. Each one got a deep copy of the datasets, with the
    frames in them, and built its own: measured on 2 million rows of 5 uint8 columns with sample weights and
    19 levels, 223 bytes per row were held where a regression fit holds 104, more with more levels. The boosters
    train on the datasets they are given, which are built once, and predict what they predicted."""
    import lightgbm as lgb

    from autogluon.tabular.models.lgb.lgb_utils import QuantileBooster, construct_dataset

    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.random((500, 4)), columns=list("abcd"))
    y = X["a"] * 2 + pd.Series(rng.random(500))
    levels = [0.1, 0.5, 0.9]

    def arguments() -> dict:
        train = construct_dataset(X, y)
        val = construct_dataset(X.iloc[:100], y.iloc[:100], reference=train)
        return {
            "params": {"objective": "quantile", "verbose": -1, "num_threads": 1, "seed": 0, "min_data_in_leaf": 5},
            "train_set": train,
            "num_boost_round": 20,
            "valid_sets": [val],
            "valid_names": ["valid_set"],
        }

    built = []
    construct = lgb.Dataset.construct

    def recording(self):
        if self._handle is None:
            built.append(self)
        return construct(self)

    monkeypatch.setattr(lgb.Dataset, "construct", recording)
    given = arguments()
    booster = QuantileBooster(quantile_levels=levels)
    kept_while_training, alive_while_training, trained = [], [], []
    train = lgb.train

    def training(**kwargs):
        gc.collect()
        kept_while_training.append(len(booster.model_dict))
        alive_while_training.append(sum(reference() is not None for reference in trained))
        of_the_level = train(**kwargs)
        trained.append(weakref.ref(of_the_level))
        return of_the_level

    monkeypatch.setattr(lgb, "train", training)
    assert booster.fit(**given) is booster
    monkeypatch.setattr(lgb, "train", train)
    # no booster of a level is held while another level trains: they are built when all are trained
    assert kept_while_training == [0, 0, 0] and list(booster.model_dict) == levels
    assert alive_while_training == [0, 0, 0], "a trained booster is held as its pickle, not as a booster"
    gc.collect()
    assert not any(reference() is not None for reference in trained), "the boosters of the fit are loaded ones"
    assert len(built) == 2 and {id(dataset) for dataset in built} == {
        id(given["train_set"]),
        id(given["valid_sets"][0]),
    }
    assert "alpha" not in given["params"], "the arguments of the caller are as they were"
    predictions = booster.predict(X)
    assert list(predictions.columns) == levels
    for level in levels:  # a booster on datasets of its own, as before
        own = arguments()
        own["params"]["alpha"] = level
        alone = lgb.train(**own)
        assert np.array_equal(predictions[level], alone.predict(X)), level
        of_the_level = booster.model_dict[level]
        assert isinstance(of_the_level, lgb.Booster)
        assert of_the_level.model_to_string() == alone.model_to_string()
        assert (of_the_level.best_iteration, of_the_level.current_iteration()) == (alone.best_iteration, 20)
        assert of_the_level.params["alpha"] == level and of_the_level.best_score == alone.best_score
    assert not np.array_equal(predictions[0.1], predictions[0.9])
    assert (booster.best_iteration, booster.current_iteration()) == (0, 20)


def test_a_fit_for_quantiles_that_runs_out_of_time_keeps_no_booster(monkeypatch):
    import lightgbm as lgb

    from autogluon.core.utils.exceptions import TimeLimitExceeded
    from autogluon.tabular.models.lgb import lgb_utils
    from autogluon.tabular.models.lgb.lgb_utils import QuantileBooster

    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.random((300, 3)), columns=list("abc"))
    y = X["a"] + pd.Series(rng.random(300))
    arguments = {
        "params": {"objective": "quantile", "metric": "quantile", "verbose": -1, "num_threads": 1},
        "train_set": lgb.Dataset(X, y),
        "num_boost_round": 5,
        "valid_sets": [lgb.Dataset(X.iloc[:50], y.iloc[:50])],
        "valid_names": ["valid_set"],
    }
    stopping = {"stopping_rounds": 3, "metrics_to_use": [("valid_set", "quantile")], "verbose": False}
    out_of_time = QuantileBooster(
        quantile_levels=[0.2, 0.8], early_stopping_callback_kwargs={**stopping, "time_limit": 0}
    )
    with pytest.raises(TimeLimitExceeded):
        out_of_time.fit(**arguments)
    assert out_of_time.model_dict == {}
    in_time = QuantileBooster(
        quantile_levels=[0.2, 0.8], early_stopping_callback_kwargs={**stopping, "time_limit": 600}
    )
    assert list(in_time.fit(**arguments).model_dict) == [0.2, 0.8]

    # a clock that a level moves on by `seconds_per_level`
    late, train = [0.0], lgb.train

    def clock() -> float:
        return time.time() + late[0]

    def fit_with(seconds_per_level: float, levels: list[float]) -> QuantileBooster:
        def training(**kwargs):
            late[0] += seconds_per_level
            return train(**kwargs)

        monkeypatch.setattr(lgb, "train", training)
        monkeypatch.setattr(lgb_utils, "time", types.SimpleNamespace(time=clock))
        fitted = QuantileBooster(
            quantile_levels=levels, early_stopping_callback_kwargs={**stopping, "time_limit": 100}
        )
        try:
            return fitted.fit(**arguments)
        finally:
            monkeypatch.setattr(lgb, "train", train)
            monkeypatch.setattr(lgb_utils, "time", time)

    # out of time when the last level is trained: every level is kept
    assert list(fit_with(60, [0.2, 0.8]).model_dict) == [0.2, 0.8]
    assert list(fit_with(200, [0.5]).model_dict) == [0.5]
    # out of time with a level to go
    for seconds, levels in [(60, [0.2, 0.5, 0.8]), (101, [0.2, 0.8])]:
        with pytest.raises(TimeLimitExceeded):
            fit_with(seconds, levels)


def test_the_model_counts_as_before_with_the_leaves_lightgbm_reads():
    """The model counts 100 bytes per leaf a tree may have for at most 5,000 rounds, as before the change. A fit
    that keeps thousands of rounds holds more for it at its end, which is not counted: 975 MB were measured with
    9,823 trees of 200 leaves on 50,000 rows, where the model counts 100 MB."""

    def model(num_samples: int = 0, num_classes: int = 1, **hyperparameters: object) -> int:
        common = {"num_features": 0, "data_mem_usage": 0, "num_samples": num_samples, "num_classes": num_classes}
        rows = LGBModel._estimate_memory_usage_common(**common, hyperparameters={"num_boost_round": 0}) - 50e6
        return LGBModel._estimate_memory_usage_common(**common, hyperparameters=hyperparameters) - 50e6 - rows

    assert model() == BOOSTER == 5_000 * 31 * 100
    assert model(num_leaves=200) == 5_000 * 200 * 100
    assert model(num_classes=2) == BOOSTER and model(num_classes=5) == 5 * BOOSTER, "a tree per class"
    assert model(num_boost_round=100) == 100 * 31 * 100
    assert model(num_boost_round=5_001) == model(num_boost_round=1_000_000) == BOOSTER
    # neither the rows of the fit nor a retrain change what the booster of a fit counts
    assert model(num_samples=200) == model(num_samples=100_000) == model(dart_retrain=True) == BOOSTER
    # the rounds are the ones of `num_boost_round`, as before
    assert model(n_estimators=100) == model(num_iterations=20_000) == BOOSTER
    # an alias of `num_leaves` counts where it gives a tree more leaves than the default, and not next to the name
    assert LGBModel._num_leaves({}) == 31 == LGBModel._num_leaves({"max_leaves": 4})
    assert LGBModel._num_leaves({"max_leaves": 255, "num_leaf": 63, "max_leaf_nodes": "auto"}) == 255
    assert LGBModel._num_leaves({"num_leaves": 7, "max_leaves": 255}) == 7
    assert model(max_leaves=200) == model(num_leaves=200)
    assert model(max_leaves=4) == BOOSTER, "never below the default, which the estimate before counted"


def test_the_names_of_the_parameters_are_the_ones_lightgbm_reads():
    aliases = pytest.importorskip("lightgbm").basic._ConfigAliases
    assert aliases.get("num_leaves") == {"num_leaves", "num_leaf", "max_leaves", "max_leaf", "max_leaf_nodes"}
    assert aliases.get("min_data_in_leaf") == {
        "min_data_in_leaf",
        "min_data_per_leaf",
        "min_data",
        "min_child_samples",
        "min_samples_leaf",
    }
    # each of them counts
    for name in aliases.get("num_leaves"):
        assert LGBModel._num_leaves({name: 123}) == 123, name
    for name in aliases.get("min_data_in_leaf"):
        assert LGBModel._min_data_in_leaf({name: 123}) == 123, name
    for no_count in [float("inf"), float("nan"), -float("inf"), 10**400, "auto", None, True]:
        assert LGBModel._num_leaves({"max_leaves": no_count}) == 31, no_count
        assert LGBModel._num_leaves({"max_leaves": no_count, "num_leaf": 64}) == 64, no_count
    # of two names that are set, LightGBM trains with the one the estimate reads
    lightgbm = pytest.importorskip("lightgbm")
    rng = np.random.default_rng(0)
    data = lightgbm.Dataset(rng.random((2_000, 3)), rng.random(2_000))
    names = sorted(aliases.get("min_data_in_leaf"))
    for first in names:
        for second in names:
            if first == second:
                continue
            parameters = {first: 900, second: 1}
            booster = lightgbm.train(
                {"verbose": -1, "num_threads": 1, "num_leaves": 63, **parameters}, data, num_boost_round=1
            )
            full_tree = booster.dump_model()["tree_info"][0]["num_leaves"] == 63
            assert full_tree == (LGBModel._min_data_in_leaf(parameters) == 1), parameters


def test_an_objective_in_python_holds_more_per_row_and_tree(tmp_path, monkeypatch):
    """The objective of a softclass problem is a function in Python, which gets the scores of the rows of the
    fit as doubles and works on copies of them next to the soft labels. Measured on 1 million rows of 2
    columns and 20 classes: 1.39 GB, where the estimate without the objective was 0.82 GB."""
    assert PYTHON_OBJECTIVE == 48
    fit, val = 100_000, 20_000
    for classes in [3, 30]:
        common = {"num_samples": fit, "num_samples_val": val, "num_classes": classes}
        assert _rows_only(**common, soft_labels=True) - _rows_only(**common) == fit * classes * PYTHON_OBJECTIVE
    # a softclass problem of two classes has two trees in an iteration, where a binary problem has one
    common = {"num_samples": fit, "num_classes": 2, "metric_in_python": False}
    assert _rows_only(**common, soft_labels=True) - _rows_only(**common) == (
        fit * (2 * PYTHON_OBJECTIVE + ROW_PER_TREE_OF_LIGHTGBM) + BOOSTER
    )
    X = pd.DataFrame((np.arange(fit * 2).reshape(fit, 2) % 3 + 1).astype("uint8"), columns=["a", "b"])
    for static in [
        lambda **kwargs: LGBModel._estimate_memory_usage_static(X=X, **kwargs),
        lambda **kwargs: LGBModel._estimate_memory_usage_static_lite(num_samples=fit, num_features=2, **kwargs),
        lambda **kwargs: LGBModel._estimate_memory_usage_static_lite(
            num_samples=fit, num_features=2, X_sample=X.iloc[:ROWS], **kwargs
        ),
    ]:
        more = fit * 5 * PYTHON_OBJECTIVE
        assert static(num_classes=5, problem_type="softclass") - static(num_classes=5) == more
        assert static(num_classes=5, soft_labels=True) - static(num_classes=5, problem_type="multiclass") == more
        function = {"objective": lambda preds, train_data: None}
        assert static(num_classes=5, hyperparameters=function) - static(num_classes=5) == more
    # the model passes it on, and a fit of two classes trains two trees in an iteration
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.random((600, 3)), columns=list("abc"))
    y = pd.DataFrame({0: X["a"], 1: 1 - X["a"]})
    seen = []
    static = LGBModel._estimate_memory_usage_static.__func__

    def recording(cls, **kwargs):
        seen.append(kwargs)
        return static(cls, **kwargs)

    monkeypatch.setattr(LGBModel, "_estimate_memory_usage_static", classmethod(recording))
    model = LGBModel(
        path=str(tmp_path),
        name="s",
        problem_type="softclass",
        eval_metric="soft_log_loss",
        hyperparameters={"num_boost_round": 5},
    )
    model.fit(X=X.iloc[:500], y=y.iloc[:500], X_val=X.iloc[500:], y_val=y.iloc[500:], num_classes=2)
    (kwargs,) = seen
    assert (kwargs["soft_labels"], kwargs["metric_in_python"], kwargs["num_classes"]) == (True, True, 2)
    assert model.model.num_model_per_iteration() == 2
    assert model._memory_usage_estimate == static(LGBModel, **kwargs)
    assert model._memory_usage_estimate > static(LGBModel, **{**kwargs, "soft_labels": False})

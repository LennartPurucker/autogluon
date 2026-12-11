"""The memory estimate of LightGBM counts what LightGBM holds while it builds its dataset from a frame: the dense
array, the binned data and the sample it finds the bins from."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from autogluon.common.utils.pandas_utils import get_approximate_df_mem_usage
from autogluon.tabular.models.lgb.lgb_model import LGBModel, bin_sample_bytes, dense_conversion_bytes

ROWS = 200


def _frame(**columns: object) -> pd.DataFrame:
    return pd.DataFrame({name: pd.Series(values) for name, values in columns.items()})


def _narrow(dtype: str, n: int = 30) -> dict:
    rng = np.random.default_rng(0)
    return {f"g{i}": rng.integers(0, 3, size=ROWS).astype(dtype) for i in range(n)}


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
    assert dense_conversion_bytes(X) == levels * 2 * (8 + 1)


@pytest.mark.parametrize("name", FRAMES)
def test_dense_conversion_bytes_follow_the_dtype_of_the_array(name):
    X, itemsize = FRAMES[name]
    assert dense_conversion_bytes(X) == X.shape[0] * X.shape[1] * (itemsize + 1)


@pytest.mark.parametrize("name", FRAMES)
def test_the_dtype_is_the_one_lightgbm_converts_to(name, monkeypatch):
    lightgbm = pytest.importorskip("lightgbm")
    X, itemsize = FRAMES[name]
    seen = []
    convert = getattr(lightgbm.basic, "_pandas_to_numpy", None)

    def recording(data, target_dtype):
        seen.append(np.dtype(target_dtype))
        return convert(data, target_dtype=target_dtype)

    if not hasattr(lightgbm.basic, "_pandas_to_numpy"):
        pytest.skip("this LightGBM converts a frame in another function")
    monkeypatch.setattr(lightgbm.basic, "_pandas_to_numpy", recording)
    y = np.arange(ROWS) % 2
    lightgbm.Dataset(X, label=y).construct()
    assert [dtype.itemsize for dtype in seen] == [itemsize]


def test_a_frame_of_narrow_columns_is_estimated_by_its_dense_array():
    X, _ = FRAMES["uint8 and one float64"]
    data = get_approximate_df_mem_usage(X).sum()
    estimate = LGBModel._estimate_memory_usage_static(X=X)
    without = LGBModel._estimate_memory_usage_common(num_features=X.shape[1], data_mem_usage=data)
    held = X.shape[0] * X.shape[1] * 9 + bin_sample_bytes(X)
    assert held > data * 5.25
    assert estimate - without == pytest.approx(held - data * 5.25, abs=2)


def test_a_frame_of_float64_columns_keeps_its_estimate():
    X = _frame(**_narrow("float64"))
    estimate = LGBModel._estimate_memory_usage_static(X=X)
    data = get_approximate_df_mem_usage(X).sum()
    assert estimate == LGBModel._estimate_memory_usage_common(num_features=X.shape[1], data_mem_usage=data)


def test_the_estimate_without_a_frame_is_unchanged():
    lite = LGBModel._estimate_memory_usage_static_lite(num_samples=1000, num_features=50)
    assert lite == LGBModel._estimate_memory_usage_common(num_features=50, data_mem_usage=1000 * 50 * 4)


def _wide(rows: int, share_not_zero: float, columns: int = 40) -> pd.DataFrame:
    rng = np.random.default_rng(2)
    values = (rng.random((rows, columns)) < share_not_zero) * rng.integers(1, 6, size=(rows, columns))
    return pd.DataFrame(values.astype("uint8"), columns=[f"g{i}" for i in range(columns)])


def test_the_bin_sample_counts_18_bytes_per_value_that_is_not_zero():
    X = _wide(rows=2_000, share_not_zero=1.0)
    assert bin_sample_bytes(X) == 2_000 * 40 * 18
    assert bin_sample_bytes(_wide(rows=2_000, share_not_zero=0.0)) == 0
    assert bin_sample_bytes(X.iloc[:0]) == 0 and bin_sample_bytes(X.iloc[:, :0]) == 0


@pytest.mark.parametrize("share", [0.02, 0.3, 0.7])
def test_the_bin_sample_follows_the_share_of_values_that_are_not_zero(share):
    X = _wide(rows=20_000, share_not_zero=share)
    exact = np.count_nonzero(X.to_numpy()) * 18
    assert bin_sample_bytes(X) == pytest.approx(exact, rel=0.1)


def test_the_bin_sample_stops_at_the_rows_lightgbm_reads():
    X = _wide(rows=250_000, share_not_zero=1.0, columns=4)
    assert bin_sample_bytes(X) == 200_000 * 4 * 18


def test_a_missing_value_and_a_category_are_not_zero():
    X = pd.DataFrame({"f": np.zeros(ROWS), "g": np.zeros(ROWS, dtype="uint8")})
    assert bin_sample_bytes(X) == 0
    X["f"] = np.nan
    assert bin_sample_bytes(X) == ROWS * 18
    X["c"] = pd.Categorical(np.zeros(ROWS, dtype=int))
    assert bin_sample_bytes(X) == 2 * ROWS * 18
    assert bin_sample_bytes(X.astype({"g": "Int8"})) == 2 * ROWS * 18
    assert bin_sample_bytes(_first_row_missing(X.astype({"g": "Int8"})[["g"]])) == 18


def test_narrow_columns_that_are_not_zero_are_estimated_above_their_dense_array():
    """What a fit held on 100,000 rows of 2,000 such columns and one float64 column was 4.7 GB, where the dense
    array and the binned data are 1.8 GB."""
    X = _frame(**{f"g{i}": np.arange(ROWS, dtype="uint8") % 5 + 1 for i in range(30)}, f=np.linspace(1, 2, ROWS))
    dense, sample = dense_conversion_bytes(X), bin_sample_bytes(X)
    assert dense == ROWS * 31 * 9 and sample == ROWS * 31 * 18
    data = get_approximate_df_mem_usage(X).sum()
    without = LGBModel._estimate_memory_usage_common(num_features=X.shape[1], data_mem_usage=data)
    assert LGBModel._estimate_memory_usage_static(X=X) - without == pytest.approx(dense + sample - data * 5.25, abs=2)


def test_the_estimate_never_goes_below_the_one_without_the_frame_terms():
    rng = np.random.default_rng(3)
    for _ in range(40):
        dtypes = rng.choice(["uint8", "bool", "int16", "float32", "float64", "int64"], size=rng.integers(1, 12))
        X = _frame(**{f"c{i}": rng.integers(0, 3, size=ROWS).astype(dtype) for i, dtype in enumerate(dtypes)})
        data = get_approximate_df_mem_usage(X).sum()
        without = LGBModel._estimate_memory_usage_common(num_features=X.shape[1], data_mem_usage=data)
        assert LGBModel._estimate_memory_usage_static(X=X) >= without


def test_the_prep_model_doubles_the_estimate_of_the_frame():
    from autogluon.tabular.models.tabprep.prep_lgb_model import PrepLGBModel

    X, _ = FRAMES["uint8 and one float64"]
    assert PrepLGBModel._estimate_memory_usage_static(X=X) == 2 * LGBModel._estimate_memory_usage_static(X=X)

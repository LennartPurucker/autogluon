from __future__ import annotations

import gc
import logging
import os
import re
import time
import warnings
from types import MappingProxyType

import numpy as np
import pandas as pd
from pandas import DataFrame, Series

from autogluon.common.features.types import R_BOOL, R_CATEGORY, R_FLOAT, R_INT
from autogluon.common.utils.pandas_utils import get_approximate_df_mem_usage
from autogluon.common.utils.resource_utils import ResourceManager
from autogluon.common.utils.try_import import try_import_lightgbm
from autogluon.core.constants import BINARY, MULTICLASS, QUANTILE, REGRESSION, SOFTCLASS
from autogluon.core.models import AbstractModel
from autogluon.core.models._utils import get_early_stopping_rounds

from . import lgb_utils
from .hyperparameters.parameters import DEFAULT_NUM_BOOST_ROUND, get_lgb_objective, get_param_baseline
from .hyperparameters.searchspaces import get_default_searchspace
from .lgb_utils import construct_dataset, train_lgb_model

warnings.filterwarnings(
    "ignore", category=UserWarning, message="Starting from version"
)  # lightGBM brew libomp warning
warnings.filterwarnings("ignore", category=FutureWarning, message="Dask dataframe query")  # lightGBM dask-expr warning
logger = logging.getLogger(__name__)


# Rows LightGBM reads to find the bins of the features (the default of its parameter `bin_construct_sample_cnt`),
# and the rows of a frame that are read here to see how many of its cells are zero.
_BIN_SAMPLE_ROWS = 200_000
_NONZERO_PROBE_ROWS = 1_000
# A value LightGBM keeps of a sampled row: the value as a double and its row as an int, 12 bytes, in vectors
# that grow by doubling, where the process still holds the half that was outgrown last. Measured: 12 to 18
# bytes per value, by where the number of rows falls between two powers of two.
_BIN_SAMPLE_BYTES_PER_VALUE = (8 + 4) * 1.5
# LightGBM stores a feature sparse where 70% of the values it samples fall into one bin: the rows with
# another value and their bins, and not a bin per row. The share is read from `_NONZERO_PROBE_ROWS` rows
# here, so a column counts as stored sparse from 65% on. A stored value holds the rows and bins LightGBM
# trains on and the rows and bins as they are collected, in a buffer per thread, which LightGBM keeps.
# Measured per stored value: 12 bytes with one thread, 17 with 12, 21 with 48 and 23 with 96.
_SPARSE_BIN_MODE_SHARE = 0.65
_SPARSE_BIN_BYTES_PER_VALUE = 24
# What pandas holds per cell of a category column while LightGBM turns the frame into an array, next to the
# codes of the column: with a missing value the codes become float64 with NaN in its place (`replace`), in
# a copy, and are written back into the frame. Measured: 24 bytes and the codes at the peak, 8 bytes once
# the step is over. Without a missing value it is the codes, three times and a byte at the peak (measured
# with codes of one, two and four bytes) and once after it.
_CATEGORY_WITH_MISSING_PEAK_BYTES = 24
_CATEGORY_WITH_MISSING_HELD_BYTES = 8
# What a fit holds per level of a category column: LightGBM keeps the levels of each column as a list, and
# writes them into the text of the model, which it reads back when the training ends. Measured with a
# million levels per column: 13 to 45 bytes per level once the dataset is built, 85 to 122 at the end.
_CATEGORY_LEVEL_BYTES = 128
# What a fit holds per row next to the cells of the data. Measured on 20 million rows of two columns, in
# bytes per row: 11 for the dataset of LightGBM (label, row order), 22 while it trains next to the 16 of a
# tree (below) and 3 for the validation data, so 36 outside a bag. The fit of a fold of a bag holds 52: its
# label and the row labels of its frames come to 24. Sample weights add 24 more, 8 in LightGBM and 16 for
# their Series, and rows that are sampled for each tree (`bagging_fraction`, GOSS) 12: 88.
_ROW_BYTES = 96
# What a fit holds per row for each tree of an iteration (one, or one per class of a multiclass task) while
# LightGBM trains: the score as a double, the gradient and the hessian as floats, 16 bytes (measured: 15 to
# 22 with 30 and 100 classes and a metric of LightGBM).
_ROW_BYTES_PER_TREE = 24
# The same where the metric is computed in Python (`feval`), which works on copies of the predictions, and
# on more of them for a validation row: measured 24 bytes per row of the fit and 61 per validation row,
# which is 43 per row where the validation data is as large as the data of the fit (a bag of two folds) and
# 29 with eight folds.
_ROW_BYTES_PER_TREE_PYTHON_METRIC = 44
# What a row holds per tree where the metric is computed on it in Python: a validation row, or any row
# with learning curves (61 measured, see above).
_ROW_BYTES_PER_TREE_PYTHON_METRIC_ROW = 64
# What a fit holds beyond another one where LightGBM renews the output of the leaves of each tree from the
# residuals of their rows: a fit for quantiles, and the objectives below. Every thread copies the residuals
# of the rows of its leaves into a buffer (8 to 12 bytes per row), and glibc keeps what a thread freed for
# its next buffer, no more than 64 MiB. Measured with LightGBM alone above a regression fit on 1 to 2
# million rows, in bytes per row, in two sets of runs: 0 and 10 with one thread, 75 and 46 to 55 with 8, 121
# and 66 to 80 with 16, 281 and 102 to 165 with 32; on 8 million rows with 8 threads 47 and 23. The terms
# below count 40, 96, 160 and 288. Only as many threads as a tree has leaves renew one.
_ROW_BYTES_LEAF_RENEWAL = 32
_LEAF_RENEWAL_BYTES_PER_THREAD_AND_ROW = 8
_LEAF_RENEWAL_BYTES_PER_THREAD_MAX = 64 * 2**20
# LightGBM reads the name of an objective in lower case and without the blanks after it.
_OBJECTIVES_THAT_RENEW_LEAVES = frozenset(
    {"quantile", "regression_l1", "l1", "mean_absolute_error", "mae", "mape", "mean_absolute_percentage_error"}
)
# What a fit holds more per row and tree of an iteration where the objective is computed in Python: the
# soft labels of a softclass problem (`lgb_utils.softclass_lgbobj`), or a function passed as `objective`.
# The function gets the scores as doubles and works on copies of them (the probabilities, the gradient,
# the hessian and what they are made from), next to the soft labels as doubles.
_ROW_BYTES_PER_TREE_PYTHON_OBJECTIVE = 48
# What a fit holds for its model. The booster that trains keeps every tree with room for `num_leaves`
# leaves, 93 to 112 bytes each, however many leaves the tree has. At its end `lgb.train` writes the trees up
# to the best iteration as text and reads them back, next to that booster and the data: the text is about
# 100 bytes per leaf a tree has, and the conversion holds several copies of it. Measured for fits that keep
# 2,000 to 10,000 trees of 2 to 255 leaves: 475 to 540 bytes per leaf and 2.4 kB per tree above a fit of few
# trees; with LightGBM alone 246 per leaf and 10.5 kB per tree above the booster.
_MODEL_BYTES_PER_LEAF_SET = 100
_MODEL_BYTES_PER_LEAF = 500
_MODEL_BYTES_PER_TREE = 3_000
# A booster that is kept next to the one above: a level of a fit for quantiles that is not the one being
# trained, and the first booster of a `dart_retrain`. While the others train it is a pickle (the text). The
# most is held when the model is saved after the fit, which a fold of a bag does with its data still held:
# every booster is loaded then, with the leaves its trees have (117 to 133 bytes per leaf measured), next
# to its text for the pickle. Measured for fits of 9 to 99 levels that were saved: 230 bytes per leaf and
# 1.2 kB per tree.
_MODEL_BYTES_PER_LEAF_KEPT = 260
_MODEL_BYTES_PER_TREE_KEPT = 1_500
# The rounds counted for the model: a fit of more rounds is expected to stop early.
_MODEL_ROUNDS_COUNTED = DEFAULT_NUM_BOOST_ROUND
# The levels counted for a quantile problem where the caller of the estimate does not say how many there are.
_QUANTILE_LEVELS_UNKNOWN = 9
# What LightGBM keeps per cell for the linear models of `linear_tree`: the value as a float.
_RAW_BYTES_PER_VALUE = 4
# Frames of the size of the frame a model generator is given that a fit holds while the generator runs:
# its own copy of the rows and what the generator works on. Measured for the generators TabArena gives a
# model, as AutoGluon wraps them, on float64 columns: 3.0 frames above the frame it is given, and 4.6 where
# many columns are the same on a thousand rows, which `DropDuplicatesFeatureGenerator` copies to compare
# them. Columns of one or two bytes per cell reach 5.3, and there the dataset LightGBM builds holds more
# than six such frames. A generator with working memory of its own (a target encoder, n-grams) is not
# bounded by this.
_GENERATOR_FRAMES = 6


def _codes_itemsize(levels: int) -> int:
    """Bytes of a code of a category with `levels` levels, as pandas picks it: int8 below 127 of them."""
    return 1 if levels < 127 else 2 if levels < 32_767 else 4 if levels < 2_147_483_647 else 8


def _levels(dtype: pd.CategoricalDtype) -> int:
    return 0 if dtype.categories is None else len(dtype.categories)


def frame_bytes_per_row(dtypes: pd.Series) -> int:
    """Bytes of a row of a frame of these dtypes in the columns LightGBM takes: a number or a bool with
    its size, at most 8, and a category with the size of its codes."""
    total = 0
    for dtype in dtypes:
        if isinstance(dtype, pd.CategoricalDtype):
            total += _codes_itemsize(_levels(dtype))
            continue
        scalar = np.dtype(dtype.type)
        if scalar.kind in "biuf":
            total += min(scalar.itemsize, 8)
    return total


def dataset_construction_bytes(
    X: DataFrame,
    max_bin: int | None = 255,
    bin_sample_rows: int | None = _BIN_SAMPLE_ROWS,
    rows: int | None = None,
    dtypes_before: pd.Series | None = None,
    linear_tree: bool = False,
    stored_sparse: dict | None = None,
) -> dict[str, int]:
    """Bytes LightGBM holds for ``X`` while it builds its dataset from it, by what holds them.

    LightGBM converts a frame into one dense array, reads a sample of its rows to find the bins of the
    features, and then bins the array (``lightgbm.basic._data_from_pandas``, ``LGBM_DatasetCreateFromMat``):

    - ``dense``: the array. It has one dtype for all columns: ``np.result_type`` over the scalar types of
      the columns and float32, where a category column counts with the dtype of its codes, or as float64
      when it has a missing value. That is float32 when every column fits into it and float64 otherwise, so
      a frame of narrow columns next to one float64 column, such as uint8 n-gram counts and one numeric
      feature, takes eight times its size. Where the frame is one block of that dtype already, the array is
      a view of it and the bytes are counted twice, which is the safe side.
    - ``bins``: the binned data, allocated while the array is held: one byte per cell with up to 255 bins per
      feature (`max_bin`, the default), two up to 65,535 and four above. A column in which one value fills
      `_SPARSE_BIN_MODE_SHARE` of the probed rows is stored sparse, and holds
      `_SPARSE_BIN_BYTES_PER_VALUE` per cell with another value where that is more.
    - ``sample``: up to `bin_sample_rows` rows, of which LightGBM keeps the values that are not zero with
      their rows, per feature, while the array is held and the bins are allocated. For data that is mostly
      zero, such as n-gram counts, that is little. For narrow columns that are mostly not zero it is more
      than the array: 12 to 18 bytes per value against 4 or 8. The share of cells that are not zero is read
      from `_NONZERO_PROBE_ROWS` rows at random positions; a missing value is not zero, and the first level
      of a category column is (its code is 0).
    - ``pandas``: what pandas holds at the most while the codes of the category columns are made, before
      the array exists. With a missing value in a column that is three times its float64 size.
    - ``pandas_held``: what of that is still held while the array is made.
    - ``raw``: with `linear_tree`, the values LightGBM keeps next to the bins for its linear models, a
      float per cell. They are allocated with the bins and held until the training ends.
    - ``peak``: the most that is held at one time, which is the largest of the three steps: the codes in
      pandas, the array with what pandas still holds, and the array with the sample, the bins and ``raw``.
    - ``frame``: the values of these columns as the frame holds them (the codes of a category column, and a
      sparse column as a dense one), for the copies a fit makes of the frame.
    - ``levels``: what the fit holds for the levels of the category columns, while the dataset is built and
      until the training ends. It is not part of ``peak``.

    A column that is neither numeric, bool nor category does not reach LightGBM (the model takes these raw
    types only) and is left out. A column the model drops for another reason is counted, which is the safe
    side: a constant one, or one of a nullable or an Arrow dtype, which the feature generators of AutoGluon
    do not make.

    With `rows`, ``X`` is what a feature generator made of a sample of the rows of a frame of `rows` rows,
    and the bytes are those of what it makes of that frame. A sample shows a frame as narrower than it can
    be, so it is read for the wider case:

    - Every category column counts as one with a missing value, and the array as float64.
    - A category column has the levels of the sample. Where `dtypes_before`, the dtypes of the frame the
      generator is given, has a category column of that name, its levels are the bound; without one the
      codes are as wide as `rows` levels need.
    - A generator can give a column a dtype by its values (two values make a bool). A numeric column that
      is narrower than the column of its name in `dtypes_before` counts with that dtype, and none of its
      values as zero. A numeric column that is a category in `dtypes_before` counts as that category
      with a missing value, and as wide as the wider of the two: where a third value is in the other rows,
      the generator leaves it a category.

    What a sample cannot show and is not counted:

    - A column the generator drops on the sample only (one value in a thousand rows). The wrapper AutoGluon
      builds around the generators of a model passes such a column through, so it is in the sample; a
      generator that is built without that (``passthrough=False``) loses it.
    - Levels of a category column that are neither in the sample nor in a category column of that name in
      `dtypes_before` (a generator that makes or renames a category column), with `_CATEGORY_LEVEL_BYTES`
      each. That constant fits levels that are numbers or short strings; a level of 70 characters holds
      about 350 bytes.

    `max_bin`, `bin_sample_rows` and `linear_tree` are the parameters of LightGBM; a `max_bin` or
    `bin_sample_rows` that is not a number (None, a search space) counts as its default.

    With `stored_sparse`, ``X`` is a frame next to the fit (validation or test data), whose dataset LightGBM
    builds with the bins of the data of the fit: `stored_sparse` are the columns stored sparse there with the
    value that is not stored (:func:`columns_stored_sparse` of the data of the fit). No sample is taken, a
    column is stored sparse where it is in the data of the fit, and it holds its cells with another value
    than that one: a frame that is not zero where the data of the fit mostly is holds many times its bins.
    A category column is read with the levels of the data of the fit, as LightGBM sets them, and a column
    that is a category in one of the two frames only counts every cell.

    Not counted for a column LightGBM stores sparse:

    - A category column without a frequent level whose rare levels LightGBM puts into one bin (a level with
      fewer than 3 of the rows it samples): it is stored sparse where these rows are 70%, and counts as a
      bin per row here. Measured on 10 million rows of two such columns: LightGBM alone held 1.28 times
      these bytes, a fit 0.53 to 0.58 of its estimate.
    - The bins LightGBM builds over all sparse columns of a row when the training starts (1.0 to 1.7 bytes
      per cell at 28% stored values). The array is freed by then, so ``peak`` stays the larger.

    Counted and not held: LightGBM bundles columns that are never set in the same row (a one-hot block)
    into one dense column, and stores a column dense whose other values fall into the bin of the frequent
    one. Such columns count as stored sparse (measured: a fit held 0.21 to 0.45 of its estimate).
    """
    return _dataset_construction(X, max_bin, bin_sample_rows, rows, dtypes_before, linear_tree, stored_sparse)[0]


def _dataset_construction(
    X: DataFrame,
    max_bin: int | None = 255,
    bin_sample_rows: int | None = _BIN_SAMPLE_ROWS,
    rows: int | None = None,
    dtypes_before: pd.Series | None = None,
    linear_tree: bool = False,
    stored_sparse: dict | None = None,
) -> tuple[dict[str, int], dict]:
    """:func:`dataset_construction_bytes`, and the columns of ``X`` that are stored sparse as
    :func:`columns_stored_sparse` returns them (empty for a frame next to the fit), from one probe of
    ``X``."""
    sampled = rows is not None
    rows = rows if sampled else X.shape[0]
    max_bin = max_bin if _is_number(max_bin) else 255
    bin_sample_rows = bin_sample_rows if _is_number(bin_sample_rows) else _BIN_SAMPLE_ROWS
    float64 = np.dtype(np.float64)
    dtypes = {float64 if sampled else np.dtype(np.float32)}
    kept, category, not_zero, pandas, pandas_held, frame, levels = [], [], [], 0, 0, 0, 0
    before = dict(dtypes_before.items()) if sampled and dtypes_before is not None else {}
    for position, (name, dtype) in enumerate(X.dtypes.items()):
        if isinstance(dtype, pd.CategoricalDtype):
            codes = X.iloc[:, position].array.codes
            itemsize, column_levels = codes.itemsize, len(dtype.categories)
            if sampled:
                if isinstance(before.get(name), pd.CategoricalDtype):
                    column_levels = max(column_levels, _levels(before[name]))
                    itemsize = max(itemsize, _codes_itemsize(column_levels))
                else:
                    itemsize = max(itemsize, _codes_itemsize(rows))
            if sampled or (codes.size and codes.min() < 0):  # -1 is the code of a missing value
                dtypes.add(float64)
                pandas += _CATEGORY_WITH_MISSING_PEAK_BYTES + itemsize
                pandas_held += _CATEGORY_WITH_MISSING_HELD_BYTES
            else:
                dtypes.add(codes.dtype)
                pandas += 3 * itemsize + 1
                pandas_held += itemsize
            frame += itemsize
            levels += column_levels
            category.append(len(kept))
            kept.append(position)
            continue
        # the scalar type, as LightGBM reads it: that of the values for a nullable or a sparse column
        scalar = np.dtype(dtype.type)
        if scalar.kind not in "biuf":
            continue
        if isinstance(before.get(name), pd.CategoricalDtype):
            # a category the generator made a number of by its values in the sample
            column_levels = _levels(before[name])
            itemsize = _codes_itemsize(column_levels)
            pandas += _CATEGORY_WITH_MISSING_PEAK_BYTES + itemsize
            pandas_held += _CATEGORY_WITH_MISSING_HELD_BYTES
            frame += max(itemsize, min(scalar.itemsize, 8))
            levels += column_levels
            not_zero.append(len(kept))
            kept.append(position)
            continue
        if name in before:
            scalar_before = np.dtype(before[name].type)
            if scalar_before.kind in "biuf" and scalar_before.itemsize > scalar.itemsize:
                scalar = scalar_before
                not_zero.append(len(kept))
        dtypes.add(scalar if scalar.itemsize <= 8 else float64)
        frame += min(scalar.itemsize, 8)
        kept.append(position)
    cells = rows * len(kept)
    bytes_per_bin = 1 if max_bin <= 255 else 2 if max_bin <= 65_535 else 4
    names = [X.columns[position] for position in kept]
    is_category = set(category)
    if stored_sparse is None:
        values = _probe_values(X, kept, category)
        value, share = _most_frequent_values(values)
        is_sparse = share >= _SPARSE_BIN_MODE_SHARE
        stored = np.where(is_sparse, 1 - share, 0.0)
        sparse_columns = {
            names[place]: (float(value[place]), X.dtypes.iloc[kept[place]] if place in is_category else None)
            for place in np.flatnonzero(is_sparse)
        }
        sample = min(rows, bin_sample_rows) * len(kept) * _nonzero_share(values, not_zero)
    else:
        not_stored = [stored_sparse.get(name) for name in names]
        # the levels of the data of the fit, where the column has other ones here or has them in another order
        # (two unordered category dtypes with the same levels are equal)
        levels_of_the_fit = {}
        for place in category:
            of_the_fit = None if not_stored[place] is None else not_stored[place][1]
            if of_the_fit is not None and not of_the_fit.categories.equals(X.dtypes.iloc[kept[place]].categories):
                levels_of_the_fit[place] = of_the_fit
        values = _probe_values(X, kept, category, levels_of_the_fit)
        stored = _share_stored_sparse(values, [entry if entry is None else entry[0] for entry in not_stored])
        for place, entry in enumerate(not_stored):
            if entry is not None and (entry[1] is None) != (place not in is_category):
                stored[place] = 1.0  # a category in one of the two frames only
        sparse_columns = {}
        sample = 0
    held = {
        "dense": cells * np.result_type(*dtypes).itemsize,
        "bins": round(rows * float(np.maximum(bytes_per_bin, _SPARSE_BIN_BYTES_PER_VALUE * stored).sum())),
        "sample": int(sample * _BIN_SAMPLE_BYTES_PER_VALUE),
        "pandas": rows * pandas,
        "pandas_held": rows * pandas_held,
        "frame": rows * frame,
        "levels": levels * _CATEGORY_LEVEL_BYTES,
        "raw": cells * _RAW_BYTES_PER_VALUE if linear_tree else 0,
    }
    held["peak"] = max(
        held["pandas"],
        held["dense"] + held["pandas_held"],
        held["dense"] + held["bins"] + held["sample"] + held["raw"],
    )
    return held, sparse_columns


def _is_number(value: object) -> bool:
    return isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, bool)


def _is_count(value: object) -> bool:
    """A number that can be read as a count: not NaN and not infinite."""
    return _is_number(value) and bool(np.isfinite(value))


def _probe_values(X: DataFrame, kept: list[int], category: list[int], levels: dict | None = None) -> np.ndarray:
    """`_NONZERO_PROBE_ROWS` rows of the columns `kept` (positions) as LightGBM reads their values, in a
    float64 array: a category column (the places `category` in `kept`) by its codes, and a missing value as
    NaN. `levels` has a category dtype for a place whose codes are read with these levels, as LightGBM
    reads a frame next to the fit with the levels of the data of the fit: a level that is not among them is
    a missing value."""
    rows = X.shape[0]
    if rows > _NONZERO_PROBE_ROWS:
        # Random rows: rows at a fixed step see one phase of data with a period, such as a panel in its order.
        probe_rows = np.sort(np.random.default_rng(0).choice(rows, size=_NONZERO_PROBE_ROWS, replace=False))
        probe = X.iloc[probe_rows]  # the rows first: taking columns of the whole frame would copy it
    else:
        probe = X
    if len(kept) < X.shape[1]:
        probe = probe.iloc[:, kept]
    values = np.empty(probe.shape, dtype=np.float64)
    is_numeric = np.ones(len(kept), dtype=bool)
    is_numeric[category] = False
    for place in category:
        column = probe.iloc[:, place]
        if levels and place in levels:
            column = column.cat.set_categories(levels[place].categories)  # as LightGBM does
        codes = column.array.codes
        values[:, place] = np.where(codes < 0, np.nan, codes)  # -1 is the code of a missing value
    if is_numeric.any():
        values[:, is_numeric] = probe.iloc[:, is_numeric].to_numpy(dtype=np.float64, na_value=np.nan)
    return values


def _nonzero_share(values: np.ndarray, not_zero: list[int] | tuple = ()) -> float:
    """The share of the probed cells (:func:`_probe_values`) that LightGBM does not read as zero: a missing
    value is not zero, the first level of a category is. `not_zero` are the columns that count as never
    zero."""
    if values.size == 0:
        return 0.0
    nonzero = np.count_nonzero(values, axis=0)
    nonzero[list(not_zero)] = values.shape[0]
    return int(nonzero.sum()) / values.size


def _most_frequent_values(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per column of the probed cells, the value in the middle of its order and the share of the rows that
    have it: the most frequent value where one value fills more than half of the rows. A missing value is a
    value of its own."""
    rows, half = values.shape[0], values.shape[0] // 2
    # zero is in the middle where more than half of the rows are zero, which needs no order
    zeros = rows - np.count_nonzero(values, axis=0)
    middle, share = np.zeros(values.shape[1]), zeros / max(rows, 1)
    others = np.flatnonzero(zeros * 2 <= rows)
    if rows and others.size:
        columns = np.ascontiguousarray(values[:, others].T)  # a column per row of the array: faster to order
        in_the_middle = np.partition(columns, half, axis=1)[:, half]  # NaN is the largest
        same = (columns == in_the_middle[:, None]) | (np.isnan(columns) & np.isnan(in_the_middle)[:, None])
        middle[others], share[others] = in_the_middle, same.mean(axis=1)
    return middle, share


def _share_stored_sparse(values: np.ndarray, not_stored: list | None = None) -> np.ndarray:
    """Per column of the probed cells, the share of them that LightGBM stores where it stores the column
    sparse, and 0 where it does not. Without `not_stored` the columns are those of the data of a fit: a
    column is stored sparse where one value fills `_SPARSE_BIN_MODE_SHARE` of its rows, without the rows
    of that value. With it they are those of a frame next to the fit: `not_stored` has that value of the
    data of the fit per column, or None for a column that is not stored sparse there."""
    stored = np.zeros(values.shape[1])
    if values.shape[0] == 0:
        return stored
    if not_stored is None:
        _, share = _most_frequent_values(values)
        return np.where(share >= _SPARSE_BIN_MODE_SHARE, 1 - share, 0.0)
    for place, value in enumerate(not_stored):
        if value is not None:
            column = values[:, place]
            stored[place] = 1 - (np.isnan(column) if np.isnan(value) else column == value).mean()
    return stored


def columns_stored_sparse(X: DataFrame) -> dict:
    """The columns of the data of a fit that LightGBM stores sparse, by name, with the value it does not
    store and the dtype of a category column (None for another column). The value is the one that fills
    `_SPARSE_BIN_MODE_SHARE` of the probed rows: a code for a category column, NaN for a missing value. For
    the datasets LightGBM builds with the bins of that data (:func:`dataset_construction_bytes` with
    `stored_sparse`)."""
    return _dataset_construction(X)[1]


# TODO: Save dataset to binary and reload for HPO. This will avoid the memory spike overhead when training each model and instead it will only occur once upon saving the dataset.
class LGBModel(AbstractModel):
    """
    LightGBM model: https://lightgbm.readthedocs.io/en/latest/

    Hyperparameter options: https://lightgbm.readthedocs.io/en/latest/Parameters.html

    Extra hyperparameter options:
        ag.early_stop : int, specifies the early stopping rounds. Defaults to an adaptive strategy. Recommended to keep default.
    """

    ag_key = "GBM"
    ag_name = "LightGBM"
    ag_priority = 90
    ag_priority_by_problem_type = MappingProxyType({SOFTCLASS: 100})
    seed_name = "seed"
    seed_name_alt = ["seed_value", "random_seed", "random_state"]
    _default_ag_args_ensemble_extra = {"vary_seed_across_folds": True}  # trained: a seed per fold model
    _supported_problem_types = ["binary", "multiclass", "regression", "quantile", "softclass"]

    _default_auxiliary_params_extra = dict(
        valid_raw_types=[R_BOOL, R_INT, R_FLOAT, R_CATEGORY],
    )
    minimum_num_gpus = 0.5
    default_resources_physical_cores_only = True

    def __init__(self, **kwargs):
        super().__init__(**kwargs)

        self._features_internal_map = None
        self._requires_remap = None
        self._features_internal_lgbm = None

    def _set_default_params(self):
        default_params = get_param_baseline(problem_type=self.problem_type)
        for param, val in default_params.items():
            self._set_default_param_value(param, val)

    def _get_default_searchspace(self):
        return get_default_searchspace(problem_type=self.problem_type)

    # Use specialized LightGBM metric if available (fast), otherwise use custom func generator
    def _metric_in_python(self) -> bool:
        """Whether a fit computes a metric in Python at every iteration: a stopping metric LightGBM has no
        metric of its own for, or the metrics of the learning curves."""
        if self.stopping_metric is None or self._get_ag_params().get("generate_curves", False):
            return True
        native = lgb_utils.convert_ag_metric_to_lgbm(
            ag_metric_name=self.stopping_metric.name, problem_type=self.problem_type
        )
        return native is None

    def _num_quantile_levels(self) -> int:
        """The boosters a fit for quantiles trains, one per level (a list or an array); 0 for another fit."""
        if self.problem_type != QUANTILE or self.quantile_levels is None:
            return 0
        return len(self.quantile_levels)

    def _estimate_memory_usage_static_kwargs(self) -> dict:
        return {
            "metric_in_python": self._metric_in_python(),
            # the metrics of the learning curves are computed on the rows of the fit too
            "metric_on_fit_rows": bool(self._get_ag_params().get("generate_curves", False)),
            "num_quantile_levels": self._num_quantile_levels(),
            "soft_labels": self.problem_type == SOFTCLASS,
            # the CPUs of a fit are those the caller of the estimate passes
            "num_cpus": None,
        }

    def _get_stopping_metric_internal(self):
        stopping_metric = lgb_utils.convert_ag_metric_to_lgbm(
            ag_metric_name=self.stopping_metric.name, problem_type=self.problem_type
        )
        if stopping_metric is None:
            stopping_metric = lgb_utils.func_generator(
                metric=self.stopping_metric,
                is_higher_better=True,
                needs_pred_proba=not self.stopping_metric.needs_pred,
                problem_type=self.problem_type,
            )
            stopping_metric_name = self.stopping_metric.name
        else:
            stopping_metric_name = stopping_metric
        return stopping_metric, stopping_metric_name

    # FIXME: Don't use `hyperparameters.get("max_bins", 255)`, instead get the defaults all at once!
    @classmethod
    def _estimate_memory_usage_static(
        cls,
        *,
        X: DataFrame,
        hyperparameters: dict = None,
        num_classes: int = 1,
        **kwargs,
    ) -> int:
        """
        Returns the expected peak memory usage in bytes of the LightGBM model during fit.

        The memory usage of LightGBM is primarily made up of three sources:

        1. The size of the data
        2. The size of the histogram cache
            Scales roughly by 5100*num_features*num_leaves bytes
            For 10000 features and 128 num_leaves, the histogram would be 6.5 GB.
        3. The size of the model
            Scales linearly with the number of estimators, number of classes, and number of leaves.
            Memory usage peaks during model saving, with the peak consuming approximately 2-4x the size of the model in memory.
        """
        data_mem_usage = get_approximate_df_mem_usage(X).sum()
        parameters = cls._bin_parameters(hyperparameters)
        held, stored_sparse = _dataset_construction(X, **parameters)
        num_samples_val = cls._rows_next_to_the_fit(kwargs)
        # The frames next to the fit (`X_val`, `X_test`) have the columns of `X`: their copies count with
        # their share of its rows, and what LightGBM holds for them is read from their own values.
        val_share = num_samples_val / X.shape[0] if X.shape[0] else 0
        next_to = [kwargs.get(name) for name in ("X_val", "X_test")]
        next_to = [frame for frame in next_to if frame is not None and len(frame)]
        held_next = None
        if next_to and all(isinstance(frame, DataFrame) for frame in next_to):
            held_next = [
                dataset_construction_bytes(frame, stored_sparse=stored_sparse, **parameters) for frame in next_to
            ]
        # Next to what LightGBM holds, the fit holds the frame it was given twice more: the rows of the fit
        # taken from it, and their preprocessed copy.
        frames = (1 + val_share) * 2 * data_mem_usage + held["levels"]
        return cls._estimate_memory_usage_common(
            num_features=X.shape[1],
            data_mem_usage=data_mem_usage,
            hyperparameters=hyperparameters,
            num_classes=num_classes,
            num_samples=X.shape[0],
            num_samples_val=num_samples_val,
            **cls._cell_terms(held, frames, val_share, held_next),
            **cls._what_a_model_knows(kwargs),
        )

    @staticmethod
    def _what_a_model_knows(kwargs: dict) -> dict:
        """The arguments of the estimate that an initialized model passes
        (`_estimate_memory_usage_static_kwargs`), with the case that holds more where a caller leaves one
        out or passes None: a metric that runs in Python, and `_QUANTILE_LEVELS_UNKNOWN` levels for a
        quantile problem (no level for another problem type), and soft labels for a softclass problem.
        `num_cpus` are the CPUs of the fit, where the caller has them (a fit passes its arguments); without
        them the estimate counts every CPU the process may use."""
        metric_in_python = kwargs.get("metric_in_python")
        levels = kwargs.get("num_quantile_levels")
        if levels is None:
            levels = _QUANTILE_LEVELS_UNKNOWN if kwargs.get("problem_type") == QUANTILE else 0
        soft_labels = kwargs.get("soft_labels")
        return {
            "metric_in_python": True if metric_in_python is None else bool(metric_in_python),
            "metric_on_fit_rows": bool(kwargs.get("metric_on_fit_rows", False)),
            "num_quantile_levels": max(int(levels), 0),
            "soft_labels": kwargs.get("problem_type") == SOFTCLASS if soft_labels is None else bool(soft_labels),
            "num_cpus": kwargs.get("num_cpus"),
        }

    @staticmethod
    def _num_threads(hyperparameters: dict, num_cpus: object = None) -> int:
        """The threads LightGBM trains with: `num_threads` where it is set, else the CPUs of the fit, else
        every CPU the process may use. LightGBM reads a `num_threads` of 0 or below as every CPU, whatever
        the CPUs of the fit are."""
        num_threads = hyperparameters.get("num_threads")
        if _is_count(num_threads):
            return int(num_threads) if num_threads > 0 else ResourceManager.get_cpu_count()
        if _is_count(num_cpus) and num_cpus > 0:
            return int(num_cpus)
        return ResourceManager.get_cpu_count()

    @staticmethod
    def _samples_with_rows(kwargs: dict) -> list[tuple[DataFrame, int]]:
        """`X_sample_next` as pairs of a sample and the rows of its frame; an entry that is not such a
        pair, or one of a frame without rows, is left out."""
        samples = kwargs.get("X_sample_next")
        if not isinstance(samples, (list, tuple)):
            return []
        return [
            (entry[0], int(entry[1]))
            for entry in samples
            if isinstance(entry, (list, tuple))
            and len(entry) == 2
            and isinstance(entry[0], DataFrame)
            and _is_count(entry[1])
            and entry[1] > 0
        ]

    @staticmethod
    def _rows_next_to_the_fit(fit_kwargs: dict) -> int:
        """The rows of the frames a fit holds next to its data: the validation data and the test data of
        the learning curves, where the caller of the estimate has them (a fit passes its arguments)."""
        frames = [fit_kwargs.get(name) for name in ("X_val", "X_test")]
        return sum(len(frame) for frame in frames if frame is not None)

    @staticmethod
    def _cell_terms(held: dict, frames: float, val_share: float, held_next: list[dict] | None = None) -> dict:
        """What the fit holds for its cells at its two peaks, from :func:`dataset_construction_bytes` of
        the data of the fit and the copies of the frames (`frames`). LightGBM builds the dataset of the
        fit first and then the ones next to it one after the other, with the binned data of the fit and
        of the ones before held: the most is held while the last one is built, and the order that holds
        the most is counted. A dataset next to the fit has the bins of the fit, so no sample of its rows
        is taken. `held_next` is what the frames next to the fit hold (:func:`dataset_construction_bytes`
        with `stored_sparse`); where only their rows are known, they count as rows like those of the fit,
        with their share of its rows."""
        binned = held["bins"] + held["raw"]
        if held_next is None:
            next_to_the_fit = val_share * max(
                held["pandas"], held["dense"] + held["pandas_held"], held["dense"] + binned
            )
            binned_next = val_share * binned
        else:
            binned_next = sum(frame["bins"] + frame["raw"] for frame in held_next)
            next_to_the_fit = max(
                (binned_next - frame["bins"] - frame["raw"] + frame["peak"] for frame in held_next), default=0
            )
        return {
            "construction_mem_usage": frames + max(held["peak"], binned + next_to_the_fit),
            "training_mem_usage": frames + binned + binned_next,
        }

    @staticmethod
    def _min_data_in_leaf(hyperparameters: dict) -> int:
        """The rows LightGBM asks a leaf to have, with the aliases of the parameter and its default of 20;
        a value that is no count is read as 1, which gives a tree the most leaves."""
        names = ("min_data_in_leaf", "min_data_per_leaf", "min_data", "min_child_samples", "min_samples_leaf")
        given = [hyperparameters[name] for name in names if name in hyperparameters]
        if not given:
            return 20
        return max(int(given[0]), 1) if _is_count(given[0]) else 1

    @staticmethod
    def _num_leaves(hyperparameters: dict) -> object:
        """The leaves a tree can have: `num_leaves` where it is set, else the largest of its aliases that
        is a count and of the default of 31."""
        if "num_leaves" in hyperparameters:
            return hyperparameters["num_leaves"]
        names = ("num_leaf", "max_leaves", "max_leaf", "max_leaf_nodes")
        return max([hyperparameters[name] for name in names if _is_count(hyperparameters.get(name))] + [31])

    @staticmethod
    def _num_boost_round(hyperparameters: dict) -> int:
        """The rounds a fit can train: `num_boost_round` or one of the names LightGBM reads in place of
        it, the largest where several are set, and the default of a fit where none is a count."""
        names = (
            "num_boost_round",
            "num_iterations",
            "num_iteration",
            "n_iter",
            "num_tree",
            "num_trees",
            "num_round",
            "num_rounds",
            "nrounds",
            "n_estimators",
            "max_iter",
        )
        given = [hyperparameters[name] for name in names if _is_count(hyperparameters.get(name))]
        return max(int(max(given)), 0) if given else DEFAULT_NUM_BOOST_ROUND

    @staticmethod
    def _bin_parameters(hyperparameters: dict | None) -> dict:
        """The parameters of LightGBM that :func:`dataset_construction_bytes` reads, where the name of
        LightGBM (`max_bin`) counts before its alias. A `linear_tree` that is neither a bool nor None,
        such as a search space, counts as set."""
        params = hyperparameters or {}
        max_bin, bin_sample_rows = params.get("max_bin"), params.get("bin_construct_sample_cnt")
        linear_tree = params["linear_tree"] if "linear_tree" in params else params.get("linear_trees")
        if not isinstance(linear_tree, (bool, np.bool_, int, np.integer)):
            linear_tree = linear_tree is not None
        return {
            "max_bin": max_bin if _is_number(max_bin) else params.get("max_bins"),
            "bin_sample_rows": bin_sample_rows if _is_number(bin_sample_rows) else params.get("subsample_for_bin"),
            "linear_tree": bool(linear_tree),
        }

    @classmethod
    def _estimate_memory_usage_static_lite(
        cls,
        num_samples: int,
        num_features: int,
        num_bytes_per_cell: float = 4,
        hyperparameters: dict = None,
        num_classes: int = 1,
        **kwargs,
    ) -> int:
        """The estimate of a model with a feature generator of its own, which is made before that generator ran.

        Only the shape of the frame the fit will hold is known then, and its cells count with
        `num_bytes_per_cell`. `X_sample` is what the generator makes of a sample of the rows
        (`AbstractModel.estimate_memory_usage` passes it, with the dtypes of the frame the generator is
        given as `dtypes_before`). With it the estimate is at least what the fit holds for a frame with the
        columns of the sample and its share of values that are not zero, read for the wider case where a
        sample cannot show the dtype (:func:`dataset_construction_bytes` with `rows`), with one more copy
        of the frame than a model without a generator holds: the output of the generator. It is also at
        least what the fit holds while the generator runs, `_GENERATOR_FRAMES` frames of the dtypes the
        generator is given. `num_samples_val` are the rows of the frames next to the fit (validation and
        test data), which go through the generator too; a caller that passes the frames in place of it
        (`X_val`, `X_test`) has their rows counted. `X_sample_next` is what the generator makes of a sample
        of each of these frames, with the rows of the frame: with it their cells are read from their own
        values, and without it they count as rows like those of the fit. Samples that come without
        `num_samples_val` and without the frames bring the rows of the frames with them.
        """
        data_mem_usage = num_samples * num_features * num_bytes_per_cell
        num_samples_val = kwargs.get("num_samples_val")
        if num_samples_val is None:
            # the frames, or else the rows that the samples of the frames come with
            num_samples_val = cls._rows_next_to_the_fit(kwargs) or sum(
                rows for _, rows in cls._samples_with_rows(kwargs)
            )
        val_share = num_samples_val / num_samples if num_samples else 0
        parameters = cls._bin_parameters(hyperparameters)
        X_sample = kwargs.get("X_sample")
        if X_sample is None or 0 in X_sample.shape:
            # the copies of the frame and the bins
            cells = num_samples * num_features
            raw = cells * _RAW_BYTES_PER_VALUE if parameters["linear_tree"] else 0
            terms = {
                "construction_mem_usage": 0,
                "training_mem_usage": (1 + val_share) * (3 * data_mem_usage + cells + raw),
            }
        else:
            dtypes_before = kwargs.get("dtypes_before")
            held_next = None
            samples_next = cls._samples_with_rows(kwargs)
            held, stored_sparse = _dataset_construction(
                X_sample, rows=num_samples, dtypes_before=dtypes_before, **parameters
            )
            if samples_next and sum(rows for _, rows in samples_next) == num_samples_val:
                held_next = [
                    dataset_construction_bytes(
                        sample, rows=rows, dtypes_before=dtypes_before, stored_sparse=stored_sparse, **parameters
                    )
                    for sample, rows in samples_next
                ]
            frames = (1 + val_share) * 3 * held["frame"] + held["levels"]
            terms = cls._cell_terms(held, frames, val_share, held_next)
            frame_before = held["frame"] if dtypes_before is None else num_samples * frame_bytes_per_row(dtypes_before)
            # while the generator runs on the data of the fit; the frames next to it are held as they came
            generator_mem_usage = (_GENERATOR_FRAMES + val_share) * frame_before
            terms["construction_mem_usage"] = max(terms["construction_mem_usage"], generator_mem_usage)
        return cls._estimate_memory_usage_common(
            num_features=num_features,
            data_mem_usage=data_mem_usage,
            hyperparameters=hyperparameters,
            num_classes=num_classes,
            num_samples=num_samples,
            num_samples_val=num_samples_val,
            **terms,
            **cls._what_a_model_knows(kwargs),
        )

    @classmethod
    def _estimate_memory_usage_common(
        cls,
        num_features: int,
        data_mem_usage: int | float,
        hyperparameters: dict | None = None,
        num_classes: int = 1,
        num_samples: int = 0,
        construction_mem_usage: int | float = 0,
        training_mem_usage: int | float = 0,
        metric_in_python: bool = True,
        num_samples_val: int = 0,
        metric_on_fit_rows: bool = False,
        num_quantile_levels: int = 0,
        num_cpus: int | None = None,
        soft_labels: bool = False,
    ) -> int:
        """
        Utility method to avoid code duplication

        The data term is at least what the fit holds for the data at its two peaks:

        - while LightGBM builds its dataset: ``construction_mem_usage``, the cells
          (:func:`dataset_construction_bytes` and the copies of the frame), and `_ROW_BYTES` per row. It is
          0 where neither the frame nor a sample of it is known (`_estimate_memory_usage_static_lite`).
        - while it trains: ``training_mem_usage``, the cells that are left then (the binned data and the
          copies of the frame), `_ROW_BYTES` per row and `_ROW_BYTES_PER_TREE` per row and tree of an
          iteration, or more where the metric is computed in Python (``metric_in_python``, which is assumed
          where the caller does not know the metric: the estimate of an initialized model passes it). Many
          rows of few columns and many classes hold more in their rows than in their cells.

        ``num_samples`` are the rows of the data of the fit and ``num_samples_val`` the rows next to it
        (validation and test data), where the caller has them. A metric in Python works on the validation
        rows, which hold `_ROW_BYTES_PER_TREE_PYTHON_METRIC_ROW` per tree then. Without
        ``num_samples_val`` the validation rows are taken to be among ``num_samples``, as for a bag, and to
        be no more than the others: every row counts `_ROW_BYTES_PER_TREE_PYTHON_METRIC`. With learning
        curves the metrics are computed on the rows of the fit too (``metric_on_fit_rows``).

        A fit for quantiles (``num_quantile_levels``, which the estimate of an initialized model passes; 0
        is a fit that is not for quantiles) and a fit with an objective in `_OBJECTIVES_THAT_RENEW_LEAVES`
        hold `_ROW_BYTES_LEAF_RENEWAL` more per row, and `_LEAF_RENEWAL_BYTES_PER_THREAD_AND_ROW` per row of
        the fit and thread, up to `_LEAF_RENEWAL_BYTES_PER_THREAD_MAX` per thread, for as many threads as a
        tree has leaves at the most (`_num_threads` with ``num_cpus``).

        An objective that is computed in Python (``soft_labels``, which the estimate of an initialized
        model passes for a softclass problem, or a function as `objective`) holds
        `_ROW_BYTES_PER_TREE_PYTHON_OBJECTIVE` more per row of the fit and tree. A softclass problem has
        a tree per class in every iteration, also with two classes.

        The model counts with what the end of `lgb.train` and the save of the model after the fit hold
        for it, for the rounds of the fit up to
        `_MODEL_ROUNDS_COUNTED` (`_num_boost_round`): the booster that trained, with
        `_MODEL_BYTES_PER_LEAF_SET` per leaf a tree may have (`num_leaves`), and its text, with
        `_MODEL_BYTES_PER_TREE` per tree and `_MODEL_BYTES_PER_LEAF` per leaf, where a tree has no more
        leaves than the rows of the fit give it (`min_data_in_leaf` rows per leaf). A fit for quantiles
        keeps one booster per level, and the levels after the first count `_MODEL_BYTES_PER_TREE_KEPT` per
        tree and `_MODEL_BYTES_PER_LEAF_KEPT` per leaf, as does the first booster of a `dart_retrain`. A
        fit that keeps more than `_MODEL_ROUNDS_COUNTED` rounds holds more than is counted.
        """
        if hyperparameters is None:
            hyperparameters = {}
        num_classes = (
            num_classes if num_classes else 1
        )  # num_classes could be None after initialization if it's a regression problem
        data_mem_usage_bytes = (
            data_mem_usage * 5 + data_mem_usage / 4 * num_classes
        )  # TODO: Extremely crude approximation, can be vastly improved
        n_trees_per_estimator = num_classes if num_classes > (1 if soft_labels else 2) else 1
        row_mem_usage = (num_samples + num_samples_val) * _ROW_BYTES
        num_leaves = cls._num_leaves(hyperparameters)
        objective = hyperparameters.get("objective")  # a search space is neither a name nor a function
        objective_name = objective.rstrip().lower() if isinstance(objective, str) else None
        if num_quantile_levels or objective_name in _OBJECTIVES_THAT_RENEW_LEAVES:
            threads = cls._num_threads(hyperparameters, num_cpus)
            if _is_count(num_leaves):
                threads = min(threads, max(int(num_leaves), 1))
            row_mem_usage += (num_samples + num_samples_val) * _ROW_BYTES_LEAF_RENEWAL + threads * min(
                _LEAF_RENEWAL_BYTES_PER_THREAD_AND_ROW * num_samples, _LEAF_RENEWAL_BYTES_PER_THREAD_MAX
            )
        if not metric_in_python:
            row_mem_usage_per_tree = (num_samples + num_samples_val) * _ROW_BYTES_PER_TREE
        elif metric_on_fit_rows:
            row_mem_usage_per_tree = (num_samples + num_samples_val) * _ROW_BYTES_PER_TREE_PYTHON_METRIC_ROW
        elif num_samples_val:
            row_mem_usage_per_tree = (
                num_samples * _ROW_BYTES_PER_TREE + num_samples_val * _ROW_BYTES_PER_TREE_PYTHON_METRIC_ROW
            )
        else:
            row_mem_usage_per_tree = num_samples * _ROW_BYTES_PER_TREE_PYTHON_METRIC
        if soft_labels or callable(objective):
            row_mem_usage_per_tree += num_samples * _ROW_BYTES_PER_TREE_PYTHON_OBJECTIVE
        data_mem_usage_bytes = max(
            data_mem_usage_bytes,
            construction_mem_usage + row_mem_usage,
            training_mem_usage + row_mem_usage + row_mem_usage_per_tree * n_trees_per_estimator,
        )

        max_bins = hyperparameters.get("max_bins", 255)
        # Memory usage of histogram based on https://github.com/microsoft/LightGBM/issues/562#issuecomment-304524592
        histogram_mem_usage_bytes = 20 * max_bins * num_features * num_leaves
        histogram_mem_usage_bytes_max = hyperparameters.get("histogram_pool_size", None)
        if histogram_mem_usage_bytes_max is not None:
            histogram_mem_usage_bytes_max *= 1e6  # Convert megabytes to bytes, `histogram_pool_size` is in MB.
            if histogram_mem_usage_bytes > histogram_mem_usage_bytes_max:
                histogram_mem_usage_bytes = histogram_mem_usage_bytes_max
        histogram_mem_usage_bytes *= 1.2  # Add a 20% buffer

        mem_size_per_estimator = n_trees_per_estimator * num_leaves * 100  # very rough estimate
        n_estimators = hyperparameters.get("num_boost_round", DEFAULT_NUM_BOOST_ROUND)
        n_estimators_min = min(n_estimators, 5000)
        mem_size_estimators = (
            n_estimators_min * mem_size_per_estimator
        )  # memory estimate after fitting up to 5000 estimators
        if _is_count(num_leaves):
            leaves_set = max(int(num_leaves), 1)
            leaves = leaves_set
            if num_samples:
                leaves = min(leaves, max(num_samples // cls._min_data_in_leaf(hyperparameters), 1))
            trees = min(cls._num_boost_round(hyperparameters), _MODEL_ROUNDS_COUNTED) * n_trees_per_estimator
            # the booster that trained, and its text while `lgb.train` writes it and reads it back
            trained = trees * leaves_set * _MODEL_BYTES_PER_LEAF_SET
            converted = trees * (_MODEL_BYTES_PER_TREE + leaves * _MODEL_BYTES_PER_LEAF)
            mem_size_estimators = max(mem_size_estimators, trained + converted)
            # the boosters kept next to it: the other levels of a fit for quantiles, the first of a retrain
            kept = max(num_quantile_levels - 1, 0) + bool(hyperparameters.get("dart_retrain"))
            mem_size_estimators += kept * trees * (_MODEL_BYTES_PER_TREE_KEPT + leaves * _MODEL_BYTES_PER_LEAF_KEPT)

        # Fixed overhead of a LightGBM fit (library init, threading buffers): measured
        # ~25-40 MB regardless of data size; without it small fits are underestimated 3-10x.
        fixed_overhead_bytes = 50e6

        approx_mem_size_req = (
            fixed_overhead_bytes + data_mem_usage_bytes + histogram_mem_usage_bytes + mem_size_estimators
        )
        return int(approx_mem_size_req)

    def _fit(
        self,
        X,
        y,
        X_val=None,
        y_val=None,
        time_limit=None,
        num_gpus=0,
        num_cpus=0,
        sample_weight=None,
        sample_weight_val=None,
        verbosity=2,
        **kwargs,
    ):
        try_import_lightgbm()  # raise helpful error message if LightGBM isn't installed
        start_time = time.time()
        ag_params = self._get_ag_params()
        params = self._get_model_params()
        generate_curves = ag_params.get("generate_curves", False)

        if generate_curves:
            X_test = kwargs.get("X_test", None)
            y_test = kwargs.get("y_test", None)
        else:
            X_test = None
            y_test = None

        if verbosity <= 1:
            log_period = False
        elif verbosity == 2:
            log_period = 1000
        elif verbosity == 3:
            log_period = 50
        else:
            log_period = 1

        stopping_metric, stopping_metric_name = self._get_stopping_metric_internal()

        num_boost_round = params.pop("num_boost_round", DEFAULT_NUM_BOOST_ROUND)
        dart_retrain = params.pop(
            "dart_retrain", False
        )  # Whether to retrain the model to get optimal iteration if model is trained in 'dart' mode.
        if num_gpus != 0:
            if "device" not in params:
                # TODO: lightgbm must have a special install to support GPU: https://github.com/Microsoft/LightGBM/tree/master/python-package#build-gpu-version
                #  Before enabling GPU, we should add code to detect that GPU-enabled version is installed and that a valid GPU exists.
                #  GPU training heavily alters accuracy, often in a negative manner. We will have to be careful about when to use GPU.
                params["device"] = "gpu"
                logger.log(
                    20,
                    "\tWarning: Training LightGBM with GPU. This may negatively impact model quality compared to CPU training.",
                )
        logger.log(15, f"\tFitting {num_boost_round} rounds... Hyperparameters: {params}")

        if "num_threads" not in params:
            params["num_threads"] = num_cpus
        if "objective" not in params:
            params["objective"] = get_lgb_objective(problem_type=self.problem_type)
        if self.problem_type in [MULTICLASS, SOFTCLASS] and "num_classes" not in params:
            params["num_classes"] = self.num_classes
        if "verbose" not in params:
            params["verbose"] = -1

        num_rows_train = len(X)
        dataset_train, dataset_val, dataset_test = self.generate_datasets(
            X=X,
            y=y,
            params=params,
            X_val=X_val,
            y_val=y_val,
            X_test=X_test,
            y_test=y_test,
            sample_weight=sample_weight,
            sample_weight_val=sample_weight_val,
        )
        gc.collect()

        callbacks = []
        valid_names = []
        valid_sets = []
        if dataset_val is not None:
            from .callbacks import early_stopping_custom

            # TODO: Better solution: Track trend to early stop when score is far worse than best score, or score is trending worse over time
            early_stopping_rounds = ag_params.get("early_stop", "adaptive")
            if isinstance(early_stopping_rounds, (str, tuple, list)):
                early_stopping_rounds = self._get_early_stopping_rounds(
                    num_rows_train=num_rows_train, strategy=early_stopping_rounds
                )
            if early_stopping_rounds is None:
                early_stopping_rounds = 999999
            reporter = kwargs.get("reporter", None)
            train_loss_name = self._get_train_loss_name() if reporter is not None else None
            if train_loss_name is not None:
                if "metric" not in params or params["metric"] == "":
                    params["metric"] = train_loss_name
                elif train_loss_name not in params["metric"]:
                    params["metric"] = f"{params['metric']},{train_loss_name}"
            # early stopping callback will be added later by QuantileBooster if problem_type==QUANTILE
            early_stopping_callback_kwargs = dict(
                stopping_rounds=early_stopping_rounds,
                metrics_to_use=[("valid_set", stopping_metric_name)],
                max_diff=None,
                start_time=start_time,
                time_limit=time_limit,
                ignore_dart_warning=True,
                verbose=False,
                manual_stop_file=False,
                reporter=reporter,
                train_loss_name=train_loss_name,
            )
            callbacks += [
                # Note: Don't use self.params_aux['max_memory_usage_ratio'] here as LightGBM handles memory per iteration optimally.  # TODO: Consider using when ratio < 1.
                early_stopping_custom(**early_stopping_callback_kwargs)
            ]
            valid_names = ["valid_set"] + valid_names
            valid_sets = [dataset_val] + valid_sets
        else:
            early_stopping_callback_kwargs = None

        from lightgbm.callback import log_evaluation, record_evaluation

        if log_period is not None:
            callbacks.append(log_evaluation(period=log_period))

        train_params = {
            "params": params,
            "train_set": dataset_train,
            "num_boost_round": num_boost_round,
            "valid_names": valid_names,
            "valid_sets": valid_sets,
            "callbacks": callbacks,
            "keep_training_booster": generate_curves,
        }

        if generate_curves:
            scorers = ag_params.get("curve_metrics", [self.eval_metric])
            use_curve_metric_error = ag_params.get("use_error_for_curve_metrics", False)
            metric_names = [scorer.name for scorer in scorers]

            if stopping_metric_name in metric_names:
                # The stopping metric is already reported under its name, so the curve's copy needs another one.
                # Only the reported name changes: the Scorer is shared (often the object `get_metric` returns), so
                # renaming it would rename the metric for the whole process.
                idx = metric_names.index(stopping_metric_name)
                metric_names[idx] = f"_{stopping_metric_name}"

            custom_metrics = [
                lgb_utils.func_generator(
                    metric=scorer,
                    is_higher_better=scorer.greater_is_better_internal,
                    needs_pred_proba=not scorer.needs_pred,
                    problem_type=self.problem_type,
                    error=use_curve_metric_error,
                    name=metric_name,
                )
                for scorer, metric_name in zip(scorers, metric_names)
            ]

            eval_results = {}
            train_params["callbacks"].append(record_evaluation(eval_results))
            train_params["feval"] = custom_metrics

            if dataset_test is not None:
                train_params["valid_names"] = ["train_set", "test_set"] + train_params["valid_names"]
                train_params["valid_sets"] = [dataset_train, dataset_test] + train_params["valid_sets"]
            else:
                train_params["valid_names"] = ["train_set"] + train_params["valid_names"]
                train_params["valid_sets"] = [dataset_train] + train_params["valid_sets"]

        # NOTE: lgb stops based on first metric if more than one
        if not isinstance(stopping_metric, str):
            if generate_curves:
                train_params["feval"].insert(0, stopping_metric)
            else:
                train_params["feval"] = stopping_metric
        elif isinstance(stopping_metric, str):
            if "metric" not in train_params["params"] or train_params["params"]["metric"] == "":
                train_params["params"]["metric"] = stopping_metric
            elif stopping_metric not in train_params["params"]["metric"]:
                train_params["params"]["metric"] = f"{stopping_metric},{train_params['params']['metric']}"

        if self.problem_type == SOFTCLASS:
            train_params["params"]["objective"] = lgb_utils.softclass_lgbobj
            train_params["params"]["num_classes"] = self.num_classes
        elif self.problem_type == QUANTILE:
            train_params["params"]["quantile_levels"] = self.quantile_levels

        # Train LightGBM model:
        # Note that self.model contains a <class 'lightgbm.basic.Booster'> not a LightBGMClassifier or LightGBMRegressor object
        from lightgbm.basic import LightGBMError

        with warnings.catch_warnings():
            # Filter harmless warnings introduced in lightgbm 3.0, future versions plan to remove: https://github.com/microsoft/LightGBM/issues/3379
            warnings.filterwarnings("ignore", message="Overriding the parameters from Reference Dataset.")
            warnings.filterwarnings("ignore", message="categorical_column in param dict is overridden.")
            try:
                self.model = train_lgb_model(
                    early_stopping_callback_kwargs=early_stopping_callback_kwargs, **train_params
                )
            except LightGBMError:
                if train_params["params"].get("device", "cpu") not in ["gpu", "cuda"]:
                    raise
                else:
                    if train_params["params"]["device"] == "gpu":
                        logger.warning(
                            "Warning: GPU mode might not be installed for LightGBM, "
                            "GPU training raised an exception. Falling back to CPU training..."
                            "Refer to LightGBM GPU documentation: "
                            "https://github.com/Microsoft/LightGBM/tree/master/python-package#build-gpu-version"
                            "One possible method is:"
                            "\tpip uninstall lightgbm -y"
                            "\tpip install lightgbm --install-option=--gpu"
                        )
                    elif train_params["params"]["device"] == "cuda":
                        # Current blocker for using CUDA over GPU: https://github.com/microsoft/LightGBM/issues/6828
                        # Note that device="cuda" works if AutoGluon (and therefore LightGBM) is installed via conda.
                        logger.warning(
                            "Warning: CUDA mode might not be installed for LightGBM, "
                            "CUDA training raised an exception. Falling back to CPU training..."
                            "Refer to LightGBM CUDA documentation: "
                            "https://github.com/Microsoft/LightGBM/tree/master/python-package#build-cuda-version"
                        )
                    train_params["params"]["device"] = "cpu"
                    self.model = train_lgb_model(
                        early_stopping_callback_kwargs=early_stopping_callback_kwargs, **train_params
                    )
            retrain = False
            if train_params["params"].get("boosting_type", "") == "dart":
                if dataset_val is not None and dart_retrain and (self.model.best_iteration != num_boost_round):
                    retrain = True
                    if time_limit is not None:
                        time_left = time_limit + start_time - time.time()
                        if time_left < 0.5 * time_limit:
                            retrain = False
                    if retrain:
                        logger.log(15, "Retraining LGB model to optimal iterations ('dart' mode).")
                        train_params.pop("callbacks", None)
                        train_params.pop("valid_sets", None)
                        train_params.pop("valid_names", None)
                        train_params["num_boost_round"] = self.model.best_iteration
                        self.model = train_lgb_model(**train_params)
                    else:
                        logger.log(15, "Not enough time to retrain LGB model ('dart' mode)...")

        if generate_curves:

            def og_name(key):
                if key == f"_{stopping_metric_name}":
                    return stopping_metric_name
                return key

            def filter(d, keys):
                return {og_name(key): d[key] for key in keys if key in d}

            curves = {"train": filter(eval_results["train_set"], metric_names)}
            if X_val is not None:
                curves["val"] = filter(eval_results["valid_set"], metric_names)
            if X_test is not None:
                curves["test"] = filter(eval_results["test_set"], metric_names)

            if f"_{stopping_metric_name}" in metric_names:
                idx = metric_names.index(f"_{stopping_metric_name}")
                metric_names[idx] = stopping_metric_name

            self.save_learning_curves(metrics=metric_names, curves=curves)

        if dataset_val is not None and not retrain:
            self.params_trained["num_boost_round"] = self.model.best_iteration
        else:
            self.params_trained["num_boost_round"] = self.model.current_iteration()

    def _predict_proba(self, X, num_cpus=0, **kwargs) -> np.ndarray:
        X = self.preprocess(X, **kwargs)

        y_pred_proba = self.model.predict(X, num_threads=num_cpus)
        return self._post_process_predictions(y_pred_proba=y_pred_proba)

    def _post_process_predictions(self, y_pred_proba) -> np.ndarray:
        if self.problem_type == QUANTILE:
            # y_pred_proba is a pd.DataFrame, need to convert
            y_pred_proba = y_pred_proba.to_numpy()
        if self.problem_type in [REGRESSION, QUANTILE, MULTICLASS]:
            return y_pred_proba
        elif self.problem_type == BINARY:
            if len(y_pred_proba.shape) == 1:
                return y_pred_proba
            elif y_pred_proba.shape[1] > 1:
                return y_pred_proba[:, 1]
            else:
                return y_pred_proba
        elif self.problem_type == SOFTCLASS:  # apply softmax
            y_pred_proba = np.exp(y_pred_proba)
            y_pred_proba = np.multiply(y_pred_proba, 1 / np.sum(y_pred_proba, axis=1)[:, np.newaxis])
            return y_pred_proba
        else:
            if len(y_pred_proba.shape) == 1:
                return y_pred_proba
            elif y_pred_proba.shape[1] > 2:  # Should this ever happen?
                return y_pred_proba
            else:  # Should this ever happen?
                return y_pred_proba[:, 1]

    @staticmethod
    def _clean_column_name_for_lgb(column_name):
        """Clean column names while keeping most semantic meaning."""
        if not isinstance(column_name, str):
            return column_name
        for symbol in ['"', ",", ":", "{", "}", "[", "]", " "]:
            column_name = column_name.replace(symbol, "_")
        return column_name

    @classmethod
    def _rename_columns(cls, features: list) -> dict:
        """
        Generate a deterministic, one-to-one mapping from original feature names to
        LightGBM-safe, unique column names.

        This method:
        - Cleans feature names using `_clean_column_name_for_lgb`
        - Resolves naming collisions by appending numeric suffixes (`_2`, `_3`, ...)
        - Guarantees that all output column names are unique
        - Guarantees a strict 1-to-1 mapping between input features and output names

        The mapping is deterministic with respect to input order. If two or more
        features clean to the same base name, the first occurrence keeps the base
        name and subsequent occurrences receive incrementing suffixes.

        Parameters
        ----------
        features : list
            List of feature names. All entries must be unique under Python equality
            semantics (e.g., `"a"` and `"a"` or `1` and `True` are considered duplicates).

        Returns
        -------
        dict
            Mapping from original feature name to a unique, cleaned column name
            suitable for use in LightGBM.

        Raises
        ------
        ValueError
            If `features` contains duplicate entries, since a dictionary cannot
            represent a one-to-one mapping in that case.

        """
        if len(features) != len(set(features)):
            raise ValueError("features contains duplicates; cannot create 1-to-1 mapping with a dict.")

        unique_features = set()
        features_map = {}
        for feature in features:
            cleaned_feature = cls._clean_column_name_for_lgb(feature)

            unique_feature = cleaned_feature
            if unique_feature in unique_features:
                is_unique = False
                count = 2
                while not is_unique:
                    unique_feature = f"{cleaned_feature}_{count}"
                    if unique_feature not in unique_features:
                        is_unique = True
                    else:
                        count += 1
            unique_features.add(unique_feature)
            features_map[feature] = unique_feature
        return features_map

    def _preprocess_nonadaptive(self, X: pd.DataFrame, is_train: bool = False, **kwargs):
        X = super()._preprocess_nonadaptive(X=X, **kwargs)

        if is_train:
            self._requires_remap = False
            for column in X.columns:
                if isinstance(column, str):
                    new_column = re.sub(r'[",:{}[\]\s]', "", column)
                    if new_column != column:
                        self._requires_remap = True
                        break
            if self._requires_remap:
                self._features_internal_map = self._rename_columns(features=list(X.columns))
                self._features_internal_lgbm = [self._features_internal_map[feature] for feature in list(X.columns)]

        if not self._requires_remap:
            return X

        X_new = X.copy(deep=False)
        X_new.columns = self._features_internal_lgbm

        # Update feature metadata
        if is_train:
            new_feature_metadata = self._feature_metadata.rename_features(self._features_internal_map)
            self._preprocess_set_features_internal(X=X_new, feature_metadata=new_feature_metadata)

        return X_new

    def generate_datasets(
        self,
        X: DataFrame,
        y: Series,
        params: dict,
        X_val=None,
        y_val=None,
        X_test=None,
        y_test=None,
        sample_weight=None,
        sample_weight_val=None,
        sample_weight_test=None,
        save=False,
        init_train=None,
        init_val=None,
        init_test=None,
    ):
        lgb_dataset_params_keys = ["two_round"]  # Keys that are specific to lightGBM Dataset object construction.
        data_params = {key: params[key] for key in lgb_dataset_params_keys if key in params}.copy()

        X = self.preprocess(X, y=y, is_train=True)
        if X_val is not None:
            X_val = self.preprocess(X_val)
        if X_test is not None:
            X_test = self.preprocess(X_test)
        # TODO: Try creating multiple Datasets for subsets of features, then combining with Dataset.add_features_from(), this might avoid memory spike

        y_og = None
        y_val_og = None
        y_test_og = None
        if self.problem_type == SOFTCLASS:
            y_og = np.array(y)
            y = None
            if X_val is not None:
                y_val_og = np.array(y_val)
                y_val = None
            if X_test is not None:
                y_test_og = np.array(y_test)
                y_test = None

        # X, W_train = self.convert_to_weight(X=X)
        dataset_train = construct_dataset(
            x=X,
            y=y,
            location=os.path.join("self.path", "datasets", "train"),
            params=data_params,
            save=save,
            weight=sample_weight,
            init_score=init_train,
        )
        # dataset_train = construct_dataset_lowest_memory(X=X, y=y, location=self.path + 'datasets/train', params=data_params)
        if X_val is not None:
            # X_val, W_val = self.convert_to_weight(X=X_val)
            dataset_val = construct_dataset(
                x=X_val,
                y=y_val,
                location=os.path.join(self.path, "datasets", "val"),
                reference=dataset_train,
                params=data_params,
                save=save,
                weight=sample_weight_val,
                init_score=init_val,
            )
            # dataset_val = construct_dataset_lowest_memory(X=X_val, y=y_val, location=self.path + 'datasets/val', reference=dataset_train, params=data_params)
        else:
            dataset_val = None

        if X_test is not None:
            dataset_test = construct_dataset(
                x=X_test,
                y=y_test,
                location=os.path.join(self.path, "datasets", "test"),
                reference=dataset_train,
                params=data_params,
                save=save,
                weight=sample_weight_test,
                init_score=init_test,
            )
        else:
            dataset_test = None

        if self.problem_type == SOFTCLASS:
            if y_og is not None:
                dataset_train.softlabels = y_og
            if y_val_og is not None:
                dataset_val.softlabels = y_val_og
            if y_test_og is not None:
                dataset_test.softlabels = y_test_og
        return dataset_train, dataset_val, dataset_test

    def _get_train_loss_name(self):
        if self.problem_type == BINARY:
            train_loss_name = "binary_logloss"
        elif self.problem_type == MULTICLASS:
            train_loss_name = "multi_logloss"
        elif self.problem_type == REGRESSION:
            train_loss_name = "l2"
        else:
            raise ValueError(f"unknown problem_type for LGBModel: {self.problem_type}")
        return train_loss_name

    def _get_early_stopping_rounds(self, num_rows_train, strategy="auto"):
        return get_early_stopping_rounds(num_rows_train=num_rows_train, strategy=strategy)

    @staticmethod
    def _is_gpu_lgbm_installed():
        # Taken from https://github.com/microsoft/LightGBM/issues/3939
        try_import_lightgbm()
        import lightgbm

        rng = np.random.RandomState(42)
        data = rng.rand(25, 2)
        label = rng.randint(2, size=25)

        try:
            train_data = lightgbm.Dataset(data, label=label)
            params = {
                "device": "gpu",
                "verbose": -1,
            }
            gbm = lightgbm.train(params, num_boost_round=10, train_set=train_data)
            return True
        except Exception:
            return False

    @staticmethod
    def _is_cuda_lgbm_installed():
        # Taken from https://github.com/microsoft/LightGBM/issues/3939
        try_import_lightgbm()
        import lightgbm

        rng = np.random.RandomState(42)
        data = rng.rand(25, 2)
        label = rng.randint(2, size=25)

        try:
            train_data = lightgbm.Dataset(data, label=label)
            params = {
                "device": "cuda",
                "verbose": -1,
            }
            gbm = lightgbm.train(params, num_boost_round=10, train_set=train_data)
            return True
        except Exception:
            return False

    def _ag_params(self) -> set:
        return {"early_stop", "generate_curves", "curve_metrics", "use_error_for_curve_metrics"}

    @classmethod
    def _class_tags(cls):
        return {
            "can_estimate_memory_usage_static_lite": True,
            "supports_learning_curves": True,
        }

    def _more_tags(self):
        # `can_refit_full=True` because num_boost_round is communicated at end of `_fit`
        return {"can_refit_full": True}

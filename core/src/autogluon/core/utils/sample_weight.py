"""Sample weights for a model that cannot use them: rows repeated in proportion to their weight."""

from __future__ import annotations

import numpy as np


def resample_positions_by_weight(sample_weight, labels=None, random_state: int | None = 0) -> np.ndarray:
    """Row positions that stand in for sample weights.

    A model that is fitted without weights on the rows at the returned positions sees each row about
    as often as its weight says. With ``m`` rows of positive weight, row ``i`` is expected
    ``e_i = m * w_i / sum(w)`` times, and it occurs ``floor(e_i)`` or ``ceil(e_i)`` times with that
    expectation (systematic resampling over a random order of the rows). The counts therefore
    differ from the exact proportion by less than one copy per row, which a draw with replacement
    does not guarantee.

    Consequences of the rule:

    - Equal weights return every row of positive weight once, so nothing changes for them.
    - A row of weight zero never occurs.
    - The result has ``m`` positions, at most the number of rows, so the fit data does not grow.
    - A row whose weight is far below the mean weight can be left out. With ``labels`` given, a
      class that would lose all of its rows this way keeps one, drawn by weight among the rows of
      the class. This adds at most one position per class.

    Parameters
    ----------
    sample_weight : array-like of shape (n_rows,)
        The weights. They must be finite and not negative, and at least one must be positive.
    labels : array-like of shape (n_rows,), default = None
        The class of each row. If given, every class with a row of positive weight occurs in the result.
    random_state : int | None, default = 0
        Seed of the draw. The same weights, labels and seed give the same positions.

    Returns
    -------
    positions : np.ndarray of int64
        Positions into the rows in ascending order, so the copies of a row are adjacent.
    """
    weights = np.asarray(sample_weight, dtype=np.float64)
    if weights.ndim != 1:
        raise ValueError(f"sample_weight must have one dimension, got shape {weights.shape}.")
    if not np.isfinite(weights).all() or (weights < 0).any():
        raise ValueError("sample_weight must be finite and not negative to resample rows by it.")
    positive = weights > 0
    num_positive = int(positive.sum())
    if num_positive == 0:
        raise ValueError("sample_weight must be positive for at least one row to resample rows by it.")

    rng = np.random.default_rng(random_state)
    num_rows = len(weights)
    positive_weights = weights[positive]
    if positive_weights.min() == positive_weights.max():
        counts = positive.astype(np.int64)
    else:
        expected = weights * (num_positive / weights.sum())
        order = rng.permutation(num_rows)
        cumulative = np.cumsum(expected[order])
        # the total is `num_positive` up to rounding; the exact value makes the counts add up to it
        cumulative[-1] = num_positive
        steps = np.floor(cumulative + rng.random())
        counts = np.empty(num_rows, dtype=np.int64)
        counts[order] = np.diff(steps, prepend=0.0).astype(np.int64)

    if labels is not None:
        labels = np.asarray(labels)
        if labels.shape != weights.shape:
            raise ValueError(f"labels must have the shape of sample_weight, got {labels.shape} and {weights.shape}.")
        present = set(np.unique(labels[counts > 0]).tolist())
        for label in np.unique(labels[positive]).tolist():
            if label not in present:
                rows = np.flatnonzero(positive & (labels == label))
                probabilities = weights[rows] / weights[rows].sum()
                counts[rng.choice(rows, p=probabilities)] = 1

    return np.repeat(np.arange(num_rows, dtype=np.int64), counts)

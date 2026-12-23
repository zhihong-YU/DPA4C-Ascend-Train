"""Build a static index map for one fixed-shape training graph.

These helpers return only integer indices. Every application must verify the
live inputs on the device before a loss is consumed or an update is committed.
"""

import numpy as np


def reverse_plan(edge):
    """Pair unique directed non-self edges. The final two columns are guards."""
    table = np.asarray(edge)
    if table.ndim != 2 or table.shape[0] != 2 or table.dtype != np.int64:
        raise ValueError("Expected a two-row int64 edge table")
    n = table.shape[1]
    if n < 4 or n % 2 or n >= 2**21:
        raise ValueError("Expected complete pairs followed by two guards")
    i, j = table[:, :-2]
    base = 1 + int(max(i.max(), j.max()))
    if min(i.min(), j.min()) < 0 or base > 2**31 or np.any(i == j):
        raise ValueError("Expected bounded non-self edges")
    keys = i * base + j
    if np.unique(keys).size != n - 2:
        raise ValueError("Duplicate directed edge")
    lo = np.flatnonzero(i < j)
    hi = np.flatnonzero(i > j)
    hi = hi[np.argsort(keys[hi])]
    lo = lo[np.argsort(j[lo] * base + i[lo])]
    if not np.array_equal(i[lo], j[hi]) or not np.array_equal(j[lo], i[hi]):
        raise ValueError("Missing reverse edge")
    order = np.argsort(lo)
    left = np.r_[lo[order], n - 2]
    right = np.r_[hi[order], n - 1]
    inverse = np.empty(n, dtype=np.int32)
    inverse[left] = inverse[right] = np.arange(n // 2, dtype=np.int32)
    return left.astype(np.int32), right.astype(np.int32), inverse


def equal_plan(radii):
    """Group exactly equal, finite, nonnegative radii without any tolerance."""
    values = np.asarray(radii).ravel()
    if values.dtype != np.float32 or not 0 < values.size < 2**21:
        raise ValueError("Expected a nonempty FP32 radius vector")
    if not np.isfinite(values).all() or values.min() < 0 or values.max() > 1.0e10:
        raise ValueError("Invalid radius")
    _, head, back, lengths = np.unique(
        values, return_index=True, return_inverse=True, return_counts=True
    )
    back = back.reshape(-1)
    order = np.argsort(back, kind="stable")
    ptr = np.r_[0, np.cumsum(lengths)]
    if not np.array_equal(values[head][back], values):
        raise ValueError("Invalid representative mapping")
    if not np.array_equal(np.sort(order), np.arange(len(values))):
        raise ValueError("A directed edge is missing")
    if not np.array_equal(back[order], np.repeat(np.arange(len(head)), lengths)):
        raise ValueError("A reduction segment is invalid")
    return tuple(x.astype(np.int32) for x in (head, order, ptr, back))

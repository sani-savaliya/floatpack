"""Shared helpers for floatpack tests."""

from __future__ import annotations

import numpy as np


def bits_equal(a: np.ndarray, b: np.ndarray) -> bool:
    """Compare two float arrays by their raw IEEE-754 bit patterns.

    Using a bit view (rather than ``==``) is essential: NaN != NaN under
    value equality, but two NaNs with identical bit patterns must be treated
    as a successful lossless round trip.
    """
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    uint = np.uint64 if a.dtype == np.float64 else np.uint32
    return bool(np.array_equal(a.view(uint), b.view(uint)))

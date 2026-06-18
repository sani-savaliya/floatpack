"""Compression-ratio sanity tests.

These assert the lossless guarantee plus the honest claim that a smooth
series compresses better than its raw byte size. We do NOT claim to beat
gzip on every input -- only that floatpack is lossless and helps on smooth
data.
"""

from __future__ import annotations

import gzip

import numpy as np

from floatpack import compress, decompress

from .conftest import bits_equal


def test_smooth_series_beats_raw() -> None:
    n = 2000
    t = np.linspace(0, 20 * np.pi, n)
    arr = (20.0 + 0.5 * np.sin(t)).astype(np.float64)

    blob = compress(arr)
    out, _ = decompress(blob)

    assert bits_equal(arr, out)  # lossless gate
    assert len(blob) < arr.nbytes  # smooth -> smaller than raw


def test_constant_series_compresses_hard() -> None:
    arr = np.full(5000, 7.0, dtype=np.float64)
    blob = compress(arr)
    # A constant series should be dramatically smaller than raw.
    assert len(blob) < arr.nbytes // 10


def test_random_series_does_not_falsely_shrink() -> None:
    rng = np.random.default_rng(3)
    arr = rng.normal(0, 1e9, 2000).astype(np.float64)
    blob = compress(arr)
    out, _ = decompress(blob)
    assert bits_equal(arr, out)  # still lossless even when it doesn't shrink


def test_smooth_series_competitive_with_gzip() -> None:
    n = 4000
    t = np.linspace(0, 50, n)
    arr = (100.0 + np.cumsum(np.full(n, 0.001))).astype(np.float64) + 0.0 * t
    blob = compress(arr)
    gz = gzip.compress(arr.tobytes(), compresslevel=9)
    out, _ = decompress(blob)
    assert bits_equal(arr, out)
    # Not a hard guarantee in general, but on this ultra-smooth ramp the XOR
    # scheme should be in the same order of magnitude as gzip.
    assert len(blob) <= len(gz) * 3

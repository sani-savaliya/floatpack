"""Round-trip tests for the optional paired timestamp stream."""

from __future__ import annotations

import numpy as np
import pytest

from floatpack import compress, decompress

from .conftest import bits_equal


def test_regular_timestamps_roundtrip() -> None:
    n = 300
    values = np.linspace(0, 10, n).astype(np.float64)
    ts = (np.arange(n) * 1000 + 1_700_000_000_000).astype(np.int64)
    out, out_ts = decompress(compress(values, ts))
    assert bits_equal(values, out)
    assert out_ts is not None
    assert np.array_equal(out_ts, ts)


def test_irregular_timestamps_roundtrip() -> None:
    rng = np.random.default_rng(7)
    n = 200
    values = rng.normal(size=n).astype(np.float32)
    jitter = rng.integers(-50, 50, size=n)
    ts = (np.arange(n) * 1000 + np.cumsum(jitter) + 1000).astype(np.int64)
    out, out_ts = decompress(compress(values, ts))
    assert bits_equal(values, out)
    assert np.array_equal(out_ts, ts)


def test_single_timestamp() -> None:
    values = np.array([1.5], dtype=np.float64)
    ts = np.array([12345], dtype=np.int64)
    out, out_ts = decompress(compress(values, ts))
    assert bits_equal(values, out)
    assert np.array_equal(out_ts, ts)


def test_two_timestamps() -> None:
    values = np.array([1.5, 2.5], dtype=np.float64)
    ts = np.array([100, 250], dtype=np.int64)
    out, out_ts = decompress(compress(values, ts))
    assert np.array_equal(out_ts, ts)


def test_empty_with_timestamps() -> None:
    values = np.array([], dtype=np.float64)
    ts = np.array([], dtype=np.int64)
    out, out_ts = decompress(compress(values, ts))
    assert len(out) == 0
    assert out_ts is not None and len(out_ts) == 0


def test_large_gap_uses_fallback_bucket() -> None:
    # A large delta-of-delta forces the 32-bit fallback path.
    values = np.zeros(4, dtype=np.float64)
    ts = np.array([0, 1, 1_000_000, 1_000_001], dtype=np.int64)
    out, out_ts = decompress(compress(values, ts))
    assert np.array_equal(out_ts, ts)


def test_timestamp_length_mismatch_raises() -> None:
    values = np.array([1.0, 2.0], dtype=np.float64)
    ts = np.array([1], dtype=np.int64)
    with pytest.raises(ValueError):
        compress(values, ts)


def test_timestamp_non_integer_raises() -> None:
    values = np.array([1.0, 2.0], dtype=np.float64)
    ts = np.array([1.0, 2.0], dtype=np.float64)
    with pytest.raises(ValueError):
        compress(values, ts)


def test_timestamp_dod_out_of_int32_range_raises() -> None:
    # Construct timestamps whose delta-of-delta blows past int32.
    values = np.zeros(3, dtype=np.float64)
    huge = 5 * 10**9  # > 2**31
    ts = np.array([0, 0, huge], dtype=np.int64)
    with pytest.raises(ValueError):
        compress(values, ts)

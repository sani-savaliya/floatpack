"""Error-path and input-validation tests."""

from __future__ import annotations

import numpy as np
import pytest

from floatpack import (
    FormatError,
    UnsupportedDtypeError,
    compress,
    decompress,
)
from floatpack.codec import _HEADER, _MAGIC


def test_unsupported_dtype_raises() -> None:
    arr = np.array([1, 2, 3], dtype=np.int32)
    with pytest.raises(UnsupportedDtypeError):
        compress(arr)


def test_non_array_values_raises() -> None:
    with pytest.raises(ValueError):
        compress([1.0, 2.0])  # type: ignore[arg-type]


def test_multidim_values_raises() -> None:
    arr = np.ones((3, 3), dtype=np.float64)
    with pytest.raises(ValueError):
        compress(arr)


def test_decompress_too_short_raises() -> None:
    with pytest.raises(FormatError):
        decompress(b"FP01")


def test_decompress_bad_magic_raises() -> None:
    header = _HEADER.pack(b"XXXX", 0, 0, 0, 0, 0)
    with pytest.raises(FormatError):
        decompress(header)


def test_decompress_unknown_dtype_raises() -> None:
    header = _HEADER.pack(_MAGIC, 99, 0, 0, 0, 0)
    with pytest.raises(FormatError):
        decompress(header)


def test_decompress_truncated_value_stream_raises() -> None:
    arr = np.linspace(0, 1, 100).astype(np.float64)
    blob = compress(arr)
    # Chop off the back half of the value stream.
    truncated = blob[: _HEADER.size + 4]
    with pytest.raises(FormatError):
        decompress(truncated)


def test_decompress_non_bytes_raises() -> None:
    with pytest.raises(FormatError):
        decompress(12345)  # type: ignore[arg-type]


def test_decompress_truncated_timestamp_stream_raises() -> None:
    values = np.zeros(50, dtype=np.float64)
    ts = (np.arange(50) * 1000).astype(np.int64)
    blob = compress(values, ts)
    # Drop the last byte of the timestamp stream.
    with pytest.raises(FormatError):
        decompress(blob[:-1])


def test_non_array_timestamps_raises() -> None:
    values = np.array([1.0, 2.0], dtype=np.float64)
    with pytest.raises(ValueError):
        compress(values, [1, 2])  # type: ignore[arg-type]


def test_multidim_timestamps_raises() -> None:
    values = np.array([1.0, 2.0], dtype=np.float64)
    ts = np.array([[1], [2]], dtype=np.int64)
    with pytest.raises(ValueError):
        compress(values, ts)


def test_decompress_accepts_bytearray_and_memoryview() -> None:
    arr = np.array([1.0, 1.0, 1.0], dtype=np.float64)
    blob = compress(arr)
    out_a, _ = decompress(bytearray(blob))
    out_b, _ = decompress(memoryview(blob))
    assert np.array_equal(out_a, arr)
    assert np.array_equal(out_b, arr)

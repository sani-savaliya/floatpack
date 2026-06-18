"""Bit-exact round-trip tests: the #1 requirement.

Every series shape is tested for both float32 and float64. Equality is
checked on the raw bit view so NaN and +/-inf are compared by bit pattern,
not by IEEE value semantics.
"""

from __future__ import annotations

import numpy as np
import pytest

from floatpack import compress, decompress

from .conftest import bits_equal

DTYPES = [np.float64, np.float32]


def _series(kind: str, dtype: np.dtype) -> np.ndarray:
    rng = np.random.default_rng(1234)
    n = 500
    if kind == "constant":
        return np.full(n, 3.14159, dtype=dtype)
    if kind == "ramp":
        return np.linspace(0.0, 100.0, n).astype(dtype)
    if kind == "slow":
        base = np.cumsum(rng.normal(0.0, 0.01, n)) + 20.0
        return base.astype(dtype)
    if kind == "step":
        a = np.full(n // 2, 1.0, dtype=dtype)
        b = np.full(n - n // 2, 999.5, dtype=dtype)
        return np.concatenate([a, b])
    if kind == "random":
        return rng.normal(0.0, 1e6, n).astype(dtype)
    if kind == "zeros":
        return np.zeros(n, dtype=dtype)
    raise ValueError(kind)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize(
    "kind", ["constant", "ramp", "slow", "step", "random", "zeros"]
)
def test_roundtrip_series(kind: str, dtype: np.dtype) -> None:
    arr = _series(kind, dtype)
    out, ts = decompress(compress(arr))
    assert ts is None
    assert out.dtype == arr.dtype
    assert bits_equal(arr, out)


@pytest.mark.parametrize("dtype", DTYPES)
def test_roundtrip_empty(dtype: np.dtype) -> None:
    arr = np.array([], dtype=dtype)
    out, ts = decompress(compress(arr))
    assert ts is None
    assert out.dtype == arr.dtype
    assert len(out) == 0


@pytest.mark.parametrize("dtype", DTYPES)
def test_roundtrip_single(dtype: np.dtype) -> None:
    arr = np.array([42.5], dtype=dtype)
    out, _ = decompress(compress(arr))
    assert bits_equal(arr, out)


@pytest.mark.parametrize("dtype", DTYPES)
def test_roundtrip_nan_inf(dtype: np.dtype) -> None:
    arr = np.array(
        [1.0, np.nan, np.inf, -np.inf, 0.0, -0.0, np.nan, 2.5],
        dtype=dtype,
    )
    out, _ = decompress(compress(arr))
    # Bit-exact: includes NaN-vs-NaN and +0.0-vs-(-0.0) distinctions.
    assert bits_equal(arr, out)


@pytest.mark.parametrize("dtype", DTYPES)
def test_roundtrip_signed_zero_distinct(dtype: np.dtype) -> None:
    arr = np.array([0.0, -0.0, 0.0, -0.0], dtype=dtype)
    out, _ = decompress(compress(arr))
    assert bits_equal(arr, out)


@pytest.mark.parametrize("dtype", DTYPES)
def test_roundtrip_extremes(dtype: np.dtype) -> None:
    info = np.finfo(dtype)
    arr = np.array(
        [info.max, info.min, info.tiny, -info.tiny, info.eps, 0.0],
        dtype=dtype,
    )
    out, _ = decompress(compress(arr))
    assert bits_equal(arr, out)


def test_roundtrip_brute_random_many_seeds() -> None:
    """Hammer the codec with many random arrays to flush out edge cases."""
    rng = np.random.default_rng(99)
    for _ in range(50):
        n = int(rng.integers(0, 64))
        dtype = np.float64 if rng.random() < 0.5 else np.float32
        # Random raw bit patterns reinterpreted as floats -> covers NaN/inf too.
        if dtype == np.float64:
            bits = rng.integers(0, 2**64, size=n, dtype=np.uint64)
            arr = bits.view(np.float64)
        else:
            bits = rng.integers(0, 2**32, size=n, dtype=np.uint32)
            arr = bits.view(np.float32)
        out, _ = decompress(compress(arr))
        assert bits_equal(arr, out)

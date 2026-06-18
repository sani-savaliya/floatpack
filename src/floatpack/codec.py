"""Top-level container format: header + value stream + optional timestamps.

Blob layout (all multi-byte integers little-endian):

    offset  size  field
    0       4     magic  b"FP01"
    4       1     dtype  0 = float64, 1 = float32
    5       1     flags  bit0 = timestamps present
    6       8     n      number of values (uint64)
    14      8     vbits  number of bits in the value stream (uint64)
    22      8     tbits  number of bits in the timestamp stream (uint64)
    30      ...   value-stream bytes  (ceil(vbits / 8))
    ...     ...   timestamp-stream bytes (ceil(tbits / 8), only if flag set)

Storing the exact bit length of each stream lets the reader hand a
correctly-bounded ``BitReader`` to each decoder, so trailing pad bits are
never mistaken for data.
"""

from __future__ import annotations

import struct

import numpy as np

from .bitio import BitReader, BitWriter
from .errors import FormatError, UnsupportedDtypeError
from .timestamps import decode_timestamps, encode_timestamps
from .xor_values import decode_values, encode_values

_MAGIC = b"FP01"
_HEADER = struct.Struct("<4sBBQQQ")  # magic, dtype, flags, n, vbits, tbits
_DTYPE_F64 = 0
_DTYPE_F32 = 1
_FLAG_TIMESTAMPS = 0x01

_DTYPE_BY_CODE = {_DTYPE_F64: np.dtype("<f8"), _DTYPE_F32: np.dtype("<f4")}
_CODE_BY_KIND = {8: _DTYPE_F64, 4: _DTYPE_F32}
_WIDTH_BY_CODE = {_DTYPE_F64: 64, _DTYPE_F32: 32}
_UINT_VIEW = {_DTYPE_F64: np.dtype("<u8"), _DTYPE_F32: np.dtype("<u4")}


def compress(values: np.ndarray, timestamps: np.ndarray | None = None) -> bytes:
    """Losslessly compress a 1-D float array, optionally with timestamps.

    Args:
        values: 1-D numpy array of float32 or float64.
        timestamps: optional 1-D integer array, same length as ``values``,
            encoded with delta-of-delta. Cast to int64.

    Returns:
        The compressed blob as ``bytes``.

    Raises:
        UnsupportedDtypeError: if ``values`` is not float32/float64.
        ValueError: if ``values`` is not 1-D, or ``timestamps`` length or
            dtype is invalid.
    """
    values = _validate_values(values)
    dtype_code = _CODE_BY_KIND[values.dtype.itemsize]
    width = _WIDTH_BY_CODE[dtype_code]

    bit_patterns = _floats_to_bits(values, dtype_code)

    vwriter = BitWriter()
    encode_values(vwriter, bit_patterns, width)
    vbytes = vwriter.to_bytes()
    vbits = vwriter.bit_length

    flags = 0
    tbytes = b""
    tbits = 0
    if timestamps is not None:
        ts_list = _validate_timestamps(timestamps, len(values))
        twriter = BitWriter()
        encode_timestamps(twriter, ts_list)
        tbytes = twriter.to_bytes()
        tbits = twriter.bit_length
        flags |= _FLAG_TIMESTAMPS

    header = _HEADER.pack(
        _MAGIC, dtype_code, flags, len(values), vbits, tbits
    )
    return header + vbytes + tbytes


def decompress(blob: bytes) -> tuple[np.ndarray, np.ndarray | None]:
    """Decompress a blob produced by :func:`compress`.

    Returns:
        A tuple ``(values, timestamps)``. ``timestamps`` is ``None`` if the
        blob carried no timestamp stream.

    Raises:
        FormatError: if the blob is truncated, has a bad magic value, or an
            unknown dtype code.
    """
    if not isinstance(blob, (bytes, bytearray, memoryview)):
        raise FormatError("blob must be bytes-like")
    blob = bytes(blob)
    if len(blob) < _HEADER.size:
        raise FormatError("blob too short to contain a header")

    magic, dtype_code, flags, n, vbits, tbits = _HEADER.unpack_from(blob, 0)
    if magic != _MAGIC:
        raise FormatError(f"bad magic: {magic!r}")
    if dtype_code not in _DTYPE_BY_CODE:
        raise FormatError(f"unknown dtype code: {dtype_code}")

    width = _WIDTH_BY_CODE[dtype_code]
    offset = _HEADER.size

    vlen = (vbits + 7) // 8
    if offset + vlen > len(blob):
        raise FormatError("value stream truncated")
    vbuf = blob[offset : offset + vlen]
    offset += vlen

    vreader = BitReader(vbuf, total_bits=vbits)
    bit_patterns = decode_values(vreader, n, width)
    values = _bits_to_floats(bit_patterns, dtype_code, n)

    timestamps: np.ndarray | None = None
    if flags & _FLAG_TIMESTAMPS:
        tlen = (tbits + 7) // 8
        if offset + tlen > len(blob):
            raise FormatError("timestamp stream truncated")
        tbuf = blob[offset : offset + tlen]
        treader = BitReader(tbuf, total_bits=tbits)
        ts_list = decode_timestamps(treader, n)
        timestamps = np.array(ts_list, dtype=np.int64)

    return values, timestamps


def _validate_values(values: np.ndarray) -> np.ndarray:
    if not isinstance(values, np.ndarray):
        raise ValueError("values must be a numpy ndarray")
    if values.ndim != 1:
        raise ValueError("values must be a 1-D array")
    if values.dtype not in (np.float64, np.float32):
        raise UnsupportedDtypeError(
            f"unsupported dtype {values.dtype!r}; expected float32 or float64"
        )
    # Ensure native contiguous layout for a clean uint view.
    return np.ascontiguousarray(values)


def _validate_timestamps(timestamps: np.ndarray, n: int) -> list[int]:
    if not isinstance(timestamps, np.ndarray):
        raise ValueError("timestamps must be a numpy ndarray")
    if timestamps.ndim != 1:
        raise ValueError("timestamps must be a 1-D array")
    if len(timestamps) != n:
        raise ValueError(
            f"timestamps length {len(timestamps)} != values length {n}"
        )
    if not np.issubdtype(timestamps.dtype, np.integer):
        raise ValueError("timestamps must be an integer array")
    return [int(x) for x in timestamps.astype(np.int64)]


def _floats_to_bits(values: np.ndarray, dtype_code: int) -> list[int]:
    """View float array as unsigned ints of matching width; return as a list."""
    view = values.view(_UINT_VIEW[dtype_code])
    return [int(x) for x in view]


def _bits_to_floats(bits: list[int], dtype_code: int, n: int) -> np.ndarray:
    uint_dt = _UINT_VIEW[dtype_code]
    arr = np.array(bits, dtype=uint_dt) if n else np.empty(0, dtype=uint_dt)
    return arr.view(_DTYPE_BY_CODE[dtype_code])

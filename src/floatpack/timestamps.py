"""Delta-of-delta encoding for an integer timestamp stream.

Algorithm (Gorilla, VLDB 2016, section 4.1.1). Timestamps are stored as
int64. The first timestamp is stored verbatim; the second is stored as a
delta. From the third onward we store the *delta of deltas* (D), which is
zero for perfectly regular sampling and small otherwise. D is encoded with
a variable-length tag, following the Gorilla bucket boundaries:

    D == 0                          -> '0'
    D in [-64, 63]                  -> '10'   + 7-bit  value
    D in [-256, 255]               -> '110'  + 9-bit  value
    D in [-2048, 2047]             -> '1110' + 12-bit value
    otherwise                       -> '1111' + 32-bit value

Values are stored as two's-complement in the field width, so each bucket
uses the exact symmetric range its field can represent (an N-bit two's
complement field holds [-2**(N-1), 2**(N-1) - 1]). This differs cosmetically
from the asymmetric ranges quoted in the Gorilla paper but is what actually
round-trips through fixed-width two's-complement fields. Inputs outside the
int32 range of the final bucket raise ValueError before encoding.

This module operates on Python ints (already extracted as int64 by the
container) so it stays free of numpy specifics.
"""

from __future__ import annotations

from .bitio import BitReader, BitWriter

# (tag_bits, tag_value, field_width, low_inclusive, high_inclusive)
# Ranges are the exact symmetric span of each two's-complement field width.
_BUCKETS = (
    (2, 0b10, 7, -64, 63),
    (3, 0b110, 9, -256, 255),
    (4, 0b1110, 12, -2048, 2047),
)
_FALLBACK_TAG = (4, 0b1111)
_FALLBACK_WIDTH = 32
_INT32_MIN = -(2**31)
_INT32_MAX = 2**31 - 1


def encode_timestamps(writer: BitWriter, ts: list[int]) -> None:
    """Encode int64 timestamps ``ts`` using delta-of-delta."""
    if not ts:
        return

    _write_signed(writer, ts[0], 64)
    if len(ts) == 1:
        return

    prev_delta = ts[1] - ts[0]
    _write_signed(writer, prev_delta, 64)

    for i in range(2, len(ts)):
        delta = ts[i] - ts[i - 1]
        dod = delta - prev_delta
        _write_dod(writer, dod)
        prev_delta = delta


def decode_timestamps(reader: BitReader, count: int) -> list[int]:
    """Decode ``count`` int64 timestamps from ``reader``."""
    if count == 0:
        return []

    out: list[int] = []
    first = _read_signed(reader, 64)
    out.append(first)
    if count == 1:
        return out

    prev_delta = _read_signed(reader, 64)
    prev_ts = first + prev_delta
    out.append(prev_ts)

    for _ in range(count - 2):
        dod = _read_dod(reader)
        delta = prev_delta + dod
        prev_ts = prev_ts + delta
        out.append(prev_ts)
        prev_delta = delta

    return out


def _write_dod(writer: BitWriter, dod: int) -> None:
    if dod == 0:
        writer.write_bit(0)
        return
    for tag_bits, tag_value, width, low, high in _BUCKETS:
        if low <= dod <= high:
            writer.write_bits(tag_value, tag_bits)
            _write_signed(writer, dod, width)
            return
    if dod < _INT32_MIN or dod > _INT32_MAX:
        raise ValueError(
            "delta-of-delta exceeds supported int32 range; "
            "timestamps too irregular for this codec"
        )
    tag_bits, tag_value = _FALLBACK_TAG
    writer.write_bits(tag_value, tag_bits)
    _write_signed(writer, dod, _FALLBACK_WIDTH)


def _read_dod(reader: BitReader) -> int:
    if reader.read_bit() == 0:
        return 0
    if reader.read_bit() == 0:  # tag 10
        return _read_signed(reader, 7)
    if reader.read_bit() == 0:  # tag 110
        return _read_signed(reader, 9)
    if reader.read_bit() == 0:  # tag 1110
        return _read_signed(reader, 12)
    return _read_signed(reader, _FALLBACK_WIDTH)  # tag 1111


def _write_signed(writer: BitWriter, value: int, width: int) -> None:
    """Write ``value`` as a two's-complement integer of ``width`` bits."""
    mask = (1 << width) - 1
    writer.write_bits(value & mask, width)


def _read_signed(reader: BitReader, width: int) -> int:
    """Read a ``width``-bit two's-complement integer."""
    raw = reader.read_bits(width)
    if raw & (1 << (width - 1)):
        return raw - (1 << width)
    return raw

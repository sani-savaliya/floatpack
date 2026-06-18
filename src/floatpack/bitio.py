"""Bit-level writer and reader.

Bits are packed most-significant-bit first within each byte, which keeps
the encoded stream easy to reason about when debugging. The writer
accumulates into a bytearray; the reader consumes from an immutable
``bytes`` buffer and tracks how many bits remain so truncated input is
detected explicitly rather than silently returning zeros.
"""

from __future__ import annotations

from .errors import FormatError


class BitWriter:
    """Append-only writer that packs bits MSB-first into bytes."""

    __slots__ = ("_buf", "_cur", "_nbits", "bit_length")

    def __init__(self) -> None:
        self._buf = bytearray()
        self._cur = 0  # partial byte being filled (0..255)
        self._nbits = 0  # number of bits currently held in _cur (0..7)
        self.bit_length = 0  # total number of bits written so far

    def write_bit(self, bit: int) -> None:
        """Write a single bit (0 or 1)."""
        self._cur = (self._cur << 1) | (bit & 1)
        self._nbits += 1
        self.bit_length += 1
        if self._nbits == 8:
            self._buf.append(self._cur)
            self._cur = 0
            self._nbits = 0

    def write_bits(self, value: int, count: int) -> None:
        """Write the low ``count`` bits of ``value``, MSB-first.

        ``count`` may be 0 (no-op). ``value`` must be non-negative and fit
        in ``count`` bits.
        """
        if count < 0:
            raise ValueError("count must be non-negative")
        if count == 0:
            return
        if value < 0:
            raise ValueError("value must be non-negative")
        if value >> count:
            raise ValueError("value does not fit in count bits")
        for shift in range(count - 1, -1, -1):
            self.write_bit((value >> shift) & 1)

    def to_bytes(self) -> bytes:
        """Return the packed bytes, zero-padding the final partial byte."""
        if self._nbits == 0:
            return bytes(self._buf)
        last = self._cur << (8 - self._nbits)
        return bytes(self._buf) + bytes([last])


class BitReader:
    """Reads bits MSB-first from an immutable buffer with bounds checking."""

    __slots__ = ("_buf", "_total_bits", "_pos")

    def __init__(self, data: bytes, total_bits: int | None = None) -> None:
        """Wrap ``data``.

        ``total_bits`` caps how many bits may be read; it defaults to all
        bits in ``data``. Reading past the cap raises ``FormatError``.
        """
        self._buf = data
        available = len(data) * 8
        if total_bits is None:
            total_bits = available
        if total_bits < 0 or total_bits > available:
            raise ValueError("total_bits out of range for buffer")
        self._total_bits = total_bits
        self._pos = 0

    def read_bit(self) -> int:
        """Read and return a single bit."""
        if self._pos >= self._total_bits:
            raise FormatError("unexpected end of stream while reading bit")
        byte = self._buf[self._pos >> 3]
        bit = (byte >> (7 - (self._pos & 7))) & 1
        self._pos += 1
        return bit

    def read_bits(self, count: int) -> int:
        """Read ``count`` bits MSB-first and return them as an integer."""
        if count < 0:
            raise ValueError("count must be non-negative")
        value = 0
        for _ in range(count):
            value = (value << 1) | self.read_bit()
        return value

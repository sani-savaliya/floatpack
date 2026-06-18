"""Unit tests for the bit-level writer and reader."""

from __future__ import annotations

import pytest

from floatpack.bitio import BitReader, BitWriter
from floatpack.errors import FormatError


def test_single_bits_roundtrip() -> None:
    w = BitWriter()
    pattern = [1, 0, 1, 1, 0, 0, 1, 0, 1, 1, 1]
    for b in pattern:
        w.write_bit(b)
    assert w.bit_length == len(pattern)
    r = BitReader(w.to_bytes(), total_bits=len(pattern))
    assert [r.read_bit() for _ in pattern] == pattern


def test_multibit_values_roundtrip() -> None:
    w = BitWriter()
    w.write_bits(0b101, 3)
    w.write_bits(0xABCD, 16)
    w.write_bits(0, 0)  # no-op
    r = BitReader(w.to_bytes(), total_bits=w.bit_length)
    assert r.read_bits(3) == 0b101
    assert r.read_bits(16) == 0xABCD


def test_write_bits_rejects_overflow() -> None:
    w = BitWriter()
    with pytest.raises(ValueError):
        w.write_bits(0b1000, 3)


def test_write_bits_rejects_negative_value() -> None:
    w = BitWriter()
    with pytest.raises(ValueError):
        w.write_bits(-1, 4)


def test_write_bits_rejects_negative_count() -> None:
    w = BitWriter()
    with pytest.raises(ValueError):
        w.write_bits(1, -1)


def test_reader_past_end_raises() -> None:
    w = BitWriter()
    w.write_bits(1, 3)
    r = BitReader(w.to_bytes(), total_bits=3)
    r.read_bits(3)
    with pytest.raises(FormatError):
        r.read_bit()


def test_reader_total_bits_out_of_range() -> None:
    with pytest.raises(ValueError):
        BitReader(b"\x00", total_bits=9)


def test_reader_negative_count() -> None:
    r = BitReader(b"\xff")
    with pytest.raises(ValueError):
        r.read_bits(-1)


def test_to_bytes_pads_partial_byte() -> None:
    w = BitWriter()
    w.write_bits(0b101, 3)  # 3 bits -> 1 padded byte
    assert w.to_bytes() == bytes([0b10100000])

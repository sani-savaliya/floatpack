"""Gorilla XOR encoding for a stream of IEEE-754 float bit patterns.

Algorithm (Pelkonen et al., "Gorilla: A Fast, Scalable, In-Memory Time
Series Database", VLDB 2016, section 4.1.2):

  * The first value is stored verbatim (full width: 64 or 32 bits).
  * For each subsequent value, XOR its bits with the previous value's bits.
      - If the XOR is zero, store a single ``0`` bit.
      - Otherwise store a ``1`` bit, then a control bit selecting one of:
          0 -> the meaningful bits fall inside the previous (leading,
               trailing) window; store just those meaningful bits.
          1 -> a new window; store leading-zero count (5 bits), the
               meaningful block length (encoded as length-1 over 6 bits),
               then the meaningful bits.

Because the codec works purely on raw bit patterns, NaN and +/-inf round
trip exactly: their bit patterns are XORed and restored like any other.

Widths are parameterised so both float64 (64-bit) and float32 (32-bit) use
the same code path. The leading-zero field is 5 bits (enough for 0..31) for
both widths; this matches Gorilla's float64 design and remains correct for
float32 since leading zeros there never exceed 31.
"""

from __future__ import annotations

from .bitio import BitReader, BitWriter

# 5 bits encodes leading-zero counts 0..31, sufficient for 32- and 64-bit words.
_LEADING_BITS = 5
# 6 bits encodes a meaningful-block length of 1..64 (stored as length-1).
_LENGTH_BITS = 6


def encode_values(writer: BitWriter, bits_list: list[int], width: int) -> None:
    """Encode integer bit patterns ``bits_list`` of ``width`` bits each.

    ``width`` is 64 or 32. The count of values is NOT written here; the
    container is responsible for recording it.
    """
    if not bits_list:
        return

    prev = bits_list[0]
    writer.write_bits(prev, width)

    prev_leading = -1
    prev_trailing = -1

    for cur in bits_list[1:]:
        xor = prev ^ cur
        if xor == 0:
            writer.write_bit(0)
        else:
            writer.write_bit(1)
            leading = _count_leading_zeros(xor, width)
            trailing = _count_trailing_zeros(xor)

            if (
                prev_leading >= 0
                and leading >= prev_leading
                and trailing >= prev_trailing
            ):
                # Reuse previous window: meaningful bits fit inside it.
                writer.write_bit(0)
                block_len = width - prev_leading - prev_trailing
                meaningful = (xor >> prev_trailing) & ((1 << block_len) - 1)
                writer.write_bits(meaningful, block_len)
            else:
                # New window.
                writer.write_bit(1)
                block_len = width - leading - trailing
                writer.write_bits(leading, _LEADING_BITS)
                writer.write_bits(block_len - 1, _LENGTH_BITS)
                meaningful = (xor >> trailing) & ((1 << block_len) - 1)
                writer.write_bits(meaningful, block_len)
                prev_leading = leading
                prev_trailing = trailing
        prev = cur


def decode_values(reader: BitReader, count: int, width: int) -> list[int]:
    """Decode ``count`` bit patterns of ``width`` bits each from ``reader``."""
    if count == 0:
        return []

    out: list[int] = []
    prev = reader.read_bits(width)
    out.append(prev)

    prev_leading = -1
    prev_trailing = -1

    for _ in range(count - 1):
        if reader.read_bit() == 0:
            out.append(prev)
            continue

        if reader.read_bit() == 0:
            # Reuse previous window.
            block_len = width - prev_leading - prev_trailing
            meaningful = reader.read_bits(block_len)
            xor = meaningful << prev_trailing
        else:
            leading = reader.read_bits(_LEADING_BITS)
            block_len = reader.read_bits(_LENGTH_BITS) + 1
            trailing = width - leading - block_len
            meaningful = reader.read_bits(block_len)
            xor = meaningful << trailing
            prev_leading = leading
            prev_trailing = trailing

        cur = prev ^ xor
        out.append(cur)
        prev = cur

    return out


def _count_leading_zeros(value: int, width: int) -> int:
    """Number of leading zero bits in ``value`` within a ``width``-bit word."""
    if value == 0:
        return width
    return width - value.bit_length()


def _count_trailing_zeros(value: int) -> int:
    """Number of trailing zero bits in a non-zero ``value``."""
    # value is guaranteed non-zero by callers.
    return (value & -value).bit_length() - 1

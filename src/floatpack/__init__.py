"""floatpack: lossless compression of floating-point time series.

Implements the Gorilla (Pelkonen et al., VLDB 2016) XOR-based scheme for
floating-point value streams plus delta-of-delta encoding for paired
timestamp streams. The round trip is bit-exact for all finite values as
well as NaN and +/-inf, because compression operates on raw IEEE-754 bit
patterns.

Public API:
    compress(values, timestamps=None) -> bytes
    decompress(blob) -> (values, timestamps | None)
"""

from __future__ import annotations

from .codec import compress, decompress
from .errors import FloatpackError, FormatError, UnsupportedDtypeError

__all__ = [
    "compress",
    "decompress",
    "FloatpackError",
    "FormatError",
    "UnsupportedDtypeError",
    "__version__",
]

__version__ = "0.1.0"

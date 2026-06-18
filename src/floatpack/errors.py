"""Explicit error types for floatpack.

Keeping a small dedicated hierarchy lets callers distinguish bad input
(`UnsupportedDtypeError`) from corrupt or wrong-format data
(`FormatError`) without catching broad built-ins.
"""

from __future__ import annotations


class FloatpackError(Exception):
    """Base class for all errors raised by floatpack."""


class UnsupportedDtypeError(FloatpackError):
    """Raised when an array dtype is not float32 or float64."""


class FormatError(FloatpackError):
    """Raised when a compressed blob is malformed, truncated, or has a bad header."""

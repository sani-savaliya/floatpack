"""Typer-based command line interface for floatpack.

Commands:
    floatpack compress   <series.npy> -o <out.fp>
    floatpack decompress <in.fp>      -o <series.npy>
    floatpack ratio      <series.npy>

The ``ratio`` command prints an honest side-by-side of original bytes,
floatpack bytes, and stdlib gzip bytes. floatpack shines on slowly-varying
series; near-random floats compress poorly and the output says so.
"""

from __future__ import annotations

import gzip
import sys
from pathlib import Path

import numpy as np
import typer

from . import __version__
from .codec import compress, decompress
from .errors import FloatpackError

app = typer.Typer(
    add_completion=False,
    help="Lossless compression of floating-point time series (Gorilla XOR scheme).",
    no_args_is_help=True,
)


def _fail(message: str) -> "typer.Exit":
    typer.secho(f"error: {message}", fg=typer.colors.RED, err=True)
    return typer.Exit(code=1)


def _load_floats(path: Path) -> np.ndarray:
    if not path.exists():
        raise _fail(f"input file not found: {path}")
    try:
        arr = np.load(path, allow_pickle=False)
    except Exception as exc:  # noqa: BLE001 - report any load failure cleanly
        raise _fail(f"could not read .npy file {path}: {exc}")
    if arr.ndim != 1 or arr.dtype not in (np.float32, np.float64):
        raise _fail("input must be a 1-D float32 or float64 .npy array")
    return arr


@app.command()
def version() -> None:
    """Print the floatpack version."""
    typer.echo(__version__)


@app.command(name="compress")
def compress_cmd(
    series: Path = typer.Argument(..., help="Input 1-D float .npy file."),
    out: Path = typer.Option(..., "-o", "--out", help="Output .fp file."),
) -> None:
    """Compress a float .npy series into a .fp blob."""
    arr = _load_floats(series)
    try:
        blob = compress(arr)
    except FloatpackError as exc:
        raise _fail(str(exc))
    out.write_bytes(blob)
    original = arr.nbytes
    typer.echo(
        f"compressed {len(arr)} {arr.dtype} values: "
        f"{original} -> {len(blob)} bytes "
        f"({_ratio_str(original, len(blob))})"
    )


@app.command(name="decompress")
def decompress_cmd(
    blob: Path = typer.Argument(..., help="Input .fp file."),
    out: Path = typer.Option(..., "-o", "--out", help="Output .npy file."),
) -> None:
    """Decompress a .fp blob back into a float .npy series."""
    if not blob.exists():
        raise _fail(f"input file not found: {blob}")
    data = blob.read_bytes()
    try:
        values, _timestamps = decompress(data)
    except FloatpackError as exc:
        raise _fail(str(exc))
    np.save(out, values, allow_pickle=False)
    typer.echo(f"decompressed {len(values)} {values.dtype} values -> {out}")


@app.command()
def ratio(
    series: Path = typer.Argument(..., help="Input 1-D float .npy file."),
) -> None:
    """Report original, floatpack, and gzip sizes with compression ratios."""
    arr = _load_floats(series)
    try:
        blob = compress(arr)
        roundtrip, _ = decompress(blob)
    except FloatpackError as exc:
        raise _fail(str(exc))

    if not _bit_identical(arr, roundtrip):
        raise _fail("round-trip mismatch detected; refusing to report ratios")

    original = arr.nbytes
    fp_bytes = len(blob)
    gz_bytes = len(gzip.compress(arr.tobytes(), compresslevel=9))

    typer.echo(f"values        : {len(arr)} x {arr.dtype}")
    typer.echo(f"original bytes: {original}")
    typer.echo(f"floatpack     : {fp_bytes:>10}  ({_ratio_str(original, fp_bytes)})")
    typer.echo(f"gzip -9       : {gz_bytes:>10}  ({_ratio_str(original, gz_bytes)})")
    typer.echo("round-trip    : EXACT (bit-identical)")
    if fp_bytes >= original:
        typer.echo(
            "note: this series does not compress well with the XOR scheme "
            "(looks near-random); floatpack shines on slowly-varying data."
        )


def _ratio_str(original: int, compressed: int) -> str:
    if compressed == 0:
        return "n/a"
    return f"{original / compressed:.2f}x"


def _bit_identical(a: np.ndarray, b: np.ndarray) -> bool:
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    ua = a.view(np.uint64 if a.dtype == np.float64 else np.uint32)
    ub = b.view(np.uint64 if b.dtype == np.float64 else np.uint32)
    return bool(np.array_equal(ua, ub))


def main() -> None:
    """Entry point used by tests and manual invocation."""
    app()


if __name__ == "__main__":
    sys.exit(app())  # pragma: no cover

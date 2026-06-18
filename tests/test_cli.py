"""CLI tests driven through Typer's test runner."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from typer.testing import CliRunner

from floatpack import __version__
from floatpack.cli import app

from .conftest import bits_equal

runner = CliRunner()


def _write_npy(path: Path, arr: np.ndarray) -> None:
    np.save(path, arr, allow_pickle=False)


def test_version_command() -> None:
    result = runner.invoke(app, ["version"])
    assert result.exit_code == 0
    assert __version__ in result.stdout


def test_compress_then_decompress(tmp_path: Path) -> None:
    arr = (20.0 + 0.5 * np.sin(np.linspace(0, 10, 1000))).astype(np.float64)
    src = tmp_path / "series.npy"
    fp = tmp_path / "series.fp"
    out = tmp_path / "out.npy"
    _write_npy(src, arr)

    r1 = runner.invoke(app, ["compress", str(src), "-o", str(fp)])
    assert r1.exit_code == 0, r1.stdout
    assert fp.exists()

    r2 = runner.invoke(app, ["decompress", str(fp), "-o", str(out)])
    assert r2.exit_code == 0, r2.stdout

    restored = np.load(out)
    assert bits_equal(arr, restored)


def test_ratio_command_smooth(tmp_path: Path) -> None:
    arr = (100.0 + np.cumsum(np.full(3000, 0.001))).astype(np.float64)
    src = tmp_path / "smooth.npy"
    _write_npy(src, arr)
    result = runner.invoke(app, ["ratio", str(src)])
    assert result.exit_code == 0, result.stdout
    assert "floatpack" in result.stdout
    assert "gzip" in result.stdout
    assert "EXACT" in result.stdout


def test_ratio_command_random_warns(tmp_path: Path) -> None:
    rng = np.random.default_rng(5)
    arr = rng.normal(0, 1e9, 2000).astype(np.float64)
    src = tmp_path / "random.npy"
    _write_npy(src, arr)
    result = runner.invoke(app, ["ratio", str(src)])
    assert result.exit_code == 0, result.stdout
    assert "near-random" in result.stdout


def test_missing_file_errors(tmp_path: Path) -> None:
    result = runner.invoke(app, ["ratio", str(tmp_path / "nope.npy")])
    assert result.exit_code == 1
    assert "not found" in result.output


def test_bad_dtype_errors(tmp_path: Path) -> None:
    src = tmp_path / "ints.npy"
    _write_npy(src, np.array([1, 2, 3], dtype=np.int64))
    result = runner.invoke(app, ["compress", str(src), "-o", str(tmp_path / "x.fp")])
    assert result.exit_code == 1
    assert "1-D float32 or float64" in result.output

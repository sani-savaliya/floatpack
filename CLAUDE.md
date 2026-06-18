# floatpack — project notes for Claude

Lossless float / time-series compressor implementing the Gorilla (VLDB 2016)
XOR scheme. Pure Python + numpy. No network, no heavy ML deps.

## Build & Test
```bash
python -m venv .venv
.venv\Scripts\activate
pip install -e ".[dev]"
pytest                          # all tests, quiet
pytest --cov=floatpack --cov-report=term-missing
```

## Layout (src layout)
- `src/floatpack/bitio.py` — MSB-first BitWriter / BitReader (bounds-checked).
- `src/floatpack/xor_values.py` — Gorilla XOR value-stream encode/decode.
- `src/floatpack/timestamps.py` — delta-of-delta timestamp encode/decode.
- `src/floatpack/codec.py` — container header + top-level `compress`/`decompress`.
- `src/floatpack/cli.py` — Typer CLI (`compress`, `decompress`, `ratio`, `version`).
- `src/floatpack/errors.py` — `FloatpackError` hierarchy.
- `tests/` — pytest; round-trip exactness is the gate.

## Invariants (do not break)
1. **Bit-exact round trip** for all inputs incl. NaN/inf/signed-zero. Compare
   via the raw integer bit view (`conftest.bits_equal`), never `==`.
2. All compression works on IEEE-754 bit patterns, never numeric values.
3. The container stores the exact bit length of each stream so the reader can
   bound each `BitReader` and never read pad bits as data.
4. Validate inputs at the boundary; raise explicit `FloatpackError` subtypes.

## Honesty
Only measured claims. floatpack helps on smooth series; near-random floats
compress poorly — the `ratio` command states this.

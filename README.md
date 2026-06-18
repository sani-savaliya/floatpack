# floatpack

Lossless compression of floating-point time series in pure Python (+ numpy).

floatpack implements the **Gorilla** XOR scheme (Pelkonen et al., *"Gorilla:
A Fast, Scalable, In-Memory Time Series Database"*, VLDB 2016) for
floating-point value streams, plus **delta-of-delta** encoding for an
optional paired timestamp stream. The same family of ideas underlies later
work such as **Chimp** (VLDB 2022) and **Elf**, which refine the
leading/trailing-zero encoding for better ratios.

The headline guarantee:

> `decompress(compress(x))` returns **bit-identical** floats for every input
> — including NaN, +/-inf, and signed zero — because compression operates on
> raw IEEE-754 bit patterns, never on numeric values.

## Why XOR works

Consecutive samples in a real time series are usually close. XORing their
IEEE-754 bit patterns produces a word whose meaningful bits are clustered in
the middle, surrounded by leading and trailing zeros. Gorilla stores only
that meaningful block plus a tiny window descriptor. For a constant series
the XOR is zero and each repeat costs a single bit.

## Install

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -e ".[dev]"
```

Runtime dependencies are just `numpy` and `typer`. No network, no torch.

## Library usage

```python
import numpy as np
from floatpack import compress, decompress

values = (20.0 + 0.5 * np.sin(np.linspace(0, 10, 1000))).astype(np.float64)
blob = compress(values)                 # bytes
restored, _timestamps = decompress(blob)

assert np.array_equal(
    restored.view(np.uint64), values.view(np.uint64)  # bit-exact
)

# Optional paired timestamps (int64), delta-of-delta encoded:
ts = (np.arange(1000) * 1000).astype(np.int64)
blob = compress(values, ts)
restored, restored_ts = decompress(blob)
```

Supported value dtypes: `float64` and `float32` (the dtype is stored in the
blob and restored automatically).

## CLI

```bash
floatpack compress   series.npy -o series.fp
floatpack decompress series.fp  -o restored.npy
floatpack ratio      series.npy
```

`ratio` reports original bytes, floatpack bytes, and stdlib gzip bytes with
ratios, and verifies the round trip is bit-exact before printing anything.

Measured examples (`floatpack ratio`, float64, n=4000):

```
# constant series (np.full(4000, 7.0))
original bytes: 32000
floatpack     :        538  (59.48x)
gzip -9       :         87  (367.82x)
round-trip    : EXACT (bit-identical)

# slow random walk (cumsum of small steps, rounded to 3 dp)
original bytes: 32000
floatpack     :      25077  (1.28x)
gzip -9       :       9860  (3.25x)
round-trip    : EXACT (bit-identical)
```

Read these honestly: Gorilla's XOR scheme crushes constant / highly-repeated
data and gives a modest win on smoothly-varying data, but a byte-oriented
compressor like gzip often beats it on float64 random walks (the low mantissa
bits still differ every step). floatpack's value is **lossless, structure-aware
compression with a tiny dependency footprint** — not "always smaller than
gzip". Numbers vary by data; run `floatpack ratio` on your own series.

## Honesty / caveats

- floatpack **shines on slowly-varying series** (sensor readings, prices,
  metrics). Near-random floats have high-entropy XORs and compress poorly —
  on such inputs the blob can be *larger* than raw, and the CLI says so.
- This is a clean, readable reference implementation in Python. It is **not**
  tuned for throughput the way a C/Rust Gorilla implementation would be.
- The timestamp codec targets deltas within the Gorilla buckets up to a
  32-bit fallback; wildly irregular timestamps outside int32 range raise an
  explicit error rather than silently corrupting data.

## Format

See module docstrings in `src/floatpack/codec.py` (container layout),
`xor_values.py` (Gorilla value stream), and `timestamps.py` (delta-of-delta).

## References

- T. Pelkonen et al. *Gorilla: A Fast, Scalable, In-Memory Time Series
  Database.* PVLDB 8(12), 2015/2016.
- P. Liakos, K. Papakonstantinopoulou, Y. Kotidis. *Chimp: Efficient Lossless
  Floating Point Compression for Time Series Databases.* PVLDB 15(11), 2022.
- R. Li et al. *Elf: Erasing-based Lossless Floating-Point Compression.* PVLDB
  16(7), 2023.

## License

Apache-2.0. Copyright 2026 Sunny.

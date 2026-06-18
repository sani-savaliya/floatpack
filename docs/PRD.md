# floatpack — Product Requirements Document

## Problem

Floating-point time series (sensor data, financial ticks, infrastructure
metrics) are expensive to store and move. General-purpose compressors (gzip,
zstd) treat the bytes opaquely and miss the structure of *consecutive samples
being numerically close*. We want a small, auditable, dependency-light tool
that exploits that structure losslessly.

## Goals

1. **Lossless, bit-exact round trip** for every input: `decompress(compress(x))`
   returns bit-identical floats, including NaN, +/-inf, and signed zero.
2. Support `float64` and `float32`; remember the dtype in the blob.
3. Optionally compress a paired integer timestamp stream.
4. Good ratios on slowly-varying series; honest reporting when data is
   near-random.
5. Light dependencies only (`numpy`, `typer`). No network, no ML stack.
6. Small, typed, readable modules with explicit error handling.

## Non-goals

- Beating tuned C/Rust implementations on throughput.
- Lossy / quantized compression.
- Beating gzip/zstd on arbitrary (high-entropy) data.
- Streaming over a socket or multi-column dataframe compression.

## Approach

Baseline = **Gorilla** (Pelkonen et al., VLDB 2016):

- **Value stream:** XOR each value's IEEE-754 bits with the previous value.
  Zero XOR → one `0` bit. Otherwise encode the meaningful bit block via
  leading-zero count + block length, reusing the previous window when the new
  meaningful bits fit inside it.
- **Timestamp stream (optional):** delta-of-delta with Gorilla's
  variable-length buckets (7/9/12-bit, then a 32-bit fallback).

Later refinements (**Chimp**, VLDB 2022; **Elf**, VLDB 2023) improve the
leading/trailing encoding; they are cited as future directions, not
implemented in v0.1.0.

## NaN / inf / signed-zero handling

Because the codec XORs raw bit patterns, special values are not special: their
bit patterns round-trip like any other word. This is verified by dedicated
tests comparing the integer bit view, so NaN-vs-NaN and +0.0-vs-(-0.0) are
preserved exactly.

## Container format

`FP01` magic, dtype code, flags, value count, and the exact bit length of each
stream, followed by the packed value bytes and (optionally) timestamp bytes.
Storing exact bit lengths lets the decoder bound each reader precisely.

## Acceptance criteria

- Parametrized round-trip tests pass for constant / ramp / slow / step /
  random / NaN+inf / empty / single, for both float32 and float64.
- Ratio test: lossless, and smaller than raw on a smooth series.
- Error cases raise explicit `FloatpackError` subtypes.
- `pytest` green; coverage >= 80%.

## CLI

- `floatpack compress <series.npy> -o <s.fp>`
- `floatpack decompress <s.fp> -o <series.npy>`
- `floatpack ratio <series.npy>` → original / floatpack / gzip bytes + ratios.

## Future work

- Chimp / Chimp128 and Elf encodings behind a `--scheme` flag.
- Vectorized inner loops or a native extension for throughput.
- Block framing for very long series and random access.

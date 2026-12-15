# Microscaled (MX) quantization

Qwix supports microscaled qtypes for weights and activations: each block of
consecutive elements along the innermost contracting axis shares one scale.
Set `weight_qtype` and/or `act_qtype` in a `qwix.QtRule` (QT) or
`qwix.QuantizationRule` (PTQ) to one of the qtypes below.

## Formats

| qtype | Element dtype | Block size | Block scale values |
|-------|---------------|------------|--------------------|
| `mxfp8` | `float8_e4m3fn` | 32 | powers of two |
| `mxfp8_16` | `float8_e4m3fn` | 16 | powers of two |
| `mxfp4` | `float4_e2m1fn` | 32 | powers of two |
| `nvfp4` | `float4_e2m1fn` | 16 | rounded to `float8_e4m3fn` |
| `mxint8` | `int8` | 32 | powers of two |
| `mxint4` | `int4` | 32 | powers of two |

The block size is fixed by the qtype: if the rule's `tile_size` is unset, the
block size is used, and any other `tile_size` raises an error. Scales are
stored in a regular floating-point dtype (such as `float32`); only their values
are restricted as listed above.

## Hardware dispatch

`qwix.dot_general` (and `qwix.einsum`, which calls it) routes matmuls with MX
operands as follows:

| Operands | Path |
|----------|------|
| Both MX floating-point (`mxfp8`, `mxfp8_16`, `mxfp4`, `nvfp4`), one contracting axis, same block size | `jax.lax.scaled_dot`: hardware-accelerated on Blackwell GPUs, emulated by JAX on TPU, CPU and older GPUs |
| `mxfp4` weight with a per-token or per-tensor FP8 activation, no batch axes | Weight re-encoded to `float8_e5m2`, then an FP8 matmul |
| Anything else, e.g. multi-axis contractions (such as weight gradients in the backward pass), different block sizes, `mxint8`/`mxint4`, `out_sharding` set, or a `scaled_dot` error | Qwix's reference `dot_general` (emulation) |

## Performance note

The fp8 matmul itself is fast; the activation-quantization + cast plumbing
around it can dominate in full forward passes. Weight caching (PTQ: quantize
the weight once) amortizes weight-quant cost across reuses, but does not
amortize per-call activation quantization. Expect fp8 gains primarily in
large GEMMs with high weight reuse; a full small-model forward may not
benefit at current XLA lowering.

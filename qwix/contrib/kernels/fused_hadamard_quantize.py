# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Fused Hadamard Quantization.

This kernel fuses together the Hadamard transform and the quantization step.

Currently supports doing a Hadamard transform on the final axis and quantizes
with 2d scales. Does not use random keys. For more features, refer to the jax
implementation in qwix. Supports int8 quantization.
"""

import functools

import jax
import jax.experimental.pallas as pl
import jax.experimental.pallas.tpu as pltpu
import jax.numpy as jnp
from qwix.contrib import hadamard_rot

_CORE_AXIS_NAME = "core"


def quantize_a_tile(x, dtype=jnp.int8):
  """Quantizes a tile of LHS values."""
  s = jnp.max(jnp.abs(x), keepdims=True, axis=(-2, -1)) / (
      jnp.iinfo(dtype).max + 0.5
  )
  x = jnp.round(x / s).astype(dtype)
  return x, s


def _validate_tiling(
    m: int,
    n: int,
    bm: int,
    bn: int,
    sm_global: int,
    sn_global: int,
) -> tuple[tuple[int, int], int, int, int, int]:
  """Validates tiling dimensions and returns grid and per-block tile sizes."""
  if m <= 0 or n <= 0:
    raise ValueError(f"Input dimensions must be positive, but got {(m, n)}.")
  if bm <= 0 or bn <= 0 or sm_global <= 0 or sn_global <= 0:
    raise ValueError(
        "Block and scale dimensions must be positive, but got"
        f" {bm=}, {bn=}, {sm_global=}, {sn_global=}."
    )
  if m % bm != 0 or n % bn != 0:
    raise ValueError(
        f"Input shape ({m=}, {n=}) must be divisible by block sizes"
        f" ({bm=}, {bn=})."
    )
  grid = (m // bm, n // bn)
  if sm_global % grid[0] != 0 or sn_global % grid[1] != 0:
    raise ValueError(
        f"Scale shapes ({sm_global=}, {sn_global=}) must be divisible by grid"
        f" dimensions {grid}."
    )
  sm = sm_global // grid[0]
  sn = sn_global // grid[1]
  if bm % sm != 0 or bn % sn != 0:
    raise ValueError(
        "Blockspec dimensions must be divisible by the scale shapes, but got"
        f" {bm=}, {bn=}, {sm=}, {sn=}."
    )
  m_tile_size = bm // sm
  n_tile_size = bn // sn
  return grid, sm, sn, m_tile_size, n_tile_size


def fused_hadamard_quantize_kernel(
    x_hbm: jax.Ref,
    had_mat_hbm: jax.Ref,
    xq_hbm: jax.Ref,
    s_hbm: jax.Ref,
    *,
    bm: int,
    bn: int,
    sm_global: int,
    sn_global: int,
):
  """Fused Hadamard Quantize Kernel.

  Args:
    x_hbm: Reference to the input array in hbm with shape (m, n).
    had_mat_hbm: Reference to the Hadamard matrix in hbm with shape (n //
      sn_global, n // sn_global).
    xq_hbm: Reference to the int8 output array in hbm with shape (m, n).
    s_hbm: Reference to the output scale array in hbm with shape (sm_global,
      sn_global, 1, 1).
    bm: Block size for the m dimension; must divide m.
    bn: Block size for the n dimension; must divide n.
    sm_global: Global scale count for the m dimension; must divide m and be
      divisible by m // bm.
    sn_global: Global scale count for the n dimension; must divide n and be
      divisible by n // bn.

  Raises:
    ValueError: If input shapes, block sizes, scale shapes, or dtypes are
      incompatible.
  """
  if x_hbm.ndim != 2:
    raise ValueError(f"x_hbm must be 2D, but got shape {x_hbm.shape}.")
  m, n = x_hbm.shape
  grid, sm, sn, m_tile_size, n_tile_size = _validate_tiling(
      m, n, bm, bn, sm_global, sn_global
  )
  if xq_hbm.shape != (m, n):
    raise ValueError(
        f"xq_hbm shape {xq_hbm.shape} must match x_hbm shape {(m, n)}."
    )
  if jnp.dtype(xq_hbm.dtype) != jnp.int8:
    raise ValueError(
        f"Only int8 quantization is supported, but got {xq_hbm.dtype}."
    )
  if s_hbm.shape != (sm_global, sn_global, 1, 1):
    raise ValueError(
        f"s_hbm shape {s_hbm.shape} must equal {(sm_global, sn_global, 1, 1)}."
    )
  if had_mat_hbm.shape != (n_tile_size, n_tile_size):
    raise ValueError(
        f"had_mat_hbm shape {had_mat_hbm.shape} must match"
        f" {(n_tile_size, n_tile_size)}."
    )

  # Blockspecs for the kernel
  x_spec = pl.BlockSpec((bm, bn), lambda a, b: (a, b))
  had_mat_spec = pl.BlockSpec(had_mat_hbm.shape, lambda a, b: (0, 0))
  xq_spec = pl.BlockSpec((bm, bn), lambda a, b: (a, b))
  s_spec = pl.BlockSpec((sm, sn, 1, 1), lambda a, b: (a, b, 0, 0))

  # Kernel body
  def kernel_body(
      step: pltpu.PipelineStep,
      x_vmem: jax.Ref,
      had_mat_vmem: jax.Ref,
      xq_vmem: jax.Ref,
      s_vmem: jax.Ref,
  ):
    del step  # Unused.
    # Initialize accumulation buffer
    had_mat = had_mat_vmem[...]

    for nloop in range(sn):
      data_n_slc = pl.Slice(nloop * n_tile_size, n_tile_size)
      x = x_vmem[:, data_n_slc]
      xrot = jnp.matmul(x, had_mat)

      # Quantize
      xq, sx = quantize_a_tile(xrot.reshape(-1, m_tile_size, n_tile_size))

      # Write results
      xq_vmem[:, data_n_slc] = xq.reshape(-1, n_tile_size)
      s_vmem[:, nloop] = sx.reshape(-1, 1, 1)

  # Call the kernel.
  pltpu.emit_pipeline(
      kernel_body,
      grid=grid,
      in_specs=[x_spec, had_mat_spec],
      out_specs=[xq_spec, s_spec],
      core_axis_name=_CORE_AXIS_NAME,
      dimension_semantics=(pltpu.PARALLEL, pltpu.PARALLEL),
      _explicit_indices=True,
  )(x_hbm, had_mat_hbm, xq_hbm, s_hbm)


def fused_hadamard_quantize(
    x: jax.Array,
    *,
    bm: int,
    bn: int,
    sm: int,
    sn: int,
    dtype: jax.typing.DTypeLike = jnp.int8,
    hadamard_power: int,
) -> tuple[jax.Array, jax.Array]:
  """Fused Hadamard Quantization.

  Args:
    x: 2D input array with shape (m, n).
    bm: Block size for the m dimension; must divide m.
    bn: Block size for the n dimension; must divide n.
    sm: Scale count for the m dimension; must divide m and be divisible by m //
      bm.
    sn: Scale count for the n dimension; must divide n and be divisible by n //
      bn.
    dtype: Output quantized dtype. Only int8 is supported.
    hadamard_power: Non-negative power of 2 for the Hadamard matrix, where 2 **
      hadamard_power must equal n // sn.

  Returns:
    A tuple of the quantized array with shape (m, n) and the scales with shape
    (sm, sn).

  Raises:
    ValueError: If dtype is unsupported, x is not 2D, hadamard_power is invalid,
      or block and scale dimensions are not cleanly divisible.
  """
  if jnp.dtype(dtype) != jnp.int8:
    raise ValueError("Only int8 quantization is supported.")
  if x.ndim != 2:
    raise ValueError(f"Input array must be 2D, but got shape {x.shape}.")
  if hadamard_power < 0:
    raise ValueError(
        f"hadamard_power must be non-negative, got {hadamard_power}."
    )
  m, n = x.shape
  _, _, _, _, n_tile_size = _validate_tiling(m, n, bm, bn, sm, sn)
  had_size = 1 << hadamard_power
  if had_size != n_tile_size:
    raise ValueError(
        f"Hadamard matrix size ({had_size}) must match the tile size of the"
        f" unquantized matrix ({n_tile_size})."
    )

  # Create the tensor core mesh
  tc_mesh = pltpu.TensorCoreMesh(axis_name=_CORE_AXIS_NAME)

  # Create the output type
  xq_out_type = jax.core.ShapedArray(x.shape, dtype)
  s_out_type = jax.core.ShapedArray((sm, sn, 1, 1), x.dtype)

  had_mat = hadamard_rot._create_hadamard_matrix(  # pylint: disable=protected-access
      hadamard_power,
      None,
      row_sign_flip=False,
      col_sign_flip=False,
      dtype=jnp.int8,  # pyrefly: ignore[bad-argument-type]
  )[
      0
  ]

  # Create the kernel with kwargs
  kernel = functools.partial(
      fused_hadamard_quantize_kernel,
      bm=bm,
      bn=bn,
      sm_global=sm,
      sn_global=sn,
  )

  # Call the kernel
  xq, s = pl.kernel(
      kernel,
      out_type=[xq_out_type, s_out_type],
      mesh=tc_mesh,
  )(x, had_mat)
  return xq, s.reshape(sm, sn)

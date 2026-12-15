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
"""N:M structured sparse array utilities."""

import dataclasses
import functools

from flax import nnx
import flax.struct
import jax
from jax import numpy as jnp
from jax.experimental import layout
from qwix._src.core import numerics
from qwix._src.core import qarray
from qwix._src.core import sparsity as sparsity_lib


def _validate_sparsity_args(
    shape: tuple[int, ...], *, n: int, m: int, axis: int
) -> int:
  """Validates `1:m` sparsity, non-empty rank >= 2 `shape`, and `axis`."""
  if not 0 < n < m <= 4:
    raise ValueError(f'Expected 0 < n < m <= 4; got {n=}, {m=}.')
  if n != 1:
    raise NotImplementedError(f'Only n == 1 is supported; got {n=}.')
  ndim = len(shape)
  if ndim < 2:
    raise ValueError(f'Expected rank >= 2 for N:M sparsity; got {ndim=}.')
  if 0 in shape:
    raise ValueError(
        f'Expected non-empty dimensions for N:M sparsity; got {shape=}.'
    )
  if not -ndim <= axis < ndim:
    raise ValueError(f'Axis {axis} is out of range for rank {ndim}.')
  return axis % ndim


def _tpu_u2_major_to_minor(x: jax.Array) -> tuple[int, ...] | None:
  """Returns TPU's default `uint2` `major_to_minor` order, or `None` off TPU."""
  devices = jax.devices()
  if not devices or devices[0].platform != 'tpu':
    return None
  sharding = jax.typeof(x).sharding
  if not sharding.mesh.empty and sharding.mesh.are_all_axes_explicit:
    shard_shape = sharding.shard_shape(x.shape)
  else:
    shard_shape = x.shape
  pjrt_layout = devices[0].client.get_default_layout(
      jnp.dtype(jnp.uint2), shard_shape, devices[0]
  )
  return layout.Layout.from_pjrt_layout(pjrt_layout).major_to_minor


def _tpu_to_u2(x: jax.Array) -> jax.Array:
  """Aligns `x` to TPU's `uint2` dimension order before casting to `uint2`."""
  # Pre-align in `x.dtype` to avoid an XLA:TPU 3D+ `uint2` relayout failure.
  u2_order = _tpu_u2_major_to_minor(x)
  if u2_order is not None:
    x = layout.with_layout_constraint(x, layout.Layout(u2_order))
  return x.astype(jnp.uint2)


def _tpu_from_u2(x: jax.Array) -> jax.Array:
  """Pins `uint2` `x` to HBM before casting to `uint8`."""
  # Keep `x` in HBM to avoid an XLA:TPU VMEM `uint2` unpack compiler failure.
  u2_order = _tpu_u2_major_to_minor(x)
  if u2_order is not None:
    x = jax.ffi.ffi_call(
        'xla_color_next_input_hbm',
        x,
        vmap_method='broadcast_all',
        input_layouts=(u2_order,),
        output_layouts=u2_order,
    )(x)
  return x.astype(jnp.uint8)


# `platform_dependent` traces all branches on every host and lowers by array
# placement; `_tpu_u2_major_to_minor` skips TPU PJRT queries on non-TPU hosts.
@jax.jit
def _to_u2(x: jax.Array) -> jax.Array:
  """Casts `x` to `jnp.uint2`, aligning layout on TPU."""
  return jax.lax.platform_dependent(
      x, tpu=_tpu_to_u2, default=lambda y: y.astype(jnp.uint2)
  )


@jax.jit
def _from_u2(indices: jax.Array) -> jax.Array:
  """Casts `jnp.uint2` `indices` to `jnp.uint8`, reading from HBM on TPU."""
  return jax.lax.platform_dependent(
      indices, tpu=_tpu_from_u2, default=lambda y: y.astype(jnp.uint8)
  )


def compress(
    x: jax.Array,
    mask: jax.Array,
    *,
    n: int,
    m: int,
    axis: int,
) -> tuple[jax.Array, jax.Array]:
  """Compresses `x` under a contiguous `1:m` boolean `mask` along `axis`.

  `mask` is expected to contain at most one `True` entry in every contiguous
  group of `m` elements along `axis` (if multiple entries are `True`, the
  lowest offset is selected; if all entries are `False`, offset `0` is selected
  with a zeroed value).

  Args:
    x: Non-empty dense input array of rank >= 2.
    mask: Boolean mask with the same shape as `x`.
    n: Number of kept elements per group (only `n == 1` is supported).
    m: Group size along `axis` (`2 <= m <= 4`).
    axis: Axis along which contiguous groups of `m` elements are compressed.

  Returns:
    A `(values, indices)` pair, each with shape matching `x` except dimension
    `axis` has size `x.shape[axis] // m`. `values` preserves `x.dtype` and
    `indices` has dtype `jnp.uint2` with group-local offsets in `[0, m)`.

  Raises:
    ValueError: If `0 < n < m <= 4` is violated, `x` has rank < 2 or a zero-size
      dimension, `axis` is out of range, `x.shape != mask.shape`, `mask` is not
      boolean, or `x.shape[axis]` is not divisible by `m`.
    NotImplementedError: If `n != 1`.
  """
  axis = _validate_sparsity_args(x.shape, n=n, m=m, axis=axis)
  if x.shape != mask.shape:
    raise ValueError(
        f'x and mask shapes must match; got {x.shape} vs {mask.shape}.'
    )
  if jnp.dtype(mask.dtype) != jnp.bool_:
    raise ValueError(f'mask must have dtype bool; got {mask.dtype}.')
  if x.shape[axis] % m != 0:
    raise ValueError(
        f'Dimension {x.shape[axis]} along axis {axis} of shape {x.shape} is'
        f' not divisible by {m=}.'
    )
  x_moved = jnp.moveaxis(x, axis, -1)
  mask_moved = jnp.moveaxis(mask, axis, -1)
  leading = x_moved.shape[:-1]
  num_groups = x_moved.shape[-1] // m
  x_grouped = x_moved.reshape(*leading, num_groups, m)
  mask_grouped = mask_moved.reshape(*leading, num_groups, m)
  # `jnp.argmax` returns the smallest index on ties (first `True`, or `0` if
  # all `False`), portable across all JAX backends.
  selected_indices = jnp.argmax(mask_grouped, axis=-1, keepdims=True)
  masked = jnp.where(mask_grouped, x_grouped, jnp.zeros_like(x_grouped))
  values = jnp.take_along_axis(masked, selected_indices, axis=-1).reshape(
      *leading, num_groups
  )
  indices = selected_indices.reshape(*leading, num_groups)
  return (
      jnp.moveaxis(values, -1, axis),
      _to_u2(jnp.moveaxis(indices, -1, axis)),
  )


def _validate_compressed_buffers(
    values_shape: tuple[int, ...],
    indices: jax.Array,
    *,
    n: int,
    m: int,
    axis: int,
) -> int:
  """Validates compressed `(values, indices)` shapes, dtype, and `axis`."""
  axis = _validate_sparsity_args(values_shape, n=n, m=m, axis=axis)
  if values_shape != indices.shape:
    raise ValueError(
        f'values and indices shapes must match; got {values_shape} vs'
        f' {indices.shape}.'
    )
  if jnp.dtype(indices.dtype) != jnp.uint2:
    raise ValueError(f'indices must have dtype uint2; got {indices.dtype}.')
  return axis


@flax.struct.dataclass
class SparseArray:
  """A 1:M structured sparse array with compressed values and 2-bit indices.

  Attributes:
    values: Compressed non-zero values (`jax.Array` or symmetric `QArray`) with
      `values.shape[axis] == shape[axis] // sparsity.m`.
    indices: `jnp.uint2` group-local indices in `[0, sparsity.m)` matching the
      compressed value leaf shape.
    sparsity: Static `StructuredSparsity` metadata (`n == 1`) with normalized
      negative `dimension`.
  """

  values: jax.Array | qarray.QArray
  indices: jax.Array
  sparsity: sparsity_lib.StructuredSparsity = flax.struct.field(
      pytree_node=False
  )

  def __post_init__(self):
    if self.sparsity.dimension is None:
      raise ValueError('SparseArray requires sparsity.dimension to be set.')
    if self.sparsity.n != 1:
      raise NotImplementedError(
          f'Only n == 1 is supported; got n={self.sparsity.n}.'
      )
    if self.sparsity.dimension >= 0:
      val_shape = self.values.shape
      ax = _validate_sparsity_args(
          val_shape,
          n=self.sparsity.n,
          m=self.sparsity.m,
          axis=self.sparsity.dimension,
      )
      object.__setattr__(
          self,
          'sparsity',
          dataclasses.replace(self.sparsity, dimension=ax - len(val_shape)),
      )

  @property
  def axis(self) -> int:
    """Returns the normalized negative sparse axis."""
    assert self.sparsity.dimension is not None
    return self.sparsity.dimension

  @property
  def shape(self) -> tuple[int, ...]:
    """Returns the logical dense shape."""
    val_shape = self.values.shape
    ax = _validate_sparsity_args(
        val_shape, n=self.sparsity.n, m=self.sparsity.m, axis=self.axis
    )
    dense_dim = val_shape[ax] * self.sparsity.m
    return val_shape[:ax] + (dense_dim,) + val_shape[ax + 1 :]

  @property
  def ndim(self) -> int:
    """Returns the rank of the logical dense array."""
    return self.values.ndim

  @property
  def dtype(self) -> jnp.dtype:
    """Returns the logical dequantized dtype."""
    return self.values.dtype

  def astype(self, dtype: jax.typing.DTypeLike) -> 'SparseArray':
    """Casts the logical dtype of `values`."""
    return dataclasses.replace(self, values=self.values.astype(dtype))


nnx.register_data_type(SparseArray)


def validate_sparse_array(array: SparseArray) -> None:
  """Validates shape, dtype, and scale invariants of a `SparseArray`."""
  if isinstance(array.values, jax.Array):
    if isinstance(array.indices, jax.Array):
      _validate_compressed_buffers(
          array.values.shape,
          array.indices,
          n=array.sparsity.n,
          m=array.sparsity.m,
          axis=array.axis,
      )
    return
  if not isinstance(array.values, qarray.QArray):
    return
  # `decompress` fills pruned slots with code 0, which must decode to 0.0.
  if not numerics.can_dequant_on_output(array.values.qtype):
    raise ValueError(
        f'Non-uniform qtype {array.values.qtype} is not supported in'
        ' SparseArray.'
    )
  if array.values.zero_point is not None:
    raise ValueError(
        'Asymmetric quantization (zero_point) is not supported in SparseArray.'
    )
  if not all(
      isinstance(x, jax.Array)
      for x in (array.values.qvalue, array.values.scale, array.indices)
  ):
    return
  qarray.validate_qarray(array.values)
  axis = _validate_compressed_buffers(
      array.values.qvalue.shape,
      array.indices,
      n=array.sparsity.n,
      m=array.sparsity.m,
      axis=array.axis,
  )
  if array.values.scale.shape[axis] != 1:
    raise ValueError(
        'Subchannel scale along sparse axis is not supported; got'
        f' scale.shape={array.values.scale.shape} for axis {array.axis}.'
    )
  if qarray.get_tiled_axes(array.values):
    raise ValueError(
        'Only per-channel or per-tensor scales are supported in'
        f' SparseArray; got scale.shape={array.values.scale.shape} vs'
        f' qvalue.shape={array.values.qvalue.shape}.'
    )


def decompress(
    values: jax.Array,
    indices: jax.Array,
    *,
    n: int,
    m: int,
    axis: int,
) -> jax.Array:
  """Reconstructs a dense array from `1:m` compressed `(values, indices)`.

  Args:
    values: Non-empty compressed values of rank >= 2.
    indices: `jnp.uint2` group-local indices in `[0, m)` matching
      `values.shape`.
    n: Number of kept elements per group (only `n == 1` is supported).
    m: Expanded group size along `axis` (`2 <= m <= 4`).
    axis: Compressed axis to expand from `L` to `L * m`.

  Returns:
    Dense array of dtype `values.dtype` with `axis` expanded to
    `values.shape[axis] * m` and zeros placed at unselected positions.

  Raises:
    ValueError: If `0 < n < m <= 4` is violated, `values` has rank < 2 or a
      zero-size dimension, `axis` is out of range, `values.shape !=
      indices.shape`, or `indices` does not have dtype `uint2`.
    NotImplementedError: If `n != 1`.
  """
  axis = _validate_compressed_buffers(
      values.shape, indices, n=n, m=m, axis=axis
  )
  indices_moved = jnp.moveaxis(_from_u2(indices), axis, -1)
  values_moved = jnp.moveaxis(values, axis, -1)
  leading = values_moved.shape[:-1]
  num_groups = values_moved.shape[-1]
  values_bcast = jnp.broadcast_to(
      values_moved[..., None], (*leading, num_groups, m)
  )
  iota = jnp.arange(m, dtype=jnp.uint8)
  out = jnp.where(
      indices_moved[..., None] == iota,
      values_bcast,
      jnp.zeros_like(values_bcast),
  )
  return jnp.moveaxis(out.reshape(*leading, num_groups * m), -1, axis)


def unwrap_variables(array: SparseArray) -> SparseArray:
  """Unwraps any `nnx.Variable` leaves inside `array`."""
  return jax.tree.map(
      lambda x: x.get_raw_value() if isinstance(x, nnx.Variable) else x,
      array,
      is_leaf=lambda x: isinstance(x, nnx.Variable),
  )


def decompress_sparse_array(array: SparseArray) -> qarray.MaybeQArray:
  """Validates `array` and decompresses its values leaf."""
  array = unwrap_variables(array)
  validate_sparse_array(array)
  values = array.values
  dense = decompress(
      values.qvalue if isinstance(values, qarray.QArray) else values,
      array.indices,
      n=array.sparsity.n,
      m=array.sparsity.m,
      axis=array.axis,
  )
  return (
      dataclasses.replace(values, qvalue=dense)
      if isinstance(values, qarray.QArray)
      else dense
  )


def _verify_sparsity_mask_callback(
    is_valid: jax.Array | bool,
    *,
    shape: tuple[int, ...],
    axis: int,
    n: int,
    m: int,
    name: str | None = None,
) -> None:
  if not bool(is_valid):
    target = f"Weight '{name}'" if name else 'Weight'
    raise ValueError(
        f'{target} (shape={shape}, axis={axis}) does not satisfy {n}:{m}'
        ' structured sparsity. Set weight_sparsity_prune=True to prune, or use'
        ' jax.eval_shape/nnx.eval_shape with qwix.quantize_params to load'
        ' pre-pruned weights.'
    )


def quantize(
    value: jax.Array,
    how: qarray.HowToQuantize,
    *,
    name: str | None = None,
) -> SparseArray:
  """Quantizes and 1:M-compresses `value` according to `how`."""
  sp = how.sparsity
  if sp is None or sp.dimension is None:
    raise ValueError(
        'sparse_array.quantize requires how.sparsity with resolved dimension.'
    )
  axis = _validate_sparsity_args(value.shape, n=sp.n, m=sp.m, axis=sp.dimension)
  if any(ax % value.ndim == axis for ax in how.channelwise_axes):
    raise ValueError(
        f'Sparse axis {axis} cannot be in channelwise_axes'
        f' ({tuple(how.channelwise_axes)}).'
    )
  if how.tiled_axes:
    raise NotImplementedError(
        'Subchannel/microscaled quantization'
        f' (tiled_axes={dict(how.tiled_axes)}) is not supported with'
        ' weight_sparsity.'
    )
  if not numerics.can_dequant_on_output(how.qtype):
    raise NotImplementedError(
        f'Non-uniform qtype {how.qtype} is not supported with weight_sparsity.'
    )
  # Each shard needs whole 1:M groups so compressed (K/m) leaves stay evenly
  # sharded and valid for per-shard sparse kernels. Checked where sharding is
  # visible (`value.sharding` on concrete arrays, `jax.typeof` on Explicit
  # meshes; Auto-mesh tracers under `jit` carry no sharding yet).
  sh = getattr(value, 'sharding', None) or jax.typeof(value).sharding
  shard_shape = sh.shard_shape(value.shape)
  if shard_shape[axis] != value.shape[axis] and shard_shape[axis] % sp.m != 0:
    raise ValueError(
        f'Shard size {shard_shape[axis]} along sparse axis {axis} of shape'
        f' {value.shape} is not divisible by m={sp.m}.'
    )

  mask = sparsity_lib.get_sparsity_mask(
      value,
      n_sparsity=sp.n,
      m_sparsity=sp.m,
      axis=axis,
      stride=sp.stride,
  )
  masked = jnp.where(mask, value, jnp.zeros_like(value))
  if not how.sparsity_prune:
    spec = jax.typeof(value).sharding.spec
    if spec.reduced:
      unred = spec.update(reduced=frozenset())
      is_valid = jnp.array_equal(
          jax.sharding.reshard(masked, unred),
          jax.sharding.reshard(value, unred),
      )
    else:
      is_valid = jnp.array_equal(masked, value)
    verify_fn = functools.partial(
        _verify_sparsity_mask_callback,
        shape=value.shape,
        axis=axis,
        n=sp.n,
        m=sp.m,
        name=name,
    )
    if isinstance(is_valid, jax.core.Tracer):
      jax.debug.callback(verify_fn, is_valid, ordered=False)
    else:
      verify_fn(is_valid)

  dense_how = dataclasses.replace(how, sparsity=None, sparsity_prune=False)
  q = qarray.quantize(masked, dense_how)
  if q.zero_point is not None:
    raise NotImplementedError(
        'Asymmetric quantization (zero_point) is not supported with'
        ' weight_sparsity.'
    )
  qvalue_comp, indices = compress(q.qvalue, mask, n=sp.n, m=sp.m, axis=axis)
  return SparseArray(
      values=dataclasses.replace(q, qvalue=qvalue_comp),
      indices=indices,
      sparsity=sp,
  )

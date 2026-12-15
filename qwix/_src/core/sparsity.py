# Copyright 2025 Google LLC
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

"""Basic functionalities for introducing sparsity in neural networks."""

from collections.abc import Sequence
import dataclasses
import re
from typing import Optional

import jax
import jax.numpy as jnp


@dataclasses.dataclass(frozen=True)
class StructuredSparsity:
  """Configuration for N:M structured sparsity.

  Attributes:
    n: Number of non-zero elements retained per group (`0 < n < m <= 4`).
    m: Group size along the sparse dimension (`0 < n < m <= 4`).
    stride: Step between consecutive elements in a group (currently must be 1).
    dimension: Sparse axis index, normalized to a negative axis on
      `SparseArray`.
  """

  n: int
  m: int
  stride: int = 1
  dimension: int | None = None

  def __post_init__(self):
    if not 0 < self.n < self.m <= 4:
      raise ValueError(f'Expected 0 < n < m <= 4; got n={self.n}, m={self.m}.')
    if self.stride <= 0:
      raise ValueError(f'stride must be positive; got stride={self.stride}.')
    if self.stride != 1:
      raise NotImplementedError(
          f'Only stride == 1 is supported; got stride={self.stride}.'
      )


def parse_structured_sparsity(
    spec: str, *, dimension: int | None = None
) -> StructuredSparsity:
  """Parses an `'N:M'` spec such as `'1:4'` into a `StructuredSparsity`."""
  match = re.fullmatch(r'(\d+):(\d+)', spec) if isinstance(spec, str) else None
  if match is None:
    raise ValueError(
        "Expected structured sparsity as an 'N:M' string, e.g. '1:4'; got"
        f' {spec!r}.'
    )
  return StructuredSparsity(int(match[1]), int(match[2]), dimension=dimension)


@dataclasses.dataclass(frozen=True, kw_only=True)
class SparsityRule:
  """DEPRECATED: Sparsity rules that match and configure sparsity behavior.

  Legacy sparsity paths are scheduled for removal. Do not add new callers
  or dependencies.
  """

  # N:M sparsity for weights and activations. If m > 0, sparsity is enabled.
  # 1:4/2:4 and 3:4 sparsity are supported.
  # TODO(shivaniagrawal): Raise value error if
  # weight_sparsity_n >= weight_sparsity_m.
  weight_sparsity_n: int = 0
  weight_sparsity_m: int = 0
  # Apply pruning using this index order. See
  # sparsity.jax.sparsity_core.get_sparsity_mask for details.
  weight_sparsity_order: str = 'R'
  weight_sparsity_block_size: int = 0
  weight_sparsity_offset: int = 0
  weight_sparsity_start_step: int = 0
  weight_sparsity_update_step: int = 1

  eval_mode: bool = False

  activation_sparsity_n: int = 0
  activation_sparsity_m: int = 0
  activation_sparsity_order: str = 'R'
  activation_sparsity_block_size: int = 0
  activation_sparsity_offset: int = 0


def apply_sparsity(
    inputs: jax.Array,
    mask: jax.Array,
    is_channelwise: bool = False,
    pruned_value: Optional[jax.Array] = None,
) -> jax.Array:
  """DEPRECATED: Returns sparsified inputs based on input mask.

  Legacy sparsity paths are scheduled for removal. Do not add new callers
  or dependencies.

  Args:
    inputs: The input tensor.
    mask: The mask to be applied to the input tensor.
    is_channelwise: If true the mask will be treated as a channelwise mask and
      will be broadcast applied to the input tensor.
    pruned_value: If not None, it replaces the value of pruned elements (zeros)
      with the given pruned_value.

  Returns:
    The masked input tensor.
  """
  if is_channelwise:
    mask = mask * jnp.ones_like(inputs).astype(jnp.bool_)
  if pruned_value is not None:
    return jnp.multiply(inputs, ((~mask) * pruned_value + mask))
  else:
    return jnp.where(
        mask,
        inputs,
        jnp.zeros(inputs.shape, inputs.dtype),
    )


def get_sparsity_mask(
    inputs: jax.Array,
    n_sparsity: int = 0,
    m_sparsity: int = 0,
    order: str = 'R',
    block_size: int = 0,
    offset: int = 0,
    *,
    axis: int | None = None,
    stride: int = 1,
) -> jax.Array:
  """Returns sparsified inputs for n:m structured pruning.

  Args:
    inputs: Input array for which N:M pruning mask is computed.
    n_sparsity: Maximum number of non-zero values in each block.
    m_sparsity: Number of values in each block.
    order: Apply pruning using this index order. Supported values are `C`, `R`.
      `C` and `R` indicate column-wise and row-wise masking, respectively.
      Default is `R` indicating to applying N:M sparsity across rows of the
      input matrix. Default is `C` indicating to applying N:M sparsity across
      columns of the input matrix. The choice may intersect with hardware
      capabilities. For a weight tensor `C` corresponds to the reduction
      dimension, and `R' for activations.
    block_size: Number of values in each weight block.
    offset: Indicates the offset between the group of M elements on which
      N:M sparsity is applied. The default is `0` (narrowly-separated),
        indicating that `M` elements are selected from adjacent values in the
        input matrix. Generally, because of the XLA layout (lanes 128/sublanes
        8), another value for offset would be 128 (widely-separated). If offset
        > 0, we only support scenarios where the input array size is equal to
        (offset * m). Offset != 128 may not be best optimized for the memory
        layout.
    axis: Optional axis along which to form the N:M groups. When specified,
      groups of `m_sparsity` elements spaced by `stride` along `axis` keep their
      `n_sparsity` largest magnitudes without flattening other dimensions
      (`order` is ignored, and `block_size > 1` or `offset != 0` is rejected).
    stride: Step along `axis` between elements within each N:M group (`1` for
      contiguous groups; `stride != 1` requires `axis` to be specified).

  Returns:
    A mask that indicates the pruning locations (`True`: kept, `False`:
    pruned).
  """
  if stride <= 0:
    raise ValueError(f'stride must be positive; got {stride=}.')
  if axis is None and stride != 1:
    raise ValueError(
        f'stride != 1 requires an explicit axis; got axis=None, {stride=}.'
    )
  assert (
      n_sparsity <= m_sparsity
  ), f'N must be lower than M for N:M ({n_sparsity}:{m_sparsity}) sparsity.'
  if axis is not None:
    if not -inputs.ndim <= axis < inputs.ndim:
      raise ValueError(
          f'Sparsity axis {axis} is out of range for rank {inputs.ndim}.'
      )
    axis %= inputs.ndim
    shape = inputs.shape
    group_span = m_sparsity * stride
    if shape[axis] % group_span != 0:
      raise ValueError(
          f'Cannot apply {n_sparsity}:{m_sparsity} sparsity along axis {axis}'
          f' of an array with shape {shape}: dimension {shape[axis]} is not'
          f' divisible by M*stride={group_span}.'
      )
    if block_size > 1 or offset != 0:
      raise ValueError(
          'block_size and offset are not supported when sparsifying along an'
          f' explicit axis; got {block_size=}, {offset=}.'
      )
    grouped_shape = (
        shape[:axis]
        + (shape[axis] // group_span, m_sparsity, stride)
        + shape[axis + 1 :]
    )
    magnitudes = jnp.moveaxis(
        jnp.abs(inputs).reshape(grouped_shape), axis + 1, -1
    )
    _, top_k_idx = jax.lax.top_k(magnitudes, k=n_sparsity)
    keep = jnp.any(
        jax.nn.one_hot(top_k_idx, m_sparsity, dtype=jnp.bool_), axis=-2
    )
    return jnp.moveaxis(keep, -1, axis + 1).reshape(shape)
  if order not in ['C', 'R']:
    raise ValueError(f'Index order {order} not supported.')
  if offset < 0:
    raise ValueError(f'Offset value must be positive. You provided {offset}.')

  length = jnp.size(inputs)
  if length % m_sparsity != 0:
    raise ValueError(
        f'inputs size must be divisible by m, provided {length} and'
        f' {m_sparsity}'
    )
  if order not in ['C', 'R']:
    raise ValueError(f'Index order {order} not supported.')

  if block_size > 1:
    blocks = int(length / block_size)
    original_shape = inputs.shape
    if order == 'R':
      inputs_block = inputs.reshape(blocks, block_size, order='C')
    else:
      inputs_trans = jnp.einsum('...ij->...ji', inputs)
      original_shape = inputs_trans.shape
      inputs_block = inputs_trans.reshape(blocks, block_size, order='C')

    def block_score(inputs: jax.Array):
      return jnp.sum(jnp.abs(inputs), axis=-1)

    inputs_block_temp = jnp.apply_along_axis(
        block_score, axis=-1, arr=inputs_block
    )
    mask_shape = tuple((
        original_shape[i]
        if i != len(original_shape) - 1
        else int(original_shape[i] / block_size)
        for i in range(len(original_shape))
    ))
    if order == 'R':
      new_inputs = inputs_block_temp.reshape(mask_shape, order='C')
    else:
      new_inputs = jnp.einsum(
          '...ij->...ji', inputs_block_temp.reshape(mask_shape, order='C')
      )
    inputs = new_inputs

  length = jnp.size(inputs)
  if offset > 0 and length % (offset * m_sparsity) != 0:
    raise ValueError(
        'When offset > 0, we only support an array size (length) equal to '
        f'(offset * m_sparsity). Provided offset = {offset}, '
        f'm_sparsity = {m_sparsity}, length = {length}.'
    )

  inputs = jnp.abs(inputs)
  original_shape = inputs.shape

  if order == 'C':
    inputs = jnp.einsum('...ij->...ji', inputs)
    original_shape = inputs.shape

  prac_offset = 1 if offset == 0 else offset
  if original_shape[-1] % (m_sparsity * prac_offset) == 0:
    group = original_shape[-1] // m_sparsity
    # TODO(shivaniagrawal): we can always split in 3D with offset=1 too and
    # do top-K in -2 dimension.
    if offset > 1:
      new_shape = (*original_shape[:-1], group // offset, m_sparsity, offset)
      inputs = inputs.reshape(new_shape)
      inputs = jnp.einsum('...ij->...ji', inputs)

    new_shape = (*original_shape[:-1], group, m_sparsity)
    inputs_temp = inputs.reshape(new_shape)

  else:
    group = int(length / m_sparsity)
    if offset > 0:
      inputs = inputs.reshape((group // offset, m_sparsity, offset))
      inputs = jnp.einsum('...ij->...ji', inputs)

    inputs_temp = inputs.reshape(group, m_sparsity, order='C')

  _, top_k_indices = jax.lax.top_k(inputs_temp, k=n_sparsity)
  mask = jnp.any(
      jax.nn.one_hot(top_k_indices, m_sparsity, dtype=jnp.bool_), axis=-2
  )

  if offset > 0:
    # NOTE: without meeting this condition, we had flattened the whole matrix
    # and mask as well.
    if original_shape[-1] % (m_sparsity * offset) == 0:
      # group = original_shape[-1] // m_sparsity in this case
      mask = mask.reshape(
          (*original_shape[:-1], group // offset, offset, m_sparsity)
      )
    else:
      # group = length // m_sparsity in this case
      mask = mask.reshape((group // offset, offset, m_sparsity))
    mask = jnp.einsum('...ij->...ji', mask)

  if order == 'R':
    result_mask = mask.reshape(original_shape, order='C')
  else:
    result_mask = jnp.einsum(
        '...ij->...ji', mask.reshape(original_shape, order='C')
    )

  if block_size > 0:
    if order == 'R':
      expanded_mask = jnp.repeat(result_mask, block_size, axis=-1)
    else:
      expanded_mask = jnp.repeat(result_mask, block_size, axis=-2)
    return expanded_mask
  else:
    return result_mask


def mask_along_contracting_axis(
    operand: jax.Array,
    spec: str,
    contracting_dims: Sequence[int],
) -> jax.Array:
  """Masks `operand` with N:M sparsity along its innermost contracting axis.

  Resolves the sparse axis as `max(dim % operand.ndim for dim in
  contracting_dims)`, computes a magnitude-based mask under
  `jax.lax.stop_gradient`, and zeroes pruned entries with `jnp.where` so
  gradients on pruned entries are zero while dense master weights stay intact.

  Args:
    operand: Dense weight array of rank >= 2 with non-empty dimensions.
    spec: Structured sparsity spec string such as `'1:4'` or `'2:4'`.
    contracting_dims: Non-empty sequence of contracting axis indices for
      `operand`.

  Returns:
    Masked array with the same shape and dtype as `operand`.

  Raises:
    ValueError: If `spec` is invalid, `operand` has rank < 2 or a zero-size
      dimension, `contracting_dims` is empty or contains an out-of-range axis,
      or the resolved axis (or its explicit-mesh shard) is not divisible by
      `m * stride`.
  """
  sp = parse_structured_sparsity(spec)
  ndim = operand.ndim
  if ndim < 2 or not contracting_dims:
    raise ValueError(
        'Structured sparsity requires rank >= 2 and at least one'
        f' contracting axis; got {ndim=}, {contracting_dims=}.'
    )
  if 0 in operand.shape:
    raise ValueError(
        'Expected non-empty dimensions for N:M sparsity; got'
        f' shape={operand.shape}.'
    )
  for dim in contracting_dims:
    if not -ndim <= dim < ndim:
      raise ValueError(
          f'Contracting axis {dim} is out of range for rank {ndim}.'
      )
  axis = max(dim % ndim for dim in contracting_dims)
  group_span = sp.m * sp.stride
  zeros_out_sharding = None
  if isinstance(operand, jax.Array):
    sharding = jax.typeof(operand).sharding
    if (
        isinstance(sharding, jax.sharding.NamedSharding)
        and jax.sharding.AxisType.Explicit in sharding.mesh.axis_types
    ):
      zeros_out_sharding = sharding
      if operand.shape[axis] % group_span == 0:
        shard_shape = sharding.shard_shape(operand.shape)
        if (
            shard_shape[axis] != operand.shape[axis]
            and shard_shape[axis] % group_span != 0
        ):
          raise ValueError(
              f'Shard size {shard_shape[axis]} along sparse axis {axis} of'
              f' shape {operand.shape} is not divisible by'
              f' M*stride={group_span}.'
          )
  mask = get_sparsity_mask(
      jax.lax.stop_gradient(operand),
      sp.n,
      sp.m,
      axis=axis,
      stride=sp.stride,
  )
  return jnp.where(
      mask, operand, jnp.zeros_like(operand, out_sharding=zeros_out_sharding)
  )


def get_sparsity_mask_unstructured(
    inputs: jax.Array,
    mask: jax.Array | None,
    prune_rate: jax.Array | float,
) -> jax.Array:
  """DEPRECATED: Computes a sparsity mask to prune a percentage of weights.

  Legacy sparsity paths are scheduled for removal. Do not add new callers
  or dependencies.

  The mask is calculated by thresholding the absolute values of inputs. The
  threshold is the lowest value greater than prune_rate percent of weights, i.e.
  the corresponding percentile.

  The newly pruned weights form a superset of the currently pruned weights if
  the current mask is provided.

  Args:
      inputs: Input tensor.
      mask: Current mask.
      prune_rate: Percentage of weights to prune, value between 0 and 100.

  Returns:
      Sparsity mask.
  """
  if mask is not None:
    inputs = apply_sparsity(inputs, mask)
  inputs_abs = jnp.abs(inputs)
  threshold = jnp.percentile(inputs_abs, prune_rate)
  return jnp.greater(inputs_abs, threshold)


def prune_inputs_n_m(
    inputs: jax.Array,
    *,
    n: int,
    m: int,
    order: str = 'R',
    offset: int = 0,
    axis: int | None = None,
) -> jax.Array:
  """DEPRECATED: Returns pruned array with N:M (structured) pruning.

  Legacy sparsity paths are scheduled for removal. Do not add new callers
  or dependencies.

  N:M pruning makes at most N values non-zero in each block of M consecutive
  values.

  Args:
    inputs: Input array for which N:M pruning mask is computed.
    n: Maximum number of non-zero values in each block.
    m: Number of values in each block.
    order: Apply pruning using this index order. Supported values are `C`, `R`.
      `C` and `R` indicate column-wise and row-wise masking, respectively.
      Default is `R` indicating to applying N:M sparsity across rows of the
      input matrix. The choice may intersect with hardware capabilities. For a
      weight tensor `C` corresponds to the reduction dimension, and `R' for
      activations.
    offset: Indicates the offset between the group of M elements on which
      N:M sparsity is applied. The default is `0` (narrowly-separated),
        indicating that `M` elements are selected from adjacent values in the
        input matrix. Generally, because of the XLA layout (lanes 128/sublanes
        8), another value for offset would be 128 (widely-separated). If offset
        > 0, we only support scenarios where the input array size is equal to
        (offset * m). Offset != 128 may not be best optimized for the memory
        layout.
    axis: Optional axis along which to form the N:M groups.

  Returns:
    An array with the same shape as inputs pruned with N:M strategy.
  """
  mask = get_sparsity_mask(inputs, n, m, order=order, offset=offset, axis=axis)
  return jnp.where(mask, inputs, jnp.zeros(inputs.shape, inputs.dtype))

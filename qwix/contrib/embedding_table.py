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
"""Host quantization utilities for embedding tables."""

from collections.abc import Iterator
import math
from typing import cast

import jax
from jax import numpy as jnp
import numpy as np
from qwix._src.core import numerics
from qwix._src.core import qarray

_DEFAULT_CHUNK_BYTES = 64 * 1024 * 1024
_ABSMAX_EPSILON = np.float32(1e-7)
_INT8_MAX = np.float32(127.0)
_INV_INT8_MAX = np.float32(1.0) / _INT8_MAX
_UINT8_MAX = np.float32(255.0)
_ZERO_OFFSET = np.float32(128.0)
_MAX_ROWS = int(np.iinfo(np.int32).max)


def _parse_calibration_method(
    calibration_method: str,
) -> tuple[float, float] | None:
  """Parses and validates `calibration_method` for `quantize_table`.

  Args:
    calibration_method: Calibration method string (`'absmax'` or
      `'fixed,<lower>,<upper>'`).

  Returns:
    `(lower, upper)` float bounds for `'fixed,<lower>,<upper>'`, or `None` for
    per-row `'absmax'`.
  """
  if not isinstance(calibration_method, str):
    raise ValueError(
        f'Expected calibration_method string; got {calibration_method!r}.'
    )
  method, *args = calibration_method.lower().split(',')
  if method == 'absmax':
    if args:
      raise ValueError(
          f'absmax calibration takes no arguments; got {calibration_method!r}.'
      )
    return None
  if method != 'fixed':
    raise ValueError(
        f'Unsupported calibration_method {calibration_method!r}; expected '
        "'absmax' or 'fixed,<lower>,<upper>'."
    )
  if len(args) != 2:
    raise ValueError(
        'fixed calibration requires exactly two bounds '
        f"'fixed,<lower>,<upper>'; got {calibration_method!r}."
    )
  try:
    lower, upper = float(args[0]), float(args[1])
  except ValueError as err:
    raise ValueError(
        f'Invalid fixed calibration bounds in {calibration_method!r}.'
    ) from err
  if not (math.isfinite(lower) and math.isfinite(upper)):
    raise ValueError(
        f'Bounds must be finite; got lower={lower}, upper={upper}.'
    )
  if lower >= upper:
    raise ValueError(
        f'Expected lower < upper; got lower={lower}, upper={upper}.'
    )
  with np.errstate(over='ignore', divide='ignore', invalid='ignore'):
    range_f32 = np.float32(upper) - np.float32(lower)
    step_f32 = np.float32(range_f32 / _UINT8_MAX)
    inv_step_f32 = np.float32(_UINT8_MAX / range_f32)
  if not (
      np.isfinite(range_f32) and step_f32 > 0 and np.isfinite(inv_step_f32)
  ):
    raise ValueError(
        f'Range [{lower}, {upper}] is not cleanly representable in float32.'
    )
  span = upper - lower
  if abs(128.0 * (span / 255.0) + lower) > 1e-5 * span:
    raise ValueError(
        'fixed calibration requires zero-aligned bounds '
        '(lower = -128 * step, upper = 127 * step where '
        f'step = (upper - lower) / 255); got lower={lower}, upper={upper}.'
    )
  return lower, upper


def _validate_table_shape(shape: tuple[int, ...]) -> tuple[int, int]:
  """Validates a 2D `[N, D]` embedding table shape and returns `(N, D)`."""
  if len(shape) != 2 or not (0 < shape[0] <= _MAX_ROWS) or shape[1] < 1:
    raise ValueError(
        f'Expected 2D table [N, D] with 0 < N <= {_MAX_ROWS} and D >= 1; got'
        f' shape {shape}.'
    )
  return shape[0], shape[1]


def _rows_per_chunk(chunk_bytes: int, row_bytes: int) -> int:
  """Returns the positive row chunk size for a host byte budget."""
  if chunk_bytes <= 0:
    raise ValueError(f'chunk_bytes must be positive; got {chunk_bytes}.')
  return max(1, chunk_bytes // row_bytes)


def _validate_qtable(qtable: qarray.QArray) -> tuple[int, int, bool]:
  """Validates a 2D quantized table and returns `(N, D, per_row_scale)`."""
  num_rows, dim = _validate_table_shape(qtable.shape)
  if qtable.zero_point is not None:
    raise ValueError('Asymmetric quantization (zero_point) is not supported.')
  scale_dtype = jnp.dtype(qtable.scale.dtype)
  if not numerics.should_quantize(scale_dtype):
    raise ValueError(
        f'Unsupported scale dtype {scale_dtype}; expected floating point.'
    )
  if qtable.scale.shape not in ((1, 1), (num_rows, 1)):
    raise ValueError(
        f'Expected scale shape (1, 1) or ({num_rows}, 1); got '
        f'{qtable.scale.shape}.'
    )
  qval_dtype = jnp.dtype(qtable.qvalue.dtype)
  try:
    valid = jnp.dtype(qtable.qtype) == jnp.dtype(
        jnp.int8
    ) and qval_dtype == jnp.dtype(jnp.int8)
  except TypeError:
    valid = False
  if not valid:
    raise ValueError(
        f'Unsupported qtype {qtable.qtype!r} with qvalue dtype {qval_dtype}; '
        'expected int8.'
    )
  return num_rows, dim, qtable.scale.shape[0] > 1


def _iter_f32_chunks(
    table: np.ndarray | jax.Array, rows_per_chunk: int
) -> Iterator[tuple[int, int, np.ndarray]]:
  """Yields `(start, end, f32_chunk)` slices and rejects non-finite values."""
  num_rows = table.shape[0]
  for start in range(0, num_rows, rows_per_chunk):
    end = min(start + rows_per_chunk, num_rows)
    with np.errstate(over='ignore'):
      chunk = np.asarray(table[start:end], dtype=np.float32)
    if not np.isfinite(chunk).all():
      raise ValueError(
          'Expected finite float32-representable values in table '
          f'(rows {start}:{end}).'
      )
    yield start, end, chunk


def quantize_table(
    table: jax.typing.ArrayLike,
    *,
    calibration_method: str = 'absmax',
    chunk_bytes: int = _DEFAULT_CHUNK_BYTES,
) -> qarray.QArray:
  """Quantizes a 2D floating-point embedding table on the host in row chunks.

  Supported `calibration_method` strings (matching Qwix's `<method>[,<args>]`
  convention on `jax-tpu-embedding` SparseCore QAT `int8` grids):
    - `'absmax'`: Per-row symmetric `int8` quantization on `[-127, 127]` with a
      `1e-7` absmax floor and `(N, 1)` `float32` scales.
    - `'fixed,<lower>,<upper>'`: Per-tensor zero-aligned 256-bucket `int8`
      quantization with `(1, 1)` `float32` scale `step = (upper - lower) / 255`.
      Requires `lower = -128 * step` and `upper = 127 * step` (within `1e-5`
      relative tolerance) so `0.0` maps to code `0`; general `lower < upper` and
      literal symmetric `lower == -upper` bounds are rejected (to approximate
      `[-m, m]`, pass `f'fixed,{-128.0 / 127.0 * m},{m}'`).

  Args:
    table: 2D floating-point table of shape `[N, D]` with finite
      float32-representable values.
    calibration_method: Calibration method string (`'absmax'` or
      `'fixed,<lower>,<upper>'`).
    chunk_bytes: Host chunk budget in bytes for peak-memory control.

  Returns:
    A `QArray` whose leaves are host `np.ndarray`s (no default-device
    allocation).

  Raises:
    ValueError: If `calibration_method`, `table` shape or dtype, `chunk_bytes`,
      or any value in `table` (non-finite after float32 conversion) is invalid.
  """
  fixed_bounds = _parse_calibration_method(calibration_method)

  table_arr = (
      table if isinstance(table, (np.ndarray, jax.Array)) else np.asarray(table)
  )
  num_rows, dim = _validate_table_shape(table_arr.shape)
  if not numerics.should_quantize(table_arr.dtype):
    raise ValueError(
        f'Expected floating-point table dtype; got {table_arr.dtype}.'
    )
  rows_per_chunk = _rows_per_chunk(
      chunk_bytes, dim * max(4, table_arr.dtype.itemsize)
  )

  qvalue = np.empty((num_rows, dim), dtype=np.int8)
  if fixed_bounds is not None:
    lower, upper = fixed_bounds
    # Match `jax-tpu-embedding` SparseCore fixed-range QAT's float32 op order
    # (`floor((clip(x, lower, upper) - lower) * (255 / range) + 0.5)`), shift
    # by -128 into signed int8 so 0.0 maps to code 0, always emit float32
    # scales, and avoid JAX tracing overhead on host.
    lower_f32 = np.float32(lower)
    upper_f32 = np.float32(upper)
    range_f32 = np.float32(upper_f32 - lower_f32)
    step = np.float32(range_f32 / _UINT8_MAX)
    inv_step = np.float32(_UINT8_MAX / range_f32)
    for start, end, chunk in _iter_f32_chunks(table_arr, rows_per_chunk):
      q = np.floor(
          (np.clip(chunk, lower_f32, upper_f32) - lower_f32) * inv_step
          + np.float32(0.5)
      )
      qvalue[start:end] = (
          np.clip(q, np.float32(0.0), _UINT8_MAX) - _ZERO_OFFSET
      ).astype(np.int8)
    scale = np.full((1, 1), step, dtype=np.float32)
  else:
    # Match `jax-tpu-embedding` SparseCore absmax QAT bit-for-bit: symmetric
    # [-127, 127] grid (`qarray.quantize` uses bound 127.5), 1e-7 floor,
    # half-up rounding, reciprocal 1/127 scale, and float32 scales.
    scale = np.empty((num_rows, 1), dtype=np.float32)
    for start, end, chunk in _iter_f32_chunks(table_arr, rows_per_chunk):
      absmax = np.maximum(
          np.max(np.abs(chunk), axis=1, keepdims=True), _ABSMAX_EPSILON
      )
      q = np.floor(chunk * (_INT8_MAX / absmax) + np.float32(0.5))
      qvalue[start:end] = np.clip(q, -_INT8_MAX, _INT8_MAX).astype(np.int8)
      scale[start:end] = absmax * _INV_INT8_MAX
  return qarray.QArray(
      cast(jax.Array, qvalue), cast(jax.Array, scale), qtype=jnp.int8
  )


def dequantize_table(
    qtable: qarray.QArray,
    *,
    chunk_bytes: int = _DEFAULT_CHUNK_BYTES,
) -> np.ndarray:
  """Dequantizes a quantized embedding table on host CPU in row chunks.

  Delegates each chunk to `qarray.dequantize`, which multiplies in
  `qtable.scale.dtype` (e.g. `bfloat16`) before converting to `float32`.

  Args:
    qtable: 2D quantized embedding table of shape `[N, D]`.
    chunk_bytes: Host chunk budget in bytes for peak-memory control.

  Returns:
    Host `float32` `np.ndarray` of shape `[N, D]`.

  Raises:
    ValueError: If `qtable` or `chunk_bytes` is invalid.
  """
  num_rows, dim, per_row_scale = _validate_qtable(qtable)
  rows_per_chunk = _rows_per_chunk(chunk_bytes, dim * 4)
  cpu = jax.devices('cpu')[0]
  out = np.empty((num_rows, dim), dtype=np.float32)
  shared_scale = None if per_row_scale else jax.device_put(qtable.scale, cpu)
  for start in range(0, num_rows, rows_per_chunk):
    end = min(start + rows_per_chunk, num_rows)
    qval_chunk = jax.device_put(qtable.qvalue[start:end], cpu)
    scale_chunk = (
        jax.device_put(qtable.scale[start:end], cpu)
        if shared_scale is None
        else shared_scale
    )
    with jax.default_device(cpu):
      chunk_dq = qarray.dequantize(
          qarray.QArray(qval_chunk, scale_chunk, qtype=qtable.qtype)
      )
    out[start:end] = np.asarray(chunk_dq, dtype=np.float32)
  return out

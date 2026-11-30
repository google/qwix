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

import dataclasses
from typing import cast

from absl.testing import absltest
from absl.testing import parameterized
import jax
from jax import numpy as jnp
import numpy as np
from qwix._src.core import qarray
from qwix.contrib import embedding_table

_CALIBRATION_METHODS = (
    ('fixed_range', f'fixed,-1.0,{127.0 / 128.0}'),
    ('row_absmax', 'absmax'),
)


class EmbeddingTableTest(parameterized.TestCase):

  def test_validation_errors(self):
    table = np.ones((4, 8), dtype=np.float32)
    for bad_method, pattern in (
        (None, 'Expected calibration_method string'),
        (object(), 'Expected calibration_method string'),
        (123, 'Expected calibration_method string'),
        ('', 'Unsupported calibration_method'),
        ('minmax', 'Unsupported calibration_method'),
        ('row_absmax', 'Unsupported calibration_method'),
        ('absmax,0.8', 'takes no arguments'),
        ('absmax,', 'takes no arguments'),
        ('fixed', 'exactly two bounds'),
        ('fixed,1.0', 'exactly two bounds'),
        ('fixed,-1.0,1.0,2.0', 'exactly two bounds'),
        ('fixed,a,b', 'Invalid fixed calibration bounds'),
        ('fixed,-inf,1.0', 'Bounds must be finite'),
        ('fixed,-1.0,nan', 'Bounds must be finite'),
        ('fixed,1.0,-1.0', 'Expected lower < upper'),
        ('fixed,0.0,0.0', 'Expected lower < upper'),
        ('fixed,-1.0,1.0', 'zero-aligned bounds'),
        (f'fixed,{-127.0 / 128.0},1.0', 'zero-aligned bounds'),
        ('fixed,-1.0,2.0', 'zero-aligned bounds'),
        ('fixed,-1e308,1e308', 'not cleanly representable in float32'),
        ('fixed,1e39,2e39', 'not cleanly representable in float32'),
        ('fixed,-2e38,2e38', 'not cleanly representable in float32'),
        (
            f'fixed,-1e-38,{127.0 / 128.0 * 1e-38}',
            'not cleanly representable',
        ),
    ):
      with self.subTest(bad_method=bad_method):
        with self.assertRaisesRegex(ValueError, pattern):
          embedding_table.quantize_table(
              table,
              calibration_method=bad_method,  # type: ignore[arg-type]
          )

    for good_method in (
        'absmax',
        'ABSMAX',
        'fixed,-5.12,5.08',
        'FIXED,-5.12,5.08',
        f'fixed,{-128.0 / 127.0},1.0',
        'fixed,-1.00787,1.0',
    ):
      with self.subTest(good_method=good_method):
        embedding_table.quantize_table(table, calibration_method=good_method)

    qtable = embedding_table.quantize_table(table)
    qtable_explicit = embedding_table.quantize_table(
        table, calibration_method='absmax'
    )
    np.testing.assert_array_equal(qtable.qvalue, qtable_explicit.qvalue)
    np.testing.assert_array_equal(qtable.scale, qtable_explicit.scale)

    z = jnp.zeros((4, 8), jnp.int8)
    s = jnp.ones((4, 1), jnp.float32)
    for idx, (bad_qt, pattern) in enumerate((
        (
            qarray.QArray(z, s, zero_point=jnp.zeros((4, 1), jnp.int8)),
            'zero_point',
        ),
        (
            qarray.QArray(jnp.zeros((4, 8), jnp.uint4), s, qtype='nf4'),
            'Unsupported qtype',
        ),
        (
            qarray.QArray(jnp.zeros((4, 8), jnp.uint8), s, qtype=jnp.int8),
            'Unsupported qtype',
        ),
        (
            qarray.QArray(jnp.zeros((4, 8), jnp.uint8), s, qtype=jnp.uint8),
            'Unsupported qtype',
        ),
        (
            qarray.QArray(z, jnp.ones((4, 2), jnp.float32)),
            'Expected scale shape',
        ),
        (
            qarray.QArray(z, jnp.ones((4, 1), jnp.int32)),
            'Unsupported scale dtype',
        ),
    )):
      with self.subTest(idx=idx, pattern=pattern):
        with self.assertRaisesRegex(ValueError, pattern):
          embedding_table.dequantize_table(bad_qt)

    with self.assertRaisesRegex(ValueError, 'chunk_bytes must be positive'):
      embedding_table.quantize_table(table, chunk_bytes=0)
    with self.assertRaisesRegex(ValueError, 'Expected 2D table'):
      embedding_table.quantize_table(np.ones((4,), np.float32))
    with self.assertRaisesRegex(ValueError, 'Expected 2D table'):
      embedding_table.quantize_table(np.zeros((0, 8), np.float32))
    with self.assertRaisesRegex(ValueError, 'Expected 2D table'):
      embedding_table.quantize_table(np.zeros((4, 0), np.float32))
    with self.assertRaisesRegex(ValueError, 'floating-point'):
      embedding_table.quantize_table(np.ones((4, 8), np.int32))
    with self.assertRaisesRegex(ValueError, 'chunk_bytes must be positive'):
      embedding_table.dequantize_table(qtable, chunk_bytes=0)

    for _, calibration_method in _CALIBRATION_METHODS:
      for bad_val, dtype in (
          (np.nan, np.float32),
          (np.inf, np.float32),
          (-np.inf, np.float32),
          (1e39, np.float64),
      ):
        bad_table = np.zeros((4, 4), dtype=dtype)
        bad_table[3, 2] = bad_val
        with self.subTest(
            calibration_method=calibration_method, bad_val=bad_val, dtype=dtype
        ):
          with self.assertRaisesRegex(ValueError, 'finite'):
            embedding_table.quantize_table(
                bad_table,
                calibration_method=calibration_method,
                chunk_bytes=1,
            )

  @parameterized.named_parameters(*_CALIBRATION_METHODS)
  def test_quantize_and_dequantize_table(self, calibration_method):
    rng = np.random.default_rng(0)
    table = rng.uniform(-1.5, 1.5, size=(17, 16)).astype(np.float32)
    table[0] = 0.0  # All-zero row tests absmax epsilon floor and zero tie.

    full = embedding_table.quantize_table(
        table, calibration_method=calibration_method
    )
    self.assertIsInstance(full.qvalue, np.ndarray)
    self.assertIsInstance(full.scale, np.ndarray)
    self.assertIsNone(full.zero_point)

    # Chunk-size invariance on both quantize_table and dequantize_table.
    full_dq = embedding_table.dequantize_table(full)
    for chunk_bytes in (1, 16 * 4 * 3):
      chunked = embedding_table.quantize_table(
          table, calibration_method=calibration_method, chunk_bytes=chunk_bytes
      )
      np.testing.assert_array_equal(chunked.qvalue, full.qvalue)
      np.testing.assert_array_equal(chunked.scale, full.scale)
      np.testing.assert_array_equal(
          embedding_table.dequantize_table(full, chunk_bytes=chunk_bytes),
          full_dq,
      )

    # JAX array inputs (float32 and bfloat16) slice per chunk and still return
    # host NumPy int8 qvalue + float32 scale leaves.
    from_jax = embedding_table.quantize_table(
        jnp.asarray(table),
        calibration_method=calibration_method,
        chunk_bytes=16 * 4 * 3,
    )
    self.assertIsInstance(from_jax.qvalue, np.ndarray)
    self.assertIsInstance(from_jax.scale, np.ndarray)
    np.testing.assert_array_equal(from_jax.qvalue, full.qvalue)
    np.testing.assert_array_equal(from_jax.scale, full.scale)

    bf16_table = jnp.asarray(table, dtype=jnp.bfloat16)
    from_bf16 = embedding_table.quantize_table(
        bf16_table,
        calibration_method=calibration_method,
        chunk_bytes=16 * 4 * 3,
    )
    self.assertIsInstance(from_bf16.qvalue, np.ndarray)
    self.assertIsInstance(from_bf16.scale, np.ndarray)
    self.assertEqual(from_bf16.qvalue.dtype, np.int8)
    self.assertEqual(from_bf16.scale.dtype, np.float32)
    from_bf16_f32 = embedding_table.quantize_table(
        np.asarray(bf16_table, dtype=np.float32),
        calibration_method=calibration_method,
    )
    np.testing.assert_array_equal(from_bf16.qvalue, from_bf16_f32.qvalue)
    np.testing.assert_array_equal(from_bf16.scale, from_bf16_f32.scale)

  def test_dequantize_table_bfloat16_scale(self):
    # dequantize_table multiplies in bfloat16 before upcasting to float32:
    # 127 * 1.0078125 = 127.9921875 -> 128.0 in bf16, and
    # 3 * 1.0078125 = 3.0234375 -> 3.03125 in bf16 (ties to even).
    qvalue = np.array([[-128, 0, 3, 127], [-128, 0, 3, 127]], dtype=np.int8)
    per_tensor = qarray.QArray(
        cast(jax.Array, qvalue),
        cast(jax.Array, np.array([[1.0078125]], dtype=jnp.bfloat16)),
        qtype=jnp.int8,
    )
    dq_per_tensor = embedding_table.dequantize_table(per_tensor, chunk_bytes=1)
    self.assertEqual(dq_per_tensor.dtype, np.float32)
    np.testing.assert_array_equal(
        dq_per_tensor,
        np.array(
            [[-129.0, 0.0, 3.03125, 128.0], [-129.0, 0.0, 3.03125, 128.0]],
            dtype=np.float32,
        ),
    )

    per_row = qarray.QArray(
        cast(jax.Array, qvalue),
        cast(
            jax.Array,
            np.array([[1.0078125], [0.50390625]], dtype=jnp.bfloat16),
        ),
        qtype=jnp.int8,
    )
    dq_per_row = embedding_table.dequantize_table(per_row, chunk_bytes=1)
    self.assertEqual(dq_per_row.dtype, np.float32)
    np.testing.assert_array_equal(
        dq_per_row,
        np.array(
            [[-129.0, 0.0, 3.03125, 128.0], [-64.5, 0.0, 1.515625, 64.0]],
            dtype=np.float32,
        ),
    )

  def test_quantize_table_exact_grids(self):
    # Fixed-range: exact zero-aligned 256-bucket int8 grid inversion
    # (including -128, 0, 127), half-up rounding, and out-of-range clipping.
    grid = np.arange(-128, 128, dtype=np.float32).reshape(2, 128) / np.float32(
        128.0
    )
    fixed_unit = f'fixed,-1.0,{127.0 / 128.0}'
    q_fixed = embedding_table.quantize_table(
        grid, calibration_method=fixed_unit
    )
    self.assertEqual(q_fixed.qtype, jnp.int8)
    self.assertEqual(q_fixed.scale.shape, (1, 1))
    np.testing.assert_array_equal(
        q_fixed.qvalue, np.arange(-128, 128, dtype=np.int8).reshape(2, 128)
    )
    np.testing.assert_array_equal(
        q_fixed.scale, np.array([[0.0078125]], dtype=np.float32)
    )
    np.testing.assert_array_equal(
        embedding_table.dequantize_table(q_fixed), grid
    )
    q_edges = embedding_table.quantize_table(
        np.array(
            [[-2.0, -0.5 / 128.0, 0.0, 0.5 / 128.0, 2.0]], dtype=np.float32
        ),
        calibration_method=fixed_unit,
    )
    np.testing.assert_array_equal(
        q_edges.qvalue, np.array([[-128, 0, 0, 1, 127]], dtype=np.int8)
    )
    # Non-power-of-two range pins float32 `(x - lower) * inv_step` order
    # (`-5.1 -> -128` for [-5.12, 5.08], vs. `-127` for naive `x / step`).
    q_non_unit = embedding_table.quantize_table(
        np.array([[-5.12, -5.1, 0.0, 5.08]], dtype=np.float32),
        calibration_method='fixed,-5.12,5.08',
    )
    np.testing.assert_array_equal(
        q_non_unit.qvalue, np.array([[-128, -128, 0, 127]], dtype=np.int8)
    )

    # Per-row absmax: exact [-127, 127] grid inversion and 1e-7 floor.
    absmax_rows = np.array(
        [
            np.arange(-127, 128, dtype=np.float32),
            np.zeros(255, dtype=np.float32),
        ],
        dtype=np.float32,
    )
    q_abs = embedding_table.quantize_table(
        absmax_rows, calibration_method='absmax'
    )
    self.assertEqual(q_abs.qtype, jnp.int8)
    self.assertEqual(q_abs.scale.shape, (2, 1))
    np.testing.assert_array_equal(
        q_abs.qvalue[0], np.arange(-127, 128, dtype=np.int8)
    )
    np.testing.assert_array_equal(q_abs.qvalue[1], np.zeros(255, dtype=np.int8))
    np.testing.assert_array_equal(
        q_abs.scale,
        np.array([[1.0], [7.874016e-10]], dtype=np.float32),
    )
    np.testing.assert_array_equal(
        embedding_table.dequantize_table(q_abs)[0], absmax_rows[0]
    )
    for alt_qtype in ('int8', np.dtype('int8')):
      np.testing.assert_array_equal(
          embedding_table.dequantize_table(
              dataclasses.replace(q_abs, qtype=alt_qtype)
          )[0],
          absmax_rows[0],
      )
    # Non-unit absmax (4.5) pins both `absmax * (1 / 127)` scale (0.03543307 vs.
    # 0.035433073 for `/ 127`) and `x * (127 / absmax)` op order (-2.25 -> -63
    # vs. -64 for `/ scale`; 2.25 -> 64 vs. 63 for `/ (absmax / 127)`), for both
    # float32 and bfloat16 inputs.
    for table_dtype in (np.float32, jnp.bfloat16):
      q_abs_non_unit = embedding_table.quantize_table(
          np.array([[-4.5, -2.25, 0.0, 2.25, 4.5]], dtype=table_dtype),
          calibration_method='absmax',
      )
      np.testing.assert_array_equal(
          q_abs_non_unit.qvalue,
          np.array([[-127, -63, 0, 64, 127]], dtype=np.int8),
      )
      np.testing.assert_array_equal(
          q_abs_non_unit.scale,
          np.array([[0.03543307]], dtype=np.float32),
      )
    q_one = embedding_table.quantize_table(
        absmax_rows[:1], calibration_method='absmax'
    )
    np.testing.assert_array_equal(
        embedding_table.dequantize_table(q_one), absmax_rows[:1]
    )
    # Half-up ties on half-integers (half-to-even maps -1.5, 0.5, 2.5 to
    # -2, 0, 2 instead of -1, 1, 3).
    q_ties = embedding_table.quantize_table(
        np.array([[-2.5, -1.5, -0.5, 0.5, 1.5, 2.5, 127.0]], dtype=np.float32),
        calibration_method='absmax',
    )
    np.testing.assert_array_equal(
        q_ties.qvalue, np.array([[-2, -1, 0, 1, 2, 3, 127]], dtype=np.int8)
    )


if __name__ == '__main__':
  absltest.main()

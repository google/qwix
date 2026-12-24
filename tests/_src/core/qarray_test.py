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

import dataclasses
import os
from typing import Collection, Mapping

from absl.testing import absltest
from absl.testing import parameterized
import jax
from jax import numpy as jnp
from qwix._src.core import numerics
from qwix._src.core import qarray
from qwix._src.core import sparsity

os.environ['XLA_FLAGS'] = '--xla_force_host_platform_device_count=4'
jax.config.update('jax_threefry_partitionable', False)


class QArrayTest(parameterized.TestCase):

  def _make_array(self, shape, asymmetric=False):
    zero_point = 1 if asymmetric else 0
    return (
        jax.random.normal(jax.random.key(42), shape, jnp.bfloat16) + zero_point
    )

  @parameterized.named_parameters(
      dict(
          testcase_name='int8',
          array_shape=(10, 256, 16),
          qtype=jnp.int8,
          channelwise_axes=[0],
          tiled_axes=dict(),
          calibration_method='absmax',
          expected_mae=0.00765991,
      ),
      dict(
          testcase_name='int4',
          array_shape=(10, 256, 16),
          qtype=jnp.int4,
          channelwise_axes=[0],
          tiled_axes=dict(),
          calibration_method='absmax',
          expected_mae=0.122559,
      ),
      dict(
          testcase_name='int4_subchannel',
          array_shape=(10, 256, 16),
          qtype=jnp.int4,
          channelwise_axes=[0],
          tiled_axes={1: 32},
          calibration_method='absmax',
          expected_mae=0.122559,
      ),
      dict(
          testcase_name='asymmetric',
          array_shape=(10, 256, 16),
          qtype=jnp.int8,
          channelwise_axes=[0],
          tiled_axes=dict(),
          calibration_method='minmax',
          expected_mae=0.00521851,
      ),
      dict(
          testcase_name='asymmetric_subchannel',
          array_shape=(10, 256, 16),
          qtype=jnp.int8,
          channelwise_axes=[0],
          tiled_axes={1: 32},
          calibration_method='minmax',
          expected_mae=0.00521851,
      ),
      dict(
          testcase_name='nf4_tiled',
          array_shape=(10, 256, 16),
          qtype='nf4',
          channelwise_axes=[0],
          tiled_axes={1: 32},
          calibration_method='absmax',
          expected_mae=0.0986328,
      ),
      dict(
          testcase_name='rms_calibration',
          array_shape=(10, 256, 16),
          qtype=jnp.int8,
          channelwise_axes=[0],
          tiled_axes={1: 1 / 8},
          calibration_method='rms,7',
          expected_mae=0.017334,
      ),
      dict(
          testcase_name='fixed_calibration',
          array_shape=(10, 256, 16),
          qtype=jnp.int8,
          channelwise_axes=[0],
          tiled_axes={},
          calibration_method='fixed,3',
          expected_mae=0.00765991,
      ),
      dict(
          testcase_name='mxfp8',
          array_shape=(10, 128, 64),
          qtype='mxfp8',
          channelwise_axes=[0, 1],
          tiled_axes={2: 32},
          calibration_method='absmax',
          expected_mae=0.0223389,
      ),
      dict(
          testcase_name='mxfp4',
          array_shape=(10, 128, 64),
          qtype='mxfp4',
          channelwise_axes=[0, 1],
          tiled_axes={2: 32},
          calibration_method='absmax',
          expected_mae=0.106445,
      ),
      dict(
          testcase_name='nvfp4',
          array_shape=(10, 128, 64),
          qtype='nvfp4',
          channelwise_axes=[0, 1],
          tiled_axes={2: 16},
          calibration_method='absmax',
          expected_mae=0.0893555,
      ),
  )
  def test_quantize_dequantize(
      self,
      array_shape: tuple[int, ...],
      qtype: jax.typing.DTypeLike,
      channelwise_axes: Collection[int],
      tiled_axes: Mapping[int, int],
      calibration_method: str,
      expected_mae: float,
  ):
    array = self._make_array(array_shape, calibration_method == 'minmax')

    how = qarray.HowToQuantize(
        qtype=qtype,
        channelwise_axes=channelwise_axes,
        tiled_axes=tiled_axes,
        calibration_method=calibration_method,
    )
    q_array = qarray.quantize(array, how)
    dq_array = qarray.dequantize(q_array)

    expected_scale_shape = list(array_shape)
    for axis, tile_size in tiled_axes.items():
      expected_scale_shape[axis] = (
          expected_scale_shape[axis] + tile_size - 1
      ) // tile_size

    if qtype == 'mxfp8':
      self.assertEqual(q_array.qvalue.dtype, jnp.float8_e4m3fn)
      self.assertEqual(q_array.scale.shape, tuple(expected_scale_shape))
      self.assertIsNone(q_array.zero_point)
    elif qtype in ('mxfp4', 'nvfp4'):
      self.assertEqual(q_array.qvalue.dtype, jnp.float4_e2m1fn)
      self.assertEqual(q_array.scale.shape, tuple(expected_scale_shape))
      self.assertIsNone(q_array.zero_point)
    else:
      self.assertEqual(
          q_array.qvalue.dtype, jnp.uint4 if qtype == 'nf4' else qtype
      )

    self.assertEqual(q_array.qvalue.shape, array_shape)

    mae = jnp.abs(array - dq_array).mean() / jnp.abs(array).mean()
    # 1-2 bfloat16 ULPs (~4.9e-4 at 0.12) across uniform PRNG grid shifts.
    self.assertAlmostEqual(mae, expected_mae, delta=1e-3)

  @parameterized.named_parameters(
      dict(
          testcase_name='with_error',
          with_error=True,
      ),
      dict(
          testcase_name='without_error',
          with_error=False,
      ),
  )
  def test_exact_quantization(self, with_error):
    # Verify that 0, 1/255, 2/255, ..., 254/255, 255/255 are quantized to
    # 0, 1, 2, ..., 254, 255 respectively and dequantized to the original values
    # exactly. If with_error, add a small error (1e-7) to the array, which
    # shouldn't affect the quantization result.
    array = jnp.arange(256) / 255.0
    if with_error:
      array += jax.random.uniform(
          jax.random.key(42), array.shape, minval=-1e-7, maxval=1e-7
      )
    how = qarray.HowToQuantize(qtype=jnp.int8, calibration_method='minmax')
    q_array = qarray.quantize(array, how)
    self.assertEqual(q_array.zero_point, jnp.array(-128, dtype=jnp.int8), array)
    expected_q_array = jnp.arange(-128, 128, dtype=jnp.int8)
    self.assertTrue(
        jnp.all(q_array.qvalue == expected_q_array),
        f'{q_array.qvalue} != {expected_q_array}',
    )
    dq_array = qarray.dequantize(q_array)
    if with_error:
      self.assertTrue(
          jnp.allclose(dq_array, array, atol=1e-6),
          f'{dq_array} != {array}\nDiff: {jnp.abs(dq_array - array)}',
      )
    else:
      self.assertTrue(
          jnp.allclose(dq_array, array),
          f'{dq_array} != {array}\nDiff: {jnp.abs(dq_array - array)}',
      )

  def test_get_tiled_axes(self):
    array = qarray.QArray(
        qvalue=jnp.ones((10, 256, 16), jnp.int8),
        scale=jnp.ones((10, 8, 2)),
    )
    self.assertEqual(qarray.get_tiled_axes(array), {1: 32, 2: 8})

  def test_array_methods(self):
    array = self._make_array((2, 2, 6))
    q_array = qarray.quantize(
        array,
        qarray.HowToQuantize(
            qtype=jnp.int8,
            channelwise_axes=[0],
            tiled_axes={2: 2},
            calibration_method='absmax',
        ),
    )
    self.assertEqual(q_array.scale.shape, (2, 1, 3))
    self.assertEqual(q_array.shape, (2, 2, 6))
    self.assertEqual(q_array.ndim, 3)

    with self.subTest('tile_shape'):
      self.assertEqual(q_array.scale_tile_shape, (1, 2, 2))
      self.assertIsNone(q_array.zero_point_tile_shape)

    with self.subTest('reshape'):
      reshaped_array = q_array.reshape(4, 1, 3, 2)
      self.assertEqual(reshaped_array.shape, (4, 1, 3, 2))
      self.assertEqual(reshaped_array.scale.shape, (2, 1, 3, 1))
      self.assertTrue(
          jnp.array_equal(
              qarray.dequantize(reshaped_array),
              qarray.dequantize(q_array).reshape(4, 1, 3, 2),
          )
      )
      self.assertEqual(q_array.reshape(2, 1, 2, 6).scale.shape, (2, 1, 1, 3))
      self.assertEqual(q_array.reshape(1, 4, 6).scale.shape, (1, 2, 3))
      self.assertEqual(reshaped_array.reshape(4, 6).scale.shape, (2, 3))

    with self.subTest('transpose'):
      transposed_array = q_array.transpose(1, 2, 0)
      self.assertEqual(transposed_array.shape, (2, 6, 2))
      self.assertEqual(transposed_array.scale.shape, (1, 3, 2))
      transposed_array = q_array.T
      self.assertEqual(transposed_array.shape, (6, 2, 2))
      self.assertEqual(transposed_array.scale.shape, (3, 1, 2))
      transposed_array = q_array.mT
      self.assertEqual(transposed_array.shape, (2, 6, 2))
      self.assertEqual(transposed_array.scale.shape, (2, 3, 1))

    with self.subTest('slice'):
      sliced_array = q_array[..., 1]
      self.assertEqual(sliced_array.shape, (2, 2))
      self.assertEqual(sliced_array.scale.shape, (2, 1))
      self.assertTrue(
          jnp.array_equal(
              qarray.dequantize(sliced_array),
              qarray.dequantize(q_array)[..., 1],
          )
      )
      self.assertEqual(q_array[0:1, 1:2, 4].scale.shape, (1, 1))
      self.assertEqual(q_array[0].scale.shape, (1, 3))
      self.assertEqual(q_array[..., None].scale.shape, (2, 1, 3, 1))
      self.assertEqual(q_array[None].scale.shape, (1, 2, 1, 3))

    with self.assertRaises(ValueError):
      qarray.validate_qarray(
          qarray.QArray(
              qvalue=jnp.ones((10, 10), jnp.int8),
              scale=jnp.ones((10, 3), jnp.float32),
          )
      )

    with self.subTest('validate_zero_size'):
      qarray.validate_qarray(
          qarray.QArray(
              qvalue=jnp.zeros((0, 4), jnp.int8),
              scale=jnp.zeros((0, 1), jnp.float32),
          )
      )
      qarray.validate_qarray(
          qarray.QArray(
              qvalue=jnp.zeros((0, 4), jnp.int8),
              scale=jnp.ones((1, 1), jnp.float32),
          )
      )
      for bad_qa in (
          qarray.QArray(
              qvalue=jnp.zeros((4, 4), jnp.int8),
              scale=jnp.zeros((0, 1), jnp.float32),
          ),
          qarray.QArray(
              qvalue=jnp.zeros((0, 4), jnp.int8),
              scale=jnp.ones((2, 1), jnp.float32),
          ),
          qarray.QArray(
              qvalue=jnp.zeros((4, 4), jnp.int8),
              scale=jnp.ones((1, 1), jnp.float32),
              zero_point=jnp.zeros((0, 1), jnp.int8),
          ),
      ):
        with self.assertRaisesRegex(ValueError, 'broadcastable'):
          qarray.validate_qarray(bad_qa)

    with self.subTest('swapaxes'):
      swapaxes_array = q_array.swapaxes(1, 2)
      self.assertEqual(swapaxes_array.shape, (2, 6, 2))
      self.assertEqual(swapaxes_array.scale.shape, (2, 3, 1))

    with self.subTest('astype'):
      astype_array = q_array.astype(jnp.float32)
      self.assertEqual(astype_array.scale.dtype, jnp.float32)

  @parameterized.named_parameters(
      ('absmax_default', 'absmax', True),
      ('absmax_full', 'absmax,1.0', True),
      ('absmax_over', 'absmax,1.2', True),
      ('absmax_clipped', 'absmax,0.9', False),
      ('minmax_default', 'minmax', True),
      ('minmax_full', 'minmax,1.0', True),
      ('minmax_clipped', 'minmax,0.8', False),
      ('fixed', 'fixed,1.0', False),
      ('rms', 'rms,1.0', False),
  )
  def test_is_gradient_clipping_noop(self, method, expected):
    self.assertEqual(qarray.is_gradient_clipping_noop(method), expected)

  def test_clip_gradient_to_calibration(self):
    with self.subTest('optimization_skip_masking'):
      array = jnp.array([100.0])
      grad = jnp.array([1.0])
      calibration = {'absmax': jnp.array([1.0])}
      out_g = qarray.clip_gradient_to_calibration(
          grad, array, calibration, 'absmax,1.0'
      )
      self.assertTrue(jnp.array_equal(out_g, grad))

    with self.subTest('basic_clipping'):
      array = jnp.array([-2.0, -1.0, 0.0, 1.0, 2.0])
      grad = jnp.ones_like(array)
      calibration = {'absmax': jnp.array([1.0])}
      out_g = qarray.clip_gradient_to_calibration(
          grad, array, calibration, 'absmax,0.5'
      )
      expected = jnp.array([0.0, 1.0, 1.0, 1.0, 0.0])
      self.assertTrue(jnp.array_equal(out_g, expected))

    with self.subTest('tiling_broadcast'):
      array = jnp.array([10.0, 10.0, 2.0, 2.0])
      grad = jnp.ones_like(array)
      calibration = {'absmax': jnp.array([2.5, 2.5])}
      out_g = qarray.clip_gradient_to_calibration(
          grad, array, calibration, 'absmax,0.5'
      )
      expected = jnp.array([0.0, 0.0, 1.0, 1.0])
      self.assertTrue(jnp.array_equal(out_g, expected))

    with self.subTest('fixed_range'):
      array = jnp.array([-2.0, 0.0, 2.0])
      grad = jnp.ones_like(array)
      calibration = {'min': jnp.array([-1.0]), 'max': jnp.array([1.0])}
      out_g = qarray.clip_gradient_to_calibration(
          grad, array, calibration, 'fixed,1.0'
      )
      expected = jnp.array([0.0, 1.0, 0.0])
      self.assertTrue(jnp.array_equal(out_g, expected))

  @parameterized.named_parameters(
      dict(
          testcase_name='qarray',
          input_shape=(2, 1, 4),
          target_shape=(2, 3, 4),
          is_qarray=True,
      ),
      dict(
          testcase_name='standard_array',
          input_shape=(1, 4),
          target_shape=(2, 4),
          is_qarray=False,
      ),
      dict(
          testcase_name='tiling',
          input_shape=(8,),
          target_shape=(64,),
          is_qarray=True,
      ),
  )
  def test_broadcast_to_with(self, input_shape, target_shape, is_qarray):
    if is_qarray:
      operand = qarray.quantize_api(
          self._make_array(input_shape),
          jnp.int8,
          channelwise_axes=[0] if input_shape else [],
          tiled_axes={2: 2} if len(input_shape) > 2 else None,
      )
    else:
      operand = jnp.zeros(input_shape)

    res = qarray.broadcast_to(operand, target_shape)
    self.assertEqual(res.shape, target_shape)

    actual = qarray.dequantize(res) if is_qarray else res
    dequant_operand = qarray.dequantize(operand) if is_qarray else operand
    expected = qarray.call_with_generic_broadcast(
        lambda a, b: jnp.broadcast_to(a, b.shape),
        dequant_operand,
        jnp.zeros(target_shape),
    )
    self.assertTrue(jnp.allclose(actual, expected, atol=1e-6))

  def test_sparsify(self):
    x = jnp.array([[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]])
    # 2:4 sparsity (2 elements non-zero in each block of 4)
    how = sparsity.SparsityRule(
        weight_sparsity_n=2, weight_sparsity_m=4, weight_sparsity_order='R'
    )
    y = qarray.sparsify(x, how)
    expected = jnp.array([[0.0, 0.0, 3.0, 4.0], [0.0, 0.0, 7.0, 8.0]])
    self.assertTrue(jnp.array_equal(y, expected))

  def test_quantize_nan_reproduction(self):
    # This test verifies both:
    # 1. Default Safe Mode: The scale == 0 (or scale < tiny) check prevents NaN.
    # 2. Unsafe Mode (reproduction): Disabling the safety check triggers NaN.
    val = jnp.array(1.18e-38, dtype=jnp.bfloat16)
    self.assertNotEqual(val, 0.0)

    # mxfp8 requires last dimension to be at least 32 (tile size)
    x = jnp.zeros(32, dtype=jnp.bfloat16)
    x = x.at[0].set(val)

    original_reciprocal = qarray.USE_RECIPROCAL_FOR_QUANTIZATION

    # ---- Part 1: Verify default behavior (Safe Mode) ----
    qarray.USE_RECIPROCAL_FOR_QUANTIZATION = False
    try:
      how = qarray.HowToQuantize(
          qtype='mxfp8', calibration_method='absmax', tiled_axes={0: 32}
      )
      q_array = qarray.quantize(x, how)
      # Default should be safe (no NaN)
      self.assertFalse(
          jnp.isnan(q_array.qvalue).any(),
          f'Found unexpected NaN in safe mode: {q_array.qvalue}',
      )
    finally:
      qarray.USE_RECIPROCAL_FOR_QUANTIZATION = original_reciprocal

    # ---- Part 2: Verify unsafe behavior ----
    # (reproduce NaN by monkeypatching to disable safety check)
    original_compute = qarray.compute_scale_zero_point

    def unsafe_compute_scale_zero_point(calibration, qtype):
      if 'min' in calibration and 'max' in calibration:
        qmin, qmax = numerics.get_asymmetric_bound(qtype)
        scale = (calibration['max'] - calibration['min']) / (qmax - qmin)
        # scale safety check REMOVED
        zero_point = qmin - calibration['min'] / scale
        zero_point = numerics.convert_to(zero_point, qtype)
      elif 'absmax' in calibration:
        qmax = numerics.get_symmetric_bound(qtype)
        scale = calibration['absmax'] / qmax
        # scale safety check REMOVED
        zero_point = None
      else:
        raise ValueError(f'Unsupported calibration: {calibration}')
      if qtype == 'mxfp8' or qtype == 'mxfp4':
        log2_scale = jnp.ceil(jnp.log2(scale))
        scale = (2**log2_scale).astype(scale.dtype)
      return scale, zero_point

    qarray.compute_scale_zero_point = unsafe_compute_scale_zero_point
    qarray.USE_RECIPROCAL_FOR_QUANTIZATION = False
    try:
      how = qarray.HowToQuantize(
          qtype='mxfp8', calibration_method='absmax', tiled_axes={0: 32}
      )
      q_array = qarray.quantize(x, how)
      # Unsafe mode should produce NaN
      self.assertTrue(
          jnp.isnan(q_array.qvalue).any(),
          f'Expected NaN in unsafe mode, but got {q_array.qvalue}',
      )
    finally:
      qarray.compute_scale_zero_point = original_compute
      qarray.USE_RECIPROCAL_FOR_QUANTIZATION = original_reciprocal

  @parameterized.product(
      dtype=[jnp.float32, jnp.bfloat16],
      qtype=[jnp.float8_e5m2, jnp.float8_e4m3fn, jnp.int8],
      absmax=[1e-15, 1e-30],
      use_reciprocal=[False, True],
  )
  def test_quantize_small_normal_rows_not_flushed(
      self, dtype, qtype, absmax, use_reciprocal
  ):
    # Rows with tiny but normal scales, e.g. backward gradients, must keep their
    # values instead of quantizing to all zeros.
    x = jax.random.normal(jax.random.key(0), (4, 64), jnp.float32)
    x = (x / jnp.max(jnp.abs(x), axis=1, keepdims=True) * absmax).astype(dtype)
    how = qarray.HowToQuantize(qtype=qtype, channelwise_axes=[0])
    original_reciprocal = qarray.USE_RECIPROCAL_FOR_QUANTIZATION
    qarray.USE_RECIPROCAL_FOR_QUANTIZATION = use_reciprocal
    try:
      q_array = qarray.quantize(x, how)
    finally:
      qarray.USE_RECIPROCAL_FOR_QUANTIZATION = original_reciprocal
    # Normalize by absmax first; squaring 1e-30 values would underflow.
    x = x.astype(jnp.float32) / absmax
    error = qarray.dequantize(q_array).astype(jnp.float32) / absmax - x
    self.assertLess(jnp.linalg.norm(error) / jnp.linalg.norm(x), 0.1)

  @parameterized.product(
      dtype=[jnp.float32, jnp.bfloat16, jnp.float16],
      calibration_method=['absmax', 'minmax'],
  )
  def test_quantize_small_normal_rows_int8(self, dtype, calibration_method):
    # Covers the asymmetric branch and float16, whose scales reach
    # [tiny, sqrt(tiny)) with ordinary values (absmax 0.1 for int8).
    absmax = 0.1 if dtype == jnp.float16 else 1e-30
    x = jax.random.normal(jax.random.key(0), (4, 64), jnp.float32)
    x = (x / jnp.max(jnp.abs(x), axis=1, keepdims=True) * absmax).astype(dtype)
    how = qarray.HowToQuantize(
        qtype=jnp.int8,
        channelwise_axes=[0],
        calibration_method=calibration_method,
    )
    q_array = qarray.quantize(x, how)
    x = x.astype(jnp.float32) / absmax
    error = qarray.dequantize(q_array).astype(jnp.float32) / absmax - x
    self.assertLess(jnp.linalg.norm(error) / jnp.linalg.norm(x), 0.1)

  @parameterized.parameters(0.0, 1e-15, 1e-30)
  def test_quantize_nvfp4_underflowing_scale(self, absmax):
    # The float8_e4m3fn scale of these rows underflows to 0. They must
    # quantize to 0 without dividing by 0, including the zero element.
    x = jnp.zeros((2, 16), jnp.float32).at[1, 1:].set(absmax)
    how = qarray.HowToQuantize(
        qtype='nvfp4', channelwise_axes=[0], tiled_axes={1: 16}
    )
    with jax.debug_nans(True):
      q_array = qarray.quantize(x, how)
      dequantized = qarray.dequantize(q_array)
    self.assertTrue(jnp.all(dequantized == 0))

  def test_mxfp_tile_size_validation(self):
    with self.assertRaisesRegex(
        ValueError, 'Format mxfp8 requires `tiled_axes` to be specified.'
    ):
      qarray.HowToQuantize(qtype='mxfp8')

    with self.assertRaisesRegex(
        ValueError, 'Format mxfp8 requires a tile size of 32, but axis 1 got 64'
    ):
      qarray.HowToQuantize(
          qtype='mxfp8',
          tiled_axes={1: 64},
      )

    with self.assertRaisesRegex(
        ValueError, 'Format mxfp8_16 requires `tiled_axes` to be specified.'
    ):
      qarray.HowToQuantize(qtype='mxfp8_16')

    with self.assertRaisesRegex(
        ValueError,
        'Format mxfp8_16 requires a tile size of 16, but axis 1 got 32',
    ):
      qarray.HowToQuantize(
          qtype='mxfp8_16',
          tiled_axes={1: 32},
      )

    with self.assertRaisesRegex(
        ValueError, 'Format nvfp4 requires `tiled_axes` to be specified.'
    ):
      qarray.HowToQuantize(qtype='nvfp4')

    with self.assertRaisesRegex(
        ValueError, 'Format nvfp4 requires a tile size of 16, but axis 1 got 32'
    ):
      qarray.HowToQuantize(
          qtype='nvfp4',
          tiled_axes={1: 32},
      )

    with self.assertRaisesRegex(
        ValueError, 'Format mxint8 requires `tiled_axes` to be specified.'
    ):
      qarray.HowToQuantize(qtype='mxint8')

    with self.assertRaisesRegex(
        ValueError,
        'Format mxint8 requires a tile size of 32, but axis 1 got 16',
    ):
      qarray.HowToQuantize(
          qtype='mxint8',
          tiled_axes={1: 16},
      )

    with self.assertRaisesRegex(
        ValueError, 'Format mxint4 requires `tiled_axes` to be specified.'
    ):
      qarray.HowToQuantize(qtype='mxint4')

    with self.assertRaisesRegex(
        ValueError,
        'Format mxint4 requires a tile size of 32, but axis 1 got 16',
    ):
      qarray.HowToQuantize(
          qtype='mxint4',
          tiled_axes={1: 16},
      )

  @parameterized.named_parameters(
      dict(
          testcase_name='mxfp4',
          qtype='mxfp4',
          test_values=[6.5, 7.5],
          expected_scales=[1.0, 2.0],
      ),
      dict(
          testcase_name='mxfp8',
          qtype='mxfp8',
          test_values=[460.0, 465.0],
          expected_scales=[1.0, 2.0],
      ),
      dict(
          testcase_name='mxfp8_16',
          qtype='mxfp8_16',
          test_values=[460.0, 465.0],
          expected_scales=[1.0, 2.0],
      ),
      dict(
          testcase_name='mxfp4_boundary',
          qtype='mxfp4',
          test_values=[
              6.875,
              6.90625,
              6.9375,
              6.95,
              6.96875,
              7.0,
              7.03125,
              7.0625,
          ],
          expected_scales=[1.0, 1.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0],
      ),
      dict(
          testcase_name='mxfp8_boundary',
          qtype='mxfp8',
          test_values=[458.0, 460.0, 462.0, 462.5, 464.0, 466.0, 468.0, 470.0],
          expected_scales=[1.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 2.0],
      ),
      dict(
          testcase_name='mxfp8_16_boundary',
          qtype='mxfp8_16',
          test_values=[458.0, 460.0, 462.0, 462.5, 464.0, 466.0, 468.0, 470.0],
          expected_scales=[1.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 2.0],
      ),
  )
  def test_compute_scale_zero_point_mxfp_oas_bias(
      self, qtype, test_values, expected_scales
  ):
    calibration = {'absmax': jnp.array(test_values)}
    scale, _ = qarray.compute_scale_zero_point(calibration, qtype)
    self.assertTrue(
        jnp.array_equal(scale, jnp.array(expected_scales, dtype=scale.dtype))
    )

  def test_compute_scale_zero_point_mxint_power_of_2(self):
    calibration_i8 = {
        'absmax': jnp.array([63.75, 64.0, 127.5, 127.6, 255.0, 256.0])
    }
    scale, zero_point = qarray.compute_scale_zero_point(
        calibration_i8, 'mxint8'
    )
    self.assertIsNone(zero_point)
    expected_scales = jnp.array(
        [0.5, 1.0, 1.0, 2.0, 2.0, 4.0], dtype=scale.dtype
    )
    self.assertTrue(jnp.array_equal(scale, expected_scales))

    calibration_i4 = {'absmax': jnp.array([3.75, 3.8, 7.5, 7.6, 15.0, 15.1])}
    scale_i4, zero_point_i4 = qarray.compute_scale_zero_point(
        calibration_i4, 'mxint4'
    )
    self.assertIsNone(zero_point_i4)
    expected_scales_i4 = jnp.array(
        [0.5, 1.0, 1.0, 2.0, 2.0, 4.0], dtype=scale_i4.dtype
    )
    self.assertTrue(jnp.array_equal(scale_i4, expected_scales_i4))

  def test_mxint8_quantize_dequantize(self):
    x = jnp.array(
        [[10.0, -20.0, 30.0, -40.0] * 8, [50.0, -60.0, 70.0, -80.0] * 8],
        dtype=jnp.float32,
    )  # shape (2, 32)
    how = qarray.HowToQuantize(
        qtype='mxint8', channelwise_axes=[0], tiled_axes={1: 32}
    )
    q = qarray.quantize(x, how)
    self.assertEqual(q.qvalue.dtype, jnp.int8)
    self.assertEqual(q.scale.shape, (2, 1))
    self.assertIsNone(q.zero_point)
    # Scale must be a power of 2
    log2_scale = jnp.log2(q.scale)
    self.assertTrue(jnp.all(jnp.equal(log2_scale, jnp.round(log2_scale))))
    # Check dequantize
    deq = qarray.dequantize(q)
    self.assertEqual(deq.shape, x.shape)
    # Dequantized values should be close to original
    self.assertTrue(jnp.allclose(deq, x, atol=2.0))

  def test_mxint4_quantize_dequantize(self):
    x = jnp.array(
        [[1.0, -2.0, 3.0, -4.0] * 8, [5.0, -6.0, 7.0, -7.0] * 8],
        dtype=jnp.float32,
    )  # shape (2, 32)
    how = qarray.HowToQuantize(
        qtype='mxint4', channelwise_axes=[0], tiled_axes={1: 32}
    )
    q = qarray.quantize(x, how)
    self.assertEqual(q.qvalue.dtype, jnp.int4)
    self.assertEqual(q.scale.shape, (2, 1))
    self.assertIsNone(q.zero_point)
    # Scale must be a power of 2
    log2_scale = jnp.log2(q.scale)
    self.assertTrue(jnp.all(jnp.equal(log2_scale, jnp.round(log2_scale))))
    # Check dequantize
    deq = qarray.dequantize(q)
    self.assertEqual(deq.shape, x.shape)
    # Dequantized values should be close to original
    self.assertTrue(jnp.allclose(deq, x, atol=1.0))

  def test_mxint8_sqnr(self):
    key = jax.random.PRNGKey(0)
    x = jax.random.normal(key, (4, 128), dtype=jnp.float32)
    how = qarray.HowToQuantize(
        qtype='mxint8', channelwise_axes=[0], tiled_axes={1: 32}
    )
    q = qarray.quantize(x, how)
    deq = qarray.dequantize(q)
    signal_power = jnp.mean(jnp.square(x))
    noise_power = jnp.mean(jnp.square(x - deq))
    sqnr = float(10.0 * jnp.log10(signal_power / noise_power))
    self.assertGreater(
        sqnr, 35.0, f'mxint8 SQNR {sqnr:.2f} dB is below expected 35 dB'
    )

  def test_mxint4_sqnr(self):
    key = jax.random.PRNGKey(0)
    x = jax.random.normal(key, (4, 128), dtype=jnp.float32)
    how = qarray.HowToQuantize(
        qtype='mxint4', channelwise_axes=[0], tiled_axes={1: 32}
    )
    q = qarray.quantize(x, how)
    deq = qarray.dequantize(q)
    signal_power = jnp.mean(jnp.square(x))
    noise_power = jnp.mean(jnp.square(x - deq))
    sqnr = float(10.0 * jnp.log10(signal_power / noise_power))
    self.assertGreater(
        sqnr, 15.0, f'mxint4 SQNR {sqnr:.2f} dB is below expected 15 dB'
    )

  @parameterized.parameters('absmax', 'minmax', 'rms,7', 'fixed,-3,3')
  def test_explicit_sharding_reduced(self, calibration_method: str):
    mesh = jax.make_mesh(
        (2,),
        ('x',),
        axis_types=(jax.sharding.AxisType.Explicit,),
        devices=jax.devices()[:2],
    )
    reduced_spec = jax.sharding.PartitionSpec(None, None, reduced={'x'})
    unreduced_spec = jax.sharding.PartitionSpec(None, None, unreduced={'x'})
    with jax.set_mesh(mesh):
      w = jax.device_put(
          self._make_array(
              (16, 32), asymmetric=(calibration_method == 'minmax')
          ),
          reduced_spec,
      )
      for tiled_axes in ({}, {0: 8}):
        how = qarray.HowToQuantize(
            qtype=jnp.int8,
            channelwise_axes=[1],
            tiled_axes=tiled_axes,
            calibration_method=calibration_method,
        )
        qw = qarray.quantize(w, how)
        self.assertEqual(qw.qvalue.sharding.spec.reduced, frozenset({'x'}))
        self.assertEqual(qw.scale.sharding.spec.reduced, frozenset({'x'}))
        if qw.zero_point is not None:
          self.assertEqual(
              qw.zero_point.sharding.spec.reduced, frozenset({'x'})
          )
        dq = qarray.dequantize(qw)
        self.assertEqual(dq.sharding.spec.reduced, frozenset({'x'}))

        calibration = qarray.calibrate(w, how)
        g_unreduced = jax.device_put(jnp.ones_like(w), unreduced_spec)
        clipped = qarray.clip_gradient_to_calibration(
            g_unreduced, w, calibration, how.calibration_method
        )
        self.assertEqual(clipped.sharding.spec.unreduced, frozenset({'x'}))

  @parameterized.named_parameters(
      dict(
          testcase_name='floating',
          dequant_dtype=None,
          expected_dtype=jnp.float32,
      ),
      dict(
          testcase_name='pinned_scalar_type',
          dequant_dtype=jnp.bfloat16,
          expected_dtype=jnp.bfloat16,
      ),
      dict(
          testcase_name='pinned_np_dtype',
          dequant_dtype=jnp.dtype('bfloat16'),
          expected_dtype=jnp.bfloat16,
      ),
      dict(
          testcase_name='pinned_str',
          dequant_dtype='bfloat16',
          expected_dtype=jnp.bfloat16,
      ),
  )
  def test_dequant_dtype_floating_and_pinned(
      self, dequant_dtype, expected_dtype
  ):
    qa = qarray.QArray(
        jnp.ones((2, 4), jnp.int8),
        jnp.ones((2, 1), jnp.float32),
        dequant_dtype=dequant_dtype,
    )
    self.assertEqual(qa.dtype, expected_dtype)
    self.assertIsInstance(qa.dtype, jnp.dtype)

  def test_dequant_dtype_canonicalizes_float64_when_x64_disabled(self):
    with jax.enable_x64(False):
      qa = qarray.QArray(
          jnp.ones((2, 4), jnp.int8),
          jnp.ones((2, 1), jnp.float32),
          dequant_dtype=jnp.float64,
      )
      self.assertEqual(qa.dtype, jnp.float32)
      self.assertEqual(qa.dequant_dtype, jnp.dtype(jnp.float32))
      self.assertEqual(qarray.dequantize(qa).dtype, jnp.float32)

      casted = dataclasses.replace(qa, dequant_dtype=jnp.bfloat16).astype(float)
      self.assertEqual(casted.dtype, jnp.float32)
      self.assertEqual(qarray.dequantize(casted).dtype, jnp.float32)

  @parameterized.named_parameters(
      dict(
          testcase_name='floating_casts_scale',
          dequant_dtype=None,
          target_dtype=jnp.bfloat16,
          expected_scale_dtype=jnp.bfloat16,
          expected_dequant_dtype=None,
      ),
      dict(
          testcase_name='pinned_preserves_scale',
          dequant_dtype=jnp.bfloat16,
          target_dtype=jnp.float16,
          expected_scale_dtype=jnp.float32,
          expected_dequant_dtype=jnp.dtype(jnp.float16),
      ),
  )
  def test_dequant_dtype_astype(
      self,
      dequant_dtype,
      target_dtype,
      expected_scale_dtype,
      expected_dequant_dtype,
  ):
    qa = qarray.QArray(
        jnp.ones((2, 2), jnp.int8),
        jnp.array([[2.0], [4.0]], jnp.float32),
        dequant_dtype=dequant_dtype,
    )
    self.assertEqual(qa.scale.dtype, jnp.float32)
    self.assertTrue(
        jnp.array_equal(qa.scale, jnp.array([[2.0], [4.0]], jnp.float32))
    )

    casted = qa.astype(target_dtype)
    self.assertEqual(casted.dtype, target_dtype)
    self.assertEqual(casted.scale.dtype, expected_scale_dtype)
    self.assertEqual(casted.dequant_dtype, expected_dequant_dtype)
    self.assertTrue(
        jnp.array_equal(
            casted.scale, jnp.array([[2.0], [4.0]], expected_scale_dtype)
        )
    )

  def test_floating_scale_replace_updates_dtype(self):
    qa = qarray.QArray(
        jnp.array([[2, -4]], jnp.int8),
        jnp.array([[0.5]], jnp.float32),
    )
    self.assertEqual(qa.dtype, jnp.float32)
    replaced = dataclasses.replace(qa, scale=qa.scale.astype(jnp.bfloat16))
    self.assertIsNone(replaced.dequant_dtype)
    self.assertEqual(replaced.dtype, jnp.bfloat16)
    dq = qarray.dequantize(replaced)
    self.assertEqual(dq.dtype, jnp.bfloat16)
    self.assertTrue(jnp.array_equal(dq, jnp.array([[1.0, -2.0]], jnp.bfloat16)))

  @parameterized.named_parameters(
      dict(
          testcase_name='symmetric',
          qvalue=[[2, -4]],
          scale=[[0.5]],
          scale_dtype=jnp.float32,
          zero_point=None,
          dequant_dtype=jnp.bfloat16,
          expected=[[1.0, -2.0]],
      ),
      dict(
          testcase_name='asymmetric',
          qvalue=[[3, 1]],
          scale=[[0.5]],
          scale_dtype=jnp.float32,
          zero_point=[[1]],
          dequant_dtype=jnp.bfloat16,
          expected=[[1.0, 0.0]],
      ),
      dict(
          testcase_name='computes_in_promoted_dtype_before_cast',
          qvalue=[[3, -3]],
          scale=[[1.0 + 2**-8]],
          scale_dtype=jnp.float32,
          zero_point=None,
          dequant_dtype=jnp.bfloat16,
          expected=[[3.015625, -3.015625]],
      ),
      dict(
          testcase_name='scale_narrower_than_dequant_dtype',
          qvalue=[[3, -3]],
          scale=[[1.0 + 2**-7]],
          scale_dtype=jnp.bfloat16,
          zero_point=None,
          dequant_dtype=jnp.float32,
          expected=[[3.0234375, -3.0234375]],
      ),
  )
  def test_dequantize_pinned_with_different_scale_dtype(
      self, qvalue, scale, scale_dtype, zero_point, dequant_dtype, expected
  ):
    qa = qarray.QArray(
        jnp.array(qvalue, jnp.int8),
        jnp.array(scale, scale_dtype),
        zero_point=(
            None if zero_point is None else jnp.array(zero_point, jnp.int8)
        ),
        dequant_dtype=dequant_dtype,
    )
    dq = qarray.dequantize(qa)
    self.assertEqual(dq.dtype, dequant_dtype)
    self.assertTrue(jnp.array_equal(dq, jnp.array(expected, dequant_dtype)))

  @parameterized.named_parameters(
      dict(
          testcase_name='e8m0_bf16',
          qvalue=[[2, -4]],
          qvalue_dtype=jnp.int8,
          scale=[[0.5]],
          scale_dtype=jnp.float8_e8m0fnu,
          zero_point=None,
          dequant_dtype=jnp.bfloat16,
          expected=[[1.0, -2.0]],
      ),
      dict(
          testcase_name='e8m0_f32',
          qvalue=[[2, -4]],
          qvalue_dtype=jnp.int8,
          scale=[[0.5]],
          scale_dtype=jnp.float8_e8m0fnu,
          zero_point=None,
          dequant_dtype=jnp.float32,
          expected=[[1.0, -2.0]],
      ),
      dict(
          testcase_name='e4m3_bf16',
          qvalue=[[3, -2]],
          qvalue_dtype=jnp.int8,
          scale=[[0.375]],
          scale_dtype=jnp.float8_e4m3fn,
          zero_point=None,
          dequant_dtype=jnp.bfloat16,
          expected=[[1.125, -0.75]],
      ),
      dict(
          testcase_name='e4m3_f32',
          qvalue=[[3, -2]],
          qvalue_dtype=jnp.int8,
          scale=[[0.375]],
          scale_dtype=jnp.float8_e4m3fn,
          zero_point=None,
          dequant_dtype=jnp.float32,
          expected=[[1.125, -0.75]],
      ),
      dict(
          testcase_name='e8m0_asymmetric_bf16',
          qvalue=[[3, 1]],
          qvalue_dtype=jnp.int8,
          scale=[[0.5]],
          scale_dtype=jnp.float8_e8m0fnu,
          zero_point=[[1]],
          dequant_dtype=jnp.bfloat16,
          expected=[[1.0, 0.0]],
      ),
      dict(
          testcase_name='e8m0_fp4_bf16',
          qvalue=[[1.5, -2.0]],
          qvalue_dtype=jnp.float4_e2m1fn,
          scale=[[0.5]],
          scale_dtype=jnp.float8_e8m0fnu,
          zero_point=None,
          dequant_dtype=jnp.bfloat16,
          expected=[[0.75, -1.0]],
      ),
      dict(
          testcase_name='e8m0_f16',
          qvalue=[[2, -4]],
          qvalue_dtype=jnp.int8,
          scale=[[0.5]],
          scale_dtype=jnp.float8_e8m0fnu,
          zero_point=None,
          dequant_dtype=jnp.float16,
          expected=[[1.0, -2.0]],
      ),
      dict(
          testcase_name='e8m0_min_normal_exponent_f32',
          qvalue=[[1, -2]],
          qvalue_dtype=jnp.int8,
          scale=[[2.0**-126]],
          scale_dtype=jnp.float8_e8m0fnu,
          zero_point=None,
          dequant_dtype=jnp.float32,
          expected=[[2.0**-126, -(2.0**-125)]],
      ),
      dict(
          testcase_name='e8m0_min_normal_exponent_bf16',
          qvalue=[[2, -4]],
          qvalue_dtype=jnp.int8,
          scale=[[2.0**-126]],
          scale_dtype=jnp.float8_e8m0fnu,
          zero_point=None,
          dequant_dtype=jnp.bfloat16,
          expected=[[2.0**-125, -(2.0**-124)]],
      ),
      dict(
          testcase_name='e5m2_bf16',
          qvalue=[[2, -4]],
          qvalue_dtype=jnp.int8,
          scale=[[0.75]],
          scale_dtype=jnp.float8_e5m2,
          zero_point=None,
          dequant_dtype=jnp.bfloat16,
          expected=[[1.5, -3.0]],
      ),
  )
  def test_dequantize_pinned_with_8bit_scale(
      self,
      qvalue,
      qvalue_dtype,
      scale,
      scale_dtype,
      zero_point,
      dequant_dtype,
      expected,
  ):
    qa = qarray.QArray(
        jnp.array(qvalue, qvalue_dtype),
        jnp.array(scale, scale_dtype),
        zero_point=(
            None if zero_point is None else jnp.array(zero_point, qvalue_dtype)
        ),
        dequant_dtype=dequant_dtype,
    )
    dq = qarray.dequantize(qa)
    self.assertEqual(dq.dtype, dequant_dtype)
    self.assertTrue(jnp.array_equal(dq, jnp.array(expected, dequant_dtype)))

  @parameterized.named_parameters(
      dict(
          testcase_name='fp8_f32_scale_bf16_dequant',
          rhs_qtype=jnp.float8_e4m3fn,
          rhs_dequant_dtype=jnp.bfloat16,
          preferred_element_type=None,
          expected_acc=jnp.bfloat16,
          expected_res=jnp.bfloat16,
      ),
      dict(
          testcase_name='int8_f32_scale_bf16_dequant',
          rhs_qtype=jnp.int8,
          rhs_dequant_dtype=jnp.bfloat16,
          preferred_element_type=None,
          expected_acc=jnp.bfloat16,
          expected_res=jnp.bfloat16,
      ),
      dict(
          testcase_name='explicit_preferred_f32',
          rhs_qtype=jnp.float8_e4m3fn,
          rhs_dequant_dtype=jnp.bfloat16,
          preferred_element_type=jnp.float32,
          expected_acc=jnp.float32,
          expected_res=jnp.float32,
      ),
      dict(
          testcase_name='explicit_preferred_bf16_with_f32_dequant',
          rhs_qtype=jnp.float8_e4m3fn,
          rhs_dequant_dtype=jnp.float32,
          preferred_element_type=jnp.bfloat16,
          expected_acc=jnp.bfloat16,
          expected_res=jnp.bfloat16,
      ),
  )
  def test_get_accumulator_and_result_type_pinned(
      self,
      rhs_qtype,
      rhs_dequant_dtype,
      preferred_element_type,
      expected_acc,
      expected_res,
  ):
    lhs = jnp.ones((2, 4), dtype=jnp.bfloat16)
    rhs = qarray.QArray(
        jnp.ones((4, 2), dtype=rhs_qtype),
        jnp.ones((4, 1), dtype=jnp.float32),
        dequant_dtype=rhs_dequant_dtype,
    )
    acc, res = qarray.get_accumulator_and_result_type(
        lhs, rhs, preferred_element_type=preferred_element_type
    )
    self.assertEqual(acc, expected_acc)
    self.assertEqual(res, expected_res)

  def test_get_accumulator_and_result_type_pinned_int_x_int(self):
    lhs = qarray.QArray(
        jnp.ones((2, 4), jnp.int8),
        jnp.ones((2, 1), jnp.float32),
        dequant_dtype=jnp.bfloat16,
    )
    rhs = qarray.QArray(
        jnp.ones((4, 2), jnp.int8),
        jnp.ones((1, 2), jnp.float32),
        dequant_dtype=jnp.bfloat16,
    )
    acc, res = qarray.get_accumulator_and_result_type(
        lhs, rhs, preferred_element_type=None
    )
    self.assertEqual(acc, jnp.int32)
    self.assertEqual(res, jnp.bfloat16)

  def test_rejects_invalid_dequant_dtype_and_scale_dtype(self):
    qvalue = jnp.ones((2, 2), jnp.int8)
    scale = jnp.ones((2, 1), jnp.float32)
    with self.assertRaisesRegex(
        ValueError, 'int32 is not a valid dequant_dtype for QArray'
    ):
      qarray.QArray(qvalue, scale, dequant_dtype=jnp.int32)
    pinned = qarray.QArray(qvalue, scale, dequant_dtype=jnp.bfloat16)
    with self.assertRaisesRegex(
        ValueError, 'int32 is not a valid dequant_dtype for QArray'
    ):
      pinned.astype(jnp.int32)

    invalid_scale = qarray.QArray(qvalue, jnp.ones((2, 1), jnp.int8))
    with self.assertRaisesRegex(ValueError, 'is not a valid type for scale'):
      qarray.validate_qarray(invalid_scale)

  def test_validate_qarray_rejects_non_floating_scale_with_dequant_dtype(self):
    qa = qarray.QArray(
        jnp.ones((2, 2), jnp.int8),
        jnp.ones((2, 1), jnp.int8),
        dequant_dtype=jnp.bfloat16,
    )
    with self.assertRaisesRegex(ValueError, 'is not a valid type for scale'):
      qarray.validate_qarray(qa)

  @parameterized.parameters(
      jnp.float8_e8m0fnu,
      jnp.float8_e4m3fn,
      jnp.float8_e5m2,
  )
  def test_validate_qarray_rejects_8bit_scale_without_dequant_dtype(
      self, scale_dtype
  ):
    qa = qarray.QArray(
        jnp.ones((2, 2), jnp.int8),
        jnp.ones((2, 1), scale_dtype),
    )
    with self.assertRaisesRegex(ValueError, 'is not a valid dtype for QArray'):
      qarray.validate_qarray(qa)

  def test_dequant_dtype_pytree_behavior(self):
    qv = jnp.ones((2, 4), jnp.int8)
    qa_float_bf16 = qarray.QArray(qv, jnp.ones((2, 1), jnp.bfloat16))
    qa_float_f32 = qarray.QArray(qv, jnp.ones((2, 1), jnp.float32))
    self.assertEqual(
        jax.tree.structure(qa_float_bf16), jax.tree.structure(qa_float_f32)
    )

    qa_pinned_scalar = qarray.QArray(
        qv, jnp.ones((2, 1), jnp.float32), dequant_dtype=jnp.bfloat16
    )
    qa_pinned_dtype = qarray.QArray(
        qv, jnp.ones((2, 1), jnp.float32), dequant_dtype=jnp.dtype('bfloat16')
    )
    qa_pinned_str = qarray.QArray(
        qv, jnp.ones((2, 1), jnp.float32), dequant_dtype='bfloat16'
    )
    self.assertNotEqual(
        jax.tree.structure(qa_float_f32), jax.tree.structure(qa_pinned_scalar)
    )
    self.assertEqual(
        jax.tree.structure(qa_pinned_scalar),
        jax.tree.structure(qa_pinned_dtype),
    )
    self.assertEqual(
        jax.tree.structure(qa_pinned_scalar), jax.tree.structure(qa_pinned_str)
    )

    pspec_qa = qarray.QArray(
        jax.sharding.PartitionSpec('x'),
        jax.sharding.PartitionSpec(None),
        qtype=jnp.int8,
    )
    mapped = jax.tree.map(
        lambda p: jax.sharding.PartitionSpec(*p, 'y'), pspec_qa
    )
    self.assertIsNone(mapped.dequant_dtype)
    self.assertEqual(mapped.qvalue, jax.sharding.PartitionSpec('x', 'y'))
    self.assertEqual(mapped.scale, jax.sharding.PartitionSpec(None, 'y'))


if __name__ == '__main__':
  absltest.main()

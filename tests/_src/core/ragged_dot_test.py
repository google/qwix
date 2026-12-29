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

from unittest import mock

from absl import logging
from absl.testing import absltest
from absl.testing import parameterized
import jax
from jax import numpy as jnp
import numpy as np
from qwix._src.core import qarray
from qwix._src.core import ragged_dot


def rel_mae(a, b):
  assert a.dtype == b.dtype and a.shape == b.shape
  return jnp.abs(a - b).mean() / jnp.abs(a).mean()


class RaggedDotTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    self._random_key = jax.random.key(42)

  def _make_array(self, shape, asymmetric=False):
    self._random_key, key = jax.random.split(self._random_key)
    if asymmetric:
      return jax.random.uniform(key, shape, jnp.float32)
    return jax.random.normal(key, shape, jnp.float32)

  @parameterized.named_parameters(
      dict(
          testcase_name='int8',
          lhs_shape=(128, 256),
          lhs_how=qarray.HowToQuantize(qtype=jnp.int8),
          rhs_shape=(4, 256, 64),
          rhs_how=qarray.HowToQuantize(qtype=jnp.int8),
          group_sizes=(64, 32, 16, 16),
          expected_mae=0.03,
      ),
      dict(
          testcase_name='channelwise',
          lhs_shape=(128, 256),
          lhs_how=qarray.HowToQuantize(
              qtype=jnp.float8_e5m2,
              channelwise_axes=(0,),
          ),
          rhs_shape=(4, 256, 64),
          rhs_how=qarray.HowToQuantize(
              qtype=jnp.float8_e5m2,
              channelwise_axes=(2,),
          ),
          group_sizes=(128, 100, 0, 28),
          expected_mae=0.08,
      ),
      dict(
          testcase_name='rhs_group_and_out_channelwise',
          lhs_shape=(128, 256),
          lhs_how=qarray.HowToQuantize(
              qtype=jnp.float8_e5m2,
              channelwise_axes=(0,),
          ),
          rhs_shape=(4, 256, 64),
          rhs_how=qarray.HowToQuantize(
              qtype=jnp.float8_e5m2,
              channelwise_axes=(0, 2),
          ),
          group_sizes=(128, 100, 0, 28),
          expected_mae=0.08,
      ),
  )
  def test_ragged_dot(
      self,
      *,
      lhs_shape: tuple[int, ...],
      lhs_how: qarray.HowToQuantize | None,
      rhs_shape: tuple[int, ...],
      rhs_how: qarray.HowToQuantize | None,
      group_sizes: tuple[int, ...],
      expected_mae: float,
  ):
    group_sizes = jnp.array(group_sizes)
    lhs = self._make_array(lhs_shape, asymmetric=False)
    rhs = self._make_array(rhs_shape, asymmetric=False)
    q_lhs = qarray.quantize(lhs, lhs_how) if lhs_how else lhs
    q_rhs = qarray.quantize(rhs, rhs_how) if rhs_how else rhs

    @jax.jit
    def _jitted_ragged_dot(lhs, rhs, fp_res):
      q_res = ragged_dot.ragged_dot(lhs, rhs, group_sizes)
      return rel_mae(q_res, fp_res)

    fp_res = jax.lax.ragged_dot(lhs, rhs, group_sizes)
    fp_mae = _jitted_ragged_dot(q_lhs, q_rhs, fp_res)

    logging.info('fp_mae=%s', fp_mae)
    self.assertLessEqual(fp_mae, expected_mae)

  @parameterized.named_parameters(
      dict(
          testcase_name='int8',
          lhs_shape=(128, 256),
          lhs_how=qarray.HowToQuantize(qtype=jnp.int8),
          rhs_shape=(4, 256, 64),
          rhs_how=qarray.HowToQuantize(qtype=jnp.int8),
          group_sizes=(64, 32, 16, 16),
          expected_mae=0.03,
      ),
      dict(
          testcase_name='lhs_asymmetric',
          lhs_shape=(128, 256),
          lhs_how=qarray.HowToQuantize(
              qtype=jnp.int8,
              calibration_method='minmax',
          ),
          rhs_shape=(4, 256, 64),
          rhs_how=qarray.HowToQuantize(
              qtype=jnp.int8,
              calibration_method='absmax',
          ),
          group_sizes=(50, 50, 28, 0),
          expected_mae=0.07,
          disable_fast_ragged_dot=True,
      ),
      dict(
          testcase_name='rhs_group_channelwise',
          lhs_shape=(128, 256),
          lhs_how=qarray.HowToQuantize(
              qtype=jnp.int8,
              calibration_method='absmax',
          ),
          rhs_shape=(4, 256, 64),
          rhs_how=qarray.HowToQuantize(
              qtype=jnp.int8,
              channelwise_axes=(0,),
              calibration_method='absmax',
          ),
          group_sizes=(128, 0, 0, 0),
          expected_mae=0.03,
      ),
      dict(
          testcase_name='rhs_k_tiled',
          lhs_shape=(128, 256),
          lhs_how=qarray.HowToQuantize(
              qtype=jnp.float8_e4m3fn,
              channelwise_axes=(0,),
              calibration_method='absmax',
          ),
          rhs_shape=(4, 256, 512),
          rhs_how=qarray.HowToQuantize(
              qtype=jnp.float8_e4m3fn,
              channelwise_axes=(2,),
              tiled_axes={1: 128},
              calibration_method='absmax',
          ),
          group_sizes=(10, 20, 30, 68),
          expected_mae=0.04,
      ),
      dict(
          testcase_name='rhs_k_tiled_g_channelwise',
          lhs_shape=(128, 256),
          lhs_how=qarray.HowToQuantize(
              qtype=jnp.float8_e4m3fn,
              channelwise_axes=(0,),
              calibration_method='absmax',
          ),
          rhs_shape=(4, 256, 512),
          rhs_how=qarray.HowToQuantize(
              qtype=jnp.float8_e4m3fn,
              channelwise_axes=(0, 2),
              tiled_axes={1: 128},
              calibration_method='absmax',
          ),
          group_sizes=(10, 20, 30, 68),
          expected_mae=0.04,
      ),
      dict(
          testcase_name='rhs_k_n_tiled_g_channelwise',
          lhs_shape=(128, 256),
          lhs_how=qarray.HowToQuantize(
              qtype=jnp.float8_e4m3fn,
              channelwise_axes=(0,),
              calibration_method='absmax',
          ),
          rhs_shape=(4, 256, 512),
          rhs_how=qarray.HowToQuantize(
              qtype=jnp.float8_e4m3fn,
              channelwise_axes=(0,),
              tiled_axes={1: 128, 2: 128},
              calibration_method='absmax',
          ),
          group_sizes=(10, 20, 30, 68),
          expected_mae=0.04,
      ),
      dict(
          testcase_name='lhs_tiled_rhs_k_n_tiled_g_channelwise',
          lhs_shape=(128, 256),
          lhs_how=qarray.HowToQuantize(
              qtype=jnp.float8_e4m3fn,
              channelwise_axes=(0,),
              tiled_axes={1: 128},
              calibration_method='absmax',
          ),
          rhs_shape=(4, 256, 512),
          rhs_how=qarray.HowToQuantize(
              qtype=jnp.float8_e4m3fn,
              channelwise_axes=(0,),
              tiled_axes={1: 128, 2: 128},
              calibration_method='absmax',
          ),
          group_sizes=(10, 20, 30, 68),
          expected_mae=0.04,
      ),
      dict(
          testcase_name='channelwise',
          lhs_shape=(128, 256),
          lhs_how=qarray.HowToQuantize(
              qtype=jnp.float8_e5m2,
              channelwise_axes=(0,),
          ),
          rhs_shape=(4, 256, 64),
          rhs_how=qarray.HowToQuantize(
              qtype=jnp.float8_e5m2,
              channelwise_axes=(2,),
          ),
          group_sizes=(128, 100, 0, 28),
          expected_mae=0.08,
      ),
      dict(
          testcase_name='rhs_group_and_out_channelwise',
          lhs_shape=(128, 256),
          lhs_how=qarray.HowToQuantize(
              qtype=jnp.float8_e5m2,
              channelwise_axes=(0,),
          ),
          rhs_shape=(4, 256, 64),
          rhs_how=qarray.HowToQuantize(
              qtype=jnp.float8_e5m2,
              channelwise_axes=(0, 2),
          ),
          group_sizes=(128, 100, 0, 28),
          expected_mae=0.08,
      ),
      dict(
          testcase_name='non_basic_tiled_contracting_dim',
          lhs_shape=(32, 620, 256),
          lhs_how=qarray.HowToQuantize(
              qtype=jnp.int8,
              tiled_axes={2: 64},
          ),
          rhs_shape=(32, 4, 256),
          rhs_how=qarray.HowToQuantize(
              qtype=jnp.int8,
              tiled_axes={2: 64},
          ),
          group_sizes=(60, 120, 190, 250),
          expected_mae=0.04,
          dot_dimension_numbers=jax.lax.RaggedDotDimensionNumbers(
              dot_dimension_numbers=(((2,), (2,)), ((0,), (0,))),
              lhs_ragged_dimensions=[1],
              rhs_group_dimensions=[1],
          ),
      ),
  )
  def test_ragged_dot_general(
      self,
      *,
      lhs_shape: tuple[int, ...],
      lhs_how: qarray.HowToQuantize | None,
      rhs_shape: tuple[int, ...],
      rhs_how: qarray.HowToQuantize | None,
      group_sizes: tuple[int, ...],
      expected_mae: float,
      disable_fast_ragged_dot: bool = False,
      dot_dimension_numbers: jax.lax.RaggedDotDimensionNumbers = ragged_dot._BASIC_RAGGED_DOT_DIMENSION_NUMBERS,
  ):
    if (
        'non_basic_tiled_contracting_dim' in self.id()
        and jax.default_backend() != 'cpu'
    ):
      self.skipTest(
          'Tiling with pre-existing batch dimensions is only supported on the'
          ' JAX CPU backend, not on accelerators.'
      )
    group_sizes = jnp.array(group_sizes)
    lhs_asymmetric = (
        lhs_how.calibration_method == 'minmax' if lhs_how else False
    )
    rhs_asymmetric = (
        rhs_how.calibration_method == 'minmax' if rhs_how else False
    )
    lhs = self._make_array(lhs_shape, lhs_asymmetric)
    rhs = self._make_array(rhs_shape, rhs_asymmetric)
    q_lhs = qarray.quantize(lhs, lhs_how) if lhs_how else lhs
    q_rhs = qarray.quantize(rhs, rhs_how) if rhs_how else rhs

    @jax.jit
    def _jitted_ragged_dot_general(lhs, rhs, fp_res):
      slow_res = ragged_dot._slow_ragged_dot_general(
          lhs, rhs, group_sizes, dot_dimension_numbers
      )
      if disable_fast_ragged_dot:
        fast_res = slow_res
      else:
        fast_res = ragged_dot._fast_ragged_dot_general(
            lhs,
            rhs,
            group_sizes,
            dot_dimension_numbers,
        )
      return (
          rel_mae(slow_res, fp_res),
          rel_mae(slow_res, fast_res),
      )

    fp_res = jax.lax.ragged_dot_general(
        lhs, rhs, group_sizes, dot_dimension_numbers
    )
    fp_mae, fast_mae = _jitted_ragged_dot_general(q_lhs, q_rhs, fp_res)

    logging.info('fp_mae=%s fast_mae=%s', fp_mae, fast_mae)
    self.assertLessEqual(fp_mae, expected_mae)
    self.assertLessEqual(fast_mae, 0.003)

  @parameterized.named_parameters(
      dict(
          testcase_name='fast',
          lhs_how=qarray.HowToQuantize(
              qtype=jnp.int8,
              calibration_method='absmax',
          ),
          rhs_how=qarray.HowToQuantize(
              qtype=jnp.int8,
              calibration_method='absmax',
          ),
          expect_fast=True,
      ),
      dict(
          testcase_name='fast_rhs_tiled',
          lhs_how=qarray.HowToQuantize(
              qtype=jnp.int8,
              calibration_method='absmax',
          ),
          rhs_how=qarray.HowToQuantize(
              qtype=jnp.int8,
              tiled_axes={1: 64},
              calibration_method='absmax',
          ),
          expect_fast=True,
      ),
      dict(
          testcase_name='rhs_group_and_out_channelwise_fast',
          lhs_how=qarray.HowToQuantize(
              qtype=jnp.float8_e5m2,
              channelwise_axes=(0,),
              calibration_method='absmax',
          ),
          rhs_how=qarray.HowToQuantize(
              qtype=jnp.float8_e5m2,
              channelwise_axes=(0, 2),
              calibration_method='absmax',
          ),
          expect_fast=True,
      ),
      dict(
          testcase_name='fast_rhs_k_channelwise',
          lhs_how=qarray.HowToQuantize(
              qtype=jnp.int8,
              calibration_method='absmax',
          ),
          rhs_how=qarray.HowToQuantize(
              qtype=jnp.int8,
              channelwise_axes=(1,),
              calibration_method='absmax',
          ),
          expect_fast=True,
      ),
      dict(
          testcase_name='slow_rhs_zp',
          lhs_how=qarray.HowToQuantize(
              qtype=jnp.int8,
              calibration_method='minmax',
          ),
          rhs_how=qarray.HowToQuantize(
              qtype=jnp.int8,
              calibration_method='minmax',
          ),
          expect_fast=False,
      ),
      dict(
          testcase_name='fast_rhs_k_and_n_tiled',
          lhs_how=qarray.HowToQuantize(
              qtype=jnp.float8_e4m3fn,
              channelwise_axes=(0,),
              calibration_method='absmax',
          ),
          rhs_how=qarray.HowToQuantize(
              qtype=jnp.float8_e4m3fn,
              channelwise_axes=(0,),
              tiled_axes={1: 128, 2: 32},
              calibration_method='absmax',
          ),
          expect_fast=True,
      ),
  )
  @mock.patch.object(ragged_dot, '_slow_ragged_dot_general', autospec=True)
  @mock.patch.object(ragged_dot, '_fast_ragged_dot_general', autospec=True)
  def test_ragged_dot_general_implementation(
      self,
      mock_fast,
      mock_slow,
      *,
      lhs_how: qarray.HowToQuantize | None,
      rhs_how: qarray.HowToQuantize | None,
      expect_fast: bool,
  ):
    mock_fast.return_value = jnp.ones((1, 1), jnp.float32)
    mock_slow.return_value = jnp.ones((1, 1), jnp.float32)

    lhs_shape = (128, 256)
    rhs_shape = (2, 256, 64)
    group_sizes = jnp.array((100, 28))

    lhs = jax.random.normal(jax.random.key(0), lhs_shape, jnp.float32)
    rhs = jax.random.normal(jax.random.key(1), rhs_shape, jnp.float32)

    q_lhs = qarray.quantize(lhs, lhs_how) if lhs_how else lhs
    q_rhs = qarray.quantize(rhs, rhs_how) if rhs_how else rhs

    ragged_dot.ragged_dot_general(
        q_lhs,
        q_rhs,
        group_sizes,
        ragged_dot._BASIC_RAGGED_DOT_DIMENSION_NUMBERS,
    )
    if expect_fast:
      mock_fast.assert_called_once()
      mock_slow.assert_not_called()
    else:
      mock_fast.assert_not_called()
      mock_slow.assert_called_once()

  @parameterized.named_parameters(
      dict(testcase_name='nf4_nf4', lhs_qtype='nf4', rhs_qtype='nf4'),
      dict(testcase_name='int8_nf4', lhs_qtype=jnp.int8, rhs_qtype='nf4'),
      dict(testcase_name='nf4_int8', lhs_qtype='nf4', rhs_qtype=jnp.int8),
  )
  def test_can_dequant_on_output_dispatch(
      self,
      lhs_qtype: jax.typing.DTypeLike,
      rhs_qtype: jax.typing.DTypeLike,
  ):
    lhs_fp = self._make_array((32, 64))
    rhs_fp = self._make_array((2, 64, 16))
    group_sizes = jnp.array((20, 12))
    q_lhs = qarray.quantize(lhs_fp, qarray.HowToQuantize(qtype=lhs_qtype))
    q_rhs = qarray.quantize(rhs_fp, qarray.HowToQuantize(qtype=rhs_qtype))
    dnums = ragged_dot._BASIC_RAGGED_DOT_DIMENSION_NUMBERS

    expected = jax.jit(
        lambda lhs, rhs, sizes: jax.lax.ragged_dot_general(
            qarray.dequantize(lhs), qarray.dequantize(rhs), sizes, dnums
        )
    )(q_lhs, q_rhs, group_sizes)
    with (
        mock.patch.object(
            ragged_dot,
            '_fast_ragged_dot_general',
            wraps=ragged_dot._fast_ragged_dot_general,
        ) as mock_fast,
        mock.patch.object(
            ragged_dot,
            '_slow_ragged_dot_general',
            wraps=ragged_dot._slow_ragged_dot_general,
        ) as mock_slow,
    ):
      actual = jax.jit(ragged_dot.ragged_dot_general, static_argnums=3)(
          q_lhs, q_rhs, group_sizes, dnums
      )
    mock_fast.assert_not_called()
    mock_slow.assert_called_once()
    np.testing.assert_array_equal(actual, expected)

  @parameterized.named_parameters(
      dict(
          testcase_name='bf16_uneven_with_empty_group',
          scale_dtype=jnp.bfloat16,
          rhs_scale_shape=(8, 1, 64),
          lhs_shape=(128, 256),
          group_sizes=(20, 0, 35, 13, 0, 30, 15, 15),
          dnums=ragged_dot._BASIC_RAGGED_DOT_DIMENSION_NUMBERS,
          expect_onehot=True,
      ),
      dict(
          testcase_name='f32_group_only_trailing_zeros',
          scale_dtype=jnp.float32,
          rhs_scale_shape=(4, 1, 1),
          lhs_shape=(64, 128),
          group_sizes=(16, 0, 24, 0),
          dnums=ragged_dot._BASIC_RAGGED_DOT_DIMENSION_NUMBERS,
          expect_onehot=True,
      ),
      dict(
          testcase_name='bf16_overflow_group_sizes',
          scale_dtype=jnp.bfloat16,
          rhs_scale_shape=(4, 1, 32),
          lhs_shape=(64, 128),
          group_sizes=(40, 50, 0, 20),
          dnums=ragged_dot._BASIC_RAGGED_DOT_DIMENSION_NUMBERS,
          expect_onehot=True,
      ),
      dict(
          testcase_name='fallback_non_basic_dnums',
          scale_dtype=jnp.bfloat16,
          rhs_scale_shape=(4, 32, 1),
          lhs_shape=(64, 128),
          group_sizes=(16, 16, 16, 16),
          dnums=jax.lax.RaggedDotDimensionNumbers(
              dot_dimension_numbers=(((1,), (2,)), ((), ())),
              lhs_ragged_dimensions=[0],
              rhs_group_dimensions=[0],
          ),
          expect_onehot=False,
      ),
  )
  def test_apply_group_channelwise_scale_onehot_parity(
      self,
      *,
      scale_dtype: jax.typing.DTypeLike,
      rhs_scale_shape: tuple[int, ...],
      lhs_shape: tuple[int, ...],
      group_sizes: tuple[int, ...],
      dnums: jax.lax.RaggedDotDimensionNumbers,
      expect_onehot: bool,
  ):
    rhs_scale = self._make_array(rhs_scale_shape).astype(scale_dtype)
    gs = jnp.array(group_sizes, dtype=jnp.int32)

    @jax.jit
    def _ref(s, sizes):
      return jax.lax.ragged_dot_general(
          jnp.ones((lhs_shape[0], 1), s.dtype),
          s,
          sizes,
          dnums,
          precision=jax.lax.Precision.HIGHEST,
      )

    expected = _ref(rhs_scale, gs)

    with mock.patch.object(
        jax.lax,
        'ragged_dot_general',
        wraps=jax.lax.ragged_dot_general,
    ) as mock_rdg:
      actual = jax.jit(
          lambda s, sizes: ragged_dot._apply_group_channelwise_scale(
              s,
              lhs_shape,
              sizes,
              dnums,
              precision=jax.lax.Precision.HIGHEST,
              group_offset=None,
          )
      )(rhs_scale, gs)

    if expect_onehot:
      mock_rdg.assert_not_called()
    else:
      mock_rdg.assert_called_once()
    self.assertEqual(actual.dtype, expected.dtype)
    np.testing.assert_array_equal(actual, expected)


if __name__ == '__main__':
  absltest.main()

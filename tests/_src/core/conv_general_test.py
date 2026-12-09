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
"""CPU tests for conv_general."""

from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import jax
from jax import numpy as jnp
import numpy as np
from qwix._src.core import conv_general
from qwix._src.core import conv_general_qt
from qwix._src.core import qarray


class ConvGeneralTest(parameterized.TestCase):

  @parameterized.named_parameters(
      dict(
          testcase_name='i8_i8',
          lhs_dtype=jnp.int8,
          rhs_dtype=jnp.int8,
          expected_output_dtype=jnp.int32,
      ),
      dict(
          testcase_name='i8_i8f32',
          lhs_dtype=jnp.int8,
          rhs_dtype=(jnp.int8, jnp.float32),
          expected_output_dtype=jnp.float32,
      ),
  )
  def test_output_dtype(self, lhs_dtype, rhs_dtype, expected_output_dtype):
    if (
        jax.devices()[0].platform == 'gpu'
        and expected_output_dtype == jnp.int32
    ):
      self.skipTest(
          'CuDNN does not support int8 x int8 -> int32 convolutions on GPU.'
      )
    lhs_shape = (1, 3, 10, 10)
    rhs_shape = (5, 3, 2, 2)
    dnums = ('NCHW', 'OIHW', 'NCHW')

    if isinstance(lhs_dtype, tuple):
      lhs = qarray.QArray(
          jnp.ones(lhs_shape, lhs_dtype[0]),
          jnp.ones((1, 3, 1, 1), lhs_dtype[1]),
      )
    else:
      lhs = jnp.ones(lhs_shape, lhs_dtype)
    if isinstance(rhs_dtype, tuple):
      rhs = qarray.QArray(
          jnp.ones(rhs_shape, rhs_dtype[0]),
          jnp.ones((5, 1, 1, 1), rhs_dtype[1]),
      )
    else:
      rhs = jnp.ones(rhs_shape, rhs_dtype)

    result = conv_general.conv_general_dilated(
        lhs,
        rhs,
        window_strides=(1, 1),
        padding='SAME',
        dimension_numbers=dnums,
    )
    self.assertEqual(result.dtype, expected_output_dtype)

  @parameterized.named_parameters(
      dict(
          testcase_name='feature_groups_nchw',
          lhs_shape=(4, 6, 8, 8),
          rhs_shape=(6, 2, 3, 3),
          dnums=('NCHW', 'OIHW', 'NCHW'),
          feature_group_count=3,
          batch_group_count=1,
      ),
      dict(
          testcase_name='batch_groups_nchw',
          lhs_shape=(6, 4, 8, 8),
          rhs_shape=(6, 4, 3, 3),
          dnums=('NCHW', 'OIHW', 'NCHW'),
          feature_group_count=1,
          batch_group_count=3,
      ),
      dict(
          testcase_name='batch_groups_nhwc',
          lhs_shape=(4, 8, 8, 3),
          rhs_shape=(3, 3, 3, 6),
          dnums=('NHWC', 'HWIO', 'NHWC'),
          feature_group_count=1,
          batch_group_count=2,
      ),
      dict(
          testcase_name='batch_groups_per_tensor_nhwc',
          lhs_shape=(4, 8, 8, 3),
          rhs_shape=(3, 3, 3, 6),
          dnums=('NHWC', 'HWIO', 'NHWC'),
          feature_group_count=1,
          batch_group_count=2,
          per_tensor=True,
      ),
  )
  def test_grouped_conv_fast_matches_slow(
      self,
      lhs_shape,
      rhs_shape,
      dnums,
      feature_group_count,
      batch_group_count,
      per_tensor=False,
  ):
    if jax.devices()[0].platform == 'gpu':
      self.skipTest(
          'Fast int8 conv_general_dilated is not supported by CuDNN on GPU.'
      )
    dnums = jax.lax.conv_dimension_numbers(lhs_shape, rhs_shape, dnums)
    lhs_fp = jnp.arange(jnp.prod(jnp.array(lhs_shape)), dtype=jnp.float32)
    lhs_fp = jnp.sin(lhs_fp).reshape(lhs_shape)
    batch_axis = dnums.lhs_spec[0]
    batch_scales = (
        2.0 ** jnp.arange(lhs_shape[batch_axis], dtype=jnp.float32)
    ).reshape([-1 if i == batch_axis else 1 for i in range(len(lhs_shape))])
    lhs_fp = lhs_fp * batch_scales
    rhs_fp = jnp.arange(jnp.prod(jnp.array(rhs_shape)), dtype=jnp.float32)
    rhs_fp = jnp.cos(rhs_fp).reshape(rhs_shape)
    lhs_how = conv_general.get_how_to_quantize(
        dimension_numbers=dnums, for_lhs=True, qtype=jnp.int8
    )
    rhs_how = conv_general.get_how_to_quantize(
        dimension_numbers=dnums, for_lhs=False, qtype=jnp.int8
    )
    if per_tensor:
      lhs_how = qarray.HowToQuantize(qtype=jnp.int8)
      rhs_how = qarray.HowToQuantize(qtype=jnp.int8)
    lhs_q = qarray.quantize(lhs_fp, lhs_how)
    rhs_q = qarray.quantize(rhs_fp, rhs_how)
    fast_out = conv_general._fast_conv_general_dilated(
        lhs_q,
        rhs_q,
        window_strides=(1, 1),
        padding='SAME',
        dimension_numbers=dnums,
        feature_group_count=feature_group_count,
        batch_group_count=batch_group_count,
    )
    slow_out = conv_general._slow_conv_general_dilated(
        lhs_q,
        rhs_q,
        window_strides=(1, 1),
        padding='SAME',
        dimension_numbers=dnums,
        feature_group_count=feature_group_count,
        batch_group_count=batch_group_count,
    )
    self.assertEqual(fast_out.shape, slow_out.shape)
    np.testing.assert_allclose(fast_out, slow_out, rtol=1e-5, atol=1e-5)

  @parameterized.named_parameters(
      ('nf4_nf4', 'nf4', 'nf4', False),
      ('int8_nf4', jnp.int8, 'nf4', False),
      ('nf4_int8', 'nf4', jnp.int8, False),
      ('int8_int8', jnp.int8, jnp.int8, True),
  )
  def test_can_dequant_on_output_dispatch(
      self,
      lhs_qtype: jax.typing.DTypeLike,
      rhs_qtype: jax.typing.DTypeLike,
      expect_fast: bool,
  ):
    lhs_shape = (2, 4, 6, 6)
    rhs_shape = (3, 4, 3, 3)
    dnums = jax.lax.conv_dimension_numbers(
        lhs_shape, rhs_shape, ('NCHW', 'OIHW', 'NCHW')
    )
    lhs_q = qarray.quantize(
        jax.random.normal(jax.random.key(0), lhs_shape, jnp.float32),
        conv_general.get_how_to_quantize(
            dimension_numbers=dnums, for_lhs=True, qtype=lhs_qtype
        ),
    )
    rhs_q = qarray.quantize(
        jax.random.normal(jax.random.key(1), rhs_shape, jnp.float32),
        conv_general.get_how_to_quantize(
            dimension_numbers=dnums, for_lhs=False, qtype=rhs_qtype
        ),
    )
    conv_kwargs = dict(
        window_strides=(1, 1), padding='SAME', dimension_numbers=dnums
    )
    expected = jax.lax.conv_general_dilated(
        qarray.dequantize(lhs_q), qarray.dequantize(rhs_q), **conv_kwargs
    )
    if expect_fast and jax.devices()[0].platform == 'gpu':
      expect_fast = False
    with (
        mock.patch.object(
            conv_general,
            '_fast_conv_general_dilated',
            wraps=conv_general._fast_conv_general_dilated,
        ) as mock_fast,
        mock.patch.object(
            conv_general,
            '_slow_conv_general_dilated',
            wraps=conv_general._slow_conv_general_dilated,
        ) as mock_slow,
    ):
      actual = conv_general.conv_general_dilated(lhs_q, rhs_q, **conv_kwargs)
    if expect_fast:
      mock_fast.assert_called_once()
      mock_slow.assert_not_called()
      np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-5)
    else:
      mock_fast.assert_not_called()
      mock_slow.assert_called_once()
      np.testing.assert_array_equal(actual, expected)

  def test_get_device_platform_uses_abstract_mesh(self):
    fake_mesh = mock.MagicMock()
    fake_mesh.abstract_device.platform = 'gpu'
    with mock.patch.object(
        jax.sharding, 'get_abstract_mesh', return_value=fake_mesh
    ):
      self.assertEqual(conv_general._get_device_platform(), 'gpu')

  def test_get_device_platform_fallback_without_abstract_device(self):
    fake_mesh = mock.MagicMock()
    fake_mesh.abstract_device = None
    fake_device = mock.MagicMock()
    fake_device.platform = 'gpu'
    with (
        mock.patch.object(
            jax.sharding, 'get_abstract_mesh', return_value=fake_mesh
        ),
        mock.patch.object(jax, 'devices', return_value=[fake_device]),
    ):
      self.assertEqual(conv_general._get_device_platform(), 'gpu')

  @parameterized.named_parameters(
      dict(
          testcase_name='qarray_i8_qarray_i8',
          lhs_kind='qarray_i8',
          rhs_kind='qarray_i8',
          expect_fast=False,
      ),
      dict(
          testcase_name='array_i8_qarray_i8',
          lhs_kind='array_i8',
          rhs_kind='qarray_i8',
          expect_fast=False,
      ),
      dict(
          testcase_name='qarray_i8_array_i8',
          lhs_kind='qarray_i8',
          rhs_kind='array_i8',
          expect_fast=False,
      ),
      dict(
          testcase_name='qarray_fp8_qarray_fp8',
          lhs_kind='qarray_fp8',
          rhs_kind='qarray_fp8',
          expect_fast=True,
      ),
  )
  def test_gpu_integer_conv_fallback(self, lhs_kind, rhs_kind, expect_fast):
    lhs_shape = (2, 4, 6, 6)
    rhs_shape = (3, 4, 3, 3)
    dnums = jax.lax.conv_dimension_numbers(
        lhs_shape, rhs_shape, ('NCHW', 'OIHW', 'NCHW')
    )

    def make_operand(kind, shape, key_seed, for_lhs):
      if kind == 'array_i8':
        return jax.random.randint(
            jax.random.key(key_seed), shape, -8, 8, jnp.int8
        )
      qtype = jnp.int8 if kind == 'qarray_i8' else jnp.float8_e4m3fn
      how = conv_general.get_how_to_quantize(
          dimension_numbers=dnums, for_lhs=for_lhs, qtype=qtype
      )
      return qarray.quantize(
          jax.random.normal(jax.random.key(key_seed), shape, jnp.float32), how
      )

    lhs = make_operand(lhs_kind, lhs_shape, 0, for_lhs=True)
    rhs = make_operand(rhs_kind, rhs_shape, 1, for_lhs=False)
    conv_kwargs = dict(
        window_strides=(1, 1), padding='SAME', dimension_numbers=dnums
    )

    lhs_fp = (
        qarray.dequantize(lhs)
        if isinstance(lhs, qarray.QArray)
        else lhs.astype(jnp.float32)
    )
    rhs_fp = (
        qarray.dequantize(rhs)
        if isinstance(rhs, qarray.QArray)
        else rhs.astype(jnp.float32)
    )
    expected = jax.lax.conv_general_dilated(lhs_fp, rhs_fp, **conv_kwargs)

    with (
        mock.patch.object(
            conv_general, '_get_device_platform', return_value='gpu'
        ),
        mock.patch.object(
            conv_general,
            '_fast_conv_general_dilated',
            wraps=conv_general._fast_conv_general_dilated,
        ) as mock_fast,
        mock.patch.object(
            conv_general,
            '_slow_conv_general_dilated',
            wraps=conv_general._slow_conv_general_dilated,
        ) as mock_slow,
    ):
      actual = conv_general.conv_general_dilated(lhs, rhs, **conv_kwargs)

    self.assertEqual(actual.dtype, jnp.float32)
    if expect_fast:
      mock_fast.assert_called_once()
      mock_slow.assert_not_called()
      np.testing.assert_allclose(actual, expected, rtol=1e-2, atol=1e-2)
    else:
      mock_fast.assert_not_called()
      mock_slow.assert_called_once()
      np.testing.assert_array_equal(actual, expected)

  def test_gpu_conv_general_qt_int8_bwd_falls_back_to_slow(self):
    lhs = jax.random.normal(jax.random.key(0), (2, 4, 8, 8), jnp.float32)
    rhs = jax.random.normal(jax.random.key(1), (6, 4, 3, 3), jnp.float32)
    dnums = ('NCHW', 'OIHW', 'NCHW')
    config = conv_general_qt.ConvGeneralQtConfig(
        lhs_qtype='int8',
        rhs_qtype='int8',
        dlhs_grad_qtype='int8',
        drhs_grad_qtype='int8',
    )

    def run_qt(lhs_arr, rhs_arr):
      return jnp.sum(
          conv_general_qt.conv_general_qt(
              lhs_arr,
              rhs_arr,
              config,
              window_strides=(1, 1),
              padding='SAME',
              dimension_numbers=dnums,
          )
      )

    cpu_out, cpu_grads = jax.value_and_grad(run_qt, argnums=(0, 1))(lhs, rhs)
    with (
        mock.patch.object(
            conv_general, '_get_device_platform', return_value='gpu'
        ),
        mock.patch.object(
            conv_general,
            '_fast_conv_general_dilated',
            wraps=conv_general._fast_conv_general_dilated,
        ) as mock_fast,
        mock.patch.object(
            conv_general,
            '_slow_conv_general_dilated',
            wraps=conv_general._slow_conv_general_dilated,
        ) as mock_slow,
    ):
      gpu_out, gpu_grads = jax.value_and_grad(run_qt, argnums=(0, 1))(lhs, rhs)

    mock_fast.assert_not_called()
    self.assertEqual(mock_slow.call_count, 3)
    np.testing.assert_allclose(gpu_out, cpu_out, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(gpu_grads[0], cpu_grads[0], rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(gpu_grads[1], cpu_grads[1], rtol=1e-4, atol=1e-4)


if __name__ == '__main__':
  absltest.main()

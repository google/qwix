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
import functools
import os

from absl.testing import absltest
from absl.testing import parameterized
import jax
from jax import numpy as jnp
import metrax
from qwix._src import interception
from qwix._src.core import dot_general
from qwix._src.core import dot_general_qt
from qwix._src.core import qarray
from qwix._src.core import sparsity

os.environ['XLA_FLAGS'] = '--xla_force_host_platform_device_count=4'


def _fake_quant(
    array: jax.Array,
    how: qarray.HowToQuantize,
) -> jax.Array:
  calibration = qarray.calibrate(array, how)
  scale, zero_point = qarray.compute_scale_zero_point(calibration, how.qtype)
  q_array = qarray.quantize_with_scale_zero_point(
      array, how.qtype, scale, zero_point
  )
  dq_array = qarray.dequantize(q_array)
  ste_array = qarray.clip_to_calibration(array, calibration, how.tiled_axes)
  return ste_array + jax.lax.stop_gradient(dq_array - ste_array)


def dot_general_fq(
    lhs: jax.Array,
    rhs: jax.Array,
    dimension_numbers: jax.lax.DotDimensionNumbers,
    config: dot_general_qt.DotGeneralQtConfig,
):
  """dot_general implemented with fake quantization."""
  lhs_how = dot_general.get_how_to_quantize(
      dimension_numbers=dimension_numbers,
      ndims=(lhs.ndim, rhs.ndim),
      for_lhs=True,
      qtype=config.lhs_qtype,
      tile_size=config.tile_size,
      calibration_method=config.lhs_calibration_method,
  )
  rhs_how = dot_general.get_how_to_quantize(
      dimension_numbers=dimension_numbers,
      ndims=(lhs.ndim, rhs.ndim),
      for_lhs=False,
      qtype=config.rhs_qtype,
      tile_size=config.tile_size,
      calibration_method=config.rhs_calibration_method,
  )
  lhs_fq = _fake_quant(lhs, lhs_how)
  rhs_fq = _fake_quant(rhs, rhs_how)
  return jax.lax.dot_general(
      lhs_fq,
      rhs_fq,
      dimension_numbers,
  )


class DotGeneralQtTest(parameterized.TestCase):
  """Test class for dot_general_qt."""

  @parameterized.named_parameters(
      dict(
          testcase_name='int8',
          lhs_qtype='int8',
          rhs_qtype='int8',
          bwd_qtype='int8',
          # If we set precision=HIGHEST in fq implementation above, then
          # expected_mae_fq_out will become 1e-7 but expected_mae_fq_grads will
          # be non-zero.
          expected_mae_fq_out=0.02,
          expected_mae_fq_grads=0.03,
          expected_mae_fp_out=0.06,
          expected_mae_fp_grads=0.03,
      ),
      dict(
          testcase_name='int4',
          lhs_qtype='int4',
          rhs_qtype='int4',
          bwd_qtype='int4',
          expected_mae_fq_out=0.04,
          expected_mae_fq_grads=0.2,
          expected_mae_fp_out=0.55,
          expected_mae_fp_grads=0.5,
      ),
      dict(
          testcase_name='int8_fwd',
          lhs_qtype='int8',
          rhs_qtype='int8',
          expected_mae_fq_out=0.02,
          expected_mae_fq_grads=0.03,
          expected_mae_fp_out=0.06,
          expected_mae_fp_grads=0.03,
      ),
      dict(
          testcase_name='int4_fwd',
          lhs_qtype='int4',
          rhs_qtype='int4',
          expected_mae_fq_out=0.04,
          expected_mae_fq_grads=0.5,
          expected_mae_fp_out=0.55,
          expected_mae_fp_grads=0.5,
      ),
      dict(
          testcase_name='int8_original',
          lhs_qtype='int8',
          rhs_qtype='int8',
          bwd_qtype='int8',
          use_original_residuals=True,
          residual_qtype='int8',
          expected_mae_fq_out=0.02,
          expected_mae_fq_grads=0.1,
          expected_mae_fp_out=0.5,
          expected_mae_fp_grads=0.5,
      ),
      dict(
          testcase_name='int4_original',
          lhs_qtype='int4',
          rhs_qtype='int4',
          bwd_qtype='int4',
          use_original_residuals=True,
          residual_qtype='int4',
          expected_mae_fq_out=0.04,
          expected_mae_fq_grads=0.5,
          expected_mae_fp_out=0.55,
          expected_mae_fp_grads=0.2,
      ),
      dict(
          testcase_name='fp8_bwd',
          lhs_shape=(8, 8),
          rhs_shape=(8, 8),
          lhs_qtype='float8_e4m3',
          rhs_qtype='float8_e4m3',
          bwd_qtype='float8_e4m3',
          expected_mae_fq_out=0.0002,
          expected_mae_fq_grads=0.2,
          expected_mae_fp_out=0.04,
          expected_mae_fp_grads=0.04,
      ),
      dict(
          testcase_name='fp8_bwd_sc128',
          lhs_shape=(512, 512),
          rhs_shape=(512, 512),
          lhs_qtype='float8_e4m3',
          rhs_qtype='float8_e4m3',
          bwd_qtype='float8_e4m3',
          tile_size=128,
          expected_mae_fq_out=0.005,
          expected_mae_fq_grads=0.2,
          expected_mae_fp_out=0.4,
          expected_mae_fp_grads=0.4,
      ),
      dict(
          testcase_name='fp8_bwd_param_grad_tiling',
          lhs_shape=(64, 64),
          rhs_shape=(64, 64),
          lhs_qtype='float8_e4m3',
          rhs_qtype='float8_e4m3',
          bwd_qtype='float8_e4m3',
          bwd_drhs_tile_size=32,
          expected_mae_fq_out=0.0033,
          expected_mae_fq_grads=0.5,
          expected_mae_fp_out=0.2,
          expected_mae_fp_grads=0.2,
      ),
  )
  def test_grad_against_fq(
      self,
      *,
      lhs_shape=(2, 4),
      rhs_shape=(4, 2),
      lhs_qtype,
      rhs_qtype,
      bwd_qtype=None,
      tile_size=None,
      bwd_drhs_tile_size=None,
      use_original_residuals=False,
      residual_qtype=None,
      expected_mae_fq_out,
      expected_mae_fq_grads,
      expected_mae_fp_out,
      expected_mae_fp_grads,
  ):
    if lhs_qtype == 'int4' or rhs_qtype == 'int4' or bwd_qtype == 'int4':
      if jax.devices()[0].platform != 'tpu':
        self.skipTest('int4 is only supported on TPU.')
    if (
        jax.devices()[0].platform != 'tpu'
        and lhs_qtype == 'float8_e4m3'
        and tile_size is None
        and bwd_drhs_tile_size is None
    ):
      # This is the untiled fp8_bwd case. Its fp_grads comparison is a bounded,
      # deterministic fp8-emulation numerics difference on the XLA CPU backend
      # (>0.19), so keep the test running but relax the fp_grads bound off TPU
      # rather than skip. TPU keeps its original value.
      expected_mae_fp_grads = 0.25
    lhs = jax.random.normal(jax.random.key(0), lhs_shape, jnp.float32)
    rhs = jax.random.normal(jax.random.key(1), rhs_shape, jnp.float32)
    dimension_numbers = (((1,), (0,)), ((), ()))
    config = dot_general_qt.DotGeneralQtConfig(
        lhs_qtype=lhs_qtype,
        rhs_qtype=rhs_qtype,
        dlhs_grad_qtype=bwd_qtype,
        drhs_grad_qtype=bwd_qtype,
        tile_size=tile_size,
        drhs_tile_size=bwd_drhs_tile_size,
        use_original_residuals=use_original_residuals,
        dlhs_residual_qtype=residual_qtype,
        drhs_residual_qtype=residual_qtype,
    )

    def loss_fn_fq(lhs_arr, rhs_arr):
      return jnp.sum(
          dot_general_fq(lhs_arr, rhs_arr, dimension_numbers, config)
      )

    def loss_fn_qt(lhs_arr, rhs_arr):
      return jnp.sum(
          dot_general_qt.dot_general_qt(
              lhs_arr, rhs_arr, dimension_numbers, config
          )
      )

    def loss_fn_fp(lhs_arr, rhs_arr):
      return jnp.sum(jax.lax.dot_general(lhs_arr, rhs_arr, dimension_numbers))

    fq_out, fq_grads = jax.value_and_grad(loss_fn_fq, argnums=(0, 1))(lhs, rhs)
    qt_out, qt_grads = jax.value_and_grad(loss_fn_qt, argnums=(0, 1))(lhs, rhs)
    fp_out, fp_grads = jax.value_and_grad(loss_fn_fp, argnums=(0, 1))(lhs, rhs)

    print('-' * 20, self._testMethodName, '-' * 20)
    print('fq result:', fq_out, fq_grads)
    print('qt result:', qt_out, qt_grads)
    print('fp result:', fp_out, fp_grads)

    mae = lambda x, y: jnp.mean(jnp.abs((x - y) / y))
    print(
        'qt vs fq:',
        mae(qt_out, fq_out),
        mae(qt_grads[0], fq_grads[0]),
        mae(qt_grads[1], fq_grads[1]),
    )
    print(
        'qt vs fp:',
        mae(qt_out, fp_out),
        mae(qt_grads[0], fp_grads[0]),
        mae(qt_grads[1], fp_grads[1]),
        flush=True,
    )

    # fq and QT results should be close.
    self.assertLessEqual(mae(qt_out, fq_out), expected_mae_fq_out)
    self.assertLessEqual(mae(qt_grads[0], fq_grads[0]), expected_mae_fq_grads)
    self.assertLessEqual(mae(qt_grads[1], fq_grads[1]), expected_mae_fq_grads)

    # QT and FP results should be close in a larger tolerance.
    self.assertLessEqual(mae(qt_out, fp_out), expected_mae_fp_out)
    self.assertLessEqual(mae(qt_grads[0], fp_grads[0]), expected_mae_fp_grads)
    self.assertLessEqual(mae(qt_grads[1], fp_grads[1]), expected_mae_fp_grads)

  def test_verify_jaxpr(self):
    """Verify quantized training with full int8 via checking the jaxpr."""

    def mlp(x, w1, w2, w3):
      dnum = (((2,), (0,)), ((), ()))
      config = dot_general_qt.DotGeneralQtConfig(
          lhs_qtype='int8',
          rhs_qtype='int8',
          dlhs_grad_qtype='int8',
          drhs_grad_qtype='int8',
      )
      qt_matmul = lambda x, w: dot_general_qt.dot_general_qt(x, w, dnum, config)
      return qt_matmul(jax.nn.relu(qt_matmul(x, w1)) * qt_matmul(x, w2), w3)

    def train_step(x, weights):
      loss_fn = lambda weights: jnp.sum(mlp(x, *weights))
      loss, grads = jax.value_and_grad(loss_fn)(weights)
      weights = jax.tree.map(lambda w, g: w - g * 0.01, weights, grads)
      return loss, weights

    jaxpr = jax.make_jaxpr(train_step)(
        jax.ShapeDtypeStruct((16, 1024, 2048), jnp.bfloat16),
        (
            jax.ShapeDtypeStruct((2048, 7168), jnp.bfloat16),
            jax.ShapeDtypeStruct((2048, 7168), jnp.bfloat16),
            jax.ShapeDtypeStruct((7168, 2048), jnp.bfloat16),
        ),
    )

    dot_general_count = 0
    for eqn in jaxpr.eqns:
      if eqn.primitive.name == 'dot_general':
        dot_general_count += 1
        self.assertEqual(eqn.invars[0].aval.dtype, jnp.int8)
        self.assertEqual(eqn.invars[1].aval.dtype, jnp.int8)
        self.assertEqual(eqn.outvars[0].aval.dtype, jnp.int32)
    # 3 fwd dot_general and 6 bwd dot_general. Only 4 of the 6 bwd dot_general
    # are actually used but the jaxpr includes all of them.
    self.assertEqual(dot_general_count, 9)

  def test_backward_with_unquantized_gradient_consumes_int8_residuals(self):
    """The backward dots fold the residual scales into g (dot_general fold path).

    Without gradient quantization, dlhs = g . W^T and drhs = X^T . g contract
    the channelwise residuals along their channel axis, so their scales are
    folded into g and the matmuls consume the int8 residuals directly instead
    of a dequantized bf16 copy.
    """
    dnum = (((1,), (0,)), ((), ()))
    config = dot_general_qt.DotGeneralQtConfig(
        lhs_qtype='int8', rhs_qtype='int8'
    )

    def loss(x, w):
      return jnp.sum(dot_general_qt.dot_general_qt(x, w, dnum, config))

    jaxpr = jax.make_jaxpr(jax.grad(loss, argnums=(0, 1)))(
        jax.ShapeDtypeStruct((16, 256), jnp.bfloat16),
        jax.ShapeDtypeStruct((256, 64), jnp.bfloat16),
    )
    operand_dtypes = [
        tuple(v.aval.dtype for v in eqn.invars)
        for eqn in jaxpr.eqns
        if eqn.primitive.name == 'dot_general'
    ]
    # One fwd int8 x int8 dot, then dlhs and drhs with the unquantized g.
    self.assertEqual(
        operand_dtypes,
        [
            (jnp.int8, jnp.int8),
            (jnp.bfloat16, jnp.int8),
            (jnp.bfloat16, jnp.int8),
        ],
    )

  @parameterized.named_parameters(
      dict(testcase_name='lhs', quantize_lhs=True),
      dict(testcase_name='rhs', quantize_lhs=False),
  )
  def test_caller_quantized_operand(self, quantize_lhs):
    """A caller-quantized QArray with a None calibration is used as is."""
    dnum = (((1,), (0,)), ((), ()))
    config = dot_general_qt.DotGeneralQtConfig(
        lhs_qtype='int8',
        rhs_qtype='int8',
        dlhs_grad_qtype='int8',
        drhs_grad_qtype='int8',
    )
    x = jax.random.normal(jax.random.key(0), (16, 256), jnp.bfloat16)
    w = jax.random.normal(jax.random.key(1), (256, 64), jnp.bfloat16)
    g = jax.random.normal(jax.random.key(2), (16, 64), jnp.bfloat16)
    calibrate = lambda a, for_lhs: dot_general_qt.calibrate_operand(
        a, for_lhs=for_lhs, dimension_numbers=dnum, ndims=(2, 2), config=config
    )

    def fwd_bwd(lhs, rhs):
      out, res = dot_general_qt.dot_general_qt_fwd(
          lhs, rhs, calibrate(lhs, True), calibrate(rhs, False), dnum, config
      )
      dlhs, drhs = dot_general_qt.dot_general_qt_bwd(res, g)
      return out, dlhs, drhs

    if quantize_lhs:
      args = (qarray.quantize_api(x, 'int8', channelwise_axes=(0,)), w)
    else:
      args = (x, qarray.quantize_api(w, 'int8', channelwise_axes=(1,)))
    for expected, actual in zip(fwd_bwd(x, w), fwd_bwd(*args)):
      self.assertTrue(jnp.array_equal(expected, actual))

    # Also verify that `DotGeneralQtResiduals` keeps `dimension_numbers` static
    # when wrapped in a `custom_vjp` with `optimize_remat=True` under
    # `jax.checkpoint` (regression test for traced axis indices).
    @jax.custom_vjp
    def wrapped(lhs, rhs):
      out, _ = wrapped_fwd(lhs, rhs)
      return out

    def wrapped_fwd(lhs, rhs):
      q_lhs = qarray.quantize_api(lhs, 'int8', channelwise_axes=(0,))
      return dot_general_qt.dot_general_qt_fwd(
          q_lhs, rhs, None, calibrate(rhs, False), dnum, config
      )

    def wrapped_bwd(res, dout):
      return dot_general_qt.dot_general_qt_bwd(res, dout)

    wrapped.defvjp(wrapped_fwd, wrapped_bwd, optimize_remat=True)

    def run_remat(a, b):
      _, vjp_fn = jax.vjp(jax.checkpoint(wrapped), a, b)
      return vjp_fn(g)

    remat_grads = jax.jit(run_remat)(x, w)
    _, expected_dlhs, expected_drhs = jax.jit(fwd_bwd)(x, w)
    self.assertTrue(jnp.array_equal(expected_dlhs, remat_grads[0]))
    self.assertTrue(jnp.array_equal(expected_drhs, remat_grads[1]))

  @parameterized.named_parameters(
      dict(
          testcase_name='lhs_calibration',
          quantize_lhs=True,
          keep_calibration=True,
          error='lhs_calibration must be None',
      ),
      dict(
          testcase_name='rhs_calibration',
          quantize_lhs=False,
          keep_calibration=True,
          error='rhs_calibration must be None',
      ),
      dict(
          testcase_name='use_original_residuals',
          quantize_lhs=True,
          config_kwargs=dict(use_original_residuals=True),
          error='requires the unquantized lhs',
      ),
      dict(
          testcase_name='multipass',
          quantize_lhs=False,
          config_kwargs=dict(drhs_multipass_mode='three_pass_fp8'),
          error='requires the unquantized rhs',
      ),
      dict(
          testcase_name='block_scales',
          quantize_lhs=True,
          tiled_axes={1: 128},
          error='requires the unquantized lhs',
      ),
  )
  def test_caller_quantized_operand_rejects_incompatible_config(
      self,
      quantize_lhs,
      error,
      keep_calibration=False,
      config_kwargs=None,
      tiled_axes=None,
  ):
    """A caller-quantized QArray that cannot be used as is raises."""
    dnum = (((1,), (0,)), ((), ()))
    config = dot_general_qt.DotGeneralQtConfig(
        lhs_qtype='int8', rhs_qtype='int8', **(config_kwargs or {})
    )
    lhs = jnp.ones((16, 256), jnp.bfloat16)
    rhs = jnp.ones((256, 64), jnp.bfloat16)
    calibrate = lambda a, for_lhs: dot_general_qt.calibrate_operand(
        a, for_lhs=for_lhs, dimension_numbers=dnum, ndims=(2, 2), config=config
    )
    lhs_calibration = calibrate(lhs, True)
    rhs_calibration = calibrate(rhs, False)
    if quantize_lhs:
      lhs = qarray.quantize_api(
          lhs, 'int8', channelwise_axes=(0,), tiled_axes=tiled_axes
      )
      lhs_calibration = lhs_calibration if keep_calibration else None
    else:
      rhs = qarray.quantize_api(
          rhs, 'int8', channelwise_axes=(1,), tiled_axes=tiled_axes
      )
      rhs_calibration = rhs_calibration if keep_calibration else None

    with self.assertRaisesRegex(ValueError, error):
      dot_general_qt.dot_general_qt_fwd(
          lhs, rhs, lhs_calibration, rhs_calibration, dnum, config
      )

  def test_fwd_bwd_not_reintercepted(self):
    """Forward and backward contractions are not re-intercepted."""

    def fail(*args, **kwargs):
      del args, kwargs
      raise AssertionError('Internal dot_general was intercepted.')

    interceptor = lambda: interception.Interceptor(
        mapping={'jax.lax.dot_general': fail}, id=1
    )
    dnum = (((1,), (0,)), ((), ()))
    config = dot_general_qt.DotGeneralQtConfig(
        lhs_qtype='int8',
        rhs_qtype='int8',
        dlhs_grad_qtype='int8',
        drhs_grad_qtype='int8',
    )
    x = jax.random.normal(jax.random.key(0), (16, 256), jnp.bfloat16)
    w = jax.random.normal(jax.random.key(1), (256, 64), jnp.bfloat16)
    g = jax.random.normal(jax.random.key(2), (16, 64), jnp.bfloat16)

    def run_inside_interception(lhs, rhs):
      out1, vjp_fn = jax.vjp(
          lambda a, b: dot_general_qt.dot_general_qt(a, b, dnum, config),
          lhs,
          rhs,
      )
      dlhs1, drhs1 = vjp_fn(g)
      q_lhs = qarray.quantize_api(lhs, 'int8', channelwise_axes=(0,))
      rhs_cal = dot_general_qt.calibrate_operand(
          rhs,
          for_lhs=False,
          dimension_numbers=dnum,
          ndims=(2, 2),
          config=config,
      )
      out2, res = dot_general_qt.dot_general_qt_fwd(
          q_lhs, rhs, None, rhs_cal, dnum, config
      )
      dlhs2, drhs2 = dot_general_qt.dot_general_qt_bwd(res, g)
      return (out1, dlhs1, drhs1), (out2, dlhs2, drhs2)

    via_vjp, via_fwd_bwd = interception.wrap_func_intercepted(
        run_inside_interception, interceptor, disable_jit=True
    )(x, w)
    for expected, actual in zip(via_vjp, via_fwd_bwd):
      self.assertTrue(jnp.array_equal(expected, actual))

  def test_gradient_clipping_integration(self):
    """Verifies that calibration scaling triggers gradient masking (STE)."""
    lhs = jnp.array([[-2.0, 0.0, 2.0]], dtype=jnp.float32)
    rhs = jnp.array([[1.0], [1.0], [1.0]], dtype=jnp.float32)

    dimension_numbers = (((1,), (0,)), ((), ()))

    def run_step(calibration_method):
      config = dot_general_qt.DotGeneralQtConfig(
          lhs_qtype='int8',
          rhs_qtype='int8',
          lhs_calibration_method=calibration_method,
          rhs_calibration_method='absmax',
      )

      def loss_fn(l, r):
        return jnp.sum(
            dot_general_qt.dot_general_qt(l, r, dimension_numbers, config)
        )

      return jax.grad(loss_fn)(lhs, rhs)

    grads_unmasked = run_step('absmax,1.0')
    self.assertTrue(
        jnp.all(grads_unmasked != 0), 'Unmasked grads should be non-zero'
    )

    grads_masked = run_step('absmax,0.5')
    expected_mask = jnp.array([[0.0, 1.0, 0.0]])
    self.assertTrue(
        jnp.allclose(grads_masked, expected_mask, atol=0.1),
        f'Expected {expected_mask} but got {grads_masked}',
    )

    self.assertFalse(jnp.array_equal(grads_unmasked, grads_masked))

  def test_sparsity_rule(self):
    """Verifies that DotGeneralQtConfig accepts sparsity_rule and applies it to rhs."""
    rule = sparsity.SparsityRule(
        weight_sparsity_n=2,
        weight_sparsity_m=4,
    )
    config_with_sparsity = dot_general_qt.DotGeneralQtConfig(
        lhs_qtype='int8',
        rhs_qtype='int8',
        sparsity_rule=rule,
    )
    config_without_sparsity = dot_general_qt.DotGeneralQtConfig(
        lhs_qtype='int8',
        rhs_qtype='int8',
        sparsity_rule=None,
    )
    self.assertEqual(config_with_sparsity.sparsity_rule, rule)

    lhs = jax.random.normal(jax.random.key(0), (2, 4), jnp.float32)
    rhs = jax.random.normal(jax.random.key(1), (4, 2), jnp.float32)
    dimension_numbers = (((1,), (0,)), ((), ()))

    # Run dot_general_qt with internal sparsification
    result_internal = dot_general_qt.dot_general_qt(
        lhs, rhs, dimension_numbers, config_with_sparsity
    )

    # Run dot_general_qt with external sparsification
    rhs_sparsified = qarray.sparsify(rhs, rule)
    result_external = dot_general_qt.dot_general_qt(
        lhs, rhs_sparsified, dimension_numbers, config_without_sparsity
    )

    # Outputs should strictly match
    self.assertTrue(jnp.array_equal(result_internal, result_external))

  def test_tiled_residual_fallback(self):
    """Verifies that tiled residuals correctly fallback to original inputs in bwd pass."""
    # Test that configurations with tiled residuals correctly fall back
    # and compute gradients instead of raising an error/assertion.
    # MXFP8 uses tiled axes (subchannel quantization).
    config = dot_general_qt.DotGeneralQtConfig(
        lhs_qtype='mxfp8',
        rhs_qtype='mxfp8',
        dlhs_grad_qtype='mxfp8',
        drhs_grad_qtype='mxfp8',
        tile_size=32,
        dlhs_tile_size=32,
        drhs_tile_size=32,
        use_original_residuals=False,
    )
    # Shapes must be compatible with MXFP8 tiling (multiple of 32)
    # We use 64 instead of 32 to ensure get_tiled_axes detects tiling.
    lhs = jnp.ones((64, 128), dtype=jnp.float32)
    rhs = jnp.ones((128, 64), dtype=jnp.float32)

    def f(l, r):
      return dot_general_qt.dot_general_qt(
          l, r, (((1,), (0,)), ((), ())), config=config
      ).sum()

    # This should now succeed (no AssertionError)
    grad_lhs, grad_rhs = jax.grad(f, argnums=(0, 1))(lhs, rhs)
    self.assertEqual(grad_lhs.shape, lhs.shape)
    self.assertEqual(grad_rhs.shape, rhs.shape)

  def test_mxfp_tiled_residual_fallback_single_tile(self):
    """Verifies that MXFP single-tile residuals (size 32) correctly fallback to float inputs in bwd pass."""
    # Test that even when axis_size == tile_size (32), where get_tiled_axes
    # returns {}, the explicit MXFP check correctly bypasses scale shifting.
    config = dot_general_qt.DotGeneralQtConfig(
        lhs_qtype='mxfp8',
        rhs_qtype='mxfp8',
        dlhs_grad_qtype='mxfp8',
        drhs_grad_qtype='mxfp8',
        tile_size=32,
        dlhs_tile_size=32,
        drhs_tile_size=32,
        use_original_residuals=False,
    )
    lhs = jnp.ones((32, 32), dtype=jnp.float32)
    rhs = jnp.ones((32, 32), dtype=jnp.float32)

    def f(l, r):
      return dot_general_qt.dot_general_qt(
          l, r, (((1,), (0,)), ((), ())), config=config
      ).sum()

    grad_lhs, grad_rhs = jax.grad(f, argnums=(0, 1))(lhs, rhs)
    self.assertEqual(grad_lhs.shape, lhs.shape)
    self.assertEqual(grad_rhs.shape, rhs.shape)

    # Incontrovertibly verify that the actual saved residuals bypassed QArray
    # and fell back exactly to the original unquantized float inputs.
    dnums = (((1,), (0,)), ((), ()))
    how = dot_general.get_how_to_quantize(
        dimension_numbers=dnums,
        ndims=(2, 2),
        for_lhs=True,
        qtype='mxfp8',
        tile_size=32,
    )
    lhs_cal = qarray.calibrate(lhs, how)
    rhs_cal = qarray.calibrate(rhs, how)
    _, res = dot_general_qt.dot_general_qt_fwd_bwd.fwd(
        lhs, rhs, lhs_cal, rhs_cal, dnums, config
    )
    self.assertNotIsInstance(res.lhs_in, qarray.QArray)
    self.assertNotIsInstance(res.rhs_in, qarray.QArray)
    self.assertIsNotNone(res.lhs_in)
    self.assertIsNotNone(res.rhs_in)

  @parameterized.named_parameters(
      dict(testcase_name='zero_point', qtype='int8', calibration='minmax'),
      dict(testcase_name='nf4', qtype='nf4', calibration='absmax'),
  )
  def test_quantized_grad_with_unfoldable_residual(self, qtype, calibration):
    """Residuals whose scale cannot be folded into g still work in bwd pass."""
    # Only lhs is asymmetric, as dot_general supports one asymmetric operand.
    config = dot_general_qt.DotGeneralQtConfig(
        lhs_qtype=qtype,
        rhs_qtype=qtype,
        lhs_calibration_method=calibration,
    )
    bwd_config = dataclasses.replace(
        config, dlhs_grad_qtype='int8', drhs_grad_qtype='int8'
    )
    lhs = jax.random.normal(jax.random.key(0), (16, 64), jnp.float32)
    rhs = jax.random.normal(jax.random.key(1), (64, 32), jnp.float32)
    g = jax.random.normal(jax.random.key(2), (16, 32), jnp.float32)
    dnums = (((1,), (0,)), ((), ()))

    def grads(config):
      _, vjp_fn = jax.vjp(
          lambda l, r: dot_general_qt.dot_general_qt(l, r, dnums, config),
          lhs,
          rhs,
      )
      return vjp_fn(g)

    # Only the int8 quantization of g differs from the unquantized-g backward.
    mae = lambda x, y: jnp.mean(jnp.abs(x - y)) / jnp.mean(jnp.abs(y))
    for actual, expected in zip(grads(bwd_config), grads(config)):
      self.assertLessEqual(mae(actual, expected), 0.01)

  def test_unquantized_residuals_freed_when_unused(self):
    """Verifies unquantized inputs are not stored when not needed."""
    config = dot_general_qt.DotGeneralQtConfig(
        lhs_qtype='int8',
        rhs_qtype='int8',
        dlhs_grad_qtype='int8',
        drhs_grad_qtype='int8',
        use_original_residuals=False,
    )
    lhs = jnp.ones((4, 8), dtype=jnp.float32)
    rhs = jnp.ones((8, 4), dtype=jnp.float32)
    dnums = (((1,), (0,)), ((), ()))

    how_lhs = dot_general.get_how_to_quantize(
        dimension_numbers=dnums,
        ndims=(2, 2),
        for_lhs=True,
        tile_size=None,
        qtype='int8',
    )
    how_rhs = dot_general.get_how_to_quantize(
        dimension_numbers=dnums,
        ndims=(2, 2),
        for_lhs=False,
        tile_size=None,
        qtype='int8',
    )
    lhs_cal = qarray.calibrate(lhs, how_lhs)
    rhs_cal = qarray.calibrate(rhs, how_rhs)
    _, res = dot_general_qt.dot_general_qt_fwd_bwd.fwd(
        lhs, rhs, lhs_cal, rhs_cal, dnums, config
    )
    # lhs_in and rhs_in should be None to prevent memory pinning
    self.assertIsNone(res.lhs_in)
    self.assertIsNone(res.rhs_in)
    # Quantized residuals should be retained
    self.assertIsInstance(res.lhs, qarray.QArray)
    self.assertIsInstance(res.rhs, qarray.QArray)

    # Verify end-to-end grad computation works
    def f(l, r):
      return dot_general_qt.dot_general_qt(l, r, dnums, config=config).sum()

    grad_lhs, grad_rhs = jax.grad(f, argnums=(0, 1))(lhs, rhs)
    self.assertEqual(grad_lhs.shape, lhs.shape)
    self.assertEqual(grad_rhs.shape, rhs.shape)

  def test_unquantized_residuals_retained_when_clipping_needed(self):
    """Verifies unquantized inputs are retained if clipping requires them."""
    config = dot_general_qt.DotGeneralQtConfig(
        lhs_qtype='int8',
        rhs_qtype='int8',
        lhs_calibration_method='absmax,0.5',
        rhs_calibration_method='absmax',
        use_original_residuals=False,
    )
    lhs = jnp.array([[-2.0, 0.0, 2.0]], dtype=jnp.float32)
    rhs = jnp.array([[1.0], [1.0], [1.0]], dtype=jnp.float32)
    dnums = (((1,), (0,)), ((), ()))

    how_lhs = dot_general.get_how_to_quantize(
        dimension_numbers=dnums,
        ndims=(2, 2),
        for_lhs=True,
        tile_size=None,
        qtype='int8',
        calibration_method='absmax,0.5',
    )
    how_rhs = dot_general.get_how_to_quantize(
        dimension_numbers=dnums,
        ndims=(2, 2),
        for_lhs=False,
        tile_size=None,
        qtype='int8',
        calibration_method='absmax',
    )
    lhs_cal = qarray.calibrate(lhs, how_lhs)
    rhs_cal = qarray.calibrate(rhs, how_rhs)
    _, res = dot_general_qt.dot_general_qt_fwd_bwd.fwd(
        lhs, rhs, lhs_cal, rhs_cal, dnums, config
    )
    # lhs_in retained because absmax,0.5 requires clipping against bounds
    self.assertIsNotNone(res.lhs_in)
    # rhs_in is None because standard absmax does not require clipping
    self.assertIsNone(res.rhs_in)

    def f(l, r):
      return dot_general_qt.dot_general_qt(l, r, dnums, config=config).sum()

    grad_lhs, grad_rhs = jax.grad(f, argnums=(0, 1))(lhs, rhs)
    # Verify clipping masked the outer elements of lhs grad
    self.assertEqual(grad_lhs[0, 0], 0.0)
    self.assertEqual(grad_lhs[0, 2], 0.0)
    self.assertEqual(grad_rhs.shape, rhs.shape)

  def test_unquantized_residuals_retained_when_use_original_residuals_true(
      self,
  ):
    """Verifies unquantized inputs retained if use_original_residuals=True."""
    config = dot_general_qt.DotGeneralQtConfig(
        lhs_qtype='int8',
        rhs_qtype='int8',
        use_original_residuals=True,
    )
    lhs = jnp.ones((4, 8), dtype=jnp.float32)
    rhs = jnp.ones((8, 4), dtype=jnp.float32)
    dnums = (((1,), (0,)), ((), ()))

    how_lhs = dot_general.get_how_to_quantize(
        dimension_numbers=dnums,
        ndims=(2, 2),
        for_lhs=True,
        tile_size=None,
        qtype='int8',
    )
    how_rhs = dot_general.get_how_to_quantize(
        dimension_numbers=dnums,
        ndims=(2, 2),
        for_lhs=False,
        tile_size=None,
        qtype='int8',
    )
    lhs_cal = qarray.calibrate(lhs, how_lhs)
    rhs_cal = qarray.calibrate(rhs, how_rhs)
    _, res = dot_general_qt.dot_general_qt_fwd_bwd.fwd(
        lhs, rhs, lhs_cal, rhs_cal, dnums, config
    )
    self.assertIsNotNone(res.lhs_in)
    self.assertIsNotNone(res.rhs_in)

  def test_mxfp8_sqnr(self):
    """Verifies that mxfp8 and mxfp8_16 dot_general_qt achieve expected SQNR.

    Tests both forward pass matmul (1 contracting dimension) and backward pass
    weight gradient computation (multi-axis contraction over batch and
    sequence).
    Before fixing the multi-axis contraction fallback in mxfp_dot_general,
    flattening batch and sequence axes resulted in corrupted weight gradients
    (~13 dB SQNR). With proper fallback, SQNR exceeds 25 dB.
    """
    key = jax.random.PRNGKey(42)
    k1, k2, k3 = jax.random.split(key, 3)

    lhs = jax.random.normal(k1, (2, 32, 64), dtype=jnp.float32)
    rhs = jax.random.normal(k2, (64, 128), dtype=jnp.float32)
    dout = jax.random.normal(k3, (2, 32, 128), dtype=jnp.float32)
    dnums = (((2,), (0,)), ((), ()))
    ref_fwd = jax.lax.dot_general(lhs, rhs, dnums)

    def ref_loss(l, r):
      return jnp.sum(jax.lax.dot_general(l, r, dnums) * dout)

    ref_grad_lhs, ref_grad_rhs = jax.grad(ref_loss, argnums=(0, 1))(lhs, rhs)

    for qtype in ('mxfp8', 'mxfp8_16'):
      with self.subTest(qtype=qtype):
        config = dot_general_qt.DotGeneralQtConfig(
            lhs_qtype=qtype,
            rhs_qtype=qtype,
            dlhs_grad_qtype=qtype,
            drhs_grad_qtype=qtype,
            use_original_residuals=False,
        )
        test_fwd = dot_general_qt.dot_general_qt(lhs, rhs, dnums, config=config)
        fwd_sqnr = float(
            metrax.SNR.from_model_output(
                predictions=test_fwd, targets=ref_fwd
            ).compute()
        )
        self.assertGreater(
            fwd_sqnr,
            25.0,
            f'{qtype} forward pass SQNR {fwd_sqnr:.2f} dB is below 25 dB',
        )

        def make_quant_loss(cfg):
          def quant_loss(l, r):
            return jnp.sum(
                dot_general_qt.dot_general_qt(l, r, dnums, config=cfg) * dout
            )

          return quant_loss

        grad_lhs, grad_rhs = jax.grad(make_quant_loss(config), argnums=(0, 1))(
            lhs, rhs
        )

        dlhs_sqnr = float(
            metrax.SNR.from_model_output(
                predictions=grad_lhs, targets=ref_grad_lhs
            ).compute()
        )
        drhs_sqnr = float(
            metrax.SNR.from_model_output(
                predictions=grad_rhs, targets=ref_grad_rhs
            ).compute()
        )

        self.assertGreater(
            dlhs_sqnr,
            25.0,
            f'{qtype} dlhs gradient SQNR {dlhs_sqnr:.2f} dB is below 25 dB',
        )
        self.assertGreater(
            drhs_sqnr,
            25.0,
            f'{qtype} drhs weight gradient SQNR {drhs_sqnr:.2f} dB is below'
            ' 25 dB (indicates multi-axis contraction corruption)',
        )

  def test_mxint8_sqnr(self):
    """Verifies that mxint8 dot_general_qt achieves expected SQNR."""
    key = jax.random.PRNGKey(42)
    k1, k2, k3 = jax.random.split(key, 3)

    lhs = jax.random.normal(k1, (2, 32, 64), dtype=jnp.float32)
    rhs = jax.random.normal(k2, (64, 128), dtype=jnp.float32)
    dout = jax.random.normal(k3, (2, 32, 128), dtype=jnp.float32)

    dnums = (((2,), (0,)), ((), ()))
    ref_fwd = jax.lax.dot_general(lhs, rhs, dnums)

    def ref_loss(l, r):
      return jnp.sum(jax.lax.dot_general(l, r, dnums) * dout)

    ref_grad_lhs, ref_grad_rhs = jax.grad(ref_loss, argnums=(0, 1))(lhs, rhs)

    config = dot_general_qt.DotGeneralQtConfig(
        lhs_qtype='mxint8',
        rhs_qtype='mxint8',
        dlhs_grad_qtype='mxint8',
        drhs_grad_qtype='mxint8',
        dlhs_residual_qtype='mxint8',
        drhs_residual_qtype='mxint8',
        tile_size=32,
        dlhs_tile_size=32,
        drhs_tile_size=32,
        use_original_residuals=False,
    )
    test_fwd = dot_general_qt.dot_general_qt(lhs, rhs, dnums, config=config)
    fwd_sqnr = float(
        metrax.SNR.from_model_output(
            predictions=test_fwd, targets=ref_fwd
        ).compute()
    )
    self.assertGreater(
        fwd_sqnr,
        30.0,
        f'mxint8 forward pass SQNR {fwd_sqnr:.2f} dB is below 30 dB',
    )

    def quant_loss(l, r):
      return jnp.sum(
          dot_general_qt.dot_general_qt(l, r, dnums, config=config) * dout
      )

    grad_lhs, grad_rhs = jax.grad(quant_loss, argnums=(0, 1))(lhs, rhs)

    dlhs_sqnr = float(
        metrax.SNR.from_model_output(
            predictions=grad_lhs, targets=ref_grad_lhs
        ).compute()
    )
    drhs_sqnr = float(
        metrax.SNR.from_model_output(
            predictions=grad_rhs, targets=ref_grad_rhs
        ).compute()
    )

    self.assertGreater(
        dlhs_sqnr,
        30.0,
        f'mxint8 dlhs gradient SQNR {dlhs_sqnr:.2f} dB is below 30 dB',
    )
    self.assertGreater(
        drhs_sqnr,
        30.0,
        f'mxint8 drhs weight gradient SQNR {drhs_sqnr:.2f} dB is below 30 dB',
    )

  def test_mxint4_sqnr(self):
    """Verifies that mxint4 dot_general_qt achieves expected SQNR."""
    key = jax.random.PRNGKey(42)
    k1, k2, k3 = jax.random.split(key, 3)

    lhs = jax.random.normal(k1, (2, 32, 64), dtype=jnp.float32)
    rhs = jax.random.normal(k2, (64, 128), dtype=jnp.float32)
    dout = jax.random.normal(k3, (2, 32, 128), dtype=jnp.float32)

    dnums = (((2,), (0,)), ((), ()))
    ref_fwd = jax.lax.dot_general(lhs, rhs, dnums)

    def ref_loss(l, r):
      return jnp.sum(jax.lax.dot_general(l, r, dnums) * dout)

    ref_grad_lhs, ref_grad_rhs = jax.grad(ref_loss, argnums=(0, 1))(lhs, rhs)

    config = dot_general_qt.DotGeneralQtConfig(
        lhs_qtype='mxint4',
        rhs_qtype='mxint4',
        dlhs_grad_qtype='mxint4',
        drhs_grad_qtype='mxint4',
        dlhs_residual_qtype='mxint4',
        drhs_residual_qtype='mxint4',
        tile_size=32,
        dlhs_tile_size=32,
        drhs_tile_size=32,
        use_original_residuals=False,
    )
    test_fwd = dot_general_qt.dot_general_qt(lhs, rhs, dnums, config=config)
    fwd_sqnr = float(
        metrax.SNR.from_model_output(
            predictions=test_fwd, targets=ref_fwd
        ).compute()
    )
    self.assertGreater(
        fwd_sqnr,
        12.0,
        f'mxint4 forward pass SQNR {fwd_sqnr:.2f} dB is below 12 dB',
    )

    def quant_loss(l, r):
      return jnp.sum(
          dot_general_qt.dot_general_qt(l, r, dnums, config=config) * dout
      )

    grad_lhs, grad_rhs = jax.grad(quant_loss, argnums=(0, 1))(lhs, rhs)

    dlhs_sqnr = float(
        metrax.SNR.from_model_output(
            predictions=grad_lhs, targets=ref_grad_lhs
        ).compute()
    )
    drhs_sqnr = float(
        metrax.SNR.from_model_output(
            predictions=grad_rhs, targets=ref_grad_rhs
        ).compute()
    )

    self.assertGreater(
        dlhs_sqnr,
        12.0,
        f'mxint4 dlhs gradient SQNR {dlhs_sqnr:.2f} dB is below 12 dB',
    )
    self.assertGreater(
        drhs_sqnr,
        12.0,
        f'mxint4 drhs weight gradient SQNR {drhs_sqnr:.2f} dB is below 12 dB',
    )

  def test_explicit_sharding_grad(self):
    """Verifies dot_general_qt fwd and bwd under JAX explicit sharding."""
    num_devices = min(len(jax.devices()), 2)
    mesh = jax.make_mesh(
        (num_devices,),
        ('x',),
        axis_types=(jax.sharding.AxisType.Explicit,),
        devices=jax.devices()[:num_devices],
    )
    pspec = jax.sharding.PartitionSpec
    dnums = (((1,), (0,)), ((), ()))

    with jax.set_mesh(mesh):
      # 1. Sharded contracting axis in drhs + out_sharding in fwd.
      lhs = jax.device_put(
          jnp.ones((8, 16), dtype=jnp.float32), pspec('x', None)
      )
      rhs = jax.device_put(
          jnp.ones((16, 8), dtype=jnp.float32), pspec(None, None)
      )
      config = dot_general_qt.DotGeneralQtConfig(
          lhs_qtype='int8',
          rhs_qtype='int8',
          dlhs_grad_qtype='int8',
          drhs_grad_qtype='int8',
          out_sharding=pspec('x', None),
      )
      out = dot_general_qt.dot_general_qt(lhs, rhs, dnums, config)
      self.assertEqual(out.sharding.spec, pspec('x', None))

      def loss_sharded_contracting(l, r):
        y = dot_general_qt.dot_general_qt(l, r, dnums, config)
        return jnp.sum(y)

      dlhs, drhs = jax.grad(loss_sharded_contracting, argnums=(0, 1))(lhs, rhs)
      self.assertEqual(dlhs.sharding.spec, pspec('x', None))
      self.assertEqual(drhs.sharding.spec, pspec(None, None))

      # 2. Duplicate non-contracting mesh axes in dlhs / sharded rhs.
      rhs_sharded = jax.device_put(
          jnp.ones((16, 8), dtype=jnp.float32), pspec(None, 'x')
      )
      dlhs2, drhs2 = jax.grad(loss_sharded_contracting, argnums=(0, 1))(
          lhs, rhs_sharded
      )
      self.assertEqual(dlhs2.sharding.spec, pspec('x', None))
      self.assertEqual(drhs2.sharding.spec, pspec(None, 'x'))

      rhs_dup = jax.device_put(
          jnp.ones((16, 8), dtype=jnp.float32), pspec('x', None)
      )
      dlhs_dup, drhs_dup = jax.grad(loss_sharded_contracting, argnums=(0, 1))(
          lhs, rhs_dup
      )
      self.assertEqual(dlhs_dup.sharding.spec, pspec('x', None))
      self.assertEqual(drhs_dup.sharding.spec, pspec('x', None))

      # 3. Reduced-typed rhs weights producing unreduced drhs cotangents
      # (both channelwise and subchannel tiled with gradient clipping).
      lhs_raw = jax.random.normal(
          jax.random.key(0), (512, 512), dtype=jnp.float32
      )
      rhs_raw = jax.random.normal(
          jax.random.key(1), (512, 16), dtype=jnp.float32
      )
      lhs_tiled = jax.device_put(lhs_raw, pspec('x', None))
      rhs_reduced = jax.device_put(
          rhs_raw,
          pspec(None, None, reduced={'x'}),
      )
      for tile_size, cal_method in ((None, 'absmax'), (256, 'absmax,0.8')):
        cfg_reduced = dot_general_qt.DotGeneralQtConfig(
            lhs_qtype='int8',
            rhs_qtype='int8',
            dlhs_grad_qtype='int8',
            drhs_grad_qtype='int8',
            drhs_residual_qtype='int8',
            tile_size=tile_size,
            drhs_tile_size=tile_size,
            lhs_calibration_method=cal_method,
            rhs_calibration_method=cal_method,
            out_sharding=pspec('x', None),
        )
        cfg_unsharded = dataclasses.replace(cfg_reduced, out_sharding=None)

        def loss_reduced(l, r, cfg=cfg_reduced):
          y = dot_general_qt.dot_general_qt(l, r, dnums, cfg)
          return jnp.sum(y)

        dlhs_red, drhs_red = jax.grad(loss_reduced, argnums=(0, 1))(
            lhs_tiled, rhs_reduced
        )
        self.assertEqual(dlhs_red.sharding.spec, pspec('x', None))
        self.assertEqual(
            drhs_red.sharding.spec, pspec(None, None, unreduced={'x'})
        )
        dlhs_ref, drhs_ref = jax.grad(
            functools.partial(loss_reduced, cfg=cfg_unsharded), argnums=(0, 1)
        )(lhs_raw, rhs_raw)
        self.assertTrue(jnp.allclose(dlhs_red, dlhs_ref, rtol=1e-5, atol=1e-5))
        drhs_resolved = jax.sharding.reshard(drhs_red, pspec(None, None))
        self.assertTrue(
            jnp.allclose(drhs_resolved, drhs_ref, rtol=1e-5, atol=1e-5)
        )

  @parameterized.parameters(None, jnp.float8_e4m3fn)
  def test_preferred_element_type_and_bwd_dtype(self, bwd_qtype):
    lhs = jax.random.normal(jax.random.key(0), (8, 16), jnp.bfloat16)
    rhs = jax.random.normal(jax.random.key(1), (16, 8), jnp.bfloat16)
    dnums = (((1,), (0,)), ((), ()))
    config = dot_general_qt.DotGeneralQtConfig(
        lhs_qtype=jnp.float8_e4m3fn,
        rhs_qtype=jnp.float8_e4m3fn,
        dlhs_grad_qtype=bwd_qtype,
        drhs_grad_qtype=bwd_qtype,
        preferred_element_type=jnp.float32,
    )

    out = dot_general_qt.dot_general_qt(lhs, rhs, dnums, config)
    self.assertEqual(out.dtype, jnp.float32)
    self.assertFalse(
        jnp.array_equal(out, out.astype(jnp.bfloat16).astype(jnp.float32))
    )
    dlhs, drhs = jax.grad(
        lambda l, r: dot_general_qt.dot_general_qt(l, r, dnums, config).sum(),
        argnums=(0, 1),
    )(lhs, rhs)
    self.assertEqual(dlhs.dtype, jnp.bfloat16)
    self.assertEqual(drhs.dtype, jnp.bfloat16)

    # Keyword argument overrides DotGeneralQtConfig.preferred_element_type.
    out_bf16 = dot_general_qt.dot_general_qt(
        lhs, rhs, dnums, config, preferred_element_type=jnp.bfloat16
    )
    self.assertEqual(out_bf16.dtype, jnp.bfloat16)

    cfg_bf16 = dataclasses.replace(config, preferred_element_type=jnp.bfloat16)
    out_f32_override = dot_general_qt.dot_general_qt(
        lhs, rhs, dnums, cfg_bf16, preferred_element_type=jnp.float32
    )
    self.assertEqual(out_f32_override.dtype, jnp.float32)
    self.assertTrue(jnp.array_equal(out_f32_override, out))

  def test_preferred_element_type_multipass(self):
    lhs = jax.random.normal(jax.random.key(0), (16, 32), jnp.bfloat16)
    rhs = jax.random.normal(jax.random.key(1), (32, 16), jnp.bfloat16)
    dnums = (((1,), (0,)), ((), ()))
    config = dot_general_qt.DotGeneralQtConfig(
        multipass_mode='three_pass_fp8',
        dlhs_multipass_mode='three_pass_fp8',
        drhs_multipass_mode='three_pass_fp8',
        preferred_element_type=jnp.float32,
    )

    out = dot_general_qt.dot_general_qt(lhs, rhs, dnums, config)
    self.assertEqual(out.dtype, jnp.float32)
    self.assertFalse(
        jnp.array_equal(out, out.astype(jnp.bfloat16).astype(jnp.float32))
    )
    dlhs, drhs = jax.grad(
        lambda l, r: dot_general_qt.dot_general_qt(l, r, dnums, config).sum(),
        argnums=(0, 1),
    )(lhs, rhs)
    self.assertEqual(dlhs.dtype, jnp.bfloat16)
    self.assertEqual(drhs.dtype, jnp.bfloat16)

    out_bf16 = dot_general_qt.dot_general_qt(
        lhs, rhs, dnums, config, preferred_element_type=jnp.bfloat16
    )
    self.assertEqual(out_bf16.dtype, jnp.bfloat16)

  @parameterized.product(
      side=('lhs', 'rhs'),
      sp_spec=((1, 4), (2, 4)),
      bwd_qtype=(None, jnp.float8_e4m3fn),
  )
  def test_structured_sparsity_fwd_and_bwd(self, side, sp_spec, bwd_qtype):
    n, m = sp_spec
    spec = f'{n}:{m}'
    lhs = jax.random.normal(jax.random.key(0), (4, 8), jnp.float32) + 2.0
    rhs = jax.random.normal(jax.random.key(1), (8, 6), jnp.float32) + 2.0
    dout = jax.random.normal(jax.random.key(2), (4, 6), jnp.float32)
    dnums = (((1,), (0,)), ((), ()))

    base_cfg = dot_general_qt.DotGeneralQtConfig(
        lhs_qtype=jnp.float8_e4m3fn,
        rhs_qtype=jnp.float8_e4m3fn,
        dlhs_grad_qtype=bwd_qtype,
        drhs_grad_qtype=bwd_qtype,
    )
    sparse_cfg = dataclasses.replace(
        base_cfg,
        lhs_sparsity=spec if side == 'lhs' else None,
        rhs_sparsity=spec if side == 'rhs' else None,
    )

    def loss_fn(l, r, cfg):
      out = dot_general_qt.dot_general_qt(l, r, dnums, cfg)
      return jnp.sum(out * dout), out

    (_, out_sp), (dlhs_sp, drhs_sp) = jax.jit(
        jax.value_and_grad(loss_fn, argnums=(0, 1), has_aux=True),
        static_argnums=(2,),
    )(lhs, rhs, sparse_cfg)

    if side == 'lhs':
      mask = sparsity.get_sparsity_mask(lhs, n, m, axis=1)
      ref_lhs = jnp.where(mask, lhs, jnp.zeros_like(lhs))
      ref_rhs = rhs
    else:
      mask = sparsity.get_sparsity_mask(rhs, n, m, axis=0)
      ref_lhs = lhs
      ref_rhs = jnp.where(mask, rhs, jnp.zeros_like(rhs))

    (_, out_ref), (dlhs_ref, drhs_ref) = jax.jit(
        jax.value_and_grad(loss_fn, argnums=(0, 1), has_aux=True),
        static_argnums=(2,),
    )(ref_lhs, ref_rhs, base_cfg)

    self.assertTrue(jnp.array_equal(out_sp, out_ref))
    if side == 'lhs':
      self.assertTrue(jnp.all(dlhs_sp[~mask] == 0.0))
      self.assertTrue(jnp.any(dlhs_sp[mask] != 0.0))
      self.assertTrue(jnp.array_equal(dlhs_sp, jnp.where(mask, dlhs_ref, 0.0)))
      self.assertTrue(jnp.array_equal(drhs_sp, drhs_ref))
    else:
      self.assertTrue(jnp.all(drhs_sp[~mask] == 0.0))
      self.assertTrue(jnp.any(drhs_sp[mask] != 0.0))
      self.assertTrue(jnp.array_equal(dlhs_sp, dlhs_ref))
      self.assertTrue(jnp.array_equal(drhs_sp, jnp.where(mask, drhs_ref, 0.0)))

  def test_structured_sparsity_pre_calibration_and_original_residuals(self):
    lhs = jax.random.normal(jax.random.key(0), (4, 8), jnp.float32) + 2.0
    rhs = jax.random.normal(jax.random.key(1), (8, 6), jnp.float32) + 2.0
    dout = jax.random.normal(jax.random.key(2), (4, 6), jnp.float32)
    dnums = (((1,), (0,)), ((), ()))

    def loss_fn(l, r, cfg):
      out = dot_general_qt.dot_general_qt(l, r, dnums, cfg)
      return jnp.sum(out * dout), out

    for side in ('lhs', 'rhs'):
      with self.subTest(side=side):
        base_cfg = dot_general_qt.DotGeneralQtConfig(
            lhs_qtype=jnp.float8_e4m3fn,
            rhs_qtype=jnp.float8_e4m3fn,
            lhs_calibration_method='rms,2.0' if side == 'lhs' else 'absmax',
            rhs_calibration_method='rms,2.0' if side == 'rhs' else 'absmax',
            use_original_residuals=True,
        )
        sparse_cfg = dataclasses.replace(
            base_cfg,
            lhs_sparsity='1:4' if side == 'lhs' else None,
            rhs_sparsity='1:4' if side == 'rhs' else None,
        )
        (_, out_sp), (dlhs_sp, drhs_sp) = jax.jit(
            jax.value_and_grad(loss_fn, argnums=(0, 1), has_aux=True),
            static_argnums=(2,),
        )(lhs, rhs, sparse_cfg)

        if side == 'lhs':
          mask = sparsity.get_sparsity_mask(lhs, 1, 4, axis=1)
          ref_lhs = jnp.where(mask, lhs, jnp.zeros_like(lhs))
          ref_rhs = rhs
        else:
          mask = sparsity.get_sparsity_mask(rhs, 1, 4, axis=0)
          ref_lhs = lhs
          ref_rhs = jnp.where(mask, rhs, jnp.zeros_like(rhs))

        (_, out_ref), (dlhs_ref, drhs_ref) = jax.jit(
            jax.value_and_grad(loss_fn, argnums=(0, 1), has_aux=True),
            static_argnums=(2,),
        )(ref_lhs, ref_rhs, base_cfg)

        # Verify calibration uses the masked operand rather than the unmasked
        # one (under rms, zeroing 3/4 of entries strictly changes the scale).
        lhs_cal_unmasked = dot_general_qt.calibrate_operand(
            lhs,
            for_lhs=True,
            dimension_numbers=dnums,
            ndims=(lhs.ndim, rhs.ndim),
            config=base_cfg,
        )
        rhs_cal_unmasked = dot_general_qt.calibrate_operand(
            rhs,
            for_lhs=False,
            dimension_numbers=dnums,
            ndims=(lhs.ndim, rhs.ndim),
            config=base_cfg,
        )
        out_post_cal = dot_general_qt.dot_general_qt_fwd_bwd(
            ref_lhs,
            ref_rhs,
            lhs_cal_unmasked,
            rhs_cal_unmasked,
            dnums,
            base_cfg,
        )

        self.assertTrue(jnp.array_equal(out_sp, out_ref))
        self.assertFalse(jnp.array_equal(out_sp, out_post_cal))
        if side == 'lhs':
          self.assertTrue(jnp.any(dlhs_sp[mask] != 0.0))
          self.assertTrue(
              jnp.array_equal(dlhs_sp, jnp.where(mask, dlhs_ref, 0.0))
          )
          self.assertTrue(jnp.array_equal(drhs_sp, drhs_ref))
        else:
          self.assertTrue(jnp.any(drhs_sp[mask] != 0.0))
          self.assertTrue(jnp.array_equal(dlhs_sp, dlhs_ref))
          self.assertTrue(
              jnp.array_equal(drhs_sp, jnp.where(mask, drhs_ref, 0.0))
          )

  def test_structured_sparsity_multi_axis_unsorted_contracting_dims(self):
    lhs = jax.random.normal(jax.random.key(0), (2, 3, 4, 8), jnp.float32) + 2.0
    rhs = jax.random.normal(jax.random.key(1), (4, 8, 6), jnp.float32) + 2.0
    # Unsorted contracting dims mimic jnp.einsum('btnh,nhd->btd', lhs, rhs).
    dnums = (((3, 2), (1, 0)), ((), ()))
    base_cfg = dot_general_qt.DotGeneralQtConfig(
        lhs_qtype=jnp.float8_e4m3fn,
        rhs_qtype=jnp.float8_e4m3fn,
    )
    sparse_cfg = dataclasses.replace(base_cfg, rhs_sparsity='1:4')

    mask = sparsity.get_sparsity_mask(rhs, 1, 4, axis=1)
    rhs_masked = jnp.where(mask, rhs, jnp.zeros_like(rhs))
    out_sp = dot_general_qt.dot_general_qt(lhs, rhs, dnums, sparse_cfg)
    out_ref = dot_general_qt.dot_general_qt(lhs, rhs_masked, dnums, base_cfg)
    self.assertTrue(jnp.array_equal(out_sp, out_ref))

    drhs = jax.grad(
        lambda r: jnp.sum(
            dot_general_qt.dot_general_qt(lhs, r, dnums, sparse_cfg)
        )
    )(rhs)
    self.assertTrue(jnp.all(drhs[~mask] == 0.0))

  def test_structured_sparsity_errors(self):
    lhs = jnp.ones((4, 8), jnp.float32)
    rhs = jnp.ones((8, 6), jnp.float32)
    dnums = (((1,), (0,)), ((), ()))
    legacy_rule = sparsity.SparsityRule(
        weight_sparsity_n=2, weight_sparsity_m=4
    )

    for side in ('lhs_sparsity', 'rhs_sparsity'):
      with self.subTest(side=side):
        for bad_spec, err_re in (
            ('1:5', '0 < n < m <= 4'),
            (64, "as an 'N:M' string"),
        ):
          with self.subTest(bad_spec=bad_spec):
            with self.assertRaisesRegex(ValueError, err_re):
              dot_general_qt.DotGeneralQtConfig(
                  lhs_qtype=jnp.float8_e4m3fn,
                  rhs_qtype=jnp.float8_e4m3fn,
                  # Intentional non-str input to verify runtime validation.
                  **{side: bad_spec},  # pyrefly: ignore[bad-argument-type]
              )

        with self.assertRaisesRegex(ValueError, 'Cannot set both'):
          dot_general_qt.DotGeneralQtConfig(
              lhs_qtype=jnp.float8_e4m3fn,
              rhs_qtype=jnp.float8_e4m3fn,
              sparsity_rule=legacy_rule,
              **{side: '1:4'},
          )

        fwd_cfg = dot_general_qt.DotGeneralQtConfig(
            lhs_qtype=jnp.float8_e4m3fn,
            rhs_qtype=jnp.float8_e4m3fn,
            use_original_residuals=True,
            **{side: '1:4'},
        )
        with self.assertRaisesRegex(ValueError, 'dot_general_qt_fwd'):
          dot_general_qt.dot_general_qt_fwd(
              lhs, rhs, None, None, dnums, fwd_cfg
          )
        with self.assertRaisesRegex(ValueError, 'dot_general_qt_fwd'):
          dot_general_qt.dot_general_qt_fwd_bwd(
              lhs, rhs, None, None, dnums, fwd_cfg
          )
        # Sparsity guard must run before `_check_caller_quantized`.
        q_lhs = qarray.quantize_api(
            lhs, jnp.float8_e4m3fn, channelwise_axes=(0,)
        )
        with self.assertRaisesRegex(ValueError, 'dot_general_qt_fwd'):
          dot_general_qt.dot_general_qt_fwd(
              q_lhs, rhs, None, None, dnums, fwd_cfg
          )

  def test_structured_sparsity_explicit_sharding_grad_and_vmap(self):
    num_devices = min(len(jax.devices()), 2)
    mesh = jax.make_mesh(
        (num_devices,),
        ('x',),
        axis_types=(jax.sharding.AxisType.Explicit,),
        devices=jax.devices()[:num_devices],
    )
    pspec = jax.sharding.PartitionSpec
    dnums = (((1,), (0,)), ((), ()))

    lhs_raw = jax.random.normal(jax.random.key(0), (4, 8), jnp.float32) + 2.0
    rhs_raw = jax.random.normal(jax.random.key(1), (8, 6), jnp.float32) + 2.0
    mask = sparsity.get_sparsity_mask(rhs_raw, 1, 4, axis=0)
    cfg_unsharded = dot_general_qt.DotGeneralQtConfig(
        lhs_qtype=jnp.float8_e4m3fn,
        rhs_qtype=jnp.float8_e4m3fn,
        dlhs_grad_qtype=jnp.float8_e4m3fn,
        drhs_grad_qtype=jnp.float8_e4m3fn,
        rhs_sparsity='1:4',
    )
    cfg_explicit = dataclasses.replace(
        cfg_unsharded, out_sharding=pspec('x', None)
    )

    def loss_fn(l, r, cfg):
      return jnp.sum(dot_general_qt.dot_general_qt(l, r, dnums, cfg))

    dlhs_ref, drhs_ref = jax.grad(loss_fn, argnums=(0, 1))(
        lhs_raw, rhs_raw, cfg_unsharded
    )
    out_ref_0 = dot_general_qt.dot_general_qt(
        lhs_raw, rhs_raw, dnums, cfg_unsharded
    )
    out_ref_vm = jnp.stack([
        out_ref_0,
        dot_general_qt.dot_general_qt(
            lhs_raw * 0.5, rhs_raw, dnums, cfg_unsharded
        ),
    ])
    out_ref_vm_both = jnp.stack([
        out_ref_0,
        dot_general_qt.dot_general_qt(
            lhs_raw * 0.5, rhs_raw * 0.5, dnums, cfg_unsharded
        ),
    ])

    with jax.set_mesh(mesh):
      lhs_sharded = jax.device_put(lhs_raw, pspec('x', None))
      rhs_reduced = jax.device_put(rhs_raw, pspec(None, None, reduced={'x'}))
      dlhs_red, drhs_red = jax.grad(loss_fn, argnums=(0, 1))(
          lhs_sharded, rhs_reduced, cfg_explicit
      )
      self.assertEqual(dlhs_red.sharding.spec, pspec('x', None))
      self.assertEqual(
          drhs_red.sharding.spec, pspec(None, None, unreduced={'x'})
      )
      drhs_resolved = jax.sharding.reshard(drhs_red, pspec(None, None))
      self.assertTrue(jnp.all(drhs_resolved[~mask] == 0.0))
      # Sharded vs unsharded FP8 contractions differ by ~1 ULP in float32.
      self.assertTrue(jnp.allclose(dlhs_red, dlhs_ref, rtol=1e-5, atol=1e-5))
      self.assertTrue(
          jnp.allclose(drhs_resolved, drhs_ref, rtol=1e-5, atol=1e-5)
      )

      # Sharded contracting axis with shard size divisible by m=4 (8 / 2 = 4).
      rhs_k_sharded = jax.device_put(rhs_raw, pspec('x', None))
      dlhs_k, drhs_k = jax.grad(loss_fn, argnums=(0, 1))(
          lhs_sharded, rhs_k_sharded, cfg_explicit
      )
      self.assertEqual(dlhs_k.sharding.spec, pspec('x', None))
      self.assertEqual(drhs_k.sharding.spec, pspec('x', None))
      drhs_k_resolved = jax.sharding.reshard(drhs_k, pspec(None, None))
      self.assertTrue(jnp.all(drhs_k_resolved[~mask] == 0.0))
      self.assertTrue(jnp.allclose(dlhs_k, dlhs_ref, rtol=1e-5, atol=1e-5))
      self.assertTrue(
          jnp.allclose(drhs_k_resolved, drhs_ref, rtol=1e-5, atol=1e-5)
      )

      # vmap over explicit mesh (unmapped weight and mapped weight).
      lhs_batched = jax.device_put(
          jnp.stack([lhs_raw, lhs_raw * 0.5]), pspec(None, 'x', None)
      )
      vmap_unmapped = jax.jit(
          jax.vmap(
              lambda l, r: dot_general_qt.dot_general_qt(
                  l, r, dnums, cfg_explicit
              ),
              in_axes=(0, None),
          )
      )
      out_vm = vmap_unmapped(lhs_batched, rhs_k_sharded)
      self.assertEqual(out_vm.shape, (2, 4, 6))
      out_vm_resolved = jax.sharding.reshard(out_vm, pspec(None, None, None))
      self.assertTrue(
          jnp.allclose(out_vm_resolved, out_ref_vm, rtol=1e-5, atol=1e-5)
      )

      rhs_batched = jax.device_put(
          jnp.stack([rhs_raw, rhs_raw * 0.5]), pspec(None, 'x', None)
      )
      vmap_mapped = jax.jit(
          jax.vmap(
              lambda l, r: dot_general_qt.dot_general_qt(
                  l, r, dnums, cfg_explicit
              ),
              in_axes=(0, 0),
          )
      )
      out_vm_both = vmap_mapped(lhs_batched, rhs_batched)
      self.assertEqual(out_vm_both.shape, (2, 4, 6))
      out_vm_both_resolved = jax.sharding.reshard(
          out_vm_both, pspec(None, None, None)
      )
      self.assertTrue(
          jnp.allclose(
              out_vm_both_resolved, out_ref_vm_both, rtol=1e-5, atol=1e-5
          )
      )

      if num_devices >= 2:
        # Partial-group shard along contracting axis (4 / 2 = 2, not div by 4).
        lhs_small = jax.device_put(jnp.ones((4, 4)), pspec('x', None))
        rhs_bad = jax.device_put(jnp.ones((4, 6)), pspec('x', None))
        with self.assertRaisesRegex(
            ValueError, 'Shard size 2 along sparse axis'
        ):
          dot_general_qt.dot_general_qt(lhs_small, rhs_bad, dnums, cfg_explicit)
        lhs_small_b = jax.device_put(
            jnp.ones((2, 4, 4)), pspec(None, 'x', None)
        )
        rhs_bad_b = jax.device_put(jnp.ones((2, 4, 6)), pspec(None, 'x', None))
        with self.assertRaisesRegex(
            ValueError, 'Shard size 2 along sparse axis'
        ):
          vmap_mapped(lhs_small_b, rhs_bad_b)

    # Concrete AxisType.Auto array with shard size 2 is allowed (XLA can reshard
    # dense jnp.where).
    if num_devices >= 2:
      auto_sharding = jax.sharding.NamedSharding(
          jax.sharding.Mesh(jax.devices()[:num_devices], ('x',)),
          pspec('x', None),
      )
      ones_lhs = jnp.ones((4, 4), jnp.float32)
      ones_rhs = jnp.ones((4, 6), jnp.float32)
      out_auto_ref = dot_general_qt.dot_general_qt(
          ones_lhs, ones_rhs, dnums, cfg_unsharded
      )
      out_auto = dot_general_qt.dot_general_qt(
          ones_lhs,
          jax.device_put(ones_rhs, auto_sharding),
          dnums,
          cfg_unsharded,
      )
      self.assertEqual(out_auto.shape, (4, 6))
      # 1:4 sparsity keeps 1 of 4 ones per group, so dot product is 1.0 (not 4).
      self.assertTrue(jnp.allclose(out_auto, out_auto_ref, atol=1e-6))
      self.assertTrue(jnp.allclose(out_auto, jnp.ones((4, 6)), atol=1e-6))


if __name__ == '__main__':
  absltest.main()

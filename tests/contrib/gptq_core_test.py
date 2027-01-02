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
"""Tests for GPTQ algorithm."""

import functools
from absl import logging
from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
from qwix._src.core import qarray
from qwix.contrib import gptq_core


def rel_rmse(x: jax.Array, y: jax.Array) -> jax.Array:
  return jnp.sqrt(jnp.mean((x - y) ** 2)) / jnp.sqrt(jnp.mean(y**2))


class GptqCoreTest(parameterized.TestCase):

  @parameterized.named_parameters(
      dict(
          testcase_name="g128b128",
          groupsize=128,
          blocksize=128,
      ),
      dict(
          testcase_name="g256b128",
          groupsize=256,
          blocksize=128,
      ),
      dict(
          testcase_name="g128b256",
          groupsize=128,
          blocksize=256,
      ),
  )
  def test_quantize_weight(self, groupsize, blocksize):
    w = jax.nn.initializers.lecun_normal()(
        jax.random.key(0), (256, 512), jnp.float32
    )
    x = jax.random.t(jax.random.key(1), 5, (512, 1024), jnp.float32)
    how = qarray.HowToQuantize(
        qtype=jnp.int8,
        channelwise_axes=[0],
        tiled_axes={1: groupsize},
    )
    w_rtn = qarray.quantize(w, how)
    h = gptq_core.compute_hessian(x)
    w_gptq, losses = jax.jit(
        functools.partial(
            gptq_core.quantize_weight, how=how, blocksize=blocksize
        )
    )(w, h)
    self.assertEqual(
        jax.tree.map(lambda x: (x.shape, x.dtype), w_gptq),
        jax.tree.map(lambda x: (x.shape, x.dtype), w_rtn),
    )
    self.assertEqual(losses.shape, w_rtn.shape)

    # dequant loss.
    w_rtn = qarray.dequantize(w_rtn)
    w_gptq = qarray.dequantize(w_gptq)
    mse_rtn = rel_rmse(w_rtn, w)
    mse_gptq = rel_rmse(w_gptq, w)
    logging.info("dequant loss rtn: %s vs. gptq: %s", mse_rtn, mse_gptq)
    self.assertLess(mse_rtn, mse_gptq)

    # matmul loss.
    mse_rtn = rel_rmse(w_rtn @ x, w @ x)
    mse_gptq = rel_rmse(w_gptq @ x, w @ x)
    logging.info("matmul loss rtn: %s vs. gptq: %s", mse_rtn, mse_gptq)
    self.assertGreater(mse_rtn, mse_gptq)

  def test_quantize_weight_defaults_to_per_channel(self):
    """Test GPTQ produces valid QArray when columns isn't divisible by rows."""
    # Shape where columns (453) is not divisible by rows (256), ensures
    # the group size defaults to the number of columns (453) and all columns
    # are quantized in a single group; per-channel quantization.
    w = jax.nn.initializers.lecun_normal()(
        jax.random.key(0), (256, 453), jnp.float32
    )
    x = jax.random.t(jax.random.key(1), 5, (453, 512), jnp.float32)

    # No subchannel quantization specified (no tiled_axes)
    how = qarray.HowToQuantize(
        qtype=jnp.int8,
        channelwise_axes=[0],
    )

    h = gptq_core.compute_hessian(x)
    w_gptq, _ = gptq_core.quantize_weight(w, h, how)

    # Verify the QArray is valid:
    # - qvalue.shape should match original weight shape
    # - scale.shape should be (rows, 1) for per-channel quantization
    self.assertEqual(w_gptq.qvalue.shape, (256, 453))
    self.assertEqual(w_gptq.scale.shape, (256, 1))

  @parameterized.named_parameters(
      dict(
          testcase_name="channelwise_minmax_int4_jit",
          qtype=jnp.int4,
          channelwise_axes=[0],
          tiled_axes={1: 16},
          calibration_method="minmax",
          use_jit=True,
      ),
      dict(
          testcase_name="channelwise_minmax_int8_eager",
          qtype=jnp.int8,
          channelwise_axes=[0],
          tiled_axes={1: 16},
          calibration_method="minmax",
          use_jit=False,
      ),
      dict(
          testcase_name="per_tensor_minmax_int8_jit",
          qtype=jnp.int8,
          channelwise_axes=[],
          tiled_axes={1: 16},
          calibration_method="minmax",
          use_jit=True,
      ),
      dict(
          testcase_name="per_tensor_zero_zp_int4_eager",
          qtype=jnp.int4,
          channelwise_axes=[],
          tiled_axes={},
          calibration_method="fixed,-8,7",
          use_jit=False,
      ),
      dict(
          testcase_name="per_tensor_zero_zp_int4_jit",
          qtype=jnp.int4,
          channelwise_axes=[],
          tiled_axes={},
          calibration_method="fixed,-8,7",
          use_jit=True,
      ),
  )
  def test_quantize_weight_asymmetric(
      self, qtype, channelwise_axes, tiled_axes, calibration_method, use_jit
  ):
    w = jax.random.uniform(
        jax.random.key(0), (16, 64), minval=0.5, maxval=2.5, dtype=jnp.float32
    )
    x = jax.random.t(jax.random.key(1), 5, (64, 256), jnp.float32)
    h = gptq_core.compute_hessian(x)
    how = qarray.HowToQuantize(
        qtype=qtype,
        channelwise_axes=channelwise_axes,
        tiled_axes=tiled_axes,
        calibration_method=calibration_method,
    )
    fn = functools.partial(gptq_core.quantize_weight, how=how, blocksize=32)
    if use_jit:
      fn = jax.jit(fn)
    w_gptq, losses = fn(w, h)
    w_rtn = qarray.quantize(w, how)

    self.assertIsNotNone(w_gptq.zero_point)
    if calibration_method == "fixed,-8,7":
      self.assertTrue(jnp.all(w_gptq.zero_point == 0))
    self.assertEqual(
        jax.tree.map(lambda a: (a.shape, a.dtype), w_gptq),
        jax.tree.map(lambda a: (a.shape, a.dtype), w_rtn),
    )
    self.assertEqual(losses.shape, w.shape)
    self.assertLess(
        rel_rmse(qarray.dequantize(w_gptq) @ x, w @ x),
        rel_rmse(qarray.dequantize(w_rtn) @ x, w @ x),
    )

  @parameterized.named_parameters(
      dict(
          testcase_name="divisible_sym_int4",
          groupsize=16,
          blocksize=64,
          calibration_method="absmax",
      ),
      dict(
          testcase_name="straddling_sym_int4",
          groupsize=16,
          blocksize=24,
          calibration_method="absmax",
      ),
      dict(
          testcase_name="straddling_asym_int4",
          groupsize=16,
          blocksize=24,
          calibration_method="minmax",
      ),
  )
  def test_quantize_weight_groupsize_blocksize_invariance(
      self, groupsize, blocksize, calibration_method
  ):
    rows, cols = 16, 64
    base = jax.random.normal(jax.random.key(42), (1, 256))
    noise = 0.05 * jax.random.normal(jax.random.key(43), (cols, 256))
    x = jnp.repeat(base, cols, axis=0) + noise
    h = gptq_core.compute_hessian(x)
    w = jax.random.normal(jax.random.key(44), (rows, cols), dtype=jnp.float32)
    how = qarray.HowToQuantize(
        qtype=jnp.int4,
        channelwise_axes=[0],
        tiled_axes={1: groupsize},
        calibration_method=calibration_method,
    )

    q_ref, _ = jax.jit(
        functools.partial(
            gptq_core.quantize_weight, how=how, blocksize=groupsize
        )
    )(w, h)
    q_bs, _ = jax.jit(
        functools.partial(
            gptq_core.quantize_weight, how=how, blocksize=blocksize
        )
    )(w, h)

    self.assertTrue(jnp.allclose(q_bs.scale, q_ref.scale, atol=1e-5, rtol=1e-5))
    if q_ref.zero_point is not None:
      self.assertIsNotNone(q_bs.zero_point)
      self.assertTrue(jnp.array_equal(q_bs.zero_point, q_ref.zero_point))
    self.assertLess(
        rel_rmse(qarray.dequantize(q_bs) @ x, qarray.dequantize(q_ref) @ x),
        1e-4,
    )


if __name__ == "__main__":
  absltest.main()

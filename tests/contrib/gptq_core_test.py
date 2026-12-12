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

  @parameterized.named_parameters(
      dict(testcase_name="int4", qtype=jnp.int4),
      dict(testcase_name="int8", qtype=jnp.int8),
  )
  def test_quantize_weight_bfloat16(self, qtype):
    """GPTQ accepts bfloat16 weights and returns a scale in the weight dtype."""
    w = jax.nn.initializers.lecun_normal()(
        jax.random.key(0), (64, 128), jnp.float32
    )
    w_bf16 = w.astype(jnp.bfloat16)
    x = jax.random.t(jax.random.key(1), 5, (128, 256), jnp.float32)
    h = gptq_core.compute_hessian(x)
    how = qarray.HowToQuantize(
        qtype=qtype, channelwise_axes=[0], tiled_axes={1: 32}
    )

    q_bf16, _ = gptq_core.quantize_weight(w_bf16, h, how)
    q_f32, _ = gptq_core.quantize_weight(w, h, how)
    q_rtn = qarray.quantize(w_bf16, how)

    self.assertEqual(q_bf16.scale.dtype, jnp.bfloat16)
    self.assertEqual(q_bf16.qvalue.shape, (64, 128))

    def loss(q):
      w_q = qarray.dequantize(q).astype(jnp.float32)
      return float(jnp.sum((w @ x - w_q @ x) ** 2))

    loss_bf16, loss_f32, loss_rtn = loss(q_bf16), loss(q_f32), loss(q_rtn)
    logging.info("bf16=%f f32=%f rtn=%f", loss_bf16, loss_f32, loss_rtn)
    # GPTQ on bfloat16 weights beats round-to-nearest on the same weights. For
    # int8 this needs the error compensation to use the bfloat16-rounded scale.
    self.assertLess(loss_bf16, 0.8 * loss_rtn)
    if qtype == jnp.int4:
      # For int4 the bfloat16 path stays close to the float32 path (for int8,
      # bfloat16 dequantization error dominates both).
      self.assertLess(abs(loss_bf16 - loss_f32), 0.05 * loss_f32)

  def test_quantize_weight_scale_dtype(self):
    """scale_dtype sets the returned scale dtype; tiny scales stay nonzero."""
    w = 1e-7 * jax.random.normal(jax.random.key(0), (16, 64), jnp.float32)
    x = jax.random.normal(jax.random.key(1), (64, 128), jnp.float32)
    h = gptq_core.compute_hessian(x)
    how = qarray.HowToQuantize(
        qtype=jnp.int8, channelwise_axes=[0], tiled_axes={1: 32}
    )
    q, _ = gptq_core.quantize_weight(w, h, how, scale_dtype=jnp.float16)
    self.assertEqual(q.scale.dtype, jnp.float16)
    self.assertTrue(bool(jnp.all(q.scale != 0)))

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


if __name__ == "__main__":
  absltest.main()

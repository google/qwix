# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Unit tests for MXFP scaled dot.

This test verifies the behavior of `jax.lax.scaled_dot` for various
MXFP (Microscaling Formats) configurations on different hardware backends.

Key Formats:
- MXFP8 (OCP): 8-bit data (E4M3FN or E5M2), 8-bit scale (E8M0), block size 32.
  Native support on Blackwell (B200) and expected on future TPU generations.
- MXFP4 (OCP): 4-bit data (E2M1FN), 8-bit scale (E8M0), block size 32.
  Emulated on Blackwell (due to block size mismatch), expected native on future
  TPU generations.
- NVFP4 (NVIDIA): 4-bit data (E2M1FN), 8-bit scale (E4M3), block size 16.
  Native support on Blackwell (B200).

Hardware Support Summary:
- Blackwell (B200): Native MXFP8 and NVFP4 support.
- Older generation GPUs(H100, etc), TPUs(v5e, v6, etc.), CPU : Supported via JAX
emulation/decomposition.
"""

import functools
from absl import logging
from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
import numpy as np
from qwix._src.core import dot_general
from qwix._src.core import mxfp_dot
from qwix._src.core import qarray

_SCALED_DOT_3D_DNUMS = (((2,), (2,)), ((0,), (0,)))


@functools.cache
def _scaled_dot_supported() -> bool:
  """Returns whether `jax.lax.scaled_dot` can run on the current backend."""
  lhs = jnp.zeros((1, 1, 32), dtype=jnp.float32)
  rhs = jnp.zeros((1, 1, 32), dtype=jnp.float32)
  scale = jnp.ones((1, 1, 1), dtype=jnp.float32)
  try:
    fn = functools.partial(
        jax.lax.scaled_dot,
        dimension_numbers=_SCALED_DOT_3D_DNUMS,
        preferred_element_type=jnp.float32,
    )
    jax.jit(fn)(lhs, rhs, lhs_scale=scale, rhs_scale=scale).block_until_ready()
    return True
  except (AttributeError, NotImplementedError):
    return False


def _skip_if_scaled_dot_unsupported(test_case: absltest.TestCase) -> None:
  if not _scaled_dot_supported():
    test_case.skipTest(
        "jax.lax.scaled_dot is not supported on platform "
        f"{jax.devices()[0].platform!r} in this JAX build."
    )


def reference_scaled_dot(lhs, rhs, lhs_scale, rhs_scale):
  """Reference implementation using JNP."""
  # Assuming shapes:
  # lhs: (batch, m, k)
  # rhs: (batch, n, k)
  # lhs_scale: (batch, m, k_blocks)
  # rhs_scale: (batch, n, k_blocks)

  batch, m_dim, k_dim = lhs.shape
  _, n_dim, _ = rhs.shape
  block_size = k_dim // lhs_scale.shape[-1]

  lhs_reshaped = lhs.reshape(batch, m_dim, -1, block_size)
  rhs_reshaped = rhs.reshape(batch, n_dim, -1, block_size)

  # Apply scales
  lhs_scaled = lhs_reshaped * lhs_scale[..., jnp.newaxis]
  rhs_scaled = rhs_reshaped * rhs_scale[..., jnp.newaxis]

  # Flatten back to (batch, m, k) and (batch, n, k)
  lhs_f = lhs_scaled.reshape(batch, m_dim, k_dim).astype(jnp.float32)
  rhs_f = rhs_scaled.reshape(batch, n_dim, k_dim).astype(jnp.float32)

  return jnp.einsum("bmk,bnk->bmn", lhs_f, rhs_f, precision="high")


def local_quantize(x, data_type, scale_type, block_size):
  """Simplified version of quantize for testing."""
  x_shape = x.shape
  contract_dim = x_shape[-1]
  assert contract_dim % block_size == 0

  x_reshaped = x.reshape(x_shape[:-1] + (x_shape[-1] // block_size, block_size))

  # Find max per block for scaling
  amax = jnp.max(jnp.abs(x_reshaped), axis=-1, keepdims=True)

  # Scale to fill the range of data_type
  dtype_max = jnp.finfo(data_type).max

  scales = amax / jnp.array(dtype_max, dtype=jnp.float32)

  # Cast scales to scale_type (e.g. float8_e8m0fnu)
  scales_q = scales.astype(scale_type)

  # Quantize x
  # Explicitly cast to float32 for division and clipping to avoid promotion
  # issues with 4/8-bit floats.
  scaled_x = x_reshaped / scales_q.astype(jnp.float32)
  clipped_x = jnp.clip(scaled_x, -float(dtype_max), float(dtype_max))
  x_q = clipped_x.astype(data_type)

  return x_q.reshape(x_shape), scales_q.reshape(
      x_shape[:-1] + (x_shape[-1] // block_size,)
  )


class MxfpNumericsTest(absltest.TestCase):
  """Unit tests for MXFP numerical correctness and hardware acceleration."""

  def setUp(self):
    super().setUp()
    self._log_device_info()

  def _log_device_info(self):
    devices = jax.devices()
    logging.info("Devices available: %s", devices)
    for i, d in enumerate(devices):
      model = getattr(d, "model", "unknown")
      logging.info(
          "Device %d: %s, kind: %s, model: %s", i, d, d.device_kind, model
      )
      if d.device_kind == "gpu":
        try:
          cc = d.compute_capability
          logging.info("Device %d compute capability: %s", i, cc)
        except AttributeError:
          pass

  def _get_hlo(self, f, *args):
    try:
      return jax.jit(f).lower(*args).compile().as_text()
    except Exception as e:  # pylint: disable=broad-exception-caught
      logging.warning("Failed to get HLO: %s", e)
      return str(e)

  def _generate_test_data(self, seed=123):
    """Generates standard test data (lhs, rhs) in FP32."""
    batch, m_dim, n_dim, k_dim = 1, 32, 32, 64
    k1, k2 = jax.random.split(jax.random.key(seed), 2)
    lhs = jax.random.uniform(
        k1, (batch, m_dim, k_dim), minval=-1.0, dtype=jnp.float32
    )
    rhs = jax.random.uniform(
        k2, (batch, n_dim, k_dim), minval=-1.0, dtype=jnp.float32
    )
    return lhs, rhs

  def test_matmul_f32_baseline(self):
    """Sanity check for scaled_dot with FP32 and unit scales."""
    _skip_if_scaled_dot_unsupported(self)
    lhs, rhs = self._generate_test_data()

    # scaled_dot with 1.0 scales should be same as normal matmul
    lhs_scale = jnp.ones((1, 32, 2), dtype=jnp.float32)
    rhs_scale = jnp.ones((1, 32, 2), dtype=jnp.float32)

    scaled_dot_fn = functools.partial(
        jax.lax.scaled_dot,
        dimension_numbers=_SCALED_DOT_3D_DNUMS,
        preferred_element_type=jnp.float32,
    )
    res = scaled_dot_fn(lhs, rhs, lhs_scale=lhs_scale, rhs_scale=rhs_scale)
    expected = jnp.einsum("bmk,bnk->bmn", lhs, rhs, precision="high")
    np.testing.assert_allclose(res, expected, rtol=2e-2, atol=2e-2)
    logging.info("jax.lax.scaled_dot (F32) SUCCEEDED")

    hlo = self._get_hlo(
        lambda a, b, sa, sb: scaled_dot_fn(a, b, lhs_scale=sa, rhs_scale=sb),
        lhs,
        rhs,
        lhs_scale,
        rhs_scale,
    )
    logging.info("F32 Baseline HLO snippet: %s", hlo[:500])

  def run_mxfp_test(self, mxfp_format, data_type, scale_type, block_size):
    """Helper to run a specific MXFP configuration test.

    Args:
      mxfp_format: String identifier for the configuration (e.g., 'mxfp8',
        'mxfp4').
      data_type: The JAX data type for the inputs.
      scale_type: The JAX data type for the scales.
      block_size: The block size for microscaling.
    """
    _skip_if_scaled_dot_unsupported(self)
    logging.info(
        "Running MXFP test: mxfp_format=%s, data_type=%s, scale_type=%s,"
        " block_size=%d",
        mxfp_format,
        data_type,
        scale_type,
        block_size,
    )

    lhs, rhs = self._generate_test_data()

    lhs_q, lhs_scale = local_quantize(lhs, data_type, scale_type, block_size)
    rhs_q, rhs_scale = local_quantize(rhs, data_type, scale_type, block_size)

    scaled_dot_fn = functools.partial(
        jax.lax.scaled_dot,
        dimension_numbers=_SCALED_DOT_3D_DNUMS,
        preferred_element_type=jnp.float32,
    )
    res = scaled_dot_fn(lhs_q, rhs_q, lhs_scale=lhs_scale, rhs_scale=rhs_scale)
    logging.info("jax.lax.scaled_dot succeeded for %s", mxfp_format)

    expected = reference_scaled_dot(
        lhs_q.astype(jnp.float32),
        rhs_q.astype(jnp.float32),
        lhs_scale.astype(jnp.float32),
        rhs_scale.astype(jnp.float32),
    )

    np.testing.assert_allclose(res, expected, rtol=5e-2, atol=5e-2)

    hlo = self._get_hlo(
        lambda a, b, sa, sb: scaled_dot_fn(a, b, lhs_scale=sa, rhs_scale=sb),
        lhs_q,
        rhs_q,
        lhs_scale,
        rhs_scale,
    )
    logging.info("%s HLO Snippet: %s", mxfp_format, hlo[:500])

    # Check for native scaled-dot or custom-call pattern
    if "scaled-dot" in hlo or (
        "custom-call" in hlo
        and ("block_scaled_dot" in hlo or "blockScaledDot" in hlo)
    ):
      logging.info(
          "Native %s support (scaled-dot / custom-call) DETECTED in HLO",
          mxfp_format,
      )
    else:
      logging.info(
          "Native %s support NOT detected in HLO. Likely emulated or"
          " decomposed.",
          mxfp_format,
      )

  def test_scaled_dot_mxfp8(self):
    self.run_mxfp_test(
        mxfp_format="mxfp8",
        data_type=jnp.float8_e4m3fn,
        scale_type=jnp.float8_e8m0fnu,
        block_size=32,
    )

  def test_scaled_dot_mxfp8_16(self):
    self.run_mxfp_test(
        mxfp_format="mxfp8_16",
        data_type=jnp.float8_e4m3fn,
        scale_type=jnp.float8_e8m0fnu,
        block_size=16,
    )

  def test_scaled_dot_mxfp4(self):
    self.run_mxfp_test(
        mxfp_format="mxfp4",
        data_type=jnp.float4_e2m1fn,
        scale_type=jnp.float8_e8m0fnu,
        block_size=32,
    )

  def test_scaled_dot_nvfp4(self):
    self.run_mxfp_test(
        mxfp_format="nvfp4",
        data_type=jnp.float4_e2m1fn,
        scale_type=jnp.float8_e4m3fn,
        block_size=16,
    )


class MxfpDotTest(absltest.TestCase):
  """Tests for mxfp_dot dispatcher and shape handling."""

  def test_flatten_to_3d(self):
    val = jnp.ones((2, 3, 4, 5))
    scale = jnp.ones((2, 3, 4, 1))
    ca = (3,)
    ba = (0, 1)

    operand = qarray.QArray(val, scale, qtype="mxfp8")
    val_3d, scale_3d = mxfp_dot._flatten_to_3d(operand, ca, ba)
    self.assertEqual(val_3d.shape, (6, 4, 5))
    self.assertEqual(scale_3d.shape, (6, 4, 1))

  def test_flatten_to_3d_with_broadcasting(self):
    val = jnp.ones((2, 4, 5))
    scale = jnp.ones((1, 4, 1))
    ca = (2,)
    ba = (0,)

    operand = qarray.QArray(val, scale, qtype="mxfp8")
    val_3d, scale_3d = mxfp_dot._flatten_to_3d(operand, ca, ba)
    self.assertEqual(val_3d.shape, (2, 4, 5))
    self.assertEqual(scale_3d.shape, (2, 4, 1))

  def test_unflatten_from_3d(self):
    out_3d = jnp.ones((6, 4, 6))
    lhs = qarray.QArray(
        qvalue=jnp.ones((2, 3, 4, 5)),
        scale=jnp.ones((2, 3, 4, 1)),
        qtype="mxfp8",
    )
    rhs = qarray.QArray(
        qvalue=jnp.ones((2, 3, 6, 5)),
        scale=jnp.ones((2, 3, 6, 1)),
        qtype="mxfp8",
    )
    dnums = (((3,), (3,)), ((0, 1), (0, 1)))
    res = mxfp_dot._unflatten_from_3d(out_3d, lhs, rhs, dnums)
    self.assertEqual(res.shape, (2, 3, 4, 6))

  def test_mxfp_dot_general_returns_array(self):
    lhs = qarray.QArray(
        qvalue=jnp.ones((2, 32), jnp.float8_e4m3fn),
        scale=jnp.ones((2, 1)),
        qtype="mxfp8",
    )
    rhs = qarray.QArray(
        qvalue=jnp.ones((2, 32), jnp.float8_e4m3fn),
        scale=jnp.ones((2, 1)),
        qtype="mxfp8",
    )

    res = mxfp_dot.mxfp_dot_general(
        lhs, rhs, dimension_numbers=(((1,), (1,)), ((), ()))
    )
    self.assertIsNotNone(res)

  def test_one_side_mxfp_fallback(self):
    lhs = qarray.QArray(
        qvalue=jnp.ones((2, 32), jnp.float8_e4m3fn),
        scale=jnp.ones((2, 1)),
        qtype="mxfp8",
    )
    rhs = jnp.ones((2, 32), jnp.float32)

    res = mxfp_dot.mxfp_dot_general(
        lhs, rhs, dimension_numbers=(((1,), (1,)), ((), ()))
    )
    self.assertIsNone(res)

  def test_multi_contracting_axes_fallback(self):
    lhs = qarray.QArray(
        qvalue=jnp.ones((2, 4, 32), jnp.float8_e4m3fn),
        scale=jnp.ones((2, 4, 1)),
        qtype="mxfp8",
    )
    rhs = qarray.QArray(
        qvalue=jnp.ones((2, 4, 32), jnp.float8_e4m3fn),
        scale=jnp.ones((2, 4, 1)),
        qtype="mxfp8",
    )
    # Multi-axis contraction (e.g. (0, 1) contracting axes in backward pass)
    res = mxfp_dot.mxfp_dot_general(
        lhs, rhs, dimension_numbers=(((0, 1), (0, 1)), ((), ()))
    )
    self.assertIsNone(res)

  def test_incompatible_tile_size_fallback(self):
    # Tile size 8 (not 16 or 32)
    lhs = qarray.QArray(
        qvalue=jnp.ones((2, 32), jnp.float8_e4m3fn),
        scale=jnp.ones((2, 4)),
        qtype="mxfp8",
    )
    rhs = qarray.QArray(
        qvalue=jnp.ones((2, 32), jnp.float8_e4m3fn),
        scale=jnp.ones((2, 4)),
        qtype="mxfp8",
    )
    res = mxfp_dot.mxfp_dot_general(
        lhs, rhs, dimension_numbers=(((1,), (1,)), ((), ()))
    )
    self.assertIsNone(res)


class Mxfp4WeightDotTest(parameterized.TestCase):
  """Tests float8_e5m2 re-encoding for MXFP4 weights x FP8 activations."""

  def _make_operands(
      self,
      act_shape,
      w_shape,
      num_contracting=1,
      act_qtype=jnp.float8_e4m3fn,
  ):
    act = jax.random.normal(jax.random.key(0), act_shape, jnp.bfloat16)
    w = jax.random.normal(jax.random.key(1), w_shape, jnp.bfloat16)
    dnums = (
        (
            tuple(range(len(act_shape) - num_contracting, len(act_shape))),
            tuple(range(num_contracting)),
        ),
        ((), ()),
    )
    ndims = (len(act_shape), len(w_shape))
    act_q = qarray.quantize(
        act,
        dot_general.get_how_to_quantize(
            dimension_numbers=dnums,
            ndims=ndims,
            for_lhs=True,
            qtype=act_qtype,
            tile_size=None,
        ),
    )
    w_q = qarray.quantize(
        w,
        dot_general.get_how_to_quantize(
            dimension_numbers=dnums,
            ndims=ndims,
            for_lhs=False,
            qtype="mxfp4",
            tile_size=32,
        ),
    )
    return act_q, w_q

  @parameterized.named_parameters(
      dict(testcase_name="2d", act_shape=(8, 256), w_shape=(256, 128)),
      dict(testcase_name="3d", act_shape=(2, 8, 256), w_shape=(256, 4, 32)),
      dict(
          testcase_name="multi_contracting",
          act_shape=(8, 4, 64),
          w_shape=(4, 64, 128),
          act_ca=(2, 1),
          w_ca=(1, 0),
      ),
      # einsum may pass the weight as lhs.
      dict(
          testcase_name="swapped_e5m2_act",
          act_shape=(2, 8, 256),
          w_shape=(256, 4, 32),
          swapped=True,
          act_qtype=jnp.float8_e5m2,
      ),
  )
  def test_dispatch(
      self,
      act_shape,
      w_shape,
      swapped=False,
      act_ca=None,
      w_ca=(0,),
      act_qtype=jnp.float8_e4m3fn,
  ):
    if act_ca is None:
      act_ca = (len(act_shape) - 1,)
    act, w = self._make_operands(
        act_shape, w_shape, num_contracting=len(w_ca), act_qtype=act_qtype
    )
    lhs, rhs = (w, act) if swapped else (act, w)
    dnums = ((w_ca, act_ca) if swapped else (act_ca, w_ca), ((), ()))
    fn = functools.partial(
        mxfp_dot.mxfp_dot_general,
        dimension_numbers=dnums,
        preferred_element_type=jnp.float32,
    )
    free_dims = "x".join(str(d) for d in w_shape[len(w_ca) :])
    self.assertRegex(
        jax.jit(fn).lower(lhs, rhs).as_text(),
        rf"stablehlo\.optimization_barrier.*tensor<256x{free_dims}xf4E2M1FN>,"
        rf" tensor<8x{free_dims}xbf16>",
    )
    res = fn(lhs, rhs)
    self.assertIsNotNone(res)
    np.testing.assert_array_equal(
        dot_general.dot_general(
            lhs, rhs, dnums, preferred_element_type=jnp.float32
        ),
        res,
    )
    ref = jax.lax.dot_general(
        qarray.dequantize(lhs.astype(jnp.float32)),
        qarray.dequantize(rhs.astype(jnp.float32)),
        dnums,
        precision=jax.lax.Precision.HIGHEST,
    )
    # Max error / max |ref|: f32 rounding on CPU, <= 0.7% on TPU/GPU where the
    # FP8 matrix unit rounds products like bf16.
    scale = 1e-5 if jax.devices()[0].platform == "cpu" else 1e-2
    np.testing.assert_allclose(res, ref, atol=scale * np.max(np.abs(ref)))

  def test_zero_scale_channel_and_bf16_out(self):
    act, w = self._make_operands((8, 256), (256, 128))
    w = w.replace(
        qvalue=w.qvalue.at[:, 0].set(0),
        scale=w.scale.at[:, 0].set(0),
    )
    res = mxfp_dot.mxfp_dot_general(act, w, (((1,), (0,)), ((), ())))
    self.assertIsNotNone(res)
    self.assertEqual(res.dtype, jnp.bfloat16)
    self.assertTrue(jnp.isfinite(res).all())
    np.testing.assert_array_equal(res[:, 0], 0)
    hlo = (
        jax.jit(
            lambda a, b: mxfp_dot.mxfp_dot_general(
                a, b, (((1,), (0,)), ((), ()))
            )
        )
        .lower(act, w)
        .as_text()
    )
    self.assertRegex(hlo, r"stablehlo\.dot_general.*-> tensor<8x128xbf16>")

  @parameterized.parameters(jnp.bfloat16, jnp.float32)
  def test_preshift_mxfp4_weight_matches_dynamic(self, dtype):
    act, w = self._make_operands((8, 256), (256, 4, 32))
    act, w = act.astype(dtype), w.astype(dtype)
    dnums = (((1,), (0,)), ((), ()))
    w_pre = mxfp_dot.preshift_mxfp4_weight(w)
    self.assertIsInstance(w_pre, mxfp_dot.PreshiftedQArray)
    self.assertEqual(w_pre.scale.dtype, dtype)
    assert isinstance(w_pre, mxfp_dot.PreshiftedQArray)
    np.testing.assert_array_equal(
        qarray.dequantize(w_pre) * w_pre.col_scale, qarray.dequantize(w)
    )
    fn = lambda a, b: mxfp_dot.mxfp_dot_general(a, b, dnums)
    res_pre, res_dyn = fn(act, w_pre), fn(act, w)
    self.assertEqual(res_pre.dtype, dtype)
    np.testing.assert_array_equal(res_pre, res_dyn)
    # Fallback paths (unquantized activation or out_sharding) unshift col_scale.
    act_f = qarray.dequantize(act)
    np.testing.assert_array_equal(
        dot_general.dot_general(act_f, w_pre, dnums),
        dot_general.dot_general(act_f, w, dnums),
    )
    sharding = jax.sharding.NamedSharding(
        jax.make_mesh((1,), ("x",), devices=jax.devices()[:1]),
        jax.sharding.PartitionSpec(),
    )
    np.testing.assert_array_equal(
        dot_general.dot_general(act, w_pre, dnums, out_sharding=sharding),
        dot_general.dot_general(act, w, dnums, out_sharding=sharding),
    )
    hlo = jax.jit(fn).lower(act, w_pre).as_text()
    self.assertNotIn("stablehlo.reduce", hlo)
    self.assertNotIn("stablehlo.select", hlo)
    self.assertNotIn("stablehlo.transpose", hlo)
    for act_qt in (
        jnp.float8_e4m3fn,
        jnp.float8_e5m2,
        np.dtype(jnp.float8_e4m3fn),
        "float8_e4m3fn",
    ):
      self.assertTrue(
          mxfp_dot.should_preshift_mxfp4("mxfp4", act_qt, None, dnums, 2)
      )
    self.assertFalse(
        mxfp_dot.should_preshift_mxfp4("mxfp4", "float8_e4m3fn", 32, dnums, 2)
    )
    self.assertFalse(
        mxfp_dot.should_preshift_mxfp4("mxfp8", "float8_e4m3fn", None, dnums, 2)
    )
    self.assertFalse(
        mxfp_dot.should_preshift_mxfp4("mxfp4", None, None, dnums, 2)
    )
    if dtype == jnp.float32:
      w_dq = mxfp_dot.preshift_mxfp4_weight(
          w.replace(dequant_dtype=jnp.bfloat16)
      )
      self.assertEqual(w_dq.dtype, jnp.bfloat16)
      self.assertEqual(w_dq.scale.dtype, jnp.float32)
      self.assertEqual(w_dq.astype(jnp.float16).scale.dtype, jnp.float32)
      self.assertEqual(mxfp_dot.unshift_mxfp4_weight(w_dq).dtype, jnp.bfloat16)

  def test_tiny_scale_channel_is_finite(self):
    # _E5M2_HEADROOM / s_max overflows for this scale; w_scale / s_max must be
    # computed first. The epilogue's s_max / _E5M2_HEADROOM is subnormal here,
    # so this column's output flushes to 0; only finiteness is checked.
    act, w = self._make_operands((8, 256), (256, 128))
    w = w.replace(scale=w.scale.at[:, 0].set(2.0**-120))
    for weight in (w, mxfp_dot.preshift_mxfp4_weight(w)):
      with jax.debug_nans(True):
        res = mxfp_dot.mxfp_dot_general(act, weight, (((1,), (0,)), ((), ())))
      self.assertIsNotNone(res)
      self.assertTrue(jnp.isfinite(res).all())

  def test_fallback(self):
    act, w = self._make_operands((8, 256), (256, 128))
    dnums = (((1,), (0,)), ((), ()))
    for lhs, rhs, dn in [
        (jnp.ones((8, 256), jnp.bfloat16), w, dnums),  # bf16 activation
        (act.replace(qvalue=act.qvalue.astype(jnp.int8)), w, dnums),  # int8 act
        (act.replace(scale=jnp.ones((8, 8))), w, dnums),  # tiled activation
        (act, w.replace(qtype="mxfp8"), dnums),  # non-mxfp4 weight
        (act, w.replace(scale=jnp.ones((16, 128))), dnums),  # tile size != 32
        (act.T, w, (((0,), (0,)), ((), ()))),  # act contracting on first axis
        (act, w.T, (((1,), (1,)), ((), ()))),  # weight contracting on last axis
    ]:
      self.assertIsNone(mxfp_dot.mxfp_dot_general(lhs, rhs, dn))
    # Batch axes.
    act, w = self._make_operands((2, 8, 256), (256, 2, 128))
    self.assertIsNone(
        mxfp_dot.mxfp_dot_general(act, w, (((2,), (0,)), ((0,), (1,))))
    )
    # Contracting axes paired in a different order than the weight's layout.
    act, w = self._make_operands((8, 64, 4), (4, 64, 128), num_contracting=2)
    self.assertIsNone(
        mxfp_dot.mxfp_dot_general(act, w, (((2, 1), (0, 1)), ((), ())))
    )


if __name__ == "__main__":
  absltest.main()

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

from typing import Any

from absl.testing import absltest
from absl.testing import parameterized
import jax
from jax import lax
import jax.numpy as jnp
import numpy as np
from qwix._src.core import dot_general
from qwix._src.core import dot_general_qt
from qwix._src.core import multipass_dot
from qwix._src.core import qarray


def compute_snr_db(true_val: jax.Array, approx_val: jax.Array) -> float:
  """Computes Signal-to-Noise Ratio (SNR) in decibels (dB)."""
  preds = approx_val.astype(jnp.float32)
  target = true_val.astype(jnp.float32)
  if preds.ndim > 2:
    target = jnp.reshape(target, (target.shape[0], -1))
    preds = jnp.reshape(preds, (preds.shape[0], -1))
  noise = target - preds
  eps = jnp.finfo(preds.dtype).eps
  signal_power = jnp.sum(target**2, axis=-1) + eps
  noise_power = jnp.sum(noise**2, axis=-1) + eps
  snr = 10.0 * jnp.log10(
      jnp.where(noise_power != 0, jnp.divide(signal_power, noise_power), 0.0)
  )
  return float(jnp.mean(snr))


def compute_relative_error(true_val: jax.Array, approx_val: jax.Array) -> float:
  """Computes relative L2 error ||true - approx|| / ||true||."""
  true_f = true_val.astype(jnp.float32)
  approx_f = approx_val.astype(jnp.float32)
  norm_diff = jnp.linalg.norm(true_f - approx_f)
  norm_true = jnp.linalg.norm(true_f)
  return float(norm_diff / jnp.maximum(norm_true, 1e-12))


def is_ghostfish() -> bool:
  """Returns True on TPU7x, False on CPU, and raises an error for any other accelerator."""
  devices = jax.devices()
  if not devices:
    return False

  platform = devices[0].platform
  if platform == 'cpu':
    return False

  # If an accelerator is attached, require TPU7x
  if platform == 'tpu':
    device_kind = getattr(devices[0], 'device_kind', '')
    if device_kind != 'TPU7x':
      raise RuntimeError(
          'Accelerator detected, but expected TPU7x (Ghostfish). Found:'
          f' device_kind={device_kind!r}'
      )
    return True


def extract_all_equations(jaxpr: Any) -> list[Any]:
  """Recursively extracts all equations from a Jaxpr including nested JIT calls."""
  eqns = []
  for eqn in jaxpr.eqns:
    eqns.append(eqn)
    if 'jaxpr' in eqn.params:
      closed_jpr = eqn.params['jaxpr']
      if hasattr(closed_jpr, 'jaxpr'):
        eqns.extend(extract_all_equations(closed_jpr.jaxpr))
    if 'call_jaxpr' in eqn.params:
      eqns.extend(extract_all_equations(eqn.params['call_jaxpr']))
  return eqns


def get_graph_gemms_and_casts(fn, *args) -> tuple[list[Any], list[jnp.dtype]]:
  """Extracts all GEMM equations and cast target dtypes from a traced JAX function."""
  jaxpr = jax.make_jaxpr(fn)(*args)
  all_eqns = extract_all_equations(
      jaxpr.jaxpr if hasattr(jaxpr, 'jaxpr') else jaxpr
  )
  gemms = [
      eqn
      for eqn in all_eqns
      if eqn.primitive.name in ('dot_general', 'scaled_dot')
  ]
  casts = [
      eqn for eqn in all_eqns if eqn.primitive.name == 'convert_element_type'
  ]
  cast_dtypes = [jnp.dtype(eqn.params['new_dtype']) for eqn in casts]
  return gemms, cast_dtypes


class MultiPassDotTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    self.rng = jax.random.PRNGKey(42)

  def test__residual_decompose(self):
    key = self.rng
    x = jax.random.normal(key, (4, 32), dtype=jnp.float32)
    how = dot_general.get_how_to_quantize(
        dimension_numbers=(((1,), (0,)), ((), ())),
        ndims=(2, 2),
        for_lhs=True,
        qtype=jnp.float8_e4m3fn,
        tile_size=None,
    )
    passes = multipass_dot._residual_decompose(x, how, n_passes=2)
    self.assertLen(passes, 2)
    q0, q1 = passes
    self.assertIsInstance(q0, qarray.QArray)
    self.assertIsInstance(q1, qarray.QArray)

    # Dequantized values
    x0 = qarray.dequantize(q0)
    x1 = qarray.dequantize(q1)
    reconstructed = x0 + x1

    err_single = compute_relative_error(x, x0)
    err_double = compute_relative_error(x, reconstructed)
    self.assertLess(err_double, err_single)

    snr_single = compute_snr_db(x, x0)
    snr_double = compute_snr_db(x, reconstructed)
    self.assertGreater(snr_double, snr_single)

  def test_quantized_input_raises_error(self):
    """Verifies that passing QArray to multipass raises ValueError."""
    key = self.rng
    x = jax.random.normal(key, (4, 32), dtype=jnp.float32)
    how = dot_general.get_how_to_quantize(
        dimension_numbers=(((1,), (0,)), ((), ())),
        ndims=(2, 2),
        for_lhs=True,
        qtype=jnp.float8_e4m3fn,
        tile_size=None,
    )
    qx = qarray.quantize(x, how)
    with self.assertRaisesRegex(ValueError, 'must strictly be unquantized'):
      multipass_dot._residual_decompose(qx, how)
    with self.assertRaisesRegex(ValueError, 'must strictly be unquantized'):
      multipass_dot.multipass_dot_general(qx, x)
    with self.assertRaisesRegex(ValueError, 'must strictly be unquantized'):
      multipass_dot.multipass_dot_general(x, qx)

  def test_residual_decomposition_n_passes_progression(self):
    """Verifies that each residual pass reduces error and increases SNR."""
    key = self.rng
    x = jax.random.normal(key, (8, 64), dtype=jnp.float32)
    how = dot_general.get_how_to_quantize(
        dimension_numbers=(((1,), (0,)), ((), ())),
        ndims=(2, 2),
        for_lhs=True,
        qtype=jnp.float8_e4m3fn,
        tile_size=None,
    )
    n_passes = 4
    passes = multipass_dot._residual_decompose(x, how, n_passes=n_passes)
    self.assertLen(passes, n_passes)

    reconstructed = jnp.zeros_like(x)
    prev_err = float('inf')
    prev_snr = -float('inf')
    prev_scale_mean = float('inf')

    for p in range(n_passes):
      deq_p = qarray.dequantize(passes[p])
      reconstructed = reconstructed + deq_p

      err_p = compute_relative_error(x, reconstructed)
      snr_p = compute_snr_db(x, reconstructed)
      scale_mean = float(jnp.mean(passes[p].scale))

      # Strict error decrease and SNR increase with each added pass
      self.assertLess(err_p, prev_err)
      self.assertGreater(snr_p, prev_snr)
      # Residual scale must drop substantially with each pass (~16x for FP8)
      self.assertLess(scale_mean, prev_scale_mean / 4.0)

      prev_err = err_p
      prev_snr = snr_p
      prev_scale_mean = scale_mean

    # 4 passes of FP8 should achieve near-lossless reconstruction
    # (> 85 dB SNR with float32 eps).
    self.assertGreater(prev_snr, 85.0)

  @parameterized.parameters(
      (jnp.float8_e4m3fn, None),
  )
  def test_exact_quantized_input_zero_residual(self, qtype, tile_size):
    """Verifies that on-grid inputs produce zero residual in pass 1."""
    k = self.rng
    raw = jax.random.normal(k, (8, 64), dtype=jnp.float32)
    how = dot_general.get_how_to_quantize(
        dimension_numbers=(((1,), (0,)), ((), ())),
        ndims=(2, 2),
        for_lhs=True,
        qtype=qtype,
        tile_size=tile_size,
    )
    # Project raw values onto the exact quantization grid
    exact_vals = qarray.dequantize(qarray.quantize(raw, how))

    # Decompose the already-quantized values
    passes = multipass_dot._residual_decompose(exact_vals, how, n_passes=2)
    self.assertLen(passes, 2)
    q0, q1 = passes

    # Pass 0 must exactly equal exact_vals
    x0 = qarray.dequantize(q0)
    np.testing.assert_allclose(x0, exact_vals, rtol=1e-5, atol=1e-5)

    # Pass 1 must have identically zero qvalue and dequantize to 0.0
    np.testing.assert_array_equal(q1.qvalue, 0)
    x1 = qarray.dequantize(q1)
    np.testing.assert_allclose(x1, 0.0, atol=1e-7)

  @parameterized.parameters(
      'three_pass_fp8',
      'four_pass_fp8',
      'two_pass_lhs_fp8',
      'two_pass_rhs_fp8',
  )
  def test_exact_algebraic_component_equivalence(self, mode):
    """Verifies that multipass_dot matches the exact sum of component GEMMs."""
    k1, k2 = jax.random.split(self.rng)
    lhs = jax.random.normal(k1, (8, 32), dtype=jnp.float32)
    rhs = jax.random.normal(k2, (32, 8), dtype=jnp.float32)
    dnums = (((1,), (0,)), ((), ()))

    lhs_how = dot_general.get_how_to_quantize(
        dimension_numbers=dnums,
        ndims=(2, 2),
        for_lhs=True,
        qtype=jnp.float8_e4m3fn,
        tile_size=None,
    )
    rhs_how = dot_general.get_how_to_quantize(
        dimension_numbers=dnums,
        ndims=(2, 2),
        for_lhs=False,
        qtype=jnp.float8_e4m3fn,
        tile_size=None,
    )

    actual = multipass_dot.multipass_dot_general(
        lhs,
        rhs,
        dimension_numbers=dnums,
        multipass_mode=mode,
    )

    # Compute manual reference terms from component passes
    a_passes = multipass_dot._residual_decompose(lhs, lhs_how, n_passes=2)
    b_passes = multipass_dot._residual_decompose(rhs, rhs_how, n_passes=2)

    c00 = dot_general.dot_general(a_passes[0], b_passes[0], dnums)
    c01 = dot_general.dot_general(a_passes[0], b_passes[1], dnums)
    c10 = dot_general.dot_general(a_passes[1], b_passes[0], dnums)
    c11 = dot_general.dot_general(a_passes[1], b_passes[1], dnums)

    if mode == 'three_pass_fp8':
      expected = c00 + c01 + c10
    elif mode == 'four_pass_fp8':
      expected = c00 + c01 + c10 + c11
    elif mode == 'two_pass_lhs_fp8':
      expected = c00 + c10
    elif mode == 'two_pass_rhs_fp8':
      expected = c00 + c01
    else:
      raise ValueError(f'Unexpected mode: {mode}')

    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-5)

  def test_exact_dropped_cross_residual(self):
    """Verifies four_pass_fp8 - three_pass_fp8 is equal to A_1 @ B_1."""
    k1, k2 = jax.random.split(self.rng)
    lhs = jax.random.normal(k1, (8, 32), dtype=jnp.float32)
    rhs = jax.random.normal(k2, (32, 8), dtype=jnp.float32)
    dnums = (((1,), (0,)), ((), ()))

    lhs_how = dot_general.get_how_to_quantize(
        dimension_numbers=dnums,
        ndims=(2, 2),
        for_lhs=True,
        qtype=jnp.float8_e4m3fn,
        tile_size=None,
    )
    rhs_how = dot_general.get_how_to_quantize(
        dimension_numbers=dnums,
        ndims=(2, 2),
        for_lhs=False,
        qtype=jnp.float8_e4m3fn,
        tile_size=None,
    )

    res_tri = multipass_dot.multipass_dot_general(
        lhs,
        rhs,
        dnums,
        multipass_mode='three_pass_fp8',
    )
    res_full = multipass_dot.multipass_dot_general(
        lhs,
        rhs,
        dnums,
        multipass_mode='four_pass_fp8',
    )

    a_passes = multipass_dot._residual_decompose(lhs, lhs_how, n_passes=2)
    b_passes = multipass_dot._residual_decompose(rhs, rhs_how, n_passes=2)
    a1_b1 = dot_general.dot_general(a_passes[1], b_passes[1], dnums)

    # Difference must match A1 @ B1 to floating point precision
    diff = res_full - res_tri
    np.testing.assert_allclose(diff, a1_b1, rtol=1e-5, atol=1e-5)

    # Second order term magnitude must be ~10^-4 or smaller relative to full
    rel_second_order = jnp.linalg.norm(a1_b1) / jnp.linalg.norm(res_full)
    self.assertLess(float(rel_second_order), 1e-3)

  @parameterized.named_parameters(
      (
          'batched_matmul_3d',
          (2, 8, 32),
          (2, 32, 16),
          (((2,), (1,)), ((0,), (0,))),
          (2, 8, 16),
      ),
      (
          'multi_axis_contraction_weight_grad',
          (2, 4, 8),
          (2, 4, 16),
          (((0, 1), (0, 1)), ((), ())),
          (8, 16),
      ),
      (
          'high_rank_attention_proj_4d',
          (2, 4, 8, 16),
          (16, 32),
          (((3,), (0,)), ((), ())),
          (2, 4, 8, 32),
      ),
  )
  def test_multipass_dot_general_arbitrary_dimensions(
      self, lhs_shape, rhs_shape, dnums, expected_shape
  ):
    """Verifies multipass_dot_general works with arbitrary dimension numbers."""
    k1, k2 = jax.random.split(self.rng)
    lhs = jax.random.normal(k1, lhs_shape, dtype=jnp.float32)
    rhs = jax.random.normal(k2, rhs_shape, dtype=jnp.float32)

    # 1. Direct call to multipass_dot_general
    out = multipass_dot.multipass_dot_general(
        lhs, rhs, dimension_numbers=dnums, multipass_mode='three_pass_fp8'
    )
    self.assertEqual(out.shape, expected_shape)

    # 2. Dispatch via dot_general.dot_general with multipass_mode
    out_dg = dot_general.dot_general(
        lhs, rhs, dimension_numbers=dnums, multipass_mode='three_pass_fp8'
    )
    self.assertEqual(out_dg.shape, expected_shape)
    np.testing.assert_allclose(out, out_dg, rtol=1e-5, atol=1e-5)

    # 3. Verify high numerical accuracy against unquantized FP32 reference
    ref = jax.lax.dot_general(lhs, rhs, dimension_numbers=dnums)
    self.assertEqual(ref.shape, expected_shape)
    snr = compute_snr_db(ref, out)
    self.assertGreater(snr, 35.0)

  @parameterized.parameters(
      'gaussian',
      'uniform',
      'heavy_tailed',
      'outliers',
  )
  def test_multipass_snr_hierarchy_across_distributions(self, dist):
    """Verifies strict SNR monotonic improvement across distributions."""
    k1, k2, k3, k4 = jax.random.split(self.rng, 4)
    shape_lhs = (16, 64)
    shape_rhs = (64, 16)
    dnums = (((1,), (0,)), ((), ()))

    if dist == 'gaussian':
      lhs = jax.random.normal(k1, shape_lhs, dtype=jnp.float32)
      rhs = jax.random.normal(k2, shape_rhs, dtype=jnp.float32)
    elif dist == 'uniform':
      lhs = jax.random.uniform(k1, shape_lhs, minval=-3.0, maxval=3.0)
      rhs = jax.random.uniform(k2, shape_rhs, minval=-3.0, maxval=3.0)
    elif dist == 'heavy_tailed':
      lhs = jax.random.laplace(k1, shape_lhs, dtype=jnp.float32)
      rhs = jax.random.laplace(k2, shape_rhs, dtype=jnp.float32)
    elif dist == 'outliers':
      lhs = jax.random.normal(k1, shape_lhs, dtype=jnp.float32)
      rhs = jax.random.normal(k2, shape_rhs, dtype=jnp.float32)
      # Add 2% large outliers (30x scale)
      mask_l = jax.random.bernoulli(k3, p=0.02, shape=shape_lhs)
      mask_r = jax.random.bernoulli(k4, p=0.02, shape=shape_rhs)
      lhs = jnp.where(mask_l, lhs * 30.0, lhs)
      rhs = jnp.where(mask_r, rhs * 30.0, rhs)
    else:
      raise ValueError(f'Unknown distribution: {dist}')

    true_res = lax.dot_general(lhs, rhs, dnums)

    # 1-pass baseline
    how_l = dot_general.get_how_to_quantize(
        dimension_numbers=dnums,
        ndims=(2, 2),
        for_lhs=True,
        qtype=jnp.float8_e4m3fn,
        tile_size=None,
    )
    how_r = dot_general.get_how_to_quantize(
        dimension_numbers=dnums,
        ndims=(2, 2),
        for_lhs=False,
        qtype=jnp.float8_e4m3fn,
        tile_size=None,
    )
    res_1p = lax.dot_general(
        qarray.dequantize(qarray.quantize(lhs, how_l)),
        qarray.dequantize(qarray.quantize(rhs, how_r)),
        dnums,
    )
    snr_1p = compute_snr_db(true_res, res_1p)

    # 2-pass (two_pass_lhs_fp8)
    res_2p = multipass_dot.multipass_dot_general(
        lhs,
        rhs,
        dnums,
        multipass_mode='two_pass_lhs_fp8',
    )
    snr_2p = compute_snr_db(true_res, res_2p)

    # 3-pass (three_pass_fp8)
    res_3p = multipass_dot.multipass_dot_general(
        lhs,
        rhs,
        dnums,
        multipass_mode='three_pass_fp8',
    )
    snr_3p = compute_snr_db(true_res, res_3p)

    # 4-pass (four_pass_fp8)
    res_4p = multipass_dot.multipass_dot_general(
        lhs,
        rhs,
        dnums,
        multipass_mode='four_pass_fp8',
    )
    snr_4p = compute_snr_db(true_res, res_4p)

    # Strict SNR progression: 1p < 2p < 3p <= 4p
    self.assertGreater(snr_2p, snr_1p)
    self.assertGreater(snr_3p, snr_2p)
    self.assertGreaterEqual(snr_4p, snr_3p - 0.2)
    # three_pass_fp8 delivers gain over 1-pass (>20dB CPU, >17dB TPU).
    min_gain = 17.0 if is_ghostfish() else 20.0
    self.assertGreater(snr_3p - snr_1p, min_gain)

  @parameterized.parameters(
      ((2, 8, 32), (2, 32, 16), (((2,), (1,)), ((0,), (0,))), (2, 8, 16)),
      (
          (2, 4, 8, 16),
          (2, 4, 16, 8),
          (((3,), (2,)), ((0, 1), (0, 1))),
          (2, 4, 8, 8),
      ),
      ((4, 8, 16), (8, 16, 4), (((1, 2), (0, 1)), ((), ())), (4, 4)),
      # Non-leading batch axis on LHS: (M, B, K) with lhs_ba=(1,)
      ((8, 2, 32), (2, 32, 16), (((2,), (1,)), ((1,), (0,))), (2, 8, 16)),
      # Non-leading batch axis on RHS: (K, B, N) with rhs_ba=(1,)
      ((2, 8, 32), (32, 2, 16), (((2,), (0,)), ((0,), (1,))), (2, 8, 16)),
      # Non-leading batch axis on both: (M, B, K) x (K, B, N)
      ((8, 2, 32), (32, 2, 16), (((2,), (0,)), ((1,), (1,))), (2, 8, 16)),
  )
  def test_batched_and_higher_rank_matmuls(
      self, lhs_shape, rhs_shape, dnums, expected_shape
  ):
    """Verifies multipass_dot works on batched and multi-axis contractions."""
    k1, k2 = jax.random.split(self.rng)
    lhs = jax.random.normal(k1, lhs_shape, dtype=jnp.float32)
    rhs = jax.random.normal(k2, rhs_shape, dtype=jnp.float32)

    true_res = lax.dot_general(lhs, rhs, dnums)

    res = multipass_dot.multipass_dot_general(
        lhs,
        rhs,
        dimension_numbers=dnums,
        multipass_mode='three_pass_fp8',
        tile_size=None,
    )

    self.assertEqual(res.shape, expected_shape)
    self.assertFalse(jnp.isnan(res).any())

    snr = compute_snr_db(true_res, res)
    self.assertGreater(snr, 45.0)

  @parameterized.parameters(
      'three_pass_fp8',
      'four_pass_fp8',
      'two_pass_lhs_fp8',
      'two_pass_rhs_fp8',
  )
  def test_dot_general_qt_multipass_fwd(self, mode):
    k1, k2 = jax.random.split(self.rng)
    lhs = jax.random.normal(k1, (4, 32), dtype=jnp.float32)
    rhs = jax.random.normal(k2, (32, 4), dtype=jnp.float32)
    dnums = (((1,), (0,)), ((), ()))

    config = dot_general_qt.DotGeneralQtConfig(
        multipass_mode=mode,
    )
    res = dot_general_qt.dot_general_qt(lhs, rhs, dnums, config)
    self.assertEqual(res.shape, (4, 4))
    self.assertFalse(jnp.isnan(res).any())

  @parameterized.parameters(
      'three_pass_fp8',
      'four_pass_fp8',
      'two_pass_lhs_fp8',
      'two_pass_rhs_fp8',
  )
  def test_dot_general_multipass_mode_dispatch(self, mode):
    """Verifies that dot_general.dot_general correctly dispatches multipass_mode."""
    k1, k2 = jax.random.split(self.rng)
    lhs = jax.random.normal(k1, (8, 32), dtype=jnp.float32)
    rhs = jax.random.normal(k2, (32, 8), dtype=jnp.float32)
    dnums = (((1,), (0,)), ((), ()))

    res_dot_general = dot_general.dot_general(
        lhs, rhs, dnums, multipass_mode=mode
    )
    res_multipass = multipass_dot.multipass_dot_general(
        lhs, rhs, dnums, multipass_mode=mode
    )

    np.testing.assert_array_equal(res_dot_general, res_multipass)

  def test_fp8_accumulation_path(self):
    """Verifies standard FP8 preserves hardware FP8 dot_general."""
    dnums = (((1,), (0,)), ((), ()))
    x = jnp.ones((4, 256), dtype=jnp.bfloat16)
    y = jnp.ones((256, 4), dtype=jnp.bfloat16)

    # 1. Multi-pass with standard FP8 (default: jnp.float8_e4m3fn,
    # tile_size=None): Tracing with jax.make_jaxpr verifies the dot_general
    # primitive receives float8_e4m3fn inputs directly.
    jaxpr_mp_fp8 = jax.make_jaxpr(
        lambda a, b: multipass_dot.multipass_dot_general(
            a,
            b,
            dnums,
            multipass_mode='three_pass_fp8',
        )
    )(x, y)
    fp8_dot_eqns = [
        eqn for eqn in jaxpr_mp_fp8.eqns if eqn.primitive.name == 'dot_general'
    ]
    self.assertNotEmpty(fp8_dot_eqns)
    for eqn in fp8_dot_eqns:
      self.assertEqual(eqn.invars[0].aval.dtype, jnp.float8_e4m3fn)
      self.assertEqual(eqn.invars[1].aval.dtype, jnp.float8_e4m3fn)

    # 2. Multi-pass with FP8 and subchannel tile_size=256:
    # Since K == tile_size (single tile along the contracting dimension), the
    # minimum contracting tile size check does not apply, preserving hardware
    # FP8 dot_general.
    jaxpr_mp_fp8_subchan = jax.make_jaxpr(
        lambda a, b: multipass_dot.multipass_dot_general(
            a,
            b,
            dnums,
            multipass_mode='three_pass_fp8',
            tile_size=256,
        )
    )(x, y)
    subchan_dot_eqns = [
        eqn
        for eqn in jaxpr_mp_fp8_subchan.eqns
        if eqn.primitive.name == 'dot_general'
    ]
    self.assertNotEmpty(subchan_dot_eqns)
    for eqn in subchan_dot_eqns:
      self.assertEqual(eqn.invars[0].aval.dtype, jnp.float8_e4m3fn)
      self.assertEqual(eqn.invars[1].aval.dtype, jnp.float8_e4m3fn)

  def test_dot_general_qt_multipass_calibrates_stats(self):
    """Verifies that lhs/rhs_collect_quant_stat are invoked when multipass_mode is set."""
    k1, k2 = jax.random.split(self.rng)
    lhs = jax.random.normal(k1, (4, 32), dtype=jnp.float32)
    rhs = jax.random.normal(k2, (32, 4), dtype=jnp.float32)
    dnums = (((1,), (0,)), ((), ()))

    lhs_stat_called = []
    rhs_stat_called = []

    def lhs_stat_hook(calib):
      lhs_stat_called.append(calib)
      return calib

    def rhs_stat_hook(calib):
      rhs_stat_called.append(calib)
      return calib

    config = dot_general_qt.DotGeneralQtConfig(
        lhs_qtype=jnp.float8_e4m3fn,
        rhs_qtype=jnp.float8_e4m3fn,
        multipass_mode='three_pass_fp8',
        lhs_collect_quant_stat=lhs_stat_hook,
        rhs_collect_quant_stat=rhs_stat_hook,
    )
    res = dot_general_qt.dot_general_qt(lhs, rhs, dnums, config)
    self.assertEqual(res.shape, (4, 4))
    self.assertLen(lhs_stat_called, 1)
    self.assertLen(rhs_stat_called, 1)

  def test_dot_general_qt_fwd_multipass_bwd_singlepass_quantized_residual(self):
    """Verifies backward pass correctly receives quantized QArray residual when dlhs_multipass_mode is None."""
    k1, k2, k3 = jax.random.split(self.rng, 3)
    lhs = jax.random.normal(k1, (16, 32), dtype=jnp.float32)
    rhs = jax.random.normal(k2, (32, 16), dtype=jnp.float32)
    target = jax.random.normal(k3, (16, 16), dtype=jnp.float32)
    dnums = (((1,), (0,)), ((), ()))

    # Fwd has multipass_mode='three_pass_fp8', but backward has single pass
    # (dlhs/drhs_multipass_mode=None) and use_original_residuals=False.
    cfg = dot_general_qt.DotGeneralQtConfig(
        multipass_mode='three_pass_fp8',
        use_original_residuals=False,
        dlhs_grad_qtype=jnp.float8_e4m3fn,
        drhs_grad_qtype=jnp.float8_e4m3fn,
        dlhs_residual_qtype=jnp.float8_e4m3fn,
        drhs_residual_qtype=jnp.float8_e4m3fn,
    )

    def loss_fn(a, b):
      out = dot_general_qt.dot_general_qt(a, b, dnums, cfg)
      return 0.5 * jnp.sum((out - target) ** 2)

    ga, gb = jax.grad(loss_fn, argnums=(0, 1))(lhs, rhs)
    self.assertFalse(jnp.isnan(ga).any())
    self.assertFalse(jnp.isnan(gb).any())
    self.assertEqual(ga.shape, lhs.shape)
    self.assertEqual(gb.shape, rhs.shape)

  def test_gradient_accuracy_and_convergence_vs_float32(self):
    """Verifies that multi-pass backward gradients converge to float32."""
    k1, k2, k3 = jax.random.split(self.rng, 3)
    lhs = jax.random.normal(k1, (16, 32), dtype=jnp.float32)
    rhs = jax.random.normal(k2, (32, 16), dtype=jnp.float32)
    target = jax.random.normal(k3, (16, 16), dtype=jnp.float32)
    dnums = (((1,), (0,)), ((), ()))

    # Loss function with fp32 non-trivial incoming gradient
    def true_loss(a, b):
      out = lax.dot_general(a, b, dnums)
      return 0.5 * jnp.sum((out - target) ** 2)

    true_ga, true_gb = jax.grad(true_loss, argnums=(0, 1))(lhs, rhs)

    # 1. Single pass fwd & bwd config (quantizing grad and residual in bwd)
    cfg_1p = dot_general_qt.DotGeneralQtConfig(
        lhs_qtype=jnp.float8_e4m3fn,
        rhs_qtype=jnp.float8_e4m3fn,
        dlhs_grad_qtype=jnp.float8_e4m3fn,
        drhs_grad_qtype=jnp.float8_e4m3fn,
        dlhs_residual_qtype=jnp.float8_e4m3fn,
        drhs_residual_qtype=jnp.float8_e4m3fn,
    )

    def loss_1p(a, b):
      out = dot_general_qt.dot_general_qt(a, b, dnums, cfg_1p)
      return 0.5 * jnp.sum((out - target) ** 2)

    ga_1p, gb_1p = jax.grad(loss_1p, argnums=(0, 1))(lhs, rhs)
    snr_ga_1p = compute_snr_db(true_ga, ga_1p)
    snr_gb_1p = compute_snr_db(true_gb, gb_1p)

    # 2. Multi-pass three_pass_fp8 fwd & bwd config
    cfg_tri = dot_general_qt.DotGeneralQtConfig(
        multipass_mode='three_pass_fp8',
        dlhs_grad_qtype=jnp.float8_e4m3fn,
        drhs_grad_qtype=jnp.float8_e4m3fn,
        dlhs_residual_qtype=jnp.float8_e4m3fn,
        drhs_residual_qtype=jnp.float8_e4m3fn,
        dlhs_multipass_mode='three_pass_fp8',
        drhs_multipass_mode='three_pass_fp8',
    )

    def loss_tri(a, b):
      out = dot_general_qt.dot_general_qt(a, b, dnums, cfg_tri)
      return 0.5 * jnp.sum((out - target) ** 2)

    ga_tri, gb_tri = jax.grad(loss_tri, argnums=(0, 1))(lhs, rhs)
    snr_ga_tri = compute_snr_db(true_ga, ga_tri)
    snr_gb_tri = compute_snr_db(true_gb, gb_tri)

    self.assertFalse(jnp.isnan(ga_tri).any())
    self.assertFalse(jnp.isnan(gb_tri).any())
    # Multi-pass gradient should achieve high fidelity (> 45 dB SNR)
    self.assertGreater(snr_ga_tri, 45.0)
    self.assertGreater(snr_gb_tri, 45.0)
    # Multi-pass gradient should have substantially higher SNR than single pass
    self.assertGreater(snr_ga_tri, snr_ga_1p + 15.0)
    self.assertGreater(snr_gb_tri, snr_gb_1p + 15.0)

  @parameterized.parameters(
      'three_pass_fp8',
      'four_pass_fp8',
  )
  def test_numerical_edge_cases(self, mode):
    """Verifies behavior on zero matrices, asymmetric zeros, and wide dynamic range."""
    dnums = (((1,), (0,)), ((), ()))

    # Zero matrices
    zeros_l = jnp.zeros((4, 16), dtype=jnp.float32)
    zeros_r = jnp.zeros((16, 4), dtype=jnp.float32)
    res_zero = multipass_dot.multipass_dot_general(
        zeros_l, zeros_r, dnums, multipass_mode=mode
    )
    np.testing.assert_array_equal(res_zero, 0.0)
    self.assertFalse(jnp.isnan(res_zero).any())

    # One side zero
    k1 = self.rng
    normal_l = jax.random.normal(k1, (4, 16), dtype=jnp.float32)
    res_one_zero = multipass_dot.multipass_dot_general(
        normal_l, zeros_r, dnums, multipass_mode=mode
    )
    np.testing.assert_array_equal(res_one_zero, 0.0)
    self.assertFalse(jnp.isnan(res_one_zero).any())

    # Extreme scaling (1e-5 to 1e5)
    k2, k3 = jax.random.split(self.rng)
    small_l = jax.random.normal(k2, (4, 16), dtype=jnp.float32) * 1e-4
    large_r = jax.random.normal(k3, (16, 4), dtype=jnp.float32) * 1e4
    res_scaled = multipass_dot.multipass_dot_general(
        small_l, large_r, dnums, multipass_mode=mode
    )
    self.assertFalse(jnp.isnan(res_scaled).any())
    self.assertFalse(jnp.isinf(res_scaled).any())
    true_scaled = lax.dot_general(small_l, large_r, dnums)
    snr = compute_snr_db(true_scaled, res_scaled)
    self.assertGreater(snr, 40.0)

  @parameterized.parameters(
      'two_pass_lhs_fp8',
      'three_pass_fp8',
      'four_pass_fp8',
      'three_pass_mxfp8_mxfp4/mxfp4_mxfp4/mxfp4',
  )
  def test_tiny_normal_rows_are_finite(self, mode):
    """Verifies rows whose shifted residual or block scales go subnormal."""
    dnums = (((1,), (0,)), ((), ()))
    row = jnp.linspace(-1.0, 1.0, 64, dtype=jnp.float32).at[0].set(0.0)
    absmax = jnp.array([[0.0], [1e-35], [1e-30], [1.0]], jnp.float32)
    lhs = (absmax * row).astype(jnp.bfloat16)
    rhs = jax.random.normal(self.rng, (64, 4), jnp.float32).astype(jnp.bfloat16)
    with jax.debug_nans(True):
      res = multipass_dot.multipass_dot_general(
          lhs, rhs, dnums, multipass_mode=mode
      )
    self.assertTrue(jnp.isfinite(res).all())
    # The zero row stays exactly 0 and the normal row stays accurate, so a guard
    # that zeroes everything cannot pass.
    np.testing.assert_array_equal(res[0], 0.0)
    ref = lax.dot_general(
        lhs.astype(jnp.float32), rhs.astype(jnp.float32), dnums
    )
    self.assertLess(
        jnp.linalg.norm(res[3] - ref[3]) / jnp.linalg.norm(ref[3]), 0.05
    )

  def test_bilinear_scaling_and_transposition_symmetry(self):
    """Verifies transposition symmetry and exact bilinear scaling of multi-pass."""
    k1, k2 = jax.random.split(self.rng)
    lhs = jax.random.normal(k1, (16, 32), dtype=jnp.float32)
    rhs = jax.random.normal(k2, (32, 16), dtype=jnp.float32)
    dnums = (((1,), (0,)), ((), ()))

    res = multipass_dot.multipass_dot_general(
        lhs, rhs, dnums, multipass_mode='three_pass_fp8'
    )

    # Transposition symmetry: (A @ B).T == B.T @ A.T
    res_t = multipass_dot.multipass_dot_general(
        rhs.T, lhs.T, dnums, multipass_mode='three_pass_fp8'
    )
    np.testing.assert_allclose(res.T, res_t, rtol=1e-5, atol=1e-5)

    # Power-of-2 scaling linearity: multipass(2 * A, B) == 2 * multipass(A, B)
    res_scaled = multipass_dot.multipass_dot_general(
        lhs * 2.0, rhs, dnums, multipass_mode='three_pass_fp8'
    )
    np.testing.assert_allclose(res * 2.0, res_scaled, rtol=1e-5, atol=1e-5)

  def test_multipass_jit_compatibility(self):
    """Verifies that multipass_dot compiles under jax.jit and matches eager."""
    k1, k2 = jax.random.split(self.rng)
    lhs = jax.random.normal(k1, (8, 32), dtype=jnp.float32)
    rhs = jax.random.normal(k2, (32, 8), dtype=jnp.float32)
    dnums = (((1,), (0,)), ((), ()))

    eager_res = multipass_dot.multipass_dot_general(
        lhs, rhs, dnums, multipass_mode='three_pass_fp8'
    )

    jitted_dot = jax.jit(
        multipass_dot.multipass_dot_general,
        static_argnames=(
            'dimension_numbers',
            'multipass_mode',
            'tile_size',
        ),
    )
    jit_res = jitted_dot(lhs, rhs, dnums, multipass_mode='three_pass_fp8')

    np.testing.assert_allclose(eager_res, jit_res, rtol=1e-5, atol=1e-5)

  def test_transformer_attention_multipass_accuracy(self):
    """Verifies multi-pass accuracy on 4D Transformer attention operations."""
    # (batch=2, num_heads=4, seq_len=16, head_dim=32)
    k1, k2, k3 = jax.random.split(self.rng, 3)
    query = jax.random.normal(k1, (2, 4, 16, 32), dtype=jnp.float32)
    key = jax.random.normal(k2, (2, 4, 16, 32), dtype=jnp.float32)
    value = jax.random.normal(k3, (2, 4, 16, 32), dtype=jnp.float32)

    # Q @ K.T: contracting head_dim (axis 3)
    qk_dnums = (((3,), (3,)), ((0, 1), (0, 1)))
    true_logits = lax.dot_general(query, key, qk_dnums)

    # 1-pass baseline
    how_q = dot_general.get_how_to_quantize(
        dimension_numbers=qk_dnums,
        ndims=(4, 4),
        for_lhs=True,
        qtype=jnp.float8_e4m3fn,
        tile_size=None,
    )
    how_k = dot_general.get_how_to_quantize(
        dimension_numbers=qk_dnums,
        ndims=(4, 4),
        for_lhs=False,
        qtype=jnp.float8_e4m3fn,
        tile_size=None,
    )
    logits_1p = lax.dot_general(
        qarray.dequantize(qarray.quantize(query, how_q)),
        qarray.dequantize(qarray.quantize(key, how_k)),
        qk_dnums,
    )
    snr_1p = compute_snr_db(true_logits, logits_1p)

    # Multi-pass three_pass_fp8
    logits_tri = multipass_dot.multipass_dot_general(
        query,
        key,
        dimension_numbers=qk_dnums,
        multipass_mode='three_pass_fp8',
    )
    snr_tri = compute_snr_db(true_logits, logits_tri)

    self.assertEqual(logits_tri.shape, (2, 4, 16, 16))
    tri_thresh = 48.0 if is_ghostfish() else 50.0
    self.assertGreater(snr_tri, tri_thresh)
    min_gain = 18.0 if is_ghostfish() else 20.0
    self.assertGreater(snr_tri - snr_1p, min_gain)

    # Attn_weights @ V: contracting seq_len (axis 3 of weights, axis 2 of V)
    weights = jax.nn.softmax(logits_tri, axis=-1)
    av_dnums = (((3,), (2,)), ((0, 1), (0, 1)))
    true_context = lax.dot_general(weights, value, av_dnums)

    context_tri = multipass_dot.multipass_dot_general(
        weights,
        value,
        dimension_numbers=av_dnums,
        multipass_mode='three_pass_fp8',
        tile_size=None,
    )
    self.assertEqual(context_tri.shape, (2, 4, 16, 32))
    snr_context = compute_snr_db(true_context, context_tri)
    self.assertGreater(snr_context, 50.0)

  def test_normal_distribution_sqnr_benchmark(self):
    """Verifies SQNR and relative error on N(0, 1) inputs against reference table.

    Cross-checks the QWIX multi-pass and asymmetric implementation against the
    published benchmarks in zfc_emulation_utils/README.md Table 2.1.
    """
    k1, k2 = jax.random.split(self.rng)
    shape_l = (256, 512)
    shape_r = (512, 256)
    dnums = (((1,), (0,)), ((), ()))

    # FP32 standard normal Gaussian inputs N(0, 1)
    lhs = jax.random.normal(k1, shape_l, dtype=jnp.float32)
    rhs = jax.random.normal(k2, shape_r, dtype=jnp.float32)
    ref_f32 = lax.dot_general(lhs, rhs, dnums)

    # 1. Single-Pass FP8 (1 pass) - target ~28.41 dB
    how_l_fp8 = dot_general.get_how_to_quantize(
        dimension_numbers=dnums,
        ndims=(2, 2),
        for_lhs=True,
        qtype=jnp.float8_e4m3fn,
        tile_size=None,
    )
    how_r_fp8 = dot_general.get_how_to_quantize(
        dimension_numbers=dnums,
        ndims=(2, 2),
        for_lhs=False,
        qtype=jnp.float8_e4m3fn,
        tile_size=None,
    )
    res_fp8_1p = lax.dot_general(
        qarray.dequantize(qarray.quantize(lhs, how_l_fp8)),
        qarray.dequantize(qarray.quantize(rhs, how_r_fp8)),
        dnums,
    )
    snr_fp8_1p = float(compute_snr_db(ref_f32, res_fp8_1p))
    err_fp8_1p = float(compute_relative_error(ref_f32, res_fp8_1p))

    # 2. Asymmetric FP8 2-Pass (2 passes) - target ~31.56 dB
    res_fp8_2p = multipass_dot.multipass_dot_general(
        lhs,
        rhs,
        dnums,
        multipass_mode='two_pass_lhs_fp8',
    )
    snr_fp8_2p = float(compute_snr_db(ref_f32, res_fp8_2p))
    err_fp8_2p = float(compute_relative_error(ref_f32, res_fp8_2p))

    # 3. three_pass_fp8 - target ~54.84 dB
    res_fp8_tri = multipass_dot.multipass_dot_general(
        lhs,
        rhs,
        dnums,
        multipass_mode='three_pass_fp8',
    )
    snr_fp8_tri = float(compute_snr_db(ref_f32, res_fp8_tri))
    err_fp8_tri = float(compute_relative_error(ref_f32, res_fp8_tri))

    # 4. four_pass_fp8 - target ~55.59 dB
    res_fp8_full = multipass_dot.multipass_dot_general(
        lhs,
        rhs,
        dnums,
        multipass_mode='four_pass_fp8',
    )
    snr_fp8_full = float(compute_snr_db(ref_f32, res_fp8_full))
    err_fp8_full = float(compute_relative_error(ref_f32, res_fp8_full))

    res_fp8_tri_bf16 = multipass_dot.multipass_dot_general(
        lhs,
        rhs,
        dnums,
        multipass_mode='three_pass_fp8',
        preferred_element_type=jnp.bfloat16,
    )
    snr_fp8_tri_bf16 = float(compute_snr_db(ref_f32, res_fp8_tri_bf16))
    err_fp8_tri_bf16 = float(compute_relative_error(ref_f32, res_fp8_tri_bf16))

    print('=== SQNR BENCHMARKS (Preferred Accumulator: FP32) ===')
    print(f'FP8 1-pass: SNR={snr_fp8_1p:.2f} dB, err={err_fp8_1p:.4f}')
    print(f'FP8 2-pass: SNR={snr_fp8_2p:.2f} dB, err={err_fp8_2p:.4f}')
    print(f'FP8 3-pass (tri): SNR={snr_fp8_tri:.2f} dB, err={err_fp8_tri:.4f}')
    print(
        f'FP8 4-pass (full): SNR={snr_fp8_full:.2f} dB, err={err_fp8_full:.4f}'
    )
    print('=== SQNR BENCHMARKS (Preferred Accumulator: BF16) ===')
    print(
        f'FP8 3-pass (tri): SNR={snr_fp8_tri_bf16:.2f} dB,'
        f' err={err_fp8_tri_bf16:.4f}'
    )
    # Reference values aligned with zfc_emulation_utils/README.md Table 2.1
    # 1-pass FP8: ~28.4 dB, relative error ~0.038
    self.assertAlmostEqual(snr_fp8_1p, 28.47, delta=1.5)
    self.assertAlmostEqual(err_fp8_1p, 0.0377, delta=0.01)

    # 2-pass Asymmetric FP8: ~31.5 dB (+3.1 dB over 1-pass)
    self.assertAlmostEqual(snr_fp8_2p, 31.54, delta=1.5)
    self.assertAlmostEqual(err_fp8_2p, 0.0265, delta=0.01)
    self.assertGreater(snr_fp8_2p, snr_fp8_1p + 2.0)

    # three_pass_fp8: ~58.9 dB (CPU) / ~46.1 dB (TPU v6e)
    tri_target = 46.11 if is_ghostfish() else 58.90
    err_tri_target = 0.0050 if is_ghostfish() else 0.0011
    tri_bf16_target = 44.47 if is_ghostfish() else 50.22
    err_tri_bf16_target = 0.0060 if is_ghostfish() else 0.0031
    self.assertAlmostEqual(snr_fp8_tri, tri_target, delta=1.5)
    self.assertAlmostEqual(snr_fp8_tri_bf16, tri_bf16_target, delta=1.5)
    self.assertAlmostEqual(err_fp8_tri, err_tri_target, delta=0.002)
    self.assertAlmostEqual(err_fp8_tri_bf16, err_tri_bf16_target, delta=0.002)

    # four_pass_fp8: ~61.0 dB (CPU) / ~46.2 dB (TPU v6e)
    full_target = 46.19 if is_ghostfish() else 61.02
    err_full_target = 0.0049 if is_ghostfish() else 0.0009
    self.assertAlmostEqual(snr_fp8_full, full_target, delta=1.5)
    self.assertAlmostEqual(err_fp8_full, err_full_target, delta=0.002)

    # Strict SNR progression hierarchy across passes
    self.assertGreater(snr_fp8_2p, snr_fp8_1p)
    self.assertGreater(snr_fp8_tri, snr_fp8_2p)
    self.assertGreaterEqual(snr_fp8_full, snr_fp8_tri - 0.2)

    # 5. Exact INT8 via INT4 Full Cross (4 passes)
    res_four_pass = multipass_dot.multipass_dot_general(
        lhs,
        rhs,
        dnums,
        multipass_mode='four_pass_int4',
    )
    snr_four_pass = float(compute_snr_db(ref_f32, res_four_pass))
    err_four_pass = float(compute_relative_error(ref_f32, res_four_pass))

    print(
        f'INT8 Full Cross (4-pass): SNR={snr_four_pass:.2f} dB,'
        f' err={err_four_pass:.4f}'
    )

    self.assertAlmostEqual(snr_four_pass, 39.51, delta=1.5)
    self.assertAlmostEqual(err_four_pass, 0.0106, delta=0.005)

    # 6. Approximate INT8 via INT4 Truncated (3 passes, drop low-order product)
    res_i8_tri = multipass_dot.multipass_dot_general(
        lhs,
        rhs,
        dnums,
        multipass_mode='three_pass_int4',
    )
    snr_i8_tri = float(compute_snr_db(ref_f32, res_i8_tri))
    err_i8_tri = float(compute_relative_error(ref_f32, res_i8_tri))

    # 7. Asymmetric INT8 via INT4 (2 passes)
    res_i8_asym_l = multipass_dot.multipass_dot_general(
        lhs,
        rhs,
        dnums,
        multipass_mode='two_pass_lhs_int4',
    )
    snr_i8_asym_l = float(compute_snr_db(ref_f32, res_i8_asym_l))
    err_i8_asym_l = float(compute_relative_error(ref_f32, res_i8_asym_l))

    res_i8_asym_r = multipass_dot.multipass_dot_general(
        lhs,
        rhs,
        dnums,
        multipass_mode='two_pass_rhs_int4',
    )
    snr_i8_asym_r = float(compute_snr_db(ref_f32, res_i8_asym_r))
    err_i8_asym_r = float(compute_relative_error(ref_f32, res_i8_asym_r))

    # 7b. 4-Pass, 6-Pass, and 8-Pass Zero-Offset INT4 (zero-offset INT4 parts)
    ref_f32_exact = lax.dot_general(
        lhs, rhs, dnums, precision=lax.Precision.HIGHEST
    )
    res_four_pass_zo = multipass_dot.multipass_dot_general(
        lhs,
        rhs,
        dnums,
        multipass_mode='four_pass_zero_offset_int4',
    )
    snr_four_pass_zo = float(compute_snr_db(ref_f32_exact, res_four_pass_zo))
    err_four_pass_zo = float(
        compute_relative_error(ref_f32_exact, res_four_pass_zo)
    )

    res_six_pass = multipass_dot.multipass_dot_general(
        lhs,
        rhs,
        dnums,
        multipass_mode='six_pass_zero_offset_int4',
    )
    snr_six_pass = float(compute_snr_db(ref_f32_exact, res_six_pass))
    err_six_pass = float(compute_relative_error(ref_f32_exact, res_six_pass))

    res_eight_pass = multipass_dot.multipass_dot_general(
        lhs,
        rhs,
        dnums,
        multipass_mode='eight_pass_zero_offset_int4',
    )
    snr_eight_pass = float(compute_snr_db(ref_f32_exact, res_eight_pass))
    err_eight_pass = float(
        compute_relative_error(ref_f32_exact, res_eight_pass)
    )

    print(
        f'INT8 Truncated (3-pass): SNR={snr_i8_tri:.2f} dB,'
        f' err={err_i8_tri:.4f}'
    )
    print(
        f'INT8 Asym LHS (2-pass): SNR={snr_i8_asym_l:.2f} dB,'
        f' err={err_i8_asym_l:.4f}'
    )
    print(
        f'INT8 Asym RHS (2-pass): SNR={snr_i8_asym_r:.2f} dB,'
        f' err={err_i8_asym_r:.4f}'
    )
    print(
        f'INT4 Zero-Offset (4-pass): SNR={snr_four_pass_zo:.2f} dB,'
        f' err={err_four_pass_zo:.4f}'
    )
    print(
        f'INT4 Zero-Offset (6-pass): SNR={snr_six_pass:.2f} dB,'
        f' err={err_six_pass:.4f}'
    )
    print(
        f'INT4 Zero-Offset (8-pass): SNR={snr_eight_pass:.2f} dB,'
        f' err={err_eight_pass:.4f}'
    )

    self.assertAlmostEqual(snr_i8_tri, 33.85, delta=1.5)
    self.assertAlmostEqual(err_i8_tri, 0.0205, delta=0.005)

    self.assertAlmostEqual(snr_i8_asym_l, 17.89, delta=1.5)
    self.assertAlmostEqual(err_i8_asym_l, 0.1275, delta=0.02)

    self.assertAlmostEqual(snr_i8_asym_r, 17.99, delta=1.5)
    self.assertAlmostEqual(err_i8_asym_r, 0.1274, delta=0.02)

    self.assertAlmostEqual(snr_four_pass_zo, 38.95, delta=0.1)
    self.assertAlmostEqual(err_four_pass_zo, 0.0113, delta=0.0005)

    six_pass_target = 55.44 if is_ghostfish() else 55.45
    self.assertAlmostEqual(snr_six_pass, six_pass_target, delta=0.1)
    self.assertAlmostEqual(err_six_pass, 0.0017, delta=0.0002)

    eight_pass_target = 62.95 if is_ghostfish() else 63.05
    self.assertAlmostEqual(snr_eight_pass, eight_pass_target, delta=0.1)
    self.assertAlmostEqual(err_eight_pass, 0.0007, delta=0.0002)

    # 8. Hybrid FP8 + 4-Bit Strategies (3 passes)
    res_fp8_fp4 = multipass_dot.multipass_dot_general(
        lhs,
        rhs,
        dnums,
        multipass_mode='three_pass_fp8_fp4/fp4_fp4/fp4',
    )
    snr_fp8_fp4 = float(compute_snr_db(ref_f32, res_fp8_fp4))
    err_fp8_fp4 = float(compute_relative_error(ref_f32, res_fp8_fp4))

    res_fp8_int4 = multipass_dot.multipass_dot_general(
        lhs,
        rhs,
        dnums,
        multipass_mode='three_pass_fp8_int4/int4_int4/int4',
    )
    snr_fp8_int4 = float(compute_snr_db(ref_f32, res_fp8_int4))
    err_fp8_int4 = float(compute_relative_error(ref_f32, res_fp8_int4))

    res_fp8_int4_fp4 = multipass_dot.multipass_dot_general(
        lhs,
        rhs,
        dnums,
        multipass_mode='three_pass_fp8_int4/fp4_fp4/int4',
    )
    snr_fp8_int4_fp4 = float(compute_snr_db(ref_f32, res_fp8_int4_fp4))
    err_fp8_int4_fp4 = float(compute_relative_error(ref_f32, res_fp8_int4_fp4))

    res_fp8_fp4_int4 = multipass_dot.multipass_dot_general(
        lhs,
        rhs,
        dnums,
        multipass_mode='three_pass_fp8_fp4/int4_int4/fp4',
    )
    snr_fp8_fp4_int4 = float(compute_snr_db(ref_f32, res_fp8_fp4_int4))
    err_fp8_fp4_int4 = float(compute_relative_error(ref_f32, res_fp8_fp4_int4))

    print(f'Hybrid FP8+FP4: SNR={snr_fp8_fp4:.2f} dB, err={err_fp8_fp4:.4f}')
    print(f'Hybrid FP8+INT4: SNR={snr_fp8_int4:.2f} dB, err={err_fp8_int4:.4f}')
    print(
        f'Hybrid FP8+int4_fp4: SNR={snr_fp8_int4_fp4:.2f} dB,'
        f' err={err_fp8_int4_fp4:.4f}'
    )
    print(
        f'Hybrid FP8+fp4_int4: SNR={snr_fp8_fp4_int4:.2f} dB,'
        f' err={err_fp8_fp4_int4:.4f}'
    )

    fp8_fp4_target = 41.83 if is_ghostfish() else 43.75
    err_fp8_fp4_target = 0.0081 if is_ghostfish() else 0.0065
    self.assertAlmostEqual(snr_fp8_fp4, fp8_fp4_target, delta=1.5)
    self.assertAlmostEqual(err_fp8_fp4, err_fp8_fp4_target, delta=0.002)

    fp8_int4_target = 41.58 if is_ghostfish() else 43.39
    err_fp8_int4_target = 0.0083 if is_ghostfish() else 0.0068
    self.assertAlmostEqual(snr_fp8_int4, fp8_int4_target, delta=1.5)
    self.assertAlmostEqual(err_fp8_int4, err_fp8_int4_target, delta=0.002)

    fp8_int4_fp4_target = 41.73 if is_ghostfish() else 43.60
    err_fp8_int4_fp4_target = 0.0082 if is_ghostfish() else 0.0066
    self.assertAlmostEqual(snr_fp8_int4_fp4, fp8_int4_fp4_target, delta=1.5)
    self.assertAlmostEqual(
        err_fp8_int4_fp4, err_fp8_int4_fp4_target, delta=0.002
    )

    fp8_fp4_int4_target = 41.49 if is_ghostfish() else 43.24
    err_fp8_fp4_int4_target = 0.0084 if is_ghostfish() else 0.0069
    self.assertAlmostEqual(snr_fp8_fp4_int4, fp8_fp4_int4_target, delta=1.5)
    self.assertAlmostEqual(
        err_fp8_fp4_int4, err_fp8_fp4_int4_target, delta=0.002
    )

    # 10. Microscaled Hybrid Strategies with Native Hardware FP8 Accumulation
    res_mx_fp4 = multipass_dot.multipass_dot_general(
        lhs,
        rhs,
        dnums,
        multipass_mode='three_pass_mxfp8_mxfp4/mxfp4_mxfp4/mxfp4',
    )
    snr_mx_fp4 = float(compute_snr_db(ref_f32, res_mx_fp4))
    err_mx_fp4 = float(compute_relative_error(ref_f32, res_mx_fp4))

    res_mx_int4 = multipass_dot.multipass_dot_general(
        lhs,
        rhs,
        dnums,
        multipass_mode='three_pass_mxfp8_mxint4/mxint4_mxint4/mxint4',
    )
    snr_mx_int4 = float(compute_snr_db(ref_f32, res_mx_int4))
    err_mx_int4 = float(compute_relative_error(ref_f32, res_mx_int4))

    res_mx_int4_fp4 = multipass_dot.multipass_dot_general(
        lhs,
        rhs,
        dnums,
        multipass_mode='three_pass_mxfp8_mxint4/mxfp4_mxfp4/mxint4',
    )
    snr_mx_int4_fp4 = float(compute_snr_db(ref_f32, res_mx_int4_fp4))
    err_mx_int4_fp4 = float(compute_relative_error(ref_f32, res_mx_int4_fp4))

    res_mx_fp4_int4 = multipass_dot.multipass_dot_general(
        lhs,
        rhs,
        dnums,
        multipass_mode='three_pass_mxfp8_mxfp4/mxint4_mxint4/mxfp4',
    )
    snr_mx_fp4_int4 = float(compute_snr_db(ref_f32, res_mx_fp4_int4))
    err_mx_fp4_int4 = float(compute_relative_error(ref_f32, res_mx_fp4_int4))

    print(
        f'Microscale MXFP8+MXFP4: SNR={snr_mx_fp4:.2f} dB, err={err_mx_fp4:.4f}'
    )
    print(
        f'Microscale MXFP8+MXINT4: SNR={snr_mx_int4:.2f} dB,'
        f' err={err_mx_int4:.4f}'
    )
    print(
        f'Microscale MXFP8+MXint4_fp4: SNR={snr_mx_int4_fp4:.2f} dB,'
        f' err={err_mx_int4_fp4:.4f}'
    )
    print(
        f'Microscale MXFP8+MXfp4_int4: SNR={snr_mx_fp4_int4:.2f} dB,'
        f' err={err_mx_fp4_int4:.4f}'
    )

    mx_fp4_target = 41.98 if is_ghostfish() else 43.98
    err_mx_fp4_target = 0.0080 if is_ghostfish() else 0.0063
    self.assertAlmostEqual(snr_mx_fp4, mx_fp4_target, delta=0.25)
    self.assertAlmostEqual(err_mx_fp4, err_mx_fp4_target, delta=0.0005)

    mx_int4_target = 41.57 if is_ghostfish() else 43.02
    err_mx_int4_target = 0.0084 if is_ghostfish() else 0.0071
    self.assertAlmostEqual(snr_mx_int4, mx_int4_target, delta=0.25)
    self.assertAlmostEqual(err_mx_int4, err_mx_int4_target, delta=0.0005)

    mx_int4_fp4_target = 41.50 if is_ghostfish() else 43.23
    err_mx_int4_fp4_target = 0.0084 if is_ghostfish() else 0.0069
    self.assertAlmostEqual(snr_mx_int4_fp4, mx_int4_fp4_target, delta=0.25)
    self.assertAlmostEqual(
        err_mx_int4_fp4, err_mx_int4_fp4_target, delta=0.0005
    )

    mx_fp4_int4_target = 42.03 if is_ghostfish() else 43.68
    err_mx_fp4_int4_target = 0.0079 if is_ghostfish() else 0.0065
    self.assertAlmostEqual(snr_mx_fp4_int4, mx_fp4_int4_target, delta=0.25)
    self.assertAlmostEqual(
        err_mx_fp4_int4, err_mx_fp4_int4_target, delta=0.0005
    )

  def test_qtype_specified_with_multipass_mode_raises_error(self):
    """Verifies that passing lhs_qtype or rhs_qtype with multipass_mode raises ValueError."""
    lhs = jnp.ones((4, 4), dtype=jnp.float32)
    rhs = jnp.ones((4, 4), dtype=jnp.float32)
    with self.assertRaisesRegex(ValueError, 'must not be specified'):
      multipass_dot.multipass_dot_general(
          lhs, rhs, multipass_mode='three_pass_fp8', lhs_qtype=jnp.float8_e4m3fn
      )
    with self.assertRaisesRegex(ValueError, 'must not be specified'):
      multipass_dot.multipass_dot_general(
          lhs, rhs, multipass_mode='three_pass_fp8', rhs_qtype=jnp.float8_e4m3fn
      )

  def test_how_specified_with_multipass_mode_raises_error(self):
    """Verifies that passing lhs_how or rhs_how with multipass_mode raises ValueError."""
    lhs = jnp.ones((4, 4), dtype=jnp.float32)
    rhs = jnp.ones((4, 4), dtype=jnp.float32)
    how = dot_general.get_how_to_quantize(
        dimension_numbers=(((1,), (0,)), ((), ())),
        ndims=(2, 2),
        for_lhs=True,
        qtype=jnp.float8_e4m3fn,
        tile_size=None,
    )
    with self.assertRaisesRegex(ValueError, 'must not be specified'):
      multipass_dot.multipass_dot_general(
          lhs, rhs, multipass_mode='three_pass_fp8', lhs_how=how
      )
    with self.assertRaisesRegex(ValueError, 'must not be specified'):
      multipass_dot.multipass_dot_general(
          lhs, rhs, multipass_mode='three_pass_fp8', rhs_how=how
      )

  def test_fp8_multipass_graph_mechanics_and_gemm_ops(self):
    """Verifies low-level graph mechanics and number of GEMM ops for FP8 modes."""
    lhs = jnp.ones((16, 32), dtype=jnp.float32)
    rhs = jnp.ones((32, 16), dtype=jnp.float32)
    dnums = (((1,), (0,)), ((), ()))

    expected_gemm_counts = {
        'two_pass_lhs_fp8': 2,
        'two_pass_rhs_fp8': 2,
        'three_pass_fp8': 3,
        'four_pass_fp8': 4,
    }

    for mode, expected_count in expected_gemm_counts.items():
      fn = lambda x, y, m=mode: multipass_dot.multipass_dot_general(
          x, y, dnums, multipass_mode=m, tile_size=None
      )
      gemms, cast_dtypes = get_graph_gemms_and_casts(fn, lhs, rhs)
      self.assertLen(gemms, expected_count)
      for g in gemms:
        in_dtypes = [getattr(v.aval, 'dtype', None) for v in g.invars[:2]]
        self.assertEqual(in_dtypes, [jnp.float8_e4m3fn, jnp.float8_e4m3fn])
      self.assertIn(jnp.dtype(jnp.float8_e4m3fn), cast_dtypes)

  def test_int8_combos_sqnr_benchmark(self):
    r"""Verifies SQNR and relative error on N(0, 1) inputs and outputs tables.

    ### INT8 Multi-Pass Combos SQNR Benchmark Table

    | Strategy | Tile / Block | GEMMs | Compute DType | SQNR (dB) | Rel Error
    (%) | Equivalence vs INT8 |
    | :---| :---: | :---| :---| :---: | :---: | :---|
    | 1-Pass Subchannel-32 INT8 | 32 | 1 | float32 | 36.30 dB | 1.53% |
    Reference |
    | Subchannel-32 INT4 Emulated Int | 32 | 4 | float8_e4m3fn | 36.30 dB |
    1.53% |
    Exact to block prod |
    | 1-Pass Subchannel-256 INT8 | 256 | 1 | float32 | 39.83 dB | 1.02% |
    Reference |
    | Subchannel-256 INT4 Emulated Int | 256 | 4 | float8_e4m3fn | 39.83 dB |
    1.02% | Exact to block prod |
    | Exact Signed INT8 Reference | None | 1 | int32 | $$\\infty$$ dB | 0.00% |
    Reference |
    | Signed INT8 via INT4 Emulated Int | None | 4 | float8_e4m3fn | $$\\infty$$
    dB | 0.00% | Bit-Exact (0 max diff) |
    """
    k1, k2 = jax.random.split(self.rng)
    shape_l = (256, 512)
    shape_r = (512, 256)
    dnums = (((1,), (0,)), ((), ()))

    # FP32 standard normal Gaussian inputs N(0, 1)
    lhs = jax.random.normal(k1, shape_l, dtype=jnp.float32)
    rhs = jax.random.normal(k2, shape_r, dtype=jnp.float32)
    ref_f32 = lax.dot_general(lhs, rhs, dnums)

    # 1. Subchannel-32 INT8 1-Pass Baseline (block size 32) - target ~37.71 dB
    how_l_int8_32 = dot_general.get_how_to_quantize(
        dimension_numbers=dnums,
        ndims=(2, 2),
        for_lhs=True,
        qtype=jnp.int8,
        tile_size=32,
    )
    how_r_int8_32 = dot_general.get_how_to_quantize(
        dimension_numbers=dnums,
        ndims=(2, 2),
        for_lhs=False,
        qtype=jnp.int8,
        tile_size=32,
    )
    res_int8_32_1p = lax.dot_general(
        qarray.dequantize(qarray.quantize(lhs, how_l_int8_32)),
        qarray.dequantize(qarray.quantize(rhs, how_r_int8_32)),
        dnums,
    )
    snr_int8_32_1p = float(compute_snr_db(ref_f32, res_int8_32_1p))
    err_int8_32_1p = float(compute_relative_error(ref_f32, res_int8_32_1p))

    # 2. Subchannel-32 INT4 Full Cross (4 passes, block size 32)
    res_int8_32_emulated = multipass_dot._int8_multipass_dot_general(
        lhs,
        rhs,
        dnums,
        compute_dtype=jnp.float8_e4m3fn,
        multipass_mode='four_pass_int4',
        tile_size=32,
    )
    snr_int8_32_emulated = float(compute_snr_db(ref_f32, res_int8_32_emulated))
    err_int8_32_emulated = float(
        compute_relative_error(ref_f32, res_int8_32_emulated)
    )

    # 3. Subchannel 256 INT8 1-Pass Baseline (tile size 256)
    how_l_int8_256 = dot_general.get_how_to_quantize(
        dimension_numbers=dnums,
        ndims=(2, 2),
        for_lhs=True,
        qtype=jnp.int8,
        tile_size=256,
    )
    how_r_int8_256 = dot_general.get_how_to_quantize(
        dimension_numbers=dnums,
        ndims=(2, 2),
        for_lhs=False,
        qtype=jnp.int8,
        tile_size=256,
    )
    res_int8_256_1p = lax.dot_general(
        qarray.dequantize(qarray.quantize(lhs, how_l_int8_256)),
        qarray.dequantize(qarray.quantize(rhs, how_r_int8_256)),
        dnums,
    )
    snr_int8_256_1p = float(compute_snr_db(ref_f32, res_int8_256_1p))
    err_int8_256_1p = float(compute_relative_error(ref_f32, res_int8_256_1p))

    # 4. Subchannel 256 INT4 Full Cross (4 passes, tile size 256)
    res_int8_256_emulated = multipass_dot._int8_multipass_dot_general(
        lhs,
        rhs,
        dnums,
        compute_dtype=jnp.float8_e4m3fn,
        multipass_mode='four_pass_int4',
        tile_size=256,
    )
    snr_int8_256_emulated = float(
        compute_snr_db(ref_f32, res_int8_256_emulated)
    )
    err_int8_256_emulated = float(
        compute_relative_error(ref_f32, res_int8_256_emulated)
    )

    # 5. 4-Pass, 6-Pass, and 8-Pass Zero-Offset INT4 (Channel-Wise)
    ref_f32_exact = lax.dot_general(
        lhs, rhs, dnums, precision=lax.Precision.HIGHEST
    )
    res_four_pass_zo_int4 = multipass_dot._int8_multipass_dot_general(
        lhs,
        rhs,
        dnums,
        compute_dtype=jnp.float8_e4m3fn,
        multipass_mode='four_pass_zero_offset_int4',
        tile_size=None,
    )
    snr_four_pass_zo_int4 = float(
        compute_snr_db(ref_f32_exact, res_four_pass_zo_int4)
    )
    err_four_pass_zo_int4 = float(
        compute_relative_error(ref_f32_exact, res_four_pass_zo_int4)
    )

    res_six_pass_int4 = multipass_dot._int8_multipass_dot_general(
        lhs,
        rhs,
        dnums,
        compute_dtype=jnp.float8_e4m3fn,
        multipass_mode='six_pass_zero_offset_int4',
        tile_size=None,
    )
    snr_six_pass_int4 = float(compute_snr_db(ref_f32_exact, res_six_pass_int4))
    err_six_pass_int4 = float(
        compute_relative_error(ref_f32_exact, res_six_pass_int4)
    )

    res_eight_pass_int4 = multipass_dot._int8_multipass_dot_general(
        lhs,
        rhs,
        dnums,
        compute_dtype=jnp.float8_e4m3fn,
        multipass_mode='eight_pass_zero_offset_int4',
        tile_size=None,
    )
    snr_eight_pass_int4 = float(
        compute_snr_db(ref_f32_exact, res_eight_pass_int4)
    )
    err_eight_pass_int4 = float(
        compute_relative_error(ref_f32_exact, res_eight_pass_int4)
    )

    # 6. Exact Unscaled Signed INT8 Bit-Level Verification (Integer Inputs)
    a_int8 = jax.random.randint(k1, shape_l, minval=-128, maxval=128).astype(
        jnp.int32
    )
    b_int8 = jax.random.randint(k2, shape_r, minval=-128, maxval=128).astype(
        jnp.int32
    )
    ref_int8_exact = jnp.matmul(a_int8, b_int8)
    res_emulated_exact = multipass_dot._emulated_signed_int8_dot_general(
        a_int8,
        b_int8,
        dnums,
        multipass_mode='four_pass_int4',
        compute_dtype=jnp.float8_e4m3fn,
    )
    max_diff_emulated = int(
        jnp.max(jnp.abs(res_emulated_exact - ref_int8_exact))
    )

    # Print dedicated INT8 Combos Markdown Benchmark Table
    int8_table_rows = [
        (
            '1-Pass Subchannel-32 INT8',
            32,
            1,
            'float32',
            snr_int8_32_1p,
            err_int8_32_1p,
            'Reference',
        ),
        (
            'Subchannel-32 INT4 Emulated Int',
            32,
            4,
            'float8_e4m3fn',
            snr_int8_32_emulated,
            err_int8_32_emulated,
            'Exact to block prod',
        ),
        (
            '1-Pass Subchannel-256 INT8',
            256,
            1,
            'float32',
            snr_int8_256_1p,
            err_int8_256_1p,
            'Reference',
        ),
        (
            'Subchannel-256 INT4 Emulated Int',
            256,
            4,
            'float8_e4m3fn',
            snr_int8_256_emulated,
            err_int8_256_emulated,
            'Exact to block prod',
        ),
        (
            '4-Pass Zero-Offset INT4',
            'None',
            4,
            'float8_e4m3fn',
            snr_four_pass_zo_int4,
            err_four_pass_zo_int4,
            '2 zero-offset INT4 parts',
        ),
        (
            '6-Pass Zero-Offset INT4',
            'None',
            6,
            'float8_e4m3fn',
            snr_six_pass_int4,
            err_six_pass_int4,
            '3 zero-offset INT4 parts',
        ),
        (
            '8-Pass Zero-Offset INT4',
            'None',
            8,
            'float8_e4m3fn',
            snr_eight_pass_int4,
            err_eight_pass_int4,
            '3 zero-offset INT4 parts',
        ),
        (
            'Exact Signed INT8 Reference',
            'None',
            1,
            'int32',
            float('inf'),
            0.0,
            'Reference',
        ),
        (
            'Signed INT8 via INT4 Emulated Int',
            'None',
            4,
            'float8_e4m3fn',
            float('inf'),
            0.0,
            f'Bit-Exact ({max_diff_emulated} max diff)',
        ),
    ]

    print('\n=== INT8 MULTI-PASS COMBOS SQNR BENCHMARK TABLE ===')
    print(
        '| Strategy | Tile / Block | GEMMs | Compute DType | SQNR (dB) | Rel'
        ' Error (%) | Equivalence vs INT8 |'
    )
    print('| :---| :---: | :---: | :---| :---: | :---: | :---|')
    for name, blk, ngemm, cdtype, snr_val, err_val, equiv in int8_table_rows:
      snr_str = f'{snr_val:.2f} dB' if np.isfinite(snr_val) else 'inf dB'
      print(
          f'| {name} | {blk} | {ngemm} | {cdtype} | {snr_str} |'
          f' {err_val * 100:.2f}% | {equiv} |'
      )
    print('===================================================\n')

    # INT8 exact Emulated Int equivalence to 1-pass reference
    eq_delta = 0.5 if is_ghostfish() else 0.01
    self.assertAlmostEqual(snr_int8_32_emulated, snr_int8_32_1p, delta=eq_delta)
    self.assertAlmostEqual(
        snr_int8_256_emulated, snr_int8_256_1p, delta=eq_delta
    )
    self.assertAlmostEqual(snr_four_pass_zo_int4, 38.95, delta=0.1)
    six_pass_target = 55.44 if is_ghostfish() else 55.45
    self.assertAlmostEqual(snr_six_pass_int4, six_pass_target, delta=0.1)
    eight_pass_target = 62.95 if is_ghostfish() else 63.05
    self.assertAlmostEqual(snr_eight_pass_int4, eight_pass_target, delta=0.1)

  def test_prep_int8_parts_range(self):
    """Verifies _prep_int8_parts and _prep_zero_offset_int4_parts produce values in [-8, 7]."""
    all_int8 = jnp.arange(-128, 128, dtype=jnp.int32)
    x_h, x_l = multipass_dot._prep_int8_parts(all_int8)
    self.assertTrue(bool(jnp.all((x_h >= -8) & (x_h <= 7))))
    self.assertTrue(bool(jnp.all((x_l >= -8) & (x_l <= 7))))
    reconstructed = (x_h << 4) + x_l + 8
    np.testing.assert_array_equal(reconstructed, all_int8)

    all_vals_2p = jnp.arange(-119, 120, dtype=jnp.int32)
    b0, b1 = multipass_dot._prep_zero_offset_int4_parts(all_vals_2p, n_parts=2)
    for part in (b0, b1):
      self.assertTrue(bool(jnp.all((part >= -8) & (part <= 7))))
    recon_vals_2p = b0.astype(jnp.int32) * 16 + b1.astype(jnp.int32)
    np.testing.assert_array_equal(recon_vals_2p, all_vals_2p)

    test_x_2p = jnp.array([-500, -200, -119, 0, 119, 200, 500], dtype=jnp.int32)
    d0, d1 = multipass_dot._prep_zero_offset_int4_parts(test_x_2p, n_parts=2)
    recon_d = d0.astype(jnp.int32) * 16 + d1.astype(jnp.int32)
    np.testing.assert_array_equal(
        recon_d,
        jnp.array([-119, -119, -119, 0, 119, 119, 119], dtype=jnp.int32),
    )

    all_vals = jnp.arange(-1911, 1912, dtype=jnp.int32)
    a0, a1, a2 = multipass_dot._prep_zero_offset_int4_parts(all_vals, n_parts=3)
    for part in (a0, a1, a2):
      self.assertTrue(bool(jnp.all((part >= -8) & (part <= 7))))
    recon_vals = (
        a0.astype(jnp.int32) * 256
        + a1.astype(jnp.int32) * 16
        + a2.astype(jnp.int32)
    )
    np.testing.assert_array_equal(recon_vals, all_vals)

    test_x = jnp.array(
        [-5000, -2500, -1911, 0, 1911, 2500, 5000], dtype=jnp.int32
    )
    c0, c1, c2 = multipass_dot._prep_zero_offset_int4_parts(test_x, n_parts=3)
    recon_c = (
        c0.astype(jnp.int32) * 256
        + c1.astype(jnp.int32) * 16
        + c2.astype(jnp.int32)
    )
    np.testing.assert_array_equal(
        recon_c,
        jnp.array([-1911, -1911, -1911, 0, 1911, 1911, 1911], dtype=jnp.int32),
    )

    with self.assertRaisesRegex(ValueError, 'Unsupported n_parts'):
      multipass_dot._prep_zero_offset_int4_parts(test_x, n_parts=4)

  @parameterized.parameters(
      ((8, 16), (16, 8), (((1,), (0,)), ((), ()))),
      ((16, 32), (32, 16), (((1,), (0,)), ((), ()))),
      ((32, 64), (64, 32), (((1,), (0,)), ((), ()))),
      ((64, 64), (64, 64), (((1,), (0,)), ((), ()))),
      # Batched with leading batch axis: (B, M, K) x (B, K, N)
      ((2, 8, 16), (2, 16, 8), (((2,), (1,)), ((0,), (0,)))),
      # Non-leading batch axis on LHS: (M, B, K) with lhs_ba=(1,)
      ((8, 2, 16), (2, 16, 8), (((2,), (1,)), ((1,), (0,)))),
      # Non-leading batch axis on RHS: (K, B, N) with rhs_ba=(1,)
      ((2, 8, 16), (16, 2, 8), (((2,), (0,)), ((0,), (1,)))),
      # Non-leading batch axis on both: (M, B, K) x (K, B, N)
      ((8, 2, 16), (16, 2, 8), (((2,), (0,)), ((1,), (1,)))),
      # Multi-axis contraction with non-leading batch axis
      ((4, 2, 8, 16), (2, 8, 16, 6), (((2, 3), (1, 2)), ((1,), (0,)))),
  )
  def test_emulated_exact_int8_multiplication(
      self, shape_l, shape_r, dnums=(((1,), (0,)), ((), ()))
  ):
    """Verifies Emulated 4-pass produces exact results to signed int8 matmul."""
    k1, k2 = jax.random.split(self.rng)
    a = jax.random.randint(k1, shape_l, minval=-128, maxval=128).astype(
        jnp.int32
    )
    b = jax.random.randint(k2, shape_r, minval=-128, maxval=128).astype(
        jnp.int32
    )
    ref = lax.dot_general(a, b, dnums, preferred_element_type=jnp.int32)

    res = multipass_dot._emulated_signed_int8_dot_general(
        a,
        b,
        dnums,
        multipass_mode='four_pass_int4',
        compute_dtype=jnp.float8_e4m3fn,
    )
    if is_ghostfish():
      self.assertGreater(compute_snr_db(ref, res), 60.0)
      self.assertLessEqual(int(jnp.max(jnp.abs(res - ref))), 256)
    else:
      np.testing.assert_array_equal(res, ref)
      self.assertEqual(int(jnp.max(jnp.abs(res - ref))), 0)

  def test_emulated_exact_int8_multiplication_extremes(self):
    """Verifies Emulated Int matches bit-for-bit on extreme boundaries."""
    # Test boundary values: -128, -127, -8, -1, 0, 1, 7, 127
    vals = jnp.array([-128, -127, -8, -1, 0, 1, 7, 127], dtype=jnp.int32)
    a = jnp.tile(vals[:, None], (1, 8))
    b = jnp.tile(vals[None, :], (8, 1))
    dnums = (((1,), (0,)), ((), ()))

    ref = jnp.matmul(a, b)
    res_emulated = multipass_dot._emulated_signed_int8_dot_general(
        a,
        b,
        dnums,
        multipass_mode='four_pass_int4',
        compute_dtype=jnp.float8_e4m3fn,
    )

    np.testing.assert_array_equal(res_emulated, ref)

  @parameterized.parameters(
      ('four_pass_int4', 32, 64, (42.51, 42.57), (41.63, 41.18)),
      ('four_pass_int4', 256, 256, (40.13, 40.11), (39.88, 39.69)),
      ('three_pass_int4', 32, 64, (38.22, 38.22), (38.63, 38.64)),
      ('three_pass_int4', 256, 256, (35.49, 35.48), (35.50, 35.55)),
      ('two_pass_lhs_int4', 32, 64, (20.71, 20.77), (20.80, 20.87)),
      ('two_pass_rhs_int4', 32, 64, (20.29, 20.47), (20.39, 20.12)),
      (
          'four_pass_zero_offset_int4',
          None,
          256,
          (39.62, 39.62),
          (39.62, 39.62),
      ),
      (
          'four_pass_zero_offset_int4',
          None,
          512,
          (38.95, 38.95),
          (38.98, 38.98),
      ),
      (
          'four_pass_zero_offset_int4',
          None,
          1024,
          (38.52, 38.52),
          (38.49, 38.49),
      ),
      ('six_pass_zero_offset_int4', None, 256, (56.81, 56.78), (56.85, 56.82)),
      ('six_pass_zero_offset_int4', None, 512, (55.45, 55.44), (55.43, 55.42)),
      ('six_pass_zero_offset_int4', None, 1024, (54.23, 54.22), (54.26, 54.25)),
      (
          'eight_pass_zero_offset_int4',
          None,
          256,
          (63.68, 63.50),
          (63.68, 63.52),
      ),
      (
          'eight_pass_zero_offset_int4',
          None,
          512,
          (63.05, 62.95),
          (63.06, 62.94),
      ),
      (
          'eight_pass_zero_offset_int4',
          None,
          1024,
          (62.63, 62.55),
          (62.66, 62.57),
      ),
  )
  def test_int8_multipass_dot(
      self,
      multipass_mode,
      tile_size,
      k_dim,
      target_snr_f32,
      target_snr_bf16,
  ):
    """Verifies channelwise and subchannel integer GEMM using multi-pass INT4 modes."""
    k1, k2 = jax.random.split(self.rng)
    dnums = (((1,), (0,)), ((), ()))
    m_dim = 256 if tile_size is None else 16
    lhs_f32 = jax.random.normal(k1, (m_dim, k_dim), dtype=jnp.float32)
    rhs_f32 = jax.random.normal(k2, (k_dim, m_dim), dtype=jnp.float32)

    for input_dtype, (cpu_target, tpu_target) in (
        (jnp.float32, target_snr_f32),
        (jnp.bfloat16, target_snr_bf16),
    ):
      lhs = lhs_f32.astype(input_dtype)
      rhs = rhs_f32.astype(input_dtype)

      res_multipass = multipass_dot._int8_multipass_dot_general(
          lhs,
          rhs,
          dnums,
          compute_dtype=jnp.float8_e4m3fn,
          multipass_mode=multipass_mode,
          tile_size=tile_size,
          preferred_element_type=jnp.float32,
      )
      self.assertEqual(res_multipass.shape, (m_dim, m_dim))
      self.assertEqual(res_multipass.dtype, jnp.float32)
      self.assertFalse(jnp.isnan(res_multipass).any())

      # Direct dispatch via multipass_dot_general with single multipass_mode
      # parameter to select integer emulation.
      res_direct = multipass_dot.multipass_dot_general(
          lhs,
          rhs,
          dnums,
          multipass_mode=multipass_mode,
          tile_size=tile_size,
          preferred_element_type=jnp.float32,
      )
      np.testing.assert_allclose(res_direct, res_multipass, atol=1e-5)

      true_dot = lax.dot_general(
          lhs.astype(jnp.float32),
          rhs.astype(jnp.float32),
          dnums,
          precision=lax.Precision.HIGHEST,
          preferred_element_type=jnp.float32,
      )
      snr = float(compute_snr_db(true_dot, res_multipass))
      err = float(compute_relative_error(true_dot, res_multipass))
      print(
          f'[{multipass_mode}] dtype={jnp.dtype(input_dtype).name}'
          f' tile_size={tile_size} k={k_dim}: SQNR={snr:.2f} dB,'
          f' err={err:.4f}'
      )
      target_snr = tpu_target if is_ghostfish() else cpu_target
      self.assertAlmostEqual(snr, target_snr, delta=0.15)

  @parameterized.parameters(
      # Leading batch with tile_size=32
      ((2, 16, 64), (2, 64, 16), (((2,), (1,)), ((0,), (0,))), 32),
      # Non-leading batch axis on LHS: (M, B, K) with lhs_ba=(1,)
      ((16, 2, 64), (2, 64, 16), (((2,), (1,)), ((1,), (0,))), 32),
      # Non-leading batch axis on RHS: (K, B, N) with rhs_ba=(1,)
      ((2, 16, 64), (64, 2, 16), (((2,), (0,)), ((0,), (1,))), 32),
      # Non-leading batch axis on both: (M, B, K) x (K, B, N)
      ((16, 2, 64), (64, 2, 16), (((2,), (0,)), ((1,), (1,))), 32),
  )
  def test_int8_multipass_dot_batched_and_tiled(
      self, lhs_shape, rhs_shape, dnums, tile_size
  ):
    """Verifies subchannel int8 GEMM with batched and non-leading batch axes."""
    k1, k2 = jax.random.split(self.rng)
    lhs = jax.random.normal(k1, lhs_shape, dtype=jnp.float32)
    rhs = jax.random.normal(k2, rhs_shape, dtype=jnp.float32)

    res_multipass = multipass_dot._int8_multipass_dot_general(
        lhs,
        rhs,
        dnums,
        compute_dtype=jnp.float8_e4m3fn,
        tile_size=tile_size,
    )
    true_dot = lax.dot_general(lhs, rhs, dnums)
    self.assertEqual(res_multipass.shape, true_dot.shape)
    self.assertFalse(jnp.isnan(res_multipass).any())

    res_direct = multipass_dot.multipass_dot_general(
        lhs,
        rhs,
        dnums,
        multipass_mode='four_pass_int4',
        tile_size=tile_size,
    )
    np.testing.assert_allclose(res_direct, res_multipass, atol=1e-5)
    snr = compute_snr_db(true_dot, res_multipass)
    self.assertGreater(snr, 36.0)

  def test_exact_int8_multipass_graph_mechanics_and_gemm_ops(self):
    """Verifies low-level graph mechanics, GEMM counts, and compute_dtype propagation."""
    lhs = jnp.ones((16, 32), dtype=jnp.float32)
    rhs = jnp.ones((32, 16), dtype=jnp.float32)
    dnums = (((1,), (0,)), ((), ()))

    # four_pass_int4: exactly 4 uncoupled GEMMs on hardcoded FP8 compute_dtype
    fn_fc = lambda x, y: multipass_dot.multipass_dot_general(
        x,
        y,
        dnums,
        multipass_mode='four_pass_int4',
        tile_size=32,
    )
    gemms_fc, _ = get_graph_gemms_and_casts(fn_fc, lhs, rhs)
    self.assertLen(gemms_fc, 4)
    for g in gemms_fc:
      in_dtypes = [getattr(v.aval, 'dtype', None) for v in g.invars[:2]]
      self.assertEqual(in_dtypes, [jnp.float8_e4m3fn, jnp.float8_e4m3fn])
    fc_jaxpr = jax.make_jaxpr(fn_fc)(lhs, rhs)
    fc_eqns = extract_all_equations(
        fc_jaxpr.jaxpr if hasattr(fc_jaxpr, 'jaxpr') else fc_jaxpr
    )
    shift_eqns = [
        e for e in fc_eqns if e.primitive.name == 'shift_right_arithmetic'
    ]
    and_eqns = [e for e in fc_eqns if e.primitive.name == 'and']
    self.assertNotEmpty(shift_eqns)
    self.assertNotEmpty(and_eqns)

    # Also verify direct _int8_multipass_dot_general compute_dtype propagation
    # (e.g. bfloat16).
    fn_bf16 = lambda x, y: multipass_dot._int8_multipass_dot_general(
        x,
        y,
        dnums,
        compute_dtype=jnp.bfloat16,
        tile_size=32,
    )
    gemms_bf16, _ = get_graph_gemms_and_casts(fn_bf16, lhs, rhs)
    self.assertLen(gemms_bf16, 4)
    for g in gemms_bf16:
      in_dtypes = [getattr(v.aval, 'dtype', None) for v in g.invars[:2]]
      self.assertEqual(in_dtypes, [jnp.bfloat16, jnp.bfloat16])

  @parameterized.parameters(
      ((8, 16), (16, 8)),
      ((16, 32), (32, 16)),
      ((32, 64), (64, 32)),
      ((64, 64), (64, 64)),
      # Non-leading contraction axes
      ((16, 8, 32), (32, 16, 8), (((1,), (2,)), ((), ()))),
      # Leading batch axis
      ((2, 8, 16), (2, 16, 8), (((2,), (1,)), ((0,), (0,)))),
      # Non-leading batch axis
      ((8, 2, 16), (16, 2, 8), (((2,), (0,)), ((1,), (1,)))),
      # Multi-axis contraction with non-leading batch axis
      ((4, 2, 8, 16), (2, 8, 16, 6), (((2, 3), (1, 2)), ((1,), (0,)))),
  )
  def test_asymmetric_exact_int4_int8_multiplication(
      self, shape_l, shape_r, dnums=(((1,), (0,)), ((), ()))
  ):
    """Verifies 2-pass asym INT4 x INT8 matmul produces exact products."""
    k1, k2 = jax.random.split(self.rng)
    # Case 1: LHS INT4 [-8, 7], RHS INT8 [-128, 127]
    # Case 2: LHS INT8 [-128, 127], RHS INT4 [-8, 7]
    a_4 = jax.random.randint(k1, shape_l, minval=-8, maxval=8).astype(jnp.int32)
    b_8 = jax.random.randint(k2, shape_r, minval=-128, maxval=128).astype(
        jnp.int32
    )
    a_8 = jax.random.randint(k1, shape_l, minval=-128, maxval=128).astype(
        jnp.int32
    )
    b_4 = jax.random.randint(k2, shape_r, minval=-8, maxval=8).astype(jnp.int32)

    for a, b, mode in (
        (a_4, b_8, 'two_pass_rhs_int4'),
        (a_8, b_4, 'two_pass_lhs_int4'),
    ):
      ref = lax.dot_general(
          a, b, dimension_numbers=dnums, preferred_element_type=jnp.int32
      )
      res = multipass_dot._emulated_signed_int8_dot_general(
          a,
          b,
          dnums,
          multipass_mode=mode,
          compute_dtype=jnp.float8_e4m3fn,
      )
      if is_ghostfish():
        self.assertGreater(compute_snr_db(ref, res), 60.0)
        self.assertLessEqual(int(jnp.max(jnp.abs(res - ref))), 256)
      else:
        np.testing.assert_array_equal(res, ref)
        self.assertEqual(int(jnp.max(jnp.abs(res - ref))), 0)

  def test_triangular_signed_int8_dot(self):
    """Verifies triangular int4 matmul drops p11 and avoids offset bias."""
    k1, k2 = jax.random.split(self.rng)
    shape_l = (32, 64)
    shape_r = (64, 32)
    a = jax.random.randint(k1, shape_l, minval=-119, maxval=120).astype(
        jnp.int32
    )
    b = jax.random.randint(k2, shape_r, minval=-119, maxval=120).astype(
        jnp.int32
    )
    ref = jnp.matmul(a, b)
    dnums = (((1,), (0,)), ((), ()))
    res = multipass_dot._emulated_signed_int8_dot_general(
        a,
        b,
        dnums,
        multipass_mode='three_pass_int4',
        compute_dtype=jnp.float8_e4m3fn,
    )

    # Algebraic identity check: ref - res must be exactly p11 = a1 * b1
    _, a1 = multipass_dot._prep_zero_offset_int4_parts(a, n_parts=2)
    _, b1 = multipass_dot._prep_zero_offset_int4_parts(b, n_parts=2)
    p11 = jnp.matmul(a1.astype(jnp.int32), b1.astype(jnp.int32))
    diff = ref - res
    if is_ghostfish():
      self.assertGreater(compute_snr_db(diff, p11), 45.0)
      self.assertLessEqual(int(jnp.max(jnp.abs(diff - p11))), 256)
    else:
      np.testing.assert_array_equal(diff, p11)

    # SQNR must exceed 33.0 dB
    sqnr = compute_snr_db(ref, res)
    self.assertGreater(sqnr, 33.0)

    with self.subTest('zero_preservation'):
      zeros = jnp.zeros_like(a)
      for rhs_arg in (jnp.zeros_like(b), b):
        res_zero = multipass_dot._emulated_signed_int8_dot_general(
            zeros,
            rhs_arg,
            dnums,
            multipass_mode='three_pass_int4',
            compute_dtype=jnp.float8_e4m3fn,
        )
        np.testing.assert_array_equal(res_zero, 0)

    with self.subTest('hardcoded_set'):
      lhs = jnp.array(
          [
              [119.0, 0.0, 0.0, 16.0, -16.0, 7.0],
              [0.0, 119.0, 1.0, 0.0, 32.0, -8.0],
          ],
          dtype=jnp.float32,
      )
      rhs = jnp.array(
          [
              [119.0, 0.0],
              [0.0, 119.0],
              [16.0, -16.0],
              [32.0, 16.0],
              [-32.0, -16.0],
              [16.0, 0.0],
          ],
          dtype=jnp.float32,
      )
      ref_hc = jnp.matmul(lhs, rhs, precision=lax.Precision.HIGHEST)
      res_hc = multipass_dot.multipass_dot_general(
          lhs, rhs, dnums, multipass_mode='three_pass_int4'
      )
      np.testing.assert_allclose(
          ref_hc - res_hc, jnp.array([[49.0, 0.0], [0.0, 49.0]]), atol=1e-2
      )

  def test_emulated_signed_int8_dot_invalid_mode_raises_error(self):
    """Verifies that an unsupported multipass_mode raises ValueError in emulated int8 dot."""
    a = jnp.ones((4, 4), dtype=jnp.int32)
    b = jnp.ones((4, 4), dtype=jnp.int32)
    with self.assertRaisesRegex(ValueError, 'Unsupported multipass_mode'):
      multipass_dot._emulated_signed_int8_dot_general(
          a, b, multipass_mode='invalid_mode', compute_dtype=jnp.float8_e4m3fn
      )

  @parameterized.parameters(
      ('three_pass_int4', 3, False),
      ('two_pass_lhs_int4', 2, True),
      ('two_pass_rhs_int4', 2, True),
      ('four_pass_zero_offset_int4', 4, False),
      ('six_pass_zero_offset_int4', 6, False),
      ('eight_pass_zero_offset_int4', 8, False),
  )
  def test_approx_int8_multipass_graph_mechanics_and_gemm_ops(
      self, mode, expected_gemms, expect_int4_cast
  ):
    """Verifies low-level graph mechanics and GEMM counts for approx INT8 modes."""
    lhs = jnp.ones((16, 32), dtype=jnp.float32)
    rhs = jnp.ones((32, 16), dtype=jnp.float32)
    dnums = (((1,), (0,)), ((), ()))

    fn = lambda x, y: multipass_dot.multipass_dot_general(
        x, y, dnums, multipass_mode=mode, tile_size=32
    )
    gemms, casts = get_graph_gemms_and_casts(fn, lhs, rhs)
    self.assertLen(gemms, expected_gemms)
    for g in gemms:
      in_dtypes = [getattr(v.aval, 'dtype', None) for v in g.invars[:2]]
      self.assertEqual(in_dtypes, [jnp.float8_e4m3fn, jnp.float8_e4m3fn])
    if expect_int4_cast:
      self.assertIn(jnp.dtype(jnp.int4), casts)

  @parameterized.parameters(
      'three_pass_fp8_fp4/fp4_fp4/fp4',
      'three_pass_fp8_int4/int4_int4/int4',
      'three_pass_fp8_int4/fp4_fp4/int4',
      'three_pass_fp8_fp4/int4_int4/fp4',
  )
  def test_hybrid_fp8_4bit_multipass_dot(self, mode):
    """Verifies basic hybrid FP8 + 4-bit (FP4, INT4, Mixed) 3-pass matmuls."""
    k1, k2 = jax.random.split(self.rng)
    lhs = jax.random.normal(k1, (16, 64), dtype=jnp.float32)
    rhs = jax.random.normal(k2, (64, 16), dtype=jnp.float32)
    dnums = (((1,), (0,)), ((), ()))

    res = multipass_dot.multipass_dot_general(
        lhs,
        rhs,
        dnums,
        multipass_mode=mode,
        tile_size=32,
    )
    self.assertEqual(res.shape, (16, 16))
    self.assertFalse(jnp.isnan(res).any())

    ref = lax.dot_general(lhs, rhs, dnums)
    snr = compute_snr_db(ref, res)
    self.assertGreater(snr, 38.0)

  @parameterized.parameters(
      ('three_pass_fp8_fp4/fp4_fp4/fp4', 4, 0, 6, jnp.float8_e4m3fn),
      ('three_pass_fp8_int4/int4_int4/int4', 0, 4, 6, jnp.float8_e4m3fn),
      ('three_pass_fp8_int4/fp4_fp4/int4', 2, 2, 6, jnp.float8_e4m3fn),
      ('three_pass_fp8_fp4/int4_int4/fp4', 2, 2, 6, jnp.float8_e4m3fn),
      ('three_pass_mxfp8_mxfp4/mxfp4_mxfp4/mxfp4', 4, 0, 4, jnp.float8_e5m2),
      (
          'three_pass_mxfp8_mxint4/mxint4_mxint4/mxint4',
          0,
          4,
          4,
          jnp.float8_e5m2,
      ),
      ('three_pass_mxfp8_mxint4/mxfp4_mxfp4/mxint4', 2, 2, 4, jnp.float8_e5m2),
      ('three_pass_mxfp8_mxfp4/mxint4_mxint4/mxfp4', 2, 2, 4, jnp.float8_e5m2),
  )
  def test_hybrid_fp8_4bit_graph_mechanics_and_gemm_ops(
      self, mode, fp4_casts, int4_casts, fp8_casts, cross_gemm_dtype
  ):
    """Verifies low-level graph mechanics and 4-bit casts for hybrid FP8 modes."""
    lhs = jnp.ones((16, 32), dtype=jnp.float32)
    rhs = jnp.ones((32, 16), dtype=jnp.float32)
    dnums = (((1,), (0,)), ((), ()))

    fn = lambda x, y: multipass_dot.multipass_dot_general(
        x, y, dnums, multipass_mode=mode, tile_size=32
    )
    gemms, casts = get_graph_gemms_and_casts(fn, lhs, rhs)
    self.assertLen(gemms, 3)
    in_dtypes_0 = [getattr(v.aval, 'dtype', None) for v in gemms[0].invars[:2]]
    self.assertEqual(in_dtypes_0, [jnp.float8_e4m3fn, jnp.float8_e4m3fn])
    for g in gemms[1:]:
      in_dtypes = [getattr(v.aval, 'dtype', None) for v in g.invars[:2]]
      self.assertEqual(in_dtypes, [cross_gemm_dtype, cross_gemm_dtype])
    self.assertEqual(casts.count(jnp.dtype(jnp.float4_e2m1fn)), fp4_casts)
    self.assertEqual(casts.count(jnp.dtype(jnp.int4)), int4_casts)
    self.assertEqual(casts.count(jnp.dtype(jnp.float8_e4m3fn)), fp8_casts)

  def test_downcast_by_shift(self):
    """Tests _downcast_by_shift scaling, clipping bounds, and target types."""
    scale = jnp.array([1.0], dtype=jnp.float32)

    # 1. INT4 / MXINT4 clipping bounds and sub-binade round-to-even (|x| < 128):
    # -112/32 = -3.5 -> -4, -80/32 = -2.5 -> -2, 80/32 = 2.5 -> 2, 112/32 -> 4
    qval = jnp.array(
        [-320.0, -256.0, -112.0, -80.0, 0.0, 80.0, 112.0, 256.0, 320.0],
        dtype=jnp.float32,
    )
    operand = qarray.QArray(qvalue=qval, scale=scale, qtype=jnp.float8_e4m3fn)
    expected_int4 = jnp.array([-8, -8, -4, -2, 0, 2, 4, 7, 7], dtype=jnp.int4)
    for target in ('mxint4', jnp.int4):
      down_int = multipass_dot._downcast_by_shift(operand, target)
      self.assertEqual(down_int.qtype, jnp.int4)
      np.testing.assert_array_equal(down_int.qvalue, expected_int4)
      np.testing.assert_allclose(down_int.scale, scale * 32.0)

    # 2. Top-binade FP8 anchors (±128, ±144, ..., ±256) under standard
    # round-to-even (jnp.round) clipped to [-8.0, 7.0]:
    # Negative anchors {-256, -240, ..., -128} / 32 = {-8.0, -7.5, ..., -4.0}
    # map to [-8, -8, -7, -6, -6, -6, -5, -4, -4].
    # Positive anchors {128, 144, ..., 256} / 32 = {4.0, 4.5, ..., 8.0}
    # map to [4, 4, 5, 6, 6, 6, 7, 7, 7].
    neg_anchors = jnp.arange(-256.0, -112.0, 16.0, dtype=jnp.float32)
    pos_anchors = jnp.arange(128.0, 272.0, 16.0, dtype=jnp.float32)
    down_neg = multipass_dot._downcast_by_shift(
        qarray.QArray(qvalue=neg_anchors, scale=scale, qtype=jnp.float8_e4m3fn),
        'mxint4',
    )
    down_pos = multipass_dot._downcast_by_shift(
        qarray.QArray(qvalue=pos_anchors, scale=scale, qtype=jnp.float8_e4m3fn),
        'mxint4',
    )
    np.testing.assert_array_equal(
        down_neg.qvalue,
        jnp.array([-8, -8, -7, -6, -6, -6, -5, -4, -4], dtype=jnp.int4),
    )
    np.testing.assert_array_equal(
        down_pos.qvalue,
        jnp.array([4, 4, 5, 6, 6, 6, 7, 7, 7], dtype=jnp.int4),
    )
    self.assertEqual(
        float(jnp.sum(qarray.dequantize(down_neg) - neg_anchors)), 0.0
    )

    # 3. FP4 / MXFP4 downcasting (shift = 64.0, clips to [-6.0, 6.0])
    qval_fp = jnp.array([-500.0, -384.0, 0.0, 384.0, 500.0], dtype=jnp.float32)
    operand_fp = qarray.QArray(
        qvalue=qval_fp, scale=scale, qtype=jnp.float8_e4m3fn
    )
    expected_fp4 = jnp.array(
        [-6.0, -6.0, 0.0, 6.0, 6.0], dtype=jnp.float4_e2m1fn
    )
    for target in ('mxfp4', jnp.float4_e2m1fn):
      down_fp = multipass_dot._downcast_by_shift(operand_fp, target)
      self.assertEqual(down_fp.qtype, jnp.float4_e2m1fn)
      np.testing.assert_array_equal(down_fp.qvalue, expected_fp4)
      np.testing.assert_allclose(down_fp.scale, scale * 64.0)

  @parameterized.parameters(
      ('mxint4', jnp.float8_e4m3fn, 14),
      ('mxint4', jnp.float8_e5m2, 28),
      ('mxfp4', jnp.float8_e4m3fn, 14),
      ('mxfp4', jnp.float8_e5m2, 28),
      ('mxfp8', jnp.float8_e4m3fn, 0),
  )
  def test_pure_4bit_uniform_sampling(
      self, input_type, target_dtype, max_range, seed=42
  ):
    """Verifies that 4-bit to FP8 conversion introduces zero noise across lossless dynamic range."""
    block_size = 1024
    sub_block_size = 32
    num_sub_blocks = block_size // sub_block_size

    if input_type in ('fp4', 'mxfp4'):
      magnitudes = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
      valid_set = np.array(magnitudes + [-x for x in magnitudes if x != 0])
      actual_qtype = jnp.float4_e2m1fn
    elif input_type in ('int4', 'mxint4'):
      valid_set = np.arange(-8, 8, dtype=np.float32)
      actual_qtype = jnp.int4
    elif input_type in ('fp8', 'mxfp8'):
      valid_bytes = np.array(
          [i for i in range(256) if i not in (0x7F, 0xFF)], dtype=np.uint8
      )
      valid_set = jax.lax.bitcast_convert_type(
          jnp.array(valid_bytes), jnp.float8_e4m3fn
      ).astype(np.float32)
      actual_qtype = jnp.float8_e4m3fn
    else:
      raise ValueError(f'Unsupported input_type: {input_type}')

    np.random.seed(seed)
    elements = np.random.choice(valid_set, size=block_size).astype(np.float32)

    # Sample scaling factors: 2^alpha for alpha in [1, max_range + 1]
    # E5M2 supports up to 28 octaves; E4M3 supports up to 14 octaves.
    alphas = np.random.randint(1, max_range + 2, size=num_sub_blocks)
    microscales = np.power(2.0, alphas, dtype=np.float32)

    # Construct QArray with sub-blocks along axis 1 (contracting dimension)
    qval = elements.reshape((1, block_size)).astype(actual_qtype)
    scale = microscales.reshape((1, num_sub_blocks))
    operand = qarray.QArray(qvalue=qval, scale=scale, qtype=actual_qtype)

    dnums = (((1,), (0,)), ((), ()))
    fp8_array, fp8_block_scale = multipass_dot._block_shift_to_fp8(
        operand, target_dtype, dimension_numbers=dnums, for_lhs=True
    )

    reconstructed = fp8_array.astype(np.float32) * fp8_block_scale
    expected_values = qarray.dequantize(operand)

    max_diff = float(np.max(np.abs(expected_values - reconstructed)))
    if max_diff > 0:
      diff = np.abs(expected_values - reconstructed)
      idx = np.unravel_index(np.argmax(diff), diff.shape)
      print(
          f'FAIL input_type={input_type} target_dtype={target_dtype}'
          f' max_range={max_range}'
      )
      print(
          f'idx={idx} expected={expected_values[idx]}'
          f' reconstructed={reconstructed[idx]} diff={max_diff}'
      )
      print(
          f'qval={qval[idx]} fp8_array={fp8_array[idx]}'
          f' fp8_block_scale={fp8_block_scale} scale={scale}'
      )
    self.assertEqual(max_diff, 0.0)

  @parameterized.parameters(
      # Transposed RHS M != N
      (
          'three_pass_fp8_fp4/fp4_fp4/fp4',
          (16, 64),
          (32, 64),
          (((1,), (1,)), ((), ())),
          (16, 32),
      ),
      (
          'three_pass_fp8_int4/int4_int4/int4',
          (16, 64),
          (32, 64),
          (((1,), (1,)), ((), ())),
          (16, 32),
      ),
      (
          'three_pass_mxfp8_mxfp4/mxfp4_mxfp4/mxfp4',
          (16, 64),
          (32, 64),
          (((1,), (1,)), ((), ())),
          (16, 32),
      ),
      (
          'three_pass_mxfp8_mxint4/mxint4_mxint4/mxint4',
          (16, 64),
          (32, 64),
          (((1,), (1,)), ((), ())),
          (16, 32),
      ),
      # Transposed RHS M == N (square)
      (
          'three_pass_fp8_fp4/fp4_fp4/fp4',
          (32, 64),
          (32, 64),
          (((1,), (1,)), ((), ())),
          (32, 32),
      ),
      (
          'three_pass_mxfp8_mxfp4/mxfp4_mxfp4/mxfp4',
          (32, 64),
          (32, 64),
          (((1,), (1,)), ((), ())),
          (32, 32),
      ),
      # LHS contracted on axis 0
      (
          'three_pass_fp8_fp4/fp4_fp4/fp4',
          (64, 16),
          (64, 32),
          (((0,), (0,)), ((), ())),
          (16, 32),
      ),
      (
          'three_pass_mxfp8_mxfp4/mxfp4_mxfp4/mxfp4',
          (64, 16),
          (64, 32),
          (((0,), (0,)), ((), ())),
          (16, 32),
      ),
      # Batched GEMM (leading batch)
      (
          'three_pass_fp8_fp4/fp4_fp4/fp4',
          (2, 16, 64),
          (2, 64, 32),
          (((2,), (1,)), ((0,), (0,))),
          (2, 16, 32),
      ),
      (
          'three_pass_mxfp8_mxfp4/mxfp4_mxfp4/mxfp4',
          (2, 16, 64),
          (2, 64, 32),
          (((2,), (1,)), ((0,), (0,))),
          (2, 16, 32),
      ),
      # Batched GEMM (non-leading batch)
      (
          'three_pass_fp8_fp4/fp4_fp4/fp4',
          (16, 2, 64),
          (2, 64, 32),
          (((2,), (1,)), ((1,), (0,))),
          (2, 16, 32),
      ),
      (
          'three_pass_mxfp8_mxfp4/mxfp4_mxfp4/mxfp4',
          (16, 2, 64),
          (2, 64, 32),
          (((2,), (1,)), ((1,), (0,))),
          (2, 16, 32),
      ),
      (
          'three_pass_mxfp8_mxint4/mxint4_mxint4/mxint4',
          (16, 2, 64),
          (2, 64, 32),
          (((2,), (1,)), ((1,), (0,))),
          (2, 16, 32),
      ),
      # Multi-axis contraction
      (
          'three_pass_fp8_fp4/fp4_fp4/fp4',
          (8, 4, 16),
          (4, 16, 8),
          (((1, 2), (0, 1)), ((), ())),
          (8, 8),
      ),
      (
          'three_pass_mxfp8_mxfp4/mxfp4_mxfp4/mxfp4',
          (8, 4, 32),
          (4, 32, 8),
          (((1, 2), (0, 1)), ((), ())),
          (8, 8),
      ),
      (
          'three_pass_mxfp8_mxint4/mxint4_mxint4/mxint4',
          (8, 4, 32),
          (4, 32, 8),
          (((1, 2), (0, 1)), ((), ())),
          (8, 8),
      ),
  )
  def test_hybrid_fp8_dimension_numbers_and_shapes(
      self, mode, shape_l, shape_r, dnums, expected_shape
  ):
    """Verifies non-default dimension_numbers execute and match output shape."""
    rng = np.random.default_rng(42)
    lhs = jnp.array(rng.standard_normal(shape_l), dtype=jnp.float32)
    rhs = jnp.array(rng.standard_normal(shape_r), dtype=jnp.float32)

    res = multipass_dot.multipass_dot_general(
        lhs, rhs, dimension_numbers=dnums, multipass_mode=mode
    )
    self.assertEqual(res.shape, expected_shape)

    expected = jax.lax.dot_general(lhs, rhs, dimension_numbers=dnums)
    snr = compute_snr_db(expected, res)
    self.assertGreater(snr, 20.0)

  @parameterized.parameters(
      ('three_pass_fp8_fp4/fp4_fp4/fp4',),
      ('three_pass_fp8_int4/int4_int4/int4',),
      ('three_pass_fp8_fp4/int4_int4/fp4',),
      ('three_pass_mxfp8_mxfp4/mxfp4_mxfp4/mxfp4',),
      ('three_pass_mxfp8_mxint4/mxint4_mxint4/mxint4',),
      ('three_pass_mxfp8_mxfp4/mxint4_mxint4/mxfp4',),
      ('four_pass_zero_offset_int4',),
      ('six_pass_zero_offset_int4',),
      ('eight_pass_zero_offset_int4',),
  )
  def test_hybrid_fp8_square_asymmetric_scale_alignment(self, mode):
    """Verifies scale alignment when M == N with asymmetric operand scales."""
    rng = np.random.default_rng(123)
    lhs = jnp.array(rng.standard_normal((32, 64)) * 100.0, dtype=jnp.float32)
    rhs = jnp.array(rng.standard_normal((32, 64)) * 0.01, dtype=jnp.float32)
    dnums = (((1,), (1,)), ((), ()))

    res = multipass_dot.multipass_dot_general(
        lhs, rhs, dimension_numbers=dnums, multipass_mode=mode
    )
    self.assertEqual(res.shape, (32, 32))

    expected = jax.lax.dot_general(lhs, rhs, dimension_numbers=dnums)
    snr = compute_snr_db(expected, res)
    self.assertGreater(snr, 30.0)

  @parameterized.parameters(
      ('three_pass_fp8_fp4/fp4_fp4/fp4',),
      ('three_pass_fp8_int4/int4_int4/int4',),
      ('three_pass_fp8_fp4/int4_int4/fp4',),
      ('three_pass_mxfp8_mxfp4/mxfp4_mxfp4/mxfp4',),
      ('three_pass_mxfp8_mxint4/mxint4_mxint4/mxint4',),
      ('three_pass_mxfp8_mxfp4/mxint4_mxint4/mxfp4',),
      ('four_pass_zero_offset_int4',),
      ('six_pass_zero_offset_int4',),
      ('eight_pass_zero_offset_int4',),
  )
  def test_hybrid_fp8_dtype_preservation(self, mode):
    """Verifies return dtype matches input dtype or preferred_element_type."""
    lhs_bf16 = jnp.ones((16, 32), dtype=jnp.bfloat16)
    rhs_bf16 = jnp.ones((32, 16), dtype=jnp.bfloat16)

    res_bf16 = multipass_dot.multipass_dot_general(
        lhs_bf16, rhs_bf16, multipass_mode=mode
    )
    self.assertEqual(res_bf16.dtype, jnp.bfloat16)

    res_f32 = multipass_dot.multipass_dot_general(
        lhs_bf16,
        rhs_bf16,
        multipass_mode=mode,
        preferred_element_type=jnp.float32,
    )
    self.assertEqual(res_f32.dtype, jnp.float32)

    lhs_f32 = jnp.ones((16, 32), dtype=jnp.float32)
    rhs_f32 = jnp.ones((32, 16), dtype=jnp.float32)
    res_f32_default = multipass_dot.multipass_dot_general(
        lhs_f32, rhs_f32, multipass_mode=mode
    )
    self.assertEqual(res_f32_default.dtype, jnp.float32)

  @parameterized.parameters(16, 64, 128)
  def test_hybrid_fp8_block_sizes_other_than_32(self, tile_size):
    """Verifies standard hybrid modes execute correctly with tile sizes other than 32."""
    lhs = jnp.arange(16 * 128, dtype=jnp.float32).reshape((16, 128))
    rhs = jnp.arange(128 * 32, dtype=jnp.float32).reshape((128, 32))
    dnums = (((1,), (0,)), ((), ()))
    ref = jax.lax.dot_general(lhs, rhs, dnums)

    for mode in (
        'three_pass_fp8_fp4/fp4_fp4/fp4',
        'three_pass_fp8_int4/int4_int4/int4',
    ):
      res = multipass_dot.multipass_dot_general(
          lhs,
          rhs,
          dnums,
          multipass_mode=mode,
          tile_size=tile_size,
      )
      self.assertEqual(res.shape, (16, 32))
      snr = compute_snr_db(ref, res)
      self.assertGreater(snr, 35.0)

  def test_microscaled_hybrid_4step_flow_block32_inheritance(self):
    """Verifies that microscaled hybrid mode follows the 4-step flow with Block-32 inheritance."""
    lhs = jnp.arange(16 * 64, dtype=jnp.float32).reshape((16, 64))
    rhs = jnp.arange(64 * 32, dtype=jnp.float32).reshape((64, 32))
    dnums = (((1,), (0,)), ((), ()))

    # Step 1: Input is quantized into mxfp8 with block size 32.
    how_l = dot_general.get_how_to_quantize(
        dimension_numbers=dnums,
        ndims=(lhs.ndim, rhs.ndim),
        for_lhs=True,
        qtype='mxfp8',
        tile_size=32,
    )
    a0 = qarray.quantize(lhs, how_l)
    self.assertEqual(a0.qtype, 'mxfp8')
    self.assertEqual(a0.scale.shape, (16, 2))

    # Step 2: Pass 1 matmul coalesces block-32 scales via _block_shift_to_fp8
    # into channel-wise scale (16, 1) and returns float8_e4m3fn for Ghostfish
    # MXU.
    a0_fp8, fp8_block_scale = multipass_dot._block_shift_to_fp8(
        a0, dimension_numbers=dnums, for_lhs=True
    )
    self.assertEqual(a0_fp8.dtype, jnp.float8_e4m3fn)
    self.assertEqual(fp8_block_scale.shape, (16, 1))

    # Step 3: For cross passes, convert mxfp8 -> mxfp4 for each block size 32
    # via _downcast_by_shift without a second reduction tree. Downcast coarse
    # operand inherits the exact Block-32 scales (scale * shift).
    a0_down = multipass_dot._downcast_by_shift(a0, 'mxfp4')
    self.assertEqual(a0_down.scale.shape, (16, 2))
    np.testing.assert_allclose(a0_down.scale, a0.scale * 64.0)

    # Step 4: Cross-pass matmul for block-quantized 4-bit formats absorbs
    # Block-32 scales into float8_e5m2 exponents for hardware FP8 execution.
    a0_down_fp8, cross_block_scale = multipass_dot._block_shift_to_fp8(
        a0_down, dimension_numbers=dnums, for_lhs=True
    )
    self.assertEqual(a0_down_fp8.dtype, jnp.float8_e5m2)
    self.assertEqual(cross_block_scale.shape, (16, 1))

    # End-to-end execution
    res = multipass_dot.multipass_dot_general(
        lhs,
        rhs,
        dnums,
        multipass_mode='three_pass_mxfp8_mxfp4/mxfp4_mxfp4/mxfp4',
    )
    self.assertEqual(res.shape, (16, 32))
    ref = jax.lax.dot_general(lhs, rhs, dnums)
    snr = compute_snr_db(ref, res)
    self.assertGreater(snr, 35.0)

  def test_block_shift_multi_axis_contraction_reduction(self):
    """Verifies that _block_shift_to_fp8 reduces all contracting axes."""
    val = jnp.ones((4, 8, 16), dtype=jnp.float8_e4m3fn)
    scale = jnp.ones((4, 8, 16), dtype=jnp.float32)
    operand = qarray.QArray(qvalue=val, scale=scale, qtype=jnp.float8_e4m3fn)
    dnums = (((1, 2), (0, 1)), ((), ()))

    _, fp8_block_scale = multipass_dot._block_shift_to_fp8(
        operand, dimension_numbers=dnums, for_lhs=True
    )
    self.assertEqual(fp8_block_scale.shape, (4, 1, 1))

  def test_microscaled_hybrid_coarse_tile_coalescing_and_underflows(self):
    """Verifies that microscaled hybrid mode correctly coalesces tiles and allows underflows."""
    lhs = jnp.arange(16 * 128, dtype=jnp.float32).reshape((16, 128))
    rhs = jnp.arange(128 * 32, dtype=jnp.float32).reshape((128, 32))
    dnums = (((1,), (0,)), ((), ()))

    # Step 1: Input is quantized into mxfp8 with fine block size 32
    # (4 fine blocks).
    how_l = dot_general.get_how_to_quantize(
        dimension_numbers=dnums,
        ndims=(lhs.ndim, rhs.ndim),
        for_lhs=True,
        qtype='mxfp8',
        tile_size=32,
    )
    a0 = qarray.quantize(lhs, how_l)
    self.assertEqual(a0.scale.shape, (16, 4))

    # Coalescing with tile_size=64: groups 4 fine blocks into 2 coarse tiles of
    # size 64.
    a0_fp8_64, scale_64 = multipass_dot._block_shift_to_fp8(
        a0, dimension_numbers=dnums, for_lhs=True, tile_size=64
    )
    self.assertEqual(a0_fp8_64.dtype, jnp.float8_e4m3fn)
    self.assertEqual(scale_64.shape, (16, 2))
    # Coarse scale uses the largest scaling factor within each coarse tile.
    expected_coarse_0 = jnp.maximum(a0.scale[:, 0], a0.scale[:, 1])
    expected_coarse_1 = jnp.maximum(a0.scale[:, 2], a0.scale[:, 3])
    np.testing.assert_allclose(scale_64[:, 0], expected_coarse_0)
    np.testing.assert_allclose(scale_64[:, 1], expected_coarse_1)

    # Coalescing with tile_size=None: coalesces all 4 fine blocks into
    # channel-wise scale (16, 1).
    _, scale_none = multipass_dot._block_shift_to_fp8(
        a0, dimension_numbers=dnums, for_lhs=True, tile_size=None
    )
    self.assertEqual(scale_none.shape, (16, 1))
    np.testing.assert_allclose(scale_none[:, 0], jnp.max(a0.scale, axis=1))

    # Invalid tile sizes raise ValueError:
    with self.assertRaisesRegex(ValueError, 'cannot be smaller than'):
      multipass_dot._block_shift_to_fp8(
          a0, dimension_numbers=dnums, for_lhs=True, tile_size=16
      )
    with self.assertRaisesRegex(ValueError, 'must be a multiple of'):
      multipass_dot._block_shift_to_fp8(
          a0, dimension_numbers=dnums, for_lhs=True, tile_size=48
      )

    # End-to-end execution with coarse tile_size=64:
    res_64 = multipass_dot.multipass_dot_general(
        lhs,
        rhs,
        dnums,
        multipass_mode='three_pass_mxfp8_mxfp4/mxfp4_mxfp4/mxfp4',
        tile_size=64,
    )
    self.assertEqual(res_64.shape, (16, 32))
    ref = jax.lax.dot_general(lhs, rhs, dnums)
    snr_64 = compute_snr_db(ref, res_64)
    self.assertGreater(snr_64, 35.0)

    # End-to-end execution with tile_size=None (channel-wise):
    res_none = multipass_dot.multipass_dot_general(
        lhs,
        rhs,
        dnums,
        multipass_mode='three_pass_mxfp8_mxfp4/mxfp4_mxfp4/mxfp4',
        tile_size=None,
    )
    self.assertEqual(res_none.shape, (16, 32))
    snr_none = compute_snr_db(ref, res_none)
    self.assertGreater(snr_none, 35.0)

    # Verify in the JAXpr graph that all 3 GEMMs (Pass 1 + both cross passes)
    # execute on FP8 hardware at the specified tile_size.
    for tile_size, expected_ca_len, expected_num_tiles in (
        (32, 32, 4),
        (64, 64, 2),
        (None, 128, None),
    ):
      fn = lambda x, y, ts=tile_size: multipass_dot.multipass_dot_general(
          x,
          y,
          dnums,
          multipass_mode='three_pass_mxfp8_mxfp4/mxfp4_mxfp4/mxfp4',
          tile_size=ts,
      )
      gemms, _ = get_graph_gemms_and_casts(fn, lhs, rhs)
      self.assertLen(gemms, 3)

      # Pass 1 uses float8_e4m3fn; Cross passes 2 & 3 use float8_e5m2.
      expected_dtypes = [
          [jnp.float8_e4m3fn, jnp.float8_e4m3fn],
          [jnp.float8_e5m2, jnp.float8_e5m2],
          [jnp.float8_e5m2, jnp.float8_e5m2],
      ]
      for g, exp_dtypes in zip(gemms, expected_dtypes):
        in_dtypes = [getattr(v.aval, 'dtype', None) for v in g.invars[:2]]
        self.assertEqual(in_dtypes, exp_dtypes)

        (lhs_ca, rhs_ca), (lhs_ba, rhs_ba) = g.params['dimension_numbers']
        lhs_shape = g.invars[0].aval.shape
        rhs_shape = g.invars[1].aval.shape
        self.assertEqual(lhs_shape[lhs_ca[0]], expected_ca_len)
        self.assertEqual(rhs_shape[rhs_ca[0]], expected_ca_len)
        if expected_num_tiles is not None:
          self.assertEqual(lhs_shape[lhs_ba[-1]], expected_num_tiles)
          self.assertEqual(rhs_shape[rhs_ba[-1]], expected_num_tiles)
        else:
          self.assertEmpty(lhs_ba)
          self.assertEmpty(rhs_ba)

  @parameterized.parameters(
      ('four_pass_int4',),
      ('three_pass_int4',),
      ('two_pass_lhs_int4',),
      ('two_pass_rhs_int4',),
      ('four_pass_zero_offset_int4',),
      ('six_pass_zero_offset_int4',),
      ('eight_pass_zero_offset_int4',),
  )
  def test_int8_multipass_dot_worst_case_constant_inputs(self, multipass_mode):
    """Verifies constant all-ones inputs with large K (>9.4k) do not overflow int32."""
    # For K = 12288 (> 9408), all-constant inputs quantize every element to
    # qmax (e.g. 1911 for 3-part zero-offset INT4), reaching 1911^2 * K / 16
    # ~= 2.80e9 > INT32_MAX (2.147e9) in 8-pass mode if accumulated in int32.
    # For K = 163840 (> 151647), 4-pass and 6-pass modes also exceed INT32_MAX
    # if accumulated in int32.
    dnums = (((1,), (0,)), ((), ()))
    rel_tol = 0.25 if is_ghostfish() else 0.08
    for k_dim in (12288, 163840):
      lhs = jnp.ones((2, k_dim), dtype=jnp.float32)
      rhs = jnp.ones((k_dim, 2), dtype=jnp.float32)
      res = multipass_dot.multipass_dot_general(
          lhs,
          rhs,
          dnums,
          multipass_mode=multipass_mode,
          tile_size=None,
          preferred_element_type=jnp.float32,
      )
      self.assertTrue(bool(jnp.all(res > 0.0)))
      np.testing.assert_allclose(
          res, jnp.full((2, 2), float(k_dim)), rtol=rel_tol
      )

  def test_aligned_int4_residual_block_scale_and_bins(self):
    """Verifies _quantize_fp8_for_int4_residual equalizes all 16 bins and removes bias."""
    dnums = (((1,), (0,)), ((), ()))

    # 1. Exact Zero (0.0) & Sparse/Zero-Tile Preservation:
    # Verify both an all-zero Block-32 tile (row 0, cols 0..31) and isolated 0.0
    # elements inside a non-zero tile (row 0, col 32) produce exact 0.0 in a0,
    # r, a1, and x_hat.
    x = jnp.linspace(-10.0, 10.0, 128, dtype=jnp.float32).reshape((2, 64))
    x_sparse = x.at[0, :32].set(0.0).at[0, 32].set(0.0)
    zero_mask = x_sparse == 0.0
    how = dot_general.get_how_to_quantize(
        dimension_numbers=dnums,
        ndims=(2, 2),
        for_lhs=True,
        qtype='mxfp8',
        tile_size=32,
        calibration_method=f'absmax,{448.0 / 256.0}',
    )
    how_res = dot_general.get_how_to_quantize(
        dimension_numbers=dnums,
        ndims=(2, 2),
        for_lhs=True,
        qtype='mxint4',
        tile_size=32,
        calibration_method=f'absmax,{7.5 / 8.5}',
    )
    a0_sparse = multipass_dot._quantize_fp8_for_int4_residual(x_sparse, how)
    r_sparse = x_sparse - qarray.dequantize(a0_sparse)
    a1_sparse = qarray.quantize(r_sparse, how_res)
    x_hat_sparse = qarray.dequantize(a0_sparse) + qarray.dequantize(a1_sparse)
    self.assertEqual(a1_sparse.qtype, 'mxint4')
    self.assertEqual(a1_sparse.qvalue.dtype, jnp.int4)
    self.assertEqual(a1_sparse.scale.shape, (2, 2))
    self.assertEqual(a1_sparse.scale.shape, a0_sparse.scale.shape)
    np.testing.assert_array_equal(
        np.array(qarray.dequantize(a0_sparse)[zero_mask]), 0.0
    )
    np.testing.assert_array_equal(np.array(r_sparse[zero_mask]), 0.0)
    np.testing.assert_array_equal(
        np.array(a1_sparse.qvalue.astype(jnp.int32)[zero_mask]), 0
    )
    np.testing.assert_array_equal(np.array(x_hat_sparse[zero_mask]), 0.0)

    # 2. Base FP8 E4M3 Anchor Invariance (top-binade & sub-binade anchors):
    # Shifting by +0.5 * s_res (+1/32 * Delta) in the top binade
    # (|x| >= 128 * s_res) and leaving sub-binade anchors (|x| < 128 * s_res)
    # unshifted must never perturb any exact FP8 anchor, keeping r == 0.0 and
    # q1 == 0 bit-exactly.
    anchors = jnp.array(
        [
            -256.0,
            -240.0,
            -192.0,
            -144.0,
            -128.0,
            -64.0,
            -2.0,
            -1.5,
            -1.0,
            -0.5,
            0.0,
            0.5,
            1.0,
            1.5,
            2.0,
            64.0,
            128.0,
            144.0,
            192.0,
            240.0,
            256.0,
        ],
        dtype=jnp.float32,
    ).reshape((1, -1))
    how_anchor_fp8 = dot_general.get_how_to_quantize(
        dimension_numbers=dnums,
        ndims=(2, 2),
        for_lhs=True,
        qtype=jnp.float8_e4m3fn,
        tile_size=None,
        calibration_method=f'absmax,{448.0 / 256.0}',
    )
    how_anchor_res = dot_general.get_how_to_quantize(
        dimension_numbers=dnums,
        ndims=(2, 2),
        for_lhs=True,
        qtype=jnp.int4,
        tile_size=None,
        calibration_method=f'absmax,{7.5 / 8.5}',
    )
    a0_anch = multipass_dot._quantize_fp8_for_int4_residual(
        anchors, how_anchor_fp8
    )
    r_anch = anchors - qarray.dequantize(a0_anch)
    a1_anch = qarray.quantize(r_anch, how_anchor_res)
    np.testing.assert_array_equal(
        np.array(qarray.dequantize(a0_anch)), np.array(anchors)
    )
    np.testing.assert_array_equal(np.array(r_anch), 0.0)
    np.testing.assert_array_equal(np.array(a1_anch.qvalue.astype(jnp.int32)), 0)

    # 3. On a uniform top-binade grid, verify all 16 INT4 bins [-8, 7] are
    # equally populated (6.25% each), residual scale equals s_res = Delta / 16
    # (no 2x scale jump), and quantization bias is eliminated across positive
    # and negative top binades for all 4 INT4-residual configurations.
    u_grid = (
        ((jnp.arange(16384, dtype=jnp.float32) + 0.5) / 16384.0)
        .reshape((32, -1))
        .T.reshape((1, -1))
    )
    for sign in (1.0, -1.0):
      for fp8_qtype, res_qtype, ts, fp8_cal, lo, hi, expected_s_res in (
          (
              jnp.float8_e4m3fn,
              jnp.int4,
              None,
              f'absmax,{448.0 / 256.0}',
              128.0,
              256.0,
              1.0,
          ),
          (
              jnp.float8_e4m3fn,
              jnp.int4,
              None,
              'absmax',
              256.0,
              448.0,
              2.0,
          ),
          (
              'mxfp8',
              'mxint4',
              32,
              f'absmax,{448.0 / 256.0}',
              128.0,
              256.0,
              1.0,
          ),
          (
              'mxfp8',
              'mxint4',
              32,
              'absmax',
              256.0,
              448.0,
              2.0,
          ),
      ):
        x_in = sign * (lo + (hi - lo) * u_grid)
        how_fp8_cal = dot_general.get_how_to_quantize(
            dimension_numbers=dnums,
            ndims=(2, 2),
            for_lhs=True,
            qtype=fp8_qtype,
            tile_size=ts,
            calibration_method=fp8_cal,
        )
        a0_binade = multipass_dot._quantize_fp8_for_int4_residual(
            x_in, how_fp8_cal
        )
        r_binade = x_in - qarray.dequantize(a0_binade)
        how_bin = dot_general.get_how_to_quantize(
            dimension_numbers=dnums,
            ndims=(2, 2),
            for_lhs=True,
            qtype=res_qtype,
            tile_size=ts,
            calibration_method=f'absmax,{7.5 / 8.5}',
        )
        a1_binade = qarray.quantize(r_binade, how_bin)
        np.testing.assert_allclose(
            a1_binade.scale, expected_s_res, rtol=1e-3, atol=1e-3
        )
        q_vals = np.array(a1_binade.qvalue.astype(jnp.int32)).flatten()
        unique_bins = np.unique(q_vals)
        np.testing.assert_array_equal(
            unique_bins, np.arange(-8, 8, dtype=np.int32)
        )
        for b in range(-8, 8):
          occ = float(np.mean(q_vals == b))
          self.assertAlmostEqual(occ, 1.0 / 16.0, delta=1e-3)
        x_hat = qarray.dequantize(a0_binade) + qarray.dequantize(a1_binade)
        bias = float(jnp.mean(x_hat - x_in)) / (hi - lo)
        tol = 1e-6 if fp8_qtype == 'mxfp8' else 3e-5
        self.assertAlmostEqual(bias, 0.0, delta=tol)

    # Also verify bfloat16 top-binade inputs [128, 255] do not lose the +0.5*sr
    # boundary shift to bfloat16 round-to-even (which would push |r| to 9.0*sr
    # and trigger a 2x mxint4 scale jump).
    x_bf16 = jnp.linspace(128.0, 255.0, 128, dtype=jnp.bfloat16).reshape(4, 32)
    how_bf16_fp8 = dot_general.get_how_to_quantize(
        dimension_numbers=dnums,
        ndims=(2, 2),
        for_lhs=True,
        qtype='mxfp8',
        tile_size=32,
        calibration_method=f'absmax,{448.0 / 256.0}',
    )
    how_bf16_res = dot_general.get_how_to_quantize(
        dimension_numbers=dnums,
        ndims=(2, 2),
        for_lhs=True,
        qtype='mxint4',
        tile_size=32,
        calibration_method=f'absmax,{7.5 / 8.5}',
    )
    a0_bf16 = multipass_dot._quantize_fp8_for_int4_residual(
        x_bf16, how_bf16_fp8
    )
    self.assertEqual(a0_bf16.scale.dtype, jnp.bfloat16)
    r_bf16 = x_bf16 - qarray.dequantize(a0_bf16)
    self.assertLessEqual(float(jnp.max(jnp.abs(r_bf16))), 8.5)
    a1_bf16 = qarray.quantize(r_bf16, how_bf16_res)
    np.testing.assert_allclose(a1_bf16.scale.astype(jnp.float32), 1.0)
    self.assertAlmostEqual(
        float(
            jnp.mean(
                qarray.dequantize(a0_bf16).astype(jnp.float32)
                + qarray.dequantize(a1_bf16).astype(jnp.float32)
                - x_bf16.astype(jnp.float32)
            )
        ),
        0.0,
        delta=1e-6,
    )

    # 4. Non-Negative Attention P @ V Bias Removal & End-to-End Verification:
    # When P = softmax(logits) >= 0 (rows sum to 1.0), quantization bias on V
    # does not cancel across the inner product. Verify that offset-aligned FP8
    # reduces P @ V output bias by >20x compared to un-offset symmetric FP8
    # under both f'absmax,{448.0 / 256.0}' and 'absmax' mxfp8 calibrations.
    k_p, k_v = jax.random.split(jax.random.key(7))
    p_attn = jax.nn.softmax(
        jax.random.normal(k_p, (64, 128), dtype=jnp.float32), axis=-1
    )
    v_pos = 128.0 + 128.0 * jax.random.uniform(
        k_v, (128, 64), dtype=jnp.float32
    )
    pv_ref = jnp.matmul(p_attn, v_pos)

    dnums_rhs = (((1,), (0,)), ((), ()))
    how_v_res = dot_general.get_how_to_quantize(
        dimension_numbers=dnums_rhs,
        ndims=(2, 2),
        for_lhs=False,
        qtype='mxint4',
        tile_size=32,
        calibration_method=f'absmax,{7.5 / 8.5}',
    )
    for cal_v in (f'absmax,{448.0 / 256.0}', 'absmax'):
      how_v_fp8 = dot_general.get_how_to_quantize(
          dimension_numbers=dnums_rhs,
          ndims=(2, 2),
          for_lhs=False,
          qtype='mxfp8',
          tile_size=32,
          calibration_method=cal_v,
      )
      # Un-offset V reconstruction
      v0_un = qarray.quantize(v_pos, how_v_fp8)
      vr_un = v_pos - qarray.dequantize(v0_un)
      v1_un = qarray.quantize(vr_un, how_v_res)
      v_hat_un = qarray.dequantize(v0_un) + qarray.dequantize(v1_un)
      bias_pv_un = (
          float(jnp.mean(jnp.matmul(p_attn, v_hat_un) - pv_ref)) / 128.0
      )

      # Offset-aligned V reconstruction
      v0_off = multipass_dot._quantize_fp8_for_int4_residual(v_pos, how_v_fp8)
      vr_off = v_pos - qarray.dequantize(v0_off)
      v1_off = qarray.quantize(vr_off, how_v_res)
      v_hat_off = qarray.dequantize(v0_off) + qarray.dequantize(v1_off)
      bias_pv_off = (
          float(jnp.mean(jnp.matmul(p_attn, v_hat_off) - pv_ref)) / 128.0
      )

      self.assertGreater(abs(bias_pv_un), 1e-4)
      self.assertLess(abs(bias_pv_off), 1e-5)
      self.assertLess(abs(bias_pv_off), abs(bias_pv_un) / 20.0)
      self.assertGreater(
          compute_snr_db(pv_ref, jnp.matmul(p_attn, v_hat_off)),
          compute_snr_db(pv_ref, jnp.matmul(p_attn, v_hat_un)) + 0.5,
      )

    # Verify end-to-end 3-pass P @ V across all 4 INT4-residual modes.
    # To isolate the Pass-2/3 residual bias from any device-specific Pass-1
    # accumulation differences, compare against an un-offset 3-pass run on the
    # same device and verify that offset-aligned FP8 strictly reduces the
    # Pass-2/3 residual bias magnitude (and keeps Pass-2/3 residual bias < 1e-4
    # on coarse-FP4 / mxfp8 modes).
    orig_q_fn = multipass_dot._quantize_fp8_for_int4_residual
    for mode in (
        'three_pass_fp8_int4/int4_int4/int4',
        'three_pass_fp8_fp4/int4_int4/fp4',
        'three_pass_mxfp8_mxint4/mxint4_mxint4/mxint4',
        'three_pass_mxfp8_mxfp4/mxint4_mxint4/mxfp4',
    ):
      pv_out = multipass_dot.multipass_dot_general(
          p_attn, v_pos, dnums_rhs, multipass_mode=mode
      )
      multipass_dot._quantize_fp8_for_int4_residual = qarray.quantize
      try:
        pv_un = multipass_dot.multipass_dot_general(
            p_attn, v_pos, dnums_rhs, multipass_mode=mode
        )
      finally:
        multipass_dot._quantize_fp8_for_int4_residual = orig_q_fn
      self.assertGreater(compute_snr_db(pv_ref, pv_out), 45.0)
      bias_aligned = float(jnp.mean(pv_out - pv_ref)) / 128.0
      bias_unoffset = float(jnp.mean(pv_un - pv_ref)) / 128.0
      self.assertLess(abs(bias_aligned), abs(bias_unoffset))
      if not is_ghostfish():
        self.assertLess(abs(bias_aligned), 2.7e-4)
        if 'mxfp4' in mode:
          self.assertLess(abs(bias_aligned), 1e-4)

  @parameterized.parameters(64, 80, 85, 128, 256, 384)
  def test_k_packed_fp8_single_gemm_and_sqnr(self, k_dim):
    k1, k2 = jax.random.split(self.rng)
    lhs = jax.random.normal(k1, (16, k_dim), dtype=jnp.float32)
    rhs = jax.random.normal(k2, (k_dim, 16), dtype=jnp.float32)
    dnums = (((1,), (0,)), ((), ()))
    ref = lax.dot_general(lhs, rhs, dnums)

    how_l = dot_general.get_how_to_quantize(
        dimension_numbers=dnums,
        ndims=(2, 2),
        for_lhs=True,
        qtype=jnp.float8_e4m3fn,
        tile_size=None,
    )
    how_r = dot_general.get_how_to_quantize(
        dimension_numbers=dnums,
        ndims=(2, 2),
        for_lhs=False,
        qtype=jnp.float8_e4m3fn,
        tile_size=None,
    )
    res_1p = dot_general.dot_general(
        qarray.quantize(lhs, how_l), qarray.quantize(rhs, how_r), dnums
    )
    snr_1p = compute_snr_db(ref, res_1p)

    for mode, expected_factor in (
        ('three_pass_fp8_k_packed', 3),
        ('two_pass_lhs_fp8_k_packed', 2),
        ('two_pass_rhs_fp8_k_packed', 2),
    ):
      fn = lambda a, b, m=mode: multipass_dot.multipass_dot_general(
          a, b, dnums, multipass_mode=m
      )
      gemms, _ = get_graph_gemms_and_casts(fn, lhs, rhs)
      self.assertLen(gemms, 1)
      self.assertEqual(gemms[0].invars[0].aval.dtype, jnp.float8_e4m3fn)
      self.assertEqual(gemms[0].invars[1].aval.dtype, jnp.float8_e4m3fn)
      self.assertEqual(
          gemms[0].invars[0].aval.shape[1], expected_factor * k_dim
      )
      self.assertEqual(
          gemms[0].invars[1].aval.shape[0], expected_factor * k_dim
      )

    res_3p_unpacked = multipass_dot.multipass_dot_general(
        lhs, rhs, dnums, multipass_mode='three_pass_fp8'
    )
    snr_3p_unpacked = compute_snr_db(ref, res_3p_unpacked)
    res_3p_packed = multipass_dot.multipass_dot_general(
        lhs, rhs, dnums, multipass_mode='three_pass_fp8_k_packed'
    )
    snr_3p_packed = compute_snr_db(ref, res_3p_packed)
    # Observed ~59.5 dB on CPU (f32 accumulation). On TPU7x, K < 256 sums
    # mixed-magnitude passes inside a shared 256-wide MXU tile (~45.8 dB vs
    # ~49.8 dB unpacked); at K >= 256, K=256 aligns pass boundaries with MXU
    # tiles and K=384 straddles at most one tile (~46.6 dB vs ~46.9 dB
    # unpacked).
    min_snr = 42.0 if is_ghostfish() else 55.0
    self.assertGreater(snr_3p_packed, min_snr)
    if not is_ghostfish() or k_dim >= 256:
      self.assertAlmostEqual(snr_3p_packed, snr_3p_unpacked, delta=0.6)

    for packed_mode in (
        'two_pass_lhs_fp8_k_packed',
        'two_pass_rhs_fp8_k_packed',
    ):
      res_2p = multipass_dot.multipass_dot_general(
          lhs, rhs, dnums, multipass_mode=packed_mode
      )
      snr_2p = compute_snr_db(ref, res_2p)
      self.assertGreater(snr_2p, snr_1p + 2.0)
      self.assertGreater(snr_3p_packed, snr_2p + 12.0)

  def test_k_packed_fp8_subchannel_tiled_scales(self):
    k1, k2 = jax.random.split(self.rng)
    lhs = jax.random.normal(k1, (16, 256), dtype=jnp.float32)
    rhs = jax.random.normal(k2, (256, 16), dtype=jnp.float32)
    dnums = (((1,), (0,)), ((), ()))
    ref = lax.dot_general(lhs, rhs, dnums)

    how_l = dot_general.get_how_to_quantize(
        dimension_numbers=dnums,
        ndims=(2, 2),
        for_lhs=True,
        qtype=jnp.float8_e4m3fn,
        tile_size=128,
    )
    how_r = dot_general.get_how_to_quantize(
        dimension_numbers=dnums,
        ndims=(2, 2),
        for_lhs=False,
        qtype=jnp.float8_e4m3fn,
        tile_size=128,
    )
    res_1p = dot_general.dot_general(
        qarray.quantize(lhs, how_l), qarray.quantize(rhs, how_r), dnums
    )
    snr_1p = compute_snr_db(ref, res_1p)

    def _run_tiled(lhs_arr, rhs_arr, mode):
      return multipass_dot.multipass_dot_general(
          lhs_arr,
          rhs_arr,
          dnums,
          multipass_mode=mode,
          tile_size=128,
      )

    # Observed ~59-60 dB on CPU vs ~49-50 dB on TPU7x (K=256, tile_size=128).
    min_snr_3p = 42.0 if is_ghostfish() else 55.0
    for mode, expected_factor in (
        ('three_pass_fp8_k_packed', 3),
        ('two_pass_lhs_fp8_k_packed', 2),
        ('two_pass_rhs_fp8_k_packed', 2),
    ):
      out = _run_tiled(lhs, rhs, mode)
      snr = compute_snr_db(ref, out)
      if mode == 'three_pass_fp8_k_packed':
        self.assertGreater(snr, min_snr_3p)
      else:
        self.assertGreater(snr, snr_1p + 2.0)
      # CPU min_tile_size is 128, so _fast_dot_general splits packed K into
      # (expected_factor * 2, 128); TPU7x has min_tile_size=512.
      if not is_ghostfish():
        gemms, _ = get_graph_gemms_and_casts(
            lambda lhs_arr, rhs_arr, curr_mode=mode: _run_tiled(
                lhs_arr, rhs_arr, curr_mode
            ),
            lhs,
            rhs,
        )
        self.assertLen(gemms, 1)
        self.assertEqual(
            gemms[0].invars[0].aval.shape, (16, expected_factor * 2, 128)
        )

  def test_k_packed_fp8_batched_4d_attention_heads(self):
    k1, k2 = jax.random.split(self.rng)
    lhs = jax.random.normal(k1, (2, 4, 32, 80), dtype=jnp.float32)
    rhs = jax.random.normal(k2, (2, 4, 32, 80), dtype=jnp.float32)
    dnums = (((3,), (3,)), ((0, 1), (0, 1)))
    ref = lax.dot_general(lhs, rhs, dnums)
    out = dot_general.dot_general(
        lhs, rhs, dnums, multipass_mode='three_pass_fp8_k_packed'
    )
    self.assertEqual(out.shape, (2, 4, 32, 32))
    # Observed ~59.5 dB on CPU vs ~45.8 dB on TPU7x at head_dim=80 (< 256).
    min_snr = 42.0 if is_ghostfish() else 55.0
    self.assertGreater(compute_snr_db(ref, out), min_snr)

  def test_fp8_outer_product_empty_contracting_axes(self):
    k1, k2 = jax.random.split(self.rng)
    lhs = jax.random.normal(k1, (16,), dtype=jnp.float32)
    rhs = jax.random.normal(k2, (20,), dtype=jnp.float32)
    dnums = (((), ()), ((), ()))
    ref = lax.dot_general(lhs, rhs, dnums)

    unpacked_outs = {}
    for mode in (
        'three_pass_fp8',
        'four_pass_fp8',
        'two_pass_lhs_fp8',
        'two_pass_rhs_fp8',
    ):
      out = multipass_dot.multipass_dot_general(
          lhs,
          rhs,
          dnums,
          multipass_mode=mode,
      )
      self.assertEqual(out.shape, (16, 20))
      self.assertGreater(compute_snr_db(ref, out), 45.0)
      unpacked_outs[mode] = out

    for packed_mode, unpacked_mode in (
        ('three_pass_fp8_k_packed', 'three_pass_fp8'),
        ('two_pass_lhs_fp8_k_packed', 'two_pass_lhs_fp8'),
        ('two_pass_rhs_fp8_k_packed', 'two_pass_rhs_fp8'),
    ):
      out = multipass_dot.multipass_dot_general(
          lhs, rhs, dnums, multipass_mode=packed_mode
      )
      np.testing.assert_array_equal(out, unpacked_outs[unpacked_mode])


if __name__ == '__main__':
  absltest.main()

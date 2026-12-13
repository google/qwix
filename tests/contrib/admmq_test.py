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

"""Tests for ADMM-Q in Qwix, modeled on qwix/tests/contrib/gptq_test.py."""

import dataclasses
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
from flax import nnx
import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
from qwix._src import model as qwix_model
from qwix._src.core import qarray
from qwix._src.providers import ptq
from qwix._src.utils import flax_util
from qwix.contrib import admmq
from qwix.contrib import admmq_core
from qwix.contrib import gptq_core


def _layer(seed, d_out=16, d_in=256, n=512, common=0.0):
  """A random weight and the mean X X^T of correlated, uneven inputs."""
  rng = np.random.default_rng(seed)
  x = rng.standard_normal((n, d_in)).astype(np.float32)
  if common:
    x += common * rng.standard_normal((n, 1)).astype(np.float32)
  x *= rng.uniform(0.2, 3.0, size=d_in).astype(np.float32)
  w = (rng.standard_normal((d_out, d_in)) * 0.02).astype(np.float32)
  return jnp.asarray(w), jnp.asarray(x.T @ x / n)


def _loss(w_q, w, h):
  diff = w_q - w
  return float(jnp.sum((diff @ h) * diff))


# The tests run on CPU, so they use small layers (16 x 256, n = 512) and a short
# ADMM run. Every core test uses the same shape and these settings so that the
# jitted ADMM loop compiles once and is reused. At 100 iterations the runs have
# converged: 300 gives the same losses on 20 seeds. d_in stays at 256 so that
# g128 means two groups, and because at d_in = 128 with a strong shared input
# direction (common=40) ADMM-Q often loses to GPTQ (see the T8 notes).
_FAST = dict(max_iter=100, update_iter=3)

# Required improvement over GPTQ / round-to-nearest. Over 20 seeds at the size
# above the worst ADMM-Q loss ratio was 0.70 vs GPTQ and 0.56 vs RTN, so 0.9
# is a clear win that should not flake.
_MARGIN = 0.9

# Result of the code before the paper/reference options existed (default
# arguments, _layer(0), sym per-channel int4, _FAST, CPU): the codes' absolute
# sum, their sum weighted by _GOLDEN_W, and the loss. Recorded from a saved
# copy of that code.
_GOLDEN = dict(abs_sum=9798, weighted_sum=-1425, loss=0.027730388566851616)
_GOLDEN_W = (np.arange(16 * 256).reshape(16, 256) % 7 + 1).astype(np.int64)


class AdmmqCoreTest(parameterized.TestCase):

  @parameterized.named_parameters(
      ('sym_per_channel', 'absmax', {}, 0.0),
      ('sym_g128', 'absmax', {1: 128}, 0.0),
      ('asym_per_channel', 'minmax', {}, 0.0),
      ('asym_g128', 'minmax', {1: 128}, 0.0),
      ('sym_ill_conditioned', 'absmax', {}, 40.0),
  )
  def test_quantize_weight(self, calibration_method, tiled_axes, common):
    w, h = _layer(0, common=common)
    how = qarray.HowToQuantize(
        qtype=jnp.int4,
        channelwise_axes=[0],
        tiled_axes=tiled_axes,
        calibration_method=calibration_method,
    )
    qw, loss = admmq_core.quantize_weight(w, h, how, **_FAST)

    # A valid Qwix QArray on the int4 grid, with the reported loss.
    q = np.asarray(qw.qvalue).astype(int)
    self.assertGreaterEqual(q.min(), -8)
    self.assertLessEqual(q.max(), 7)
    self.assertEqual(qw.scale.shape, qarray.get_scale_shape(w.shape, how))
    self.assertEqual(qw.zero_point is None, calibration_method == 'absmax')
    w_q = qarray.dequantize(qw)
    self.assertAlmostEqual(_loss(w_q, w, h), float(loss), delta=1e-4 * loss)

    # Better than plain PTQ (round to nearest).
    ptq_loss = _loss(qarray.dequantize(qarray.quantize(w, how)), w, h)
    self.assertLess(float(loss), _MARGIN * ptq_loss)

  @parameterized.named_parameters(
      ('per_channel', {}, 0.0),
      ('g128', {1: 128}, 0.0),
      ('ill_conditioned', {}, 40.0),
  )
  def test_better_than_gptq(self, tiled_axes, common):
    # Symmetric only: Qwix's GPTQ currently fails on asymmetric (minmax) rules.
    w, h = _layer(1, common=common)
    how = qarray.HowToQuantize(
        qtype=jnp.int4, channelwise_axes=[0], tiled_axes=tiled_axes
    )
    _, loss = admmq_core.quantize_weight(w, h, how, **_FAST)
    gptq_w = qarray.dequantize(gptq_core.quantize_weight(w, h, how)[0])
    self.assertLess(float(loss), _MARGIN * _loss(gptq_w, w, h))

  @parameterized.named_parameters(
      ('well_conditioned', 0.0),
      ('ill_conditioned', 40.0),
  )
  def test_float32_eigh_close_to_float64(self, common):
    # The float32 path (used when float64 is unavailable, e.g. on TPU) runs
    # eigh in float32 with an eigenvalue floor (1e-6 times the largest). Its
    # loss should stay close to float64.
    self.assertEqual(admmq_core.resolve_eigh_dtype('float32'), jnp.float32)
    w, h = _layer(2, common=common)
    how = qarray.HowToQuantize(qtype=jnp.int4, channelwise_axes=[0])
    kw = dict(_FAST)
    _, loss64 = admmq_core.quantize_weight(
        w, h, how, eigh_dtype='float64', **kw
    )
    qw32, loss32 = admmq_core.quantize_weight(
        w, h, how, eigh_dtype='float32', **kw
    )
    self.assertEqual(qw32.scale.dtype, w.dtype)
    self.assertLess(float(loss32), 1.05 * float(loss64))

  def test_unsupported_qtypes(self):
    for qtype in (jnp.float8_e4m3fn, 'nf4'):
      how = qarray.HowToQuantize(qtype=qtype, channelwise_axes=[0])
      self.assertFalse(admmq_core.is_supported(how))
    how = qarray.HowToQuantize(
        qtype='mxint4', channelwise_axes=[0], tiled_axes={1: 32}
    )
    self.assertFalse(admmq_core.is_supported(how))
    for qtype in (jnp.int4, jnp.int8, 'int3'):
      how = qarray.HowToQuantize(qtype=qtype, channelwise_axes=[0])
      self.assertTrue(admmq_core.is_supported(how))

  def test_static_how_keeps_every_field(self):
    @dataclasses.dataclass(slots=True, frozen=True, kw_only=True)
    class HowWithExtra(qarray.HowToQuantize):
      extra: str = 'a'

    def make(**kw):
      return admmq_core._StaticHow(
          HowWithExtra(qtype=jnp.int4, channelwise_axes=[0],
                       tiled_axes={1: 32}, **kw))

    # Same config built from fresh dicts/lists: equal keys, so jit reuses it.
    self.assertEqual(make(), make())
    self.assertEqual(hash(make()), hash(make()))
    # Any differing field, including one the old key dropped, is a new key.
    self.assertNotEqual(make(), make(extra='b'))
    self.assertNotEqual(make(), make(calibration_method='minmax'))
    self.assertNotEqual(make(), make(noise_fn=lambda *_: 0.0))

  def test_full_how_reaches_refresh(self):
    """The refresh inside the jitted loop sees the caller's exact config."""

    @dataclasses.dataclass(slots=True, frozen=True, kw_only=True)
    class HowWithExtra(qarray.HowToQuantize):
      extra: str = 'kept'

    w, h = _layer(3, d_out=16, d_in=64, n=256)
    how = HowWithExtra(qtype=jnp.int4, channelwise_axes=[0],
                       tiled_axes={1: 32}, calibration_method='minmax')
    seen = []
    real = admmq_core.find_scale_zero

    def spy(w_, target, how_, **kw):
      seen.append(how_)
      return real(w_, target, how_, **kw)

    with mock.patch.object(admmq_core, 'find_scale_zero', spy):
      # stagnation_tol=1 makes every check count as stalled, so the
      # refresh branch is traced and taken.
      _, loss = admmq_core.quantize_weight(
          w, h, how, max_iter=12, update_iter=3, stagnation_window=1,
          stagnation_tol=1.0, pairswap='never')
    self.assertTrue(np.isfinite(float(loss)))
    self.assertGreaterEqual(len(seen), 2)  # initial search + refresh
    for how_ in seen:
      self.assertIs(how_, how)


class AdmmqOptionsTest(parameterized.TestCase):
  """The paper-vs-reference options (see admmq_core.PRESETS)."""

  _HOW = qarray.HowToQuantize(qtype=jnp.int4, channelwise_axes=[0])

  def _run(self, common=0.0, **kw):
    w, h = _layer(0, common=common)
    qw, loss = admmq_core.quantize_weight(w, h, self._HOW, **_FAST, **kw)
    return np.asarray(qw.qvalue), np.asarray(qw.scale), float(loss)

  def assertSameResult(self, a, b):
    np.testing.assert_array_equal(a[0], b[0])
    np.testing.assert_array_equal(a[1], b[1])
    self.assertEqual(a[2], b[2])

  @parameterized.named_parameters(('well_conditioned', 0.0),
                                  ('ill_conditioned', 40.0))
  def test_default_is_bit_identical_to_reference(self, common):
    # The defaults are the reference code's behavior: the same as asking for
    # preset='reference' or for every reference option by name. (That this
    # also equals the code before the options existed was checked against a
    # saved copy of it; see _GOLDEN below.)
    default = self._run(common)
    self.assertSameResult(default, self._run(common, preset='reference'))
    self.assertSameResult(default, self._run(
        common, rho_update_every=3, pairswap='ill_conditioned',
        refresh_accept='reference', damping_base='mean_diag',
        ill_conditioned_schedule=True))

  def test_default_matches_pre_options_code(self):
    # Codes and loss produced by the code before these options existed, on
    # the shared test layer (seed 0, sym per-channel, _FAST), on CPU.
    q, _, loss = self._run()
    self.assertEqual(int(np.abs(q.astype(np.int64)).sum()), _GOLDEN['abs_sum'])
    self.assertEqual(int((q.astype(np.int64) * _GOLDEN_W).sum()),
                     _GOLDEN['weighted_sum'])
    self.assertAlmostEqual(loss, _GOLDEN['loss'], delta=1e-6 * _GOLDEN['loss'])

  def test_paper_preset_sets_the_four_paper_choices(self):
    self.assertEqual(
        admmq_core.resolve_options('paper'),
        dict(rho_update_every=1, pairswap='always', refresh_accept='appendix_b',
             damping_base='trace', ill_conditioned_schedule=True))
    # Explicit options override the preset.
    self.assertEqual(
        admmq_core.resolve_options('paper', damping_base='mean_diag')[
            'damping_base'], 'mean_diag')
    for bad in (dict(preset='nope'), dict(pairswap=True),
                dict(refresh_accept='x'), dict(damping_base='sum'),
                dict(rho_update_every=0)):
      with self.assertRaises(ValueError):
        admmq_core.resolve_options(**bad)

  @parameterized.named_parameters(
      ('rho_update_every', 0.0, dict(rho_update_every=1)),
      ('pairswap_always', 0.0, dict(pairswap='always')),
      ('pairswap_never', 40.0, dict(pairswap='never')),
      ('damping_trace', 0.0, dict(damping_base='trace')),
      ('no_ill_conditioned_schedule', 40.0,
       dict(ill_conditioned_schedule=False)),
      ('paper', 0.0, dict(preset='paper')),
      ('percdamp', 0.0, dict(percdamp=0.05)),
      ('pairswap_percdamp', 40.0, dict(pairswap_percdamp=1.0)),
  )
  def test_option_changes_result(self, common, kw):
    default, changed = self._run(common), self._run(common, **kw)
    self.assertFalse(
        np.array_equal(default[0], changed[0]) and default[2] == changed[2])
    self.assertTrue(np.isfinite(changed[2]))

  @parameterized.named_parameters(
      ('default_well', 0.0, {}, 0),
      ('default_ill', 40.0, {}, 1),
      ('always_well', 0.0, dict(pairswap='always'), 1),
      ('never_ill', 40.0, dict(pairswap='never'), 0),
  )
  def test_pairswap_runs_when_asked(self, common, kw, expected_calls):
    real, calls = admmq_core._pairswap, []

    def spy(*args, **kwargs):
      calls.append(1)
      return real(*args, **kwargs)

    with mock.patch.object(admmq_core, '_pairswap', spy):
      self._run(common, **kw)
    self.assertLen(calls, expected_calls)

  def test_trace_damping_is_c_times_stronger(self):
    # H = I + 0.5 (all ones): diagonal 1.5, off-diagonal 0.5. After damping by
    # d and normalizing to a unit diagonal, the off-diagonal is 0.5 / (1.5 + d)
    # with d = 0.01 * 1.5 (mean_diag) or d = 0.01 * 1.5 * C (trace).
    c = 256
    h = jnp.eye(c, dtype=jnp.float32) + 0.5
    w = jnp.zeros((4, c), jnp.float32)
    pd = jnp.asarray(0.01, jnp.float32)
    for base, d in (('mean_diag', 0.015), ('trace', 0.015 * c)):
      xtx = admmq_core._prepare(w, h, pd, damping_base=base)[0]
      self.assertAlmostEqual(float(xtx[0, 1]), 0.5 / (1.5 + d), places=5)

  @parameterized.named_parameters(('reference', 'reference'),
                                  ('appendix_b', 'appendix_b'))
  def test_refresh_modes(self, mode):
    """'appendix_b' re-fits to the projection target; 'reference' to B."""
    w, h = _layer(3, d_out=16, d_in=64, n=256)
    how = qarray.HowToQuantize(qtype=jnp.int4, channelwise_axes=[0],
                               tiled_axes={1: 32}, calibration_method='minmax')
    seen = []
    real = admmq_core.find_scale_zero

    def spy(w_, target, how_, **kw):
      seen.append(kw)
      return real(w_, target, how_, **kw)

    with mock.patch.object(admmq_core, 'find_scale_zero', spy):
      _, loss = admmq_core.quantize_weight(
          w, h, how, max_iter=12, update_iter=3, stagnation_window=1,
          stagnation_tol=1.0, pairswap='never', refresh_accept=mode)
    self.assertTrue(np.isfinite(float(loss)))
    # seen[0] is the initial search; the refresh is traced once.
    self.assertLen(seen, 2)
    if mode == 'reference':
      self.assertEqual(seen[1].get('norm'), 2.0)  # plain MSE vs. original W
    else:
      self.assertNotIn('norm', seen[1])  # the initial routine (norm 2.4)
      self.assertIn('mse', seen[1])


class AdmmqTest(parameterized.TestCase):
  """End-to-end calibrate -> quantize_params -> PtqProvider, as for GPTQ."""

  def _calibration_input(self):
    # Small on purpose (CPU): 64 tokens, 32 features, 32-wide hidden layers.
    return jax.random.normal(jax.random.key(0), (64, 32))

  def test_dense_model_linen(self):
    class DenseModel(nn.Module):

      @nn.compact
      def __call__(self, x):
        x = nn.Dense(32)(x)
        x = nn.gelu(x)
        x = nn.Dense(16)(x)
        return x

    model = DenseModel()
    x = self._calibration_input()
    variables = model.init(jax.random.key(1), x)

    # 1. Calibration.
    rules = [admmq.AdmmqRule(module_path='Dense_0', weight_qtype=jnp.int4)]
    cal_model = qwix_model.quantize_model(
        model, admmq.AdmmqCalibrationProvider(rules)
    )
    _, new_variables = cal_model.apply(variables, x, mutable='quant_stats')
    variables.update(new_variables)
    stats = variables['quant_stats']['Dense_0']['kernel_admmq']
    self.assertEqual(stats['count'], 1)
    self.assertEqual(stats['sum_of_hessian'].shape, (32, 32))
    fp_y, new_variables = cal_model.apply(variables, x, mutable='quant_stats')
    variables.update(new_variables)
    self.assertEqual(
        variables['quant_stats']['Dense_0']['kernel_admmq']['count'], 2
    )

    # 2. Model preparation for inference.
    ptq_model = qwix_model.quantize_model(model, ptq.PtqProvider(rules))
    abs_variables = jax.eval_shape(ptq_model.init, jax.random.key(2), x)

    # 3. Weight transformation with ADMM-Q vs plain PTQ.
    admmq_params = admmq.quantize_params(
        variables['params'], abs_variables['params'], variables['quant_stats'],
        admmq_max_iter=100,
    )
    admmq_y = ptq_model.apply({'params': admmq_params}, x)
    ptq_params = ptq.quantize_params(
        variables['params'], abs_variables['params']
    )
    ptq_y = ptq_model.apply({'params': ptq_params}, x)

    mae = lambda a, b: jnp.mean(jnp.abs(a - b))
    self.assertLess(mae(fp_y, admmq_y), mae(fp_y, ptq_y))

  def test_dense_model_nnx(self):
    class Model(nnx.Module):

      def __init__(self, *, rngs=nnx.Rngs(0)):
        self.dense1 = nnx.Linear(32, 32, rngs=rngs)
        self.dense2 = nnx.Linear(32, 16, rngs=rngs)

      def __call__(self, x):
        return self.dense2(nn.gelu(self.dense1(x)))

    model = Model()
    x = self._calibration_input()

    rules = [admmq.AdmmqRule(module_path='dense1', weight_qtype=jnp.int4)]
    cal_model = qwix_model.quantize_model(
        model, admmq.AdmmqCalibrationProvider(rules), x
    )
    fp_y = cal_model(x)
    stats = cal_model.dense1.kernel_admmq
    self.assertEqual(stats['count'], 1)
    self.assertEqual(stats['sum_of_hessian'].shape, (32, 32))

    ptq_model = qwix_model.quantize_model(model, ptq.PtqProvider(rules), x)
    ptq_y = ptq_model(x)

    state = nnx.to_pure_dict(nnx.state(cal_model, nnx.Param))
    quant_stats = nnx.to_pure_dict(nnx.state(cal_model, flax_util.QuantStat))
    admmq_params = admmq.quantize_params(
        state, ptq_model, quant_stats, admmq_max_iter=100)
    nnx.update(ptq_model, admmq_params)
    admmq_y = ptq_model(x)

    mae = lambda a, b: jnp.mean(jnp.abs(a - b))
    self.assertLess(mae(fp_y, admmq_y), mae(fp_y, ptq_y))

  def test_einsum_model_linen(self):
    class EinsumModel(nn.Module):

      @nn.compact
      def __call__(self, x):
        x = nn.Einsum(shape=(x.shape[-1], 32), einsum_str='bi,io->bo')(x)
        x = nn.gelu(x)
        x = nn.Einsum(shape=(32, 16), einsum_str='bi,io->bo')(x)
        return x

    model = EinsumModel()
    x = self._calibration_input()
    variables = model.init(jax.random.key(1), x)

    rules = [admmq.AdmmqRule(module_path='Einsum_0', weight_qtype=jnp.int4)]
    provider = admmq.AdmmqCalibrationProvider(rules)

    @jax.jit
    def calibrate_step(v, x):
      m = qwix_model.quantize_model(model, provider)
      return m.apply(v, x, mutable='quant_stats')

    fp_y, new_variables = calibrate_step(variables, x)
    variables.update(new_variables)
    stats = variables['quant_stats']['Einsum_0']['kernel_admmq']
    self.assertEqual(stats['sum_of_hessian'].shape, (32, 32))

    ptq_model = qwix_model.quantize_model(model, ptq.PtqProvider(rules))
    abs_variables = jax.eval_shape(ptq_model.init, jax.random.key(2), x)
    admmq_params = admmq.quantize_params(
        variables['params'], abs_variables['params'], variables['quant_stats'],
        admmq_max_iter=100,
    )
    admmq_y = ptq_model.apply({'params': admmq_params}, x)
    ptq_params = ptq.quantize_params(
        variables['params'], abs_variables['params']
    )
    ptq_y = ptq_model.apply({'params': ptq_params}, x)

    mae = lambda a, b: jnp.mean(jnp.abs(a - b))
    self.assertLess(mae(fp_y, admmq_y), mae(fp_y, ptq_y))

  def test_unsupported_qtype_falls_back_to_ptq(self):
    model = nnx.Linear(32, 16, rngs=nnx.Rngs(0))
    x = self._calibration_input()
    rules = [
        admmq.AdmmqRule(module_path='.*', weight_qtype=jnp.float8_e4m3fn)
    ]
    cal_model = qwix_model.quantize_model(
        model, admmq.AdmmqCalibrationProvider(rules), x
    )
    _ = cal_model(x)
    ptq_model = qwix_model.quantize_model(model, ptq.PtqProvider(rules), x)
    ptq_y = ptq_model(x)

    state = nnx.to_pure_dict(nnx.state(cal_model, nnx.Param))
    quant_stats = nnx.to_pure_dict(nnx.state(cal_model, flax_util.QuantStat))
    admmq_params = admmq.quantize_params(
        state, ptq_model, quant_stats, admmq_max_iter=100)
    nnx.update(ptq_model, admmq_params)
    np.testing.assert_allclose(ptq_model(x), ptq_y, rtol=1e-6)


if __name__ == '__main__':
  absltest.main()

# Copyright 2024 Google LLC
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

import contextlib
import dataclasses
import itertools
import os
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
from flax import linen as nn
from flax import nnx
import jax
from jax import numpy as jnp
from qwix._src import model as qwix_model
from qwix._src import qconfig
from qwix._src.core import sparsity
from qwix._src.providers import qt
from qwix._src.utils import flax_util

os.environ["XLA_FLAGS"] = "--xla_force_host_platform_device_count=4"


# The ops that QtProvider intercepts: (module of the JAX function, a call of the
# op on an activation x and a weight w, shape of x, shape of w).
_INTERCEPTED_OPS = {
    "dot_general": (
        jax.lax,
        lambda op, x, w, **o: op(x, w, (((1,), (0,)), ((), ())), **o),
        (2, 3),
        (3, 4),
    ),
    "einsum": (
        jnp,
        lambda op, x, w, **o: op("ab,bc->ac", x, w, **o),
        (2, 3),
        (3, 4),
    ),
    "conv_general_dilated": (
        jax.lax,
        lambda op, x, w, **o: op(
            x, w, (1,), "SAME", dimension_numbers=("NWC", "WIO", "NWC"), **o
        ),
        (1, 4, 3),
        (2, 3, 4),
    ),
    "ragged_dot": (
        jax.lax,
        lambda op, x, w, **o: op(x, w, jnp.array([1, 1]), **o),
        (2, 3),
        (2, 3, 4),
    ),
}


class _OpModule(nn.Module):
  """Calls an intercepted op on x and a weight, with the given options."""

  op: str
  # If set, calls the op of this provider instead of the JAX function.
  provider: qt.QtProvider | None = None

  @nn.compact
  def __call__(self, x, **options):
    jax_module, call, _, w_shape = _INTERCEPTED_OPS[self.op]
    w = self.param("w", nn.initializers.ones, w_shape)
    op_owner = jax_module if self.provider is None else self.provider
    return call(getattr(op_owner, self.op), x, w, **options)


class _ExplicitSparseMod(nn.Module):
  """Small module for explicit-sharding weight-sparsity tests."""

  use_einsum: bool = False
  out_spec: jax.sharding.PartitionSpec | None = None

  @nn.compact
  def __call__(self, inp):
    w = self.param("kernel", nn.initializers.ones, (inp.shape[-1], 6))
    if self.use_einsum:
      return jnp.einsum("ab,bc->ac", inp, w, out_sharding=self.out_spec)
    return jax.lax.dot_general(
        inp, w, (((1,), (0,)), ((), ())), out_sharding=self.out_spec
    )


class QtTest(parameterized.TestCase):

  def test_bwd_reuse_noise(self):
    """Tests that noise is reused in bwd pass for lhs/rhs."""

    class TestModule(nn.Module):
      provider: qt.QtProvider

      def test_config(self, lhs, rhs):
        return self.provider._create_dot_general_qt_config(
            self.provider._rules[0], "dot_general0", lhs, rhs
        )

    lhs = jnp.ones((2, 3), dtype=jnp.bfloat16)
    rhs = jnp.ones((2, 3), dtype=jnp.bfloat16)

    provider_reuse = qt.QtProvider([
        qt.QtRule(
            bwd_qtype=jnp.int8,
            bwd_stochastic_rounding="low_bit_uniform",
        ),
    ])
    module_reuse = TestModule(provider_reuse)
    rngs = {"stochastic_rounding": jax.random.key(0)}
    config_reuse = module_reuse.apply(
        {}, lhs, rhs, rngs=rngs, method=TestModule.test_config
    )

    self.assertIsNotNone(config_reuse.dlhs_stochastic_rounding_noise_fn)
    self.assertIsNotNone(config_reuse.drhs_stochastic_rounding_noise_fn)
    self.assertIs(
        config_reuse.dlhs_stochastic_rounding_noise_fn,
        config_reuse.drhs_stochastic_rounding_noise_fn,
    )

    shape = (8, 32)
    noise_lhs_reuse = config_reuse.dlhs_stochastic_rounding_noise_fn(shape)
    noise_rhs_reuse = config_reuse.drhs_stochastic_rounding_noise_fn(shape)
    self.assertTrue(jnp.array_equal(noise_lhs_reuse, noise_rhs_reuse))

  def test_srq_jit_grad(self):
    """Test that the grad of SRQ can be taken inside a jitted function."""
    dense = nn.Dense(features=10, param_dtype=jnp.bfloat16)
    qt_provider = qt.QtProvider([
        qconfig.QuantizationRule(
            module_path=".*",
            weight_qtype=jnp.int8,
            act_qtype=jnp.int8,
            act_static_scale=True,
        ),
    ])
    qt_dense = qwix_model.quantize_model(dense, qt_provider)
    model_input = jnp.ones((10, 12), dtype=jnp.bfloat16)
    variables = qt_dense.init(jax.random.key(0), model_input)
    self.assertEqual(
        variables["quant_stats"]["dot_general0_lhs"]["sum_of_absmax"].shape,
        (1, 1),
    )
    self.assertEqual(variables["quant_stats"]["dot_general0_lhs"]["count"], 0)

    @jax.jit
    def jit_apply(variables):
      def loss_fn(params):
        out, new_vars = qt_dense.apply(
            {"params": params, "quant_stats": variables["quant_stats"]},
            model_input,
            mutable="quant_stats",
        )
        return jnp.sum(jnp.abs(out)), new_vars["quant_stats"]

      return jax.value_and_grad(loss_fn, has_aux=True)(variables["params"])

    # Some users prefer frozen dict for variables.
    (loss, quant_stats), unused_grad = jit_apply(nn.FrozenDict(variables))
    self.assertEqual(loss.dtype, jnp.bfloat16)
    # They should have the same structure.
    jax.tree.map(lambda *_: ..., quant_stats, variables["quant_stats"])
    self.assertEqual(quant_stats["dot_general0_lhs"]["count"], 1)

  def test_srq_jit_grad_nnx(self):
    """Test creating and train an SRQ NNX model inside jit."""

    def create_srq_nnx_model(model_input):
      linear = nnx.Linear(12, 10, rngs=nnx.Rngs(0), param_dtype=jnp.bfloat16)
      qt_provider = qt.QtProvider([
          qconfig.QuantizationRule(
              weight_qtype=jnp.int8,
              act_qtype=jnp.int8,
              act_static_scale=True,
          ),
      ])
      return qwix_model.quantize_model(linear, qt_provider, model_input)

    model_input = jnp.ones((9, 12), dtype=jnp.float32)
    qt_linear = nnx.jit(create_srq_nnx_model)(model_input)
    quant_stats = nnx.variables(qt_linear, flax_util.QuantStat)

    # quant_stats should be initialized but empty.
    self.assertLen(quant_stats, 1)
    self.assertEqual(quant_stats["dot_general0_lhs"].value["count"], 0)

    @nnx.jit
    def jit_apply(model, x):
      def loss_fn(model, x):
        out = model(x)
        return jnp.sum(jnp.abs(out))

      return nnx.grad(loss_fn)(model, x)

    jit_apply(qt_linear, model_input)
    quant_stats = nnx.variables(qt_linear, flax_util.QuantStat)

    self.assertNotEmpty(quant_stats)
    self.assertLen(quant_stats, 1)
    self.assertIn("dot_general0_lhs", quant_stats)
    self.assertEqual(
        quant_stats["dot_general0_lhs"].value["sum_of_absmax"].shape, (1, 1)
    )
    self.assertEqual(quant_stats["dot_general0_lhs"].value["count"], 1)

    # Disables quant_stats update and check that quant_stats are not updated.
    act_sum_of_absmax = quant_stats["dot_general0_lhs"].value["sum_of_absmax"]
    qt_linear.set_attributes(
        disable_quant_stats_update=True, raise_if_not_found=False
    )
    jit_apply(qt_linear, model_input)
    quant_stats = nnx.variables(qt_linear, flax_util.QuantStat)

    self.assertEqual(
        quant_stats["dot_general0_lhs"]["sum_of_absmax"], act_sum_of_absmax
    )
    self.assertEqual(quant_stats["dot_general0_lhs"]["count"], 1)

    # Enables quant_stats update and check that quant_stats are updated again.
    qt_linear.set_attributes(
        disable_quant_stats_update=False, raise_if_not_found=False
    )
    jit_apply(qt_linear, model_input)
    quant_stats = nnx.variables(qt_linear, flax_util.QuantStat)

    self.assertNotEqual(
        quant_stats["dot_general0_lhs"]["sum_of_absmax"], act_sum_of_absmax
    )
    self.assertEqual(quant_stats["dot_general0_lhs"]["count"], 2)

  @parameterized.named_parameters(
      (
          "nnx_linear_fwd_and_bwd",
          lambda: nnx.Linear(64, 96, use_bias=False, rngs=nnx.Rngs(0)),
          dict(
              weight_qtype="mxfp4",
              act_qtype=jnp.float8_e4m3fn,
              bwd_qtype="mxfp8",
              additional_qt_config={"dlhs_residual_qtype": "mxfp4"},
          ),
          [((64, 1), (2, 96)), ((64, 3), (64, 3)), ((2, 96), (64, 64))],
      ),
      (
          "linen_einsum_fwd_and_bwd",
          lambda: nn.Einsum((64, 96), "ij,jk->ik", use_bias=False),
          dict(
              weight_qtype="mxfp4",
              act_qtype=jnp.float8_e4m3fn,
              bwd_qtype="mxfp8",
              additional_qt_config={"dlhs_residual_qtype": "mxfp4"},
          ),
          [((64, 1), (2, 96)), ((64, 3), (64, 3)), ((2, 96), (64, 64))],
      ),
      (
          "mxfp8_act_int8_weight",
          lambda: nnx.Linear(64, 16, use_bias=False, rngs=nnx.Rngs(0)),
          dict(weight_qtype=jnp.int8, act_qtype="mxfp8"),
          [((64, 2), (1, 16))],
      ),
      (
          "mxfp8_16_act_mxfp4_weight",
          lambda: nnx.Linear(64, 16, use_bias=False, rngs=nnx.Rngs(0)),
          dict(weight_qtype="mxfp4", act_qtype="mxfp8_16"),
          [((64, 4), (2, 16))],
      ),
      (
          "explicit_tile_size",
          lambda: nnx.Linear(64, 16, use_bias=False, rngs=nnx.Rngs(0)),
          dict(weight_qtype="mxfp4", act_qtype=jnp.float8_e4m3fn, tile_size=32),
          [((64, 2), (2, 16))],
      ),
  )
  def test_microscaled_tile_size_per_operand(
      self, make_model, rule_kwargs, expected_scales
  ):
    """Without tile_size, MX operands use their block size and others do not."""
    rule = qt.QtRule(**rule_kwargs)
    x = jnp.ones((64, 64))
    dot_mod = qt.dot_general_qt.dot_general
    with mock.patch.object(
        dot_mod, "dot_general", wraps=dot_mod.dot_general
    ) as mock_dot:
      model = make_model()
      if isinstance(model, nn.Module):
        qt_mod = qwix_model.quantize_model(model, qt.QtProvider([rule]))
        params = qt_mod.init(jax.random.key(0), x)["params"]
        mock_dot.reset_mock()
        jax.grad(lambda p, i: jnp.sum(qt_mod.apply({"params": p}, i)), (0, 1))(
            params, x
        )
      else:
        qt_mod = qwix_model.quantize_model(model, qt.QtProvider([rule]), x)
        mock_dot.reset_mock()
        nnx.grad(lambda m, i: jnp.sum(m(i)), argnums=(0, 1))(qt_mod, x)
    shapes = [
        (a.scale.shape, getattr(b, "scale", b).shape)
        for (a, b, *_), _ in mock_dot.call_args_list[: len(expected_scales)]
    ]
    self.assertEqual(shapes, expected_scales)

  @parameterized.named_parameters(
      ("fwd", dict(weight_qtype="mxfp4", tile_size=128)),
      (
          "bwd",
          dict(
              weight_qtype=jnp.int8,
              bwd_qtype="mxfp8",
              bwd_weight_grad_tile_size=128,
          ),
      ),
  )
  def test_microscaled_invalid_tile_size(self, rule_kwargs):
    x = jnp.ones((128, 128))
    with self.assertRaisesRegex(ValueError, "requires a tile size of 32"):
      qt_layer = qwix_model.quantize_model(
          nnx.Linear(128, 32, rngs=nnx.Rngs(0)),
          qt.QtProvider([qt.QtRule(**rule_kwargs)]),
          x,
      )
      nnx.grad(lambda m, i: jnp.sum(m(i)))(qt_layer, x)

  def test_dot_general_with_sparsity(self):
    """Tests that dot_general applies sparsity to rhs."""
    lhs = jnp.ones((1, 4), dtype=jnp.bfloat16)
    rhs = jnp.ones((4, 1), dtype=jnp.bfloat16)

    rule = qt.QtRule(
        weight_qtype=jnp.int8,
        additional_qt_config={
            "sparsity_rule": sparsity.SparsityRule(
                weight_sparsity_n=2,
                weight_sparsity_m=4,
            )
        },
    )
    provider = qt.QtProvider([rule])

    class TestModule(nn.Module):
      provider: qt.QtProvider

      def __call__(self, lhs, rhs):
        dimension_numbers = (((1,), (0,)), ((), ()))
        return self.provider.dot_general(lhs, rhs, dimension_numbers)

    module = TestModule(provider)
    out = module.apply({}, lhs, rhs)

    # 2:4 sparsity means 2 elements non-zero in each block of 4.
    # Since rhs is all ones, sparsifying it will make 2 elements zero.
    # So the dot product of ones(1,4) and sparsified ones(4,1) should be 2.0.
    self.assertEqual(out, jnp.array([[2.0]], dtype=jnp.bfloat16))

  def test_nnx_multi_head_attention_qt_bwd(self):
    rule = qt.QtRule(
        module_path=".*",
        weight_qtype="mxfp4",
        act_qtype="mxfp4",
        bwd_qtype="mxfp4",
        disable_channelwise_axes=False,
        act_static_scale=False,
    )
    model_input = jnp.ones((2, 32, 64), dtype=jnp.float32)
    mha = nnx.MultiHeadAttention(
        num_heads=4,
        in_features=64,
        qkv_features=128,
        out_features=64,
        rngs=nnx.Rngs(0),
        param_dtype=jnp.float32,
    )
    qt_mha = qwix_model.quantize_model(
        mha,
        qt.QtProvider([rule]),
        model_input,
        decode=False,
    )

    @nnx.jit
    def train_step(model, x):
      def loss_fn(model, x):
        out = model(x, decode=False)
        return jnp.sum(out)

      return nnx.grad(loss_fn)(model, x)

    grads = train_step(qt_mha, model_input)
    self.assertIsNotNone(grads)

  @parameterized.parameters(itertools.product([True, False], repeat=3))
  def test_nnx_linear_qt_2d_bwd(
      self,
      tsb: bool,
      bwd_weight_grad_tsb: bool,
      dlhs_tsb: bool,
  ):
    """Tests that QtProvider is compatible with 2D tile sizes."""
    # tsb is short for tile_size_bool

    # If True, use a 2D tile size, otherwise use a scalar tile size.
    def _get_tile_size(use_multi_axis: bool):
      if use_multi_axis:
        return {0: 2, 1: 2}
      return 2

    rule = qt.QtRule(
        module_path=".*",
        weight_qtype="int8",
        act_qtype="int8",
        bwd_qtype="int8",
        tile_size=_get_tile_size(tsb),
        bwd_weight_grad_tile_size=_get_tile_size(bwd_weight_grad_tsb),
        disable_channelwise_axes=False,
        act_static_scale=False,
        additional_qt_config={
            "dlhs_grad_qtype": "int8",
            "dlhs_tile_size": _get_tile_size(dlhs_tsb),
            "drhs_grad_qtype": "int8",
        },
    )
    model_input = jnp.ones((8, 16), dtype=jnp.float32)
    linear = nnx.Linear(16, 32, rngs=nnx.Rngs(0))
    qt_linear = qwix_model.quantize_model(
        linear,
        qt.QtProvider([rule]),
        model_input,
    )

    # Training function
    @nnx.jit
    def train_step(model, x):
      def loss_fn(model, x):
        out = model(x)
        return jnp.sum(out)

      return nnx.grad(loss_fn)(model, x)

    grads = train_step(qt_linear, model_input)
    self.assertIsNotNone(grads)

  def test_explicit_sharding_dot_general_and_einsum(self):
    """Tests QtProvider.dot_general and einsum with explicit out_sharding."""
    mesh = jax.make_mesh(
        (2,),
        ("x",),
        axis_types=(jax.sharding.AxisType.Explicit,),
        devices=jax.devices()[:2],
    )
    pspec = jax.sharding.PartitionSpec
    rule = qt.QtRule(
        module_path=".*",
        weight_qtype="int8",
        act_qtype="int8",
        bwd_qtype="int8",
    )
    provider = qt.QtProvider([rule])

    class DotModule(nn.Module):

      @nn.compact
      def __call__(self, l, r):
        return jax.lax.dot_general(
            l, r, (((1,), (0,)), ((), ())), out_sharding=pspec("x", None)
        )

    class EinsumModule(nn.Module):

      @nn.compact
      def __call__(self, l, r):
        return jnp.einsum("ab,bc->ac", l, r, out_sharding=pspec("x", None))

    qt_dot = qwix_model.quantize_model(DotModule(), provider)
    qt_einsum = qwix_model.quantize_model(EinsumModule(), provider)

    with jax.set_mesh(mesh):
      lhs = jax.device_put(
          jnp.ones((4, 8), dtype=jnp.float32), pspec("x", None)
      )
      rhs = jax.device_put(
          jnp.ones((8, 4), dtype=jnp.float32), pspec(None, None)
      )

      def fn_dot(l, r):
        out = qt_dot.apply({}, l, r)
        self.assertEqual(jax.typeof(out).sharding.spec, pspec("x", None))
        return jnp.sum(out)

      dlhs, drhs = jax.grad(fn_dot, argnums=(0, 1))(lhs, rhs)
      self.assertEqual(dlhs.sharding.spec, pspec("x", None))
      self.assertEqual(drhs.sharding.spec, pspec(None, None))

      def fn_einsum(l, r):
        out = qt_einsum.apply({}, l, r)
        self.assertEqual(jax.typeof(out).sharding.spec, pspec("x", None))
        return jnp.sum(out)

      dlhs_ein, drhs_ein = jax.grad(fn_einsum, argnums=(0, 1))(lhs, rhs)
      self.assertEqual(dlhs_ein.sharding.spec, pspec("x", None))
      self.assertEqual(drhs_ein.sharding.spec, pspec(None, None))

      rhs_reduced = jax.device_put(
          jnp.ones((8, 4), dtype=jnp.float32), pspec(None, None, reduced={"x"})
      )
      dlhs_red, drhs_red = jax.grad(fn_dot, argnums=(0, 1))(lhs, rhs_reduced)
      self.assertEqual(dlhs_red.sharding.spec, pspec("x", None))
      self.assertEqual(
          drhs_red.sharding.spec, pspec(None, None, unreduced={"x"})
      )

  @parameterized.named_parameters(
      dict(
          testcase_name="dot_general",
          op="dot_general",
          expected_kwargs=dict(
              precision=None, preferred_element_type=None, out_sharding=None
          ),
      ),
      dict(
          testcase_name="einsum",
          op="einsum",
          expected_kwargs=dict(
              precision=None,
              preferred_element_type=None,
              _dot_general=jax.lax.dot_general,
              out_sharding=None,
          ),
      ),
      dict(
          testcase_name="conv_general_dilated",
          op="conv_general_dilated",
          expected_kwargs=dict(
              lhs_dilation=None,
              rhs_dilation=None,
              dimension_numbers=("NWC", "WIO", "NWC"),
              feature_group_count=1,
              batch_group_count=1,
              precision=None,
              preferred_element_type=None,
              out_sharding=None,
          ),
      ),
      dict(
          testcase_name="ragged_dot",
          op="ragged_dot",
          expected_kwargs=dict(
              precision=None, preferred_element_type=None, group_offset=None
          ),
      ),
  )
  def test_unquantized_op_passes_options_unchanged(self, op, expected_kwargs):
    jax_module, _, x_shape, _ = _INTERCEPTED_OPS[op]
    x = jnp.ones(x_shape, dtype=jnp.float32)
    mod = _OpModule(op, provider=qt.QtProvider([]))
    with mock.patch.object(
        jax_module, op, wraps=getattr(jax_module, op)
    ) as jax_op:
      # JAX versions that predate an option must not get it from Qwix.
      mod.init(jax.random.key(0), x)
      self.assertEqual(jax_op.call_args.kwargs, expected_kwargs)
      # Options unknown to Qwix, e.g. from a newer JAX, reach JAX unchanged.
      with self.assertRaises(TypeError):
        mod.init(jax.random.key(0), x, new_option="x")
      self.assertEqual(
          jax_op.call_args.kwargs, expected_kwargs | dict(new_option="x")
      )

  @parameterized.parameters(*_INTERCEPTED_OPS)
  def test_unquantized_op_rejects_unknown_option_like_jax(self, op):
    x = jnp.ones(_INTERCEPTED_OPS[op][2], dtype=jnp.float32)
    mod = _OpModule(op)
    # JAX itself rejects the made-up option, with or without Qwix.
    with self.assertRaises(TypeError) as jax_error:
      mod.init(jax.random.key(0), x, new_option="x")
    qt_mod = qwix_model.quantize_model(mod, qt.QtProvider([]))
    with self.assertRaises(TypeError) as qt_error:
      qt_mod.init(jax.random.key(0), x, new_option="x")
    self.assertEqual(str(qt_error.exception), str(jax_error.exception))

  @parameterized.parameters(*_INTERCEPTED_OPS)
  def test_quantized_op_options(self, op):
    x = jnp.ones(_INTERCEPTED_OPS[op][2], dtype=jnp.float32)
    expected, _ = _OpModule(op).init_with_output(jax.random.key(0), x)
    rule = qt.QtRule(weight_qtype=jnp.int8, act_qtype=jnp.int8)
    mod = qwix_model.quantize_model(_OpModule(op), qt.QtProvider([rule]))
    # Options that Qwix does not know are ignored, like precision.
    y, _ = mod.init_with_output(jax.random.key(0), x, new_option="x")
    self.assertEqual(y.shape, expected.shape)
    with self.assertRaisesRegex(NotImplementedError, "reduction_order"):
      mod.init(jax.random.key(0), x, reduction_order="linear")

  def test_ragged_dot_out_sharding(self):
    class Module(nn.Module):
      provider: qt.QtProvider

      @nn.compact
      def __call__(self, x, *args, **options):
        w = self.param("w", nn.initializers.ones, (2, 3, 4))
        return self.provider.ragged_dot(
            x, w, jnp.array([1, 1]), *args, **options
        )

    x = jnp.ones((2, 3), dtype=jnp.float32)
    spec = jax.sharding.PartitionSpec("x", None)
    jax_ragged_dot = jax.lax.ragged_dot

    def ragged_dot(*args, out_sharding=None, **kwargs):
      del out_sharding  # There is no mesh to apply it to.
      return jax_ragged_dot(*args, **kwargs)

    unquantized = Module(qt.QtProvider([]))
    with mock.patch.object(
        jax.lax, "ragged_dot", side_effect=ragged_dot
    ) as jax_op:
      # By keyword and, as JAX allows, as the 7th positional argument.
      unquantized.init(jax.random.key(0), x, out_sharding=spec)
      self.assertEqual(jax_op.call_args.kwargs["out_sharding"], spec)
      unquantized.init(jax.random.key(0), x, None, None, None, spec)
      self.assertEqual(jax_op.call_args.kwargs["out_sharding"], spec)

    rule = qt.QtRule(weight_qtype=jnp.int8, act_qtype=jnp.int8)
    quantized = Module(qt.QtProvider([rule]))
    # ragged_dot_qt can't apply a sharding, so it must not be dropped silently.
    with self.assertRaisesRegex(NotImplementedError, "out_sharding"):
      quantized.init(jax.random.key(0), x, out_sharding=spec)

  @parameterized.named_parameters(
      dict(testcase_name="dot", op=jnp.dot),
      dict(testcase_name="matmul", op=jnp.matmul),
  )
  def test_quantized_jnp_dot_and_matmul(self, op):
    class OpModule(nn.Module):

      @nn.compact
      def __call__(self, x, y):
        return op(x, y)

    qt_mod = qwix_model.quantize_model(
        OpModule(), qt.QtProvider([qt.QtRule(weight_qtype=jnp.int8)])
    )
    x = jnp.ones((2, 3), dtype=jnp.float32)
    y = jnp.ones((3, 4), dtype=jnp.float32)
    res = qt_mod.apply({}, x, y)
    self.assertEqual(res.shape, (2, 4))

  @parameterized.product(
      op=["dot_general", "einsum"],
      bwd_qtype=[None, jnp.int8],
  )
  def test_preferred_element_type_and_bwd(self, op, bwd_qtype):
    class Mod(nn.Module):

      @nn.compact
      def __call__(self, x):
        w = self.param("w", nn.initializers.normal(), (8, 4), jnp.bfloat16)
        if op == "dot_general":
          return jax.lax.dot_general(
              x,
              w,
              (((1,), (0,)), ((), ())),
              preferred_element_type=jnp.float32,
          )
        return jnp.einsum("ab,bc->ac", x, w, preferred_element_type=jnp.float32)

    rule = qt.QtRule(
        weight_qtype=jnp.float8_e4m3fn,
        act_qtype=jnp.float8_e4m3fn,
        bwd_qtype=bwd_qtype,
    )
    qt_mod = qwix_model.quantize_model(Mod(), qt.QtProvider([rule]))
    x = jax.random.normal(jax.random.key(0), (2, 8), dtype=jnp.bfloat16)
    variables = qt_mod.init(jax.random.key(1), x)
    out = qt_mod.apply(variables, x)
    self.assertEqual(out.dtype, jnp.float32)
    self.assertFalse(
        jnp.array_equal(out, out.astype(jnp.bfloat16).astype(jnp.float32))
    )
    dx, dw = jax.grad(
        lambda x, p: qt_mod.apply({"params": p}, x).sum(), argnums=(0, 1)
    )(x, variables["params"])
    self.assertEqual(dx.dtype, jnp.bfloat16)
    self.assertEqual(dw["w"].dtype, jnp.bfloat16)

  @parameterized.parameters("dot_general", "einsum")
  def test_additional_qt_config_preferred_element_type(self, op):
    class Mod(nn.Module):
      call_preferred_dtype: jax.typing.DTypeLike | None = None

      @nn.compact
      def __call__(self, x):
        w = self.param("w", nn.initializers.normal(), (8, 4), jnp.bfloat16)
        if op == "dot_general":
          return jax.lax.dot_general(
              x,
              w,
              (((1,), (0,)), ((), ())),
              preferred_element_type=self.call_preferred_dtype,
          )
        return jnp.einsum(
            "ab,bc->ac",
            x,
            w,
            preferred_element_type=self.call_preferred_dtype,
        )

    rule = qt.QtRule(
        weight_qtype=jnp.float8_e4m3fn,
        act_qtype=jnp.float8_e4m3fn,
        additional_qt_config={"preferred_element_type": jnp.float32},
    )
    x = jax.random.normal(jax.random.key(0), (2, 8), dtype=jnp.bfloat16)

    qt_mod = qwix_model.quantize_model(Mod(), qt.QtProvider([rule]))
    variables = qt_mod.init(jax.random.key(1), x)
    out = qt_mod.apply(variables, x)
    self.assertEqual(out.dtype, jnp.float32)
    self.assertFalse(
        jnp.array_equal(out, out.astype(jnp.bfloat16).astype(jnp.float32))
    )

    qt_override = qwix_model.quantize_model(
        Mod(call_preferred_dtype=jnp.bfloat16), qt.QtProvider([rule])
    )
    out_override = qt_override.apply(variables, x)
    self.assertEqual(out_override.dtype, jnp.bfloat16)

  @parameterized.product(
      feature_group_count=[2, 4],
      bwd_qtype=[None, jnp.int8],
  )
  def test_grouped_conv_qt_bwd_linen_and_nnx(
      self, feature_group_count, bwd_qtype
  ):
    rule = qt.QtRule(
        module_path=".*",
        weight_qtype=jnp.int8,
        act_qtype=jnp.int8,
        bwd_qtype=bwd_qtype,
    )
    x = jax.random.normal(jax.random.key(0), (2, 8, 8, 4), dtype=jnp.float32)

    linen_conv = nn.Conv(
        features=8,
        kernel_size=(3, 3),
        feature_group_count=feature_group_count,
        use_bias=False,
    )
    variables = linen_conv.init(jax.random.key(1), x)
    qt_linen_conv = qwix_model.quantize_model(linen_conv, qt.QtProvider([rule]))
    fp_dx, fp_dp = jax.grad(
        lambda inp, p: linen_conv.apply({"params": p}, inp).sum(),
        argnums=(0, 1),
    )(x, variables["params"])
    qt_dx, qt_dp = jax.grad(
        lambda inp, p: qt_linen_conv.apply({"params": p}, inp).sum(),
        argnums=(0, 1),
    )(x, variables["params"])
    self.assertEqual(qt_dx.shape, fp_dx.shape)
    self.assertEqual(qt_dp["kernel"].shape, fp_dp["kernel"].shape)
    self.assertLess(jnp.abs(fp_dx - qt_dx).mean() / jnp.abs(fp_dx).mean(), 0.05)
    self.assertLess(
        jnp.abs(fp_dp["kernel"] - qt_dp["kernel"]).mean()
        / jnp.abs(fp_dp["kernel"]).mean(),
        0.05,
    )

    nnx_conv = nnx.Conv(
        in_features=4,
        out_features=8,
        kernel_size=(3, 3),
        feature_group_count=feature_group_count,
        use_bias=False,
        rngs=nnx.Rngs(1),
    )
    qt_nnx_conv = qwix_model.quantize_model(nnx_conv, qt.QtProvider([rule]), x)
    fp_nnx_grads = nnx.grad(lambda m, inp: m(inp).sum(), argnums=(0, 1))(
        nnx_conv, x
    )
    qt_nnx_grads = nnx.grad(lambda m, inp: m(inp).sum(), argnums=(0, 1))(
        qt_nnx_conv, x
    )
    self.assertEqual(qt_nnx_grads[1].shape, fp_nnx_grads[1].shape)
    self.assertEqual(
        qt_nnx_grads[0].kernel[...].shape, fp_nnx_grads[0].kernel[...].shape
    )
    self.assertLess(
        jnp.abs(fp_nnx_grads[1] - qt_nnx_grads[1]).mean()
        / jnp.abs(fp_nnx_grads[1]).mean(),
        0.05,
    )
    self.assertLess(
        jnp.abs(
            fp_nnx_grads[0].kernel[...] - qt_nnx_grads[0].kernel[...]
        ).mean()
        / jnp.abs(fp_nnx_grads[0].kernel[...]).mean(),
        0.05,
    )

  def _maybe_block_dot_general_qt(self, weight_qtype):
    if weight_qtype is not None:
      return contextlib.nullcontext()
    return mock.patch.object(
        qt.dot_general_qt,
        "dot_general_qt",
        side_effect=AssertionError(
            "weight_qtype=None must bypass dot_general_qt"
        ),
    )

  def _assert_linen_sparsity_parity(
      self, mod, sparse_rule, ref_mod, inp, kern, cotangent, spec, axis
  ):
    n, m = (int(v) for v in spec.split(":"))
    qt_sp = qwix_model.quantize_model(mod, qt.QtProvider([sparse_rule]))

    def run_pair(x_in, k_in, ct):
      mask = sparsity.get_sparsity_mask(k_in, n, m, axis=axis)
      w_masked = jnp.where(mask, k_in, jnp.zeros_like(k_in))

      def loss(m_mod, xi, ki):
        out = m_mod.apply({"params": {"kernel": ki}}, xi)
        return jnp.sum(out * ct), out

      (_, out_sp), (dx_sp, dw_sp) = jax.value_and_grad(
          lambda xi, ki: loss(qt_sp, xi, ki),
          argnums=(0, 1),
          has_aux=True,
      )(x_in, k_in)
      (_, out_ref), (dx_ref, dw_ref) = jax.value_and_grad(
          lambda xi, ki: loss(ref_mod, xi, ki),
          argnums=(0, 1),
          has_aux=True,
      )(x_in, w_masked)
      return mask, out_sp, out_ref, dx_sp, dx_ref, dw_sp, dw_ref

    mask, out_sp, out_ref, dx_sp, dx_ref, dw_sp, dw_ref = jax.jit(run_pair)(
        inp, kern, cotangent
    )
    self.assertTrue(jnp.array_equal(out_sp, out_ref))
    self.assertTrue(jnp.array_equal(dx_sp, dx_ref))
    self.assertTrue(jnp.any(dw_sp[mask] != 0.0))
    self.assertTrue(jnp.array_equal(dw_sp, jnp.where(mask, dw_ref, 0.0)))
    return out_sp, dw_sp

  @parameterized.product(
      spec=("1:4", "2:4"),
      bwd_qtype=(None, jnp.float8_e4m3fn),
  )
  def test_weight_sparsity_fwd_and_bwd(self, spec, bwd_qtype):
    sparse_rule = qt.QtRule(
        weight_qtype=jnp.float8_e4m3fn,
        act_qtype=jnp.float8_e4m3fn,
        bwd_qtype=bwd_qtype,
        weight_sparsity=spec,
    )
    dense_rule = qt.QtRule(
        weight_qtype=jnp.float8_e4m3fn,
        act_qtype=jnp.float8_e4m3fn,
        bwd_qtype=bwd_qtype,
    )
    x = jax.random.normal(jax.random.key(0), (3, 16), jnp.float32) + 1.0
    w_in_out = jax.random.normal(jax.random.key(1), (16, 8), jnp.float32) + 2.0
    dout = jax.random.normal(jax.random.key(3), (3, 8), jnp.float32)
    dense = nn.Dense(features=8, use_bias=False)
    ref_mod = qwix_model.quantize_model(dense, qt.QtProvider([dense_rule]))
    self._assert_linen_sparsity_parity(
        dense, sparse_rule, ref_mod, x, w_in_out, dout, spec, axis=0
    )

  @parameterized.named_parameters(
      ("quantized", jnp.float8_e4m3fn, "1:4", jnp.float32),
      ("weight_only", None, "2:4", jnp.bfloat16),
  )
  def test_weight_sparsity_linen_layouts(self, weight_qtype, spec, dtype):
    sparse_rule = qt.QtRule(
        weight_qtype=weight_qtype,
        act_qtype=weight_qtype,
        bwd_qtype=weight_qtype,
        weight_sparsity=spec,
    )
    dense_rule = qt.QtRule(
        weight_qtype=weight_qtype,
        act_qtype=weight_qtype,
        bwd_qtype=weight_qtype,
    )
    x = (
        jax.random.normal(jax.random.key(0), (3, 16), jnp.float32) + 1.0
    ).astype(dtype)
    w_in_out = (
        jax.random.normal(jax.random.key(1), (16, 8), jnp.float32) + 2.0
    ).astype(dtype)
    w_out_in = (
        jax.random.normal(jax.random.key(2), (8, 16), jnp.float32) + 2.0
    ).astype(dtype)
    dout = jax.random.normal(jax.random.key(3), (3, 8), jnp.float32).astype(
        dtype
    )
    x_4d = (
        jax.random.normal(jax.random.key(4), (2, 3, 4, 8), jnp.float32) + 1.0
    ).astype(dtype)
    w_3d = (
        jax.random.normal(jax.random.key(5), (4, 8, 6), jnp.float32) + 2.0
    ).astype(dtype)
    dout_3d = jax.random.normal(
        jax.random.key(6), (2, 3, 6), jnp.float32
    ).astype(dtype)

    class TransposedDot(nn.Module):

      @nn.compact
      def __call__(self, inp):
        w = self.param("kernel", nn.initializers.ones, (8, 16), dtype)
        return jax.lax.dot_general(inp, w, (((1,), (1,)), ((), ())))

    class LhsDot(nn.Module):

      @nn.compact
      def __call__(self, inp):
        w = self.param("kernel", nn.initializers.ones, (16, 8), dtype)
        return jax.lax.dot_general(w, inp, (((0,), (1,)), ((), ())))

    class FlippedEinsum(nn.Module):

      @nn.compact
      def __call__(self, inp):
        w = self.param("kernel", nn.initializers.ones, (16, 8), dtype)
        return jnp.einsum("jk,ij->ki", w, inp)

    class MultiAxisEinsum(nn.Module):

      @nn.compact
      def __call__(self, inp):
        w = self.param("kernel", nn.initializers.ones, (4, 8, 6), dtype)
        return jnp.einsum("btnh,nhd->btd", inp, w)

    cases = (
        ("transposed_dot", TransposedDot(), x, w_out_in, dout, 1),
        ("lhs_dot", LhsDot(), x, w_in_out, dout.T, 0),
        ("flipped_einsum", FlippedEinsum(), x, w_in_out, dout.T, 0),
        ("multi_axis_einsum", MultiAxisEinsum(), x_4d, w_3d, dout_3d, 1),
    )
    with self._maybe_block_dot_general_qt(weight_qtype):
      for name, mod, inp, w, ct, axis in cases:
        with self.subTest(layout=name):
          if weight_qtype is None:
            ref_mod = mod
          else:
            ref_mod = qwix_model.quantize_model(
                mod, qt.QtProvider([dense_rule])
            )
          self._assert_linen_sparsity_parity(
              mod, sparse_rule, ref_mod, inp, w, ct, spec, axis=axis
          )

  @parameterized.named_parameters(
      ("quantized", jnp.float8_e4m3fn, "1:4", jnp.float32),
      ("weight_only", None, "2:4", jnp.bfloat16),
  )
  def test_weight_sparsity_nnx(self, weight_qtype, spec, dtype):
    n, m = (int(v) for v in spec.split(":"))
    sparse_rule = qt.QtRule(
        weight_qtype=weight_qtype,
        act_qtype=weight_qtype,
        bwd_qtype=weight_qtype,
        weight_sparsity=spec,
    )
    dense_rule = qt.QtRule(
        weight_qtype=weight_qtype,
        act_qtype=weight_qtype,
        bwd_qtype=weight_qtype,
    )
    x = (
        jax.random.normal(jax.random.key(0), (3, 16), jnp.float32) + 1.0
    ).astype(dtype)
    w_in_out = (
        jax.random.normal(jax.random.key(1), (16, 8), jnp.float32) + 2.0
    ).astype(dtype)
    dout = jax.random.normal(jax.random.key(3), (3, 8), jnp.float32).astype(
        dtype
    )
    x_4d = (
        jax.random.normal(jax.random.key(4), (2, 3, 4, 8), jnp.float32) + 1.0
    ).astype(dtype)
    w_3d = (
        jax.random.normal(jax.random.key(5), (4, 8, 6), jnp.float32) + 2.0
    ).astype(dtype)
    dout_3d = jax.random.normal(
        jax.random.key(6), (2, 3, 6), jnp.float32
    ).astype(dtype)

    def assert_nnx_parity(make_mod, inp, w, cotangent, axis):
      mask = sparsity.get_sparsity_mask(w, n, m, axis=axis)
      w_masked = jnp.where(mask, w, jnp.zeros_like(w))
      mod_sp = make_mod()
      mod_sp.kernel.value = w
      mod_ref = make_mod()
      mod_ref.kernel.value = w_masked
      qt_sp = qwix_model.quantize_model(
          mod_sp, qt.QtProvider([sparse_rule]), inp
      )
      if weight_qtype is None:
        qt_ref = mod_ref
      else:
        qt_ref = qwix_model.quantize_model(
            mod_ref, qt.QtProvider([dense_rule]), inp
        )
      # Dense master weights remain unmasked.
      self.assertEqual(qt_sp.kernel.value.dtype, dtype)
      self.assertTrue(jnp.array_equal(qt_sp.kernel.value, w))

      def nnx_loss(mod, x_in):
        out = mod(x_in)
        return jnp.sum(out * cotangent), out

      (_, out_sp), grads_sp = nnx.jit(
          nnx.value_and_grad(nnx_loss, argnums=(0, 1), has_aux=True)
      )(qt_sp, inp)
      (_, out_ref), grads_ref = nnx.jit(
          nnx.value_and_grad(nnx_loss, argnums=(0, 1), has_aux=True)
      )(qt_ref, inp)
      self.assertTrue(jnp.array_equal(out_sp, out_ref))
      self.assertTrue(jnp.array_equal(grads_sp[1], grads_ref[1]))
      self.assertTrue(jnp.any(grads_sp[0].kernel[...][mask] != 0.0))
      self.assertTrue(
          jnp.array_equal(
              grads_sp[0].kernel[...],
              jnp.where(mask, grads_ref[0].kernel[...], 0.0),
          )
      )

    with self._maybe_block_dot_general_qt(weight_qtype):
      with self.subTest(layer="nnx.Linear"):
        assert_nnx_parity(
            lambda: nnx.Linear(
                16,
                8,
                use_bias=False,
                dtype=dtype,
                param_dtype=dtype,
                rngs=nnx.Rngs(0),
            ),
            x,
            w_in_out,
            dout,
            axis=0,
        )
      with self.subTest(layer="nnx.Einsum"):
        assert_nnx_parity(
            lambda: nnx.Einsum(
                "btnh,nhd->btd",
                (4, 8, 6),
                bias_shape=None,
                dtype=dtype,
                param_dtype=dtype,
                rngs=nnx.Rngs(0),
            ),
            x_4d,
            w_3d,
            dout_3d,
            axis=1,
        )

  @parameterized.named_parameters(
      ("quantized", jnp.float8_e4m3fn, "1:4", jnp.float32),
      ("weight_only", None, "2:4", jnp.bfloat16),
  )
  def test_weight_sparsity_activation_only_dot_unmasked(
      self, weight_qtype, spec, dtype
  ):
    class AttnScoreMod(nn.Module):

      @nn.compact
      def __call__(self, q, k):
        w = self.param("w", nn.initializers.ones, (16, 8), dtype)
        proj = jax.lax.dot_general(q, w, (((1,), (0,)), ((), ())))
        scores_dg = jax.lax.dot_general(q, k, (((1,), (1,)), ((), ())))
        scores_ein = jnp.einsum("bi,ji->bj", q, k)
        return proj, scores_dg, scores_ein

    q = (
        jax.random.normal(jax.random.key(0), (3, 16), jnp.float32) + 1.0
    ).astype(dtype)
    k = (
        jax.random.normal(jax.random.key(1), (5, 16), jnp.float32) + 1.0
    ).astype(dtype)
    w = (
        jax.random.normal(jax.random.key(2), (16, 8), jnp.float32) + 2.0
    ).astype(dtype)
    sp_provider = qt.QtProvider([
        qt.QtRule(
            weight_qtype=weight_qtype,
            act_qtype=weight_qtype,
            weight_sparsity=spec,
            op_names=("dot_general", "einsum", "gmm"),
        )
    ])
    sp_mod = qwix_model.quantize_model(AttnScoreMod(), sp_provider)
    if weight_qtype is None:
      dense_provider = None
      dense_mod = AttnScoreMod()
    else:
      dense_provider = qt.QtProvider(
          [
              qt.QtRule(
                  weight_qtype=weight_qtype,
                  act_qtype=weight_qtype,
              )
          ]
      )
      dense_mod = qwix_model.quantize_model(AttnScoreMod(), dense_provider)
    with self._maybe_block_dot_general_qt(weight_qtype):
      (proj_sp, dg_sp, ein_sp), (proj_dense, dg_dense, ein_dense) = jax.jit(
          lambda p, q_in, k_in: (
              sp_mod.apply({"params": {"w": p}}, q_in, k_in),
              dense_mod.apply({"params": {"w": p}}, q_in, k_in),
          )
      )(w, q, k)
    self.assertFalse(jnp.array_equal(proj_sp, proj_dense))
    self.assertTrue(jnp.array_equal(dg_sp, dg_dense))
    self.assertTrue(jnp.array_equal(ein_sp, ein_dense))

    # Custom kernels querying get_current_rule('gmm') receive weight_sparsity.
    class _GmmRuleProbe(nn.Module):

      @nn.compact
      def __call__(self):
        return qconfig.get_current_rule("gmm")

    gmm_sp_rule = qwix_model.quantize_model(_GmmRuleProbe(), sp_provider).apply(
        {}
    )
    self.assertIsNotNone(gmm_sp_rule)
    self.assertEqual(gmm_sp_rule.weight_sparsity, spec)
    self.assertEqual(gmm_sp_rule.weight_qtype, weight_qtype)
    if dense_provider is None:
      self.assertIsNone(_GmmRuleProbe().apply({}))
    else:
      gmm_dense_rule = qwix_model.quantize_model(
          _GmmRuleProbe(), dense_provider
      ).apply({})
      self.assertIsNotNone(gmm_dense_rule)
      self.assertIsNone(gmm_dense_rule.weight_sparsity)

  @parameterized.product(
      use_einsum=(False, True),
      weight_qtype=(jnp.float8_e4m3fn, None),
  )
  def test_weight_sparsity_explicit_sharding_grad_and_vmap(
      self, use_einsum, weight_qtype
  ):
    mesh = jax.make_mesh(
        (2,),
        ("x",),
        axis_types=(jax.sharding.AxisType.Explicit,),
        devices=jax.devices()[:2],
    )
    pspec = jax.sharding.PartitionSpec
    rule = qt.QtRule(
        weight_qtype=weight_qtype,
        act_qtype=weight_qtype,
        bwd_qtype=weight_qtype,
        weight_sparsity="1:4",
    )

    x_raw = jax.random.normal(jax.random.key(0), (4, 8), jnp.float32) + 1.0
    w_raw = jax.random.normal(jax.random.key(1), (8, 6), jnp.float32) + 2.0

    qt_unsharded = qwix_model.quantize_model(
        _ExplicitSparseMod(use_einsum=use_einsum), qt.QtProvider([rule])
    )
    qt_sharded = qwix_model.quantize_model(
        _ExplicitSparseMod(use_einsum=use_einsum, out_spec=pspec("x", None)),
        qt.QtProvider([rule]),
    )

    def _unsharded_ref(inp, w):
      mask = sparsity.get_sparsity_mask(w, 1, 4, axis=0)

      def _loss(x_in, w_in):
        out = qt_unsharded.apply({"params": {"kernel": w_in}}, x_in)
        return jnp.sum(out), out

      (_, out_0), (dx, dw) = jax.value_and_grad(
          _loss, argnums=(0, 1), has_aux=True
      )(inp, w)
      inp_half = inp * 0.5
      out_1 = qt_unsharded.apply({"params": {"kernel": w}}, inp_half)
      return (
          mask,
          dx,
          dw,
          jnp.stack([out_0, out_1]),
          jnp.stack([inp, inp_half]),
      )

    mask, dx_ref, dw_ref, out_ref_vm, x_pair = jax.jit(_unsharded_ref)(
        x_raw, w_raw
    )

    with jax.set_mesh(mesh):
      x_sh = jax.device_put(x_raw, pspec("x", None))
      w_red = jax.device_put(w_raw, pspec(None, None, reduced={"x"}))
      x_batched = jax.device_put(x_pair, pspec(None, "x", None))
      w_k = jax.device_put(w_raw, pspec("x", None))

      def _sharded_all(x_in, w_r, x_b, w_sh):
        dx, dw = jax.grad(
            lambda xi, wi: jnp.sum(
                qt_sharded.apply({"params": {"kernel": wi}}, xi)
            ),
            argnums=(0, 1),
        )(x_in, w_r)
        out_v = jax.vmap(
            lambda xi: qt_sharded.apply({"params": {"kernel": w_sh}}, xi)
        )(x_b)
        return dx, dw, out_v

      dx_red, dw_red, out_vm = jax.jit(_sharded_all)(
          x_sh, w_red, x_batched, w_k
      )
      self.assertEqual(dx_red.sharding.spec, pspec("x", None))
      self.assertEqual(dw_red.sharding.spec, pspec(None, None, unreduced={"x"}))
      dw_resolved = jax.sharding.reshard(dw_red, pspec(None, None))
      self.assertTrue(jnp.all(dw_resolved[~mask] == 0.0))
      # Sharded vs unsharded contractions can differ by ~1 ULP in float32.
      self.assertTrue(jnp.allclose(dx_red, dx_ref, rtol=1e-5, atol=1e-5))
      self.assertTrue(jnp.allclose(dw_resolved, dw_ref, rtol=1e-5, atol=1e-5))

      # vmap over explicit mesh with sharded contracting axis.
      self.assertEqual(out_vm.shape, (2, 4, 6))
      out_vm_resolved = jax.sharding.reshard(out_vm, pspec(None, None, None))
      self.assertTrue(
          jnp.allclose(out_vm_resolved, out_ref_vm, rtol=1e-5, atol=1e-5)
      )

  def test_weight_sparsity_explicit_sharding_partial_group_error(self):
    mesh = jax.make_mesh(
        (2,),
        ("x",),
        axis_types=(jax.sharding.AxisType.Explicit,),
        devices=jax.devices()[:2],
    )
    pspec = jax.sharding.PartitionSpec
    rule = qt.QtRule(
        weight_qtype=jnp.float8_e4m3fn,
        act_qtype=jnp.float8_e4m3fn,
        weight_sparsity="1:4",
    )

    qt_mod = qwix_model.quantize_model(
        _ExplicitSparseMod(out_spec=pspec("x", None)), qt.QtProvider([rule])
    )
    # Partial-group shard along contracting axis (4 / 2 = 2, not div by 4).
    with jax.set_mesh(mesh):
      x_sh = jax.device_put(jnp.ones((4, 4)), pspec("x", None))
      w_bad = jax.device_put(jnp.ones((4, 6)), pspec("x", None))
      with self.assertRaisesRegex(ValueError, "Shard size 2 along sparse axis"):
        qt_mod.apply({"params": {"kernel": w_bad}}, x_sh)

  def test_weight_sparsity_errors_and_subclasses(self):
    # QtProvider subclass rejects weight_sparsity but allows None.
    class _SubQtProvider(qt.QtProvider):
      pass

    sub_provider = _SubQtProvider([qt.QtRule(weight_qtype=jnp.float8_e4m3fn)])
    self.assertLen(sub_provider._rules, 1)
    self.assertIsNone(sub_provider._rules[0].weight_sparsity)
    for wq in (jnp.float8_e4m3fn, None):
      with self.subTest(subclass_wq=wq):
        with self.assertRaisesRegex(
            NotImplementedError,
            "_SubQtProvider does not support weight_sparsity",
        ):
          _SubQtProvider([qt.QtRule(weight_qtype=wq, weight_sparsity="1:4")])

    # QtRule subclass with extra fields must not crash _init_rule.
    @dataclasses.dataclass(frozen=True, kw_only=True)
    class _SubQtRule(qt.QtRule):
      extra_flag: bool = False

    for sub_rule in (
        _SubQtRule(weight_qtype=jnp.float8_e4m3fn, extra_flag=True),
        _SubQtRule(
            weight_qtype=jnp.float8_e4m3fn,
            weight_sparsity="1:4",
            extra_flag=True,
        ),
        _SubQtRule(weight_sparsity="2:4", extra_flag=True),
    ):
      with self.subTest(sub_rule=sub_rule):
        provider = qt.QtProvider([sub_rule])
        self.assertIsInstance(provider._rules[0], _SubQtRule)
        self.assertTrue(provider._rules[0].extra_flag)

    # weight_qtype=None with weight_sparsity rejects mixed quantization options.
    mixed_option_cases = (
        {"act_qtype": jnp.float8_e4m3fn},
        {"bwd_qtype": jnp.float8_e4m3fn},
        {"tile_size": 4},
        {"weight_calibration_method": "minmax"},
        {"act_calibration_method": "absmax"},
        {"act_calibration_method": "minmax"},
        {"bwd_calibration_method": "minmax"},
        {"act_batch_axes": (0, 1)},
        {"bwd_stochastic_rounding": "uniform"},
        {"bwd_weight_grad_tile_size": 4},
        {"channelwise_noise_axes": (1,)},
        {"disable_channelwise_axes": True},
        {"additional_qt_config": {"use_original_residuals": True}},
    )
    for opt_kwargs in mixed_option_cases:
      opt_name = next(iter(opt_kwargs))
      with self.subTest(opt_kwargs=opt_kwargs):
        with self.assertRaisesRegex(
            NotImplementedError,
            "weight_sparsity with weight_qtype=None does not support.*"
            f"{opt_name}",
        ):
          qt.QtProvider([qt.QtRule(weight_sparsity="2:4", **opt_kwargs)])

    for wq in (jnp.float8_e4m3fn, None):
      with self.subTest(prune_wq=wq):
        with self.assertRaisesRegex(
            NotImplementedError,
            "QtProvider does not support weight_sparsity_prune",
        ):
          qt.QtProvider([
              qt.QtRule(
                  weight_qtype=wq,
                  weight_sparsity="1:4",
                  weight_sparsity_prune=True,
              )
          ])

    with self.assertRaisesRegex(
        ValueError, r"Cannot set both weight_sparsity.*sparsity_rule"
    ):
      qt.QtProvider([
          qt.QtRule(
              weight_qtype=jnp.float8_e4m3fn,
              weight_sparsity="1:4",
              additional_qt_config={
                  "sparsity_rule": sparsity.SparsityRule(
                      weight_sparsity_n=2, weight_sparsity_m=4
                  )
              },
          )
      ])

    # Base QuantizationRule converts to QtRule without dropping weight_sparsity.
    x_base = jax.random.normal(jax.random.key(0), (2, 8), jnp.float32) + 1.0
    w_base = jax.random.normal(jax.random.key(1), (8, 4), jnp.float32) + 2.0
    dense_base = nn.Dense(features=4, use_bias=False)
    for wq, spec in ((jnp.float8_e4m3fn, "1:4"), (None, "2:4")):
      with self.subTest(base_rule_wq=wq):
        base_provider = qt.QtProvider([
            qconfig.QuantizationRule(
                weight_qtype=wq, act_qtype=wq, weight_sparsity=spec
            )
        ])
        qt_provider = qt.QtProvider(
            [qt.QtRule(weight_qtype=wq, act_qtype=wq, weight_sparsity=spec)]
        )
        mod_from_base = qwix_model.quantize_model(dense_base, base_provider)
        mod_from_qt = qwix_model.quantize_model(dense_base, qt_provider)
        self.assertTrue(
            jnp.array_equal(
                jax.jit(
                    lambda w, x, mb=mod_from_base: mb.apply(
                        {"params": {"kernel": w}}, x
                    )
                )(w_base, x_base),
                jax.jit(
                    lambda w, x, mq=mod_from_qt: mq.apply(
                        {"params": {"kernel": w}}, x
                    )
                )(w_base, x_base),
            )
        )

    for bad_spec, err_re in (
        ("1:5", "0 < n < m <= 4"),
        (64, "as an 'N:M' string"),
    ):
      with self.subTest(bad_spec=bad_spec):
        with self.assertRaisesRegex(ValueError, err_re):
          qt.QtProvider([
              qt.QtRule(
                  weight_qtype=jnp.float8_e4m3fn,
                  # Intentional non-str input to verify runtime validation.
                  weight_sparsity=bad_spec,  # pyrefly: ignore[bad-argument-type]
              )
          ])

    for wq, spec in ((jnp.float8_e4m3fn, "1:4"), (None, "2:4")):
      sp_provider = qt.QtProvider(
          [qt.QtRule(weight_qtype=wq, weight_sparsity=spec)]
      )
      for op, err_re in (
          ("conv_general_dilated", "conv_general_dilated does not support"),
          ("ragged_dot", "ragged_dot does not support"),
      ):
        with self.subTest(wq=wq, op=op):
          x_op = jnp.ones(_INTERCEPTED_OPS[op][2], dtype=jnp.float32)
          mod = qwix_model.quantize_model(_OpModule(op), sp_provider)
          with self.assertRaisesRegex(NotImplementedError, err_re):
            mod.init(jax.random.key(0), x_op)

    class _VecDot(nn.Module):

      @nn.compact
      def __call__(self, inp):
        w = self.param("w", nn.initializers.ones, (8,))
        return jax.lax.dot_general(inp, w, (((1,), (0,)), ((), ())))

    class _NoContractEinsum(nn.Module):

      @nn.compact
      def __call__(self, inp):
        w = self.param("w", nn.initializers.ones, (4, 8))
        return jnp.einsum("ij,jk->ijk", inp, w)

    for wq in (jnp.float8_e4m3fn, None):
      sp_provider = qt.QtProvider(
          [qt.QtRule(weight_qtype=wq, weight_sparsity="1:4")]
      )
      with self.subTest(vec_wq=wq):
        vec_mod = qwix_model.quantize_model(_VecDot(), sp_provider)
        with self.assertRaisesRegex(ValueError, "rank >= 2"):
          vec_mod.init(jax.random.key(0), jnp.ones((2, 8)))
      with self.subTest(no_contract_wq=wq):
        no_contract_mod = qwix_model.quantize_model(
            _NoContractEinsum(), sp_provider
        )
        with self.assertRaisesRegex(ValueError, "contracting axis"):
          no_contract_mod.init(jax.random.key(0), jnp.ones((2, 4)))

    bf16_sp_provider = qt.QtProvider([qt.QtRule(weight_sparsity="2:4")])

    class _TwoWeightsMod(nn.Module):
      use_einsum: bool = False

      @nn.compact
      def __call__(self, unused_inp):
        w1 = self.param("w1", nn.initializers.ones, (4, 8))
        w2 = self.param("w2", nn.initializers.ones, (8, 4))
        if self.use_einsum:
          return jnp.einsum("ab,bc->ac", w1, w2)
        return jax.lax.dot_general(w1, w2, (((1,), (0,)), ((), ())))

    for use_einsum in (False, True):
      with self.subTest(two_weights_einsum=use_einsum):
        mod = qwix_model.quantize_model(
            _TwoWeightsMod(use_einsum=use_einsum), bf16_sp_provider
        )
        with self.assertRaisesRegex(
            ValueError, "lhs and rhs cannot both be weights"
        ):
          mod.init(jax.random.key(0), jnp.ones((2, 4)))

    class _ThreeOpEinsum(nn.Module):

      @nn.compact
      def __call__(self, inp):
        w1 = self.param("w1", nn.initializers.ones, (8, 4))
        w2 = self.param("w2", nn.initializers.ones, (4, 4))
        return jnp.einsum("ab,bc,cd->ad", inp, w1, w2)

    three_op_mod = qwix_model.quantize_model(_ThreeOpEinsum(), bf16_sp_provider)
    with self.assertRaisesRegex(ValueError, "supports only binary einsum"):
      three_op_mod.init(jax.random.key(0), jnp.ones((2, 8)))

    class _Scale1DEinsum(nn.Module):

      @nn.compact
      def __call__(self, inp):
        scale = self.param("scale", nn.initializers.ones, (8,))
        return jnp.einsum("bd,d->bd", inp, scale)

    scale_mod = qwix_model.quantize_model(_Scale1DEinsum(), bf16_sp_provider)
    with self.assertRaisesRegex(ValueError, "rank >= 2"):
      scale_mod.init(jax.random.key(0), jnp.ones((2, 8)))

  @parameterized.product(
      spec=("1:4", "2:4"),
      dtype=(jnp.bfloat16, jnp.float32),
  )
  def test_weight_only_sparsity_fwd_bwd_and_jvp(self, spec, dtype):
    n, m = (int(v) for v in spec.split(":"))
    sparse_rule = qt.QtRule(weight_sparsity=spec)
    x = (
        jax.random.normal(jax.random.key(0), (3, 16), jnp.float32) + 1.0
    ).astype(dtype)
    w = (
        jax.random.normal(jax.random.key(1), (16, 8), jnp.float32) + 2.0
    ).astype(dtype)
    dout = jax.random.normal(jax.random.key(2), (3, 8), jnp.float32).astype(
        dtype
    )
    dense = nn.Dense(features=8, use_bias=False, dtype=dtype, param_dtype=dtype)

    with self._maybe_block_dot_general_qt(None):
      out_sp, dw_sp = self._assert_linen_sparsity_parity(
          dense, sparse_rule, dense, x, w, dout, spec, axis=0
      )
      self.assertEqual(out_sp.dtype, dtype)
      self.assertEqual(dw_sp.dtype, dtype)

      qt_sp = qwix_model.quantize_model(dense, qt.QtProvider([sparse_rule]))

      def run_jvp(inp, kern):
        mask = sparsity.get_sparsity_mask(kern, n, m, axis=0)
        w_masked = jnp.where(mask, kern, jnp.zeros_like(kern))
        dw_tan = jnp.ones_like(kern)
        _, jvp_sp = jax.jvp(
            lambda k: qt_sp.apply({"params": {"kernel": k}}, inp),
            (kern,),
            (dw_tan,),
        )
        _, jvp_ref = jax.jvp(
            lambda k: dense.apply({"params": {"kernel": k}}, inp),
            (w_masked,),
            (jnp.where(mask, dw_tan, jnp.zeros_like(dw_tan)),),
        )
        return jvp_sp, jvp_ref

      jvp_sp, jvp_ref = jax.jit(run_jvp)(x, w)
      self.assertTrue(jnp.array_equal(jvp_sp, jvp_ref))

  def test_weight_only_sparsity_preserves_unquantized_options(self):
    x = (
        jax.random.normal(jax.random.key(0), (2, 8), jnp.float32) + 1.0
    ).astype(jnp.bfloat16)
    w = (
        jax.random.normal(jax.random.key(1), (8, 4), jnp.float32) + 2.0
    ).astype(jnp.bfloat16)
    mask = sparsity.get_sparsity_mask(w, 2, 4, axis=0)
    w_masked = jnp.where(mask, w, jnp.zeros_like(w))
    provider = qt.QtProvider([qt.QtRule(weight_sparsity="2:4")])

    class DotOptsMod(nn.Module):

      @nn.compact
      def __call__(self, inp, **opts):
        kern = self.param("kernel", nn.initializers.ones, (8, 4), jnp.bfloat16)
        return jax.lax.dot_general(inp, kern, (((1,), (0,)), ((), ())), **opts)

    jax_dot_general = jax.lax.dot_general

    def dot_general_strip_ro(*args, reduction_order=None, **kwargs):
      del reduction_order  # Older JAX releases may not support it yet.
      return jax_dot_general(*args, **kwargs)

    dot_mod = qwix_model.quantize_model(DotOptsMod(), provider)
    with mock.patch.object(
        jax.lax, "dot_general", side_effect=dot_general_strip_ro
    ) as mock_dg:
      out_dg = dot_mod.apply(
          {"params": {"kernel": w}},
          x,
          precision=jax.lax.Precision.HIGHEST,
          preferred_element_type=jnp.float32,
          reduction_order="linear",
      )
      self.assertEqual(out_dg.dtype, jnp.float32)
      self.assertEqual(
          mock_dg.call_args.kwargs["precision"], jax.lax.Precision.HIGHEST
      )
      self.assertEqual(
          mock_dg.call_args.kwargs["preferred_element_type"], jnp.float32
      )
      self.assertEqual(mock_dg.call_args.kwargs["reduction_order"], "linear")
      self.assertTrue(jnp.array_equal(mock_dg.call_args.args[1], w_masked))
      # Unknown future kwargs pass through to jax.lax.dot_general unchanged.
      with self.assertRaises(TypeError):
        dot_mod.apply({"params": {"kernel": w}}, x, new_option="val")
      self.assertEqual(mock_dg.call_args.kwargs["new_option"], "val")

    class EinsumOptsMod(nn.Module):

      @nn.compact
      def __call__(self, inp, **opts):
        kern = self.param("kernel", nn.initializers.ones, (8, 4), jnp.bfloat16)
        return jnp.einsum("ab,bc->ac", inp, kern, **opts)

    ein_mod = qwix_model.quantize_model(EinsumOptsMod(), provider)
    seen_calls = []

    def positional_only_dg(
        lhs,
        rhs,
        dimension_numbers,
        precision,
        /,
        preferred_element_type=None,
        **dg_kwargs,
    ):
      seen_calls.append((rhs, precision, preferred_element_type, dg_kwargs))
      return jax.lax.dot_general(
          lhs,
          rhs,
          dimension_numbers,
          precision=precision,
          preferred_element_type=preferred_element_type,
          **dg_kwargs,
      )

    out_ein = ein_mod.apply(
        {"params": {"kernel": w}},
        x,
        precision=jax.lax.Precision.HIGHEST,
        preferred_element_type=jnp.float32,
        _dot_general=positional_only_dg,
        optimize="greedy",
    )
    self.assertEqual(out_ein.dtype, jnp.float32)
    self.assertLen(seen_calls, 1)
    seen_rhs, seen_prec, seen_pref, _ = seen_calls[0]
    self.assertTrue(jnp.array_equal(seen_rhs, w_masked))
    self.assertEqual(seen_prec, jax.lax.Precision.HIGHEST)
    self.assertEqual(seen_pref, jnp.float32)
    self.assertTrue(jnp.array_equal(out_ein, out_dg))

    # reduction_order and unknown future kwargs pass through to jnp.einsum.
    jax_einsum = jnp.einsum

    def einsum_strip_ro(*args, reduction_order=None, **kwargs):
      del reduction_order  # Older JAX releases may not support it yet.
      return jax_einsum(*args, **kwargs)

    with mock.patch.object(
        jnp, "einsum", side_effect=einsum_strip_ro
    ) as mock_ein:
      ein_mod.apply({"params": {"kernel": w}}, x, reduction_order="linear")
      self.assertEqual(mock_ein.call_args.kwargs["reduction_order"], "linear")
      self.assertIsNot(
          mock_ein.call_args.kwargs["_dot_general"], jax.lax.dot_general
      )
      with self.assertRaises(TypeError):
        ein_mod.apply({"params": {"kernel": w}}, x, new_option="val")
      self.assertEqual(mock_ein.call_args.kwargs["new_option"], "val")


if __name__ == "__main__":
  absltest.main()

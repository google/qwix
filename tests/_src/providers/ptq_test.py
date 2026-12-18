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
import functools
import os
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
from flax import linen as nn
from flax import nnx
import jax
from jax import export
from jax import numpy as jnp
from jax.experimental import pallas as pl
from qwix._src import model as qwix_model
from qwix._src import qconfig
from qwix._src.core import mxfp_dot
from qwix._src.providers import boxed_param
from qwix._src.providers import ptq
from qwix._src.providers import qt
from qwix._src.utils import flax_util

os.environ["XLA_FLAGS"] = "--xla_force_host_platform_device_count=4"


# The ops that PtqProvider intercepts: (module of the JAX function, a call of
# the op on an activation x and a weight w, shape of x, shape of w).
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
    "dot": (jnp, lambda op, x, w, **o: op(x, w, **o), (2, 3), (3, 4)),
}


class _OpModule(nn.Module):
  """Calls an intercepted op on x and a weight, with the given options."""

  op: str
  # If set, calls the op of this provider instead of the JAX function.
  provider: ptq.PtqProvider | None = None

  @nn.compact
  def __call__(self, x, **options):
    jax_module, call, _, w_shape = _INTERCEPTED_OPS[self.op]
    w = self.param("w", nn.initializers.ones, w_shape)
    op_owner = jax_module if self.provider is None else self.provider
    return call(getattr(op_owner, self.op), x, w, **options)


class PtqTest(parameterized.TestCase):

  @parameterized.named_parameters(
      dict(
          testcase_name="dot_general",
          op="dot_general",
          jax_module=jax.lax,
          jax_fn="dot_general",
          expected_kwargs=dict(
              precision=None, preferred_element_type=None, out_sharding=None
          ),
      ),
      dict(
          testcase_name="einsum",
          op="einsum",
          jax_module=jnp,
          jax_fn="einsum",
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
          jax_module=jax.lax,
          jax_fn="conv_general_dilated",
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
      # The jnp.dot override calls dot_general, which then calls JAX.
      dict(
          testcase_name="dot",
          op="dot",
          jax_module=jax.lax,
          jax_fn="dot_general",
          expected_kwargs=dict(
              precision=None, preferred_element_type=None, out_sharding=None
          ),
      ),
  )
  def test_unquantized_op_passes_options_unchanged(
      self, op, jax_module, jax_fn, expected_kwargs
  ):
    x = jnp.ones(_INTERCEPTED_OPS[op][2], dtype=jnp.float32)
    mod = _OpModule(op, provider=ptq.PtqProvider([]))
    with mock.patch.object(
        jax_module, jax_fn, wraps=getattr(jax_module, jax_fn)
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

  # Not "dot": Qwix passes the options of jnp.dot to jax.lax.dot_general, whose
  # error names a different function. The test above covers it instead.
  @parameterized.parameters("dot_general", "einsum", "conv_general_dilated")
  def test_unquantized_op_rejects_unknown_option_like_jax(self, op):
    x = jnp.ones(_INTERCEPTED_OPS[op][2], dtype=jnp.float32)
    mod = _OpModule(op)
    # JAX itself rejects the made-up option, with or without Qwix.
    with self.assertRaises(TypeError) as jax_error:
      mod.init(jax.random.key(0), x, new_option="x")
    ptq_mod = qwix_model.quantize_model(mod, ptq.PtqProvider([]))
    with self.assertRaises(TypeError) as ptq_error:
      ptq_mod.init(jax.random.key(0), x, new_option="x")
    self.assertEqual(str(ptq_error.exception), str(jax_error.exception))

  @parameterized.parameters(*_INTERCEPTED_OPS)
  def test_quantized_op_options(self, op):
    x = jnp.ones(_INTERCEPTED_OPS[op][2], dtype=jnp.float32)
    expected, _ = _OpModule(op).init_with_output(jax.random.key(0), x)
    rule = qconfig.QuantizationRule(weight_qtype=jnp.int8, act_qtype=jnp.int8)
    mod = qwix_model.quantize_model(_OpModule(op), ptq.PtqProvider([rule]))
    # Options that Qwix does not know are ignored, like precision.
    y, _ = mod.init_with_output(jax.random.key(0), x, new_option="x")
    self.assertEqual(y.shape, expected.shape)
    with self.assertRaisesRegex(NotImplementedError, "reduction_order"):
      mod.init(jax.random.key(0), x, reduction_order="linear")

  def test_nn_ptq(self):
    dense = nn.Dense(
        features=5,
        kernel_init=nn.with_partitioning(
            nn.initializers.lecun_normal(), ("contraction", "remaining")
        ),
    )
    q_rules = [
        qconfig.QuantizationRule(
            module_path=".*", weight_qtype=jnp.int8, tile_size=4
        ),
    ]
    ptq_dense = qwix_model.quantize_model(dense, ptq.PtqProvider(q_rules))
    model_input = jnp.ones((10, 12))
    # PTQ model can be initialized, both actually and in eval_shape.
    ptq_params = ptq_dense.init(jax.random.key(0), model_input)["params"]
    ptq_abs_params = jax.eval_shape(
        ptq_dense.init, jax.random.key(0), model_input
    )["params"]
    qw = ptq_abs_params["kernel"]

    # Test PTQ param structure.
    self.assertIsInstance(qw, boxed_param.WithAux)
    qw = qw.array
    self.assertIsInstance(qw.qvalue, nn.Partitioned)
    self.assertIsInstance(qw.scale, nn.Partitioned)
    self.assertEqual(qw.qvalue.value.dtype, jnp.int8)
    self.assertEqual(qw.qvalue.value.shape, (12, 5))
    self.assertEqual(qw.qvalue.names, ("contraction", "remaining"))
    self.assertEqual(qw.scale.value.shape, (3, 5))
    self.assertEqual(qw.scale.names, ("contraction", "remaining"))

    # Test param quantization.
    orig_params = dense.init(jax.random.key(0), model_input)["params"]
    orig_params = nn.unbox(orig_params)
    quantized_params = ptq.quantize_params(orig_params, ptq_abs_params)
    # They should have the same structure.
    jax.tree.map(lambda *_: ..., quantized_params, ptq_abs_params)
    # The result should be the same as ptq_params, because ptq_dense.init
    # also performs the correct quantization for the params.
    jax.tree.map_with_path(
        lambda kp, x, y: self.assertTrue(jnp.allclose(x, y), kp),
        quantized_params,
        nn.unbox(ptq_params),
    )
    # Ensure that the model can be called.
    ptq_dense.apply({"params": quantized_params}, model_input)

    # nn model shouldn't allow implicit quantization.
    with self.assertRaises(ValueError):
      ptq_dense.apply({"params": orig_params}, model_input)

  @parameterized.parameters("absmax", "minmax", "rms,7")
  def test_nn_srq(self, act_calibration_method):
    dense = nn.Dense(features=5)
    q_rules = [
        qconfig.QuantizationRule(
            module_path=".*",
            weight_qtype=jnp.int8,
            act_qtype=jnp.int8,
            act_static_scale=True,
            act_calibration_method=act_calibration_method,
        ),
    ]

    # QT to generate quant_stats.
    qt_dense = qwix_model.quantize_model(dense, qt.QtProvider(q_rules))
    model_input = jnp.ones((10, 12))
    qt_variables = qt_dense.init(jax.random.key(0), model_input)
    quant_stat = qt_variables["quant_stats"]["dot_general0_lhs"]
    self.assertEqual(quant_stat["count"].shape, ())
    self.assertEqual(quant_stat["count"], 0)
    if act_calibration_method == "minmax":
      self.assertEqual(quant_stat["sum_of_min"].shape, (1, 1))
      self.assertEqual(quant_stat["sum_of_max"].shape, (1, 1))
    else:
      self.assertEqual(quant_stat["sum_of_absmax"].shape, (1, 1))

    # Run the model to initialize the quant_stats.
    _, new_vars = qt_dense.apply(
        qt_variables, model_input, mutable="quant_stats"
    )
    quant_stats = new_vars["quant_stats"]
    self.assertEqual(quant_stats["dot_general0_lhs"]["count"], 1)

    # PTQ.
    ptq_dense = qwix_model.quantize_model(dense, ptq.PtqProvider(q_rules))
    ptq_abs_params = jax.eval_shape(
        ptq_dense.init, jax.random.key(0), model_input
    )["params"]
    self.assertIn("dot_general0_lhs_scale", ptq_abs_params)
    self.assertIsInstance(
        ptq_abs_params["dot_general0_lhs_scale"], boxed_param.WithAux
    )
    self.assertEqual(
        ptq_abs_params["dot_general0_lhs_scale"].array.shape, (1, 1)
    )
    if act_calibration_method == "minmax":
      self.assertIn("dot_general0_lhs_zero_point", ptq_abs_params)
      self.assertEqual(
          ptq_abs_params["dot_general0_lhs_zero_point"].shape, (1, 1)
      )

    quantized_params = ptq.quantize_params(
        qt_variables["params"], ptq_abs_params, quant_stats
    )
    # They should have the same structure.
    jax.tree.map(lambda *_: ..., quantized_params, ptq_abs_params)
    # Ensure that the model can be called.
    ptq_dense.apply({"params": quantized_params}, model_input)

  def test_nnx_ptq(self):
    mesh = jax.make_mesh(
        (2, 2),
        ("contraction", "remaining"),
        axis_types=(jax.sharding.AxisType.Auto,)
        * len(("contraction", "remaining")),
    )
    q_rules = [
        qconfig.QuantizationRule(
            module_path=".*", weight_qtype=jnp.int8, tile_size=4
        ),
    ]

    model_input = jnp.ones((10, 12))
    with jax.set_mesh(mesh):
      fp_linear = nnx.Linear(
          in_features=12,
          out_features=6,
          rngs=nnx.Rngs(0),
          kernel_init=nnx.with_partitioning(
              nnx.initializers.lecun_normal(), ("contraction", "remaining")
          ),
      )
      # Weight quantization method 1: use quantize_model to convert both the
      # model and params, i.e., implicit quantization.
      ptq_linear = qwix_model.quantize_model(
          fp_linear,
          ptq.PtqProvider(q_rules),
          model_input,
      )
    # Test PTQ param structure.
    qw = ptq_linear.kernel
    self.assertIsInstance(qw, boxed_param.WithAux)
    qw = qw.array
    self.assertEqual(qw.qvalue.dtype, jnp.int8)
    self.assertEqual(qw.qvalue.shape, (12, 6))
    self.assertEqual(qw.qvalue.sharding_names, ("contraction", "remaining"))
    self.assertEqual(qw.scale.shape, (3, 6))
    self.assertEqual(qw.scale.sharding_names, ("contraction", "remaining"))

    # Weight quantization method 2: call quantize_model in eval_shape and
    # quantize_params.
    with jax.set_mesh(mesh):
      abs_ptq_linear = nnx.eval_shape(
          lambda: qwix_model.quantize_model(
              fp_linear,
              ptq.PtqProvider(q_rules),
              model_input,
          ),
      )
    # Test manual quantize_params.
    orig_params = nnx.state(fp_linear, nnx.Param)
    orig_params = nnx.to_pure_dict(orig_params)
    quantized_params = ptq.quantize_params(orig_params, abs_ptq_linear)
    # quantized_params can be updated to abs_ptq_linear.
    nnx.update(abs_ptq_linear, quantized_params)
    # Ensure that the model can be called.
    abs_ptq_linear(model_input)

    # The two methods should produce the same result.
    jax.tree.map_with_path(
        lambda kp, x, y: self.assertTrue(jnp.allclose(x, y), f"{kp} {x} {y}"),
        nnx.state(abs_ptq_linear),
        nnx.state(ptq_linear),
    )

  def test_nnx_einsum_sharding_ptq(self):
    mesh = jax.make_mesh(
        (2, 2),
        ("fsdp", "tp"),
        axis_types=(jax.sharding.AxisType.Auto,) * len(("fsdp", "tp")),
    )
    q_rules = [
        qconfig.QuantizationRule(
            module_path=".*", weight_qtype=jnp.int8, tile_size=4
        ),
    ]

    model_input = jnp.ones((10, 1, 16))
    with jax.set_mesh(mesh):
      fp_einsum = nnx.Einsum(
          "btd,dnh->btnh",
          (16, 8, 10),
          (8, 10),
          rngs=nnx.Rngs(0),
          kernel_init=nnx.with_partitioning(
              nnx.initializers.lecun_normal(), ("fsdp", "tp", None)
          ),
          bias_init=nnx.with_partitioning(nnx.initializers.zeros, ("tp", None)),
      )

    # Shard the fp_einsum model in-place.
    unsharded_state = nnx.state(fp_einsum)
    sharding = nnx.get_named_sharding(unsharded_state, mesh)
    sharded_state = jax.device_put(unsharded_state, sharding)
    nnx.update(fp_einsum, sharded_state)
    self.assertEqual(fp_einsum.kernel.sharding_names, ("fsdp", "tp", None))
    self.assertEqual(
        fp_einsum.kernel.value.sharding.spec,
        jax.sharding.PartitionSpec("fsdp", "tp", None),
    )
    self.assertEqual(fp_einsum.bias.sharding_names, ("tp", None))
    self.assertEqual(
        fp_einsum.bias.value.sharding.spec,
        jax.sharding.PartitionSpec("tp", None),
    )

    with jax.set_mesh(mesh):
      # PTQ method 1: use quantize_model to convert both the model and params.
      ptq_einsum = qwix_model.quantize_model(
          fp_einsum,
          ptq.PtqProvider(q_rules),
          model_input,
      )

    def get_canonical_pspec(x: jax.Array):
      """The sharding.spec may be shorter than the ndim."""
      return jax.sharding.PartitionSpec(
          *(tuple(x.sharding.spec) + (None,) * (x.ndim - len(x.sharding.spec)))
      )

    # Test PTQ param structure.
    qw = ptq_einsum.kernel
    self.assertIsInstance(qw, boxed_param.WithAux)
    qw = qw.array
    self.assertEqual(qw.qvalue.dtype, jnp.int8)
    self.assertEqual(qw.qvalue.shape, (16, 8, 10))
    self.assertEqual(qw.qvalue.sharding_names, ("fsdp", "tp", None))
    self.assertEqual(
        get_canonical_pspec(qw.qvalue.value),
        jax.sharding.PartitionSpec("fsdp", "tp", None),
    )
    self.assertEqual(qw.scale.shape, (4, 8, 10))
    self.assertEqual(qw.scale.sharding_names, ("fsdp", "tp", None))
    self.assertEqual(
        get_canonical_pspec(qw.scale.value),
        jax.sharding.PartitionSpec("fsdp", "tp", None),
    )

    # PTQ method 2: call quantize_model in eval_shape and quantize_params.
    with jax.set_mesh(mesh):
      abs_ptq_einsum = nnx.eval_shape(
          lambda: qwix_model.quantize_model(
              fp_einsum,
              ptq.PtqProvider(q_rules),
              model_input,
          ),
      )
    # Test manual quantize_params.
    orig_params = nnx.state(fp_einsum, nnx.Param)
    orig_params = nnx.to_pure_dict(orig_params)
    quantized_params = ptq.quantize_params(orig_params, abs_ptq_einsum)
    # quantized_params can be updated to abs_ptq_einsum.
    nnx.update(abs_ptq_einsum, quantized_params)
    # Ensure that the model can be called.
    abs_ptq_einsum(model_input)

    # The two methods should produce the same sharding.
    jax.tree.map_with_path(
        lambda kp, x, y: self.assertEqual(
            x.sharding, y.sharding, f"{kp} {x.sharding} {y.sharding}"
        ),
        nnx.to_pure_dict(nnx.state(abs_ptq_einsum)),
        nnx.to_pure_dict(nnx.state(ptq_einsum)),
    )

  @parameterized.parameters("absmax", "minmax")
  def test_nnx_srq(self, act_calibration_method):
    q_rules = [
        qconfig.QuantizationRule(
            module_path=".*",
            weight_qtype=jnp.int8,
            act_qtype=jnp.int8,
            act_static_scale=True,
            act_calibration_method=act_calibration_method,
        ),
    ]

    # QT to generate quant_stats.
    model_input = jnp.ones((10, 12))
    qt_linear = qwix_model.quantize_model(
        nnx.Linear(in_features=12, out_features=5, rngs=nnx.Rngs(0)),
        qt.QtProvider(q_rules),
        model_input,
    )
    qt_linear(model_input)
    quant_stats = nnx.state(qt_linear, flax_util.QuantStat)
    quant_stat = quant_stats["dot_general0_lhs"].value

    self.assertEqual(quant_stat["count"].shape, ())
    self.assertEqual(quant_stat["count"], 1)
    if act_calibration_method == "minmax":
      self.assertEqual(quant_stat["sum_of_min"].shape, (1, 1))
      self.assertEqual(quant_stat["sum_of_max"].shape, (1, 1))
    else:
      self.assertEqual(quant_stat["sum_of_absmax"].shape, (1, 1))

    # PTQ method 1: quantize_model also converts params and quant_stats.
    ptq_linear = qwix_model.quantize_model(
        qt_linear, ptq.PtqProvider(q_rules), model_input
    )
    self.assertIsInstance(
        ptq_linear.dot_general0_lhs_scale, boxed_param.WithAux
    )
    self.assertEqual(ptq_linear.dot_general0_lhs_scale.array.shape, (1, 1))
    if act_calibration_method == "minmax":
      self.assertEqual(ptq_linear.dot_general0_lhs_zero_point.shape, (1, 1))

    # PTQ method 2: manually call quantize_params.
    abs_ptq_linear = nnx.eval_shape(
        lambda: qwix_model.quantize_model(
            qt_linear, ptq.PtqProvider(q_rules), model_input
        )
    )
    qt_params = nnx.state(qt_linear, nnx.Param)
    quantized_params = ptq.quantize_params(
        nnx.to_pure_dict(qt_params),
        abs_ptq_linear,
        nnx.to_pure_dict(quant_stats),
    )
    # quantized_params can be updated to abs_ptq_linear.
    nnx.update(abs_ptq_linear, quantized_params)
    # Ensure that the model can be called.
    abs_ptq_linear(model_input)

    # The two methods should produce the same result.
    jax.tree.map_with_path(
        lambda kp, x, y: self.assertTrue(jnp.allclose(x, y), f"{kp} {x} {y}"),
        nnx.state(abs_ptq_linear),
        nnx.state(ptq_linear),
    )

  def test_dot_pallas_call(self):
    """pallas_call should not be intercepted."""

    class Model(nn.Module):

      @nn.compact
      def __call__(self, x):
        w1 = self.param("w1", nn.initializers.ones, (x.shape[-1], 1))
        w2 = self.param("w2", nn.initializers.ones, (1, x.shape[-1]))
        out_shape = jax.ShapeDtypeStruct(x.shape, x.dtype)
        assert qconfig.get_current_rule("dot_general") is not None

        @functools.partial(pl.pallas_call, out_shape=out_shape, interpret=True)
        def pallas_dot(x, y, out):
          out[...] = jax.lax.dot(x[...], y[...])

        return pallas_dot(jax.numpy.dot(x, w1), w2)

    model = Model()
    q_rules = [
        qconfig.QuantizationRule(
            module_path=".*",
            weight_qtype=jnp.int8,
            act_qtype=jnp.int8,
            tile_size=4,  # will trigger an error if pallas_dot is intercepted.
        )
    ]
    ptq_model = qwix_model.quantize_model(model, ptq.PtqProvider(q_rules))
    variables = ptq_model.init(jax.random.key(0), jnp.ones((16, 32)))
    self.assertIsInstance(variables["params"]["w1"], boxed_param.WithAux)
    self.assertIsInstance(variables["params"]["w2"], jax.Array)
    ptq_model.apply(variables, jnp.ones((16, 32)))

  def test_symbolic_export(self):
    """Test jax export with symbolic shape."""
    model = nn.Dense(features=5)
    q_rules = [
        qconfig.QuantizationRule(
            module_path=".*",
            weight_qtype=jnp.int8,
            act_qtype=jnp.int8,
            tile_size=4,
        )
    ]
    ptq_model = qwix_model.quantize_model(model, ptq.PtqProvider(q_rules))
    variables = ptq_model.init(jax.random.key(0), jnp.ones((16, 32)))
    (b,) = export.symbolic_shape("b")
    exp = export.export(jax.jit(ptq_model.apply))(
        variables, jax.ShapeDtypeStruct((b, 32), jnp.float32)
    )
    self.assertEqual(exp.out_avals[0].shape, (b, 5))

  def test_nnx_scan(self):
    """Test nnx.scan with PTQ."""

    class ScanModel(nnx.Module):

      def __init__(self, n_layers: int, rngs: nnx.Rngs):
        @nnx.split_rngs(splits=n_layers)
        @nnx.vmap(axis_size=n_layers)
        def create_layer(rngs: nnx.Rngs):
          return nnx.Linear(in_features=12, out_features=12, rngs=rngs)

        self.layers = create_layer(rngs)

      def __call__(self, x):
        @nnx.scan(out_axes=nnx.Carry)
        def scan_fn(x: jax.Array, layer):
          return layer(x)

        return scan_fn(x, self.layers)

    model = ScanModel(n_layers=2, rngs=nnx.Rngs(0))
    self.assertEqual(model.layers.kernel.value.shape, (2, 12, 12))

    q_rules = [qconfig.QuantizationRule(weight_qtype=jnp.int8)]
    model_input = jnp.ones((10, 12))
    ptq_model = qwix_model.quantize_model(
        model, ptq.PtqProvider(q_rules), model_input
    )
    self.assertIsInstance(ptq_model.layers.kernel, boxed_param.WithAux)
    self.assertIsInstance(ptq_model.layers.kernel.array, ptq.qarray.QArray)
    self.assertEqual(ptq_model.layers.kernel.array.shape, (2, 12, 12))
    self.assertEqual(ptq_model.layers.kernel.array.qtype, jnp.int8)

    # Ensure that the model can be called.
    ptq_model(model_input)

  def test_reshape_weight(self):
    """Test that reshape(weight) can be recognized as a param."""

    class ReshapeDense(nn.Module):
      out_features: int

      @nn.compact
      def __call__(self, x):
        in_features = x.shape[-1]
        # Store w as a flattened array.
        storage_shape = (in_features * self.out_features,)
        w = self.param("w", nn.initializers.ones, storage_shape, jnp.float32)
        return jnp.dot(x, w.reshape(in_features, self.out_features))

    model = ReshapeDense(out_features=5)
    variables = model.init(jax.random.key(0), jnp.ones((3, 4)))
    self.assertEqual(variables["params"]["w"].shape, (20,))

    q_rules = [qconfig.QuantizationRule(weight_qtype=jnp.int8)]
    ptq_model = qwix_model.quantize_model(model, ptq.PtqProvider(q_rules))
    abstract_variables = jax.eval_shape(
        jax.jit(ptq_model.init), jax.random.key(0), jnp.ones((3, 4))
    )
    # Quantize and replace the original params.
    ptq_params = ptq.quantize_params(
        variables["params"], abstract_variables["params"]
    )
    variables["params"] = ptq_params

    self.assertIsInstance(variables["params"]["w"], boxed_param.WithAux)
    self.assertEqual(variables["params"]["w"].array.shape, (4, 5))

    # Test can apply.
    out = jax.jit(ptq_model.apply)(variables, jnp.ones((3, 4)))
    self.assertEqual(out.shape, (3, 5))

  def test_allow_extra_params(self):
    class TestModel(nn.Module):

      def setup(self):
        self.dense_layer = nn.Dense(features=5)
        self.ssl_loss_layer = nn.Dense(features=1)

      def __call__(self, x):
        return self.dense_layer(x)

      def predict(self, x):
        return self(x)

      def compute_loss(self, x):
        predict = self(x)
        ssl_loss_out = self.ssl_loss_layer(predict)
        return jnp.mean(ssl_loss_out)

    model = TestModel()
    variables = model.init(
        jax.random.key(0), jnp.ones((3, 4)), method="compute_loss"
    )
    self.assertIn("ssl_loss_layer", variables["params"])
    q_rules = [qconfig.QuantizationRule(weight_qtype=jnp.int8)]
    ptq_model = qwix_model.quantize_model(
        model, ptq.PtqProvider(q_rules), methods=["predict"]
    )

    def init_fn(prng, inputs):
      return ptq_model.init(prng, inputs, method="predict")

    init_fn = jax.jit(init_fn)
    abstract_variables = jax.eval_shape(
        jax.jit(init_fn), jax.random.key(0), jnp.ones((3, 4))
    )
    with self.assertRaisesRegex(ValueError, "ssl_loss_layer"):
      ptq.quantize_params(
          variables,
          abstract_variables,
          allow_extra_params=False,
      )
    ptq_params = ptq.quantize_params(
        variables,
        abstract_variables,
        allow_extra_params=True,
    )
    self.assertNotIn("ssl_loss_layer", ptq_params["params"])

  def _get_quantized_asarray_model(self):
    class AsArrayModule(nnx.Module):

      def __call__(self, x, dtype=None):
        return jnp.asarray(x, dtype=dtype)

    q_rules = [qconfig.QuantizationRule(weight_qtype=jnp.int8)]
    provider = ptq.PtqProvider(q_rules)
    model = AsArrayModule()
    model = qwix_model.quantize_model(model, provider, jnp.ones((2, 2)))
    return model

  def test_asarray_interception_with_aux(self):
    """asarray should not dequantize WithAux."""
    model = self._get_quantized_asarray_model()

    # Case 1: WithAux
    wa = boxed_param.WithAux(
        jnp.ones((2, 2)),
        qconfig.QuantizationRule(weight_qtype=jnp.int8).weight_qtype,
    )
    res_wa = model(wa)
    self.assertEqual(jax.tree.map(id, res_wa), jax.tree.map(id, wa))

    # Case 1.1: WithAux with non-array content
    wa_list = boxed_param.WithAux(
        [1.0, 2.0],
        qconfig.QuantizationRule(weight_qtype=jnp.int8).weight_qtype,
    )
    res_wa_list = model(wa_list)
    self.assertIsInstance(res_wa_list.array, jax.Array)
    self.assertIsInstance(res_wa_list, boxed_param.WithAux)

    # Case 1.2: WithAux with explicit dtype
    res_wa_f16 = model(wa, dtype=jnp.float16)
    self.assertEqual(res_wa_f16.dtype, jnp.float16)
    self.assertIsInstance(res_wa_f16, boxed_param.WithAux)

    # Case 1.3: Grouped properties (shape, ndim, dtype)
    self.assertEqual(wa.shape, (2, 2))
    self.assertEqual(wa.ndim, 2)
    self.assertEqual(wa.dtype, jnp.float32)

    # Case 1.4: Metadata preservation in astype
    wa_partitioned = boxed_param.WithAux(
        nn.Partitioned(jnp.ones((2, 2)), names=("a", "b")),
        qconfig.QuantizationRule(weight_qtype=jnp.int8).weight_qtype,
    )
    wa_casted = wa_partitioned.astype(jnp.float16)
    self.assertEqual(wa_casted.dtype, jnp.float16)
    self.assertIsInstance(wa_casted.array, nn.Partitioned)
    self.assertEqual(wa_casted.array.names, ("a", "b"))

  def test_asarray_interception_qarray(self):
    """asarray should not dequantize QArray."""
    model = self._get_quantized_asarray_model()

    # Case 2: QArray
    qa = ptq.qarray.QArray(jnp.ones((2, 2), jnp.int8), jnp.ones((1, 1)))
    self.assertEqual(jax.tree.map(id, model(qa)), jax.tree.map(id, qa))

  def test_asarray_interception_nnx_state(self):
    """asarray should reconstruct QArray from nnx.State and fallback for others."""
    model = self._get_quantized_asarray_model()

    # Case 3: regular nnx.State (unboxing)
    state = nnx.State({"value": jnp.ones(5)})
    self.assertIsInstance(model(state.value), jax.Array)

    # Case 4: Reconstruction from State with zero_point
    state_with_zp = nnx.State({
        "array": nnx.State({
            "qvalue": nnx.Variable(jnp.ones((2, 2), jnp.int8)),
            "scale": nnx.Variable(jnp.ones((1, 1))),
            "zero_point": nnx.Variable(jnp.ones((1, 1), jnp.int8)),
        })
    })
    # Note: asarray on State is handled by PtqProvider.asarray
    # To trigger it, we can just call jnp.asarray inside an intercepted context.
    res_qa_zp = model(state_with_zp)
    self.assertIsInstance(res_qa_zp, ptq.qarray.QArray)
    self.assertIsNotNone(res_qa_zp.zero_point)

  def test_asarray_interception_linen_module(self):
    """asarray should gracefully fallback for Linen Modules."""
    # Case 5: End-to-end Linen Module
    q_rules = [qconfig.QuantizationRule(weight_qtype=jnp.int8)]
    provider = ptq.PtqProvider(q_rules)

    class LinenAsArrayModule(nn.Module):

      @nn.compact
      def __call__(self, x):
        w = self.param("w", nn.initializers.ones, (2, 2))
        return jnp.asarray(w) @ x

    linen_model = LinenAsArrayModule()
    prng = jax.random.PRNGKey(0)
    vars_ = linen_model.init(prng, jnp.ones((2, 2)))

    q_vars = ptq.quantize_params(vars_, jax.eval_shape(lambda: vars_))
    q_linen_model = qwix_model.quantize_model(linen_model, provider)

    res_linen = q_linen_model.apply(q_vars, jnp.ones((2, 2)))
    self.assertEqual(res_linen.shape, (2, 2))

  def test_asarray_with_aux_qarray(self):
    """asarray should handle WithAux wrapping a QArray."""
    model = self._get_quantized_asarray_model()
    qa = ptq.qarray.QArray(jnp.ones((2, 2), jnp.int8), jnp.ones((1, 1)))
    wa = boxed_param.WithAux(
        qa, qconfig.QuantizationRule(weight_qtype=jnp.int8).weight_qtype
    )
    res = model(wa)
    self.assertIsInstance(res, boxed_param.WithAux)
    self.assertIsInstance(res.array, ptq.qarray.QArray)

  def test_asarray_nnx_param_with_aux(self):
    """asarray should handle nnx.Param wrapping a WithAux."""
    model = self._get_quantized_asarray_model()
    wa = boxed_param.WithAux(
        jnp.ones((2, 2)),
        qconfig.QuantizationRule(weight_qtype=jnp.int8).weight_qtype,
    )
    param = nnx.Param(wa)
    res = model(param)
    self.assertIsInstance(res, boxed_param.WithAux)

  def test_nnx_multi_head_attention(self):
    q_rules = [
        qconfig.QuantizationRule(
            module_path=".*", weight_qtype="mxfp8", tile_size=32
        ),
    ]
    model_input = jnp.ones((2, 16, 64))
    mha = nnx.MultiHeadAttention(
        num_heads=4,
        in_features=64,
        qkv_features=128,
        out_features=64,
        rngs=nnx.Rngs(0),
    )
    ptq_mha = qwix_model.quantize_model(
        mha,
        ptq.PtqProvider(q_rules),
        model_input,
        decode=False,
    )
    out = ptq_mha(model_input, decode=False)
    self.assertEqual(out.shape, (2, 16, 64))

  @parameterized.named_parameters(
      dict(testcase_name="dot_general", use_einsum=False),
      dict(testcase_name="einsum", use_einsum=True),
  )
  def test_mxfp4_weight_per_token_act(self, use_einsum):
    """Without tile_size, MXFP4 weights get block 32 and acts stay per-token."""

    class EinsumModel(nnx.Module):

      def __init__(self):
        self.kernel = nnx.Param(jnp.ones((64, 16)))

      def __call__(self, x):
        return jnp.einsum("ij,jk->ik", x, self.kernel)

    if use_einsum:
      model = EinsumModel()
    else:
      model = nnx.Linear(64, 16, use_bias=False, rngs=nnx.Rngs(0))
    q_rules = [
        qconfig.QuantizationRule(
            module_path=".*",
            weight_qtype="mxfp4",
            act_qtype=jnp.float8_e4m3fn,
        ),
    ]
    x = jnp.ones((2, 64))
    with mock.patch.object(
        boxed_param, "quantize_act", wraps=boxed_param.quantize_act
    ) as quantize_act:
      ptq_model = qwix_model.quantize_model(model, ptq.PtqProvider(q_rules), x)
      out = ptq_model(x)
    self.assertEqual(out.shape, (2, 16))
    self.assertEqual(ptq_model.kernel.array.qtype, "mxfp4")
    self.assertEqual(ptq_model.kernel.array.scale.shape, (2, 16))  # 64 // 32
    act_how = quantize_act.call_args.args[1]
    self.assertEqual(act_how.tiled_axes, {})  # per-token
    self.assertEqual(act_how.channelwise_axes, [0])

  @parameterized.named_parameters(
      dict(
          testcase_name="mxfp8_act_int8_weight",
          weight_qtype=jnp.int8,
          act_qtype="mxfp8",
          weight_scale_shape=(1, 16),
          act_tiled_axes={1: 32},
      ),
      dict(
          testcase_name="mxfp8_16_act_mxfp4_weight",
          weight_qtype="mxfp4",
          act_qtype="mxfp8_16",
          weight_scale_shape=(2, 16),
          act_tiled_axes={1: 16},
      ),
  )
  def test_microscaled_block_size_per_operand(
      self, weight_qtype, act_qtype, weight_scale_shape, act_tiled_axes
  ):
    layer = nnx.Linear(64, 16, use_bias=False, rngs=nnx.Rngs(0))
    q_rules = [
        qconfig.QuantizationRule(
            module_path=".*", weight_qtype=weight_qtype, act_qtype=act_qtype
        ),
    ]
    x = jnp.ones((2, 64))
    with mock.patch.object(
        boxed_param, "quantize_act", wraps=boxed_param.quantize_act
    ) as quantize_act:
      ptq_layer = qwix_model.quantize_model(layer, ptq.PtqProvider(q_rules), x)
      out = ptq_layer(x)
    self.assertEqual(out.shape, (2, 16))
    self.assertEqual(ptq_layer.kernel.array.scale.shape, weight_scale_shape)
    self.assertEqual(quantize_act.call_args.args[1].tiled_axes, act_tiled_axes)

  def test_mxfp4_explicit_tile_size(self):
    layer = nnx.Linear(64, 16, rngs=nnx.Rngs(0))
    x = jnp.ones((2, 64))
    # The block size still works, and still applies to the activations.
    q_rules = [
        qconfig.QuantizationRule(
            module_path=".*",
            weight_qtype="mxfp4",
            act_qtype=jnp.float8_e4m3fn,
            tile_size=32,
        ),
    ]
    with mock.patch.object(
        boxed_param, "quantize_act", wraps=boxed_param.quantize_act
    ) as quantize_act:
      ptq_layer = qwix_model.quantize_model(layer, ptq.PtqProvider(q_rules), x)
    self.assertEqual(ptq_layer.kernel.array.scale.shape, (2, 16))
    self.assertEqual(quantize_act.call_args.args[1].tiled_axes, {1: 32})
    # Any other tile size is still rejected.
    q_rules = [
        qconfig.QuantizationRule(
            module_path=".*", weight_qtype="mxfp4", tile_size=128
        ),
    ]
    with self.assertRaisesRegex(ValueError, "requires a tile size of 32"):
      qwix_model.quantize_model(layer, ptq.PtqProvider(q_rules), x)

  def test_nnx_linear_2d_scales_ptq(self):
    layer = nnx.Linear(8, 16, rngs=nnx.Rngs(0))
    q_rules = [
        qconfig.QuantizationRule(
            module_path=".*", weight_qtype=jnp.int8, tile_size={0: 2, 1: 2}
        ),
    ]
    x = jnp.ones((2, 8))
    ptq_layer = qwix_model.quantize_model(layer, ptq.PtqProvider(q_rules), x)
    out = ptq_layer(x)
    self.assertEqual(out.shape, (2, 16))
    self.assertEqual(ptq_layer.kernel.array.scale.shape, (4, 8))

  def test_nnx_einsum_2d_scales_ptq(self):
    class EinsumModel(nnx.Module):

      def __init__(self):
        self.w = nnx.Param(jnp.ones((8, 16)))

      def __call__(self, x):
        return jnp.einsum("ij,jk->ik", x, self.w)

    layer = EinsumModel()
    q_rules = [
        qconfig.QuantizationRule(
            module_path=".*", weight_qtype=jnp.int8, tile_size={0: 2, 1: 2}
        ),
    ]
    x = jnp.ones((2, 8))
    ptq_layer = qwix_model.quantize_model(layer, ptq.PtqProvider(q_rules), x)
    out = ptq_layer(x)
    self.assertEqual(out.shape, (2, 16))
    self.assertEqual(ptq_layer.w.array.scale.shape, (4, 8))

  @parameterized.parameters("dot_general", "einsum")
  def test_preferred_element_type(self, op):
    class Mod(nnx.Module):

      def __init__(self):
        self.w = nnx.Param(
            jax.random.normal(jax.random.key(1), (8, 4), dtype=jnp.bfloat16)
        )

      def __call__(self, x):
        if op == "dot_general":
          return jax.lax.dot_general(
              x,
              self.w,
              (((1,), (0,)), ((), ())),
              preferred_element_type=jnp.float32,
          )
        return jnp.einsum(
            "ab,bc->ac", x, self.w, preferred_element_type=jnp.float32
        )

    rule = qconfig.QuantizationRule(
        weight_qtype=jnp.float8_e4m3fn, act_qtype=jnp.float8_e4m3fn
    )
    x = jax.random.normal(jax.random.key(0), (2, 8), dtype=jnp.bfloat16)
    ptq_mod = qwix_model.quantize_model(Mod(), ptq.PtqProvider([rule]), x)
    out = ptq_mod(x)
    self.assertEqual(out.dtype, jnp.float32)
    self.assertFalse(
        jnp.array_equal(out, out.astype(jnp.bfloat16).astype(jnp.float32))
    )

  @parameterized.parameters("dot_general", "einsum")
  def test_mxfp4_preshift_nnx_and_linen(self, op):
    rule = qconfig.QuantizationRule(
        weight_qtype="mxfp4", act_qtype="float8_e4m3fn"
    )
    x = jax.random.normal(jax.random.key(0), (4, 64), jnp.bfloat16)
    w_init = jax.random.normal(jax.random.key(1), (64, 32), jnp.bfloat16)

    def _call(a, w, out_sharding=None):
      if op == "dot_general":
        return jax.lax.dot_general(
            a, w, (((1,), (0,)), ((), ())), out_sharding=out_sharding
        )
      return jnp.einsum("tk,kn->tn", a, w)

    class NnxMod(nnx.Module):

      def __init__(self):
        self.w = nnx.Param(w_init)

      def __call__(self, a, out_sharding=None):
        return _call(a, self.w, out_sharding)

    qmod = qwix_model.quantize_model(NnxMod(), ptq.PtqProvider([rule]), x)
    self.assertIsInstance(qmod.w.array, mxfp_dot.PreshiftedQArray)
    out = qmod(x)
    self.assertEqual(out.shape, (4, 32))
    if op == "dot_general":
      sharding = jax.sharding.NamedSharding(
          jax.make_mesh((1,), ("x",), devices=jax.devices()[:1]),
          jax.sharding.PartitionSpec(),
      )
      qsharded = qwix_model.quantize_model(
          NnxMod(), ptq.PtqProvider([rule]), x, sharding
      )
      self.assertNotIsInstance(qsharded.w.array, mxfp_dot.PreshiftedQArray)

    class LinenMod(nn.Module):

      @nn.compact
      def __call__(self, a):
        w = self.param("w", lambda *_: w_init)
        return _call(a, w)

    qlinen = qwix_model.quantize_model(LinenMod(), ptq.PtqProvider([rule]))
    abs_vars = jax.eval_shape(qlinen.init, jax.random.key(2), x)
    self.assertIsInstance(
        abs_vars["params"]["w"].array, mxfp_dot.PreshiftedQArray
    )
    qparams = ptq.quantize_params({"w": w_init}, abs_vars["params"])
    self.assertIsInstance(qparams["w"].array, mxfp_dot.PreshiftedQArray)
    self.assertTrue(jnp.array_equal(qlinen.apply({"params": qparams}, x), out))


if __name__ == "__main__":
  absltest.main()

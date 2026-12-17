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

from absl.testing import absltest
from absl.testing import parameterized
from flax import linen as nn
from flax import nnx
import jax
from jax import numpy as jnp
from jax.nn import initializers
import numpy as np
from qwix._src.providers import boxed_param
from qwix._src.utils import flax_util


class FlaxUtilTest(parameterized.TestCase):

  def test_get_current_module(self):
    test = self

    class Bar(nnx.Module):

      def __init__(self, rngs: nnx.Rngs):
        self.linear1 = nnx.Linear(2, 3, rngs=rngs)
        self.linear2 = nnx.Linear(3, 4, rngs=rngs)

      def __call__(self, x):
        test.assertEqual(flax_util.get_current_module(), self)
        x = self.linear1(x)
        x = self.linear2(x)
        return x

    class Foo(nnx.Module):

      def __init__(self, rngs: nnx.Rngs):
        self.bar = Bar(rngs=rngs)
        self.linear1 = nnx.Linear(4, 5, rngs=rngs)

      def __call__(self, x):
        test.assertEqual(flax_util.get_current_module(), self)
        x = self.bar(x)
        x = self.linear1(x)
        return x

    foo = Foo(nnx.Rngs(0))
    foo(jnp.ones((1, 2)))

  def test_get_or_create_variable_linen(self):
    class Foo(nn.Module):

      def setup(self):
        self.weight = self.param(
            "weight", nn.initializers.ones, (4, 5), jnp.float32
        )

      @nn.compact
      def __call__(self, x):
        flax_util.get_or_create_variable(
            "quant_stats", "test_var", lambda: jnp.ones((4, 5), jnp.float32)
        )
        return x @ self.weight

    foo = Foo()

    variables = foo.init(jax.random.PRNGKey(0), jnp.ones((1, 4)))
    self.assertLen(jax.tree.flatten(variables), 2)
    np.testing.assert_array_equal(
        variables["params"]["weight"], jnp.ones((4, 5), jnp.float32)
    )
    np.testing.assert_array_equal(
        variables["quant_stats"]["test_var"], jnp.ones((4, 5), jnp.float32)
    )

  def test_get_or_create_variable_nnx(self):
    class Foo(nnx.Module):

      def __init__(self):
        self.weight = nnx.Param(jnp.ones((4, 5), jnp.float32))

      def __call__(self, x):
        flax_util.get_or_create_variable(
            "quant_stats", "test_var", lambda: jnp.ones((4, 5), jnp.float32)
        )
        return x @ self.weight

    foo = Foo()

    foo(jnp.ones((1, 4)))
    variables = nnx.state(foo)
    self.assertLen(jax.tree.flatten(variables), 2)
    np.testing.assert_array_equal(
        variables["weight"].value, jnp.ones((4, 5), jnp.float32)
    )
    self.assertEqual(variables["weight"].type, nnx.Param)
    np.testing.assert_array_equal(
        variables["test_var"].value, jnp.ones((4, 5), jnp.float32)
    )
    self.assertEqual(variables["test_var"].type, flax_util.QuantStat)

  def test_get_or_create_variable_sharded(self):
    mesh = jax.make_mesh(
        (1,), ("x",), axis_types=(jax.sharding.AxisType.Explicit,)
    )
    sharding = jax.sharding.NamedSharding(
        mesh, jax.sharding.PartitionSpec("x", None)
    )
    init_fn = lambda: jnp.zeros((4, 5), jnp.float32)

    class LinenFoo(nn.Module):

      @nn.compact
      def __call__(self, x):
        stat = flax_util.get_or_create_variable("quant_stats", "stat", init_fn)
        return x + stat.value

    class NnxFoo(nnx.Module):

      def __call__(self, x):
        stat = flax_util.get_or_create_variable("quant_stats", "stat", init_fn)
        return x + stat.value

    with jax.set_mesh(mesh):
      x = jax.device_put(jnp.ones((4, 5), jnp.float32), sharding)

      linen_foo = LinenFoo()
      variables = jax.device_put(linen_foo.init(jax.random.key(0), x), sharding)
      jax.jit(linen_foo.apply)(variables, x)

      nnx_foo = NnxFoo()
      nnx_foo(x)
      nnx_foo.stat.value = jax.device_put(nnx_foo.stat.value, sharding)
      nnx.jit(nnx_foo)(x)

  @parameterized.named_parameters(
      dict(
          testcase_name="shape_mismatch",
          value_fn=lambda: jnp.zeros((4, 5), jnp.float32),
          init_fn=lambda: jnp.zeros((4, 6), jnp.float32),
      ),
      dict(
          testcase_name="dtype_mismatch",
          value_fn=lambda: jnp.zeros((4, 5), jnp.float32),
          init_fn=lambda: jnp.zeros((4, 5), jnp.bfloat16),
      ),
      dict(
          testcase_name="structure_mismatch",
          value_fn=lambda: {"a": jnp.zeros((4, 5), jnp.float32)},
          init_fn=lambda: {"b": jnp.zeros((4, 5), jnp.float32)},
      ),
  )
  def test_check_shape_mismatch(self, value_fn, init_fn):
    with self.assertRaises(ValueError):
      flax_util._check_shape(value_fn(), init_fn)

  def test_create_param_nnx(self):
    class Foo(nnx.Module):

      def __init__(self):
        # Usually this is set by qwix.quantize_nnx_model.
        self.qwix_rngs = nnx.Rngs(0)
        self.weight = nnx.Param(jnp.ones((4, 5), jnp.float32))

      def __call__(self, x):
        flax_util.get_or_create_param(
            "weight", lambda: jnp.zeros((4, 5), jnp.float32)
        )  # should not change weight
        flax_util.get_or_create_param(
            "lora_a",
            lambda rng: initializers.he_uniform()(rng, (4, 1), jnp.float32),
            nnx_param_type=nnx.LoRAParam,
            need_rng=True,
        )
        flax_util.get_or_create_param(
            "lora_b",
            lambda rng: jnp.zeros((1, 5), jnp.float32),
            nnx_param_type=nnx.LoRAParam,
            need_rng=True,
        )
        return x @ self.weight + x @ self.lora_a + self.lora_b

    foo = Foo()

    foo(jnp.ones((1, 4)))
    variables = nnx.variables(foo, nnx.Param)
    self.assertLen(variables.flat_state(), 3)
    np.testing.assert_array_equal(
        variables["weight"].value, jnp.ones((4, 5), jnp.float32)
    )

    self.assertIsInstance(variables["lora_a"], nnx.LoRAParam)
    self.assertIsInstance(variables["lora_b"], nnx.LoRAParam)

  def test_update_sharding(self):
    # Test tuple
    tuple_spec = ("a", "b")
    updated = flax_util.update_sharding(tuple_spec, transpose=[1, 0])
    self.assertEqual(updated, ("b", "a"))

    updated = flax_util.update_sharding(tuple_spec, split=[0])
    self.assertEqual(updated, ("a", None, "b"))

    tuple_spec_with_none = ("a", None, "b")
    updated = flax_util.update_sharding(tuple_spec_with_none, merge=[0])
    self.assertEqual(updated, ("a", "b"))

    # Test jax.sharding.PartitionSpec
    pspec = jax.sharding.PartitionSpec("a", "b")
    updated = flax_util.update_sharding(pspec, transpose=[1, 0])
    self.assertIsInstance(updated, jax.sharding.PartitionSpec)
    self.assertEqual(updated, jax.sharding.PartitionSpec("b", "a"))

    updated = flax_util.update_sharding(pspec, split=[0])
    self.assertIsInstance(updated, jax.sharding.PartitionSpec)
    self.assertEqual(updated, jax.sharding.PartitionSpec("a", None, "b"))

    pspec_with_none = jax.sharding.PartitionSpec("a", None, "b")
    updated = flax_util.update_sharding(pspec_with_none, merge=[0])
    self.assertIsInstance(updated, jax.sharding.PartitionSpec)
    self.assertEqual(updated, jax.sharding.PartitionSpec("a", "b"))

  def test_unbox(self):
    mesh = jax.make_mesh(
        (1, 1),
        ("a", "b"),
        axis_types=(jax.sharding.AxisType.Auto,) * len(("a", "b")),
    )
    with jax.set_mesh(mesh):
      array = jnp.ones((4, 8))
      boxed = {
          "unboxed": array,
          "nn": nn.Partitioned(array, names=("a", "b")),
          "nnx": nnx.Param(array, sharding=("a", "b")),
      }
      unboxed = flax_util.unbox(boxed)
    np.testing.assert_array_equal(unboxed["unboxed"], array)
    np.testing.assert_array_equal(unboxed["nn"], array)
    np.testing.assert_array_equal(unboxed["nnx"], array)

  def test_update_boxed(self):
    mesh = jax.make_mesh(
        (1, 1),
        ("a", "b"),
        axis_types=(jax.sharding.AxisType.Auto,) * len(("a", "b")),
    )
    unboxed = jnp.ones((4, 8))
    value = jnp.zeros((4, 8))
    self.assertIs(flax_util.update_boxed(unboxed), unboxed)
    self.assertIs(flax_util.update_boxed(unboxed, value=value), value)

    with jax.set_mesh(mesh):
      boxed = nn.Partitioned(jnp.ones((4, 8)), names=("a", "b"))
      updated = flax_util.update_boxed(
          boxed, value=jnp.ones((2, 2, 8)), split=[0]
      )
      self.assertIsInstance(updated, nn.Partitioned)
      self.assertEqual(updated.value.shape, (2, 2, 8))
      self.assertEqual(updated.names, ("a", None, "b"))

      boxed = nnx.Param(jnp.ones((2, 2, 8)), sharding=("a", None, "b"))
      updated = flax_util.update_boxed(boxed, value=jnp.ones((4, 8)), merge=[0])
      self.assertIsInstance(updated, nnx.Param)
      self.assertEqual(updated.value.shape, (4, 8))
      self.assertEqual(updated.sharding_names, ("a", "b"))

      boxed = nnx.Param(jnp.ones((2, 2, 8)), sharding=("a", None, "b"))
      updated = flax_util.update_boxed(boxed, transpose=[2, 0, None])
      self.assertIsInstance(updated, nnx.Param)
      self.assertEqual(updated.sharding_names, ("b", "a", None))

      # Test nn.Partitioned with jax.sharding.PartitionSpec
      boxed_pspec = nn.Partitioned(
          jnp.ones((4, 8)), names=jax.sharding.PartitionSpec("a", "b")
      )
      updated_pspec = flax_util.update_boxed(
          boxed_pspec, value=jnp.ones((2, 2, 8)), split=[0]
      )
      self.assertIsInstance(updated_pspec, nn.Partitioned)
      self.assertEqual(updated_pspec.value.shape, (2, 2, 8))
      self.assertEqual(
          updated_pspec.names, jax.sharding.PartitionSpec("a", None, "b")
      )

      # Test nnx.Param with jax.sharding.PartitionSpec
      boxed_nnx_pspec = nnx.Param(
          jnp.ones((2, 2, 8)),
          out_sharding=jax.sharding.PartitionSpec("a", None, "b"),
      )
      updated_nnx_pspec = flax_util.update_boxed(
          boxed_nnx_pspec, transpose=[2, 0, None]
      )
      self.assertIsInstance(updated_nnx_pspec, nnx.Param)
      metadata = updated_nnx_pspec.get_metadata()
      sharding_key = (
          "out_sharding" if "out_sharding" in metadata else "sharding_names"
      )
      self.assertIsInstance(metadata[sharding_key], jax.sharding.PartitionSpec)
      self.assertEqual(
          metadata[sharding_key], jax.sharding.PartitionSpec("b", "a", None)
      )

  def test_make_rng_linen(self):
    class MyModule(nn.Module):

      @nn.compact
      def __call__(self, x):
        key = flax_util.make_rng("stochastic_rounding")
        return key

    key = jax.random.PRNGKey(0)
    module = MyModule()
    variables = module.init(
        {"params": key, "stochastic_rounding": key}, jnp.ones((1,))
    )
    rng_key = module.apply(
        variables, jnp.ones((1,)), rngs={"stochastic_rounding": key}
    )
    self.assertEqual(rng_key.shape, (2,))

  def test_make_rng_nnx(self):
    class MyModule(nnx.Module):

      def __init__(self, *, rngs: nnx.Rngs):
        # Usually this is set by qwix.quantize_nnx_model.
        self.qwix_rngs = rngs

      def __call__(self):
        return flax_util.make_rng("stochastic_rounding")

    module = MyModule(rngs=nnx.Rngs(stochastic_rounding=0))
    key = module()
    self.assertEqual(key.shape, ())

  def test_find_param_linen(self):
    t = self

    class MyModule(nn.Module):

      @nn.compact
      def __call__(self):
        w = self.param("w", nn.initializers.ones, (4, 5), jnp.float32)
        _ = self.param("w2", nn.initializers.ones, (4, 5), jnp.float32)
        t.assertEqual(flax_util.find_param(w), "w")
        t.assertEqual(flax_util.find_param(w.astype(jnp.bfloat16)), "w")
        t.assertEqual(flax_util.find_param(w.reshape((2, 2, 5))), "w")
        t.assertEqual(flax_util.find_param(boxed_param.WithAux(w, None)), "w")

    model = MyModule()
    variables = jax.jit(model.init)(jax.random.key(0))
    jax.eval_shape(model.apply, variables)

  def test_find_param_nnx(self):
    t = self

    class MyModule(nnx.Module):

      def __init__(self):
        self.w = nnx.Param(jnp.ones((4, 5), jnp.float32))
        self.w2 = nnx.Param(jnp.ones((4, 5), jnp.float32))

      def __call__(self):
        print(self.w.value)
        print(self.w.astype(jnp.bfloat16))
        t.assertEqual(flax_util.find_param(self.w.value), "w")
        t.assertEqual(flax_util.find_param(self.w.astype(jnp.bfloat16)), "w")
        t.assertEqual(flax_util.find_param(self.w.reshape((2, 2, 5))), "w")
        t.assertEqual(
            flax_util.find_param(boxed_param.WithAux(self.w.value, None)), "w"
        )

    nnx.jit(MyModule())()


if __name__ == "__main__":
  absltest.main()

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
from absl.testing import absltest
from absl.testing import parameterized
from flax import linen as nn
from flax import nnx
import jax
from jax import numpy as jnp
from qwix import pallas
from qwix._src import model as qwix_model
from qwix._src import qconfig
from qwix._src.core import qarray
from qwix._src.providers import boxed_param
from qwix._src.providers import lora
from qwix._src.providers import ptq


class QconfigTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    dim: int = 16

    class MyModel(nnx.Module):

      def __init__(self, rngs: nnx.Rngs):
        self.lin1 = nnx.Linear(dim, dim, rngs=rngs)
        self.lin2 = nnx.Linear(dim, dim, rngs=rngs)
        self.layers = nnx.List(
            [nnx.Linear(dim, dim, rngs=rngs) for _ in range(2)]
        )

      def __call__(self, x):
        return self.lin1(x) + self.lin2(x) + sum(l(x) for l in self.layers)

    self.model = MyModel(rngs=nnx.Rngs(0))
    self.x = jnp.ones((1, dim))

  def test_all_rules_used(self):
    rules = [
        qconfig.QuantizationRule(
            weight_qtype="float8_e4m3fn",
            act_qtype="float8_e4m3fn",
            act_static_scale=False,
        ),
    ]
    provider = ptq.PtqProvider(rules)
    quant_model = qwix_model.quantize_model(self.model, provider, self.x)

    # Check unused rules.
    self.assertEmpty(provider.get_unused_rules())

    # Check that all layers are quantized.
    self.assertIsInstance(quant_model.lin1.kernel.array, qarray.QArray)
    self.assertIsInstance(quant_model.lin2.kernel.array, qarray.QArray)
    self.assertIsInstance(quant_model.layers[0].kernel.array, qarray.QArray)
    self.assertIsInstance(quant_model.layers[1].kernel.array, qarray.QArray)

  def test_some_rules_unused(self):
    rules = [
        qconfig.QuantizationRule(
            module_path=r"layers/\d+",
            weight_qtype="float8_e4m3fn",
            act_qtype="float8_e4m3fn",
            act_static_scale=False,
        ),
        qconfig.QuantizationRule(
            module_path=r"LIN\d+",  # Typo in module path.
            weight_qtype="float8_e4m3fn",
            act_qtype="float8_e4m3fn",
            act_static_scale=False,
        ),
    ]
    provider = ptq.PtqProvider(rules)
    quant_model = qwix_model.quantize_model(self.model, provider, self.x)
    unused_rules = provider.get_unused_rules()

    # Check unused rules.
    self.assertLen(unused_rules, 1)
    self.assertEqual(unused_rules[0].module_path, rules[1].module_path)

    # Check that lin1 and lin2 are not quantized.
    self.assertFalse(hasattr(quant_model.lin1.kernel, "array"))
    self.assertFalse(hasattr(quant_model.lin2.kernel, "array"))

    # Check that layers are quantized.
    self.assertIsInstance(quant_model.layers[0].kernel.array, qarray.QArray)
    self.assertIsInstance(quant_model.layers[1].kernel.array, qarray.QArray)

  def test_get_unused_rules_before_quantize_model(self):
    rules = [
        qconfig.QuantizationRule(
            module_path=r"layers/\d+",
            weight_qtype="float8_e4m3fn",
            act_qtype="float8_e4m3fn",
            act_static_scale=False,
        ),
    ]
    provider = ptq.PtqProvider(rules)
    with self.assertRaisesRegex(
        ValueError,
        "Quantization is not complete yet. Cannot determine unused rules",
    ):
      provider.get_unused_rules()

    qwix_model.quantize_model(self.model, provider, self.x)
    self.assertEmpty(provider.get_unused_rules())

  def test_get_unused_rules_raises_after_quantize_model_linen(self):
    class LinenModel(nn.Module):

      @nn.compact
      def __call__(self, x):
        return nn.Dense(16)(x)

    rules = [qconfig.QuantizationRule(weight_qtype="float8_e4m3fn")]
    provider = ptq.PtqProvider(rules)
    quant_model = qwix_model.quantize_model(LinenModel(), provider)
    with self.assertRaisesRegex(
        ValueError,
        "Quantization is not complete yet. Cannot determine unused rules"
        r" before model execution\. In Linen, run a forward pass with"
        r" model\.apply\(\.\.\.\) or model\.init\(\.\.\.\)",
    ):
      provider.get_unused_rules()

    variables = quant_model.init(jax.random.key(0), jnp.ones((1, 16)))
    _ = quant_model.apply(variables, jnp.ones((1, 16)))
    self.assertEmpty(provider.get_unused_rules())

  def test_invalid_rule_static_scale_without_act_qtype(self):
    with self.assertRaisesRegex(
        ValueError,
        "act_static_scale is set to True but act_qtype is None",
    ):
      ptq.PtqProvider([
          qconfig.QuantizationRule(
              weight_qtype="int8",
              act_static_scale=True,
          )
      ])

  def test_boxed_param_provider_hierarchy(self):
    self.assertTrue(issubclass(ptq.PtqProvider, boxed_param.BoxedParamProvider))
    self.assertTrue(
        issubclass(lora.LoraProvider, boxed_param.BoxedParamProvider)
    )
    self.assertFalse(issubclass(lora.LoraProvider, ptq.PtqProvider))

  def test_get_current_rule_unintercepted(self):
    self.assertIsNone(qconfig.get_current_rule("dot_general"))
    self.assertIsNone(pallas.get_current_rule(op_name="dot_general"))

  @parameterized.named_parameters(
      dict(
          testcase_name="outer_miss_inner_match",
          outer_module_path="unmatched",
          inner_module_path=".*",
          expected_source="inner",
      ),
      dict(
          testcase_name="outer_match_takes_precedence",
          outer_module_path=".*",
          inner_module_path=".*",
          expected_source="outer",
      ),
      dict(
          testcase_name="neither_matches",
          outer_module_path="unmatched",
          inner_module_path="unmatched",
          expected_source="none",
      ),
  )
  def test_get_current_rule_nested_providers(
      self, outer_module_path, inner_module_path, expected_source
  ):
    inner_rule = qconfig.QuantizationRule(
        module_path=inner_module_path,
        weight_qtype="int8",
        act_qtype="int8",
        act_static_scale=False,
        act_calibration_method="absmax",
    )
    outer_rule = qconfig.QuantizationRule(
        module_path=outer_module_path,
        weight_qtype="float8_e4m3fn",
        act_qtype="float8_e4m3fn",
        act_static_scale=False,
        act_calibration_method="absmax",
    )
    expected_rule = {
        "inner": inner_rule,
        "outer": outer_rule,
        "none": None,
    }[expected_source]

    class InnerLinen(nn.Module):

      @nn.compact
      def __call__(self, x):
        del x
        return (
            qconfig.get_current_rule("dot_general"),
            pallas.get_current_rule(op_name="dot_general"),
        )

    class OuterLinen(nn.Module):

      @nn.compact
      def __call__(self, x):
        return qwix_model.quantize_model(
            InnerLinen(), ptq.PtqProvider([inner_rule])
        )(x)

    linen_out = qwix_model.quantize_model(
        OuterLinen(), ptq.PtqProvider([outer_rule])
    ).apply({}, self.x)
    self.assertEqual(linen_out, (expected_rule, expected_rule))

    class InnerNnx(nnx.Module):

      def __call__(self, x):
        del x
        return (
            qconfig.get_current_rule("dot_general"),
            pallas.get_current_rule(op_name="dot_general"),
        )

    class OuterNnx(nnx.Module):

      def __init__(self, inner):
        self.inner = inner

      def __call__(self, x):
        return self.inner(x)

    inner_nnx = qwix_model.quantize_model(
        InnerNnx(), ptq.PtqProvider([inner_rule]), self.x
    )
    outer_nnx = qwix_model.quantize_model(
        OuterNnx(inner_nnx), ptq.PtqProvider([outer_rule]), self.x
    )
    self.assertEqual(outer_nnx(self.x), (expected_rule, expected_rule))

  def test_weight_sparsity_rule_validation(self):
    with self.assertRaisesRegex(
        ValueError, "weight_sparsity_prune=True requires weight_sparsity"
    ):
      qconfig.QuantizationProvider(
          [qconfig.QuantizationRule(weight_sparsity_prune=True)]
      )
    rule = qconfig.QuantizationRule(
        weight_qtype="int8",
        weight_sparsity="1:4",
        weight_sparsity_prune=True,
    )
    lora_rule = lora.LoraRule(
        rank=4,
        alpha=8.0,
        weight_qtype="int8",
        weight_sparsity="1:4",
    )
    self.assertIsNotNone(ptq.PtqProvider([rule]))
    for provider_cls, rules in (
        (qconfig.QuantizationProvider, [rule]),
        (lora.LoraProvider, [lora_rule]),
    ):
      with self.subTest(provider=provider_cls.__name__):
        with self.assertRaisesRegex(
            NotImplementedError,
            f"{provider_cls.__name__} does not support weight_sparsity",
        ):
          provider_cls(rules)


if __name__ == "__main__":
  absltest.main()

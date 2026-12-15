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
"""Model-level quantization config."""

from collections.abc import Callable, Collection, Sequence
import dataclasses
import re
from typing import Any

from absl import logging
from flax import linen as nn
from flax import nnx
import jax
from jax.experimental import pallas as pl
from qwix._src import aux_data
from qwix._src import interception
from qwix._src.utils import flax_util


@dataclasses.dataclass(frozen=True, kw_only=True)
class QuantizationRule:
  """Quantization rules that match and configure the quantization behavior."""

  ########################################################
  ### "Keys" that are used to match modules.
  ########################################################

  # A regex for matching the module path.
  module_path: str = '.*'

  # The ops this rule applies to, which is a collection of op names, e.g.,
  # einsum. If not set, the rule applies to all ops.
  op_names: Collection[str] = ()

  ########################################################
  ### "Configs" that specify the quantization behavior.
  ########################################################

  # Quantized type for weights.
  weight_qtype: jax.typing.DTypeLike | None = None

  # If set, quantize the activations to the given type.
  act_qtype: jax.typing.DTypeLike | None = None

  # If set, enable subchannel for the innermost (last) contraction axis of both
  # operands with the given tile size; the axis must be a multiple of it.
  # If it's a float, it must be "1 / tile_count" and the actual tile size will
  # be round(axis_size * tile_size).
  # Microscaled formats (mxfp8, mxfp4, ...) have a fixed block size, which
  # tile_size must equal if set. In PTQ, QLoRA, and QT it can stay unset: each
  # microscaled operand uses its block size and the other operand is not
  # tiled, e.g. per-token activations with MXFP4 weights.
  tile_size: int | float | None = None

  # If set, enable static-range quantization for input activations. Quantization
  # statistics for the input activations are collected and will appear in the
  # Flax collection "quant_stats". This requires act_qtype to be set.
  #
  # If None, the default behavior is to use static-range quantization in ODML
  # and dynamic-range quantization in XLA.
  act_static_scale: bool | None = None

  # The method to calibrate weights, in format of <method>[,<args>]. Supported
  # methods are:
  #   absmax[,<scale>]: symmetric quantization using maximum absolute value. A
  #     scale factor is optional, e.g. "absmax,0.8" clips the range to 0.8x.
  #   minmax[,<scale>]: asymmetric quantization using min and max values. A
  #     scale factor is optional.
  #   rms,<scale>: symmetric quantization using root mean square. A scale factor
  #     is required for this method.
  #   fixed,<min>,<max>: use a fixed range [min, max], e.g. "fixed,-10,10". The
  #     quantization is symmetric if min == -max.
  weight_calibration_method: str = 'absmax'

  # The method to calibrate activations. Supported methods are the same as
  # weight_calibration_method. If None, the default behavior is to use minmax
  # in ODML and absmax in XLA.
  act_calibration_method: str | None = None

  # Batch axes when calculating scales for activations. This only applies when
  # static-range quantization is enabled. Batch axes are treated differently
  # during calibration, i.e., the mean of quant stats is calculated along the
  # batch axes. In dynamic-range quantization, the batch axes will have
  # per-channel scales and this config is ignored.
  act_batch_axes: Collection[int] = (0,)

  # If set, apply N:M structured sparsity to weights along their contracting
  # axis, in format of <n>:<m>, e.g. "1:4" keeps one of every four weights.
  # On TPU, each shard of the compressed uint2 index buffer (sparse axis
  # divided by m) needs physical second-minor dim >= 16 (XLA may reorder
  # narrow dims); exclude smaller layers with a higher-precedence rule.
  weight_sparsity: str | None = None

  # If True, prune weights using `get_sparsity_mask` before compressing in PTQ;
  # if False, verify that weights already satisfy `weight_sparsity`.
  weight_sparsity_prune: bool = False


def get_current_rule(op_name: str) -> QuantizationRule | None:
  """Returns the current quantization rule if intercepted, or None otherwise."""
  del op_name
  return None


def check_unsupported_options(op: str, options: dict[str, Any]) -> None:
  """Raises if `options` sets an option that a quantized op must not ignore.

  A provider op takes the options of the intercepted JAX function that it does
  not implement as `**kwargs`, so that options added by newer JAX versions need
  no change in Qwix. It passes them through to JAX when not quantizing. When
  quantizing, it calls this function and ignores the rest, like `precision`:
  Qwix cannot tell whether the user set an option that it does not know, as
  JAX's own callers also pass computed values, e.g. `jnp.dot` does so for
  `preferred_element_type`.

  Args:
    op: The description of the op for the error message.
    options: The options that the op does not implement.
  """
  if options.get('reduction_order') is not None:
    raise NotImplementedError(f'{op} does not support reduction_order.')


class QuantizationProvider:
  """Interface for model integration.

  A provider can be either explicitly called by model authors, or implicitly
  injected into the model by using interception.py.
  """

  _supports_weight_sparsity: bool = False

  def __init__(
      self, rules: Sequence[QuantizationRule], *, disable_jit: bool = False
  ):
    """Initialize the provider.

    Args:
      rules: The quantization rules in the order of precedence.
      disable_jit: Whether to disable JIT when wrapping methods.
    """
    self._rule_matches = [0] * len(rules)
    self._rules = [self._init_rule(rule) for rule in rules]
    self._logged_ops = set()
    self._initial_run_complete = False
    self.disable_jit = disable_jit

  def _init_rule(self, rule: QuantizationRule) -> QuantizationRule:
    """Validate and set default values for the rule."""
    if rule.act_qtype is None and rule.act_static_scale is not None:
      raise ValueError(
          f'Invalid rule: act_static_scale is set to {rule.act_static_scale} '
          'but act_qtype is None. Please either unset act_static_scale, '
          f'or set act_qtype to enable activation quantization. (Rule: {rule})'
      )
    if rule.weight_sparsity_prune and rule.weight_sparsity is None:
      raise ValueError(
          'Invalid rule: weight_sparsity_prune=True requires weight_sparsity'
          f' to be set. (Rule: {rule})'
      )
    if rule.weight_sparsity is not None and not self._supports_weight_sparsity:
      raise NotImplementedError(
          f'{type(self).__name__} does not support weight_sparsity.'
      )
    if rule.act_static_scale is None:
      rule = dataclasses.replace(rule, act_static_scale=False)
    if rule.act_calibration_method is None:
      rule = dataclasses.replace(rule, act_calibration_method='absmax')
    return rule

  def get_intercept_map(self) -> dict[str, Callable[..., Any]]:
    """Returns the intercept map for interception.wrap_func_intercepted."""
    # Common functions that are intercepted by all quantization providers.
    intercept_map = {
        # get_current_rule.__code__ is patched, so this fallback queries inner
        # providers while self is disabled on the current thread.
        'qwix._src.qconfig.get_current_rule': (
            lambda op_name: self._get_current_rule_and_op_id(
                op_name, only_rule=True
            )[0]
            or get_current_rule(op_name)
        )
    }
    if interception.has_attribute('jax.experimental.pallas.pallas_call'):
      # 1. Disable interceptions during the pallas_call factory setup.
      # 2. Wrap the returned callable so that interceptions remain disabled
      #    during deferred execution.
      intercept_map['jax.experimental.pallas.pallas_call'] = (
          lambda *args, **kwargs: interception.disable_interceptions(
              interception.disable_interceptions(pl.pallas_call)(
                  *args, **kwargs
              )
          )
      )
    return intercept_map

  def get_interceptors(
      self,
  ) -> Sequence[Callable[[], interception.Interceptor]]:
    """Returns a list of interceptor factories.

    The default implementation returns a single interceptor that handles
    all ops. Subclasses can override this method to return multiple
    interceptors if needed (e.g. ODML providers).
    """
    return [
        lambda: interception.Interceptor(
            mapping=self.get_intercept_map(), id=id(self)
        )
    ]

  def process_model_inputs(
      self, model: Any, model_args: Sequence[Any], model_kwargs: dict[str, Any]
  ) -> tuple[Any, Sequence[Any], dict[str, Any]]:
    """Process the model and its inputs before it is called."""
    if isinstance(model, nnx.Module):
      for _, node in model.iter_modules():
        # Clear the op_count which is used in _get_current_rule_and_op_id below.
        aux_data.clear(node)
    return model, model_args, model_kwargs

  def process_model_output(self, method_name: str, model_output: Any) -> Any:
    """Process the model output before it is returned."""
    del method_name
    self._initial_run_complete = True
    return model_output

  def _get_current_rule_and_op_id(
      self,
      op_name: str,
      *,
      only_rule: bool = False,
      repeated_call: bool = False,
  ) -> tuple[QuantizationRule | None, str | None]:
    """Returns the quantization rule and a unique op id for given op.

    This function is intended to be called by subclasses.

    Args:
      op_name: The name of the op.
      only_rule: If True, only return the rule and not the op id.
      repeated_call: If True, use the previous op id. This is useful when this
        function is called multiple times for the same op.

    Returns:
      A tuple of the quantization rule and a unique op id for the given op.
    """
    # Lookup the rule.
    module_path = '/'.join(map(str, flax_util.get_current_module_path()))
    rule_idx = None
    for idx, rule in enumerate(self._rules):
      if re.fullmatch(rule.module_path, module_path) and (
          not rule.op_names or op_name in rule.op_names
      ):
        rule_idx = idx
        break
    rule = self._rules[rule_idx] if rule_idx is not None else None
    if rule_idx is not None:
      self._rule_matches[rule_idx] += 1
    if only_rule:
      return rule, None

    # Always generate op_id regardless of whether a rule is found.
    module = flax_util.get_current_module()
    tracking_key = module.scope if isinstance(module, nn.Module) else module
    count = aux_data.get(tracking_key, op_name + '_count', 0)
    if repeated_call:
      count -= 1
    else:
      aux_data.set(tracking_key, op_name + '_count', count + 1)
    op_id = op_name + str(count)

    if (module_path, op_id) not in self._logged_ops:
      # Avoid logging the same message multiple times.
      self._logged_ops.add((module_path, op_id))
      logging.debug(
          '[QWIX] module=%r op=%s rule=%s', module_path, op_id, rule_idx
      )
    return rule, op_id

  def get_unused_rules(self) -> Sequence[QuantizationRule]:
    """Returns the quantization rules that did not match any operations.

    This should be called after model quantization (e.g., `quantize_model`) to
    verify that all rules were applied as expected. A rule is considered unused
    if its `module_path` regex did not match any module's path, or if its
    `op_names` did not match any intercepted operation within a matching module.

    Returns:
      A sequence of unused quantization rules.
    """
    if not self._initial_run_complete:
      raise ValueError(
          'Quantization is not complete yet. Cannot determine unused rules'
          ' before model execution. In Linen, run a forward pass with'
          ' model.apply(...) or model.init(...) before calling'
          ' get_unused_rules(). In NNX, call quantize_model(..., dummy_inputs)'
          ' or run the model once.'
      )
    return [
        self._rules[i]
        for i, rule_matches in enumerate(self._rule_matches)
        if rule_matches == 0
    ]

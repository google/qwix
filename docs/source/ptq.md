# Post-Training Quantization (PTQ)

```{note}
NOTE: This is for PTQ on XLA devices (CPU/GPU/TPU). ODML models deployed through
the LiteRT converter should use [ODML modes](odml.md).
```

Post-training quantization optimizes serving performance on XLA devices. It's
achieved by quantizing weights ahead of time and computing with quantized types.
When static-range quantization is enabled, PTQ also pre-calculates the scales so
that the cost of activation quantization is minimal.

PTQ can be used alone, or used together with QT to recover some quality.

## PTQ with Qwix

PTQ in Qwix is implemented by `PtqProvider` and can be applied to model with
`quantize_model`.

`````{tabs}
````{tab} Linen
```py
fp_model = SomeLinenModel()
ptq_model = qwix.quantize_model(fp_model, qwix.PtqProvider(rules))
```
````
````{tab} NNX
```py
fp_model = SomeNnxModel()
ptq_model = qwix.quantize_model(fp_model, qwix.PtqProvider(rules), model_input)
```

Since NNX model allocates weights upon initialization, it's possible that the
floating-point weights cannot fit in the serving topology at all. Using JIT can
eliminate the intermediate `fp_model`.

```py
def create_quantized_model():
  fp_model = SomeNnxModel()
  return qwix.quantize_model(fp_model, qwix.PtqProvider(rules), model_input)

ptq_model = nnx.jit(create_quantized_model)()
```
````
`````

A more common practice is to use `eval_shape` instead of JIT above to obtain an
abstract PTQ model, and use `quantize_params` below to obtain the quantized
weights, as demonstrated below.

## Weight quantization

Besides quantizing the model, PTQ also requires weights to be quantized ahead of
time. This can be achieved by the `quantize_params` function.

`````{tabs}
````{tab} Linen
```py
# Floating-point params, usually loaded from checkpoints.
fp_params = ...

# Initialize abstract quantized params, which serve as a template so that the
# quantize_params function knows how to quantize each weight.
abs_ptq_variables = jax.eval_shape(ptq_model.init, jax.random.key(0), model_input)

ptq_params = qwix.quantize_params(fp_params, abs_ptq_variables['params'])

# ptq_params contains the quantized weights and can be consumed by ptq_model.
quantized_model_output = ptq_model.apply({'params': ptq_params}, model_input)
```
````
````{tab} NNX
```py
# Load or initialize unquantized params. This should be a "pure dict".
fp_params = ...

# Create an abstract quantized model, which serves as a template so that the
# quantize_params function knows how to quantize each weight.
abs_ptq_model = nnx.eval_shape(create_quantized_model)

ptq_params = qwix.quantize_params(fp_params, abs_ptq_model)

# Update the abstract model with the actual quantized params.
nnx.update(abs_ptq_model, ptq_params)
# Now abs_ptq_model contains the actual weights and can be called.
abs_ptq_model(model_input)
```
````
`````

The intermediate `ptq_params` can be saved to disk, creating a quantized
checkpoint. This practice is commonly known as **offline quantization**. Qwix
recommends **online quantization** whenever possible because

*   Eliminating the offline quantization step improves the development velocity,
    and reduces the maintenance cost of multiple checkpoints.
*   The structure of `ptq_params` is the implementation detail of Qwix, which is
    subject to change, creating incompatibility of quantized checkpoints.

When using online quantization, the `fp_params` may be too large to fit in the
HBM of the serving topology. To solve this, `quantize_params` also takes a
subtree of `fp_params`. For example, we could load the checkpoints layer by
layer and quantize each layer immediately, which is known as **pipelined
checkpoint loading and quantization**.

### Alternative way to quantize weights

For smaller models where HBM limit is not a concern, weight quantization can be
achieved by feeding the unquantized weights to the PTQ models themselves. The
PTQ models will quantize them correctly and replace the original weights. This
can be convenient especially for NNX models.

`````{tabs}
````{tab} Linen
```py
# Assume fp_variables contains the correct unquantized weights.
_, ptq_variables = ptq_model.apply(fp_variables, model_input, mutable=True)
# ptq_variables contains the quantized weights now.
```

This could look tricky and non-obvious for most users. Thus it's recommended to
always use `quantized_params` for Linen models.
````
````{tab} NNX
```py
# Assume model contains the correct unquantized weights. quantize_model will
# also quantize the weights.
ptq_model = qwix.quantize_model(model, qwix.PtqProvider(rules), model_input)
# ptq_model contains the correct quantized weights now.
```
````
`````

### Static-range quantization

In [SRQ](basics.md#srq), the PTQ model contains extra static scales that needs
to be calculated from the `quant_stats` collected during QT. In this case,
additional arguments need to be provided to `quantize_params`.

`````{tabs}
````{tab} Linen
```py
model = SomeLinenModel(...)
rules = [
    qconfig.QuantizationRule(
        weight_qtype="int8",
        act_qtype="int8",
        act_static_scale=True,
    ),
]

qt_model = qwix.quantize_model(model, qwix.QtProvider(rules))
qt_variables = qt_model.init(jax.random.key(0), model_input)
# qt_variables contains "params" and "quant_stats".

ptq_model = qwix.quantize_model(model, qwix.PtqProvider(rules))
abs_ptq_variables = jax.eval_shape(ptq_model.init, jax.random.key(0), model_input)

ptq_params = qwix.quantize_params(
    qt_variables['params'],
    abs_ptq_variables['params'],
    qt_variables['quant_stats'],
)
```
````
````{tab} NNX
```py
model = SomeNnxModel(...)
rules = [
    qconfig.QuantizationRule(
        weight_qtype="int8",
        act_qtype="int8",
        act_static_scale=True,
    ),
]

qt_model = qwix.quantize_model(model, qwix.QtProvider(rules), model_input)
# qt_model contains both params and quant_stats.

# quantize_model converts the quant_stats if the PTQ model is converted from
# a QT model.
ptq_model = qwix.quantize_model(qt_model, qwix.PtqProvider(rules), model_input)

# It's also possible to use quantize_params for NNX models.
ptq_params = qwix.quantize_params(
    nnx.to_pure_dict(nnx.state(qt_model, nnx.Param)),
    ptq_model,  # or abs_ptq_model
    nnx.to_pure_dict(nnx.state(qt_model, qwix.QuantStat)),
)
```
````
`````

(measuring-4-bit-memory)=
### Measuring 4-bit memory footprint

XLA natively packs 4-bit dtypes (`jnp.int4`, `jnp.uint4`, `jnp.float4_e2m1fn`)
to 0.5 bytes/element in TPU and GPU HBM, so manual `uint8` nibble-packing is not
needed (and interferes with XLA's native sub-byte fusion and codegen).

When inspecting a quantized array's size:

*   **`.nbytes` overstates 4-bit device footprint by 2x:** NumPy/`ml_dtypes`
    reports `itemsize == 1` for sub-byte dtypes, so `qvalue.nbytes` equals 1
    byte/element. Use `jax.dtypes.itemsize_bits(qvalue.dtype)` for logical
    bitwidth, and `compiled.memory_analysis()` or
    `device.memory_stats()['bytes_in_use']` for actual device HBM.
*   **GPU eager vs. JIT measurement:** On GPU, measuring `bytes_in_use` around
    an eagerly created or copied array can overstate footprint due to allocator
    behavior; measure outputs of `@jax.jit` functions instead.
*   **Host and serialization:** Host NumPy arrays and checkpoint formats without
    native 4-bit dtypes (such as SafeTensors) still store 1 byte/element unless
    packed at export time.

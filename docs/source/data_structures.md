# Data Structures

The `QArray` is the backbone of the Qwix library. It serves as the fundamental
data structure that encapsulates quantized data (integers) alongside its
quantization parameters (scale and zero-point).

By wrapping these elements together, `QArray` allows quantized tensors to be
passed around and manipulated seamlessly, ensuring that the quantization
context is preserved throughout the computation graph.

```{note}
For 4-bit `qvalue` dtypes (such as `jnp.int4`), `qvalue.nbytes` reports 1
byte/element because NumPy/`ml_dtypes` sets `itemsize == 1`, even though XLA
natively packs `jnp.int4` to 0.5 bytes/element in TPU and GPU HBM. See
[Measuring 4-bit memory footprint](ptq.md#measuring-4-bit-memory) for details.
```

```{eval-rst}
.. autoclass:: qwix.QArray
  :members:
  :undoc-members:
  :exclude-members: qvalue, scale, zero_point, qtype, dequant_dtype

.. autofunction:: qwix.quantize
.. autofunction:: qwix.dequantize
```

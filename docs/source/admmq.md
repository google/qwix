# ADMM-Q for Qwix

ADMM-Q as a calibration-based algorithm for [Qwix](https://github.com/google/qwix),
Google's JAX quantization library. It plugs in exactly like Qwix's GPTQ
(`qwix.contrib.gptq`): calibrate, transform the weights, serve with Qwix's
`PtqProvider`.

| File | Mirrors | Contents |
|---|---|---|
| `admmq_core.py` | `qwix/contrib/gptq_core.py` | `quantize_weight(W, H, how) -> (QArray, loss)`: the ADMM-Q solver on Qwix's grid |
| `admmq.py` | `qwix/contrib/gptq.py` | `AdmmqRule`, `AdmmqCalibrationProvider`, `quantize_params` |
| `admmq_test.py` | `qwix/tests/contrib/gptq_test.py` | core and end-to-end tests (Linen, NNX, einsum) |

`../solvers.py` (PyTorch) and `../solvers_jax.py` (standalone JAX) are unchanged.

## Usage

```python
import jax, jax.numpy as jnp, qwix
from qwix.contrib import admmq

rules = [admmq.AdmmqRule(module_path='.*', weight_qtype=jnp.int4)]

# 1. Calibration: collects X @ X.T per weight (same statistic as GPTQ).
cal_model = qwix.quantize_model(model, admmq.AdmmqCalibrationProvider(rules))
for batch in calibration_dataset:
    _, new_vars = cal_model.apply(variables, batch, mutable='quant_stats')
    variables.update(new_vars)

# 2. Weight transformation with ADMM-Q.
ptq_model = qwix.quantize_model(model, qwix.PtqProvider(rules))
abs_vars = jax.eval_shape(ptq_model.init, jax.random.key(0), model_input)
params = admmq.quantize_params(
    variables['params'], abs_vars['params'], variables['quant_stats'])

# 3. Serve with Qwix's PtqProvider, as for PTQ / GPTQ.
y = ptq_model.apply({'params': params}, model_input)
```

NNX models follow the NNX example in Qwix's `docs/source/gptq.md`, with
`admmq` in place of `gptq`.

## Behavior

- By default, the same algorithm as the PyTorch reference code
  (`solvers.py`): clip-ratio scale search, ADMM with one eigendecomposition
  per weight (the B-update is solved in the eigenbasis; the inverse of
  H + rho I is never built), a single guarded scale refresh when progress
  stalls, and PairSwap on ill-conditioned layers. See "Options" below for the
  paper's variants.
- Uses Qwix's grid and calibration, not SpinQuant's. For int4 the codes are
  in [-8, 7]. Symmetric scales are absmax / 7.5. Asymmetric (`minmax`) uses
  an integer zero point. Any `weight_calibration_method` and `tile_size` that
  Qwix supports also work here.
- Supports integer qtypes (`int4`, `int8`, `'int2'`…`'int7'`). Other qtypes
  (fp8, nf4, mx formats) fall back to Qwix's PTQ with a warning.
- The eigendecomposition runs in float64. float64 is enabled only inside
  `quantize_weight` (`jax.enable_x64`), not globally. On backends without
  float64, such as TPU, it runs in float32 instead (`eigh_dtype='auto'`), with
  the default damping plus an eigenvalue floor of 1e-6 times the largest
  eigenvalue. Matmuls run at full float32 precision
  (`jax.default_matmul_precision('highest')`), because JAX otherwise allows
  TF32 on NVIDIA GPUs.

## Options: paper vs. reference code

The paper (arXiv:2605.11222v2) and the PyTorch reference code differ in four
small ways. Each is an option of `admmq_core.quantize_weight` (and of
`admmq.quantize_params` with an `admmq_` prefix). The defaults are the
reference code's, so default results are bit-identical to before these options
existed. `preset='paper'` switches all four paper choices at once; options
given explicitly override the preset.

| Option | Default (`preset='reference'`) | `preset='paper'` | Source |
|---|---|---|---|
| `rho_update_every` | `3`: rho grows every 3 iterations | `1`: every iteration | paper Sec. 3.6, Alg. 1; solvers.py:537 |
| `pairswap` | `'ill_conditioned'`: only if cond > 5e4 | `'always'` (also `'never'`) | paper Alg. 1 line 13; solvers.py:450, 550 |
| `refresh_accept` | `'reference'`: re-fit to B, keep if the Hessian-weighted error drops by 1e-3, one try | `'appendix_b'`: re-fit to B + V/rho, keep if the D-update objective does not rise (Eq. 13), retry until one is accepted | paper App. B; solvers.py:340-390 |
| `damping_base` | `'mean_diag'`: 0.01 x mean(diag H), as GPTQ | `'trace'`: 0.01 x Tr(H), App. D's literal formula | paper App. D; solvers.py:434 |
| `ill_conditioned_schedule` | `True`: rho 0.05 (0.01 if cond > 3e5), growth 1.05, if cond > 5e4 | `True` | solvers.py:449-456; not in the paper |

`'trace'` damping is C times stronger than `'mean_diag'` (110x for an
11008-wide layer), although the same sentence of the paper cites GPTQ's
mean-diagonal damping. It is most likely a slip in the paper's wording; use
`preset='paper', damping_base='mean_diag'` to get the paper's other three
choices without it.

## Running the tests

The files import each other as `qwix.contrib.*`, so they must sit inside a
Qwix checkout: `admmq.py` and `admmq_core.py` in `qwix/contrib/`, and
`admmq_test.py` in `tests/contrib/`. From the root of that checkout:

```bash
pip install "flax>=0.12" absl-py   # plus jax
PYTHONPATH=$PWD python tests/contrib/admmq_test.py
```

On a machine with hundreds of cores and a per-user thread limit, such as a
shared cluster login node, prefix the command with `taskset -c 0-3`.
Otherwise XLA tries to start one thread per core and can hit that limit.

## Note on Qwix's GPTQ

Qwix's `gptq_core.quantize_weight` (as of commit 67ff467) fails on asymmetric
rules. Line 158 evaluates `zero_point and zero_point.squeeze(1)`, which raises
"truth value of an array is ambiguous". The ADMM-Q tests therefore compare
against GPTQ on symmetric rules only.

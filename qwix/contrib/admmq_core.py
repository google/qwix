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

"""ADMM-Q algorithm on Qwix's quantization grid.

This is the ADMM-Q weight quantizer from

  ADMM-Q: An Improved Hessian-based Weight Quantizer for Post-Training
  Quantization of Large Language Models (COLM 2026)

written against Qwix's quantization primitives, so that its result is a regular
``qarray.QArray`` that Qwix's PtqProvider can serve. It follows the same
contract as ``qwix.contrib.gptq_core.quantize_weight``: it minimizes
||W @ X - W_q @ X||^2 given the Hessian H = X @ X.T.

The algorithm is the one in ``admm-q-main/solvers_jax.py`` (itself a port of
``solvers.py``):

* Scales come from a clip-ratio search over Qwix's own calibration (absmax,
  minmax, ...), shrinking the calibrated range and keeping the ratio with the
  smallest |error|^2.4 per scale tile.
* ADMM splits the weights into a free copy B and an on-grid copy D. Each
  iteration solves for B exactly in the eigenbasis of H (one
  eigendecomposition up front, in float64, or in float32 on backends without
  float64 such as TPU; the inverse of H + rho I is never formed), projects
  onto the grid for D, and updates the dual V.
  rho grows by ``rho_update`` every ``rho_update_every`` iterations.
* If the error stalls, the scales are re-fitted to the current iterate and
  kept only if they pass an acceptance test (``refresh_accept``).
* Ill-conditioned layers get a smaller rho and slower growth. A final greedy
  PairSwap pass runs on every layer, or only on ill-conditioned ones
  (``pairswap``).

Paper vs. reference code, and the options that choose between them. The paper
(Algorithm 1, Appendices B and D) and the PyTorch reference code used for the
paper's experiments differ in four small ways. Each difference is an option
of ``quantize_weight``, and ``preset`` sets all of them at once:

  option                    preset='reference'         preset='paper'
                            (default)
  rho_update_every          3 (solvers.py:410, 537)    1 (Alg. 1, Sec. 3.6)
  pairswap                  'ill_conditioned'          'always' (Alg. 1,
                            (solvers.py:450, 550)      line 13)
  refresh_accept            'reference'                'appendix_b' (App. B)
                            (solvers.py:340-390)
  damping_base              'mean_diag'                'trace' (App. D)
                            (solvers.py:434)
  ill_conditioned_schedule  True (solvers.py:449-456)  True (not in paper)

The default, ``preset='reference'``, reproduces the reference code, and this
file before these options existed, bit for bit; the paper's choices are opt
in. Explicit options override the preset. ``ill_conditioned_schedule`` is True
in both presets: the paper does not mention it, and the reference code always
applies it. The 'trace' damping is Appendix D's literal formula; it damps C
times harder than the GPTQ damping that the same sentence cites, so it is most
likely a slip in the paper's wording. See each option in ``quantize_weight``.

Hyperparameters and where they come from. "Paper" means arXiv:2605.11222v2
(Aug 31, 2026); "reference code" means ``admm-q-main/solvers.py``, the PyTorch
implementation used for the paper's experiments.

* rho = 0.1, rho_update = 1.1, max_iter = 300: paper, Appendix D
  ("Implementation details of ADMM-Q"). Growing rho geometrically keeps
  sum(1 / rho_t) finite, which is the condition for the convergence result in
  Section 3.6 (Theorem 1). The paper grows rho every iteration
  ("rho_t = rho_0 gamma^t", Section 3.6); the reference code applies the
  factor once every 3 iterations (solvers.py:409-410, 537). The
  ``rho_update_every`` option picks between them.
* rho cap of 1e6: empirical default from the reference implementation
  (solvers.py:538). Its purpose is not documented there; it bounds rho
  after many updates.
* Early stopping (``switch_iter = 30``, relative change of D below 1e-6):
  empirical default from the reference implementation (solvers.py:541).
* Grid refresh: paper, Section 3.3 ("Grid refresh") and Appendix B. The
  paper does not say when to refresh. Both modes use the reference code's
  trigger: the relative error improvement over the last
  ``stagnation_window = 4`` checks falls below ``stagnation_tol = 1e-3``
  (empirical defaults, solvers.py:413-416, 512-519). With
  ``refresh_accept='appendix_b'``, the grid is re-fitted to the projection
  target W + V / rho with the initial fitting routine, and accepted if it
  does not increase the D-update objective (Appendix B, Eq. 13); at most one
  refresh is accepted. With ``'reference'``, the grid is re-fitted to the
  iterate B, accepted only if it lowers the true Hessian-weighted error by
  ``refresh_accept_rel = 1e-3`` (solvers.py:385), and tried only once.
* Condition-number thresholds 5e4 and 3e5, and the ill-conditioned settings
  (rho = 0.05, or 0.01 above 3e5; rho_update = 1.05; PairSwap): empirical
  defaults from the reference implementation (solvers.py:449-456, 550). They
  are not stated in the paper. The condition number is that of the damped,
  diagonally normalized H (Section 3.2), so it is scale free. The intuition
  (ours, not tested in the paper) is that a smaller, slower-growing rho lets
  B move further from the starting grid before the penalty pins it to D.
  ``ill_conditioned_schedule=False`` turns these settings off.
  Algorithm 1 in the paper runs PairSwap (Section 3.5) on every layer; the
  reference code runs it only on ill-conditioned layers. The ``pairswap``
  option picks between them.
* Clip-ratio search (``norm = 2.4``, ``grid = 100``, ``maxshrink = 0.8``):
  the paper (Section 3.4, "Clipping Heuristics", and Appendix D) states 100
  grid points and maximum shrink 0.8, and says it is "the default method used
  in GPTQ and SpinQuant". The exponent 2.4 is not stated in the paper; it is
  the default of GPTQ's reference quantizer (IST-DASLab/gptq, quant.py,
  ``Quantizer.configure``), carried over unchanged in solvers.py:73.
* ``percdamp = 0.01`` of the mean diagonal of H: GPTQ's damping, as in
  ``gptq_core`` and the reference code (solvers.py:434). Appendix D writes
  "H' = H + 0.01 Tr(X^T X) I, following Frantar et al. [2023]", but
  Tr(X^T X) = C mean(diag), so read literally that is C times stronger than
  the GPTQ damping it cites (110x at C = 11008). ``damping_base='trace'``
  implements the literal formula (part of ``preset='paper'``); it is not the
  default.

Grid conventions are Qwix's, not SpinQuant's: for int4, codes lie in [-8, 7];
symmetric scales are absmax / 7.5 (``numerics.get_symmetric_bound``) and
asymmetric ones use an integer zero point in the same signed range.

Only integer qtypes are supported (int2-int8, including the synthetic 'int3'
etc.). ``is_supported`` tells callers when to fall back to plain PTQ.
"""

# We try to use the same naming as solvers.py / gptq_core.py, thus
# pylint: disable=invalid-name

from collections.abc import Mapping
import dataclasses
import functools
from typing import Any

from absl import logging
import jax
from jax import lax
import jax.numpy as jnp
import numpy as np
from qwix._src.core import qarray

F32 = jnp.float32
F64 = jnp.float64


# ---------------------------------------------------------------------------
# Grid helpers
# ---------------------------------------------------------------------------


def _int_bounds(qtype: Any) -> tuple[float, float]:
  """Returns the (qmin, qmax) integer codes for qtype, or raises ValueError."""
  if isinstance(qtype, str):
    if qtype in ('int2', 'int3', 'int5', 'int6', 'int7'):
      bits = int(qtype[3:])
      return -(2.0 ** (bits - 1)), 2.0 ** (bits - 1) - 1
    raise ValueError(f'ADMM-Q does not support qtype {qtype!r}.')
  dtype = jnp.dtype(qtype)
  if not jnp.issubdtype(dtype, jnp.integer) or dtype.itemsize > 1:
    raise ValueError(f'ADMM-Q does not support qtype {qtype!r}.')
  info = jnp.iinfo(dtype)
  return float(info.min), float(info.max)


def is_supported(how: qarray.HowToQuantize) -> bool:
  """Whether ADMM-Q can quantize with this HowToQuantize."""
  try:
    _int_bounds(how.qtype)
  except (ValueError, TypeError):
    return False
  return how.noise_fn is None


def _freeze(x: Any) -> Any:
  """A hashable view of x: mappings and collections become sorted tuples."""
  if isinstance(x, Mapping):
    return tuple(sorted((k, _freeze(v)) for k, v in x.items()))
  if isinstance(x, (set, frozenset)):
    return tuple(sorted(_freeze(v) for v in x))
  if isinstance(x, (list, tuple)):
    return tuple(_freeze(v) for v in x)
  return x


class _StaticHow:
  """Wraps a HowToQuantize so it can be a static jit argument.

  HowToQuantize is a frozen dataclass, but its tiled_axes is a dict, so it
  cannot be hashed. This wrapper keeps the original object, so every field
  reaches the jitted code unchanged. Hashing and equality use all dataclass
  fields, so fields added to HowToQuantize later are covered too.
  """

  __slots__ = ('how', '_key')

  def __init__(self, how: qarray.HowToQuantize):
    self.how = how
    self._key = tuple(
        (f.name, _freeze(getattr(how, f.name)))
        for f in dataclasses.fields(how)
    )

  def __hash__(self) -> int:
    return hash(self._key)

  def __eq__(self, other: Any) -> bool:
    return isinstance(other, _StaticHow) and self._key == other._key


def _expand(x: jax.Array, shape: tuple[int, int]) -> jax.Array:
  """Broadcasts a (sR, sC) scale/zero-point grid to the full (R, C) shape."""
  (R, C), (sR, sC) = shape, x.shape
  return jnp.repeat(jnp.repeat(x, R // sR, axis=0), C // sC, axis=1)


def _reduce(e: jax.Array, scale_shape: tuple[int, ...]) -> jax.Array:
  """Sums a full (R, C) array over each scale tile, giving (sR, sC)."""
  (R, C), (sR, sC) = e.shape, scale_shape
  return e.reshape(sR, R // sR, sC, C // sC).sum(axis=(1, 3))


def _zero_like_scale(zp: jax.Array | None, scale: jax.Array) -> jax.Array:
  return jnp.zeros_like(scale) if zp is None else zp.astype(scale.dtype)


def fake_quant(x, scale, zero, qmin, qmax):
  """Rounds x onto the grid and maps it back. scale/zero are full size."""
  q = jnp.clip(jnp.round(x / scale + zero), qmin, qmax)
  return (q - zero) * scale


def find_scale_zero(
    w: jax.Array,
    target: jax.Array,
    how: qarray.HowToQuantize,
    *,
    mse: bool = True,
    norm: float = 2.4,
    grid: int = 100,
    maxshrink: float = 0.8,
) -> tuple[jax.Array, jax.Array | None]:
  """Qwix calibration plus ADMM-Q's clip-ratio search.

  The calibrated range of ``w`` (absmax, or min/max) is shrunk by ratios
  1, 1 - 1/grid, ..., down to (but excluding) 1 - maxshrink, i.e. 80 ratios
  from 1.00 to 0.21 by default, and each scale tile keeps the ratio whose
  quantization of ``w`` is closest to ``target`` in the ``norm``-norm. The
  defaults are GPTQ's MSE clipping search (see the module docstring).

  Args:
    w: weights that define the grid, shape (rows, columns).
    target: weights the error is measured against, same shape.
    how: how to quantize.
    mse: if False, return Qwix's plain calibration (no search).
    norm: error exponent. 2.4 is the default of GPTQ's reference quantizer
      (not stated in the ADMM-Q paper); it weights large errors a bit more
      than plain MSE.
    grid: number of ratio steps per unit (paper, Appendix D: 100).
    maxshrink: how far the range may shrink (paper, Appendix D: 0.8).

  Returns:
    (scale, zero_point) in Qwix's scale shape; zero_point is None for
    symmetric quantization.
  """
  calib = qarray.calibrate(w, how)
  scale, zp = qarray.compute_scale_zero_point(calib, how.qtype)
  if not mse:
    return scale, zp
  qmin, qmax = _int_bounds(how.qtype)
  shrink = jnp.asarray(
      1.0 - np.arange(int(maxshrink * grid)) / grid, dtype=w.dtype
  )
  zp0 = _zero_like_scale(zp, scale)

  def step(carry, p):
    best, s_best, z_best = carry
    s, z = qarray.compute_scale_zero_point(
        {k: v * p for k, v in calib.items()}, how.qtype
    )
    z = _zero_like_scale(z, s)
    dq = fake_quant(w, _expand(s, w.shape), _expand(z, w.shape), qmin, qmax)
    err = _reduce(jnp.abs(dq - target) ** norm, s.shape)
    better = err < best
    return (
        jnp.where(better, err, best),
        jnp.where(better, s, s_best),
        jnp.where(better, z, z_best),
    ), None

  best = jnp.full(scale.shape, jnp.inf, dtype=w.dtype)
  (_, scale, zp_f), _ = lax.scan(step, (best, scale, zp0), shrink)
  return scale, (None if zp is None else zp_f.astype(zp.dtype))


def _recon(D, W, H):
  """Hessian-weighted error  sum((D - W) H (D - W)^T)."""
  diff = D - W
  return jnp.sum((diff @ H) * diff)


# ---------------------------------------------------------------------------
# ADMM
# ---------------------------------------------------------------------------

# Damping for the float32 path (used when float64 is unavailable, e.g. TPU).
# float32 eigh has an absolute eigenvalue error of roughly 1e-7 times the
# largest eigenvalue. Eigenvalues below that level are rounding noise and can
# even come out negative, which would also distort the condition number that
# picks rho. The float32 path therefore damps the bottom of the spectrum:
# eigenvalues are clamped from below at FLOAT32_EIG_FLOOR (1e-6, about 10x the
# float32 rounding level) times the largest one. This caps the condition
# number at 1e6, still above the 3e5 threshold, so the rho choice still works.
#
# Uniform extra damping (a higher percdamp) was measured and rejected: on
# synthetic layers with 512 to 11008 columns, raising percdamp from 0.01 to
# 0.02 raised the float32 loss by 8% to 170% over float64, and 0.05 by up to
# 5x, because the damped H is a different objective. A floor of 1e-4 is also
# too heavy: when one eigenvalue dominates (inputs with a shared component),
# it clamps most of the spectrum and the loss grew by up to 60x. With the
# defaults below, the float32 loss was within -2% to +5% of float64 on every
# layer tested. FLOAT32_PERCDAMP is kept as a knob; at 0.01 it adds nothing
# to the default percdamp.
FLOAT32_PERCDAMP = 0.01
FLOAT32_EIG_FLOOR = 1e-6

# PairSwap scores moves on the raw (unnormalized) H with its own light
# damping: 1e-4 times the mean diagonal, as in the reference code
# (solvers.py:675, pairswap_batched). Empirical default; not in the paper.
PAIRSWAP_PERCDAMP = 1e-4

# Condition numbers (of the damped, normalized H) above which a layer counts
# as ill-conditioned and very ill-conditioned. Empirical defaults from the
# reference implementation (solvers.py:449-456); not in the paper.
ILL_CONDITIONED = 5e4
VERY_ILL_CONDITIONED = 3e5

# Settings that differ between the paper and the reference code. See the
# module docstring and quantize_weight's Args.
PRESETS = {
    # The default: the PyTorch reference code (solvers.py), bit for bit.
    'reference': dict(
        rho_update_every=3,
        pairswap='ill_conditioned',
        refresh_accept='reference',
        damping_base='mean_diag',
        ill_conditioned_schedule=True,
    ),
    # The paper's text, read literally, for the four places it differs.
    'paper': dict(
        rho_update_every=1,
        pairswap='always',
        refresh_accept='appendix_b',
        damping_base='trace',
        ill_conditioned_schedule=True,
    ),
}
_CHOICES = {
    'pairswap': ('always', 'ill_conditioned', 'never'),
    'refresh_accept': ('appendix_b', 'reference'),
    'damping_base': ('mean_diag', 'trace'),
}


def resolve_options(
    preset: str = 'reference', **overrides: Any
) -> dict[str, Any]:
  """Returns the preset's options, with every non-None override applied.

  Args:
    preset: 'reference' (default) or 'paper' (see PRESETS).
    **overrides: options from PRESETS; None keeps the preset's value.

  Returns:
    A dict with every key of a preset.
  """
  if preset not in PRESETS:
    raise ValueError(f'Unknown preset {preset!r}; use one of {list(PRESETS)}.')
  opts = dict(PRESETS[preset])
  for name, value in overrides.items():
    if name not in opts:
      raise TypeError(f'Unknown ADMM-Q option {name!r}.')
    if value is not None:
      opts[name] = value
  for name, choices in _CHOICES.items():
    if opts[name] not in choices:
      raise ValueError(f'{name} must be one of {choices}, got {opts[name]!r}.')
  if int(opts['rho_update_every']) < 1:
    raise ValueError('rho_update_every must be at least 1.')
  opts['rho_update_every'] = int(opts['rho_update_every'])
  opts['ill_conditioned_schedule'] = bool(opts['ill_conditioned_schedule'])
  return opts


def resolve_eigh_dtype(eigh_dtype: str, W: jax.Array | None = None) -> Any:
  """Maps 'auto' | 'float64' | 'float32' to the dtype used for eigh.

  'auto' picks float64 unless the backend cannot run it: TPUs have no float64
  eigh, so they get float32.

  Args:
    eigh_dtype: 'auto', 'float64' or 'float32'.
    W: optional array whose device decides the backend for 'auto'.

  Returns:
    jnp.float64 or jnp.float32.
  """
  if eigh_dtype == 'float64':
    return F64
  if eigh_dtype == 'float32':
    return F32
  if eigh_dtype != 'auto':
    raise ValueError(f'Unknown eigh_dtype {eigh_dtype!r}.')
  platform = jax.default_backend()
  if W is not None and hasattr(W, 'devices'):
    try:
      platform = next(iter(W.devices())).platform
    except Exception:  # pylint: disable=broad-exception-caught
      pass
  if platform == 'tpu':
    return F32
  with jax.enable_x64(True):
    if jnp.zeros((), F64).dtype != np.float64:
      return F32
  return F64


@functools.partial(
    jax.jit, static_argnames=('eigh_dtype', 'eig_floor', 'damping_base')
)
def _prepare(
    W, H, percdamp, *, eigh_dtype=F64, eig_floor=0.0, damping_base='mean_diag'
):
  """Damps and normalizes H, and eigendecomposes it once.

  The damping is ``percdamp`` times the mean diagonal of H
  (``damping_base='mean_diag'``) or times its trace (``'trace'``).
  The eigendecomposition runs in ``eigh_dtype`` (float64 by default; float32
  on backends without float64, such as TPU). With ``eig_floor`` > 0, the
  eigenvalues are clamped from below at ``eig_floor`` times the largest one.
  The float32 path uses this to keep rounding noise in the smallest
  eigenvalues from showing up as a huge condition number.
  """
  diag_idx = jnp.arange(H.shape[0])
  if damping_base == 'trace':
    base = jnp.sum(jnp.diag(H))
  else:
    base = jnp.mean(jnp.diag(H))
  damp = (percdamp * base).astype(F32)
  XtX = H.at[diag_idx, diag_idx].add(damp)
  X_norm = jnp.maximum(jnp.sqrt(jnp.diag(XtX)), 1e-8)
  XtX = XtX / X_norm
  XtX = (XtX.T / X_norm).T
  YtX = (W * X_norm) @ XtX
  L, Q = jnp.linalg.eigh(XtX.astype(eigh_dtype))
  if eig_floor > 0:
    L = jnp.maximum(L, eig_floor * L[-1])
  return XtX, X_norm, YtX, L, Q


@functools.partial(
    jax.jit,
    static_argnames=(
        'static_how', 'asym', 'max_iter', 'update_iter', 'switch_iter',
        'stagnation_window', 'refresh_on_stagnation', 'rho_update_every',
        'refresh_accept', 'mse',
    ),
)
def _admm_loop(
    W, H, XtX, X_norm, YtX, L, Q, scale, zp,
    rho, rho_update, stagnation_tol, refresh_accept_rel, *,
    static_how, asym, max_iter, update_iter, switch_iter,
    stagnation_window, refresh_on_stagnation,
    rho_update_every=3, refresh_accept='reference', mse=True,
):
  """All ADMM iterations and the final projection, as one compiled loop.

  ``zp`` is always an array here (zeros for symmetric quantization, where
  ``asym`` is False).

  The iteration order is the reference code's: D-update (project onto the
  grid), then the B-update (the paper's W-update, Eq. 7), then the dual
  update. Algorithm 1 lists the W-update first; the two orders are the same
  ADMM started one half-step apart.
  """
  how = static_how.how
  qmin, qmax = _int_bounds(how.qtype)
  n_checks = max(max_iter // update_iter, 1)
  xn = X_norm[:, None]
  YtX_T = YtX.T
  B_orig = (W * X_norm).T
  Res0 = jnp.sum(B_orig * YtX_T)

  def full(s, z):  # Qwix-shaped grid -> full size, transposed to B's layout
    return _expand(s, W.shape).T, _expand(z, W.shape).T

  def quant_B(B, S_B, Z_B):
    return fake_quant(B / xn, S_B, Z_B, qmin, qmax) * xn

  # (XtX + rho I)^{-1} R = Q diag(1 / (L + rho)) Q^T R. Applying the factors to
  # R costs two (C, C) x (C, rows) matmuls per iteration and never forms the
  # (C, C) inverse, which would otherwise be rebuilt (about 2 C^3 flops, in
  # float64 on the default path) every time rho changes. Only 1 / (L + rho)
  # depends on rho. Works the same when L and Q are float32.
  Q32 = Q.astype(F32)

  def solve(rho, R):
    w = (1.0 / (L + rho)).astype(F32)
    return Q32 @ ((Q32.T @ R) * w[:, None])

  S_B, Z_B = full(scale, zp)
  D = quant_B(B_orig, S_B, Z_B)
  D_base = jnp.maximum(jnp.sum(D**2), 1e-12)

  state = dict(
      i=jnp.int32(0), done=jnp.bool_(False),
      B=B_orig, V=jnp.zeros_like(B_orig), D=D, D_prev=D,
      rho=rho, scale=scale, zp=zp,
      k=jnp.int32(0), err=jnp.zeros(n_checks, L.dtype),
      did_refresh=jnp.bool_(False), refresh_accepted=jnp.bool_(False),
      refresh_pending=jnp.bool_(False), refresh_tries=jnp.int32(0),
  )
  can_refresh = refresh_on_stagnation and 1 <= stagnation_window <= n_checks
  appendix_b = refresh_accept == 'appendix_b'

  def refresh_appendix_b(Wt, D_old, scale, zp):
    """Appendix B: re-fit the grid to the projection target, test Eq. 13.

    ``Wt`` = B + V / rho is the point the D-update projects (the paper's
    W~ = W^(t+1) + V^(t) / rho_t) and ``D_old`` its projection on the current
    grid. The grid is re-fitted to Wt with the same routine as at
    initialization, Wt is projected onto it, and the new grid is kept if
    ||D_new - Wt||^2 <= ||D_old - Wt||^2. The caller then runs the B- and
    V-updates with the accepted D, which is what Eq. 14's dual correction
    achieves in Algorithm 1's order.
    """
    target = (Wt / xn).T
    new_scale, new_zp = find_scale_zero(target, target, how, mse=mse)
    new_zp = _zero_like_scale(new_zp if asym else None, new_scale)
    S_B, Z_B = full(new_scale, new_zp)
    D_new = quant_B(Wt, S_B, Z_B)
    accepted = jnp.sum((D_new - Wt) ** 2) <= jnp.sum((D_old - Wt) ** 2)
    return (
        jnp.where(accepted, D_new, D_old),
        jnp.where(accepted, new_scale, scale),
        jnp.where(accepted, new_zp, zp),
        accepted,
    )

  def refresh(B, scale, zp):
    S_B, Z_B = full(scale, zp)
    old = _recon(quant_B(B, S_B, Z_B).T / X_norm, W, H).astype(L.dtype)
    new_scale, new_zp = find_scale_zero((B / xn).T, W, how, norm=2.0)
    new_zp = _zero_like_scale(new_zp if asym else None, new_scale)
    S_B, Z_B = full(new_scale, new_zp)
    new = _recon(quant_B(B, S_B, Z_B).T / X_norm, W, H).astype(L.dtype)
    rel_drop = (old - new) / jnp.maximum(jnp.abs(old), 1e-12)
    accepted = rel_drop > refresh_accept_rel
    return (
        jnp.where(accepted, new_scale, scale),
        jnp.where(accepted, new_zp, zp),
        accepted,
    )

  def check(s):
    k, B, D = s['k'], s['B'], s['D']
    d_rel = jnp.sum((D - s['D_prev']) ** 2) / D_base
    S_B, Z_B = full(s['scale'], s['zp'])
    Btest = quant_B(B, S_B, Z_B)
    Resc = jnp.sum((Btest - B_orig) * (XtX @ Btest - YtX_T))
    err = s['err'].at[k].set((Resc / Res0).astype(L.dtype))
    s = dict(s, k=k + 1, D_prev=D, err=err)

    if can_refresh:
      n = k + 1
      recent = lax.dynamic_slice(
          err, (jnp.maximum(n - stagnation_window, 0),), (stagnation_window,)
      )
      recent_rel_improve = (recent[0] - recent.min()) / jnp.maximum(
          jnp.abs(recent[0]), 1e-12
      )
      stalled = (n >= max(2, stagnation_window)) & (
          recent_rel_improve < stagnation_tol
      )
      if appendix_b:
        # Re-fit at the next D-update. Keep trying until one is accepted
        # (Appendix B allows "at most one accepted grid refresh").
        s = dict(
            s, refresh_pending=stalled & ~s['refresh_accepted'],
        )
      else:
        # Reference code: one attempt, at this check, on the iterate B.
        should = ~s['did_refresh'] & stalled
        scale, zp, accepted = lax.cond(
            should,
            lambda: refresh(B, s['scale'], s['zp']),
            lambda: (s['scale'], s['zp'], jnp.bool_(False)),
        )
        s = dict(
            s, scale=scale, zp=zp,
            did_refresh=s['did_refresh'] | should,
            refresh_accepted=s['refresh_accepted'] | accepted,
            refresh_tries=s['refresh_tries'] + should.astype(jnp.int32),
        )

    # The 1e-6 stopping tolerance is an empirical default from the reference
    # implementation (solvers.py:541).
    converged = (s['i'] >= switch_iter) & (d_rel < 1e-6)
    return dict(s, done=converged)

  def admm_step(s):
    rho32 = s['rho'].astype(F32)
    V, B = s['V'], s['B']
    S_B, Z_B = full(s['scale'], s['zp'])
    Wt = (V + rho32 * B) / rho32
    D = quant_B(Wt, S_B, Z_B)
    if appendix_b and can_refresh:
      D, scale, zp, accepted = lax.cond(
          s['refresh_pending'],
          lambda: refresh_appendix_b(Wt, D, s['scale'], s['zp']),
          lambda: (D, s['scale'], s['zp'], jnp.bool_(False)),
      )
      tried = s['refresh_pending']
      s = dict(
          s, scale=scale, zp=zp, refresh_pending=jnp.bool_(False),
          did_refresh=s['did_refresh'] | tried,
          refresh_accepted=s['refresh_accepted'] | accepted,
          refresh_tries=s['refresh_tries'] + tried.astype(jnp.int32),
      )
    B = solve(s['rho'], YtX_T - V + rho32 * D)
    V = V + rho32 * (B - D)
    s = dict(s, B=B, V=V, D=D)
    s = lax.cond((s['i'] + 1) % update_iter == 0, check, lambda s: s, s)
    # Geometric growth keeps sum(1 / rho_t) finite (paper, Theorem 1). The
    # paper grows rho every iteration; the reference code every 3, right
    # after its check. The 1e6 cap is an empirical default from the
    # reference implementation (solvers.py:538). From rho = 0.1 with growth
    # 1.1 per iteration, the cap is reached after about 170 iterations; past
    # it rho stays fixed, D stops changing, and the stopping rule ends the
    # loop at the next check.
    grow = (s['i'] + 1) % rho_update_every == 0
    rho = jnp.where(grow, jnp.minimum(s['rho'] * rho_update, 1e6), s['rho'])
    return dict(s, rho=rho, i=s['i'] + 1)

  s = lax.while_loop(
      lambda s: (s['i'] < max_iter) & ~s['done'], admm_step, state
  )

  S_B, Z_B = full(s['scale'], s['zp'])
  W_q = quant_B(s['B'], S_B, Z_B).T / X_norm
  W_q = fake_quant(W_q, S_B.T, Z_B.T, qmin, qmax)
  info = dict(
      iterations=s['i'], converged=s['done'],
      refreshed=s['did_refresh'], refresh_accepted=s['refresh_accepted'],
      refresh_tries=s['refresh_tries'], final_rho=s['rho'],
  )
  return W_q, s['scale'], s['zp'], info


# ---------------------------------------------------------------------------
# PairSwap
# ---------------------------------------------------------------------------


@functools.partial(
    jax.jit,
    static_argnames=(
        'qmin', 'qmax', 'n_rounds', 'n_batches', 'batch', 'percdamp'
    ),
)
def _pairswap(
    W, H, S, Z, D, key, *, qmin, qmax, n_rounds, n_batches, batch,
    percdamp=PAIRSWAP_PERCDAMP,
):
  """Greedy pair-swap local search; S and Z are full size (R, C).

  Each batch samples ``batch`` disjoint column pairs, scores all four +/-1
  grid-step moves per pair and output channel, and applies the single best
  pair. Stops early after a round with no flips. The raw H gets its own light
  damping, ``percdamp`` times its mean diagonal.
  """
  _, D_in = W.shape
  diag_idx = jnp.arange(D_in)
  damp = (percdamp * jnp.mean(jnp.diag(H))).astype(F32)
  Hd = H.at[diag_idx, diag_idx].add(damp)
  H_diag = jnp.diag(Hd)
  sign1 = jnp.array([+1.0, +1.0, -1.0, -1.0], F32)
  sign2 = jnp.array([+1.0, -1.0, +1.0, -1.0], F32)

  def one_batch(b, carry):
    D, G, n_flips, round_key = carry
    perm = jax.random.permutation(jax.random.fold_in(round_key, b), D_in)
    j1, j2 = perm[:batch], perm[batch : 2 * batch]
    g1, g2 = G[:, j1], G[:, j2]
    s1, s2 = S[:, j1], S[:, j2]
    h11, h22, h12 = H_diag[j1], H_diag[j2], Hd[j1, j2]

    # Which +/-1 steps stay on the grid
    q1 = jnp.round(D[:, j1] / s1) + Z[:, j1]
    q2 = jnp.round(D[:, j2] / s2) + Z[:, j2]
    up1, dn1 = q1 < qmax, q1 > qmin
    up2, dn2 = q2 < qmax, q2 > qmin
    valid = jnp.stack([up1 & up2, up1 & dn2, dn1 & up2, dn1 & dn2])

    # Change in loss for all 4 directions
    d1v = sign1[:, None, None] * s1[None]
    d2v = sign2[:, None, None] * s2[None]
    dL = (
        -2.0 * d1v * g1 + d1v * d1v * h11
        - 2.0 * d2v * g2 + d2v * d2v * h22
        + 2.0 * d1v * d2v * h12
    )
    dL = jnp.where(valid, dL, 0.0)

    best_dL = dL.min(axis=0)
    best_id = dL.argmin(axis=0)
    accept = best_dL < 0
    improve = jnp.where(accept, -best_dL, 0.0).sum(axis=0)

    # Apply the single best pair (a no-op when nothing improves)
    bp = improve.argmax()
    acc = accept[:, bp] & (improve[bp] > 0)
    bid = best_id[:, bp]
    c1, c2 = j1[bp], j2[bp]
    d1 = jnp.where(acc, S[:, c1] * sign1[bid], 0.0)
    d2 = jnp.where(acc, S[:, c2] * sign2[bid], 0.0)
    D = D.at[:, c1].add(d1).at[:, c2].add(d2)
    G = G - jnp.outer(d1, Hd[c1]) - jnp.outer(d2, Hd[c2])
    return D, G, n_flips + acc.sum(dtype=jnp.int32), round_key

  def one_round(st):
    rd, D, _ = st
    G = (W - D) @ Hd
    D, _, n_flips, _ = lax.fori_loop(
        0, n_batches, one_batch,
        (D, G, jnp.int32(0), jax.random.fold_in(key, rd)),
    )
    return rd + 1, D, n_flips == 0

  _, D, _ = lax.while_loop(
      lambda st: (st[0] < n_rounds) & ~st[2],
      one_round,
      (jnp.int32(0), D, jnp.bool_(False)),
  )
  return fake_quant(D, S, Z, qmin, qmax)


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def quantize_weight(
    W: jax.Array,
    H: jax.Array,
    how: qarray.HowToQuantize,
    *,
    rho: float = 0.1,
    rho_update: float = 1.1,
    max_iter: int = 300,
    update_iter: int = 3,
    switch_iter: int = 30,
    percdamp: float = 0.01,
    mse: bool = True,
    stagnation_window: int = 4,
    stagnation_tol: float = 1e-3,
    refresh_on_stagnation: bool = True,
    refresh_accept_rel: float = 1e-3,
    seed: int = 0,
    eigh_dtype: str = 'auto',
    float32_percdamp: float = FLOAT32_PERCDAMP,
    float32_eig_floor: float = FLOAT32_EIG_FLOOR,
    pairswap_percdamp: float = PAIRSWAP_PERCDAMP,
    preset: str = 'reference',
    rho_update_every: int | None = None,
    pairswap: str | None = None,
    refresh_accept: str | None = None,
    damping_base: str | None = None,
    ill_conditioned_schedule: bool | None = None,
) -> tuple[qarray.QArray, jax.Array]:
  """Quantizes a weight matrix with ADMM-Q.

  Minimizes ||W @ X - W_q @ X||^2 given H = X @ X.T, like
  ``gptq_core.quantize_weight``.

  Args:
    W: weight matrix in W @ X with shape (rows, columns), where columns is the
      input/contraction dimension and rows is the output dimension.
    H: Hessian with shape (columns, columns), usually X @ X.T.
    how: how to quantize W. Must satisfy ``is_supported``.
    rho: initial ADMM penalty (paper, Appendix D: 0.1). Overridden to 0.05 or
      0.01 on ill-conditioned layers when ``ill_conditioned_schedule``.
    rho_update: factor rho grows by every ``rho_update_every`` iterations
      (paper, Appendix D: 1.1). Overridden to 1.05 on ill-conditioned layers
      when ``ill_conditioned_schedule``.
    max_iter: maximum ADMM iterations (paper, Appendix D: 300).
    update_iter: iterations between error checks (stagnation detection for
      the grid refresh, and the stopping rule). 3 is an empirical default
      from the reference implementation. It no longer sets how often rho
      grows; see ``rho_update_every``.
    switch_iter: earliest iteration at which early stopping may trigger
      (empirical default from the reference implementation).
    percdamp: damping added to the diagonal of H before ADMM, as a fraction
      of its mean diagonal (or of its trace; see ``damping_base``). 0.01 is
      GPTQ's value and the reference code's (solvers.py:434). More damping
      solves a different problem than the true H, and it costs accuracy: on
      synthetic layers with 512 to 11008 columns, 0.02 raised the loss by 8%
      to 168% and 0.05 by up to 5x (T2 measurements, float32 path).
    mse: run the clip-ratio search for the initial scales (and, with
      ``refresh_accept='appendix_b'``, for the refreshed ones).
    stagnation_window: number of checks used to detect stalled progress.
    stagnation_tol: relative improvement below which progress has stalled.
    refresh_on_stagnation: re-fit the scales when progress stalls (paper,
      Section 3.3 and Appendix B).
    refresh_accept_rel: relative error drop needed to keep re-fitted scales
      with ``refresh_accept='reference'``. This and the two stagnation
      settings are empirical defaults from the reference implementation.
    seed: random seed for PairSwap.
    eigh_dtype: precision of the eigendecomposition of H and of the ADMM
      solve that uses it: 'float64', 'float32', or 'auto' (float64 unless the
      backend has no float64, such as TPU). See ``resolve_eigh_dtype``.
    float32_percdamp: on the float32 path, percdamp is raised to at least
      this value. The default (0.01) equals the default percdamp, so it adds
      no extra damping; raising it costs accuracy (see ``percdamp``).
    float32_eig_floor: on the float32 path, eigenvalues are clamped from below
      at this fraction of the largest eigenvalue (default 1e-6, about 10x
      float32's rounding level for eigh). A floor of 1e-4 made the loss up to
      60x worse on layers where one eigenvalue dominates (T2 measurements);
      see FLOAT32_EIG_FLOOR.
    pairswap_percdamp: damping of the raw H inside PairSwap, as a fraction
      of its mean diagonal (default 1e-4, reference code solvers.py:675).
    preset: 'reference' (default) or 'paper'. Sets the five options below;
      each one given explicitly (not None) overrides the preset. 'reference'
      reproduces the PyTorch reference code (solvers.py), and this function
      before these options existed, bit for bit. 'paper' switches the four
      settings where the paper's text differs from that code: rho_update_every
      1, pairswap 'always', refresh_accept 'appendix_b', damping_base
      'trace'.
    rho_update_every: grow rho every this many iterations. Paper: 1
      ("rho_t = rho_0 gamma^t", Section 3.6). Reference code: 3, at each
      error check (solvers.py:537).
    pairswap: when to run the final PairSwap pass (paper, Section 3.5).
      'always' (paper, Algorithm 1, line 13), 'ill_conditioned' (reference
      code: only when the condition number of the normalized, damped H is
      above 5e4; solvers.py:450, 550), or 'never'.
    refresh_accept: how a grid refresh is fitted and accepted.
      'appendix_b' (paper, Appendix B): re-fit to the projection target
      B + V / rho with the initial fitting routine; keep the new grid if the
      re-projected D is no farther from that target (Eq. 13); retry on later
      stalls until one refresh is accepted. 'reference' (solvers.py:340-390):
      re-fit to the iterate B with a plain-MSE search against the original
      weights; keep it only if the true Hessian-weighted error drops by
      ``refresh_accept_rel``; try once. Both use the stagnation trigger above,
      since the paper does not say when to refresh.
    damping_base: what ``percdamp`` multiplies. 'mean_diag' (GPTQ and the
      reference code; solvers.py:434) or 'trace' (the literal formula in
      Appendix D, "H' = H + 0.01 Tr(X^T X) I, following Frantar et al.").
      Tr(X^T X) is C times the mean diagonal, so 'trace' damps C times harder
      (110x at C = 11008) than the GPTQ damping the same sentence cites, and
      pulls the solve toward round-to-nearest on wide layers. It is most
      likely a slip in the paper's wording; it is offered to check that.
    ill_conditioned_schedule: on layers whose condition number is above 5e4,
      start rho at 0.05 (0.01 above 3e5) and grow it by 1.05 instead of
      ``rho``/``rho_update``. Reference code (solvers.py:449-456); not in the
      paper. Default True in both presets.

  Returns:
    A tuple of (W_q, loss): W_q is the quantized weight matrix as a QArray,
    and loss is the Hessian-weighted error sum((W_q - W) H (W_q - W)^T).
  """
  rows, columns = W.shape
  assert H.shape == (columns, columns)
  if not is_supported(how):
    raise ValueError(f'ADMM-Q does not support {how}.')
  opts = resolve_options(
      preset,
      rho_update_every=rho_update_every,
      pairswap=pairswap,
      refresh_accept=refresh_accept,
      damping_base=damping_base,
      ill_conditioned_schedule=ill_conditioned_schedule,
  )
  qmin, qmax = _int_bounds(how.qtype)
  out_dtype = W.dtype
  W = W.astype(F32)
  H = H.astype(F32)

  # float64 is needed only for the eigendecomposition (the eigenbasis solve
  # then uses L and Q), and float32 matmuls must run at full precision (on
  # NVIDIA GPUs JAX otherwise allows TF32, which costs ADMM-Q accuracy). Scope
  # both here rather than changing them globally. Without float64 (e.g. on
  # TPU), the eigendecomposition runs in float32 with the default damping
  # plus an eigenvalue floor of 1e-6 times the largest eigenvalue; see
  # FLOAT32_EIG_FLOOR.
  hi = resolve_eigh_dtype(eigh_dtype, W)
  eig_floor = 0.0
  if hi == F32:
    percdamp = max(percdamp, float32_percdamp)
    eig_floor = float32_eig_floor
  with jax.enable_x64(hi == F64), jax.default_matmul_precision('highest'):
    XtX, X_norm, YtX, L, Q = _prepare(
        W, H, jnp.asarray(percdamp, F32), eigh_dtype=hi, eig_floor=eig_floor,
        damping_base=opts['damping_base'],
    )
    cond_num = float(L[-1]) / max(float(L[0]), 1e-12)
    # Thresholds and ill-conditioned settings are empirical defaults from the
    # reference implementation (solvers.py:449-456); they are not in the
    # paper. See the module docstring.
    ill_conditioned = cond_num > ILL_CONDITIONED
    if ill_conditioned and opts['ill_conditioned_schedule']:
      rho = 0.01 if cond_num > VERY_ILL_CONDITIONED else 0.05
      rho_update = 1.05
    run_pairswap = opts['pairswap'] == 'always' or (
        opts['pairswap'] == 'ill_conditioned' and ill_conditioned
    )

    scale, zp = find_scale_zero(W, W, how, mse=mse)
    asym = zp is not None
    W_q, scale, zp_f, info = _admm_loop(
        W, H, XtX, X_norm, YtX, L, Q,
        scale, _zero_like_scale(zp, scale),
        jnp.asarray(rho, hi), jnp.asarray(rho_update, hi),
        jnp.asarray(stagnation_tol, hi), jnp.asarray(refresh_accept_rel, hi),
        static_how=_StaticHow(how), asym=asym, max_iter=max_iter,
        update_iter=update_iter, switch_iter=switch_iter,
        stagnation_window=stagnation_window,
        refresh_on_stagnation=refresh_on_stagnation,
        rho_update_every=opts['rho_update_every'],
        refresh_accept=opts['refresh_accept'], mse=mse,
    )

    if run_pairswap:
      batch = min(64, columns // 2)
      if batch > 0:
        W_q = _pairswap(
            W, H, _expand(scale, W.shape), _expand(zp_f, W.shape), W_q,
            jax.random.key(seed),
            qmin=qmin, qmax=qmax, n_rounds=5,
            n_batches=max(1, columns // batch), batch=batch,
            percdamp=pairswap_percdamp,
        )

    loss = _recon(W_q, W, H)
    zp = zp_f.astype(zp.dtype) if asym else None

  # W_q is on the grid, so re-quantizing it recovers exactly its codes.
  qw = qarray.quantize_with_scale_zero_point(W_q, how.qtype, scale, zp)
  qw = qw.astype(out_dtype)
  logging.info(
      'ADMM-Q %dx%d (%s): cond=%.2e, iterations=%d, converged=%s,'
      ' refresh tries=%d accepted=%s, final rho=%.3g, pairswap=%s, loss=%.4e',
      rows, columns, opts, cond_num, int(info['iterations']),
      bool(info['converged']), int(info['refresh_tries']),
      bool(info['refresh_accepted']), float(info['final_rho']), run_pairswap,
      float(loss),
  )
  return qw, loss

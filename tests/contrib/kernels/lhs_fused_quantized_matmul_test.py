import functools
from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
import numpy as np
from qwix.contrib.kernels import lhs_fused_quantized_matmul as lfqmm


class LHSFusedQuantizedMatmulTest(parameterized.TestCase):

  @staticmethod
  def jax_answer(x: jax.Array, y: jax.Array, sy: jax.Array, *, sm: int):
    m, k = x.shape
    _, n = y.shape
    sk, sn = sy.shape
    x = x.reshape(sm, m // sm, sk, k // sk)
    y = y.reshape(sk, k // sk, sn, n // sn)

    # Quantize the LHS
    fn_axes = 0 if sm == m else None
    fn = functools.partial(lfqmm.quantize_a_tile, axis=fn_axes)
    vqfn = jax.vmap(fn, in_axes=0, out_axes=(0, 0))
    vvqfn = jax.vmap(vqfn, in_axes=2, out_axes=(2, 2))
    xq, sx = vvqfn(x)
    sx = sx.reshape(sm, sk)

    # int matmul
    xy = jnp.einsum("abcd,cdef->abcef", xq, y, preferred_element_type=jnp.int32)

    # multiply scales with the matmul result.
    xys = jnp.einsum(
        "abcef,ac,ce->abef", xy, sx, sy, preferred_element_type=jnp.float32
    )
    return xys.reshape(m, n)

  @staticmethod
  def generate_quantized_arrays(
      data_shape, scale_shape, dtype, *, key: jax.Array
  ) -> tuple[jax.Array, jax.Array]:
    k1, k2 = jax.random.split(key)
    x = jax.random.randint(
        k1, data_shape, minval=-120, maxval=120, dtype=jnp.int8
    )
    sx = jax.random.normal(k2, scale_shape, dtype=dtype)
    return x, sx

  # TODO(chapmanjames): Add bfloat16 tests when implemented.
  @parameterized.parameters(
      (1024, 1024, 1024, 8, 8, 8, 256, 512, 1024, jnp.float32),
      (128, 128, 128, 1, 1, 1, 128, 128, 128, jnp.float32),
      (256, 256, 256, 1, 1, 1, 256, 256, 256, jnp.float32),
      (512, 512, 256, 2, 2, 1, 128, 256, 128, jnp.float32),
      (256, 512, 128, 4, 1, 1, 128, 256, 128, jnp.float32),
  )
  def test_kernel_dot_general(self, m, k, n, sm, sk, sn, bm, bk, bn, dtype):
    key1, key2 = jax.random.split(jax.random.key(0))
    lhs = jax.random.normal(key1, (m, k), dtype=dtype)
    rhs = LHSFusedQuantizedMatmulTest.generate_quantized_arrays(
        (k, n), (sk, sn), dtype, key=key2
    )

    kernel_answer = lfqmm.lhs_fused_quantized_matmul(
        lhs,
        rhs[0],
        rhs[1],
        bm=bm,
        bk=bk,
        bn=bn,
        sm=sm,
    )

    qwix_answer = LHSFusedQuantizedMatmulTest.jax_answer(
        lhs, rhs[0], rhs[1], sm=sm
    )
    np.testing.assert_allclose(kernel_answer, qwix_answer, rtol=1e-2, atol=1e-2)

  @parameterized.named_parameters(
      dict(
          testcase_name="across_m_blocks",
          seed=28,
          m=256,
          k=256,
          n=128,
          sm=1,
          sk=2,
          skew_axis=0,
          split_idx=128,
      ),
      dict(
          testcase_name="across_k_blocks",
          seed=29,
          m=256,
          k=512,
          n=128,
          sm=4,
          sk=1,
          skew_axis=1,
          split_idx=256,
      ),
  )
  def test_global_lhs_scale_across_blocks(
      self,
      seed: int,
      m: int,
      k: int,
      n: int,
      sm: int,
      sk: int,
      skew_axis: int,
      split_idx: int,
  ):
    key1, key2, key3 = jax.random.split(jax.random.key(seed), 3)
    lhs = jax.random.normal(key1, (m, k), dtype=jnp.float32)
    if skew_axis == 0:
      lhs = lhs.at[:split_idx].multiply(10.0).at[split_idx:].multiply(0.01)
    else:
      lhs = (
          lhs.at[:, :split_idx].multiply(10.0).at[:, split_idx:].multiply(0.01)
      )
    rhs = jax.random.randint(key2, (k, n), -127, 128, dtype=jnp.int8)
    rhs_scale = jax.random.uniform(
        key3, (sk, 1), dtype=jnp.float32, minval=0.001, maxval=0.01
    )
    kernel_answer = lfqmm.lhs_fused_quantized_matmul(
        lhs, rhs, rhs_scale, bm=128, bk=256, bn=128, sm=sm
    )
    qwix_answer = LHSFusedQuantizedMatmulTest.jax_answer(
        lhs, rhs, rhs_scale, sm=sm
    )
    np.testing.assert_allclose(kernel_answer, qwix_answer, rtol=1e-2, atol=1e-2)


if __name__ == "__main__":
  absltest.main()

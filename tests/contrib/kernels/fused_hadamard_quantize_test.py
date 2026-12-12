from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
import numpy as np
from qwix.contrib import hadamard_rot
from qwix.contrib.kernels import fused_hadamard_quantize as fhq


def _hadamard_quantize_reference(
    lhs: jax.Array, *, sm: int, sn: int, hadamard_power: int
) -> tuple[jax.Array, jax.Array]:
  m, n = lhs.shape
  had_mat = hadamard_rot._create_hadamard_matrix(  # pylint: disable=protected-access
      hadamard_power,
      None,
      row_sign_flip=False,
      col_sign_flip=False,
      dtype=jnp.int8,
  )[
      0
  ]
  lhs_jax = jnp.matmul(lhs.reshape(sm, m // sm, sn, n // sn), had_mat)
  vqfn = jax.vmap(fhq.quantize_a_tile, in_axes=0, out_axes=(0, 0))
  vvqfn = jax.vmap(vqfn, in_axes=2, out_axes=(2, 2))
  xq, sx = vvqfn(lhs_jax)
  return xq.reshape(m, n), sx.reshape(sm, sn)


class LHSFusedHadamardQuantizeTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    if jax.devices()[0].platform != "tpu":
      self.skipTest(
          "Fused Hadamard quantize is a TPU-only Pallas kernel; it requires "
          "TensorCore mesh setup (pltpu.TensorCoreMesh needs device.num_cores),"
          "which is unavailable on CPU/GPU."
      )

  @parameterized.named_parameters(
      dict(
          testcase_name="single_block",
          m=1024,
          n=1024,
          sm=8,
          sn=8,
          bm=1024,
          bn=1024,
          hadamard_power=7,
      ),
      dict(
          testcase_name="square_multiblock",
          m=1024,
          n=1024,
          sm=8,
          sn=8,
          bm=512,
          bn=512,
          hadamard_power=7,
      ),
      dict(
          testcase_name="asymmetric_scales_multiblock",
          m=1024,
          n=1024,
          sm=4,
          sn=8,
          bm=512,
          bn=512,
          hadamard_power=7,
      ),
      dict(
          testcase_name="medium_multiblock",
          m=512,
          n=512,
          sm=4,
          sn=4,
          bm=256,
          bn=256,
          hadamard_power=7,
      ),
      dict(
          testcase_name="boundary_one_scale_per_block",
          m=256,
          n=256,
          sm=2,
          sn=2,
          bm=128,
          bn=128,
          hadamard_power=7,
          dtype="int8",
      ),
      dict(
          testcase_name="rectangular_power8_multiblock",
          m=512,
          n=1024,
          sm=2,
          sn=4,
          bm=256,
          bn=512,
          hadamard_power=8,
          dtype=np.dtype("int8"),
      ),
      dict(
          testcase_name="odd_grid_m_multiblock",
          m=384,
          n=512,
          sm=6,
          sn=4,
          bm=128,
          bn=256,
          hadamard_power=7,
      ),
      dict(
          testcase_name="skewed_scales_multiblock",
          m=512,
          n=512,
          sm=4,
          sn=4,
          bm=256,
          bn=256,
          hadamard_power=7,
          seed=17,
          quadrant_scales=(10.0, 0.1, 3.0, 0.03),
      ),
  )
  def test_kernel_dot_general(
      self,
      m,
      n,
      sm,
      sn,
      bm,
      bn,
      hadamard_power,
      dtype=jnp.int8,
      seed=0,
      quadrant_scales=None,
  ):
    key = jax.random.PRNGKey(seed)
    lhs = jax.random.normal(key, (m, n), dtype=jnp.float32)
    if quadrant_scales is not None:
      s00, s01, s10, s11 = quadrant_scales
      lhs = lhs.at[:bm, :bn].multiply(s00)
      lhs = lhs.at[:bm, bn:].multiply(s01)
      lhs = lhs.at[bm:, :bn].multiply(s10)
      lhs = lhs.at[bm:, bn:].multiply(s11)

    kernel_answer_xq, kernel_answer_sx = fhq.fused_hadamard_quantize(
        lhs,
        bm=bm,
        bn=bn,
        sm=sm,
        sn=sn,
        dtype=dtype,
        hadamard_power=hadamard_power,
    )
    xq, sx = _hadamard_quantize_reference(
        lhs, sm=sm, sn=sn, hadamard_power=hadamard_power
    )

    np.testing.assert_allclose(kernel_answer_xq, xq, rtol=1e-3, atol=1e-3)
    np.testing.assert_allclose(kernel_answer_sx, sx, rtol=1e-3, atol=1e-3)


class FusedHadamardQuantizeValidationTest(parameterized.TestCase):

  @parameterized.named_parameters(
      dict(
          testcase_name="sm_smaller_than_grid_m_oob",
          shape=(256, 256),
          bm=128,
          bn=256,
          sm=1,
          sn=2,
          hadamard_power=7,
          dtype=jnp.int8,
          error_regex="divisible by grid",
      ),
      dict(
          testcase_name="sm_not_divisible_by_grid_m",
          shape=(384, 256),
          bm=128,
          bn=256,
          sm=4,
          sn=2,
          hadamard_power=7,
          dtype=jnp.int8,
          error_regex="divisible by grid",
      ),
      dict(
          testcase_name="sn_smaller_than_grid_n_oob",
          shape=(256, 512),
          bm=256,
          bn=256,
          sm=2,
          sn=1,
          hadamard_power=9,
          dtype=jnp.int8,
          error_regex="divisible by grid",
      ),
      dict(
          testcase_name="sn_not_divisible_by_grid_n",
          shape=(256, 384),
          bm=256,
          bn=192,
          sm=2,
          sn=3,
          hadamard_power=7,
          dtype=jnp.int8,
          error_regex="divisible by grid",
      ),
      dict(
          testcase_name="m_not_divisible_by_bm",
          shape=(300, 256),
          bm=128,
          bn=256,
          sm=2,
          sn=2,
          hadamard_power=7,
          dtype=jnp.int8,
          error_regex="divisible by block",
      ),
      dict(
          testcase_name="n_not_divisible_by_bn",
          shape=(256, 300),
          bm=128,
          bn=256,
          sm=2,
          sn=2,
          hadamard_power=7,
          dtype=jnp.int8,
          error_regex="divisible by block",
      ),
      dict(
          testcase_name="m_not_divisible_by_sm",
          shape=(256, 256),
          bm=128,
          bn=256,
          sm=3,
          sn=2,
          hadamard_power=7,
          dtype=jnp.int8,
          error_regex="divisible by grid",
      ),
      dict(
          testcase_name="n_not_divisible_by_sn",
          shape=(256, 256),
          bm=128,
          bn=256,
          sm=2,
          sn=3,
          hadamard_power=7,
          dtype=jnp.int8,
          error_regex="Blockspec dimensions",
      ),
      dict(
          testcase_name="non_positive_block_dim",
          shape=(256, 256),
          bm=0,
          bn=256,
          sm=2,
          sn=2,
          hadamard_power=7,
          dtype=jnp.int8,
          error_regex="must be positive",
      ),
      dict(
          testcase_name="non_positive_scale_dim",
          shape=(256, 256),
          bm=128,
          bn=256,
          sm=2,
          sn=-2,
          hadamard_power=7,
          dtype=jnp.int8,
          error_regex="must be positive",
      ),
      dict(
          testcase_name="empty_input",
          shape=(0, 256),
          bm=128,
          bn=256,
          sm=1,
          sn=2,
          hadamard_power=7,
          dtype=jnp.int8,
          error_regex="must be positive",
      ),
      dict(
          testcase_name="non_2d_input",
          shape=(2, 128, 256),
          bm=128,
          bn=256,
          sm=1,
          sn=2,
          hadamard_power=7,
          dtype=jnp.int8,
          error_regex="must be 2D",
      ),
      dict(
          testcase_name="negative_hadamard_power",
          shape=(256, 256),
          bm=128,
          bn=256,
          sm=2,
          sn=2,
          hadamard_power=-1,
          dtype=jnp.int8,
          error_regex="non-negative",
      ),
      dict(
          testcase_name="mismatched_hadamard_power",
          shape=(256, 256),
          bm=128,
          bn=256,
          sm=2,
          sn=2,
          hadamard_power=6,
          dtype=jnp.int8,
          error_regex="Hadamard matrix size",
      ),
      dict(
          testcase_name="unsupported_dtype",
          shape=(256, 256),
          bm=128,
          bn=256,
          sm=2,
          sn=2,
          hadamard_power=7,
          dtype=jnp.float16,
          error_regex="Only int8",
      ),
  )
  def test_invalid_configuration_raises(
      self, shape, bm, bn, sm, sn, hadamard_power, dtype, error_regex
  ):
    x = jnp.zeros(shape, dtype=jnp.float32)
    with self.assertRaisesRegex(ValueError, error_regex):
      fhq.fused_hadamard_quantize(
          x,
          bm=bm,
          bn=bn,
          sm=sm,
          sn=sn,
          dtype=dtype,
          hadamard_power=hadamard_power,
      )

  @parameterized.named_parameters(
      dict(
          testcase_name="sm_not_divisible_by_grid",
          x_shape=(256, 256),
          had_shape=(128, 128),
          xq_shape=(256, 256),
          xq_dtype=jnp.int8,
          s_shape=(1, 2, 1, 1),
          bm=128,
          bn=256,
          sm_global=1,
          sn_global=2,
          error_regex="divisible by grid",
      ),
      dict(
          testcase_name="xq_hbm_shape_mismatch",
          x_shape=(256, 256),
          had_shape=(128, 128),
          xq_shape=(128, 256),
          xq_dtype=jnp.int8,
          s_shape=(2, 2, 1, 1),
          bm=128,
          bn=256,
          sm_global=2,
          sn_global=2,
          error_regex="xq_hbm shape",
      ),
      dict(
          testcase_name="xq_hbm_dtype_mismatch",
          x_shape=(256, 256),
          had_shape=(128, 128),
          xq_shape=(256, 256),
          xq_dtype=jnp.float32,
          s_shape=(2, 2, 1, 1),
          bm=128,
          bn=256,
          sm_global=2,
          sn_global=2,
          error_regex="Only int8",
      ),
      dict(
          testcase_name="s_hbm_shape_mismatch",
          x_shape=(256, 256),
          had_shape=(128, 128),
          xq_shape=(256, 256),
          xq_dtype=jnp.int8,
          s_shape=(1, 2, 1, 1),
          bm=128,
          bn=256,
          sm_global=2,
          sn_global=2,
          error_regex="s_hbm shape",
      ),
      dict(
          testcase_name="had_mat_hbm_shape_mismatch",
          x_shape=(256, 256),
          had_shape=(64, 64),
          xq_shape=(256, 256),
          xq_dtype=jnp.int8,
          s_shape=(2, 2, 1, 1),
          bm=128,
          bn=256,
          sm_global=2,
          sn_global=2,
          error_regex="had_mat_hbm shape",
      ),
  )
  def test_kernel_direct_invalid_inputs_raises(
      self,
      x_shape,
      had_shape,
      xq_shape,
      xq_dtype,
      s_shape,
      bm,
      bn,
      sm_global,
      sn_global,
      error_regex,
  ):
    x_ref = jax.new_ref(jnp.zeros(x_shape, dtype=jnp.float32))
    had_ref = jax.new_ref(jnp.zeros(had_shape, dtype=jnp.int8))
    xq_ref = jax.new_ref(jnp.zeros(xq_shape, dtype=xq_dtype))
    s_ref = jax.new_ref(jnp.zeros(s_shape, dtype=jnp.float32))
    with self.assertRaisesRegex(ValueError, error_regex):
      fhq.fused_hadamard_quantize_kernel(
          x_ref,
          had_ref,
          xq_ref,
          s_ref,
          bm=bm,
          bn=bn,
          sm_global=sm_global,
          sn_global=sn_global,
      )


if __name__ == "__main__":
  absltest.main()

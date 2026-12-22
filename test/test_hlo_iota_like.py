"""Optimizing an imported module must not change its integer values."""

from absl.testing import absltest
import jax
import jax.numpy as jnp
import numpy as np

from enzyme_ad.jax import hlo_call

jax.config.update("jax_enable_x64", True)

# x[cummax([1, 2, 3])], one-based and bounds-checked, with an error status. Its
# running maximum starts from INT64_MIN.
CUMMAX = """
module {
  func.func @main(%arg0: tensor<3xf64>) -> (tensor<3xf64>, tensor<i64>) {
    %4 = stablehlo.constant dense<0> : tensor<i64>
    %5 = stablehlo.iota dim = 0 : tensor<3xi64>
    %6 = stablehlo.constant dense<1> : tensor<i64>
    %7 = stablehlo.broadcast_in_dim %6, dims = [] : (tensor<i64>) -> tensor<3xi64>
    %8 = stablehlo.add %5, %7 : tensor<3xi64>
    %10 = stablehlo.constant dense<-9223372036854775808> : tensor<i64>
    %11 = stablehlo.constant dense<-9223372036854775808> : tensor<3xi64>
    %15:3 = stablehlo.while(%12 = %4, %13 = %10, %14 = %11) : tensor<i64>, tensor<i64>, tensor<3xi64>
    cond {
      %16 = stablehlo.constant dense<3> : tensor<i64>
      %17 = stablehlo.compare LT, %12, %16, SIGNED : (tensor<i64>, tensor<i64>) -> tensor<i1>
      stablehlo.return %17 : tensor<i1>
    } do {
      %18 = stablehlo.dynamic_slice %8, %12, sizes = [1] : (tensor<3xi64>, tensor<i64>) -> tensor<1xi64>
      %19 = stablehlo.reshape %18 : (tensor<1xi64>) -> tensor<i64>
      %20 = stablehlo.maximum %13, %19 : tensor<i64>
      %21 = stablehlo.reshape %20 : (tensor<i64>) -> tensor<1xi64>
      %22 = stablehlo.dynamic_update_slice %14, %21, %12 : (tensor<3xi64>, tensor<1xi64>, tensor<i64>) -> tensor<3xi64>
      %23 = stablehlo.constant dense<1> : tensor<i64>
      %24 = stablehlo.add %12, %23 : tensor<i64>
      stablehlo.return %24, %20, %22 : tensor<i64>, tensor<i64>, tensor<3xi64>
    }
    %25 = stablehlo.compare GE, %15#2, %7, SIGNED : (tensor<3xi64>, tensor<3xi64>) -> tensor<3xi1>
    %26 = stablehlo.constant dense<3> : tensor<i64>
    %27 = stablehlo.broadcast_in_dim %26, dims = [] : (tensor<i64>) -> tensor<3xi64>
    %28 = stablehlo.compare LE, %15#2, %27, SIGNED : (tensor<3xi64>, tensor<3xi64>) -> tensor<3xi1>
    %29 = stablehlo.and %25, %28 : tensor<3xi1>
    %30 = stablehlo.constant dense<true> : tensor<i1>
    %31 = stablehlo.reduce(%29 init: %30) applies stablehlo.and across dimensions = [0] : (tensor<3xi1>, tensor<i1>) -> tensor<i1>
    %32 = stablehlo.select %31, %4, %6 : (tensor<i1>, tensor<i64>, tensor<i64>) -> tensor<i64>
    %33 = stablehlo.select %29, %15#2, %7 : (tensor<3xi1>, tensor<3xi64>, tensor<3xi64>) -> tensor<3xi64>
    %34 = stablehlo.subtract %33, %7 : tensor<3xi64>
    %35 = stablehlo.reshape %34 : (tensor<3xi64>) -> tensor<3x1xi64>
    %36 = "stablehlo.gather"(%arg0, %35) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, indices_are_sorted = false, slice_sizes = array<i64: 1>}> : (tensor<3xf64>, tensor<3x1xi64>) -> tensor<3xf64>
    return %36, %32 : tensor<3xf64>, tensor<i64>
  }
}
"""

SCALE = """module {
  func.func @main(%%x: tensor<%(n)dxf64>) -> tensor<%(n)dxf64> {
    %(body)s
    %%f = stablehlo.convert %%r : (tensor<%(n)dx%(ty)s>) -> tensor<%(n)dxf64>
    %%y = stablehlo.multiply %%x, %%f : tensor<%(n)dxf64>
    return %%y : tensor<%(n)dxf64>
  }
}"""

# The step from INT64_MIN to 2 wraps around.
WRAPPING_STEP = """%c = stablehlo.constant dense<[-9223372036854775808, 2]> : tensor<2xi64>
    %one = stablehlo.constant dense<1> : tensor<2xi64>
    %r = stablehlo.maximum %c, %one : tensor<2xi64>"""

# 126, 127, -128, -127
WRAPPING_SUM = """%i = stablehlo.iota dim = 0 : tensor<4xi8>
    %o = stablehlo.constant dense<126> : tensor<4xi8>
    %c = stablehlo.add %i, %o : tensor<4xi8>
    %init = stablehlo.constant dense<-128> : tensor<i8>
    %m = stablehlo.reduce(%c init: %init) applies stablehlo.maximum across dimensions = [0] : (tensor<4xi8>, tensor<i8>) -> tensor<i8>
    %r = stablehlo.broadcast_in_dim %m, dims = [] : (tensor<i8>) -> tensor<4xi8>"""

# 0, 0, 1, 1
TRUNCATED = """%i = stablehlo.iota dim = 0 : tensor<4xf64>
    %h = stablehlo.constant dense<0.5> : tensor<4xf64>
    %s = stablehlo.multiply %i, %h : tensor<4xf64>
    %c = stablehlo.convert %s : (tensor<4xf64>) -> tensor<4xi64>
    %init = stablehlo.constant dense<-9223372036854775808> : tensor<i64>
    %m = stablehlo.reduce(%c init: %init) applies stablehlo.maximum across dimensions = [0] : (tensor<4xi64>, tensor<i64>) -> tensor<i64>
    %r = stablehlo.broadcast_in_dim %m, dims = [] : (tensor<i64>) -> tensor<4xi64>"""


class IotaLikeTest(absltest.TestCase):
    def check(self, source, factors):
        """The module multiplies its argument, 1, 2, ..., by `factors`."""
        factors = np.array(factors)
        x = jnp.arange(1.0, len(factors) + 1)

        def f(v):
            return hlo_call(v, source=source)[0]

        np.testing.assert_array_equal(jax.jit(f)(x), factors * x)
        value, tangent = jax.jit(lambda v: jax.jvp(f, (v,), (jnp.ones_like(v),)))(x)
        np.testing.assert_array_equal(value, factors * x)
        np.testing.assert_array_equal(tangent, factors)
        value, gradient = jax.jit(jax.value_and_grad(lambda v: f(v).sum()))(x)
        self.assertEqual(value, (factors * x).sum())
        np.testing.assert_array_equal(gradient, factors)

    def test_running_maximum_index(self):
        self.check(CUMMAX, [1.0, 1.0, 1.0])

    def test_wrapping_step(self):
        self.check(SCALE % dict(n=2, ty="i64", body=WRAPPING_STEP), [1.0, 2.0])

    def test_wrapping_sum(self):
        self.check(SCALE % dict(n=4, ty="i8", body=WRAPPING_SUM), [127.0] * 4)

    def test_truncated(self):
        self.check(SCALE % dict(n=4, ty="i64", body=TRUNCATED), [1.0] * 4)


if __name__ == "__main__":
    absltest.main()

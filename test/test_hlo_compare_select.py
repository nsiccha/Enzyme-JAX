"""A floating select must differentiate the arm chosen by its predicate."""

import operator

from absl.testing import absltest
import jax
import jax.numpy as jnp
import numpy as np

from enzyme_ad.jax import hlo_call

jax.config.update("jax_enable_x64", True)


def select(direction, swap):
    arms = "%s, %x" if swap else "%x, %s"
    source = f"""module {{
  func.func public @main(%x: tensor<f64>, %s: tensor<f64>) -> tensor<f64> {{
    %c = stablehlo.compare {direction}, %x, %s, FLOAT : (tensor<f64>, tensor<f64>) -> tensor<i1>
    %z = stablehlo.select %c, {arms} : tensor<i1>, tensor<f64>
    return %z : tensor<f64>
  }}
}}"""
    return jax.jit(lambda x, s: hlo_call(x, s, source=source)[0])


class CompareSelectTest(absltest.TestCase):
    def test_selected_operand(self):
        for cmp in (operator.lt, operator.le, operator.gt, operator.ge):
            for swap in (False, True):
                f = select(cmp.__name__.upper(), swap)
                for x, s in (
                    (1.0, 1.0),
                    (0.0, -0.0),
                    (-0.0, 0.0),
                    (np.nan, 1.0),
                    (1.0, np.nan),
                    (1.0, 2.0),
                    (2.0, 1.0),
                ):
                    with self.subTest(op=cmp.__name__, swap=swap, x=x, s=s):
                        take_x = cmp(x, s) != swap
                        expected = x if take_x else s
                        args = (jnp.array(x), jnp.array(s))
                        value, tangent = jax.jvp(f, args, (1.0, 2.0))
                        np.testing.assert_equal(float(value), expected)
                        self.assertEqual(float(tangent), 1.0 if take_x else 2.0)
                        grad = jax.grad(f, (0, 1))(*args)
                        np.testing.assert_array_equal(
                            grad, (1.0, 0.0) if take_x else (0.0, 1.0)
                        )

    def test_smooth_join(self):
        f = select("LT", swap=True)

        def joined(x):
            return jax.lax.select(x < 1.0, x - 1.0, jnp.log(f(x, jnp.array(1.0))))

        for x in (0.5, 1.0, 2.0):
            expected = (x - 1.0, 1.0) if x < 1.0 else (np.log(x), 1.0 / x)
            np.testing.assert_allclose(jax.jvp(joined, (x,), (1.0,)), expected)
            np.testing.assert_allclose(jax.value_and_grad(joined)(x), expected)


if __name__ == "__main__":
    absltest.main()

"""Trace wrapper call shapes without compiling an Enzyme kernel."""

from types import SimpleNamespace
import unittest
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np

from enzyme_ad.jax import primitives


class CallShapesTest(unittest.TestCase):
    def trace_wrapper(self, func, args, kwargs, *, kept=None, inner_jit=False):
        observations = []

        def lower(fn, vals, parameters=None, kwargs=None):
            # Use real JAX tracing, but replace executable compilation. These
            # tests concern Python call preparation and operand selection only.
            traced = fn.trace(*vals, **kwargs)
            observations.append((vals, kwargs, traced.out_info))
            count = len(jax.tree_util.tree_leaves((vals, kwargs)))
            executable = SimpleNamespace(
                _kept_var_idx=set(range(count)) if kept is None else kept
            )
            return SimpleNamespace(
                compile=lambda: SimpleNamespace(_executable=executable)
            )

        def ffi(*flat_args, source, **options):
            in_tree, _, _, original, _ = source
            positional, keywords = jax.tree_util.tree_unflatten(in_tree, flat_args)
            return jax.tree_util.tree_leaves(original(*positional, **keywords))

        wrapped = primitives.enzyme_jax_ir(inner_jit=inner_jit)(func)
        with mock.patch.object(primitives, "lower", side_effect=lower):
            with mock.patch.object(primitives, "ffi_call", side_effect=ffi) as call:
                # The wrapper runs under an enclosing JAX transform, as required
                # when inner_jit=False. With that setting scalars stay Python
                # values while the first argument becomes a tracer.
                traced = jax.jit(lambda x: wrapped(x, *args, **kwargs)).trace(
                    jax.ShapeDtypeStruct((2,), jnp.float32)
                )
        return observations, call, traced.out_info

    def test_literal_scalars_in_nested_keywords(self):
        def func(x, *, config):
            return {"result": x + config["offsets"][0]}

        for scalar in (False, 2, 2.5, 2 + 1j, np.float32(2.5)):
            with self.subTest(scalar=scalar):
                expected = jax.eval_shape(lambda: scalar)
                observations, call, output = self.trace_wrapper(
                    func, (), {"config": {"offsets": [scalar]}}
                )
                dummy = observations[0][1]["config"]["offsets"][0]
                actual = jax.eval_shape(lambda: dummy)
                self.assertEqual(actual, expected)
                self.assertEqual(output["result"].shape, (2,))
                self.assertEqual(call.call_args.args[1], scalar)

    def test_unused_literal_scalar_is_zeroed(self):
        def func(x, unused):
            return (x, {"same": x})

        _, call, output = self.trace_wrapper(func, (3.5,), {}, kept={0})
        dummy = call.call_args.args[1]
        self.assertIsInstance(dummy, jax.core.Tracer)
        self.assertEqual(
            jax.eval_shape(lambda: dummy), jax.eval_shape(lambda: 3.5)
        )
        self.assertEqual(output[0].shape, (2,))
        self.assertEqual(output[1]["same"].shape, (2,))

    def test_array_and_float0_controls(self):
        for scalar in (np.float32(2.5), np.zeros((), dtype=jax.float0)):
            with self.subTest(dtype=scalar.dtype):
                _, call, _ = self.trace_wrapper(lambda x, unused: x, (scalar,), {})
                self.assertIs(call.call_args.args[1], scalar)

    def test_default_inner_jit_still_traces(self):
        _, _, output = self.trace_wrapper(
            lambda x, *, offset: x + offset, (), {"offset": 2.5}, inner_jit=True
        )
        self.assertEqual(output.shape, (2,))

    def test_current_lower_preserves_keyword_tree(self):
        fn = jax.jit(lambda x, *, config: x + config["offsets"][0])
        value = jax.ShapeDtypeStruct((2,), jnp.float32)
        lowered = primitives.lower(
            fn, (value,), kwargs={"config": {"offsets": [value]}}
        )
        self.assertEqual(lowered.out_info.shape, (2,))
        self.assertEqual(lowered.in_tree.num_leaves, 2)


if __name__ == "__main__":
    unittest.main()

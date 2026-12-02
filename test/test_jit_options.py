"""Enzyme debug options must not escape to JAX or mutate caller state."""

from types import SimpleNamespace
import unittest
from unittest import mock

from enzyme_ad.jax import primitives


class ReachedJit(Exception):
    pass


class JitOptionsTest(unittest.TestCase):
    def test_native_ad_paths_filter_serialized_debug_options(self):
        function = object()
        context = SimpleNamespace(avals_in=(), avals_out=())
        entry_points = (
            (primitives._enzyme_aug_abstract_eval, (), {"out_shapes": ()}),
            (primitives._enzyme_fwd_lowering, (context,), {"out_shapes": ()}),
            (primitives._enzyme_aug_lowering, (context,), {"out_shapes": ()}),
            (primitives._enzyme_rev_lowering, (context,), {"in_shapes": ()}),
        )
        for entry_point, args, shapes in entry_points:
            for serialized in (False, True):
                for debug in (False, True):
                    with self.subTest(
                        entry=entry_point.__name__, serialized=serialized, debug=debug
                    ):
                        options = {"print_mlir": debug, "keep_unused": True}
                        original = dict(options)
                        supplied = tuple(options.items()) if serialized else options
                        jax = SimpleNamespace(
                            jit=mock.Mock(side_effect=ReachedJit),
                            tree_util=SimpleNamespace(
                                tree_unflatten=mock.Mock(return_value=((), {}))
                            ),
                        )
                        with mock.patch.object(primitives, "jax", jax):
                            with self.assertRaises(ReachedJit):
                                entry_point(
                                    *args,
                                    source=(None, (), (), function, supplied),
                                    fn="main",
                                    argv=(),
                                    lang=primitives.LANG_MHLO,
                                    pipeline_options=None,
                                    **shapes,
                                )
                        jax.jit.assert_called_once_with(function, keep_unused=True)
                        self.assertEqual(options, original)

    def test_options_without_debug_still_reach_jax(self):
        function = object()
        options = (("keep_unused", True),)
        jax = SimpleNamespace(
            jit=mock.Mock(side_effect=ReachedJit),
            tree_util=SimpleNamespace(
                tree_unflatten=mock.Mock(return_value=((), {}))
            ),
        )
        with mock.patch.object(primitives, "jax", jax):
            with self.assertRaises(ReachedJit):
                primitives._enzyme_aug_abstract_eval(
                    source=(None, (), (), function, options),
                    fn="main",
                    argv=(),
                    out_shapes=(),
                    lang=primitives.LANG_MHLO,
                    pipeline_options=None,
                )
        jax.jit.assert_called_once_with(function, keep_unused=True)
        self.assertEqual(options, (("keep_unused", True),))

    def test_decorator_preserves_caller_options(self):
        options = {"print_mlir": True, "keep_unused": True, "inline": False}
        original = dict(options)
        jax = SimpleNamespace(jit=mock.Mock())
        with mock.patch.object(primitives, "jax", jax):
            primitives.enzyme_jax_ir(jit_options=options)(lambda: None)
        self.assertEqual(jax.jit.call_count, 1)
        self.assertEqual(
            jax.jit.call_args.kwargs, {"keep_unused": True, "inline": True}
        )
        self.assertEqual(options, original)


if __name__ == "__main__":
    unittest.main()

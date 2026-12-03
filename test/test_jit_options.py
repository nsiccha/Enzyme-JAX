"""Enzyme debug options must not escape to JAX or mutate caller state."""

from types import SimpleNamespace
import unittest
from unittest import mock

from enzyme_ad.jax import primitives


class ReachedJit(Exception):
    pass


class ReachedNative(Exception):
    pass


class JitOptionsTest(unittest.TestCase):
    def test_native_ad_tracing_preserves_inputs_and_retained_shapes(self):
        function = object()
        tree = object()
        options = {"print_mlir": True, "keep_unused": False}
        source = (tree, (), (), function, tuple(options.items()))
        pipeline = SimpleNamespace(xla_runtime=lambda: False, pass_pipeline=lambda: "")
        primals = ("a0", "a1")
        cases = (
            ("_enzyme_aug_abstract_eval", primals, ("o0", "o1"), primals),
            (
                "_enzyme_fwd_lowering",
                ("a0", "da0", "a1", "da1"),
                ("o0", "do0", "o1", "do1"),
                primals,
            ),
            ("_enzyme_aug_lowering", primals, ("o0", "o1", "tape"), primals),
            ("_enzyme_rev_lowering", ("tape", "o0", "o1"), primals, primals),
        )
        for name, inputs, outputs, trace_avals in cases:
            for kept in ({0, 1}, {1}, set()):
                with self.subTest(entry=name, kept=kept):
                    native = mock.Mock(side_effect=ReachedNative)
                    lowered = mock.Mock()
                    lowered.compiler_ir.return_value.operation.get_asm.return_value = (
                        "stablehlo source"
                    )
                    lowered.compile.return_value._executable._kept_var_idx = kept
                    jitres = mock.Mock()
                    jitres.trace.return_value.lower.return_value = lowered
                    jax = SimpleNamespace(
                        jit=mock.Mock(return_value=jitres),
                        tree_util=SimpleNamespace(
                            tree_unflatten=mock.Mock(
                                return_value=(("positional",), {"named": "keyword"})
                            )
                        ),
                    )
                    native_api = SimpleNamespace(
                        tape_and_tmp_size=native,
                        create_enzyme_kernel=native,
                        ABI=SimpleNamespace(Forward=1, Augmented=2, Reverse=3),
                    )
                    kwargs = dict(
                        source=source,
                        fn="main",
                        argv=(),
                        lang=primitives.LANG_MHLO,
                        pipeline_options=pipeline,
                    )
                    if name == "_enzyme_aug_abstract_eval":
                        args = inputs
                        kwargs["out_shapes"] = outputs
                    else:
                        context = SimpleNamespace(
                            avals_in=inputs,
                            avals_out=outputs,
                            module_context=SimpleNamespace(platforms=("cpu",)),
                        )
                        args = (context, *(SimpleNamespace(type=x) for x in inputs))
                        shapes_key = (
                            "in_shapes" if name == "_enzyme_rev_lowering" else "out_shapes"
                        )
                        kwargs[shapes_key] = ()
                    with mock.patch.multiple(
                        primitives,
                        jax=jax,
                        enzyme_call=native_api,
                        absmaketup=lambda x: x,
                        maketup=lambda x: x,
                        _aval_to_ir_types=lambda ctx, aval: (aval,),
                        resource_dir=lambda: "resource",
                        cflags=lambda: (),
                    ):
                        with self.assertRaises(ReachedNative):
                            getattr(primitives, name)(*args, **kwargs)
                    jax.jit.assert_called_once_with(function, keep_unused=False)
                    jax.tree_util.tree_unflatten.assert_called_once_with(tree, trace_avals)
                    jitres.trace.assert_called_once_with("positional", named="keyword")
                    jitres.trace.return_value.lower.assert_called_once_with(
                        _private_parameters=None
                    )
                    lowered.compiler_ir.assert_called_once_with(dialect="stablehlo")
                    lowered.compiler_ir.return_value.operation.get_asm.assert_called_once_with(
                        enable_debug_info=True
                    )
                    lowered.compile.assert_called_once_with()
                    native.assert_called_once()
                    self.assertEqual(
                        native.call_args.args[:4],
                        (
                            "stablehlo source",
                            "main",
                            ["o0", "o1"],
                            [value for i, value in enumerate(primals) if i in kept],
                        ),
                    )
                    self.assertEqual(dict(source[-1]), options)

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

"""MLIR traversal at capture, symbol, cloning and rewrite boundaries."""

from types import SimpleNamespace
import unittest
from unittest import mock

from jax.interpreters import mlir
from jaxlib.mlir import ir

from enzyme_ad.jax import _hlo_batch, _hlo_linearize, _hlo_solve, primitives

CASE = """module {
  func.func @main(%i: tensor<i32>, %x: tensor<f32>) -> tensor<f32> {
    %a = stablehlo.add %x, %x : tensor<f32>
    %r = "stablehlo.case"(%i) ({
      %b = stablehlo.add %a, %x : tensor<f32>
      stablehlo.return %b : tensor<f32>
    }, {
      stablehlo.return %a : tensor<f32>
    }) : (tensor<i32>) -> tensor<f32>
    return %r : tensor<f32>
  }
}"""


def operations(root):
    found = []

    def collect(op):
        found.append(op)
        return ir.WalkResult.ADVANCE

    root.walk(collect, ir.WalkOrder.PRE_ORDER)
    return found


class HloTraversalTest(unittest.TestCase):
    def setUp(self):
        self.context = mlir.make_ir_context()
        self.context.__enter__()
        self.addCleanup(self.context.__exit__, None, None, None)
        self.context.allow_unregistered_dialects = True
        self.location = ir.Location.unknown()
        self.location.__enter__()
        self.addCleanup(self.location.__exit__, None, None, None)

    def test_external_values_excludes_nested_results_and_block_arguments(self):
        module = ir.Module.parse("""module {
          func.func @main(%x: f32, %y: f32) -> f32 {
            %r = "test.outer"(%y) ({
            ^bb0(%a: f32):
              %b = "test.inner"(%x, %a) : (f32, f32) -> f32
              "test.jump"(%b)[^bb1] : (f32) -> ()
            ^bb1(%c: f32):
              "test.end"(%c) : (f32) -> ()
            }, {
              "test.capture"(%x) : (f32) -> ()
            }) : (f32) -> f32
            return %r : f32
          }
        }""")
        function = module.body.operations[0]
        outer = function.entry_block.operations[0].operation
        before = str(module)
        self.assertEqual(
            _hlo_linearize._external_values(outer), set(function.entry_block.arguments)
        )
        self.assertEqual(str(module), before)

    def test_extract_remaps_prior_results_and_nested_captures(self):
        module = ir.Module.parse(CASE)
        function = module.body.operations[0]
        block = function.entry_block
        before = str(module)
        source = _hlo_linearize._extract(
            list(block.arguments),
            list(block.operations)[:-1],
            list(block.operations[-1].operands),
        )
        extracted = ir.Module.parse(source)
        self.assertTrue(extracted.operation.verify())
        copied = extracted.body.operations[0].entry_block
        add, case = list(copied.operations)[:2]
        self.assertEqual(case.operands[0], copied.arguments[0])
        nested_add = case.regions[0].blocks[0].operations[0]
        self.assertEqual(list(nested_add.operands), [add.result, copied.arguments[1]])
        self.assertEqual(str(module), before)

    def test_transitive_symbols_preserve_discovery_order_and_cycles(self):
        module = ir.Module.parse("""module {
          func.func @main(%i: tensor<i32>, %x: tensor<f32>) -> tensor<f32> {
            %r = "stablehlo.case"(%i) ({
              %a = func.call @first(%x) : (tensor<f32>) -> tensor<f32>
              stablehlo.return %a : tensor<f32>
            }, {
              %b = "stablehlo.composite"(%x) {
                name = "test.composite", decomposition = @second,
                composite_attributes = {}, version = 1 : i32
              } : (tensor<f32>) -> tensor<f32>
              stablehlo.return %b : tensor<f32>
            }) : (tensor<i32>) -> tensor<f32>
            return %r : tensor<f32>
          }
          func.func private @first(%x: tensor<f32>) -> tensor<f32> {
            %a = func.call @second(%x) : (tensor<f32>) -> tensor<f32>
            return %a : tensor<f32>
          }
          func.func private @second(%x: tensor<f32>) -> tensor<f32> {
            %a = func.call @first(%x) : (tensor<f32>) -> tensor<f32>
            return %a : tensor<f32>
          }
        }""")
        functions = {f.name.value: f for f in module.body.operations}
        before = str(module)
        symbols = _hlo_linearize._referenced_functions(functions["main"], functions)
        self.assertEqual(list(symbols), ["first", "second"])
        self.assertEqual(str(module), before)
        with self.assertRaisesRegex(ValueError, "extraction cannot retain symbol"):
            _hlo_linearize._referenced_functions(
                functions["main"], {"main": functions["main"]}
            )

    def test_conditionals_are_scoped_to_entry(self):
        _hlo_batch.has_conditionals.cache_clear()
        self.addCleanup(_hlo_batch.has_conditionals.cache_clear)
        self.assertTrue(_hlo_batch.has_conditionals(CASE))
        private_case = CASE.replace("@main", "@private_case").replace(
            "module {", "module { func.func @main() { return }", 1
        )
        self.assertFalse(_hlo_batch.has_conditionals(private_case))

    def test_shared_batch_remaps_cloned_nested_captures(self):
        module = ir.Module.parse(CASE)
        function = module.body.operations[0]
        before = str(module)
        batched = ir.Module.parse(
            _hlo_batch._shared_batch(function, {"main": function}, (False, False), 3)
        )
        self.assertTrue(batched.operation.verify())
        wrapper = next(f for f in batched.body.operations if f.name.value == "main")
        block = wrapper.entry_block
        add, case = list(block.operations)[:2]
        self.assertEqual(case.operands[0], block.arguments[0])
        nested_add = case.regions[0].blocks[0].operations[0]
        self.assertEqual(list(nested_add.operands), [add.result, block.arguments[1]])
        self.assertEqual(str(module), before)

    def test_solve_rewrites_snapshot_of_multiple_calls(self):
        name = "__enzyme_linalg_solve_v1_test"
        source = f"""module {{
          func.func private @{name}(%x: tensor<f32>) -> tensor<f32> {{
            return %x : tensor<f32>
          }}
          func.func @main(%i: tensor<i32>, %x: tensor<f32>) -> tensor<f32> {{
            %a = func.call @{name}(%x) : (tensor<f32>) -> tensor<f32>
            %b = "stablehlo.case"(%i) ({{
              %c = func.call @{name}(%a) : (tensor<f32>) -> tensor<f32>
              stablehlo.return %c : tensor<f32>
            }}, {{ stablehlo.return %a : tensor<f32> }}) : (tensor<i32>) -> tensor<f32>
            return %b : tensor<f32>
          }}
        }}"""
        # Recognition's signature policy is separate; exercise its real collection,
        # insertion, replacement and erasure with a minimal valid decomposition.
        with mock.patch.object(_hlo_solve, "_check_solve") as check:
            rewritten = _hlo_solve.recognize_linalg(source)
        self.assertEqual(check.call_count, 2)
        module = ir.Module.parse(rewritten)
        names = [op.name for op in operations(module.operation)]
        self.assertEqual(names.count("stablehlo.composite"), 2)
        self.assertNotIn("func.call", names)
        self.assertTrue(module.operation.verify())

    def test_batch_post_pipeline_skips_nested_while(self):
        linear = """module {
          func.func @main(%x: tensor<f32>) -> tensor<f32> {
            %y = stablehlo.add %x, %x : tensor<f32>
            return %y : tensor<f32>
          }
        }"""
        loop = CASE.replace(
            "%b = stablehlo.add %a, %x : tensor<f32>",
            """%b = stablehlo.while(%v = %a) : tensor<f32>
              cond {
                %p = stablehlo.constant dense<false> : tensor<i1>
                stablehlo.return %p : tensor<i1>
              } do { stablehlo.return %v : tensor<f32> }""",
        )
        for result, calls in ((loop, 2), (linear, 3)):
            with (
                self.subTest(calls=calls),
                mock.patch.object(
                    _hlo_batch.enzyme_call,
                    "run_pass_pipeline",
                    create=True,
                    side_effect=[("main", linear), ("main", result), ("main", result)],
                ) as pipeline,
            ):
                output = _hlo_batch._batch_hlo(linear, "", 2, "canonicalize", None)
                self.assertEqual(pipeline.call_count, calls)
                self.assertTrue(ir.Module.parse(output).operation.verify())

    def test_raw_import_rejects_both_cache_forms(self):
        for extra in (
            "func.func private @__enzyme_linalg_cached_solve_v2_test()",
            """func.func private @cache() {
              "stablehlo.custom_call"() {
                call_target_name = "__enzyme_linalg_factor_v1"
              } : () -> ()
              return
            }""",
        ):
            source = "module { " + extra + " func.func @main() { return } }"
            with self.subTest(extra=extra):
                with self.assertRaisesRegex(
                    ValueError, "internal solve caches require target lowering"
                ):
                    primitives.hlo_call(source=source, passes="")
                with mock.patch.object(
                    primitives,
                    "_check_local_hlo",
                    side_effect=RuntimeError("past guard"),
                ):
                    with self.assertRaisesRegex(RuntimeError, "past guard"):
                        primitives.hlo_call(source=source, passes="canonicalize")

    def test_product_rewrites_snapshot_before_erasing(self):
        module = ir.Module.parse("""module {
          func.func @main(%i: tensor<i32>, %x: tensor<2x2xf32>) -> tensor<2x2xf32> {
            %a = stablehlo.dot_general %x, %x, contracting_dims = [1] x [0]
              : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xf32>
            %b = "stablehlo.case"(%i) ({
              %c = stablehlo.dot_general %a, %x, contracting_dims = [1] x [0]
                : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xf32>
              stablehlo.return %c : tensor<2x2xf32>
            }, { stablehlo.return %a : tensor<2x2xf32> }) : (tensor<i32>) -> tensor<2x2xf32>
            return %b : tensor<2x2xf32>
          }
        }""")
        ctx = SimpleNamespace(
            module_context=SimpleNamespace(platforms=("cpu",)),
            replace=lambda **kwargs: None,
        )

        def lower(ctx, lhs, rhs):
            return list(
                ir.Operation.create(
                    "test.lowered", operands=[lhs, rhs], results=[lhs.type]
                ).results
            )

        # Keep the JAX kernel lowering boundary out of this traversal fixture.
        with (
            mock.patch.object(primitives, "to_jax_type", return_value=None),
            mock.patch.object(
                primitives.jax_mlir, "lower_fun", return_value=lower
            ) as lower_fun,
        ):
            primitives._lower_small_cpu_products(ctx, module)
        self.assertEqual(lower_fun.call_count, 2)
        names = [op.name for op in operations(module.operation)]
        self.assertEqual(names.count("test.lowered"), 2)
        self.assertNotIn("stablehlo.dot_general", names)
        self.assertTrue(module.operation.verify())


if __name__ == "__main__":
    unittest.main()

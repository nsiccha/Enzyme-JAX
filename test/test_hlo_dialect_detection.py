"""Inspect imported MLIR without lowering or executing Enzyme operations."""

from types import SimpleNamespace
import unittest
from unittest import mock

from jaxlib.mlir import ir

from enzyme_ad.jax import primitives


class HloDialectDetectionTest(unittest.TestCase):
    def setUp(self):
        primitives._uses_enzyme_dialect.cache_clear()
        self.addCleanup(primitives._uses_enzyme_dialect.cache_clear)

    def test_text_fast_path(self):
        with mock.patch.object(primitives.jax_mlir, "make_ir_context") as context:
            self.assertFalse(primitives._uses_enzyme_dialect("module {}"))
        context.assert_not_called()

    def test_text_is_not_an_operation(self):
        self.assertFalse(
            primitives._uses_enzyme_dialect(
                'module attributes {test.note = "enzyme.fwddiff"} {}'
            )
        )

    def test_dialect_prefix_is_exact(self):
        self.assertFalse(
            primitives._uses_enzyme_dialect(
                'module attributes {test.note = "enzyme."} {'
                ' "not_enzyme.op"() : () -> () }'
            )
        )

    def test_top_level_operation(self):
        self.assertTrue(
            primitives._uses_enzyme_dialect(
                'module { "enzyme.ignore_derivatives"() : () -> () }'
            )
        )

    def test_nested_regions_and_blocks(self):
        for operation in ("enzyme.target", "test.target"):
            source = """module attributes {test.note = "enzyme."} {
              "test.outer"() ({
                "test.first"() : () -> ()
              }, {
              ^bb0:
                "test.jump"()[^bb1] : () -> ()
              ^bb1:
                "test.inner"() ({
                  "TARGET"() : () -> ()
                }) : () -> ()
              }) : () -> ()
            }""".replace("TARGET", operation)
            with self.subTest(operation=operation):
                self.assertEqual(
                    primitives._uses_enzyme_dialect(source),
                    operation.startswith("enzyme."),
                )

    def test_preorder_stops_at_first_match_without_mutation(self):
        source = """module {
          "test.outer"() ({
            "enzyme.first"() ({ "test.unvisited"() : () -> () }) : () -> ()
            "enzyme.second"() : () -> ()
          }) : () -> ()
        }"""
        visited = []
        snapshots = []
        parse = ir.Module.parse

        def parse_and_observe(source):
            module = parse(source)

            def walk(callback, order):
                before = str(module)

                def observe(op):
                    visited.append(op.name)
                    return callback(op)

                module.operation.walk(observe, order)
                snapshots.append((before, str(module)))

            return SimpleNamespace(operation=SimpleNamespace(walk=walk))

        with mock.patch.object(ir, "Module", SimpleNamespace(parse=parse_and_observe)):
            self.assertTrue(primitives._uses_enzyme_dialect(source))
        self.assertEqual(visited, ["builtin.module", "test.outer", "enzyme.first"])
        self.assertEqual(len(snapshots), 1)
        self.assertEqual(*snapshots[0])

    def test_custom_assembly_keeps_parse_fallback(self):
        self.assertTrue(primitives._uses_enzyme_dialect("module { enzyme.unknown }"))

    def test_detection_is_cached(self):
        source = 'module { "enzyme.cached"() : () -> () }'
        with mock.patch.object(
            primitives.jax_mlir,
            "make_ir_context",
            wraps=primitives.jax_mlir.make_ir_context,
        ) as context:
            self.assertTrue(primitives._uses_enzyme_dialect(source))
            self.assertTrue(primitives._uses_enzyme_dialect(source))
        context.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()

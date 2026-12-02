"""Error propagation at the JAX/Enzyme parser boundary."""

from types import SimpleNamespace
import unittest
from unittest import mock

from enzyme_ad.jax import primitives


class ParseError(Exception):
    pass


class HloImportErrorsTest(unittest.TestCase):
    def setUp(self):
        self.module = object()
        self.parse = mock.Mock()
        self.ir = SimpleNamespace(
            Context=SimpleNamespace(
                current=SimpleNamespace(allow_unregistered_dialects=False)
            ),
            Module=SimpleNamespace(parse=self.parse),
            MLIRError=ParseError,
        )
        self.patch_ir = mock.patch.object(primitives, "ir", self.ir)
        self.patch_ir.start()
        self.addCleanup(self.patch_ir.stop)
        self.patch_native = mock.patch.object(
            primitives.enzyme_call, "run_pass_pipeline"
        )
        self.native = self.patch_native.start()
        self.addCleanup(self.patch_native.stop)

    def test_direct_parse_does_not_lower(self):
        self.parse.return_value = self.module
        self.assertIs(primitives._parse_imported_hlo("plain"), self.module)
        self.parse.assert_called_once_with("plain")
        self.native.assert_not_called()

    def test_custom_assembly_uses_lowered_copy(self):
        self.parse.side_effect = [ParseError("unregistered dialect"), self.module]
        self.native.return_value = ("main", "lowered")
        self.assertIs(primitives._parse_imported_hlo("custom"), self.module)
        self.assertEqual(
            self.parse.call_args_list, [mock.call("custom"), mock.call("lowered")]
        )
        self.native.assert_called_once_with(
            [],
            "custom",
            primitives._HLO_ENZYME_BEFORE + "," + primitives._HLO_ENZYME_AFTER,
        )

    def test_lowering_failure_keeps_diagnostic_and_parse_cause(self):
        parse_error = ParseError("unregistered dialect")
        lowering_error = ValueError("Pipeline failed: invalid derivative shape")
        self.parse.side_effect = parse_error
        self.native.side_effect = lowering_error
        with self.assertRaises(ValueError) as raised:
            primitives._parse_imported_hlo("custom")
        self.assertIs(raised.exception, lowering_error)
        self.assertIs(raised.exception.__cause__, parse_error)
        self.parse.assert_called_once_with("custom")

    def test_invalid_lowered_output_keeps_its_parse_error(self):
        lowered_error = ParseError("invalid lowered output")
        self.parse.side_effect = [ParseError("unregistered dialect"), lowered_error]
        self.native.return_value = ("main", "invalid")
        with self.assertRaises(ParseError) as raised:
            primitives._parse_imported_hlo("custom")
        self.assertIs(raised.exception, lowered_error)
        self.assertEqual(
            self.parse.call_args_list, [mock.call("custom"), mock.call("invalid")]
        )

    def test_unrelated_parser_failure_is_not_retried(self):
        error = RuntimeError("no context")
        self.parse.side_effect = error
        with self.assertRaises(RuntimeError) as raised:
            primitives._parse_imported_hlo("plain")
        self.assertIs(raised.exception, error)
        self.native.assert_not_called()


if __name__ == "__main__":
    unittest.main()

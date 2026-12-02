"""Python-to-native pipeline option contracts; no kernel compilation required."""

import itertools
import unittest
from unittest import mock

from enzyme_ad.jax import primitives


class PipelineOptionsTest(unittest.TestCase):
    def test_structured_tensor_flags_are_independent(self):
        for detection, transforms in itertools.product((False, True), repeat=2):
            with self.subTest(detection=detection, transforms=transforms):
                with mock.patch.object(
                    primitives.enzyme_call,
                    "get_transform_passes_list",
                    return_value=("main", "lower"),
                ) as native:
                    primitives.optimization_passes(
                        enable_structured_tensors_detection_passes=detection,
                        enable_structured_tensors_passes=transforms,
                    )
                args = native.call_args.args
                # The native signature gives detection and transformation their
                # own flags, immediately after the communication flags.
                self.assertEqual(len(args), 31)
                self.assertEqual(args[17:19], (detection, transforms))

    def test_explicit_propagation_options(self):
        omitted = object()
        directions = (omitted, "none", "up", "down")
        for transpose, reshape in itertools.product(directions, repeat=2):
            with self.subTest(transpose=transpose, reshape=reshape):
                options = {"inline": False, "excluded_passes": ["loop_unswitch"]}
                if transpose is not omitted:
                    options["transpose_propagate"] = transpose
                if reshape is not omitted:
                    options["reshape_propagate"] = reshape
                original = {
                    **options,
                    "excluded_passes": list(options["excluded_passes"]),
                }
                needs_down = (
                    options.get("transpose_propagate", "up") == "up"
                    or options.get("reshape_propagate", "up") == "up"
                )
                with mock.patch.object(
                    primitives,
                    "optimization_passes",
                    side_effect=["initial", "down"],
                ) as passes:
                    pipeline = primitives.full_optimization_pass_pipeline(**options)
                expected_calls = [mock.call(**original)]
                if needs_down:
                    expected_calls.append(
                        mock.call(
                            **dict(
                                original,
                                transpose_propagate="down",
                                reshape_propagate="down",
                            )
                        )
                    )
                self.assertEqual(passes.call_args_list, expected_calls)
                self.assertEqual(options, original)
                self.assertTrue(
                    pipeline.startswith("mark-func-memory-effects,initial,")
                )
                self.assertTrue(pipeline.endswith(",down" if needs_down else ","))

    def test_default_and_explicit_default_pipelines_match(self):
        with mock.patch.object(
            primitives.enzyme_call,
            "get_transform_passes_list",
            return_value=("main", "lower"),
        ):
            default = primitives.full_optimization_pass_pipeline()
            explicit = primitives.full_optimization_pass_pipeline(
                transpose_propagate="up", reshape_propagate="up"
            )
        self.assertEqual(default, explicit)


if __name__ == "__main__":
    unittest.main()

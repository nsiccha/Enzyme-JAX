load("@bazel_skylib//rules:common_settings.bzl", "string_flag")
load("@llvm-project//llvm:lit_test.bzl", "lit_expand_template", "lit_test")
load("@rules_python//python:py_test.bzl", "py_test")

lit_expand_template(
    name = "lit_site_cfg_py",
    testonly = True,
    out = "lit.site.cfg.py",
    dirname_substitutions = {
        "@ENZYMEXLA_BINARY_DIR@": "//:enzymexlamlir-opt",
        "@LLVM_TOOLS_BINARY_DIR@": "@llvm-project//llvm:FileCheck",
        "@LLVM_LIBS_DIR@": "@llvm-project//llvm:FileCheck",
        "@STABLEHLO_TOOLS_DIR@": "@stablehlo//:stablehlo-translate",
    },
    substitutions = select({
        "//src/enzyme_ad/jax:disable_triton_config": {
            "@ENZYME_SOURCE_DIR@": "",
            "@ENZYME_BINARY_DIR@": "",
            "@ENABLE_TRITON@": "0",
        },
        "//conditions:default": {
            "@ENZYME_SOURCE_DIR@": "",
            "@ENZYME_BINARY_DIR@": "",
            "@ENABLE_TRITON@": "1",
        },
    }),
    template = "lit.site.cfg.py.in",
    visibility = [":__subpackages__"],
)

exports_files(
    ["lit.cfg.py"],
    visibility = [":__subpackages__"],
)

string_flag(
    name = "test_tpu",
    build_setting_default = "False",
)

config_setting(
    name = "use_tpu",
    flag_values = {
        ":test_tpu": "True",
    },
)

TEST_DEPS = [
    "//:enzyme_ad",
    "@pypi_jax//:pkg",
    "@pypi_absl_py//:pkg",
    "@pypi_xprof//:pkg",
] + select({
    ":use_tpu": [
        "@pypi_libtpu_nightly//:pkg",
        "@pypi_requests//:pkg",
    ],
    "@bazel_tools//src/conditions:linux_x86_64": [],
    "//conditions:default": [],
})

[
    lit_test(
        name = "%s.test" % src,
        srcs = [src],
        data = [
            ":lit.cfg.py",
            ":lit_site_cfg_py",
            "//:enzyme_ad",
            "@llvm-project//clang:builtin_headers_gen",
            "@llvm-project//llvm:FileCheck",
            "@llvm-project//llvm:count",
            "@llvm-project//llvm:not",
        ] + glob(["**/*.h"]),
        deps = TEST_DEPS,
    )
    for src in glob(
        [
            "**/*.pyt",
        ],
    )
]

py_test(
    name = "test",
    srcs = [
        "test.py",
        "test_utils.py",
        "xprof_utils.py",
    ],
    imports = ["."],
    tags = ["pypi_name=enzyme-ad"],
    deps = TEST_DEPS,
)

py_test(
    name = "bench_vs_xla",
    timeout = "long",
    srcs = [
        "bench_vs_xla.py",
        "test_utils.py",
        "xprof_utils.py",
    ],
    imports = ["."],
    tags = ["exclusive"],
    deps = TEST_DEPS,
)

py_test(
    name = "testffi",
    srcs = [
        "test_utils.py",
        "testffi.py",
        "xprof_utils.py",
    ],
    imports = ["."],
    tags = ["exclusive"],
    deps = TEST_DEPS,
)

py_test(
    name = "test_hlo_compare_select",
    srcs = ["test_hlo_compare_select.py"],
    deps = TEST_DEPS,
)

py_test(
    name = "test_hlo_enzyme_dialect",
    srcs = ["test_hlo_enzyme_dialect.py"],
    deps = TEST_DEPS,
)

py_test(
    name = "test_hlo_iota_like",
    srcs = ["test_hlo_iota_like.py"],
    deps = TEST_DEPS,
)

py_test(
    name = "test_pipeline_options",
    srcs = ["test_pipeline_options.py"],
    deps = TEST_DEPS,
)

py_test(
    name = "test_hlo_import_errors",
    srcs = ["test_hlo_import_errors.py"],
    deps = TEST_DEPS,
)

py_test(
    name = "test_hlo_dialect_detection",
    srcs = ["test_hlo_dialect_detection.py"],
    deps = TEST_DEPS,
)

py_test(
    name = "test_jit_options",
    srcs = ["test_jit_options.py"],
    deps = TEST_DEPS,
)

py_test(
    name = "test_call_shapes",
    srcs = ["test_call_shapes.py"],
    deps = TEST_DEPS,
)

py_test(
    name = "llama",
    timeout = "eternal",
    srcs = [
        "llama.py",
        "test_utils.py",
        "xprof_utils.py",
    ],
    imports = ["."],
    tags = ["exclusive"],
    deps = TEST_DEPS,
)

py_test(
    name = "jaxmd",
    timeout = "eternal",
    srcs = [
        "jaxmd.py",
        "test_utils.py",
        "xprof_utils.py",
    ],
    imports = ["."],
    tags = ["exclusive"],
    deps = TEST_DEPS + select({
        "@bazel_tools//src/conditions:linux_x86_64": [
            "@pypi_jax_md//:pkg",
            "@pypi_jraph//:pkg",
        ],
        "//conditions:default": [],
    }),
)

py_test(
    name = "jaxpi_benchmark",
    timeout = "long",
    srcs = [
        "jaxpi_benchmark.py",
        "test_utils.py",
        "xprof_utils.py",
    ],
    imports = ["."],
    tags = ["exclusive"],
    deps = TEST_DEPS + ["@pypi_jaxpi//:pkg"],
)

py_test(
    name = "neuralgcm_test",
    timeout = "eternal",
    srcs = [
        "neuralgcm_test.py",
        "test_utils.py",
        "xprof_utils.py",
    ],
    imports = ["."],
    tags = ["exclusive"],
    deps = TEST_DEPS + ["@pypi_neuralgcm//:pkg"] + select({
        "@bazel_tools//src/conditions:linux_x86_64": ["@pypi_gcsfs//:pkg"],
        "//conditions:default": [],
    }),
)

# py_test(
#     name = "keras_test",
#     timeout = "eternal",
#     srcs = [
#         "keras_test.py",
#         "test_utils.py",
#     ],
#     imports = ["."],
#     tags = ["exclusive"],
#     deps = TEST_DEPS + select({
#         "@bazel_tools//src/conditions:linux_x86_64": [
#             "@pypi_benchmark//:pkg",
#             "@pypi_keras//:pkg",
#             "@pypi_keras_cv//:pkg",
#             "@pypi_keras_hub//:pkg",
#         ],
#         "//conditions:default": [],
#     }),
# )

# py_test(
#     name = "maxtext",
#     srcs = [
#         "maxtext.py",
#     ],
#     imports = ["."],
#     deps = TEST_DEPS + ["@pypi_maxtext//:pkg"],
#     timeout='long'
#     tags = ["exclusive"]
# )

test_suite(
    name = "python_tests",
    tests = [
        ":bench_vs_xla",
        ":jaxmd",
        ":jaxpi_benchmark",
        ":llama",
        ":neuralgcm_test",
        ":test",
        ":testffi",
    ],
)

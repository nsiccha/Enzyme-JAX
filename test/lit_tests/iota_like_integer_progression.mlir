// RUN: enzymexlamlir-opt %s --enzyme-hlo-generate-td=patterns="reduce_min_max_iota_like;min_max_iota_const_simplify" --transform-interpreter --enzyme-hlo-remove-transform | FileCheck %s
// RUN: enzymexlamlir-opt %s --enzyme-hlo-generate-td=patterns="reduce_min_max_iota_like;min_max_iota_const_simplify" --transform-interpreter --enzyme-hlo-remove-transform | stablehlo-translate - --interpret --allow-unregistered-dialect
// RUN: enzymexlamlir-opt %s --enzyme-hlo-opt | stablehlo-translate - --interpret --allow-unregistered-dialect
// RUN: stablehlo-translate --interpret --allow-unregistered-dialect %s

// An integer tensor is iota-like only if `start + scale * i` gives its elements
// without wrapping around.

// The identity of a running maximum next to its first value. The step between
// them only fits i64 modulo 2^64.
func.func @reduce_max_wrapping_step() -> tensor<i64> {
  %init = stablehlo.constant dense<-9223372036854775808> : tensor<i64>
  %c = stablehlo.constant dense<[-9223372036854775808, 2]> : tensor<2xi64>
  %0 = stablehlo.reduce(%c init: %init) applies stablehlo.maximum across dimensions = [0] : (tensor<2xi64>, tensor<i64>) -> tensor<i64>
  return %0 : tensor<i64>
}
// CHECK-LABEL: func.func @reduce_max_wrapping_step
// CHECK: stablehlo.reduce

func.func @reduce_min_wrapping_step() -> tensor<i64> {
  %init = stablehlo.constant dense<9223372036854775807> : tensor<i64>
  %c = stablehlo.constant dense<[9223372036854775807, -2]> : tensor<2xi64>
  %0 = stablehlo.reduce(%c init: %init) applies stablehlo.minimum across dimensions = [0] : (tensor<2xi64>, tensor<i64>) -> tensor<i64>
  return %0 : tensor<i64>
}
// CHECK-LABEL: func.func @reduce_min_wrapping_step
// CHECK: stablehlo.reduce

func.func @max_wrapping_step() -> tensor<2xi64> {
  %one = stablehlo.constant dense<1> : tensor<2xi64>
  %c = stablehlo.constant dense<[-9223372036854775808, 2]> : tensor<2xi64>
  %0 = stablehlo.maximum %c, %one : tensor<2xi64>
  return %0 : tensor<2xi64>
}
// CHECK-LABEL: func.func @max_wrapping_step
// CHECK: stablehlo.maximum

// 126, 127, -128, -127
func.func @max_wrapping_sum() -> tensor<4xi8> {
  %iota = stablehlo.iota dim = 0 : tensor<4xi8>
  %c126 = stablehlo.constant dense<126> : tensor<4xi8>
  %c5 = stablehlo.constant dense<5> : tensor<4xi8>
  %0 = stablehlo.add %iota, %c126 : tensor<4xi8>
  %1 = stablehlo.maximum %0, %c5 : tensor<4xi8>
  return %1 : tensor<4xi8>
}
// CHECK-LABEL: func.func @max_wrapping_sum
// CHECK: stablehlo.maximum

// The whole range of i8 in one step: the step itself does not fit.
func.func @reduce_max_full_range_step() -> tensor<i8> {
  %init = stablehlo.constant dense<-128> : tensor<i8>
  %c = stablehlo.constant dense<[-128, 127]> : tensor<2xi8>
  %0 = stablehlo.reduce(%c init: %init) applies stablehlo.maximum across dimensions = [0] : (tensor<2xi8>, tensor<i8>) -> tensor<i8>
  return %0 : tensor<i8>
}
// CHECK-LABEL: func.func @reduce_max_full_range_step
// CHECK: stablehlo.reduce

// 0, 0, 1, 1: truncating a progression does not give one.
func.func @reduce_max_truncated() -> tensor<i64> {
  %init = stablehlo.constant dense<-9223372036854775808> : tensor<i64>
  %iota = stablehlo.iota dim = 0 : tensor<4xf64>
  %half = stablehlo.constant dense<5.000000e-01> : tensor<4xf64>
  %0 = stablehlo.multiply %iota, %half : tensor<4xf64>
  %1 = stablehlo.convert %0 : (tensor<4xf64>) -> tensor<4xi64>
  %2 = stablehlo.reduce(%1 init: %init) applies stablehlo.maximum across dimensions = [0] : (tensor<4xi64>, tensor<i64>) -> tensor<i64>
  return %2 : tensor<i64>
}
// CHECK-LABEL: func.func @reduce_max_truncated
// CHECK: stablehlo.reduce

// One position repeated: 7, 7, 7, 7, 7.
func.func @reduce_max_expanded() -> tensor<i64> {
  %init = stablehlo.constant dense<-9223372036854775808> : tensor<i64>
  %iota = stablehlo.iota dim = 0 : tensor<1xi64>
  %c7 = stablehlo.constant dense<7> : tensor<1xi64>
  %0 = stablehlo.add %iota, %c7 : tensor<1xi64>
  %1 = stablehlo.broadcast_in_dim %0, dims = [0] : (tensor<1xi64>) -> tensor<5xi64>
  %2 = stablehlo.reduce(%1 init: %init) applies stablehlo.maximum across dimensions = [0] : (tensor<5xi64>, tensor<i64>) -> tensor<i64>
  return %2 : tensor<i64>
}
// CHECK-LABEL: func.func @reduce_max_expanded
// CHECK: stablehlo.reduce

// All false: `true` is the greater boolean although it is -1 as a signed i1.
func.func @max_boolean() -> tensor<4xi1> {
  %iota = stablehlo.iota dim = 0 : tensor<4xi64>
  %zero = stablehlo.constant dense<0> : tensor<4xi64>
  %true = stablehlo.constant dense<true> : tensor<4xi1>
  %0 = stablehlo.multiply %iota, %zero : tensor<4xi64>
  %1 = stablehlo.convert %0 : (tensor<4xi64>) -> tensor<4xi1>
  %2 = stablehlo.maximum %1, %true : tensor<4xi1>
  return %2 : tensor<4xi1>
}
// CHECK-LABEL: func.func @max_boolean
// CHECK: stablehlo.maximum

// 2^53 + i against 2^53 + 1, which `double` rounds to 2^53.
func.func @max_above_double_precision() -> tensor<4xi64> {
  %iota = stablehlo.iota dim = 0 : tensor<4xi64>
  %c = stablehlo.constant dense<9007199254740992> : tensor<4xi64>
  %c1 = stablehlo.constant dense<9007199254740993> : tensor<4xi64>
  %0 = stablehlo.add %iota, %c : tensor<4xi64>
  %1 = stablehlo.maximum %0, %c1 : tensor<4xi64>
  return %1 : tensor<4xi64>
}
// CHECK-LABEL: func.func @max_above_double_precision
// CHECK: stablehlo.maximum

// Progressions that stay in range still fold, to exact values.

func.func @reduce_max_above_double_precision() -> tensor<i64> {
  %init = stablehlo.constant dense<-9223372036854775808> : tensor<i64>
  %iota = stablehlo.iota dim = 0 : tensor<4xi64>
  %c = stablehlo.constant dense<9007199254740990> : tensor<4xi64>
  %0 = stablehlo.add %iota, %c : tensor<4xi64>
  %1 = stablehlo.reduce(%0 init: %init) applies stablehlo.maximum across dimensions = [0] : (tensor<4xi64>, tensor<i64>) -> tensor<i64>
  return %1 : tensor<i64>
}
// CHECK-LABEL: func.func @reduce_max_above_double_precision
// CHECK-NEXT: %[[C:.+]] = stablehlo.constant dense<9007199254740993> : tensor<i64>
// CHECK-NEXT: return %[[C]]

// 124 to 127, the greatest i8.
func.func @reduce_max_up_to_limit() -> tensor<i8> {
  %init = stablehlo.constant dense<-128> : tensor<i8>
  %iota = stablehlo.iota dim = 0 : tensor<4xi8>
  %c = stablehlo.constant dense<124> : tensor<4xi8>
  %0 = stablehlo.add %iota, %c : tensor<4xi8>
  %1 = stablehlo.reduce(%0 init: %init) applies stablehlo.maximum across dimensions = [0] : (tensor<4xi8>, tensor<i8>) -> tensor<i8>
  return %1 : tensor<i8>
}
// CHECK-LABEL: func.func @reduce_max_up_to_limit
// CHECK-NEXT: %[[C:.+]] = stablehlo.constant dense<127> : tensor<i8>
// CHECK-NEXT: return %[[C]]

// 3, 1, -1, -3 through i32.
func.func @min_decreasing_converted() -> tensor<4xi64> {
  %c = stablehlo.constant dense<[3, 1, -1, -3]> : tensor<4xi32>
  %bound = stablehlo.constant dense<3> : tensor<4xi64>
  %0 = stablehlo.convert %c : (tensor<4xi32>) -> tensor<4xi64>
  %1 = stablehlo.minimum %0, %bound : tensor<4xi64>
  return %1 : tensor<4xi64>
}
// CHECK-LABEL: func.func @min_decreasing_converted
// CHECK: %[[I:.+]] = stablehlo.convert
// CHECK-NEXT: return %[[I]]

func.func @reduce_max_unsigned() -> tensor<ui8> {
  %init = stablehlo.constant dense<0> : tensor<ui8>
  %iota = stablehlo.iota dim = 0 : tensor<4xui8>
  %c = stablehlo.constant dense<100> : tensor<4xui8>
  %0 = stablehlo.add %iota, %c : tensor<4xui8>
  %1 = stablehlo.reduce(%0 init: %init) applies stablehlo.maximum across dimensions = [0] : (tensor<4xui8>, tensor<ui8>) -> tensor<ui8>
  return %1 : tensor<ui8>
}
// CHECK-LABEL: func.func @reduce_max_unsigned
// CHECK-NEXT: %[[C:.+]] = stablehlo.constant dense<103> : tensor<ui8>
// CHECK-NEXT: return %[[C]]

func.func @main() {
  %r0 = func.call @reduce_max_wrapping_step() : () -> tensor<i64>
  check.expect_eq_const %r0, dense<2> : tensor<i64>
  %r1 = func.call @reduce_min_wrapping_step() : () -> tensor<i64>
  check.expect_eq_const %r1, dense<-2> : tensor<i64>
  %r2 = func.call @max_wrapping_step() : () -> tensor<2xi64>
  check.expect_eq_const %r2, dense<[1, 2]> : tensor<2xi64>
  %r3 = func.call @max_wrapping_sum() : () -> tensor<4xi8>
  check.expect_eq_const %r3, dense<[126, 127, 5, 5]> : tensor<4xi8>
  %r4 = func.call @reduce_max_full_range_step() : () -> tensor<i8>
  check.expect_eq_const %r4, dense<127> : tensor<i8>
  %r5 = func.call @reduce_max_truncated() : () -> tensor<i64>
  check.expect_eq_const %r5, dense<1> : tensor<i64>
  %r6 = func.call @reduce_max_expanded() : () -> tensor<i64>
  check.expect_eq_const %r6, dense<7> : tensor<i64>
  %r7 = func.call @max_above_double_precision() : () -> tensor<4xi64>
  check.expect_eq_const %r7, dense<[9007199254740993, 9007199254740993, 9007199254740994, 9007199254740995]> : tensor<4xi64>
  %r8 = func.call @reduce_max_above_double_precision() : () -> tensor<i64>
  check.expect_eq_const %r8, dense<9007199254740993> : tensor<i64>
  %r9 = func.call @reduce_max_up_to_limit() : () -> tensor<i8>
  check.expect_eq_const %r9, dense<127> : tensor<i8>
  %r10 = func.call @min_decreasing_converted() : () -> tensor<4xi64>
  check.expect_eq_const %r10, dense<[3, 1, -1, -3]> : tensor<4xi64>
  %r11 = func.call @reduce_max_unsigned() : () -> tensor<ui8>
  check.expect_eq_const %r11, dense<103> : tensor<ui8>
  %r12 = func.call @max_boolean() : () -> tensor<4xi1>
  check.expect_eq_const %r12, dense<true> : tensor<4xi1>
  return
}

// RUN: enzymexlamlir-opt --enzyme-hlo-opt %s | FileCheck %s
// RUN: enzymexlamlir-opt --enzyme-hlo-opt %s | stablehlo-translate - --interpret --allow-unregistered-dialect
// RUN: enzymexlamlir-opt %s --enzyme-hlo-generate-td="patterns=reduce_max_min_mul_positive_scalar" --transform-interpreter --enzyme-hlo-remove-transform | stablehlo-translate - --interpret --allow-unregistered-dialect
// RUN: stablehlo-translate --interpret --allow-unregistered-dialect %s

module {
  // Test: reduce(max, exp(x) * y) where exp(x) is non-negative scalar
  // Should transform to: exp(x) * reduce(max, y)
  func.func @reduce_max_mul_exp_scalar(%arg0: tensor<f64>, %arg1: tensor<64x64xf64>) -> tensor<f64> {
    %cst = stablehlo.constant dense<0xFFF0000000000000> : tensor<f64>
    %exp = stablehlo.exponential %arg0 {enzymexla.non_negative = [#enzymexla.guaranteed<GUARANTEED>]} : tensor<f64>
    %bcast = stablehlo.broadcast_in_dim %exp, dims = [] : (tensor<f64>) -> tensor<64x64xf64>
    %mul = stablehlo.multiply %arg1, %bcast : tensor<64x64xf64>
    %reduce = stablehlo.reduce(%mul init: %cst) applies stablehlo.maximum across dimensions = [0, 1] : (tensor<64x64xf64>, tensor<f64>) -> tensor<f64>
    return %reduce : tensor<f64>
  }

  // Test: reduce(min, exp(x) * y) where exp(x) is non-negative scalar
  // Should transform to: exp(x) * reduce(min, y)
  func.func @reduce_min_mul_exp_scalar(%arg0: tensor<f64>, %arg1: tensor<64x64xf64>) -> tensor<f64> {
    %cst = stablehlo.constant dense<0x7FF0000000000000> : tensor<f64>
    %exp = stablehlo.exponential %arg0 {enzymexla.non_negative = [#enzymexla.guaranteed<GUARANTEED>]} : tensor<f64>
    %bcast = stablehlo.broadcast_in_dim %exp, dims = [] : (tensor<f64>) -> tensor<64x64xf64>
    %mul = stablehlo.multiply %arg1, %bcast : tensor<64x64xf64>
    %reduce = stablehlo.reduce(%mul init: %cst) applies stablehlo.minimum across dimensions = [0, 1] : (tensor<64x64xf64>, tensor<f64>) -> tensor<f64>
    return %reduce : tensor<f64>
  }

  // Test: reduce(max, scalar * tensor) with scalar on lhs
  func.func @reduce_max_mul_scalar_lhs(%arg0: tensor<f64>, %arg1: tensor<32xf64>) -> tensor<f64> {
    %cst = stablehlo.constant dense<0xFFF0000000000000> : tensor<f64>
    %exp = stablehlo.exponential %arg0 {enzymexla.non_negative = [#enzymexla.guaranteed<GUARANTEED>]} : tensor<f64>
    %bcast = stablehlo.broadcast_in_dim %exp, dims = [] : (tensor<f64>) -> tensor<32xf64>
    %mul = stablehlo.multiply %bcast, %arg1 : tensor<32xf64>
    %reduce = stablehlo.reduce(%mul init: %cst) applies stablehlo.maximum across dimensions = [0] : (tensor<32xf64>, tensor<f64>) -> tensor<f64>
    return %reduce : tensor<f64>
  }

  // Test: reduce(max, a * b) where neither is guaranteed non-negative - should NOT transform
  func.func @reduce_max_mul_no_guarantee(%arg0: tensor<f64>, %arg1: tensor<32xf64>) -> tensor<f64> {
    %cst = stablehlo.constant dense<0xFFF0000000000000> : tensor<f64>
    %bcast = stablehlo.broadcast_in_dim %arg0, dims = [] : (tensor<f64>) -> tensor<32xf64>
    %mul = stablehlo.multiply %bcast, %arg1 : tensor<32xf64>
    %reduce = stablehlo.reduce(%mul init: %cst) applies stablehlo.maximum across dimensions = [0] : (tensor<32xf64>, tensor<f64>) -> tensor<f64>
    return %reduce : tensor<f64>
  }

  func.func @reduce_max_constant_init(%arg0: tensor<4xf64>) -> tensor<f64> {
    %init = stablehlo.constant dense<100.0> : tensor<f64>
    %two = stablehlo.constant dense<2.0> : tensor<4xf64>
    %mul = stablehlo.multiply %arg0, %two : tensor<4xf64>
    %reduce = stablehlo.reduce(%mul init: %init) applies stablehlo.maximum across dimensions = [0] : (tensor<4xf64>, tensor<f64>) -> tensor<f64>
    return %reduce : tensor<f64>
  }

  func.func @reduce_min_argument_init(%arg0: tensor<f64>, %arg1: tensor<2x3xf64>, %init: tensor<f64>) -> tensor<2xf64> {
    %abs = stablehlo.abs %arg0 : tensor<f64>
    %bcast = stablehlo.broadcast_in_dim %abs, dims = [] : (tensor<f64>) -> tensor<2x3xf64>
    %mul = stablehlo.multiply %bcast, %arg1 : tensor<2x3xf64>
    %reduce = stablehlo.reduce(%mul init: %init) applies stablehlo.minimum across dimensions = [1] : (tensor<2x3xf64>, tensor<f64>) -> tensor<2xf64>
    return %reduce : tensor<2xf64>
  }

  // The factor is zero: should NOT transform
  func.func @reduce_max_zero_factor(%arg0: tensor<4xf64>, %init: tensor<f64>) -> tensor<f64> {
    %zero = stablehlo.constant dense<0.0> : tensor<4xf64>
    %mul = stablehlo.multiply %arg0, %zero : tensor<4xf64>
    %reduce = stablehlo.reduce(%mul init: %init) applies stablehlo.maximum across dimensions = [0] : (tensor<4xf64>, tensor<f64>) -> tensor<f64>
    return %reduce : tensor<f64>
  }

  // The factor may be zero and no element is reduced: should NOT transform
  func.func @reduce_max_no_elements(%arg0: tensor<f64>, %arg1: tensor<2x0xf64>, %init: tensor<f64>) -> tensor<2xf64> {
    %abs = stablehlo.abs %arg0 : tensor<f64>
    %bcast = stablehlo.broadcast_in_dim %abs, dims = [] : (tensor<f64>) -> tensor<2x0xf64>
    %mul = stablehlo.multiply %bcast, %arg1 : tensor<2x0xf64>
    %reduce = stablehlo.reduce(%mul init: %init) applies stablehlo.maximum across dimensions = [1] : (tensor<2x0xf64>, tensor<f64>) -> tensor<2xf64>
    return %reduce : tensor<2xf64>
  }

  // Integer products can wrap around: should NOT transform
  func.func @reduce_max_integer(%arg0: tensor<2xi8>) -> tensor<i8> {
    %init = stablehlo.constant dense<-128> : tensor<i8>
    %two = stablehlo.constant dense<2> : tensor<2xi8>
    %mul = stablehlo.multiply %arg0, %two : tensor<2xi8>
    %reduce = stablehlo.reduce(%mul init: %init) applies stablehlo.maximum across dimensions = [0] : (tensor<2xi8>, tensor<i8>) -> tensor<i8>
    return %reduce : tensor<i8>
  }

  func.func @main() {
    %x = stablehlo.constant dense<[0.0, 1.0, 2.0, 3.0]> : tensor<4xf64>
    %max = func.call @reduce_max_constant_init(%x) : (tensor<4xf64>) -> tensor<f64>
    check.expect_eq_const %max, dense<100.0> : tensor<f64>

    %rows = stablehlo.constant dense<[[1.0, 2.0, 3.0], [-4.0, 5.0, 6.0]]> : tensor<2x3xf64>
    %init = stablehlo.constant dense<-5.0> : tensor<f64>
    %three = stablehlo.constant dense<-3.0> : tensor<f64>
    %min = func.call @reduce_min_argument_init(%three, %rows, %init) : (tensor<f64>, tensor<2x3xf64>, tensor<f64>) -> tensor<2xf64>
    check.expect_eq_const %min, dense<[-5.0, -12.0]> : tensor<2xf64>

    %zero = stablehlo.constant dense<0.0> : tensor<f64>
    %min_zero = func.call @reduce_min_argument_init(%zero, %rows, %init) : (tensor<f64>, tensor<2x3xf64>, tensor<f64>) -> tensor<2xf64>
    check.expect_eq_const %min_zero, dense<-5.0> : tensor<2xf64>

    %max_zero = func.call @reduce_max_zero_factor(%x, %init) : (tensor<4xf64>, tensor<f64>) -> tensor<f64>
    check.expect_eq_const %max_zero, dense<0.0> : tensor<f64>

    %empty = stablehlo.constant dense<0.0> : tensor<2x0xf64>
    %none = func.call @reduce_max_no_elements(%zero, %empty, %init) : (tensor<f64>, tensor<2x0xf64>, tensor<f64>) -> tensor<2xf64>
    check.expect_eq_const %none, dense<-5.0> : tensor<2xf64>

    %bytes = stablehlo.constant dense<[1, 100]> : tensor<2xi8>
    %integer = func.call @reduce_max_integer(%bytes) : (tensor<2xi8>) -> tensor<i8>
    check.expect_eq_const %integer, dense<2> : tensor<i8>
    return
  }
}

// CHECK-LABEL: func.func @reduce_max_mul_exp_scalar
// CHECK-SAME: (%[[ARG0:.+]]: tensor<f64>, %[[ARG1:.+]]: tensor<64x64xf64>)
// CHECK: %[[CST:.+]] = stablehlo.constant
// CHECK: %[[EXP:.+]] = stablehlo.exponential %[[ARG0]]
// CHECK: %[[REDUCE:.+]] = stablehlo.reduce(%[[ARG1]] init: %[[CST]]) applies stablehlo.maximum across dimensions = [0, 1]
// CHECK: %[[MUL:.+]] = stablehlo.multiply %[[REDUCE]], %[[EXP]]
// CHECK: return %[[MUL]]

// CHECK-LABEL: func.func @reduce_min_mul_exp_scalar
// CHECK-SAME: (%[[ARG0:.+]]: tensor<f64>, %[[ARG1:.+]]: tensor<64x64xf64>)
// CHECK: %[[CST:.+]] = stablehlo.constant
// CHECK: %[[EXP:.+]] = stablehlo.exponential %[[ARG0]]
// CHECK: %[[REDUCE:.+]] = stablehlo.reduce(%[[ARG1]] init: %[[CST]]) applies stablehlo.minimum across dimensions = [0, 1]
// CHECK: %[[MUL:.+]] = stablehlo.multiply %[[REDUCE]], %[[EXP]]
// CHECK: return %[[MUL]]

// CHECK-LABEL: func.func @reduce_max_mul_scalar_lhs
// CHECK-SAME: (%[[ARG0:.+]]: tensor<f64>, %[[ARG1:.+]]: tensor<32xf64>)
// CHECK: %[[CST:.+]] = stablehlo.constant
// CHECK: %[[EXP:.+]] = stablehlo.exponential %[[ARG0]]
// CHECK: %[[REDUCE:.+]] = stablehlo.reduce(%[[ARG1]] init: %[[CST]]) applies stablehlo.maximum across dimensions = [0]
// CHECK: %[[MUL:.+]] = stablehlo.multiply %[[REDUCE]], %[[EXP]]
// CHECK: return %[[MUL]]

// CHECK-LABEL: func.func @reduce_max_mul_no_guarantee
// Should NOT be transformed - still has multiply before reduce
// CHECK: stablehlo.multiply
// CHECK: stablehlo.reduce

// CHECK-LABEL: func.func @reduce_max_constant_init
// CHECK-SAME: (%[[ARG0:.+]]: tensor<4xf64>)
// CHECK-DAG: %[[INIT:.+]] = stablehlo.constant dense<1.000000e+02> : tensor<f64>
// CHECK-DAG: %[[TWO:.+]] = stablehlo.constant dense<2.000000e+00> : tensor<f64>
// CHECK-DAG: %[[INF:.+]] = stablehlo.constant dense<0xFFF0000000000000> : tensor<f64>
// CHECK: %[[REDUCE:.+]] = stablehlo.reduce(%[[ARG0]] init: %[[INF]]) applies stablehlo.maximum across dimensions = [0]
// CHECK: %[[MUL:.+]] = stablehlo.multiply %[[REDUCE]], %[[TWO]]
// CHECK: %[[MAX:.+]] = stablehlo.maximum %[[INIT]], %[[MUL]]
// CHECK: return %[[MAX]]

// CHECK-LABEL: func.func @reduce_min_argument_init
// CHECK-SAME: (%[[ARG0:.+]]: tensor<f64>, %[[ARG1:.+]]: tensor<2x3xf64>, %[[INIT:.+]]: tensor<f64>)
// CHECK: %[[INF:.+]] = stablehlo.constant dense<0x7FF0000000000000> : tensor<f64>
// CHECK: %[[ABS:.+]] = stablehlo.abs %[[ARG0]]
// CHECK: %[[REDUCE:.+]] = stablehlo.reduce(%[[ARG1]] init: %[[INF]]) applies stablehlo.minimum across dimensions = [1]
// CHECK: %[[FACTOR:.+]] = stablehlo.broadcast_in_dim %[[ABS]], dims = []
// CHECK: %[[MUL:.+]] = stablehlo.multiply %[[REDUCE]], %[[FACTOR]]
// CHECK: %[[BCAST:.+]] = stablehlo.broadcast_in_dim %[[INIT]], dims = []
// CHECK: %[[MIN:.+]] = stablehlo.minimum %[[BCAST]], %[[MUL]]
// CHECK: return %[[MIN]]

// CHECK-LABEL: func.func @reduce_max_zero_factor
// CHECK-SAME: (%{{.+}}: tensor<4xf64>, %[[INIT:.+]]: tensor<f64>)
// CHECK: stablehlo.reduce(%{{.+}} init: %[[INIT]])

// CHECK-LABEL: func.func @reduce_max_integer
// CHECK: %[[MUL:.+]] = stablehlo.multiply
// CHECK: stablehlo.reduce(%[[MUL]] init:

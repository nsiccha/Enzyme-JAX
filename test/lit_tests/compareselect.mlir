// RUN: enzymexlamlir-opt --enzyme-hlo-opt %s | FileCheck %s
// RUN: enzymexlamlir-opt --enzyme-hlo-generate-td="patterns=compare_select_simplify" --transform-interpreter --enzyme-hlo-remove-transform %s | FileCheck %s

// Even a comparison with zero must retain which arm wins a tie. The arms
// can also differ in the sign of zero or in whether the result is NaN.

func.func @case1(%arg0: tensor<f64>) -> tensor<f64> {
    %cst = stablehlo.constant dense<0.000000e+00> : tensor<f64>
    %0 = stablehlo.compare  LT, %arg0, %cst : (tensor<f64>, tensor<f64>) -> tensor<i1>
    %1 = stablehlo.select %0, %cst, %arg0 : tensor<i1>, tensor<f64>
    return %1 : tensor<f64>
}

// CHECK:  func.func @case1(%arg0: tensor<f64>) -> tensor<f64> {
// CHECK-NEXT:    %cst = stablehlo.constant dense<0.000000e+00> : tensor<f64>
// CHECK-NEXT:    %0 = stablehlo.compare LT, %arg0, %cst
// CHECK-NEXT:    %1 = stablehlo.select %0, %cst, %arg0 : tensor<i1>, tensor<f64>
// CHECK-NEXT:    return %1 : tensor<f64>
// CHECK-NEXT:  }

func.func @case2(%arg0: tensor<f64>) -> tensor<f64> {
    %cst = stablehlo.constant dense<0.000000e+00> : tensor<f64>
    %0 = stablehlo.compare LE, %arg0, %cst : (tensor<f64>, tensor<f64>) -> tensor<i1>
    %1 = stablehlo.select %0, %cst, %arg0 : tensor<i1>, tensor<f64>
    return %1 : tensor<f64>
}

// CHECK:  func.func @case2(%arg0: tensor<f64>) -> tensor<f64> {
// CHECK-NEXT:    %cst = stablehlo.constant dense<0.000000e+00> : tensor<f64>
// CHECK-NEXT:    %0 = stablehlo.compare LE, %arg0, %cst
// CHECK-NEXT:    %1 = stablehlo.select %0, %cst, %arg0 : tensor<i1>, tensor<f64>
// CHECK-NEXT:    return %1 : tensor<f64>
// CHECK-NEXT:  }

func.func @case3(%arg0: tensor<f64>) -> tensor<f64> {
    %cst = stablehlo.constant dense<0.000000e+00> : tensor<f64>
    %0 = stablehlo.compare LT, %arg0, %cst : (tensor<f64>, tensor<f64>) -> tensor<i1>
    %1 = stablehlo.select %0, %arg0, %cst : tensor<i1>, tensor<f64>
    return %1 : tensor<f64>
}

// CHECK:  func.func @case3(%arg0: tensor<f64>) -> tensor<f64> {
// CHECK-NEXT:    %cst = stablehlo.constant dense<0.000000e+00> : tensor<f64>
// CHECK-NEXT:    %0 = stablehlo.compare LT, %arg0, %cst
// CHECK-NEXT:    %1 = stablehlo.select %0, %arg0, %cst : tensor<i1>, tensor<f64>
// CHECK-NEXT:    return %1 : tensor<f64>
// CHECK-NEXT:  }

func.func @case4(%arg0: tensor<f64>) -> tensor<f64> {
    %cst = stablehlo.constant dense<0.000000e+00> : tensor<f64>
    %0 = stablehlo.compare LE, %arg0, %cst : (tensor<f64>, tensor<f64>) -> tensor<i1>
    %1 = stablehlo.select %0, %arg0, %cst : tensor<i1>, tensor<f64>
    return %1 : tensor<f64>
}

// CHECK:  func.func @case4(%arg0: tensor<f64>) -> tensor<f64> {
// CHECK-NEXT:    %cst = stablehlo.constant dense<0.000000e+00> : tensor<f64>
// CHECK-NEXT:    %0 = stablehlo.compare LE, %arg0, %cst
// CHECK-NEXT:    %1 = stablehlo.select %0, %arg0, %cst : tensor<i1>, tensor<f64>
// CHECK-NEXT:    return %1 : tensor<f64>
// CHECK-NEXT:  }

func.func @case5(%arg0: tensor<f64>) -> tensor<f64> {
    %cst = stablehlo.constant dense<0.000000e+00> : tensor<f64>
    %0 = stablehlo.compare GT, %arg0, %cst : (tensor<f64>, tensor<f64>) -> tensor<i1>
    %1 = stablehlo.select %0, %cst, %arg0 : tensor<i1>, tensor<f64>
    return %1 : tensor<f64>
}

// CHECK:  func.func @case5(%arg0: tensor<f64>) -> tensor<f64> {
// CHECK-NEXT:    %cst = stablehlo.constant dense<0.000000e+00> : tensor<f64>
// CHECK-NEXT:    %0 = stablehlo.compare GT, %arg0, %cst
// CHECK-NEXT:    %1 = stablehlo.select %0, %cst, %arg0 : tensor<i1>, tensor<f64>
// CHECK-NEXT:    return %1 : tensor<f64>
// CHECK-NEXT:  }

func.func @case6(%arg0: tensor<f64>) -> tensor<f64> {
    %cst = stablehlo.constant dense<0.000000e+00> : tensor<f64>
    %0 = stablehlo.compare GE, %arg0, %cst : (tensor<f64>, tensor<f64>) -> tensor<i1>
    %1 = stablehlo.select %0, %cst, %arg0 : tensor<i1>, tensor<f64>
    return %1 : tensor<f64>
}

// CHECK:  func.func @case6(%arg0: tensor<f64>) -> tensor<f64> {
// CHECK-NEXT:    %cst = stablehlo.constant dense<0.000000e+00> : tensor<f64>
// CHECK-NEXT:    %0 = stablehlo.compare GE, %arg0, %cst
// CHECK-NEXT:    %1 = stablehlo.select %0, %cst, %arg0 : tensor<i1>, tensor<f64>
// CHECK-NEXT:    return %1 : tensor<f64>
// CHECK-NEXT:  }

func.func @case7(%arg0: tensor<f64>) -> tensor<f64> {
    %cst = stablehlo.constant dense<0.000000e+00> : tensor<f64>
    %0 = stablehlo.compare GT, %arg0, %cst : (tensor<f64>, tensor<f64>) -> tensor<i1>
    %1 = stablehlo.select %0, %arg0, %cst : tensor<i1>, tensor<f64>
    return %1 : tensor<f64>
}

// CHECK:  func.func @case7(%arg0: tensor<f64>) -> tensor<f64> {
// CHECK-NEXT:    %cst = stablehlo.constant dense<0.000000e+00> : tensor<f64>
// CHECK-NEXT:    %0 = stablehlo.compare GT, %arg0, %cst
// CHECK-NEXT:    %1 = stablehlo.select %0, %arg0, %cst : tensor<i1>, tensor<f64>
// CHECK-NEXT:    return %1 : tensor<f64>
// CHECK-NEXT:  }

func.func @case8(%arg0: tensor<f64>) -> tensor<f64> {
    %cst = stablehlo.constant dense<0.000000e+00> : tensor<f64>
    %0 = stablehlo.compare GE, %arg0, %cst : (tensor<f64>, tensor<f64>) -> tensor<i1>
    %1 = stablehlo.select %0, %arg0, %cst : tensor<i1>, tensor<f64>
    return %1 : tensor<f64>
}

// CHECK:  func.func @case8(%arg0: tensor<f64>) -> tensor<f64> {
// CHECK-NEXT:    %cst = stablehlo.constant dense<0.000000e+00> : tensor<f64>
// CHECK-NEXT:    %0 = stablehlo.compare GE, %arg0, %cst
// CHECK-NEXT:    %1 = stablehlo.select %0, %arg0, %cst : tensor<i1>, tensor<f64>
// CHECK-NEXT:    return %1 : tensor<f64>
// CHECK-NEXT:  }

// Matching integer orders still fold.
// CHECK-LABEL: func.func @signed_min
// CHECK-NEXT:    %0 = stablehlo.minimum %arg0, %arg1
// CHECK-NEXT:    return %0
func.func @signed_min(%a: tensor<i32>, %b: tensor<i32>) -> tensor<i32> {
  %lt = stablehlo.compare LT, %a, %b : (tensor<i32>, tensor<i32>) -> tensor<i1>
  %r = stablehlo.select %lt, %a, %b : tensor<i1>, tensor<i32>
  return %r : tensor<i32>
}

// CHECK-LABEL: func.func @unsigned_max
// CHECK-NEXT:    %0 = stablehlo.maximum %arg1, %arg0
// CHECK-NEXT:    return %0
func.func @unsigned_max(%a: tensor<2xui32>, %b: tensor<2xui32>) -> tensor<2xui32> {
  %le = stablehlo.compare LE, %a, %b, UNSIGNED : (tensor<2xui32>, tensor<2xui32>) -> tensor<2xi1>
  %r = stablehlo.select %le, %b, %a : tensor<2xi1>, tensor<2xui32>
  return %r : tensor<2xui32>
}

// An unsigned comparison on i32 disagrees with signed minimum.
// CHECK-LABEL: func.func @mismatched_order
// CHECK:         stablehlo.select
func.func @mismatched_order(%a: tensor<i32>, %b: tensor<i32>) -> tensor<i32> {
  %lt = stablehlo.compare LT, %a, %b, UNSIGNED : (tensor<i32>, tensor<i32>) -> tensor<i1>
  %r = stablehlo.select %lt, %a, %b : tensor<i1>, tensor<i32>
  return %r : tensor<i32>
}

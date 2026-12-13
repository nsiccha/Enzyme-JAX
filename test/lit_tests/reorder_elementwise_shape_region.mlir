// RUN: enzymexlamlir-opt --pass-pipeline="builtin.module(enzyme-hlo-generate-td{patterns=reorder_elementwise_and_shape_op<16>},transform-interpreter,enzyme-hlo-remove-transform)" %s | FileCheck %s
// RUN: enzymexlamlir-opt --pass-pipeline="builtin.module(enzyme-hlo-generate-td{patterns=reorder_elementwise_and_shape_op<16>;if_to_select<1>},transform-interpreter,enzyme-hlo-remove-transform)" %s | FileCheck %s --check-prefix=SELECT

// reorder_elementwise_and_shape_op moves an elementwise op to the shape op
// that defines its operand. It must not do so when the shape op is defined
// outside the elementwise op's block: the log would leave the branch or loop
// body and run when the branch is not taken or the loop runs zero times.

// The log stays in the true branch, so if_to_select has no value to select.
func.func @branch(%pred: tensor<i1>, %x: tensor<1xf64>) -> tensor<f64> {
  %zero = stablehlo.constant dense<0.000000e+00> : tensor<f64>
  %r = stablehlo.reshape %x : (tensor<1xf64>) -> tensor<f64>
  %0 = "stablehlo.if"(%pred) ({
    %l = stablehlo.log %r : tensor<f64>
    stablehlo.return %l : tensor<f64>
  }, {
    stablehlo.return %zero : tensor<f64>
  }) : (tensor<i1>) -> tensor<f64>
  return %0 : tensor<f64>
}

// CHECK-LABEL: func.func @branch(
// CHECK:         %[[R:.+]] = stablehlo.reshape %{{.+}} : (tensor<1xf64>) -> tensor<f64>
// CHECK-NEXT:    "stablehlo.if"
// CHECK-NEXT:      stablehlo.log %[[R]] : tensor<f64>

// SELECT-LABEL: func.func @branch(
// SELECT:         "stablehlo.if"
// SELECT-NEXT:      stablehlo.log
// SELECT-NOT:     stablehlo.select

// The log of a loop-invariant value stays in the loop body.
func.func @loop(%x: tensor<1xf64>, %n: tensor<i64>) -> tensor<f64> {
  %c0 = stablehlo.constant dense<0> : tensor<i64>
  %c1 = stablehlo.constant dense<1> : tensor<i64>
  %zero = stablehlo.constant dense<0.000000e+00> : tensor<f64>
  %r = stablehlo.reshape %x : (tensor<1xf64>) -> tensor<f64>
  %0:2 = stablehlo.while(%i = %c0, %acc = %zero) : tensor<i64>, tensor<f64>
  cond {
    %c = stablehlo.compare LT, %i, %n : (tensor<i64>, tensor<i64>) -> tensor<i1>
    stablehlo.return %c : tensor<i1>
  } do {
    %next = stablehlo.add %i, %c1 : tensor<i64>
    %l = stablehlo.log %r : tensor<f64>
    %sum = stablehlo.add %acc, %l : tensor<f64>
    stablehlo.return %next, %sum : tensor<i64>, tensor<f64>
  }
  return %0#1 : tensor<f64>
}

// CHECK-LABEL: func.func @loop(
// CHECK:         %[[R:.+]] = stablehlo.reshape %{{.+}} : (tensor<1xf64>) -> tensor<f64>
// CHECK-NEXT:    stablehlo.while
// CHECK:         } do {
// CHECK:           stablehlo.log %[[R]] : tensor<f64>

// Within one block the reorder still applies.
func.func @same_block(%x: tensor<1xf64>) -> tensor<f64> {
  %r = stablehlo.reshape %x : (tensor<1xf64>) -> tensor<f64>
  %l = stablehlo.log %r : tensor<f64>
  return %l : tensor<f64>
}

// CHECK-LABEL: func.func @same_block(
// CHECK-SAME:    %[[X:.+]]: tensor<1xf64>)
// CHECK-NEXT:    %[[L:.+]] = stablehlo.log %[[X]] : tensor<1xf64>
// CHECK-NEXT:    %[[R:.+]] = stablehlo.reshape %[[L]] : (tensor<1xf64>) -> tensor<f64>
// CHECK-NEXT:    return %[[R]]

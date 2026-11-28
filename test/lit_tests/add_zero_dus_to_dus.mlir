// RUN: enzymexlamlir-opt %s --enzyme-hlo-generate-td=patterns=add_zero_dus_to_dus --transform-interpreter --enzyme-hlo-remove-transform | FileCheck %s
// RUN: enzymexlamlir-opt %s --enzyme-hlo-generate-td=patterns=add_zero_dus_to_dus --transform-interpreter --enzyme-hlo-remove-transform | stablehlo-translate - --interpret --allow-unregistered-dialect
// RUN: stablehlo-translate --interpret --allow-unregistered-dialect %s

// Adding a dynamic_update_slice of zeros only changes the window the update
// covers, so the full-size add becomes a read-modify-write of that window.
func.func @window(%acc: tensor<8xf32>, %v: tensor<2xf32>, %i: tensor<i64>) -> tensor<8xf32> {
  %zero = stablehlo.constant dense<0.000000e+00> : tensor<8xf32>
  %d = stablehlo.dynamic_update_slice %zero, %v, %i : (tensor<8xf32>, tensor<2xf32>, tensor<i64>) -> tensor<8xf32>
  %r = stablehlo.add %acc, %d : tensor<8xf32>
  return %r : tensor<8xf32>
}
// CHECK-LABEL: func.func @window
// CHECK-NEXT: %[[W:.+]] = stablehlo.dynamic_slice %arg0, %arg2, sizes = [2] : (tensor<8xf32>, tensor<i64>) -> tensor<2xf32>
// CHECK-NEXT: %[[S:.+]] = stablehlo.add %[[W]], %arg1 : tensor<2xf32>
// CHECK-NEXT: %[[R:.+]] = stablehlo.dynamic_update_slice %arg0, %[[S]], %arg2 : (tensor<8xf32>, tensor<2xf32>, tensor<i64>) -> tensor<8xf32>
// CHECK-NEXT: return %[[R]]

// The same with the summands swapped, in two dimensions.
func.func @swapped_2d(%acc: tensor<8x4xf32>, %v: tensor<1x4xf32>, %i: tensor<i32>) -> tensor<8x4xf32> {
  %c0 = stablehlo.constant dense<0> : tensor<i32>
  %zero = stablehlo.constant dense<0.000000e+00> : tensor<8x4xf32>
  %d = stablehlo.dynamic_update_slice %zero, %v, %i, %c0 : (tensor<8x4xf32>, tensor<1x4xf32>, tensor<i32>, tensor<i32>) -> tensor<8x4xf32>
  %r = stablehlo.add %d, %acc : tensor<8x4xf32>
  return %r : tensor<8x4xf32>
}
// CHECK-LABEL: func.func @swapped_2d
// CHECK: %[[W:.+]] = stablehlo.dynamic_slice %arg0, %arg2, %{{.+}}, sizes = [1, 4] : (tensor<8x4xf32>, tensor<i32>, tensor<i32>) -> tensor<1x4xf32>
// CHECK-NEXT: %[[S:.+]] = stablehlo.add %[[W]], %arg1 : tensor<1x4xf32>
// CHECK-NEXT: %[[R:.+]] = stablehlo.dynamic_update_slice %arg0, %[[S]], %arg2, %{{.+}} : (tensor<8x4xf32>, tensor<1x4xf32>, tensor<i32>, tensor<i32>) -> tensor<8x4xf32>
// CHECK-NEXT: return %[[R]]

// The shape reverse mode gives the adjoint of x[i] in a counted loop: the
// shadow of x starts from a non-zero value and the index is read back from a
// tape, so nothing is known about it. Each trip must touch one element of the
// shadow, not add a full-size tensor to it.
func.func @reverse_loop(%init: tensor<8xf64>, %tape: tensor<5xi32>, %dy: tensor<5xf64>) -> tensor<8xf64> {
  %c0 = stablehlo.constant dense<0> : tensor<i64>
  %c1 = stablehlo.constant dense<1> : tensor<i64>
  %c4 = stablehlo.constant dense<4> : tensor<i64>
  %c5 = stablehlo.constant dense<5> : tensor<i64>
  %zero = stablehlo.constant dense<0.000000e+00> : tensor<8xf64>
  %w:2 = stablehlo.while(%iv = %c0, %acc = %init) : tensor<i64>, tensor<8xf64>
   cond {
    %p = stablehlo.compare LT, %iv, %c5 : (tensor<i64>, tensor<i64>) -> tensor<i1>
    stablehlo.return %p : tensor<i1>
  } do {
    %k = stablehlo.subtract %c4, %iv : tensor<i64>
    %t = stablehlo.dynamic_slice %tape, %k, sizes = [1] : (tensor<5xi32>, tensor<i64>) -> tensor<1xi32>
    %idx = stablehlo.reshape %t : (tensor<1xi32>) -> tensor<i32>
    %g = stablehlo.dynamic_slice %dy, %k, sizes = [1] : (tensor<5xf64>, tensor<i64>) -> tensor<1xf64>
    %d = stablehlo.dynamic_update_slice %zero, %g, %idx : (tensor<8xf64>, tensor<1xf64>, tensor<i32>) -> tensor<8xf64>
    %nacc = stablehlo.add %acc, %d : tensor<8xf64>
    %next = stablehlo.add %iv, %c1 : tensor<i64>
    stablehlo.return %next, %nacc : tensor<i64>, tensor<8xf64>
  }
  return %w#1 : tensor<8xf64>
}
// CHECK-LABEL: func.func @reverse_loop
// CHECK: stablehlo.while
// CHECK: %[[W:.+]] = stablehlo.dynamic_slice %iterArg{{[_0-9]*}}, %[[IDX:.+]], sizes = [1] : (tensor<8xf64>, tensor<i32>) -> tensor<1xf64>
// CHECK-NEXT: %[[S:.+]] = stablehlo.add %[[W]], %{{.+}} : tensor<1xf64>
// CHECK-NEXT: %[[N:.+]] = stablehlo.dynamic_update_slice %iterArg{{[_0-9]*}}, %[[S]], %[[IDX]] : (tensor<8xf64>, tensor<1xf64>, tensor<i32>) -> tensor<8xf64>
// CHECK-NOT: stablehlo.add %{{.+}}, %{{.+}} : tensor<8xf64>
// CHECK: stablehlo.return %{{.+}}, %[[N]]

// An update of the full shape leaves no window: unchanged.
func.func @full_update(%acc: tensor<4xf32>, %v: tensor<4xf32>, %i: tensor<i64>) -> tensor<4xf32> {
  %zero = stablehlo.constant dense<0.000000e+00> : tensor<4xf32>
  %d = stablehlo.dynamic_update_slice %zero, %v, %i : (tensor<4xf32>, tensor<4xf32>, tensor<i64>) -> tensor<4xf32>
  %r = stablehlo.add %acc, %d : tensor<4xf32>
  return %r : tensor<4xf32>
}
// CHECK-LABEL: func.func @full_update
// CHECK-NOT: stablehlo.dynamic_slice
// CHECK: stablehlo.add %arg0, %{{.+}} : tensor<4xf32>
// CHECK-NOT: stablehlo.dynamic_slice
// CHECK: return

// The updated tensor is not zero, so the add changes every element: unchanged.
func.func @nonzero_operand(%acc: tensor<8xf32>, %b: tensor<8xf32>, %v: tensor<2xf32>, %i: tensor<i64>) -> tensor<8xf32> {
  %d = stablehlo.dynamic_update_slice %b, %v, %i : (tensor<8xf32>, tensor<2xf32>, tensor<i64>) -> tensor<8xf32>
  %r = stablehlo.add %acc, %d : tensor<8xf32>
  return %r : tensor<8xf32>
}
// CHECK-LABEL: func.func @nonzero_operand
// CHECK-NOT: stablehlo.dynamic_slice
// CHECK: %[[D:.+]] = stablehlo.dynamic_update_slice %arg1, %arg2, %arg3
// CHECK-NEXT: stablehlo.add %arg0, %[[D]] : tensor<8xf32>
// CHECK-NOT: stablehlo.dynamic_slice
// CHECK: return

// Values before and after the rewrite, including a start index past the end
// and a negative one (both clamped), and a tape that hits one element twice.
func.func @main() {
  %acc = stablehlo.constant dense<[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]> : tensor<8xf32>
  %v = stablehlo.constant dense<[10.0, 20.0]> : tensor<2xf32>
  %i3 = stablehlo.constant dense<3> : tensor<i64>
  %i7 = stablehlo.constant dense<7> : tensor<i64>
  %im = stablehlo.constant dense<-2> : tensor<i64>
  %r1 = func.call @window(%acc, %v, %i3) : (tensor<8xf32>, tensor<2xf32>, tensor<i64>) -> tensor<8xf32>
  %e1 = stablehlo.constant dense<[1.0, 2.0, 3.0, 14.0, 25.0, 6.0, 7.0, 8.0]> : tensor<8xf32>
  check.expect_eq %r1, %e1 : tensor<8xf32>
  %r2 = func.call @window(%acc, %v, %i7) : (tensor<8xf32>, tensor<2xf32>, tensor<i64>) -> tensor<8xf32>
  %e2 = stablehlo.constant dense<[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 17.0, 28.0]> : tensor<8xf32>
  check.expect_eq %r2, %e2 : tensor<8xf32>
  %r3 = func.call @window(%acc, %v, %im) : (tensor<8xf32>, tensor<2xf32>, tensor<i64>) -> tensor<8xf32>
  %e3 = stablehlo.constant dense<[11.0, 22.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]> : tensor<8xf32>
  check.expect_eq %r3, %e3 : tensor<8xf32>

  %acc2 = stablehlo.constant dense<1.0> : tensor<8x4xf32>
  %v2 = stablehlo.constant dense<[[1.0, 2.0, 3.0, 4.0]]> : tensor<1x4xf32>
  %j = stablehlo.constant dense<9> : tensor<i32>
  %r4 = func.call @swapped_2d(%acc2, %v2, %j) : (tensor<8x4xf32>, tensor<1x4xf32>, tensor<i32>) -> tensor<8x4xf32>
  %e4 = stablehlo.constant dense<[[1.0, 1.0, 1.0, 1.0], [1.0, 1.0, 1.0, 1.0], [1.0, 1.0, 1.0, 1.0], [1.0, 1.0, 1.0, 1.0], [1.0, 1.0, 1.0, 1.0], [1.0, 1.0, 1.0, 1.0], [1.0, 1.0, 1.0, 1.0], [2.0, 3.0, 4.0, 5.0]]> : tensor<8x4xf32>
  check.expect_eq %r4, %e4 : tensor<8x4xf32>

  %init = stablehlo.constant dense<[0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5]> : tensor<8xf64>
  %tape = stablehlo.constant dense<[6, 1, 6, 3, 12]> : tensor<5xi32>
  %dy = stablehlo.constant dense<[1.0, 2.0, 4.0, 8.0, 16.0]> : tensor<5xf64>
  %r5 = func.call @reverse_loop(%init, %tape, %dy) : (tensor<8xf64>, tensor<5xi32>, tensor<5xf64>) -> tensor<8xf64>
  %e5 = stablehlo.constant dense<[0.5, 2.5, 0.5, 8.5, 0.5, 0.5, 5.5, 16.5]> : tensor<8xf64>
  check.expect_eq %r5, %e5 : tensor<8xf64>
  return
}

// RUN: enzymexlamlir-opt %s --enzyme-hlo-generate-td="patterns=compare_op_canon;compare_mul;compare_negate_const_simplify;compare_subtract_const_simplify;abs_positive_simplify;convert_iota_simplify;convert_convert_int" --transform-interpreter --enzyme-hlo-remove-transform | stablehlo-translate - --interpret --allow-unregistered-dialect
// RUN: enzymexlamlir-opt %s --enzyme-hlo-opt | stablehlo-translate - --interpret --allow-unregistered-dialect
// RUN: stablehlo-translate --interpret --allow-unregistered-dialect %s

func.func @main() {
  %u8 = stablehlo.iota dim = 0 : tensor<2xui8>
  %one = stablehlo.constant dense<1> : tensor<2xui8>
  %two = stablehlo.constant dense<2> : tensor<2xui8>
  %sub = stablehlo.subtract %one, %u8 : tensor<2xui8>
  %sub_gt = stablehlo.compare GT, %sub, %two, UNSIGNED : (tensor<2xui8>, tensor<2xui8>) -> tensor<2xi1>
  check.expect_eq_const %sub_gt, dense<false> : tensor<2xi1>
  %sub_eq = stablehlo.compare EQ, %sub, %one, UNSIGNED : (tensor<2xui8>, tensor<2xui8>) -> tensor<2xi1>
  check.expect_eq_const %sub_eq, dense<[true, false]> : tensor<2xi1>

  %f32 = stablehlo.constant dense<[1.0e-20, 1.0]> : tensor<2xf32>
  %one_f32 = stablehlo.constant dense<1.0> : tensor<2xf32>
  %sine = stablehlo.sine %f32 : tensor<2xf32>
  %sub_f32 = stablehlo.subtract %one_f32, %sine : tensor<2xf32>
  %lt_f32 = stablehlo.compare LT, %sub_f32, %one_f32, FLOAT : (tensor<2xf32>, tensor<2xf32>) -> tensor<2xi1>
  check.expect_eq_const %lt_f32, dense<[false, true]> : tensor<2xi1>

  %u32 = stablehlo.iota dim = 0 : tensor<3xui32>
  %six = stablehlo.constant dense<6> : tensor<3xui32>
  %neg = stablehlo.negate %u32 : tensor<3xui32>
  %neg_lt = stablehlo.compare LT, %neg, %six, UNSIGNED : (tensor<3xui32>, tensor<3xui32>) -> tensor<3xi1>
  check.expect_eq_const %neg_lt, dense<[true, false, false]> : tensor<3xi1>

  %i8 = stablehlo.iota dim = 0 : tensor<3xi8>
  %zero = stablehlo.constant dense<0> : tensor<3xi8>
  %hundred = stablehlo.constant dense<100> : tensor<3xi8>
  %mul = stablehlo.multiply %i8, %hundred : tensor<3xi8>
  %mul_lt = stablehlo.compare LT, %mul, %zero, SIGNED : (tensor<3xi8>, tensor<3xi8>) -> tensor<3xi1>
  check.expect_eq_const %mul_lt, dense<[false, false, true]> : tensor<3xi1>

  %c127 = stablehlo.constant dense<127> : tensor<3xi8>
  %minus_28 = stablehlo.constant dense<-28> : tensor<3xi8>
  %add = stablehlo.add %i8, %c127 : tensor<3xi8>
  %add_lt = stablehlo.compare LT, %add, %minus_28, SIGNED : (tensor<3xi8>, tensor<3xi8>) -> tensor<3xi1>
  check.expect_eq_const %add_lt, dense<[false, true, true]> : tensor<3xi1>

  // The iota wraps around in ui8 but not in ui32.
  %long = stablehlo.iota dim = 0 : tensor<300xui8>
  %convert = stablehlo.convert %long : (tensor<300xui8>) -> tensor<300xui32>
  %init = stablehlo.constant dense<0> : tensor<ui32>
  %max = stablehlo.reduce(%convert init: %init) applies stablehlo.maximum across dimensions = [0] : (tensor<300xui32>, tensor<ui32>) -> tensor<ui32>
  check.expect_eq_const %max, dense<255> : tensor<ui32>

  // The first convert turns -1 into 255.
  %neg_i8 = stablehlo.negate %i8 : tensor<3xi8>
  %ui8 = stablehlo.convert %neg_i8 : (tensor<3xi8>) -> tensor<3xui8>
  %ui32 = stablehlo.convert %ui8 : (tensor<3xui8>) -> tensor<3xui32>
  check.expect_eq_const %ui32, dense<[0, 255, 254]> : tensor<3xui32>

  // The upper bound is the result when it is less than the lower bound.
  %i32 = stablehlo.iota dim = 0 : tensor<3xi32>
  %low = stablehlo.constant dense<5> : tensor<3xi32>
  %high = stablehlo.constant dense<-1> : tensor<3xi32>
  %clamp = stablehlo.clamp %low, %i32, %high : tensor<3xi32>
  %abs = stablehlo.abs %clamp : tensor<3xi32>
  check.expect_eq_const %abs, dense<1> : tensor<3xi32>
  return
}

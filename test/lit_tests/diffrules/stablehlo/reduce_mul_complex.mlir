// RUN: enzymexlamlir-opt %s --enzyme-wrap="infn=prod outfn= argTys=enzyme_active,enzyme_active retTys=enzyme_active mode=ReverseModeCombined" --arith-raise --canonicalize --remove-unnecessary-enzyme-ops --arith-raise --enzyme-hlo-opt --cse --verify-each=0 | FileCheck %s
// RUN: enzymexlamlir-opt %s --enzyme --arith-raise --canonicalize --remove-unnecessary-enzyme-ops --arith-raise --chlo-legalize-to-stablehlo --enzyme-hlo-opt --verify-each=0 | stablehlo-translate - --interpret --allow-unregistered-dialect

func.func @prod(%a: tensor<2xcomplex<f32>>, %init: tensor<complex<f32>>) -> tensor<complex<f32>> {
  %0 = stablehlo.reduce(%a init: %init) applies stablehlo.multiply across dimensions = [0] : (tensor<2xcomplex<f32>>, tensor<complex<f32>>) -> tensor<complex<f32>>
  return %0 : tensor<complex<f32>>
}

// CHECK:  func.func @prod(%arg0: tensor<2xcomplex<f32>>, %arg1: tensor<complex<f32>>, %arg2: tensor<complex<f32>>) -> (tensor<2xcomplex<f32>>, tensor<complex<f32>>) {
// CHECK-NEXT:    %cst = stablehlo.constant dense<(1.000000e+00,0.000000e+00)> : tensor<complex<f32>>
// CHECK-NEXT:    %cst_0 = stablehlo.constant dense<(1.000000e+00,0.000000e+00)> : tensor<2xcomplex<f32>>
// CHECK-NEXT:    %c = stablehlo.constant dense<0> : tensor<i32>
// CHECK-NEXT:    %c_1 = stablehlo.constant dense<0> : tensor<2xi32>
// CHECK-NEXT:    %c_2 = stablehlo.constant dense<1> : tensor<2xi32>
// CHECK-NEXT:    %cst_3 = stablehlo.constant dense<(0.000000e+00,0.000000e+00)> : tensor<2xcomplex<f32>>
// CHECK-NEXT:    %0 = stablehlo.compare EQ, %arg0, %cst_3 : (tensor<2xcomplex<f32>>, tensor<2xcomplex<f32>>) -> tensor<2xi1>
// CHECK-NEXT:    %1 = stablehlo.select %0, %cst_0, %arg0 : tensor<2xi1>, tensor<2xcomplex<f32>>
// CHECK-NEXT:    %2 = stablehlo.select %0, %c_2, %c_1 : tensor<2xi1>, tensor<2xi32>
// CHECK-NEXT:    %3:2 = stablehlo.reduce(%1 init: %cst), (%2 init: %c) across dimensions = [0] {enzymexla.complex_is_purely_real = [#enzymexla.guaranteed<NOTGUARANTEED>, #enzymexla.guaranteed<UNKNOWN>]} : (tensor<2xcomplex<f32>>, tensor<2xi32>, tensor<complex<f32>>, tensor<i32>) -> (tensor<complex<f32>>, tensor<i32>)
// CHECK-NEXT:     reducer(%arg3: tensor<complex<f32>>, %arg5: tensor<complex<f32>>) (%arg4: tensor<i32>, %arg6: tensor<i32>)  {
// CHECK-NEXT:      %17 = stablehlo.multiply %arg3, %arg5 : tensor<complex<f32>>
// CHECK-NEXT:      %18 = stablehlo.add %arg4, %arg6 : tensor<i32>
// CHECK-NEXT:      stablehlo.return %17, %18 : tensor<complex<f32>>, tensor<i32>
// CHECK-NEXT:    }
// CHECK-NEXT:    %4 = stablehlo.broadcast_in_dim %arg2, dims = [] {enzymexla.complex_is_purely_real = [#enzymexla.guaranteed<NOTGUARANTEED>]} : (tensor<complex<f32>>) -> tensor<2xcomplex<f32>>
// CHECK-NEXT:    %5 = stablehlo.broadcast_in_dim %3#0, dims = [] {enzymexla.complex_is_purely_real = [#enzymexla.guaranteed<NOTGUARANTEED>]} : (tensor<complex<f32>>) -> tensor<2xcomplex<f32>>
// CHECK-NEXT:    %6 = stablehlo.broadcast_in_dim %3#1, dims = [] : (tensor<i32>) -> tensor<2xi32>
// CHECK-NEXT:    %7 = stablehlo.broadcast_in_dim %arg1, dims = [] {enzymexla.complex_is_purely_real = [#enzymexla.guaranteed<NOTGUARANTEED>]} : (tensor<complex<f32>>) -> tensor<2xcomplex<f32>>
// CHECK-NEXT:    %8 = stablehlo.divide %5, %1 : tensor<2xcomplex<f32>>
// CHECK-NEXT:    %9 = stablehlo.compare EQ, %6, %2 : (tensor<2xi32>, tensor<2xi32>) -> tensor<2xi1>
// CHECK-NEXT:    %10 = stablehlo.select %9, %8, %cst_3 : tensor<2xi1>, tensor<2xcomplex<f32>>
// CHECK-NEXT:    %11 = stablehlo.multiply %7, %10 {enzymexla.complex_is_purely_real = [#enzymexla.guaranteed<NOTGUARANTEED>]} : tensor<2xcomplex<f32>>
// CHECK-NEXT:    %12 = chlo.conj %11 : tensor<2xcomplex<f32>> -> tensor<2xcomplex<f32>>
// CHECK-NEXT:    %13 = stablehlo.multiply %4, %12 : tensor<2xcomplex<f32>>
// CHECK-NEXT:    %14 = stablehlo.reduce(%arg0 init: %cst) applies stablehlo.multiply across dimensions = [0] {enzymexla.complex_is_purely_real = [#enzymexla.guaranteed<NOTGUARANTEED>]} : (tensor<2xcomplex<f32>>, tensor<complex<f32>>) -> tensor<complex<f32>>
// CHECK-NEXT:    %15 = chlo.conj %14 {enzymexla.complex_is_purely_real = [#enzymexla.guaranteed<NOTGUARANTEED>]} : tensor<complex<f32>> -> tensor<complex<f32>>
// CHECK-NEXT:    %16 = stablehlo.multiply %15, %arg2 {enzymexla.complex_is_purely_real = [#enzymexla.guaranteed<NOTGUARANTEED>]} : tensor<complex<f32>>
// CHECK-NEXT:    return %13, %16 : tensor<2xcomplex<f32>>, tensor<complex<f32>>
// CHECK-NEXT:  }

func.func @main() {
  %a = stablehlo.constant dense<[(1.0, 2.0), (3.0, -4.0)]> : tensor<2xcomplex<f32>>
  %init = stablehlo.constant dense<(2.0, 1.0)> : tensor<complex<f32>>
  %seed = stablehlo.constant dense<(1.0, 0.0)> : tensor<complex<f32>>

  %rev:3 = enzyme.autodiff @prod(%a, %init, %seed) <{
    activity=[#enzyme.activity<enzyme_active>, #enzyme.activity<enzyme_active>],
    ret_activity=[#enzyme.activity<enzyme_active>]
  }> : (tensor<2xcomplex<f32>>, tensor<complex<f32>>, tensor<complex<f32>>) -> (tensor<complex<f32>>, tensor<2xcomplex<f32>>, tensor<complex<f32>>)

  check.expect_almost_eq_const %rev#0, dense<(20.0, 15.0)> : tensor<complex<f32>>
  check.expect_almost_eq_const %rev#1, dense<[(10.0, 5.0), (0.0, -5.0)]> : tensor<2xcomplex<f32>>
  check.expect_almost_eq_const %rev#2, dense<(11.0, -2.0)> : tensor<complex<f32>>

  func.return
}

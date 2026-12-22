// RUN: enzymexlamlir-opt %s --enzyme-wrap="infn=logistic outfn= retTys=enzyme_dup argTys=enzyme_dup mode=ForwardMode" --enzyme-hlo-opt --cse | FileCheck %s --check-prefix=FORWARD
// RUN: enzymexlamlir-opt %s --enzyme-wrap="infn=logistic outfn= retTys=enzyme_active argTys=enzyme_active mode=ReverseModeCombined" --canonicalize --remove-unnecessary-enzyme-ops --arith-raise --enzyme-hlo-opt --cse | FileCheck %s --check-prefix=REVERSE
// RUN: enzymexlamlir-opt %s --enzyme --canonicalize --remove-unnecessary-enzyme-ops --arith-raise | stablehlo-translate - --interpret

func.func @logistic(%x : tensor<4xf32>) -> tensor<4xf32> {
  %y = stablehlo.logistic %x : (tensor<4xf32>) -> tensor<4xf32>
  func.return %y : tensor<4xf32>
}

// FORWARD:  func.func @logistic(%arg0: tensor<4xf32>, %arg1: tensor<4xf32>) -> (tensor<4xf32>, tensor<4xf32>) {
// FORWARD-NEXT:    %0 = stablehlo.logistic %arg0 : tensor<4xf32>
// FORWARD-NEXT:    %1 = stablehlo.negate %arg0 : tensor<4xf32>
// FORWARD-NEXT:    %2 = stablehlo.logistic %1 : tensor<4xf32>
// FORWARD-NEXT:    %3 = stablehlo.multiply %0, %2 : tensor<4xf32>
// FORWARD-NEXT:    %4 = stablehlo.multiply %arg1, %3 : tensor<4xf32>
// FORWARD-NEXT:    return %0, %4 : tensor<4xf32>, tensor<4xf32>
// FORWARD-NEXT:  }

// REVERSE:  func.func @logistic(%arg0: tensor<4xf32>, %arg1: tensor<4xf32>) -> tensor<4xf32> {
// REVERSE-NEXT:    %0 = stablehlo.logistic %arg0 : tensor<4xf32>
// REVERSE-NEXT:    %1 = stablehlo.negate %arg0 : tensor<4xf32>
// REVERSE-NEXT:    %2 = stablehlo.logistic %1 : tensor<4xf32>
// REVERSE-NEXT:    %3 = stablehlo.multiply %0, %2 : tensor<4xf32>
// REVERSE-NEXT:    %4 = stablehlo.multiply %arg1, %3 : tensor<4xf32>
// REVERSE-NEXT:    return %4 : tensor<4xf32>
// REVERSE-NEXT:  }

// The right tail, where logistic(x) rounds to 1 and its derivative is still
// representable. expect_almost_eq has an absolute tolerance, which a derivative
// of 0 would pass here, so these compare in units in the last place.
func.func @logistic_f64(%x : tensor<5xf64>) -> tensor<5xf64> {
  %y = stablehlo.logistic %x : tensor<5xf64>
  func.return %y : tensor<5xf64>
}

func.func @logistic_f32(%x : tensor<5xf32>) -> tensor<5xf32> {
  %y = stablehlo.logistic %x : tensor<5xf32>
  func.return %y : tensor<5xf32>
}

func.func @main() {
  %input = stablehlo.constant dense<[-1.0, 0.0, 1.0, 10.0]> : tensor<4xf32>
  %output = stablehlo.constant dense<[0.2689414213699951, 0.5, 0.7310585786300049, 0.9999546021312976]> : tensor<4xf32>
  %expected = stablehlo.constant dense<[0.19661193324148166, 0.25, 0.19661193324150486, 4.5395807738167505e-5]> : tensor<4xf32>

  %dinput = stablehlo.constant dense<1.0> : tensor<4xf32>

  // fwd diff
  %fwd_res:2 = enzyme.fwddiff @logistic(%input, %dinput) <{
    activity=[#enzyme.activity<enzyme_dup>],
    ret_activity=[#enzyme.activity<enzyme_dup>]
  }> : (tensor<4xf32>, tensor<4xf32>) -> (tensor<4xf32>, tensor<4xf32>)

  check.expect_almost_eq %fwd_res#0, %output : tensor<4xf32>
  check.expect_almost_eq %fwd_res#1, %expected : tensor<4xf32>

  // rev diff
  %rev_res:2 = enzyme.autodiff @logistic(%input, %dinput) <{
    activity=[#enzyme.activity<enzyme_active>],
    ret_activity=[#enzyme.activity<enzyme_active>]
  }> : (tensor<4xf32>, tensor<4xf32>) -> (tensor<4xf32>, tensor<4xf32>)

  check.expect_almost_eq %rev_res#0, %output : tensor<4xf32>
  check.expect_almost_eq %rev_res#1, %expected : tensor<4xf32>

  %x_f64 = stablehlo.constant dense<[-40.0, 36.0, 37.0, 40.0, 700.0]> : tensor<5xf64>
  %one_f64 = stablehlo.constant dense<1.0> : tensor<5xf64>
  %tail_f64 = stablehlo.constant dense<[4.248354255291589e-18, 2.319522830243568e-16, 8.533047625744065e-17, 4.248354255291589e-18, 9.85967654375977e-305]> : tensor<5xf64>

  %fwd_f64 = enzyme.fwddiff @logistic_f64(%x_f64, %one_f64) <{
    activity=[#enzyme.activity<enzyme_dup>],
    ret_activity=[#enzyme.activity<enzyme_dupnoneed>]
  }> : (tensor<5xf64>, tensor<5xf64>) -> tensor<5xf64>
  check.expect_close %fwd_f64, %tail_f64, max_ulp_difference = 4 : tensor<5xf64>, tensor<5xf64>

  %rev_f64 = enzyme.autodiff @logistic_f64(%x_f64, %one_f64) <{
    activity=[#enzyme.activity<enzyme_active>],
    ret_activity=[#enzyme.activity<enzyme_activenoneed>]
  }> : (tensor<5xf64>, tensor<5xf64>) -> tensor<5xf64>
  check.expect_close %rev_f64, %tail_f64, max_ulp_difference = 4 : tensor<5xf64>, tensor<5xf64>

  %x_f32 = stablehlo.constant dense<[-20.0, 16.0, 17.0, 20.0, 80.0]> : tensor<5xf32>
  %one_f32 = stablehlo.constant dense<1.0> : tensor<5xf32>
  %tail_f32 = stablehlo.constant dense<[2.0611537e-09, 1.1253515e-07, 4.1399375e-08, 2.0611537e-09, 1.8048513e-35]> : tensor<5xf32>

  %fwd_f32 = enzyme.fwddiff @logistic_f32(%x_f32, %one_f32) <{
    activity=[#enzyme.activity<enzyme_dup>],
    ret_activity=[#enzyme.activity<enzyme_dupnoneed>]
  }> : (tensor<5xf32>, tensor<5xf32>) -> tensor<5xf32>
  check.expect_close %fwd_f32, %tail_f32, max_ulp_difference = 4 : tensor<5xf32>, tensor<5xf32>

  %rev_f32 = enzyme.autodiff @logistic_f32(%x_f32, %one_f32) <{
    activity=[#enzyme.activity<enzyme_active>],
    ret_activity=[#enzyme.activity<enzyme_activenoneed>]
  }> : (tensor<5xf32>, tensor<5xf32>) -> tensor<5xf32>
  check.expect_close %rev_f32, %tail_f32, max_ulp_difference = 4 : tensor<5xf32>, tensor<5xf32>

  func.return
}

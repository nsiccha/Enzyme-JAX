// RUN: enzymexlamlir-opt %s --chlo-legalize-to-stablehlo | stablehlo-translate - --interpret

// Expected values were computed with mpmath.

func.func @main() {
  %x_f64 = stablehlo.constant dense<[2.0, 2.0, 3.0, 2.0, 2.0, 3.0, 4.0, 7.0]> : tensor<8xf64>
  %q_f64 = stablehlo.constant dense<[0.5, -1.0e-17, -1.0e-10, -0.0001, -9.5, -20.3, -1000.25, -9.5]> : tensor<8xf64>
  %zeta_f64 = chlo.zeta %x_f64, %q_f64 : tensor<8xf64>, tensor<8xf64> -> tensor<8xf64>
  %zeta_f64_expected = stablehlo.constant dense<[4.934802200544679, 9.999999999999998e+33, -9.999999999999999e+29, 100000001.6451745, 9.769687445030232, -34.41761682891865, 259.7575760903406, 1.638095413559251e-07]> : tensor<8xf64>
  check.expect_close %zeta_f64, %zeta_f64_expected, max_ulp_difference = 4 : tensor<8xf64>, tensor<8xf64>

  %n_f64 = stablehlo.constant dense<[1.0, 1.0, 1.0, 2.0, 4.0, 1.0]> : tensor<6xf64>
  %y_f64 = stablehlo.constant dense<[2.5, -1.0e-10, -10.16, -8.5, -14.5, -100.3]> : tensor<6xf64>
  %polygamma_f64 = chlo.polygamma %n_f64, %y_f64 : tensor<6xf64>, tensor<6xf64> -> tensor<6xf64>
  %polygamma_f64_expected = stablehlo.constant dense<[0.49035775610023485, 1.0e+20, 42.43178402136164, -0.012307845807709338, -0.0001180819310106, 15.06949314924401]> : tensor<6xf64>
  check.expect_close %polygamma_f64, %polygamma_f64_expected, max_ulp_difference = 16 : tensor<6xf64>, tensor<6xf64>

  %x_f32 = stablehlo.constant dense<[2.0, 2.0, 3.0, 2.0, 2.0, 3.0, 4.0, 7.0]> : tensor<8xf32>
  %q_f32 = stablehlo.constant dense<[0.5, -1.0e-17, -1.0e-10, -0.0001, -9.5, -20.3, -1000.25, -9.5]> : tensor<8xf32>
  %zeta_f32 = chlo.zeta %x_f32, %q_f32 : tensor<8xf32>, tensor<8xf32> -> tensor<8xf32>
  %zeta_f32_expected = stablehlo.constant dense<[4.934802, 1.00000004e+34, -9.9999994e+29, 1.0000001e+08, 9.769688, -34.41791, 259.75757, 1.6380955e-07]> : tensor<8xf32>
  check.expect_close %zeta_f32, %zeta_f32_expected, max_ulp_difference = 4 : tensor<8xf32>, tensor<8xf32>

  %n_f32 = stablehlo.constant dense<[1.0, 1.0, 1.0, 2.0, 4.0, 1.0]> : tensor<6xf32>
  %y_f32 = stablehlo.constant dense<[2.5, -1.0e-10, -10.16, -8.5, -14.5, -100.3]> : tensor<6xf32>
  %polygamma_f32 = chlo.polygamma %n_f32, %y_f32 : tensor<6xf32>, tensor<6xf32> -> tensor<6xf32>
  %polygamma_f32_expected = stablehlo.constant dense<[0.49035776, 9.999999e+19, 42.431858, -0.012307846, -0.00011808193, 15.0692835]> : tensor<6xf32>
  check.expect_close %polygamma_f32, %polygamma_f32_expected, max_ulp_difference = 32 : tensor<6xf32>, tensor<6xf32>
  return
}

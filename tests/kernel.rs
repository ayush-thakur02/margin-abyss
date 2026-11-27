// SPDX-License-Identifier: MIT
//! Kernel behavior tests.

use margin_abyss::kernel::Kernel;

#[test]
fn linear_kernel_is_dot_product() {
    assert_eq!(Kernel::Linear.eval(&[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0]).unwrap(), 32.0);
}

#[test]
fn rbf_kernel_known_value() {
    let kernel = Kernel::rbf(0.5).unwrap();
    // exp(-0.5 * ((1-0)^2 + (0-1)^2)) = exp(-1)
    let value = kernel.eval(&[1.0, 0.0], &[0.0, 1.0]).unwrap();
    assert!((value - (-1.0f64).exp()).abs() < 1e-12);
}

#[test]
fn polynomial_kernel_known_value() {
    let kernel = Kernel::polynomial(2.0, 1.0, 0.5).unwrap();
    let value = kernel.eval(&[1.0, 2.0], &[2.0, 3.0]).unwrap();
    assert!((value - 25.0).abs() < 1e-12);
}

#[test]
fn sigmoid_kernel_is_bounded() {
    let kernel = Kernel::sigmoid(0.1, 0.0).unwrap();
    let value = kernel.eval(&[1.0, 2.0], &[3.0, 4.0]).unwrap();
    assert!(value > -1.0 && value < 1.0);
}

#[test]
fn invalid_parameters_are_rejected() {
    assert!(Kernel::rbf(0.0).is_err());
    assert!(Kernel::rbf(f64::NAN).is_err());
    assert!(Kernel::polynomial(0.0, 1.0, 1.0).is_err());
    assert!(Kernel::sigmoid(-1.0, 0.0).is_err());
    assert!(Kernel::Linear.eval(&[1.0], &[1.0, 2.0]).is_err());
}

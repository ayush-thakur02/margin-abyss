// SPDX-License-Identifier: MIT
//! SMO training and KKT tests.

use margin_abyss::kernel::Kernel;
use margin_abyss::smo::{Svm, SvmConfig};

#[test]
fn linear_separates_two_points() {
    let samples = vec![vec![-1.0, -1.0], vec![1.0, 1.0]];
    let labels = vec![-1i8, 1i8];
    let config = SvmConfig {
        kernel: Kernel::Linear,
        c: 1.0,
        tolerance: 1e-3,
        max_iterations: 1_000,
        cache_size: 4,
    };
    let model = Svm::train(&samples, &labels, &config).unwrap();
    assert_eq!(model.predict(&samples[0]).unwrap(), -1);
    assert_eq!(model.predict(&samples[1]).unwrap(), 1);
    assert!(model.kkt_violation(&samples, &labels).unwrap() < 1e-2);
    assert!(model.support_count() >= 1);
}

#[test]
fn rbf_solves_xor() {
    let samples = vec![
        vec![0.0, 0.0],
        vec![0.0, 1.0],
        vec![1.0, 0.0],
        vec![1.0, 1.0],
    ];
    let labels = vec![-1i8, 1i8, 1i8, -1i8];
    let config = SvmConfig {
        kernel: Kernel::rbf(1.5).unwrap(),
        c: 10.0,
        tolerance: 1e-3,
        max_iterations: 2_000,
        cache_size: 4,
    };
    let model = Svm::train(&samples, &labels, &config).unwrap();
    for (sample, label) in samples.iter().zip(labels.iter()) {
        assert_eq!(model.predict(sample).unwrap(), *label);
    }
    assert!(model.kkt_violation(&samples, &labels).unwrap() < 1e-2);
}

#[test]
fn rejects_invalid_training_data() {
    let samples = vec![vec![0.0], vec![1.0]];
    assert!(Svm::train(&samples, &[0, 1], &SvmConfig::default()).is_err());
    assert!(Svm::train(&samples, &[-1], &SvmConfig::default()).is_err());
    assert!(Svm::train(&[], &[], &SvmConfig::default()).is_err());
}

#[test]
fn rejects_invalid_hyperparameters() {
    let samples = vec![vec![0.0], vec![1.0]];
    let labels = vec![-1i8, 1i8];
    let mut config = SvmConfig::default();
    config.c = -1.0;
    assert!(Svm::train(&samples, &labels, &config).is_err());
    config.c = 1.0;
    config.tolerance = 0.0;
    assert!(Svm::train(&samples, &labels, &config).is_err());
    config.tolerance = 1e-3;
    config.cache_size = 0;
    assert!(Svm::train(&samples, &labels, &config).is_err());
}

#[test]
fn decision_rejects_non_finite_input() {
    let samples = vec![vec![-1.0], vec![1.0]];
    let labels = vec![-1i8, 1i8];
    let model = Svm::train(&samples, &labels, &SvmConfig::default()).unwrap();
    assert!(model.decision(&[f64::NAN]).is_err());
}

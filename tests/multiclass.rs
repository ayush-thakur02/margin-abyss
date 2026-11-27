// SPDX-License-Identifier: MIT
//! One-vs-one multiclass tests.

use margin_abyss::dataset::Dataset;
use margin_abyss::kernel::Kernel;
use margin_abyss::multiclass::MulticlassSvm;
use margin_abyss::smo::SvmConfig;

fn blobs() -> Dataset {
    let centers = [[-5.0, -4.0], [5.0, -4.0], [0.0, 5.0]];
    let mut samples = Vec::new();
    let mut labels = Vec::new();
    for (label, center) in centers.iter().enumerate() {
        for index in 0..30 {
            let offset = (index as f64 % 6.0) - 2.5;
            samples.push(vec![
                center[0] + 0.2 * offset,
                center[1] + 0.2 * (index as f64 % 4.0),
            ]);
            labels.push(label);
        }
    }
    Dataset::new(samples, labels, 3).unwrap()
}

#[test]
fn trains_three_pair_classifiers() {
    let dataset = blobs();
    let config = SvmConfig {
        kernel: Kernel::rbf(0.2).unwrap(),
        c: 2.0,
        tolerance: 1e-3,
        max_iterations: 1_000,
        cache_size: 32,
    };
    let model = MulticlassSvm::train(&dataset, &config).unwrap();
    assert_eq!(model.classifiers.len(), 3);
    assert_eq!(model.support_counts().len(), 3);
    assert!(model.accuracy(&dataset).unwrap() > 0.95);
}

#[test]
fn rejects_mismatched_prediction_input() {
    let dataset = blobs();
    let config = SvmConfig {
        kernel: Kernel::Linear,
        c: 1.0,
        tolerance: 1e-3,
        max_iterations: 100,
        cache_size: 16,
    };
    let model = MulticlassSvm::train(&dataset, &config).unwrap();
    assert!(model.predict(&[0.0, 0.0, 0.0]).is_err());
}

#[test]
fn dataset_accuracy_validates_lengths() {
    let dataset = blobs();
    assert!(dataset.accuracy(&[0, 1]).is_err());
}

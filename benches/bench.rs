// SPDX-License-Identifier: MIT
//! Dependency-free SMO benchmark harness.

use std::hint::black_box;
use std::time::Instant;

use margin_abyss::dataset::Dataset;
use margin_abyss::kernel::Kernel;
use margin_abyss::multiclass::MulticlassSvm;
use margin_abyss::smo::{Svm, SvmConfig};

fn measure<F>(name: &str, samples: usize, repetitions: usize, mut operation: F)
where
    F: FnMut(),
{
    for _ in 0..1 {
        operation();
    }
    let mut timings = Vec::with_capacity(repetitions);
    for _ in 0..repetitions {
        let start = Instant::now();
        operation();
        timings.push(start.elapsed().as_secs_f64() * 1000.0);
    }
    timings.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let median = timings[timings.len() / 2];
    let p95 = timings[(timings.len() * 95 / 100).min(timings.len() - 1)];
    println!("{name},{samples},{median:.6},{p95:.6}");
}

fn binary_data(count: usize) -> (Vec<Vec<f64>>, Vec<i8>) {
    let mut samples = Vec::with_capacity(count);
    let mut labels = Vec::with_capacity(count);
    for index in 0..count {
        let label = if index % 2 == 0 { 1i8 } else { -1i8 };
        let offset = (index as f64 % 17.0) / 17.0;
        samples.push(vec![
            f64::from(label) * (1.0 + offset),
            f64::from(label) * (0.5 + 0.5 * offset),
        ]);
        labels.push(label);
    }
    (samples, labels)
}

fn main() {
    println!("benchmark,samples,median_ms,p95_ms");
    for &count in &[200usize, 800, 2000] {
        let (samples, labels) = binary_data(count);
        let config = SvmConfig {
            kernel: Kernel::rbf(0.2).unwrap(),
            c: 1.0,
            tolerance: 1e-3,
            max_iterations: 150,
            cache_size: 64,
        };
        measure("binary_smo_train", count, 3, || {
            black_box(Svm::train(&samples, &labels, &config).unwrap());
        });
    }

    let (samples, labels) = binary_data(400);
    let config = SvmConfig {
        kernel: Kernel::rbf(0.2).unwrap(),
        c: 1.0,
        tolerance: 1e-3,
        max_iterations: 100,
        cache_size: 32,
    };
    let model = Svm::train(&samples, &labels, &config).unwrap();
    measure("binary_svm_predict", samples.len(), 5, || {
        for sample in &samples {
            black_box(model.decision(sample).unwrap());
        }
    });

    let dataset = Dataset::new(
        samples.to_vec(),
        labels
            .iter()
            .map(|label| if *label > 0 { 1 } else { 0 })
            .collect(),
        2,
    )
    .unwrap();
    let multiclass_config = SvmConfig {
        kernel: Kernel::rbf(0.2).unwrap(),
        c: 1.0,
        tolerance: 1e-3,
        max_iterations: 100,
        cache_size: 32,
    };
    measure("multiclass_train", dataset.samples.len(), 3, || {
        black_box(MulticlassSvm::train(&dataset, &multiclass_config).unwrap());
    });
}

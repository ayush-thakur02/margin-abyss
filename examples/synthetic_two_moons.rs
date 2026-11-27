// SPDX-License-Identifier: MIT
//! Train a small RBF SVM and inspect its decision function.

use svm_smo::dataset::Dataset;
use svm_smo::kernel::Kernel;
use svm_smo::multiclass::MulticlassSvm;
use svm_smo::smo::SvmConfig;

fn main() -> svm_smo::Result<()> {
    let dataset = Dataset::new(
        vec![
            vec![-1.0, -1.0],
            vec![-0.8, -1.2],
            vec![1.0, 1.0],
            vec![1.2, 0.8],
            vec![1.0, -1.0],
            vec![0.8, -0.8],
        ],
        vec![0, 0, 1, 1, 2, 2],
        3,
    )?;
    let config = SvmConfig {
        kernel: Kernel::rbf(0.5)?,
        c: 1.0,
        tolerance: 1e-3,
        max_iterations: 500,
        cache_size: 16,
    };
    let model = MulticlassSvm::train(&dataset, &config)?;
    println!("classifiers: {}", model.classifiers.len());
    println!("support counts: {:?}", model.support_counts());
    println!("training accuracy: {:.4}", model.accuracy(&dataset)?);
    for (index, sample) in dataset.samples.iter().enumerate() {
        println!(
            "sample {index}: predicted={} actual={}",
            model.predict(sample)?,
            dataset.labels[index]
        );
    }
    Ok(())
}

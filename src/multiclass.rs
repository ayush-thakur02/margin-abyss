// SPDX-License-Identifier: MIT
//! One-vs-one multiclass SVM built from binary SMO classifiers.

use crate::dataset::Dataset;
use crate::smo::{Svm, SvmConfig};
use crate::{Error, Result};

/// One binary classifier for a pair of classes.
#[derive(Clone, Debug)]
pub struct PairClassifier {
    pub positive: usize,
    pub negative: usize,
    pub svm: Svm,
}

/// One-vs-one ensemble. Prediction uses unweighted majority voting.
#[derive(Clone, Debug)]
pub struct MulticlassSvm {
    pub classes: usize,
    pub classifiers: Vec<PairClassifier>,
}

impl MulticlassSvm {
    pub fn train(dataset: &Dataset, config: &SvmConfig) -> Result<Self> {
        if dataset.classes < 2 {
            return Err(Error::input("multiclass SVM needs at least two classes"));
        }
        config.kernel.validate()?;
        let mut classifiers = Vec::new();
        for positive in 0..dataset.classes {
            for negative in (positive + 1)..dataset.classes {
                let (samples, labels) = dataset.binary_pair(positive, negative)?;
                let svm = Svm::train(&samples, &labels, config)?;
                classifiers.push(PairClassifier {
                    positive,
                    negative,
                    svm,
                });
            }
        }
        if classifiers.is_empty() {
            return Err(Error::input("no class pairs were trained"));
        }
        Ok(Self {
            classes: dataset.classes,
            classifiers,
        })
    }

    pub fn predict(&self, sample: &[f64]) -> Result<usize> {
        let mut votes = vec![0usize; self.classes];
        for classifier in &self.classifiers {
            let prediction = classifier.svm.predict(sample)?;
            if prediction > 0 {
                votes[classifier.positive] += 1;
            } else {
                votes[classifier.negative] += 1;
            }
        }
        let mut best = 0usize;
        for class in 1..self.classes {
            if votes[class] > votes[best] {
                best = class;
            }
        }
        Ok(best)
    }

    pub fn predict_dataset(&self, dataset: &Dataset) -> Result<Vec<usize>> {
        dataset
            .samples
            .iter()
            .map(|sample| self.predict(sample))
            .collect()
    }

    pub fn accuracy(&self, dataset: &Dataset) -> Result<f64> {
        let predictions = self.predict_dataset(dataset)?;
        dataset.accuracy(&predictions)
    }

    pub fn support_counts(&self) -> Vec<usize> {
        self.classifiers
            .iter()
            .map(|classifier| classifier.svm.support_count())
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernel::Kernel;

    fn blobs() -> Dataset {
        let centers = [[-4.0, -3.0], [4.0, -3.0], [0.0, 4.0]];
        let mut samples = Vec::new();
        let mut labels = Vec::new();
        for (label, center) in centers.iter().enumerate() {
            for index in 0..25 {
                let offset = (index as f64 % 5.0) - 2.0;
                samples.push(vec![
                    center[0] + 0.2 * offset,
                    center[1] + 0.15 * (index as f64 % 3.0),
                ]);
                labels.push(label);
            }
        }
        Dataset::new(samples, labels, 3).unwrap()
    }

    #[test]
    fn one_vs_one_classifies_three_blobs() {
        let dataset = blobs();
        let config = SvmConfig {
            kernel: Kernel::rbf(0.3).unwrap(),
            c: 2.0,
            tolerance: 1e-3,
            max_iterations: 500,
            cache_size: 32,
        };
        let model = MulticlassSvm::train(&dataset, &config).unwrap();
        assert_eq!(model.classifiers.len(), 3);
        assert!(model.accuracy(&dataset).unwrap() > 0.95);
    }
}

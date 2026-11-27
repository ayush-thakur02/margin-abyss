// SPDX-License-Identifier: MIT
//! Sequential minimal optimization for binary kernel SVMs.

use std::collections::VecDeque;

use crate::kernel::Kernel;
use crate::{Error, Result};

/// Training configuration.
#[derive(Clone, Debug)]
pub struct SvmConfig {
    pub kernel: Kernel,
    pub c: f64,
    pub tolerance: f64,
    pub max_iterations: usize,
    pub cache_size: usize,
}

impl Default for SvmConfig {
    fn default() -> Self {
        Self {
            kernel: Kernel::Linear,
            c: 1.0,
            tolerance: 1e-3,
            max_iterations: 1_000,
            cache_size: 64,
        }
    }
}

/// A trained binary SVM in dual form.
#[derive(Clone, Debug)]
pub struct Svm {
    pub kernel: Kernel,
    pub c: f64,
    pub bias: f64,
    pub support_vectors: Vec<Vec<f64>>,
    pub coefficients: Vec<f64>,
    /// Training multipliers, available only on models trained in this process.
    pub alpha: Option<Vec<f64>>,
}

struct KernelCache<'a> {
    samples: &'a [Vec<f64>],
    kernel: &'a Kernel,
    columns: Vec<Option<Vec<f64>>>,
    order: VecDeque<usize>,
    capacity: usize,
}

impl<'a> KernelCache<'a> {
    fn new(samples: &'a [Vec<f64>], kernel: &'a Kernel, capacity: usize) -> Result<Self> {
        let capacity = capacity.min(samples.len()).max(1);
        Ok(Self {
            samples,
            kernel,
            columns: vec![None; samples.len()],
            order: VecDeque::with_capacity(capacity),
            capacity,
        })
    }

    fn get(&mut self, row: usize, column: usize) -> Result<f64> {
        if row >= self.samples.len() || column >= self.samples.len() {
            return Err(Error::shape("kernel cache index is out of range"));
        }
        if self.columns[row].is_none() {
            if self.order.len() >= self.capacity {
                if let Some(evicted) = self.order.pop_front() {
                    self.columns[evicted] = None;
                }
            }
            let mut values = Vec::with_capacity(self.samples.len());
            for other in 0..self.samples.len() {
                values.push(self.kernel.eval(&self.samples[row], &self.samples[other])?);
            }
            self.columns[row] = Some(values);
            self.order.push_back(row);
        }
        self.columns[row]
            .as_ref()
            .map(|values| values[column])
            .ok_or_else(|| Error::input("kernel cache failed to materialize a column"))
    }
}

impl Svm {
    /// Trains a binary SVM. Labels must be exactly `-1` or `+1`.
    pub fn train(samples: &[Vec<f64>], labels: &[i8], config: &SvmConfig) -> Result<Self> {
        if samples.is_empty() || labels.is_empty() {
            return Err(Error::input("training data must not be empty"));
        }
        if samples.len() != labels.len() {
            return Err(Error::shape("sample and label counts differ"));
        }
        if labels.iter().any(|label| *label != -1 && *label != 1) {
            return Err(Error::input("binary SVM labels must be -1 or +1"));
        }
        if !config.c.is_finite() || config.c <= 0.0 {
            return Err(Error::input("C must be positive and finite"));
        }
        if !config.tolerance.is_finite() || config.tolerance <= 0.0 {
            return Err(Error::input("tolerance must be positive and finite"));
        }
        if config.max_iterations == 0 {
            return Err(Error::input("max_iterations must be positive"));
        }
        if config.cache_size == 0 {
            return Err(Error::input("cache_size must be positive"));
        }
        config.kernel.validate()?;
        let dimensions = samples[0].len();
        if dimensions == 0 {
            return Err(Error::shape("samples need at least one feature"));
        }
        for sample in samples {
            if sample.len() != dimensions {
                return Err(Error::shape("inconsistent sample dimensions"));
            }
            if sample.iter().any(|value| !value.is_finite()) {
                return Err(Error::input("sample contains a non-finite value"));
            }
        }

        let count = samples.len();
        let y: Vec<f64> = labels.iter().map(|label| f64::from(*label)).collect();
        let mut alpha = vec![0.0f64; count];
        let mut bias = 0.0f64;
        let mut errors: Vec<f64> = y.iter().map(|label| -label).collect();
        let mut cache = KernelCache::new(samples, &config.kernel, config.cache_size)?;

        for _ in 0..config.max_iterations {
            let mut chosen_i = None;
            let mut max_violation = 0.0f64;
            for i in 0..count {
                let ratio = y[i] * errors[i];
                let eligible = (ratio < -config.tolerance && alpha[i] < config.c)
                    || (ratio > config.tolerance && alpha[i] > 0.0);
                if eligible {
                    let violation = ratio.abs();
                    if violation > max_violation {
                        max_violation = violation;
                        chosen_i = Some(i);
                    }
                }
            }
            let i = match chosen_i {
                Some(index) => index,
                None => break,
            };

            let mut chosen_j = None;
            let mut max_error_difference = 0.0f64;
            for j in 0..count {
                if j == i {
                    continue;
                }
                let ratio = y[j] * errors[j];
                let eligible = (ratio < -config.tolerance && alpha[j] < config.c)
                    || (ratio > config.tolerance && alpha[j] > 0.0);
                if eligible {
                    let difference = (errors[i] - errors[j]).abs();
                    if difference > max_error_difference {
                        max_error_difference = difference;
                        chosen_j = Some(j);
                    }
                }
            }
            let j = match chosen_j {
                Some(index) => index,
                None => break,
            };

            let k_ii = cache.get(i, i)?;
            let k_jj = cache.get(j, j)?;
            let k_ij = cache.get(i, j)?;
            let eta = 2.0 * k_ij - k_ii - k_jj;
            if eta >= -1e-12 {
                continue;
            }

            let (lower, upper) = if y[i] != y[j] {
                (
                    (alpha[j] - alpha[i]).max(0.0),
                    (config.c + alpha[j] - alpha[i]).min(config.c),
                )
            } else {
                (
                    (alpha[i] + alpha[j] - config.c).max(0.0),
                    (alpha[i] + alpha[j]).min(config.c),
                )
            };
            if upper <= lower {
                continue;
            }

            let alpha_i_old = alpha[i];
            let alpha_j_old = alpha[j];
            let proposed_j = alpha_j_old + y[j] * (errors[i] - errors[j]) / eta;
            let alpha_j_new = proposed_j.clamp(lower, upper);
            if (alpha_j_new - alpha_j_old).abs() < 1e-12 {
                continue;
            }
            let alpha_i_new = (alpha_i_old + y[i] * y[j] * (alpha_j_old - alpha_j_new))
                .clamp(0.0, config.c);

            let b1 = bias - errors[i]
                - y[i] * (alpha_i_new - alpha_i_old) * k_ii
                - y[j] * (alpha_j_new - alpha_j_old) * k_ij;
            let b2 = bias - errors[j]
                - y[i] * (alpha_i_new - alpha_i_old) * k_ij
                - y[j] * (alpha_j_new - alpha_j_old) * k_jj;
            let new_bias = if alpha_i_new > 0.0 && alpha_i_new < config.c {
                b1
            } else if alpha_j_new > 0.0 && alpha_j_new < config.c {
                b2
            } else {
                (b1 + b2) / 2.0
            };

            let delta_i = alpha_i_new - alpha_i_old;
            let delta_j = alpha_j_new - alpha_j_old;
            for k in 0..count {
                errors[k] += y[i] * delta_i * cache.get(i, k)?
                    + y[j] * delta_j * cache.get(j, k)?;
            }
            alpha[i] = alpha_i_new;
            alpha[j] = alpha_j_new;
            bias = new_bias;
        }

        let mut support_vectors = Vec::new();
        let mut coefficients = Vec::new();
        for index in 0..count {
            if alpha[index] > 1e-8 {
                support_vectors.push(samples[index].clone());
                coefficients.push(alpha[index] * y[index]);
            }
        }
        Ok(Self {
            kernel: config.kernel.clone(),
            c: config.c,
            bias,
            support_vectors,
            coefficients,
            alpha: Some(alpha),
        })
    }

    pub fn support_count(&self) -> usize {
        self.support_vectors.len()
    }

    pub fn decision(&self, sample: &[f64]) -> Result<f64> {
        if sample.iter().any(|value| !value.is_finite()) {
            return Err(Error::input("sample contains a non-finite value"));
        }
        let mut value = self.bias;
        for (support, coefficient) in self.support_vectors.iter().zip(self.coefficients.iter()) {
            value += coefficient * self.kernel.eval(support, sample)?;
        }
        Ok(value)
    }

    pub fn predict(&self, sample: &[f64]) -> Result<i8> {
        Ok(if self.decision(sample)? >= 0.0 { 1 } else { -1 })
    }

    /// Maximum KKT violation on the training data, using stored multipliers.
    pub fn kkt_violation(&self, samples: &[Vec<f64>], labels: &[i8]) -> Result<f64> {
        let alpha = self
            .alpha
            .as_ref()
            .ok_or_else(|| Error::input("KKT diagnostics require training multipliers"))?;
        if samples.len() != alpha.len() || labels.len() != alpha.len() {
            return Err(Error::shape("training arrays have different lengths"));
        }
        let mut maximum = 0.0f64;
        for index in 0..samples.len() {
            if labels[index] != -1 && labels[index] != 1 {
                return Err(Error::input("binary SVM labels must be -1 or +1"));
            }
            let value = f64::from(labels[index]) * self.decision(&samples[index])?;
            if alpha[index] < self.c {
                maximum = maximum.max((1.0 - value).max(0.0));
            }
            if alpha[index] > 0.0 {
                maximum = maximum.max((value - 1.0).max(0.0));
            }
        }
        Ok(maximum)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn separates_two_points_with_linear_kernel() {
        let samples = vec![vec![-1.0, -1.0], vec![1.0, 1.0]];
        let labels = vec![-1i8, 1i8];
        let config = SvmConfig {
            kernel: Kernel::Linear,
            c: 1.0,
            tolerance: 1e-3,
            max_iterations: 1000,
            cache_size: 4,
        };
        let model = Svm::train(&samples, &labels, &config).unwrap();
        assert_eq!(model.predict(&samples[0]).unwrap(), -1);
        assert_eq!(model.predict(&samples[1]).unwrap(), 1);
        assert!(model.kkt_violation(&samples, &labels).unwrap() < 1e-2);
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
    }

    #[test]
    fn rejects_invalid_labels() {
        let samples = vec![vec![0.0], vec![1.0]];
        let labels = vec![0i8, 1i8];
        assert!(Svm::train(&samples, &labels, &SvmConfig::default()).is_err());
    }

    #[test]
    fn rejects_invalid_configuration() {
        let samples = vec![vec![0.0], vec![1.0]];
        let labels = vec![-1i8, 1i8];
        let mut config = SvmConfig::default();
        config.c = 0.0;
        assert!(Svm::train(&samples, &labels, &config).is_err());
        config.c = 1.0;
        config.cache_size = 0;
        assert!(Svm::train(&samples, &labels, &config).is_err());
    }
}

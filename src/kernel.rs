// SPDX-License-Identifier: MIT
//! Kernel functions with explicit parameter validation.

use crate::{Error, Result};

/// A kernel used by the SVM.
#[derive(Clone, Debug, PartialEq)]
pub enum Kernel {
    Linear,
    Polynomial {
        degree: f64,
        coef0: f64,
        gamma: f64,
    },
    Rbf {
        gamma: f64,
    },
    Sigmoid {
        gamma: f64,
        coef0: f64,
    },
}

impl Kernel {
    pub fn rbf(gamma: f64) -> Result<Self> {
        if !gamma.is_finite() || gamma <= 0.0 {
            return Err(Error::input("RBF gamma must be positive and finite"));
        }
        Ok(Self::Rbf { gamma })
    }

    pub fn polynomial(degree: f64, coef0: f64, gamma: f64) -> Result<Self> {
        if !degree.is_finite() || degree <= 0.0 {
            return Err(Error::input("polynomial degree must be positive"));
        }
        if !coef0.is_finite() {
            return Err(Error::input("polynomial coef0 must be finite"));
        }
        if !gamma.is_finite() || gamma <= 0.0 {
            return Err(Error::input("polynomial gamma must be positive"));
        }
        Ok(Self::Polynomial {
            degree,
            coef0,
            gamma,
        })
    }

    pub fn sigmoid(gamma: f64, coef0: f64) -> Result<Self> {
        if !gamma.is_finite() || gamma <= 0.0 {
            return Err(Error::input("sigmoid gamma must be positive"));
        }
        if !coef0.is_finite() {
            return Err(Error::input("sigmoid coef0 must be finite"));
        }
        Ok(Self::Sigmoid { gamma, coef0 })
    }

    pub fn validate(&self) -> Result<()> {
        match self {
            Self::Linear => Ok(()),
            Self::Polynomial {
                degree,
                coef0,
                gamma,
            } => Self::polynomial(*degree, *coef0, *gamma).map(|_| ()),
            Self::Rbf { gamma } => Self::rbf(*gamma).map(|_| ()),
            Self::Sigmoid { gamma, coef0 } => Self::sigmoid(*gamma, *coef0).map(|_| ()),
        }
    }

    pub fn name(&self) -> &'static str {
        match self {
            Self::Linear => "linear",
            Self::Polynomial { .. } => "polynomial",
            Self::Rbf { .. } => "rbf",
            Self::Sigmoid { .. } => "sigmoid",
        }
    }

    pub fn eval(&self, left: &[f64], right: &[f64]) -> Result<f64> {
        if left.len() != right.len() {
            return Err(Error::shape("kernel inputs have different dimensions"));
        }
        let dot: f64 = left.iter().zip(right.iter()).map(|(a, b)| a * b).sum();
        match self {
            Self::Linear => Ok(dot),
            Self::Polynomial {
                degree,
                coef0,
                gamma,
            } => Ok((gamma * dot + coef0).powf(*degree)),
            Self::Rbf { gamma } => {
                let squared: f64 = left
                    .iter()
                    .zip(right.iter())
                    .map(|(a, b)| {
                        let difference = a - b;
                        difference * difference
                    })
                    .sum();
                Ok((-gamma * squared).exp())
            }
            Self::Sigmoid { gamma, coef0 } => Ok((gamma * dot + coef0).tanh()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn linear_matches_dot_product() {
        let kernel = Kernel::Linear;
        assert_eq!(kernel.eval(&[1.0, 2.0], &[3.0, 4.0]).unwrap(), 11.0);
    }

    #[test]
    fn rbf_is_one_at_identical_points() {
        let kernel = Kernel::rbf(0.5).unwrap();
        assert!((kernel.eval(&[1.0, -2.0], &[1.0, -2.0]).unwrap() - 1.0).abs() < 1e-12);
    }

    #[test]
    fn polynomial_known_value() {
        let kernel = Kernel::polynomial(2.0, 1.0, 0.5).unwrap();
        // (0.5 * (1*2 + 2*3) + 1)^2 = (0.5*8+1)^2 = 25
        let value = kernel.eval(&[1.0, 2.0], &[2.0, 3.0]).unwrap();
        assert!((value - 25.0).abs() < 1e-12);
    }

    #[test]
    fn dimension_mismatch_is_rejected() {
        assert!(Kernel::Linear.eval(&[1.0], &[1.0, 2.0]).is_err());
    }
}

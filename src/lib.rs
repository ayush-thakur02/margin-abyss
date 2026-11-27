// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]
#![allow(clippy::needless_range_loop)]
//! Kernel support vector machines trained with SMO, implemented from scratch.
//!
//! The crate includes linear, polynomial, RBF, and sigmoid kernels, a bounded
//! kernel-column cache, one-vs-one multiclass classification, dataset loaders,
//! and a versioned text model format.

pub mod dataset;
pub mod kernel;
pub mod model;
pub mod multiclass;
pub mod smo;

use std::fmt;

#[derive(Clone, Debug, PartialEq)]
pub enum Error {
    Shape(String),
    InvalidInput(String),
    Io(String),
    Parse(String),
}

impl Error {
    pub fn shape(message: impl Into<String>) -> Self {
        Self::Shape(message.into())
    }

    pub fn input(message: impl Into<String>) -> Self {
        Self::InvalidInput(message.into())
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Shape(message) => write!(f, "shape error: {message}"),
            Error::InvalidInput(message) => write!(f, "invalid input: {message}"),
            Error::Io(message) => write!(f, "io error: {message}"),
            Error::Parse(message) => write!(f, "parse error: {message}"),
        }
    }
}

impl std::error::Error for Error {}

pub type Result<T> = std::result::Result<T, Error>;

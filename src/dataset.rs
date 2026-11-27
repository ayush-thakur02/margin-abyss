// SPDX-License-Identifier: MIT
//! Dense datasets and CSV/libsvm loaders.

use std::collections::HashMap;
use std::fs;
use std::path::Path;

use crate::{Error, Result};

/// A dense multiclass dataset with class ids in `0..classes`.
#[derive(Clone, Debug)]
pub struct Dataset {
    pub samples: Vec<Vec<f64>>,
    pub labels: Vec<usize>,
    pub classes: usize,
}

impl Dataset {
    pub fn new(samples: Vec<Vec<f64>>, labels: Vec<usize>, classes: usize) -> Result<Self> {
        if samples.is_empty() || labels.is_empty() {
            return Err(Error::input("dataset must not be empty"));
        }
        if samples.len() != labels.len() {
            return Err(Error::shape("sample and label counts differ"));
        }
        if classes < 2 {
            return Err(Error::input("dataset needs at least two classes"));
        }
        let dims = samples[0].len();
        if dims == 0 {
            return Err(Error::shape("samples need at least one feature"));
        }
        for sample in &samples {
            if sample.len() != dims {
                return Err(Error::shape("inconsistent sample dimensions"));
            }
            if sample.iter().any(|value| !value.is_finite()) {
                return Err(Error::input("sample contains a non-finite value"));
            }
        }
        for &label in &labels {
            if label >= classes {
                return Err(Error::input("label is out of range"));
            }
        }
        for class in 0..classes {
            if !labels.contains(&class) {
                return Err(Error::input(format!("class {class} has no samples")));
            }
        }
        Ok(Self {
            samples,
            labels,
            classes,
        })
    }

    pub fn dimensions(&self) -> usize {
        self.samples.first().map_or(0, Vec::len)
    }

    pub fn binary_pair(&self, positive: usize, negative: usize) -> Result<(Vec<Vec<f64>>, Vec<i8>)> {
        if positive >= self.classes || negative >= self.classes || positive == negative {
            return Err(Error::input("invalid class pair"));
        }
        let mut samples = Vec::new();
        let mut labels = Vec::new();
        for (sample, &label) in self.samples.iter().zip(self.labels.iter()) {
            if label == positive {
                samples.push(sample.clone());
                labels.push(1i8);
            } else if label == negative {
                samples.push(sample.clone());
                labels.push(-1i8);
            }
        }
        if !labels.contains(&1) || !labels.contains(&-1) {
            return Err(Error::input("both classes in a pair must have samples"));
        }
        Ok((samples, labels))
    }

    pub fn accuracy(&self, predictions: &[usize]) -> Result<f64> {
        if predictions.len() != self.labels.len() {
            return Err(Error::shape("prediction count differs from sample count"));
        }
        let correct = predictions
            .iter()
            .zip(self.labels.iter())
            .filter(|(prediction, label)| prediction == label)
            .count();
        Ok(correct as f64 / self.labels.len() as f64)
    }

    /// Loads a simple numeric CSV. The last column is the label. If the first
    /// row contains non-numeric feature fields, it is treated as a header.
    pub fn from_csv(path: &Path) -> Result<Self> {
        let text = fs::read_to_string(path).map_err(|error| Error::Io(error.to_string()))?;
        let mut lines = text.lines().filter(|line| !line.trim().is_empty());
        let first = lines
            .next()
            .ok_or_else(|| Error::Parse("CSV file is empty".to_string()))?;
        let first_fields: Vec<&str> = first.split(',').map(str::trim).collect();
        if first_fields.len() < 2 {
            return Err(Error::Parse("CSV needs a feature column and a label column".to_string()));
        }
        let feature_count = first_fields.len() - 1;
        let header = first_fields[..feature_count]
            .iter()
            .any(|field| field.parse::<f64>().is_err());
        let mut label_map: HashMap<String, usize> = HashMap::new();
        let mut samples = Vec::new();
        let mut labels = Vec::new();

        let mut parse_row = |line: &str, label_map: &mut HashMap<String, usize>| -> Result<()> {
            let fields: Vec<&str> = line.split(',').map(str::trim).collect();
            if fields.len() != feature_count + 1 {
                return Err(Error::Parse(format!(
                    "CSV row has {} columns, expected {}",
                    fields.len(),
                    feature_count + 1
                )));
            }
            let mut sample = Vec::with_capacity(feature_count);
            for field in &fields[..feature_count] {
                sample.push(
                    field
                        .parse::<f64>()
                        .map_err(|_| Error::Parse("CSV feature is not numeric".to_string()))?,
                );
            }
            let label_text = fields[feature_count].to_string();
            let next = label_map.len();
            let label = *label_map.entry(label_text).or_insert(next);
            samples.push(sample);
            labels.push(label);
            Ok(())
        };

        if header {
            for line in lines {
                parse_row(line, &mut label_map)?;
            }
        } else {
            parse_row(first, &mut label_map)?;
            for line in lines {
                parse_row(line, &mut label_map)?;
            }
        }
        drop(parse_row);
        let classes = label_map.len();
        if samples.is_empty() {
            return Err(Error::Parse("CSV contains no data rows".to_string()));
        }
        Self::new(samples, labels, classes)
    }

    /// Loads a libsvm-format file with 1-based feature indices.
    pub fn from_libsvm(path: &Path) -> Result<Self> {
        let text = fs::read_to_string(path).map_err(|error| Error::Io(error.to_string()))?;
        let mut label_map: HashMap<String, usize> = HashMap::new();
        let mut rows: Vec<(String, Vec<(usize, f64)>)> = Vec::new();
        let mut max_index = 0usize;

        for line in text.lines() {
            let line = line.trim();
            if line.is_empty() {
                continue;
            }
            let mut parts = line.split_whitespace();
            let label = parts
                .next()
                .ok_or_else(|| Error::Parse("missing libsvm label".to_string()))?
                .to_string();
            let mut values = Vec::new();
            for part in parts {
                let (index, value) = part
                    .split_once(':')
                    .ok_or_else(|| Error::Parse("libsvm feature must be index:value".to_string()))?;
                let index: usize = index
                    .parse()
                    .map_err(|_| Error::Parse("libsvm index is not an integer".to_string()))?;
                if index == 0 {
                    return Err(Error::Parse("libsvm indices are 1-based".to_string()));
                }
                let value: f64 = value
                    .parse()
                    .map_err(|_| Error::Parse("libsvm value is not numeric".to_string()))?;
                if !value.is_finite() {
                    return Err(Error::Parse("libsvm value is not finite".to_string()));
                }
                if values.iter().any(|(existing, _)| *existing == index) {
                    return Err(Error::Parse("duplicate libsvm index".to_string()));
                }
                max_index = max_index.max(index);
                values.push((index, value));
            }
            if values.is_empty() {
                return Err(Error::Parse("libsvm row has no features".to_string()));
            }
            rows.push((label, values));
        }

        if rows.is_empty() {
            return Err(Error::Parse("libsvm file contains no rows".to_string()));
        }
        let mut samples = Vec::with_capacity(rows.len());
        let mut labels = Vec::with_capacity(rows.len());
        for (label_text, values) in rows {
            let mut sample = vec![0.0f64; max_index];
            for (index, value) in values {
                sample[index - 1] = value;
            }
            let next = label_map.len();
            let label = *label_map.entry(label_text).or_insert(next);
            samples.push(sample);
            labels.push(label);
        }
        let classes = label_map.len();
        Self::new(samples, labels, classes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn temporary_path(extension: &str) -> std::path::PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|duration| duration.as_nanos())
            .unwrap_or(0);
        std::env::temp_dir().join(format!("margin-abyss-{nanos}.{extension}"))
    }

    #[test]
    fn csv_loader_handles_header_and_labels() {
        let path = temporary_path("csv");
        std::fs::write(&path, "x,y,label\n0,0,a\n1,1,b\n2,2,a\n").unwrap();
        let dataset = Dataset::from_csv(&path).unwrap();
        assert_eq!(dataset.samples.len(), 3);
        assert_eq!(dataset.dimensions(), 2);
        assert_eq!(dataset.classes, 2);
        assert_eq!(dataset.labels, vec![0, 1, 0]);
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn libsvm_loader_densifies() {
        let path = temporary_path("libsvm");
        std::fs::write(&path, "+1 1:1.0 3:2.0\n-1 2:1.5\n+1 1:0.5 2:0.5\n").unwrap();
        let dataset = Dataset::from_libsvm(&path).unwrap();
        assert_eq!(dataset.samples[0], vec![1.0, 0.0, 2.0]);
        assert_eq!(dataset.samples[1], vec![0.0, 1.5, 0.0]);
        assert_eq!(dataset.classes, 2);
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn binary_pair_requires_both_classes() {
        let dataset = Dataset::new(
            vec![vec![0.0], vec![1.0]],
            vec![0, 0],
            2,
        );
        assert!(dataset.is_err());
    }
}

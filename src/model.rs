// SPDX-License-Identifier: MIT
//! Versioned text serialization for one-vs-one SVM models.

use std::collections::HashSet;
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Lines, Write};
use std::path::Path;

use crate::kernel::Kernel;
use crate::multiclass::{MulticlassSvm, PairClassifier};
use crate::smo::Svm;
use crate::{Error, Result};

const HEADER: &str = "margin-abyss model v1";

pub fn save_model(path: &Path, model: &MulticlassSvm) -> Result<()> {
    if model.classifiers.is_empty() {
        return Err(Error::input("cannot save a model without classifiers"));
    }
    let c = model.classifiers[0].svm.c;
    let file = File::create(path).map_err(|error| Error::Io(error.to_string()))?;
    let mut writer = BufWriter::new(file);
    writeln!(writer, "{}", HEADER).map_err(io_error)?;
    writeln!(writer, "classes {}", model.classes).map_err(io_error)?;
    writeln!(writer, "c {c:.17e}").map_err(io_error)?;
    write_kernel(&mut writer, &model.classifiers[0].svm.kernel)?;
    writeln!(writer, "classifiers {}", model.classifiers.len()).map_err(io_error)?;
    for classifier in &model.classifiers {
        writeln!(
            writer,
            "classifier {} {}",
            classifier.positive, classifier.negative
        )
        .map_err(io_error)?;
        writeln!(writer, "bias {:.17e}", classifier.svm.bias).map_err(io_error)?;
        writeln!(writer, "support {}", classifier.svm.support_vectors.len()).map_err(io_error)?;
        for (support, coefficient) in classifier
            .svm
            .support_vectors
            .iter()
            .zip(classifier.svm.coefficients.iter())
        {
            write!(writer, "{coefficient:.17e}").map_err(io_error)?;
            for value in support {
                write!(writer, " {value:.17e}").map_err(io_error)?;
            }
            writeln!(writer).map_err(io_error)?;
        }
    }
    writeln!(writer, "end").map_err(io_error)?;
    writer.flush().map_err(io_error)?;
    Ok(())
}

fn write_kernel<W: Write>(writer: &mut W, kernel: &Kernel) -> Result<()> {
    match kernel {
        Kernel::Linear => writeln!(writer, "kernel linear").map_err(io_error),
        Kernel::Rbf { gamma } => writeln!(writer, "kernel rbf {gamma:.17e}").map_err(io_error),
        Kernel::Polynomial {
            degree,
            coef0,
            gamma,
        } => writeln!(
            writer,
            "kernel polynomial {degree:.17e} {coef0:.17e} {gamma:.17e}"
        )
        .map_err(io_error),
        Kernel::Sigmoid { gamma, coef0 } => writeln!(
            writer,
            "kernel sigmoid {gamma:.17e} {coef0:.17e}"
        )
        .map_err(io_error),
    }
}

pub fn load_model(path: &Path) -> Result<MulticlassSvm> {
    let file = File::open(path).map_err(|error| Error::Io(error.to_string()))?;
    let mut lines = BufReader::new(file).lines();
    let header = next_line(&mut lines)?;
    if header.trim() != HEADER {
        return Err(Error::Parse("unrecognized model header".to_string()));
    }
    let classes = parse_keyed_usize(&next_line(&mut lines)?, "classes")?;
    if classes < 2 {
        return Err(Error::Parse("classes must be at least two".to_string()));
    }
    let c = parse_keyed_f64(&next_line(&mut lines)?, "c")?;
    if !c.is_finite() || c <= 0.0 {
        return Err(Error::Parse("C must be positive".to_string()));
    }
    let kernel_line = next_line(&mut lines)?;
    let kernel = parse_kernel(&kernel_line)?;
    let declared = parse_keyed_usize(&next_line(&mut lines)?, "classifiers")?;
    if declared == 0 {
        return Err(Error::Parse("model has no classifiers".to_string()));
    }

    let mut classifiers = Vec::with_capacity(declared);
    let mut seen = HashSet::new();
    for _ in 0..declared {
        let head = next_line(&mut lines)?;
        let rest = head
            .trim()
            .strip_prefix("classifier ")
            .ok_or_else(|| Error::Parse("missing classifier header".to_string()))?;
        let mut parts = rest.split_whitespace();
        let positive: usize = parts
            .next()
            .ok_or_else(|| Error::Parse("classifier is missing a positive class".to_string()))?
            .parse()
            .map_err(|_| Error::Parse("positive class is not an integer".to_string()))?;
        let negative: usize = parts
            .next()
            .ok_or_else(|| Error::Parse("classifier is missing a negative class".to_string()))?
            .parse()
            .map_err(|_| Error::Parse("negative class is not an integer".to_string()))?;
        if parts.next().is_some() {
            return Err(Error::Parse("extra classifier fields".to_string()));
        }
        if positive >= classes || negative >= classes || positive >= negative {
            return Err(Error::Parse("invalid classifier class pair".to_string()));
        }
        if !seen.insert((positive, negative)) {
            return Err(Error::Parse("duplicate classifier class pair".to_string()));
        }
        let bias = parse_keyed_f64(&next_line(&mut lines)?, "bias")?;
        if !bias.is_finite() {
            return Err(Error::Parse("bias must be finite".to_string()));
        }
        let support_count = parse_keyed_usize(&next_line(&mut lines)?, "support")?;
        let mut support_vectors = Vec::with_capacity(support_count);
        let mut coefficients = Vec::with_capacity(support_count);
        let mut dimensions: Option<usize> = None;
        for _ in 0..support_count {
            let line = next_line(&mut lines)?;
            let mut values = line.split_whitespace();
            let coefficient: f64 = values
                .next()
                .ok_or_else(|| Error::Parse("support line is empty".to_string()))?
                .parse()
                .map_err(|_| Error::Parse("support coefficient is not numeric".to_string()))?;
            if !coefficient.is_finite() {
                return Err(Error::Parse("support coefficient is not finite".to_string()));
            }
            let features = values
                .map(|value| {
                    value
                        .parse::<f64>()
                        .map_err(|_| Error::Parse("support feature is not numeric".to_string()))
                })
                .collect::<Result<Vec<f64>>>()?;
            if features.is_empty() {
                return Err(Error::Parse("support vector has no features".to_string()));
            }
            if features.iter().any(|value| !value.is_finite()) {
                return Err(Error::Parse("support feature is not finite".to_string()));
            }
            match dimensions {
                Some(expected) if expected != features.len() => {
                    return Err(Error::Parse("support vector dimension mismatch".to_string()))
                }
                None => dimensions = Some(features.len()),
                _ => {}
            }
            support_vectors.push(features);
            coefficients.push(coefficient);
        }
        classifiers.push(PairClassifier {
            positive,
            negative,
            svm: Svm {
                kernel: kernel.clone(),
                c,
                bias,
                support_vectors,
                coefficients,
                alpha: None,
            },
        });
    }
    if next_line(&mut lines)?.trim() != "end" {
        return Err(Error::Parse("model is missing the end marker".to_string()));
    }
    Ok(MulticlassSvm {
        classes,
        classifiers,
    })
}

fn parse_kernel(line: &str) -> Result<Kernel> {
    let mut parts = line.split_whitespace();
    let keyword = parts
        .next()
        .ok_or_else(|| Error::Parse("kernel line is empty".to_string()))?;
    if keyword != "kernel" {
        return Err(Error::Parse("missing kernel line".to_string()));
    }
    let name = parts
        .next()
        .ok_or_else(|| Error::Parse("kernel name is missing".to_string()))?;
    let mut numbers = Vec::new();
    for part in parts {
        numbers.push(
            part.parse::<f64>()
                .map_err(|_| Error::Parse("kernel parameter is not numeric".to_string()))?,
        );
    }
    match name {
        "linear" if numbers.is_empty() => Ok(Kernel::Linear),
        "rbf" if numbers.len() == 1 => Kernel::rbf(numbers[0]),
        "polynomial" if numbers.len() == 3 => {
            Kernel::polynomial(numbers[0], numbers[1], numbers[2])
        }
        "sigmoid" if numbers.len() == 2 => Kernel::sigmoid(numbers[0], numbers[1]),
        _ => Err(Error::Parse("invalid kernel declaration".to_string())),
    }
}

fn next_line(lines: &mut Lines<BufReader<File>>) -> Result<String> {
    loop {
        match lines.next() {
            Some(Ok(line)) => {
                if line.trim().is_empty() {
                    continue;
                }
                return Ok(line);
            }
            Some(Err(error)) => return Err(Error::Io(error.to_string())),
            None => return Err(Error::Parse("unexpected end of model file".to_string())),
        }
    }
}

fn parse_keyed_usize(line: &str, key: &str) -> Result<usize> {
    let value = line
        .trim()
        .strip_prefix(key)
        .ok_or_else(|| Error::Parse(format!("missing {key} line")))?
        .trim();
    value
        .parse()
        .map_err(|_| Error::Parse(format!("{key} is not an integer")))
}

fn parse_keyed_f64(line: &str, key: &str) -> Result<f64> {
    let value = line
        .trim()
        .strip_prefix(key)
        .ok_or_else(|| Error::Parse(format!("missing {key} line")))?
        .trim();
    value
        .parse()
        .map_err(|_| Error::Parse(format!("{key} is not numeric")))
}

fn io_error(error: std::io::Error) -> Error {
    Error::Io(error.to_string())
}

#[cfg(test)]
mod tests {
    use super::{load_model, save_model};
    use crate::dataset::Dataset;
    use crate::kernel::Kernel;
    use crate::multiclass::MulticlassSvm;
    use crate::smo::SvmConfig;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn path() -> std::path::PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|duration| duration.as_nanos())
            .unwrap_or(0);
        std::env::temp_dir().join(format!("margin-abyss-{nanos}.model"))
    }

    #[test]
    fn round_trip_preserves_predictions() {
        let dataset = Dataset::new(
            vec![
                vec![-1.0, -1.0],
                vec![-0.8, -0.9],
                vec![1.0, 1.0],
                vec![0.9, 1.1],
                vec![1.0, -1.0],
                vec![0.8, -0.8],
            ],
            vec![0, 0, 1, 1, 2, 2],
            3,
        )
        .unwrap();
        let config = SvmConfig {
            kernel: Kernel::rbf(0.5).unwrap(),
            c: 1.0,
            tolerance: 1e-3,
            max_iterations: 500,
            cache_size: 16,
        };
        let model = MulticlassSvm::train(&dataset, &config).unwrap();
        let path = path();
        save_model(&path, &model).unwrap();
        let loaded = load_model(&path).unwrap();
        assert_eq!(model.classes, loaded.classes);
        assert_eq!(model.classifiers.len(), loaded.classifiers.len());
        for sample in &dataset.samples {
            assert_eq!(model.predict(sample).unwrap(), loaded.predict(sample).unwrap());
        }
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn rejects_bad_header() {
        let path = path();
        std::fs::write(&path, "not a model\n").unwrap();
        assert!(load_model(&path).is_err());
        let _ = std::fs::remove_file(path);
    }
}

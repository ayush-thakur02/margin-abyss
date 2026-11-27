// SPDX-License-Identifier: MIT
//! Command-line training, evaluation, and inspection for the SVM.

use std::collections::HashMap;
use std::path::Path;

use margin_abyss::dataset::Dataset;
use margin_abyss::kernel::Kernel;
use margin_abyss::model::{load_model, save_model};
use margin_abyss::multiclass::MulticlassSvm;
use margin_abyss::smo::SvmConfig;
use margin_abyss::Result;

#[derive(Clone, Debug)]
struct Options {
    csv: Option<String>,
    libsvm: Option<String>,
    model: Option<String>,
    out: Option<String>,
    kernel: String,
    gamma: f64,
    degree: f64,
    coef0: f64,
    c: f64,
    tolerance: f64,
    iterations: usize,
    cache: usize,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            csv: None,
            libsvm: None,
            model: None,
            out: None,
            kernel: "rbf".to_string(),
            gamma: 1.0,
            degree: 3.0,
            coef0: 1.0,
            c: 1.0,
            tolerance: 1e-3,
            iterations: 1_000,
            cache: 64,
        }
    }
}

fn main() {
    if let Err(error) = run() {
        eprintln!("error: {error}");
        std::process::exit(1);
    }
}

fn run() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        print_usage();
        return Ok(());
    }
    let mut options = Options::default();
    parse_options(&args[2..], &mut options)?;
    match args[1].as_str() {
        "train" => train(&options),
        "eval" => evaluate(&options),
        "predict" => predict(&options),
        "inspect" => inspect(&options),
        "help" | "--help" | "-h" => {
            print_usage();
            Ok(())
        }
        other => Err(margin_abyss::Error::input(format!(
            "unknown command {other:?}; run with --help"
        ))),
    }
}

fn train(options: &Options) -> Result<()> {
    let dataset = load_dataset(options)?;
    let kernel = build_kernel(options)?;
    let config = SvmConfig {
        kernel,
        c: options.c,
        tolerance: options.tolerance,
        max_iterations: options.iterations,
        cache_size: options.cache,
    };
    let model = MulticlassSvm::train(&dataset, &config)?;
    let accuracy = model.accuracy(&dataset)?;
    println!(
        "command=train samples={} features={} classes={} classifiers={}",
        dataset.samples.len(),
        dataset.dimensions(),
        dataset.classes,
        model.classifiers.len()
    );
    println!("kernel={}", model.classifiers[0].svm.kernel.name());
    println!("support_counts={:?}", model.support_counts());
    println!("train_accuracy={accuracy:.4}");
    if let Some(path) = &options.out {
        save_model(Path::new(path.as_str()), &model)?;
        println!("saved={path}");
    }
    Ok(())
}

fn evaluate(options: &Options) -> Result<()> {
    let dataset = load_dataset(options)?;
    let model = load_required_model(options)?;
    if dataset.classes > model.classes {
        eprintln!(
            "warning: dataset has {} classes but the model supports {}",
            dataset.classes, model.classes
        );
    }
    let predictions = model.predict_dataset(&dataset)?;
    let accuracy = dataset.accuracy(&predictions)?;
    let support_counts = model.support_counts();
    println!(
        "samples={} features={} classes={} accuracy={accuracy:.4}",
        dataset.samples.len(),
        dataset.dimensions(),
        dataset.classes
    );
    println!("support_counts={support_counts:?}");
    Ok(())
}

fn predict(options: &Options) -> Result<()> {
    let dataset = load_dataset(options)?;
    let model = load_required_model(options)?;
    let predictions = model.predict_dataset(&dataset)?;
    println!("row,prediction,actual");
    for (row, (prediction, label)) in predictions.iter().zip(dataset.labels.iter()).enumerate() {
        println!("{row},{prediction},{label}");
    }
    Ok(())
}

fn inspect(options: &Options) -> Result<()> {
    let model = load_required_model(options)?;
    println!("classes={}", model.classes);
    println!("classifiers={}", model.classifiers.len());
    println!("kernel={}", model.classifiers[0].svm.kernel.name());
    println!("c={:.6}", model.classifiers[0].svm.c);
    println!("support_counts={:?}", model.support_counts());
    for classifier in &model.classifiers {
        println!(
            "pair=({}, {}) bias={:.6} support={}",
            classifier.positive,
            classifier.negative,
            classifier.svm.bias,
            classifier.svm.support_count()
        );
    }
    Ok(())
}

fn build_kernel(options: &Options) -> Result<Kernel> {
    match options.kernel.as_str() {
        "linear" => Ok(Kernel::Linear),
        "rbf" => Kernel::rbf(options.gamma),
        "polynomial" | "poly" => {
            Kernel::polynomial(options.degree, options.coef0, options.gamma)
        }
        "sigmoid" => Kernel::sigmoid(options.gamma, options.coef0),
        other => Err(margin_abyss::Error::input(format!(
            "unknown kernel {other:?}"
        ))),
    }
}

fn load_dataset(options: &Options) -> Result<Dataset> {
    match (&options.csv, &options.libsvm) {
        (Some(_), Some(_)) => Err(margin_abyss::Error::input(
            "provide exactly one of --csv and --libsvm",
        )),
        (Some(path), None) => Dataset::from_csv(Path::new(path.as_str())),
        (None, Some(path)) => Dataset::from_libsvm(Path::new(path.as_str())),
        (None, None) => Err(margin_abyss::Error::input(
            "provide --csv PATH or --libsvm PATH",
        )),
    }
}

fn load_required_model(options: &Options) -> Result<MulticlassSvm> {
    let path = options
        .model
        .as_ref()
        .ok_or_else(|| margin_abyss::Error::input("--model PATH is required"))?;
    load_model(Path::new(path.as_str()))
}

fn parse_options(args: &[String], options: &mut Options) -> Result<()> {
    let mut index = 0;
    while index < args.len() {
        if !args[index].starts_with("--") || index + 1 >= args.len() {
            index += 1;
            continue;
        }
        let name = args[index].as_str();
        let value = args[index + 1].as_str();
        match name {
            "--csv" => options.csv = Some(value.to_string()),
            "--libsvm" => options.libsvm = Some(value.to_string()),
            "--model" => options.model = Some(value.to_string()),
            "--out" => options.out = Some(value.to_string()),
            "--kernel" => options.kernel = value.to_string(),
            "--gamma" => options.gamma = parse_f64(value, name)?,
            "--degree" => options.degree = parse_f64(value, name)?,
            "--coef0" => options.coef0 = parse_f64(value, name)?,
            "--c" => options.c = parse_f64(value, name)?,
            "--tolerance" => options.tolerance = parse_f64(value, name)?,
            "--iterations" => options.iterations = parse_usize(value, name)?,
            "--cache" => options.cache = parse_usize(value, name)?,
            other => {
                return Err(margin_abyss::Error::input(format!(
                    "unknown option {other:?}"
                )))
            }
        }
        index += 2;
    }
    Ok(())
}

fn parse_usize(value: &str, name: &str) -> Result<usize> {
    value
        .parse()
        .map_err(|_| margin_abyss::Error::input(format!("{name} must be an integer")))
}

fn parse_f64(value: &str, name: &str) -> Result<f64> {
    value
        .parse()
        .map_err(|_| margin_abyss::Error::input(format!("{name} must be numeric")))
}

fn print_usage() {
    println!(
        "\
margin-abyss — kernel SVM via sequential minimal optimization

USAGE:
  margin-abyss <command> [options]

COMMANDS:
  train     Train a one-vs-one multiclass SVM
  eval      Evaluate a saved model on a dataset
  predict   Print one prediction per row
  inspect   Print model structure and support counts
  help      Show this message

DATA OPTIONS:
  --csv PATH        Numeric CSV; last column is the label
  --libsvm PATH     libsvm-format sparse file (1-based indices)

TRAINING OPTIONS:
  --kernel NAME     linear, rbf, polynomial, or sigmoid (default: rbf)
  --gamma F         Kernel gamma (default: 1.0)
  --degree F        Polynomial degree (default: 3.0)
  --coef0 F         Polynomial/sigmoid offset (default: 1.0)
  --c F             Soft-margin C (default: 1.0)
  --tolerance F     KKT tolerance (default: 0.001)
  --iterations N    Maximum SMO iterations (default: 1000)
  --cache N         Kernel columns kept in cache (default: 64)
  --out PATH        Save the trained model

MODEL OPTIONS:
  --model PATH      Model for eval, predict, or inspect

EXAMPLES:
  margin-abyss train --csv data.csv --kernel rbf --gamma 0.5 --c 2 --out svm.model
  margin-abyss eval --csv test.csv --model svm.model
  margin-abyss predict --csv test.csv --model svm.model"
    );
}

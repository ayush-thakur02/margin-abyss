// SPDX-License-Identifier: MIT
//! Model serialization tests.

use std::time::{SystemTime, UNIX_EPOCH};

use margin_abyss::dataset::Dataset;
use margin_abyss::kernel::Kernel;
use margin_abyss::model::{load_model, save_model};
use margin_abyss::multiclass::MulticlassSvm;
use margin_abyss::smo::SvmConfig;

fn path() -> std::path::PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_nanos())
        .unwrap_or(0);
    std::env::temp_dir().join(format!("margin-abyss-model-{nanos}.txt"))
}

fn dataset() -> Dataset {
    let mut samples = Vec::new();
    let mut labels = Vec::new();
    let centers = [[-2.0, -2.0], [2.0, -2.0], [0.0, 2.0]];
    for (label, center) in centers.iter().enumerate() {
        for index in 0..12 {
            samples.push(vec![
                center[0] + 0.05 * (index as f64 % 4.0),
                center[1] + 0.05 * (index as f64 % 3.0),
            ]);
            labels.push(label);
        }
    }
    Dataset::new(samples, labels, 3).unwrap()
}

#[test]
fn round_trip_keeps_predictions() {
    let dataset = dataset();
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
fn rejects_corrupt_file() {
    let path = path();
    std::fs::write(&path, "margin-abyss model v1\nclasses 3\n").unwrap();
    assert!(load_model(&path).is_err());
    let _ = std::fs::remove_file(path);
}

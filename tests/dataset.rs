// SPDX-License-Identifier: MIT
//! CSV and libsvm loader tests.

use std::time::{SystemTime, UNIX_EPOCH};

use margin_abyss::dataset::Dataset;

fn path(extension: &str) -> std::path::PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_nanos())
        .unwrap_or(0);
    std::env::temp_dir().join(format!("margin-abyss-{nanos}.{extension}"))
}

#[test]
fn csv_without_header_is_supported() {
    let path = path("csv");
    std::fs::write(&path, "0,0,0\n1,1,1\n2,2,0\n").unwrap();
    let dataset = Dataset::from_csv(&path).unwrap();
    assert_eq!(dataset.samples.len(), 3);
    assert_eq!(dataset.dimensions(), 2);
    assert_eq!(dataset.classes, 2);
    let _ = std::fs::remove_file(path);
}

#[test]
fn csv_rejects_ragged_rows() {
    let path = path("csv");
    std::fs::write(&path, "x,y,label\n0,0,a\n1,1,2,b\n").unwrap();
    assert!(Dataset::from_csv(&path).is_err());
    let _ = std::fs::remove_file(path);
}

#[test]
fn libsvm_parses_negative_labels() {
    let path = path("libsvm");
    std::fs::write(
        &path,
        "-1 1:0.5 2:1.0\n+1 1:1.0 2:0.0\n-1 1:0.25 2:0.75\n",
    )
    .unwrap();
    let dataset = Dataset::from_libsvm(&path).unwrap();
    assert_eq!(dataset.samples.len(), 3);
    assert_eq!(dataset.samples[0], vec![0.5, 1.0]);
    assert_eq!(dataset.labels, vec![0, 1, 0]);
    assert_eq!(dataset.classes, 2);
    let _ = std::fs::remove_file(path);
}

#[test]
fn libsvm_rejects_zero_index() {
    let path = path("libsvm");
    std::fs::write(&path, "+1 0:1.0\n-1 1:1.0\n").unwrap();
    assert!(Dataset::from_libsvm(&path).is_err());
    let _ = std::fs::remove_file(path);
}

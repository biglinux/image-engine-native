// SPDX-License-Identifier: GPL-3.0-or-later
//! The command-line contract of the executables the weights packages ship:
//! exit statuses, stderr lines and an OUTPUT that appears only when whole.
//! The real runs are ignored by default; run them on a release build with
//! the packages installed:
//!
//! ```bash
//! cargo test --release -p image-ai --test executables -- --ignored --test-threads=1
//! ```
#![cfg(feature = "native")]

use std::io::{BufRead, BufReader};
use std::os::unix::process::ExitStatusExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::time::Instant;

use image::{DynamicImage, Rgb, RgbImage};
use image_ai::{ModelInfo, background, denoise, upscale};

const BIREFNET: &str = env!("CARGO_BIN_EXE_birefnet-native");
const REALESRGAN: &str = env!("CARGO_BIN_EXE_realesrgan-native");
const SCUNET: &str = env!("CARGO_BIN_EXE_scunet-native");

/// An empty directory of this test's own.
fn scratch(name: &str) -> PathBuf {
    let directory = std::env::temp_dir().join(format!("image-ai-{name}-{}", std::process::id()));
    std::fs::create_dir(&directory).expect("a new scratch folder");
    directory
}

/// A `width × height` PNG of a smooth gradient with grain, at `path`.
fn photo(path: &Path, width: u32, height: u32) {
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    RgbImage::from_fn(width, height, |x, y| {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        let grain = (seed % 31) as u8;
        Rgb([
            (60 + x % 150) as u8 + grain,
            (80 + y % 120) as u8 + grain,
            140 + grain,
        ])
    })
    .save(path)
    .expect("the input photo is written");
}

fn files_in(directory: &Path) -> Vec<String> {
    let mut names: Vec<String> = std::fs::read_dir(directory)
        .expect("the scratch folder lists")
        .map(|entry| {
            entry
                .expect("an entry")
                .file_name()
                .to_string_lossy()
                .into_owned()
        })
        .collect();
    names.sort();
    names
}

fn stderr_lines(output: &Output) -> Vec<String> {
    String::from_utf8_lossy(&output.stderr)
        .lines()
        .map(str::to_owned)
        .collect()
}

#[test]
fn wrong_arguments_exit_two() {
    let cases: [(&str, &[&str]); 8] = [
        (BIREFNET, &[]),
        (BIREFNET, &["in.png"]),
        (BIREFNET, &["in.png", "out.jpg"]),
        (SCUNET, &["in.png", "out.png", "extra"]),
        (SCUNET, &["in.png", "out.tiff"]),
        (REALESRGAN, &["in.png", "out.png"]),
        (REALESRGAN, &["--scale", "5", "in.png", "out.png"]),
        (REALESRGAN, &["--scale", "x", "in.png", "out.png"]),
    ];
    for (program, arguments) in cases {
        let output = Command::new(program).args(arguments).output().unwrap();
        assert_eq!(
            output.status.code(),
            Some(2),
            "{program} {arguments:?}: {output:?}"
        );
        let last = stderr_lines(&output).pop().unwrap_or_default();
        assert!(
            last.starts_with("Usage: "),
            "{program} {arguments:?}: {last}"
        );
    }
}

#[test]
fn missing_weights_exit_three() {
    let directory = scratch("missing");
    let input = directory.join("in.png");
    photo(&input, 16, 16);
    let cases: [(&str, &ModelInfo, &[&str]); 3] = [
        (BIREFNET, &background::MODEL, &[]),
        (REALESRGAN, &upscale::MODEL, &["--scale", "2"]),
        (SCUNET, &denoise::MODEL, &[]),
    ];
    for (program, model, scale) in cases {
        let output = Command::new(program)
            .args(scale)
            .arg(&input)
            .arg(directory.join("out.png"))
            .env(model.env, directory.join("absent.weights"))
            .output()
            .unwrap();
        assert_eq!(output.status.code(), Some(3), "{program}: {output:?}");
        let last = stderr_lines(&output).pop().unwrap_or_default();
        assert!(
            last.contains(&format!("pacman -S {}", model.package)),
            "{program}: {last}"
        );
    }
    assert_eq!(files_in(&directory), ["in.png"]);
    std::fs::remove_dir_all(&directory).unwrap();
}

#[test]
fn short_memory_exits_four() {
    let directory = scratch("memory");
    let input = directory.join("in.png");
    photo(&input, 16, 16);
    // Admission is checked before the weights load, so any file stands in.
    let weights = directory.join("stand-in.weights");
    std::fs::write(&weights, b"weights").unwrap();
    // An address-space limit far below BiRefNet's 0.6 GiB, far above start-up.
    let output = Command::new("prlimit")
        .arg("--as=300000000")
        .arg(BIREFNET)
        .arg(&input)
        .arg(directory.join("out.png"))
        .env(background::MODEL.env, &weights)
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(4), "{output:?}");
    let last = stderr_lines(&output).pop().unwrap_or_default();
    assert!(last.contains("GiB"), "{last}");
    assert_eq!(files_in(&directory), ["in.png", "stand-in.weights"]);
    std::fs::remove_dir_all(&directory).unwrap();
}

#[test]
fn missing_output_folder_exits_one_before_loading() {
    let directory = scratch("folder");
    let input = directory.join("in.png");
    photo(&input, 16, 16);
    let weights = directory.join("stand-in.weights");
    std::fs::write(&weights, b"weights").unwrap();
    let output = Command::new(SCUNET)
        .arg(&input)
        .arg(directory.join("absent").join("out.png"))
        .env(denoise::MODEL.env, &weights)
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(1), "{output:?}");
    assert_eq!(stderr_lines(&output).len(), 1, "{output:?}");
    std::fs::remove_dir_all(&directory).unwrap();
}

/// Runs `program` on a `width × height` photo; checks the stderr protocol,
/// the OUTPUT's size and that nothing else is left in the folder.
fn real_run(
    model: &ModelInfo,
    program: &str,
    options: &[&str],
    (width, height): (u32, u32),
    expected: (u32, u32),
) -> Option<DynamicImage> {
    if !model.availability().is_ready() {
        // Named weights that are not there are a broken gate, not a skip.
        assert!(
            std::env::var_os(model.env).is_none(),
            "{} names weights that are not ready",
            model.env
        );
        eprintln!(
            "SKIP {}: weights not installed (set {})",
            model.name, model.env
        );
        return None;
    }
    let directory = scratch(model.package);
    let (input, result) = (directory.join("in.png"), directory.join("out.png"));
    photo(&input, width, height);
    let started = Instant::now();
    let output = Command::new(program)
        .args(options)
        .arg(&input)
        .arg(&result)
        .output()
        .expect("the executable starts");
    eprintln!(
        "{program} {options:?} {width}x{height}: {:.2} s",
        started.elapsed().as_secs_f64()
    );
    assert!(output.status.success(), "{output:?}");
    let lines = stderr_lines(&output);
    assert_eq!(
        lines.first().map(String::as_str),
        Some("loading"),
        "{lines:?}"
    );
    let shares: Vec<f32> = lines[1..]
        .iter()
        .map(|line| {
            let share = line.strip_prefix("progress ").expect("only progress lines");
            share.parse().expect("a number")
        })
        .collect();
    assert!(
        shares.iter().all(|share| (0.0..=1.0).contains(share)),
        "{shares:?}"
    );
    assert_eq!(shares.last(), Some(&1.0), "{lines:?}");
    assert_eq!(files_in(&directory), ["in.png", "out.png"]);
    let image = image::open(&result).expect("OUTPUT decodes");
    assert_eq!((image.width(), image.height()), expected);
    std::fs::remove_dir_all(&directory).expect("the scratch folder is removed");
    Some(image)
}

#[test]
#[ignore = "needs the birefnet-native package and a release build (seconds on a CPU)"]
fn birefnet_writes_png_with_alpha() {
    let image = real_run(&background::MODEL, BIREFNET, &[], (96, 64), (96, 64));
    if let Some(image) = image {
        assert!(
            matches!(image, DynamicImage::ImageRgba8(_)),
            "{:?}",
            image.color()
        );
    }
}

#[test]
#[ignore = "needs the realesrgan-native package and a release build"]
fn realesrgan_writes_each_scale() {
    for scale in [2u32, 3, 4] {
        let option = scale.to_string();
        let expected = (96 * scale, 64 * scale);
        real_run(
            &upscale::MODEL,
            REALESRGAN,
            &["--scale", &option],
            (96, 64),
            expected,
        );
    }
}

#[test]
#[ignore = "needs the scunet-native package and a release build (seconds on a CPU)"]
fn scunet_writes_same_size() {
    real_run(&denoise::MODEL, SCUNET, &[], (96, 64), (96, 64));
}

#[test]
#[ignore = "needs the scunet-native package and a release build (seconds on a CPU)"]
fn sigterm_leaves_no_output() {
    if !denoise::MODEL.availability().is_ready() {
        assert!(
            std::env::var_os(denoise::MODEL.env).is_none(),
            "{} names weights that are not ready",
            denoise::MODEL.env
        );
        eprintln!("SKIP {}: weights not installed", denoise::MODEL.name);
        return;
    }
    let directory = scratch("sigterm");
    let input = directory.join("in.png");
    photo(&input, 1200, 900);
    let mut child = Command::new(SCUNET)
        .arg(&input)
        .arg(directory.join("out.png"))
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let mut stderr = BufReader::new(child.stderr.take().unwrap());
    let mut line = String::new();
    while !line.starts_with("progress") {
        line.clear();
        assert_ne!(
            stderr.read_line(&mut line).unwrap(),
            0,
            "stderr closed before progress"
        );
    }
    let terminated = Command::new("kill")
        .arg(child.id().to_string())
        .status()
        .unwrap();
    assert!(terminated.success());
    let status = child.wait().unwrap();
    assert_eq!(status.signal(), Some(15), "{status:?}");
    assert_eq!(files_in(&directory), ["in.png"]);
    std::fs::remove_dir_all(&directory).unwrap();
}

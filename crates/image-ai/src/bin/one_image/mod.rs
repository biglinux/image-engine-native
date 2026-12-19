// SPDX-License-Identifier: GPL-3.0-or-later
//! One image file through one model, for the executables each weights
//! package ships. Other programs call them instead of linking the models.
//!
//! The contract callers rely on: progress goes to stderr as one `loading`
//! line and `progress F` lines (F from 0 to 1), and nothing else on
//! success; a failure ends with one readable sentence on stderr and the
//! exit status says which kind it was. OUTPUT appears only when complete,
//! so a run ended by SIGTERM leaves no OUTPUT behind.

use std::ffi::OsString;
use std::io::Write;
use std::ops::ControlFlow;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use image::codecs::{jpeg::JpegEncoder, png::PngEncoder, webp::WebPEncoder};
use image::{DynamicImage, ImageDecoder, ImageEncoder, ImageFormat, ImageReader};
use image_ai::{AiError, ModelInfo, Stage};

/// Wrong arguments.
const USAGE_ERROR: u8 = 2;
/// The model's weights package is not installed.
const NOT_INSTALLED: u8 = 3;
/// Not enough free memory for the model.
const NO_MEMORY: u8 = 4;
/// JPEG quality of an OUTPUT ending in `.jpg` or `.jpeg`.
const JPEG_QUALITY: u8 = 90;

/// INPUT and OUTPUT, when `arguments` are exactly those two.
pub(crate) fn paths(arguments: Vec<OsString>) -> Option<(PathBuf, PathBuf)> {
    let [input, output] = <[OsString; 2]>::try_from(arguments).ok()?;
    Some((input.into(), output.into()))
}

/// Print `usage` and return the usage error status.
pub(crate) fn usage(usage: &str) -> ExitCode {
    say(usage);
    ExitCode::from(USAGE_ERROR)
}

/// Run `process` with `model` on the image at `input` and write the result
/// to `output`, in the format its extension names among `formats`.
pub(crate) fn process_image(
    model: &ModelInfo,
    input: &Path,
    output: &Path,
    formats: &[ImageFormat],
    usage_text: &str,
    process: impl FnOnce(
        &DynamicImage,
        &mut dyn FnMut(Stage) -> ControlFlow<()>,
    ) -> Result<DynamicImage, AiError>,
) -> ExitCode {
    let Some(format) = ImageFormat::from_path(output)
        .ok()
        .filter(|f| formats.contains(f))
    else {
        let names: Vec<&str> = formats
            .iter()
            .flat_map(|f| f.extensions_str())
            .copied()
            .collect();
        say(&format!("OUTPUT must end in .{}.", names.join(", .")));
        return usage(usage_text);
    };
    if let Err(error) = model.ready_path() {
        return failed(&error);
    }
    // Before the run, which can take minutes.
    let folder = output
        .parent()
        .filter(|folder| !folder.as_os_str().is_empty());
    let folder = folder.unwrap_or(Path::new("."));
    if !folder.is_dir() {
        say(&format!(
            "Could not write {}: its folder does not exist.",
            output.display()
        ));
        return ExitCode::FAILURE;
    }
    if rustix::fs::access(folder, rustix::fs::Access::WRITE_OK).is_err() {
        say(&format!(
            "Could not write {}: its folder cannot be written to.",
            output.display()
        ));
        return ExitCode::FAILURE;
    }
    let (source, icc_profile) = match read(input) {
        Ok(read) => read,
        Err(error) => {
            say(&format!("Could not read {}: {error}", input.display()));
            return ExitCode::FAILURE;
        }
    };
    let result = match process(&source, &mut report_progress()) {
        Ok(result) => result,
        Err(error @ (AiError::Missing { .. } | AiError::Memory { .. })) => return failed(&error),
        Err(error) => {
            say(&format!(
                "{} could not process {}: {error}",
                model.name,
                input.display()
            ));
            return ExitCode::FAILURE;
        }
    };
    drop(source);
    if let Err(error) = write(&result, icc_profile, format, output) {
        say(&format!("Could not write {}: {error}", output.display()));
        return ExitCode::FAILURE;
    }
    ExitCode::SUCCESS
}

/// One line on stderr. A caller that closed stderr still gets OUTPUT and
/// the exit status, so a failed write is not an error of the run. Control
/// characters, which a path may hold, become `?`: a caller reads the last
/// line as the sentence, and `progress` lines by their start.
fn say(line: &str) {
    let mut line: String = line
        .chars()
        .map(|c| if c.is_control() { '?' } else { c })
        .collect();
    line.push('\n');
    let _ = std::io::stderr().write_all(line.as_bytes());
}

/// The exit status of an error the caller handles apart, with its sentence.
fn failed(error: &AiError) -> ExitCode {
    say(&error.to_string());
    match error {
        AiError::Missing { .. } => ExitCode::from(NOT_INSTALLED),
        AiError::Memory { .. } => ExitCode::from(NO_MEMORY),
        _ => ExitCode::FAILURE,
    }
}

/// `loading` once, then each new thousandth of the run.
fn report_progress() -> impl FnMut(Stage) -> ControlFlow<()> {
    let mut loading = false;
    let mut last = None;
    move |stage| {
        match stage {
            // A GPU that fails loads the model again on the CPU.
            Stage::Loading if !loading => {
                loading = true;
                say("loading");
            }
            Stage::Loading => {}
            Stage::Running(share) => {
                let thousandths = (share * 1000.0).round() as u16;
                if last != Some(thousandths) {
                    last = Some(thousandths);
                    say(&format!("progress {:.3}", f32::from(thousandths) / 1000.0));
                }
            }
        }
        ControlFlow::Continue(())
    }
}

/// The image at `path` turned upright, with its ICC profile when that
/// describes RGB, the only colors the models give back. Only a regular file
/// is read, checked on the descriptor opened, so a FIFO put in its place
/// cannot block the run.
fn read(path: &Path) -> image::ImageResult<(DynamicImage, Option<Vec<u8>>)> {
    use std::os::unix::fs::OpenOptionsExt as _;
    let file = std::fs::OpenOptions::new()
        .read(true)
        .custom_flags(rustix::fs::OFlags::NONBLOCK.bits() as i32)
        .open(path)?;
    if !file.metadata()?.is_file() {
        return Err(std::io::Error::other("not a regular file").into());
    }
    let mut decoder = ImageReader::new(std::io::BufReader::new(file))
        .with_guessed_format()?
        .into_decoder()?;
    let icc_profile = decoder
        .icc_profile()?
        .filter(|profile| profile.get(16..20) == Some(b"RGB ".as_slice()));
    let orientation = decoder.orientation()?;
    let mut image = DynamicImage::from_decoder(decoder)?;
    image.apply_orientation(orientation);
    Ok((image, icc_profile))
}

/// Encode `image` and publish it at `output` by a rename, so OUTPUT is
/// either the whole new file or untouched. The file is encoded in memory
/// first, which keeps the temporary file's life to the write itself.
fn write(
    image: &DynamicImage,
    icc_profile: Option<Vec<u8>>,
    format: ImageFormat,
    output: &Path,
) -> image::ImageResult<()> {
    let mut bytes = Vec::new();
    match format {
        ImageFormat::Jpeg => encode(
            image,
            icc_profile,
            JpegEncoder::new_with_quality(&mut bytes, JPEG_QUALITY),
        ),
        ImageFormat::WebP => encode(image, icc_profile, WebPEncoder::new_lossless(&mut bytes)),
        _ => encode(image, icc_profile, PngEncoder::new(&mut bytes)),
    }?;
    publish(&bytes, output).map_err(image::ImageError::from)
}

/// Put `bytes` at `output` whole, by a rename. They are written to an
/// unnamed file in `output`'s folder first, so a run killed meanwhile
/// leaves nothing; a file system without unnamed files gets a named one.
fn publish(bytes: &[u8], output: &Path) -> std::io::Result<()> {
    use rustix::fs::{AtFlags, CWD, Mode, OFlags};
    let folder = output
        .parent()
        .filter(|folder| !folder.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let unnamed = rustix::fs::open(
        folder,
        OFlags::TMPFILE | OFlags::WRONLY | OFlags::CLOEXEC,
        Mode::from_raw_mode(0o666),
    );
    let mut file = match unnamed {
        Ok(fd) => std::fs::File::from(fd),
        Err(rustix::io::Errno::OPNOTSUPP | rustix::io::Errno::ISDIR) => {
            return publish_named(bytes, output);
        }
        Err(error) => return Err(error.into()),
    };
    file.write_all(bytes)?;
    file.sync_all()?;
    let unnamed = format!("/proc/self/fd/{}", std::os::fd::AsRawFd::as_raw_fd(&file));
    for attempt in 0..100_u32 {
        let temporary = output.with_file_name(temporary_name(attempt));
        match rustix::fs::linkat(
            CWD,
            unnamed.as_str(),
            CWD,
            &temporary,
            AtFlags::SYMLINK_FOLLOW,
        ) {
            Ok(()) => {
                let renamed = std::fs::rename(&temporary, output);
                if renamed.is_err() {
                    let _ = std::fs::remove_file(&temporary);
                }
                return renamed;
            }
            Err(rustix::io::Errno::EXIST) => {}
            Err(error) => return Err(error.into()),
        }
    }
    Err(std::io::ErrorKind::AlreadyExists.into())
}

/// [`publish`] through a named temporary file, removed when the run fails
/// to publish it; a run killed meanwhile leaves it behind.
fn publish_named(bytes: &[u8], output: &Path) -> std::io::Result<()> {
    let (temporary, mut file) = temporary_beside(output)?;
    let published = file
        .write_all(bytes)
        .and_then(|()| file.sync_all())
        .and_then(|()| std::fs::rename(&temporary, output));
    if published.is_err() {
        // The publication error is the one to report; a temporary file that
        // cannot be removed either is left as it is.
        let _ = std::fs::remove_file(&temporary);
    }
    published
}

/// A hidden name of this run's own, short whatever the length of OUTPUT's.
fn temporary_name(attempt: u32) -> String {
    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |since| since.subsec_nanos());
    format!(".image-ai-{}-{stamp:x}-{attempt}.tmp", std::process::id())
}

/// A new file of this run's own in `output`'s folder, short whatever the
/// length of `output`'s name, and never one another program made there.
fn temporary_beside(output: &Path) -> std::io::Result<(PathBuf, std::fs::File)> {
    for attempt in 0..100_u32 {
        let temporary = output.with_file_name(temporary_name(attempt));
        match std::fs::File::create_new(&temporary) {
            Ok(file) => return Ok((temporary, file)),
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {}
            Err(error) => return Err(error),
        }
    }
    Err(std::io::ErrorKind::AlreadyExists.into())
}

/// `image` through `encoder`, with the source's ICC profile when it had one.
/// The encoders of all three formats take a profile.
fn encode(
    image: &DynamicImage,
    icc_profile: Option<Vec<u8>>,
    mut encoder: impl ImageEncoder,
) -> image::ImageResult<()> {
    if let Some(profile) = icc_profile {
        encoder
            .set_icc_profile(profile)
            .map_err(image::ImageError::Unsupported)?;
    }
    image.write_with_encoder(encoder)
}

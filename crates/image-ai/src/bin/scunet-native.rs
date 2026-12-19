// SPDX-License-Identifier: GPL-3.0-or-later
//! `scunet-native INPUT OUTPUT`: remove noise and compression artifacts from
//! one image.

mod one_image;

use std::process::ExitCode;

use image::ImageFormat;
use image_ai::denoise;

const USAGE: &str = "Usage: scunet-native INPUT OUTPUT";

fn main() -> ExitCode {
    let Some((input, output)) = one_image::paths(std::env::args_os().skip(1).collect()) else {
        return one_image::usage(USAGE);
    };
    one_image::process_image(
        &denoise::MODEL,
        &input,
        &output,
        &[ImageFormat::Png, ImageFormat::Jpeg, ImageFormat::WebP],
        USAGE,
        |image, progress| denoise::denoise(image, progress),
    )
}

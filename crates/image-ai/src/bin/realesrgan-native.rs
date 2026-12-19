// SPDX-License-Identifier: GPL-3.0-or-later
//! `realesrgan-native --scale 2|3|4 INPUT OUTPUT`: enlarge one image with
//! Real-ESRGAN.

mod one_image;

use std::process::ExitCode;

use image::ImageFormat;
use image_ai::upscale;

const USAGE: &str = "Usage: realesrgan-native --scale 2|3|4 INPUT OUTPUT";

fn main() -> ExitCode {
    let mut arguments: Vec<_> = std::env::args_os().skip(1).collect();
    if arguments.len() != 4 || arguments[0] != "--scale" {
        return one_image::usage(USAGE);
    }
    let scale = arguments[1]
        .to_str()
        .and_then(|scale| scale.parse::<u8>().ok());
    let Some(scale) = scale.filter(|scale| upscale::FACTORS.contains(scale)) else {
        return one_image::usage(USAGE);
    };
    let Some((input, output)) = one_image::paths(arguments.split_off(2)) else {
        return one_image::usage(USAGE);
    };
    one_image::process_image(
        &upscale::MODEL,
        &input,
        &output,
        &[ImageFormat::Png, ImageFormat::Jpeg, ImageFormat::WebP],
        USAGE,
        |image, progress| upscale::upscale(image, scale, upscale::Method::RealEsrgan, progress),
    )
}

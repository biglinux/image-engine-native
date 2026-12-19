// SPDX-License-Identifier: GPL-3.0-or-later
//! `birefnet-native INPUT OUTPUT`: remove the background of one image into a
//! PNG with alpha.

mod one_image;

use std::process::ExitCode;

use image_ai::background;

const USAGE: &str = "Usage: birefnet-native INPUT OUTPUT.png";

fn main() -> ExitCode {
    let Some((input, output)) = one_image::paths(std::env::args_os().skip(1).collect()) else {
        return one_image::usage(USAGE);
    };
    one_image::process_image(
        &background::MODEL,
        &input,
        &output,
        &[image::ImageFormat::Png],
        USAGE,
        |image, progress| background::remove_background_with_progress(image, progress),
    )
}

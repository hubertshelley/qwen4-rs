//! The Studio's mark: the web Studio's own `favicon.svg`, drawn by the SVG
//! engine so it follows no appearance of its own.

use nsh_core::{element::ImageSrc, prelude::*};

/// The web Studio's logo, as it ships in `apps/studio/public`.
const LOGO: &str = include_str!("../../../studio/public/favicon.svg");

/// The logo at `size` points.
pub fn logo(size: f32) -> impl IntoElement {
    view()
        .size(px(size))
        .items_center()
        .justify_center()
        .child(svg(ImageSrc::svg_markup(LOGO)).size(px(size)))
}

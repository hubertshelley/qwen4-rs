//! The web Studio's own colors: the handful it names in its classes, for the
//! pages that draw their own cards (the Music page's tan aside, its white
//! cards on the cream page), light and dark.

use nsh_core::prelude::*;

/// The page: `#FAF9F5`, `#141413` at night.
#[must_use]
pub fn page() -> AdaptiveColor {
    AdaptiveColor::rgb(0x00FA_F9F5, 0x0014_1413)
}

/// A card on the page.
#[must_use]
pub fn card() -> AdaptiveColor {
    AdaptiveColor::rgb(0x00FF_FFFF, 0x001C_1C1A)
}

/// A box inside a card: the page's own cream.
#[must_use]
pub fn inner() -> AdaptiveColor {
    page()
}

/// The tan a segmented control's track, a chip or the left column sits on.
#[must_use]
pub fn track() -> AdaptiveColor {
    AdaptiveColor::rgb(0x00F5_F3EC, 0x0014_1413)
}

/// The left column of a page laid out in two.
#[must_use]
pub fn aside() -> AdaptiveColor {
    AdaptiveColor::rgb(0x00F5_F3EC, 0x0018_1816)
}

/// A card's border.
#[must_use]
pub fn border() -> AdaptiveColor {
    AdaptiveColor::rgb(0x00E5_E2D9, 0x002E_2E2B)
}

/// The softer border of a box inside a card.
#[must_use]
pub fn border_soft() -> AdaptiveColor {
    AdaptiveColor::rgb(0x00EC_E9DF, 0x002A_2A27)
}

/// The page's own border (the band under the header, the column divide).
#[must_use]
pub fn border_page() -> AdaptiveColor {
    AdaptiveColor::rgb(0x00E5_E2D9, 0x002A_2A27)
}

/// Text: `#141413`.
#[must_use]
pub fn text() -> AdaptiveColor {
    AdaptiveColor::rgb(0x0014_1413, 0x00F4_F3EE)
}

/// A paragraph: `#57564F`.
#[must_use]
pub fn text_body() -> AdaptiveColor {
    AdaptiveColor::rgb(0x0057_564F, 0x00B5_B3AB)
}

/// A label: `#6B6A64`.
#[must_use]
pub fn text_muted() -> AdaptiveColor {
    AdaptiveColor::rgb(0x006B_6A64, 0x009E_9C94)
}

/// A hint, a figure's name: `#8C8A82`.
#[must_use]
pub fn text_subtle() -> AdaptiveColor {
    AdaptiveColor::rgb(0x008C_8A82, 0x008A_8880)
}

/// The brand's orange.
#[must_use]
pub fn accent() -> AdaptiveColor {
    AdaptiveColor::rgb(0x00D9_7757, 0x00D9_7757)
}

/// The brand's orange, pressed or in text.
#[must_use]
pub fn accent_deep() -> AdaptiveColor {
    AdaptiveColor::rgb(0x00C6_6545, 0x00E8_9174)
}

/// White, as the segment chosen out of a track.
#[must_use]
pub fn segment() -> AdaptiveColor {
    AdaptiveColor::rgb(0x00FF_FFFF, 0x0026_2624)
}

/// Something finished, ready, saved.
#[must_use]
pub fn ok() -> AdaptiveColor {
    AdaptiveColor::rgb(0x0004_7857, 0x006E_E7B7)
}

/// Something that failed, or the one thing that cannot be undone.
#[must_use]
pub fn danger() -> AdaptiveColor {
    AdaptiveColor::rgb(0x00DC_2626, 0x00FC_A5A5)
}

/// The dot before an idle card's title: `#B8B5AC`.
#[must_use]
pub fn idle_dot() -> AdaptiveColor {
    AdaptiveColor::rgb(0x00B8_B5AC, 0x005A_5852)
}

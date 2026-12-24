//! The light-list page of the late visibility buffer (`PH_RT_LATE`).
//!
//! A late light draw takes one of the 32 visibility bits for the whole frame, which suits the
//! game's own light draws (one light each). Lights a game shades many at a time in one pass (a
//! list of flash, glow or placed lights, looped over per pixel) need a bit per light instead,
//! and the frame's 32 are not enough for both. So each half of the late buffer has a second
//! page after the draws' one, with the same three words an entry (the lit bits, the filed bits,
//! then the distance the entry filed from, as an f32), but one entry per *filing* pixel: with a
//! ray every `step` pixels each way, entry `(y / step) * (width / step + 1) + x / step`. Its 32
//! bits are 32 light slots the game assigns (a light keeps its slot from frame to frame, so the
//! next frame reads its own answer).
//!
//! Layout of the buffer in words, for `vis_px` pixels: half 0's draw page (`3 * vis_px`), half
//! 0's list page (`3 * list_px`), then half 1 the same. One half is [`half_words`] long, so the
//! frame's one clear covers both of its pages. Light draws and exchange draws get the half's
//! length in their push constants (`pad`), the half they file into (`base`), the list page's
//! offset in a half (`list`) and the step (`on`).
//!
//! The trace kernels need no change: a request names the word and the bit it clears.

/// Entries past `vis_px / step²` (the extra row and column of filing pixels a target whose
/// size isn't a multiple of the step has): `(width + height) / step + 1` for targets up to 4096
/// a side, rounded up.
pub const SLACK: u32 = 8448;

/// The ray spacing in force, kept to what the backend allows (1 to 8).
#[must_use]
pub const fn clamp_step(step: u32) -> u32 {
    if step < 1 {
        1
    } else if step > 8 {
        8
    } else {
        step
    }
}

/// List-page entries a half holds for `vis_px` pixels at `step`.
#[must_use]
pub const fn list_px(vis_px: u32, step: u32) -> u32 {
    let s = clamp_step(step);
    vis_px / (s * s) + SLACK
}

/// Words in one half: the draw page, then the list page.
#[must_use]
pub const fn half_words(vis_px: u32, step: u32) -> u64 {
    3 * (vis_px as u64 + list_px(vis_px, step) as u64)
}

/// The list-page entry of filing pixel `(x, y)` on a target `width` wide (what the shaders
/// compute).
#[must_use]
pub const fn entry(x: u32, y: u32, width: u32, step: u32) -> u32 {
    let s = clamp_step(step);
    (y / s) * (width / s + 1) + x / s
}

/// [`list_px`] for the backend.
#[unsafe(no_mangle)]
pub extern "C" fn ph_rt_list_px(vis_px: u32, step: u32) -> u32 {
    list_px(vis_px, step)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_filing_pixel_of_a_target_fits_its_page() {
        for (w, h) in [
            (1, 1),
            (7, 5),
            (1280, 720),
            (1281, 721),
            (2560, 1440),
            (3360, 1440),
            (4095, 4095),
            (4096, 4096),
            (4096, 1),
        ] {
            for step in 1..=8 {
                let last = entry(w - 1, h - 1, w, step);
                assert!(last < list_px(w * h, step), "{w}x{h} step {step}: {last}");
            }
        }
    }

    #[test]
    fn filing_pixels_have_their_own_entries() {
        let (w, h, step) = (37, 23, 2);
        let mut seen = std::collections::HashSet::new();
        for y in (0..h).step_by(step as usize) {
            for x in (0..w).step_by(step as usize) {
                assert!(seen.insert(entry(x, y, w, step)), "({x}, {y})");
            }
        }
        // Pixels between filing pixels share the entry of the one they round down to.
        assert_eq!(entry(5, 3, w, step), entry(4, 2, w, step));
    }

    #[test]
    fn a_half_is_both_pages() {
        assert_eq!(half_words(100, 2), 3 * (100 + 25 + u64::from(SLACK)));
        assert_eq!(ph_rt_list_px(64, 0), 64 + SLACK);
        assert_eq!(list_px(64, 99), 1 + SLACK);
    }
}

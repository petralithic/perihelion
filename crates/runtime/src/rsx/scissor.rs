//! The guest scissor intersected with a render target, in the target's sample grid.
//!
//! Ported from ps3recomp's `libs/video/rsx_draw_engine.c` (`eng_scissor_rect`), MIT, see
//! CREDITS.md, with upstream #811: a scissor the game wrote with a zero width or height is
//! empty, and draws under it are dropped.
//!
//! The nv40 reset is a full 4096x4096 window and a never-written register reads 0, which is no
//! scissor: only a real game scissor narrows anything. A register the game wrote with a zero
//! dimension is something else, an empty scissor. A game's empty gauge fill (a long quad cut
//! down to the gauge's value) is exactly that, and drawn unclipped it runs to the edge of the
//! screen. Only a register written with a zero dimension makes it empty, so a title that writes
//! one register and never the other draws as before.

/// The guest's scissor registers and what the rectangle is taken against.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Scissor {
    /// `SET_SCISSOR_HORIZONTAL`: x in the low half, width in the high half, in pixels.
    pub horizontal: u32,
    /// `SET_SCISSOR_VERTICAL`: y and height, the same way.
    pub vertical: u32,
    /// Whether the game has written each register.
    pub horizontal_written: bool,
    pub vertical_written: bool,
    /// Samples per pixel along x and y (antialiasing).
    pub aa_x: u32,
    pub aa_y: u32,
}

/// The scissor intersected with a `w` x `h` target, as `[x, y, w, h]` in the target's sample
/// grid. A zero width or height means nothing is drawn: a written-empty scissor, or one wholly
/// outside the target.
#[must_use]
pub const fn rect(s: Scissor, width: u32, height: u32) -> [u32; 4] {
    let x = (s.horizontal & 0xFFFF).wrapping_mul(s.aa_x);
    let sw = (s.horizontal >> 16).wrapping_mul(s.aa_x);
    let y = (s.vertical & 0xFFFF).wrapping_mul(s.aa_y);
    let sh = (s.vertical >> 16).wrapping_mul(s.aa_y);
    if (sw == 0 && s.horizontal_written) || (sh == 0 && s.vertical_written) {
        return [0, 0, 0, 0];
    }
    if sw == 0 || sh == 0 {
        return [0, 0, width, height];
    }
    let right = if x.wrapping_add(sw) < width {
        x.wrapping_add(sw)
    } else {
        width
    };
    let bottom = if y.wrapping_add(sh) < height {
        y.wrapping_add(sh)
    } else {
        height
    };
    [x, y, right.saturating_sub(x), bottom.saturating_sub(y)]
}

pub mod ffi {
    //! The C side (`rsx_draw_engine.c`). Nothing here panics.
    use super::{Scissor, rect};

    /// `void ph_eng_scissor_rect(uint32_t hr, uint32_t vr, int hr_written, int vr_written,
    /// uint32_t aa_x, uint32_t aa_y, uint32_t w, uint32_t h, uint32_t out[4])`.
    ///
    /// # Safety
    /// `out` is null or points to 4 writable `u32`s.
    #[unsafe(no_mangle)]
    #[allow(clippy::too_many_arguments, reason = "mirrors the C call")]
    pub const unsafe extern "C" fn ph_eng_scissor_rect(
        hr: u32,
        vr: u32,
        hr_written: i32,
        vr_written: i32,
        aa_x: u32,
        aa_y: u32,
        w: u32,
        h: u32,
        out: *mut [u32; 4],
    ) {
        let s = Scissor {
            horizontal: hr,
            vertical: vr,
            horizontal_written: hr_written != 0,
            vertical_written: vr_written != 0,
            aa_x,
            aa_y,
        };
        // SAFETY: the caller's contract.
        if let Some(out) = unsafe { out.as_mut() } {
            *out = rect(s, w, h);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{Scissor, rect};

    const fn reg(at: u32, len: u32) -> u32 {
        at | len << 16
    }

    /// The C `eng_scissor_rect` before #811, as it was, for comparison.
    fn old(s: Scissor, w: u32, h: u32) -> [u32; 4] {
        let (mut sx, mut sy, mut sw, mut sh) = (0u32, 0u32, w, h);
        let gx = (s.horizontal & 0xFFFF) * s.aa_x;
        let gw = (s.horizontal >> 16) * s.aa_x;
        let gy = (s.vertical & 0xFFFF) * s.aa_y;
        let gh = (s.vertical >> 16) * s.aa_y;
        if gw > 0 && gh > 0 {
            let (mut right, mut bottom) = (sx + sw, sy + sh);
            if gx > sx {
                sx = gx;
            }
            if gy > sy {
                sy = gy;
            }
            if gx + gw < right {
                right = gx + gw;
            }
            if gy + gh < bottom {
                bottom = gy + gh;
            }
            sw = right.saturating_sub(sx);
            sh = bottom.saturating_sub(sy);
        }
        [sx, sy, sw, sh]
    }

    fn s(h: u32, v: u32, hw: bool, vw: bool, aa: (u32, u32)) -> Scissor {
        Scissor {
            horizontal: h,
            vertical: v,
            horizontal_written: hw,
            vertical_written: vw,
            aa_x: aa.0,
            aa_y: aa.1,
        }
    }

    #[test]
    fn matches_the_old_c_whenever_no_register_was_written_empty() {
        let regs = [
            0,
            reg(0, 4096),
            reg(0, 640),
            reg(640, 640),
            reg(100, 50),
            reg(1300, 10),
            reg(0, 0),
            reg(5, 0),
        ];
        for &h in &regs {
            for &v in &regs {
                for aa in [(1, 1), (2, 1), (2, 2)] {
                    for (w, ht) in [(1280, 720), (640, 360), (1, 1)] {
                        for (hw, vw) in [(false, false), (true, true), (true, false), (false, true)]
                        {
                            let sc = s(h, v, hw, vw, aa);
                            let empty = (h >> 16 == 0 && hw) || (v >> 16 == 0 && vw);
                            if !empty {
                                assert_eq!(rect(sc, w, ht), old(sc, w, ht), "{sc:?} {w}x{ht}");
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn a_written_zero_dimension_is_empty() {
        assert_eq!(
            rect(s(reg(10, 0), reg(0, 720), true, true, (1, 1)), 1280, 720)[2],
            0
        );
        assert_eq!(
            rect(s(reg(0, 640), reg(0, 0), true, true, (1, 1)), 1280, 720)[3],
            0
        );
        // Never written: no scissor, the whole target.
        assert_eq!(
            rect(s(0, 0, false, false, (1, 1)), 1280, 720),
            [0, 0, 1280, 720]
        );
        // Only one register written, with a real size, and the other never: as before.
        assert_eq!(
            rect(s(reg(0, 640), 0, true, false, (1, 1)), 1280, 720),
            [0, 0, 1280, 720]
        );
    }

    #[test]
    fn split_screen_halves_scale_to_the_sample_grid() {
        let right = s(reg(640, 640), reg(0, 720), true, true, (2, 1));
        assert_eq!(rect(right, 2560, 720), [1280, 0, 1280, 720]);
    }
}

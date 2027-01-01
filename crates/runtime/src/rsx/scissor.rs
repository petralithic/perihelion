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
    /// `SET_WINDOW_OFFSET`, x and y in pixels.
    pub offset: [i16; 2],
    /// Samples per pixel along x and y (antialiasing).
    pub aa_x: u32,
    pub aa_y: u32,
}

/// The scissor intersected with a `w` x `h` target, as `[x, y, w, h]` in the target's sample
/// grid. A zero width or height means nothing is drawn: a written-empty scissor, or one wholly
/// outside the target.
#[must_use]
pub fn rect(s: Scissor, width: u32, height: u32) -> [u32; 4] {
    let (sw, sh) = (s.horizontal >> 16, s.vertical >> 16);
    if (sw == 0 && s.horizontal_written) || (sh == 0 && s.vertical_written) {
        return [0, 0, 0, 0];
    }
    if sw == 0 || sh == 0 {
        return [0, 0, width, height];
    }
    let [dx, dy] = s.offset;
    let (x, w) = side(s.horizontal, dx, s.aa_x, width);
    let (y, h) = side(s.vertical, dy, s.aa_y, height);
    [x, y, w, h]
}

/// One register's range within `limit` samples: where it starts and its length.
///
/// It counts from the window's corner, `offset` pixels into the surface. That is read off Quest for
/// Booty, not known of the RSX: it draws a 704-row picture under a scissor of 704 rows into a window
/// at row 8, and from the surface's corner the scissor would cut the last 8. The reset value is no
/// scissor, wherever the window is.
fn side(reg: u32, offset: i16, aa: u32, limit: u32) -> (u32, u32) {
    let (at, len, aa) = (i64::from(reg & 0xFFFF), i64::from(reg >> 16), i64::from(aa));
    let offset = if at == 0 && len >= 4096 {
        0
    } else {
        i64::from(offset)
    };
    let from = ((at + offset) * aa).max(0);
    let to = ((at + offset + len) * aa).min(i64::from(limit));
    (from as u32, (to - from).max(0) as u32)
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
            offset: [0, 0],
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
    fn counts_from_the_window() {
        let at = |h, v, offset| {
            let s = Scissor {
                offset,
                ..s(h, v, true, true, (2, 1))
            };
            rect(s, 2560, 720)
        };
        // Quest for Booty's glow, and the scene before it, which the target cuts.
        assert_eq!(at(reg(0, 1280), reg(0, 704), [0, 8]), [0, 8, 2560, 704]);
        assert_eq!(at(reg(0, 1280), reg(0, 720), [0, 8]), [0, 8, 2560, 712]);
        // Past the near edge, and wholly outside.
        assert_eq!(at(reg(0, 640), reg(10, 20), [-40, -20]), [0, 0, 1200, 10]);
        assert_eq!(at(reg(0, 640), reg(0, 20), [0, -20])[3], 0);
        // The reset value narrows nothing.
        assert_eq!(at(reg(0, 4096), reg(0, 4096), [16, 8]), [0, 0, 2560, 720]);
    }

    #[test]
    fn split_screen_halves_scale_to_the_sample_grid() {
        let right = s(reg(640, 640), reg(0, 720), true, true, (2, 1));
        assert_eq!(rect(right, 2560, 720), [1280, 0, 1280, 720]);
    }
}

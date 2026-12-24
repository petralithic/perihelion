//! `PH_RT_LATE=2`: which of the 32 visibility bits a late light draw files under.
//!
//! With `PH_RT_LATE=1` a light draw takes the bit of its place in the frame's order and reads
//! the frame before's answer for that bit. When a frame adds, drops or reorders light draws
//! (a light coming into range, an offscreen pass tracing first), a draw reads another draw's
//! shadows for a frame, and a draw whose place moves every frame never reads its own. Here a
//! draw is known by its pixel program and its place among that program's draws this frame,
//! and keeps the bit it had under that name the frame before; new names take bits no name of
//! the frame before held, so they don't read another draw's answer.

/// The bits a frame can give out (the visibility words are 32-bit).
pub const BITS: usize = 32;
/// No bit: the draw keeps its raster shadows.
pub const NONE: u32 = u32::MAX;

/// A draw's name: its pixel program and its place among that program's draws in the frame.
type Name = (u64, u32);

/// The frame before's names by bit, and this frame's.
#[derive(Debug, Default)]
pub struct LateBits {
    prev: [Option<Name>; BITS],
    now: [Option<Name>; BITS],
    /// Draws of each program this frame (for the next one's place).
    seen: Vec<(u64, u32)>,
}

impl LateBits {
    /// An empty table.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            prev: [None; BITS],
            now: [None; BITS],
            seen: Vec::new(),
        }
    }

    /// The bit for the next draw of pixel program `fs` this frame ([`NONE`] when all are taken).
    pub fn take(&mut self, fs: u64) -> u32 {
        let nth = match self.seen.iter_mut().find(|s| s.0 == fs) {
            Some(s) => {
                s.1 += 1;
                s.1 - 1
            }
            None => {
                self.seen.push((fs, 1));
                0
            }
        };
        let name = (fs, nth);
        let free = |b: usize, now: &[Option<Name>; BITS]| now[b].is_none();
        // Its bit from the frame before, else one nobody held then, else any free one.
        let bit = self
            .prev
            .iter()
            .position(|p| *p == Some(name))
            .filter(|&b| free(b, &self.now))
            .or_else(|| (0..BITS).find(|&b| self.prev[b].is_none() && free(b, &self.now)))
            .or_else(|| (0..BITS).find(|&b| free(b, &self.now)));
        bit.map_or(NONE, |b| {
            self.now[b] = Some(name);
            b as u32
        })
    }

    /// The frame is over: its names become the ones the next frame reads.
    pub fn end_frame(&mut self) {
        self.prev = std::mem::take(&mut self.now);
        self.seen.clear();
    }

    /// Forgets every name (the visibility buffer was made again, empty).
    pub fn reset(&mut self) {
        *self = Self::new();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_draw_keeps_its_bit_when_another_comes_before_it() {
        let mut t = LateBits::new();
        let (sun, point) = (1, 2);
        assert_eq!(t.take(sun), 0);
        assert_eq!(t.take(point), 1);
        t.end_frame();
        // A new spot light first: it must not take the sun's or the point light's bit.
        let spot = 3;
        let s = t.take(spot);
        assert!(s != 0 && s != 1);
        assert_eq!(t.take(sun), 0);
        assert_eq!(t.take(point), 1);
    }

    #[test]
    fn copies_of_one_program_are_told_apart_by_their_place() {
        let mut t = LateBits::new();
        assert_eq!([t.take(7), t.take(7), t.take(7)], [0, 1, 2]);
        t.end_frame();
        assert_eq!([t.take(7), t.take(7)], [0, 1]);
    }

    #[test]
    fn a_full_frame_gives_no_bit() {
        let mut t = LateBits::new();
        for i in 0..BITS as u64 {
            assert_ne!(t.take(i), NONE);
        }
        assert_eq!(t.take(99), NONE);
        t.end_frame();
        // The next frame's new name takes a free bit, whoever held it.
        assert_ne!(t.take(100), NONE);
    }
}

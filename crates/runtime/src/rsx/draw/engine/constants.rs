//! The two constant blocks a draw's shaders read.

use super::units::Bound;
use crate::rsx::be_proxy::backend::{Backend, MAX_TEXTURES};
use crate::rsx::dispatch::{NUM_CONSTANTS, Rsx};
use crate::rsx::draw::diag::counts::count;
use crate::rsx::draw::diag::view::units;
use crate::rsx::draw::textures::replace::Marks;
use crate::rsx::texmask::{self, Masks};
use crate::rsx::{fp_texmode, fx_params};

type Row = [u32; 4];
const ROW: u32 = size_of::<Row>() as u32;

/// Rows of the vertex block: the transform constants and the epilogue.
const ROWS: usize = NUM_CONSTANTS + 2;

fn row(v: [f32; 4]) -> Row {
    v.map(f32::to_bits)
}

/// The transform constants, then two rows that the program's tail maps window coordinates into the
/// host's clip space by.
pub(super) struct Vertex {
    rows: Box<[Row; ROWS]>,
    /// The rows that changed since the backend was last given the block, `lo..hi`.
    dirty: (usize, usize),
    /// The backend holds this block, not one a pass of the engine's own bound.
    bound: bool,
}

impl Vertex {
    pub fn new() -> Self {
        Self {
            rows: Box::new([[0; 4]; ROWS]),
            dirty: (0, ROWS),
            bound: false,
        }
    }

    pub const fn unbind(&mut self) {
        self.bound = false;
    }

    const fn touch(&mut self, lo: usize, hi: usize) {
        self.dirty = if self.dirty.0 >= self.dirty.1 {
            (lo, hi)
        } else {
            (
                if lo < self.dirty.0 { lo } else { self.dirty.0 },
                if hi > self.dirty.1 { hi } else { self.dirty.1 },
            )
        };
    }

    /// Takes the constants the dispatcher got since the last draw, and this draw's epilogue. All of
    /// them for every draw was most of the thread's copying.
    pub fn update(&mut self, rsx: &Rsx, epilogue: [[f32; 4]; 2]) {
        let (lo, hi) = (rsx.const_dirty_lo.get(), rsx.const_dirty_hi.get());
        if hi > lo {
            let (from, to) = (lo as usize, (hi as usize).min(NUM_CONSTANTS));
            self.rows[from..to].copy_from_slice(&rsx.constants[from..to]);
            self.touch(from, to);
            count!(const_draws);
            count!(const_slots, u64::from(hi - lo));
            rsx.const_dirty_lo.set(0);
            rsx.const_dirty_hi.set(0);
        }
        let epilogue = epilogue.map(row);
        if self.rows[NUM_CONSTANTS..] != epilogue {
            self.rows[NUM_CONSTANTS..].copy_from_slice(&epilogue);
            self.touch(NUM_CONSTANTS, ROWS);
        }
    }

    /// The transform constants, as the draw sees them.
    pub fn constants(&self) -> &[Row] {
        &self.rows[..NUM_CONSTANTS]
    }

    /// Gives the backend what changed, if anything did.
    pub fn bind(&mut self, be: &Backend) {
        if !self.bound {
            self.dirty = (0, ROWS);
        }
        let (lo, hi) = self.dirty;
        if lo >= hi {
            return;
        }
        let (all, bytes) = (self.rows.as_ptr().cast(), ROWS as u32 * ROW);
        // SAFETY: the live backend's functions with its own `user`; `rows` is `bytes` long and
        // `lo..hi` lies within it.
        unsafe {
            if let Some(f) = be.bind_vs_constants_delta {
                f(be.user, all, bytes, lo as u32 * ROW, hi as u32 * ROW);
            } else if let Some(f) = be.bind_vs_constants {
                f(be.user, all, bytes);
            }
        }
        self.dirty = (0, 0);
        self.bound = true;
    }
}

/// What the fragment block has after the program's own constants, in the layout
/// `rsx_fp_decompile_buffered_ex` compiled the shader for.
pub(super) struct Terms<'a> {
    pub constants: &'a [Row],
    /// The alpha test's reference and scale, and the size of a guest pixel for the window position.
    pub alpha: [f32; 4],
    /// The bounds of [`super::bounds`], when a unit has the depth copy.
    pub bounds: Option<[f32; 2]>,
    pub modes: Option<Modes<'a>>,
}

/// The texture modes of a program that takes them as constants.
pub(super) struct Modes<'a> {
    pub rsx: &'a Rsx,
    pub masks: &'a Masks,
    pub bound: &'a Bound,
    pub marks: Marks,
    /// The units the program samples.
    pub sampled: u32,
    /// It reads `rsx_fx_params`.
    pub fx: bool,
}

#[derive(Default)]
pub(super) struct Fragment {
    rows: Vec<Row>,
    /// The block the backend holds, empty when it is another's.
    sent: Vec<Row>,
    /// The draw's block is `sent`: it was bound, and none was made since.
    bound: bool,
}

impl Fragment {
    pub fn unbind(&mut self) {
        // A draw that keeps the last one's block still binds it.
        if std::mem::take(&mut self.bound) {
            std::mem::swap(&mut self.rows, &mut self.sent);
        }
        self.sent.clear();
    }

    pub fn fill(&mut self, terms: &Terms) {
        self.bound = false;
        self.rows.clear();
        self.rows.extend_from_slice(terms.constants);
        if self.rows.is_empty() {
            self.rows.push([0; 4]);
        }
        self.rows.push(row(terms.alpha));
        if let Some(modes) = &terms.modes {
            modes.rows(&mut self.rows);
            if modes.fx {
                self.rows.extend(fx_params::get().map(row));
            }
        } else if let Some([least, most]) = terms.bounds {
            self.rows.push(row([least, most, 0.0, 0.0]));
        }
    }

    /// Most draws have the block of the one before, which is not sent again.
    pub fn bind(&mut self, be: &Backend) {
        if self.bound || self.rows == self.sent {
            return;
        }
        if let Some(f) = be.bind_ps_constants {
            // SAFETY: the live backend's function with its own `user`; `rows` is that long.
            unsafe {
                f(
                    be.user,
                    self.rows.as_ptr().cast(),
                    self.rows.len() as u32 * ROW,
                )
            };
        }
        std::mem::swap(&mut self.rows, &mut self.sent);
        self.bound = true;
    }
}

impl Modes<'_> {
    /// Adds `fp_texp`: for each unit the scale of its coordinates, how its value is decoded, and its
    /// flags ([`fp_texmode::texp_w`]).
    fn rows(&self, rows: &mut Vec<Row>) {
        let first = rows.len();
        rows.resize(first + MAX_TEXTURES, row([1.0, 1.0, 0.0, 0.0]));
        // A program reads no other unit's, and what the registers still say of one would only make
        // this block differ from the last.
        for unit in units(self.sampled) {
            rows[first + unit as usize] = row(self.row(unit));
        }
    }

    fn row(&self, unit: u32) -> [f32; 4] {
        let u = unit as usize;
        let m = self.masks;
        let has = |mask: u32| mask >> unit & 1 != 0;
        let cube = has(m.cube);
        let dim = m.dim[u];
        let texels = has(m.unnorm) && !cube && dim[0] != 0 && dim[1] != 0;
        let scale = |i: usize| {
            let share = if cube { 1.0 } else { self.bound.share[u][i] };
            if texels {
                1.0 / dim[i] as f32 * share
            } else {
                share
            }
        };
        let halves = self.bound.halves[u];
        let mut decode = (m.gamma >> (unit * 4) & 0xF) as u32;
        // Data (doubled, less one) read out of a target whose last draw packed it as sRGB is read
        // back linear. A Crack in Time leaves the sRGB write on for its normals, and reads those
        // without gamma in its sun shadows: packed, there was a dark square under every character.
        // No pass reads colour so.
        if has(m.biased) && has(self.bound.srgb) {
            decode |= 7;
        }
        if halves != 0 {
            decode = halves;
        }
        // Bit 0 biased, 1 to 4 the signed channels, 5 those are stored as offset binary, and from
        // 6 what a stack of slices needs ([`Self::stack`]). All below 2^24, exact in a float.
        let flags = u32::from(has(m.biased))
            | ((m.signed >> (unit * 4) & 0xF) as u32) << 1
            | u32::from(has(self.bound.signed)) << 5
            | if has(m.t3d) { self.stack(unit) } else { 0 };
        let (msdf, layered) = (has(self.marks.msdf), has(self.marks.layered));
        [
            scale(0),
            scale(1),
            decode as f32,
            fp_texmode::texp_w(flags, msdf, layered),
        ]
    }

    /// A 3D texture held as one image with its slices below one another: bits 6 to 17 its depth, 18
    /// that r is in texels, 19 to 22 r's wrap mode, 23 that t repeats.
    fn stack(&self, unit: u32) -> u32 {
        let t = self.rsx.texture(unit);
        let stacked = t.enabled != 0
            && texmask::stackable(
                t.dimension,
                t.depth,
                t.format,
                t.cubemap != 0,
                t.width,
                t.height,
                true,
            );
        if !stacked {
            return 0;
        }
        t.depth << 6
            | u32::from(t.format & 0x40 != 0) << 18
            | (t.wrap >> 16 & 0xF) << 19
            | u32::from(t.wrap >> 8 & 0xF == 1) << 23
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::c_void;

    unsafe extern "C" fn count(user: *mut c_void, _: *const c_void, _: u32) {
        // SAFETY: the test's counter.
        unsafe { *user.cast::<u32>() += 1 };
    }

    #[test]
    fn a_block_is_sent_when_it_differs_or_the_backend_lost_it() {
        let mut sent = 0u32;
        let be = Backend {
            user: (&raw mut sent).cast(),
            bind_ps_constants: Some(count),
            ..Backend::EMPTY
        };
        let sent = || {
            // SAFETY: nothing else has it during the test.
            unsafe { *be.user.cast::<u32>() }
        };
        let block = |v| Terms {
            constants: &[],
            alpha: [v, 0.0, 0.0, 0.0],
            bounds: None,
            modes: None,
        };
        let mut f = Fragment::default();
        f.fill(&block(1.0));
        f.bind(&be);
        assert_eq!(sent(), 1);
        f.bind(&be);
        assert_eq!(sent(), 1, "a draw that keeps the block");
        f.fill(&block(1.0));
        f.bind(&be);
        assert_eq!(sent(), 1, "made again the same");
        f.bind(&be);
        assert_eq!(sent(), 1);
        f.unbind();
        f.bind(&be);
        assert_eq!(sent(), 2, "kept, but another's was bound between");
        assert_eq!(f.sent, [[0; 4], row([1.0, 0.0, 0.0, 0.0])]);
        f.fill(&block(2.0));
        f.unbind();
        f.bind(&be);
        assert_eq!(sent(), 3);
        assert_eq!(f.sent, [[0; 4], row([2.0, 0.0, 0.0, 0.0])]);
        f.fill(&block(1.0));
        f.bind(&be);
        assert_eq!(sent(), 4);
    }
}

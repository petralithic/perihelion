//! `pipelinelist.bin` (`RSX_PIPELINE_LIST`): every pipeline variant built, once each, appended as
//! it first appears. The file is its magic, a record's size, 1 (0 before constant-alpha blend
//! factors were read as such), and the records.

use super::{check, key, replace};
use crate::rsx::shader_cache::Id;
use crate::rsx::shader_keys::PIPELINE_LIST_MAGIC as MAGIC;
use std::collections::HashSet;
use std::fs::File;
use std::io::{self, Write};
use std::path::Path;

/// The longest program, in words.
pub const MAX_WORDS: u32 = 256 * 1024;
/// The most variants a list starts a run with: one with more keeps the newest half of them.
pub const MAX: usize = 65536;

const ONE: u32 = 1;
const CONSTANT_ALPHA: u32 = 12;

/// A variant as the Vulkan state it is built from (`vk_vdesc`): every value of its create info and
/// no handle, so it means the same to any driver. Change the magic when a field changes meaning.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Variant {
    pub vs_hash: u64,
    pub fs_hash: u64,
    pub vs_words: u32,
    pub fs_words: u32,
    pub topology: u32,
    pub slots: u32,
    pub stride: u32,
    pub targets: u32,
    /// 1 when they are half floats.
    pub target_format: u32,
    pub cull: u32,
    pub front_face: u32,
    pub depth_bias: u32,
    pub depth_clamp: u32,
    pub depth_test: u32,
    pub depth_write: u32,
    pub depth_compare: u32,
    pub stencil_test: u32,
    /// Front and back: fail, pass, depth fail, compare, compare mask, write mask.
    pub stencil: [[u32; 6]; 2],
    pub blend: u32,
    /// The colours' source and destination factors and operation, then the alphas'.
    pub blend_factors: [u32; 6],
    pub write_mask: u32,
    /// [`check`] of everything before it.
    pub check: u32,
}

pub const BYTES: usize = size_of::<Variant>();
const _: () = assert!(BYTES == 160 && std::mem::offset_of!(Variant, check) == 156);

impl Variant {
    pub const fn bytes(&self) -> &[u8; BYTES] {
        // SAFETY: `repr(C)`, all integers, and its 39 words leave no padding.
        unsafe { &*(&raw const *self).cast() }
    }

    pub fn from_bytes(b: &[u8; BYTES]) -> Self {
        // SAFETY: integers take any bytes, and the read is unaligned.
        unsafe { b.as_ptr().cast::<Self>().read_unaligned() }
    }

    fn state(&self) -> &[u8] {
        &self.bytes()[..BYTES - 4]
    }

    /// Its key on the list.
    #[must_use]
    pub fn key(&self) -> u64 {
        key(&[self.state()])
    }

    /// Sets its check, once the rest is final.
    pub fn seal(&mut self) {
        self.check = check(&[self.state()]);
    }

    pub const fn programs(&self) -> [Id; 2] {
        [
            Id::new(self.vs_hash, self.vs_words),
            Id::new(self.fs_hash, self.fs_words),
        ]
    }

    /// The same state with other programs.
    #[must_use]
    pub fn with_programs(mut self, [vs, fs]: [Id; 2]) -> Self {
        (self.vs_hash, self.vs_words) = vs.parts();
        (self.fs_hash, self.fs_words) = fs.parts();
        self.seal();
        self
    }

    /// Whether the backend could have recorded it: what a file holds goes to the driver, and the
    /// check only catches a torn write. `clamps`: the GPU has depth clamping.
    #[must_use]
    pub fn is_valid(&self, clamps: bool) -> bool {
        let flags = [
            self.target_format,
            self.front_face,
            self.depth_bias,
            self.depth_clamp,
            self.depth_test,
            self.depth_write,
            self.stencil_test,
            self.blend,
        ];
        let words = 1..=MAX_WORDS;
        self.check == check(&[self.state()])
            && words.contains(&self.vs_words)
            && words.contains(&self.fs_words)
            && flags.iter().all(|&f| f <= 1)
            && (clamps || self.depth_clamp == 0)
            // Up to triangle strips, 16 attributes, 4 targets, both faces culled.
            && self.topology <= 4
            && self.slots <= 16
            && self.stride != 0
            && (1..=4).contains(&self.targets)
            && self.cull <= 3
            && self.depth_compare <= 7
            && self.stencil.iter().all(|s| {
                s[..4].iter().all(|&op| op <= 7) && s[4..].iter().all(|&mask| mask <= 0xFF)
            })
            && self.write_mask <= 0xF
            // Up to the saturated source alpha, and the maximum of the two.
            && self.blend_factors.chunks(3).all(|f| f[0] <= 14 && f[1] <= 14 && f[2] <= 4)
    }

    /// A record from before the constant alpha was read as a factor: the normal pass's (one, zero)
    /// is what those draws build now. Whether it was one.
    fn upgrade(&mut self, clamps: bool) -> bool {
        let f = &self.blend_factors;
        let old = self.is_valid(clamps)
            && self.blend != 0
            && [f[0], f[1], f[3], f[4]] == [ONE, 0, ONE, 0];
        if old {
            self.blend_factors[3] = CONSTANT_ALPHA;
            self.seal();
        }
        old
    }
}

/// The whole file for `records`.
fn file(records: &[Variant]) -> Vec<u8> {
    let mut out = MAGIC.to_vec();
    out.extend((BYTES as u32).to_le_bytes());
    out.extend(1u32.to_le_bytes());
    out.extend(records.iter().flat_map(Variant::bytes));
    out
}

/// The list's file, open to append to.
#[derive(Default)]
pub struct Variants {
    /// `None` when it can't be written.
    file: Option<File>,
    seen: HashSet<u64>,
}

/// What [`Variants::open`] read.
pub struct Opened {
    pub list: Variants,
    pub records: Vec<Variant>,
    /// How many were from before the constant alpha: they must be built now, or each stalls the
    /// first time it is drawn.
    pub upgraded: usize,
}

impl Variants {
    /// Reads the list at `path` and opens it to append to. A torn end, damaged records and
    /// repeated ones are dropped, and the file written anew without them.
    pub fn open(path: &Path, clamps: bool) -> io::Result<Opened> {
        let bytes = std::fs::read(path).unwrap_or_default();
        let head = bytes
            .split_at_checked(16)
            .filter(|(h, _)| h.starts_with(MAGIC) && h[8..12] == (BYTES as u32).to_le_bytes());
        let mut seen = HashSet::new();
        let (mut records, mut upgraded, mut whole) = (Vec::new(), 0, false);
        if let Some((head, body)) = head {
            let old = head[12..] == [0; 4];
            let (all, torn) = body.as_chunks::<BYTES>();
            for b in all {
                let mut v = Variant::from_bytes(b);
                upgraded += usize::from(old && v.upgrade(clamps));
                if v.is_valid(clamps) && seen.insert(v.key()) {
                    records.push(v);
                }
            }
            whole = !old && torn.is_empty() && records.len() == all.len();
        }
        if records.len() > MAX {
            records.drain(..records.len() - MAX / 2);
            seen = records.iter().map(Variant::key).collect();
            whole = false;
        }
        if !whole {
            replace(path, &file(&records))?;
        }
        let file = File::options().append(true).open(path).ok();
        Ok(Opened {
            list: Self { file, seen },
            records,
            upgraded,
        })
    }

    #[must_use]
    pub const fn is_writable(&self) -> bool {
        self.file.is_some()
    }

    /// Appends `v` if the list lacks it.
    pub fn add(&mut self, v: &Variant) {
        let Some(file) = &mut self.file else { return };
        if self.seen.len() >= 4 * MAX || !self.seen.insert(v.key()) {
            return;
        }
        if file.write_all(v.bytes()).is_err() {
            eprintln!(
                "[RSX vulkan] pipeline list: write failed; no more variants recorded this run"
            );
            self.file = None;
        }
    }

    /// Writes the file anew with `records` alone. Nothing is added to it afterwards.
    pub fn rewrite(&mut self, path: &Path, records: &[Variant]) -> io::Result<()> {
        *self = Self::default();
        replace(path, &file(records))
    }
}

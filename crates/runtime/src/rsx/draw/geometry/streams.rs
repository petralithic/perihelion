//! Where a draw's vertices come from: the vertex arrays its program reads, as byte ranges of
//! guest memory, and what tells one set of arrays from another.

use crate::rsx::dispatch::Rsx;
use crate::rsx::vertex_fetch::{Layout, NUM_ATTR, Plan, Regs, attrib_size, resolve_offset};

const M_VTXBUF_OFFSET: u32 = 0x1680;
const M_VTXFMT: u32 = 0x1740;
const M_VERTEX_DATA_BASE: u32 = 0x1738;
const M_FREQUENCY_DIVIDER: u32 = 0x1FC0;

/// Folds two words into `h`: one multiply. For keys, never for bytes that must keep their name.
#[inline(always)]
pub const fn mix(h: u64, a: u64, b: u64) -> u64 {
    let m = (a ^ h) as u128 * (b ^ 0x9E37_79B9_7F4A_7C15) as u128;
    (m as u64) ^ (m >> 64) as u64 ^ h.rotate_left(23)
}

/// `[offset, offset + len)` of a location.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Range {
    pub location: u32,
    pub offset: u32,
    pub len: u32,
}

impl Range {
    /// Some bytes, below 4 GB, and no more than a location holds.
    #[must_use]
    pub const fn sound(self) -> bool {
        self.len != 0 && self.len <= 256 << 20 && self.offset as u64 + self.len as u64 <= 1 << 32
    }
}

/// The byte ranges behind a conversion, those that touch made one: arrays that share a buffer
/// are read, watched and hashed once.
#[derive(Clone, Copy, Debug, Default)]
pub struct Ranges {
    list: [Range; NUM_ATTR],
    n: usize,
}

impl Ranges {
    pub fn add(&mut self, r: Range) {
        let (lo, hi) = (u64::from(r.offset), u64::from(r.offset) + u64::from(r.len));
        for x in &mut self.list[..self.n] {
            let (xlo, xhi) = (u64::from(x.offset), u64::from(x.offset) + u64::from(x.len));
            if x.location == r.location && lo <= xhi && hi >= xlo {
                x.offset = x.offset.min(r.offset);
                x.len = (hi.max(xhi) - u64::from(x.offset)) as u32;
                return;
            }
        }
        // One an attribute at most, so there is room.
        self.list[self.n] = r;
        self.n += 1;
    }

    #[must_use]
    pub fn as_slice(&self) -> &[Range] {
        &self.list[..self.n]
    }

    pub fn iter(&self) -> impl Iterator<Item = Range> {
        self.as_slice().iter().copied()
    }

    /// What a prepared fetch reads. None when some attribute's elements are not one readable
    /// span, or when it reads no array at all.
    #[must_use]
    pub fn of_plan(plan: &Plan) -> Option<Self> {
        let mut out = Self::default();
        for &attr in &plan.layout.attrs[..usize::from(plan.layout.count)] {
            let f = &plan.attr[usize::from(attr)];
            if f.desc.ty == 0 || f.desc.size == 0 {
                continue;
            }
            if f.stable_base.is_null() {
                return None;
            }
            out.add(
                Stream {
                    location: f.desc.location,
                    offset: resolve_offset(plan.base_offset, f.desc.offset),
                    stride: f.stride,
                    size: f.elem_size,
                }
                .elements(f.stable_first, f.stable_last)?,
            );
        }
        (out.n > 0).then_some(out)
    }
}

/// One vertex array.
#[derive(Clone, Copy, Debug, Default)]
struct Stream {
    location: u32,
    offset: u32,
    /// 0: every vertex reads the one element.
    stride: u32,
    size: u32,
}

impl Stream {
    /// The bytes of elements `lo..=hi`; None past 4 GB, or when its elements have no size.
    fn elements(self, lo: u32, hi: u32) -> Option<Range> {
        if self.size == 0 {
            return None;
        }
        let offset = u64::from(self.offset) + u64::from(lo) * u64::from(self.stride);
        let len = u64::from(hi - lo) * u64::from(self.stride) + u64::from(self.size);
        (offset + len <= 1 << 32).then_some(Range {
            location: self.location,
            offset: u32::try_from(offset).ok()?,
            len: u32::try_from(len).ok()?,
        })
    }
}

/// The arrays a draw reads, from the registers in one pass.
pub struct Streams {
    /// Names the arrays: where they are, their formats, and the value of each attribute that has
    /// none.
    pub key: u64,
    /// Some array steps once every so many vertices, so an element is not an index.
    pub divided: bool,
    list: [Stream; NUM_ATTR],
    n: usize,
}

impl Streams {
    #[must_use]
    pub fn new(rsx: &Rsx, layout: &Layout) -> Self {
        let base = rsx.reg(M_VERTEX_DATA_BASE);
        let modulo = rsx.reg(M_FREQUENCY_DIVIDER);
        let mut list = [Stream::default(); NUM_ATTR];
        // Locals, not fields of the result: a field is loaded and stored again for each stream.
        let (mut n, mut divided) = (0, false);
        let mut key = mix(
            0x7665_7274_6963_6573,
            u64::from(layout.mask) << 32 | u64::from(layout.stride),
            u64::from(base),
        );
        for &attr in &layout.attrs[..usize::from(layout.count).min(NUM_ATTR)] {
            let attr = u32::from(attr) & (NUM_ATTR as u32 - 1);
            let fmt = rsx.reg(M_VTXFMT + attr * 4);
            let at = rsx.reg(M_VTXBUF_OFFSET + attr * 4);
            key = mix(key, u64::from(fmt) << 32 | u64::from(at), 0);
            let (ty, size, frequency) = (fmt & 7, (fmt >> 4) & 0xF, fmt >> 16);
            if ty == 0 || size == 0 {
                let [x, y, z, w] = Regs::new(rsx)
                    .default_value(attr)
                    .map(|v| u64::from(v.to_bits()));
                key = mix(key, x << 32 | y, z << 32 | w);
                continue;
            }
            divided |= frequency > 1 || (frequency == 1 && (modulo >> attr) & 1 != 0);
            list[n] = Stream {
                location: at >> 31,
                offset: resolve_offset(base, at & 0x7FFF_FFFF),
                stride: (fmt >> 8) & 0xFF,
                size: attrib_size(ty, size),
            };
            n += 1;
        }
        Self {
            key,
            divided,
            list,
            n,
        }
    }

    /// The bytes of elements `lo..=hi` of every array; None when one of them cannot be
    /// told, or there is none.
    #[must_use]
    pub fn elements(&self, lo: u32, hi: u32) -> Option<Ranges> {
        let mut out = Ranges::default();
        for s in &self.list[..self.n] {
            out.add(s.elements(lo, hi)?);
        }
        (out.n > 0).then_some(out)
    }
}

//! The programs the draws run now: the vertex program uploaded to the RSX, and the fragment
//! programs lately bound, read from guest memory again only when they may have changed.

use super::key::Fnv;
use crate::rsx::dispatch::{Rsx, VP_WORDS};
use crate::rsx::draw::geometry::guest::{Host, pieces};
use crate::rsx::draw::geometry::streams::Range;
use crate::rsx::ffi::rsx_fp_no_end;
use crate::rsx::vertex_fetch::Layout;
use crate::rsx::{fp_decompile as fp, vp_decompile as vp};

const FRAGMENT_PROGRAM: u32 = 0x08E4;
const VERTEX_START: u32 = 0x1EA0;
/// The slots for vertex instructions.
const VERTEX_SLOTS: usize = VP_WORDS / 4;
/// The most of guest memory that is searched for a program's end.
const LONGEST: usize = 0x1_0000;
/// Fragment programs kept. A frame switches among dozens.
const WAYS: usize = 64;
/// Guest memory is read up to the next multiple of this, so no read crosses an IO page. An
/// instruction at a time where that much is not there: what follows a program need not be.
const CHUNK: u32 = 256;
const INSTRUCTION: u32 = 16;

const ALL_INPUTS: u32 = 0xFFFF;
/// Vertex programs remembered.
const KNOWN: usize = 64;

/// The vertex program of an upload and a start slot.
pub struct Vertex {
    /// `vp_gen` and the start slot it was looked at for.
    of: Option<(u32, u32)>,
    start: usize,
    /// 0 without an end.
    instrs: usize,
    pub hash: u64,
    /// It has BRB or CLB, which read `TRANSFORM_BRANCH_BITS`.
    pub branches: bool,
    /// The attributes it reads, all of them when that is not certain.
    layout: Layout,
    /// `hash`, `branches` and `layout` of the last programs, each at a place its hash names. A title
    /// uploads the same few again and again.
    known: Box<[(u64, bool, Layout); KNOWN]>,
}

impl Vertex {
    pub fn code<'a>(&self, rsx: &'a Rsx) -> &'a [u8] {
        let words = &rsx.vp[self.start * 4..][..self.instrs * 4];
        // SAFETY: the bytes of integers, for as long as they are borrowed.
        unsafe { std::slice::from_raw_parts(words.as_ptr().cast(), size_of_val(words)) }
    }

    fn read(&mut self, rsx: &Rsx) {
        let start = rsx.reg(VERTEX_START);
        if self.of == Some((rsx.vp_gen, start)) {
            return;
        }
        self.of = Some((rsx.vp_gen, start));
        self.instrs = 0;
        if start as usize >= VERTEX_SLOTS {
            return;
        }
        self.start = start as usize;
        // Up to the end bit, as `vp::program_size`, and the hash of that much on the way.
        let mut hash = Fnv(Fnv::SEED);
        for (i, d) in rsx.vp[self.start * 4..]
            .as_chunks::<4>()
            .0
            .iter()
            .enumerate()
        {
            let [a, b, c, d] = d.map(|w| u64::from(u32::from_le(w)));
            hash = hash.u64(a | b << 32).u64(c | d << 32);
            if d & 1 != 0 {
                self.instrs = i + 1;
                break;
            }
        }
        if self.instrs == 0 {
            hash = Fnv(Fnv::SEED);
        }
        self.hash = hash.0 | 1;
        let at = (self.hash >> 32) as usize % KNOWN;
        if self.known[at].0 != self.hash {
            let code = self.code(rsx);
            let layout = Layout::new(match vp::analyze_inputs(code) {
                Some((mask, true, n)) if mask != 0 && n as usize == self.instrs => mask,
                _ => ALL_INPUTS,
            });
            self.known[at] = (self.hash, vp::uses_branch_bits(code), layout);
        }
        (_, self.branches, self.layout) = self.known[at];
    }
}

/// A fragment program and everything read from it.
#[derive(Default)]
pub struct Fragment {
    /// `SET_SHADER_PROGRAM`: its address. 0, no program, while there is nothing here.
    register: u32,
    pub code: Vec<u8>,
    /// Another number for other bytes, never used twice.
    pub serial: u32,
    /// Its structure, without the constants. 0 when it cannot be translated.
    pub hash: u64,
    pub constants: Vec<[u32; 4]>,
    /// The units it samples.
    pub sampled: u32,
    /// Where it lies in the host's memory, good while `Host::arrangement` is `arranged`. It is
    /// too short for more than one border between IO pages.
    place: [(usize, u32); 2],
    arranged: u32,
    /// The write watch saw no write to it that `code` lacks up to here.
    epoch: Option<u32>,
}

impl Fragment {
    fn range(&self, rsx: &Rsx) -> Range {
        let (offset, location) = rsx.fragment_program();
        Range {
            location,
            offset,
            len: self.code.len() as u32,
        }
    }

    fn find<H: Host>(&self, rsx: &Rsx, host: &H) -> Option<[(usize, u32); 2]> {
        let mut place = [(0, 0); 2];
        for (at, r) in place.iter_mut().zip(pieces(self.range(rsx))) {
            *at = (host.ptr(r)?.expose_provenance(), r.len);
        }
        Some(place)
    }

    /// Whether guest memory still holds `code`.
    fn current<H: Host>(&mut self, rsx: &Rsx, host: &H) -> bool {
        let arranged = host.arrangement();
        let there = self.arranged == arranged;
        // Before the bytes are looked at: a write during that is seen the next time.
        let now = host.epoch();
        if there
            && now.is_some()
            && self.epoch.is_some_and(|epoch| {
                self.place.iter().all(|&(p, len)| {
                    len == 0
                        || !host.written_since(std::ptr::with_exposed_provenance(p), len, epoch)
                })
            })
        {
            return true;
        }
        if !there {
            let Some(place) = self.find(rsx, host) else {
                return false;
            };
            self.place = place;
            self.arranged = arranged;
        }
        let mut code = &self.code[..];
        for (p, len) in self.place {
            let (ours, rest) = code.split_at(len as usize);
            // SAFETY: the host maps `len` bytes at `p` while its arrangement stays.
            let theirs = unsafe { bytes(p, len) };
            if ours != theirs {
                return false;
            }
            code = rest;
        }
        self.epoch = now;
        true
    }

    /// Reads the program from guest memory; false when none ends there.
    fn read<H: Host>(&mut self, rsx: &Rsx, host: &H) -> bool {
        self.arranged = host.arrangement();
        self.epoch = host.epoch();
        self.code.clear();
        let start = self.range(rsx);
        self.constants.clear();
        let mut walk = fp::Walk::new(Fnv::SEED);
        let mut first = std::ptr::null();
        while self.code.len() < LONGEST {
            let have = self.code.len() as u32;
            let Some(offset) = start.offset.checked_add(have) else {
                break;
            };
            let chunk = (CHUNK - offset % CHUNK).min(LONGEST as u32 - have);
            let Some((p, len)) = [chunk, chunk.min(INSTRUCTION)].into_iter().find_map(|len| {
                let r = Range {
                    offset,
                    len,
                    ..start
                };
                Some((host.ptr(r)?, len))
            }) else {
                break;
            };
            if have == 0 && len >= INSTRUCTION {
                first = p;
            }
            // SAFETY: the host maps `len` bytes at `p`.
            self.code
                .extend_from_slice(unsafe { bytes(p.expose_provenance(), len) });
            let constants = &mut self.constants;
            if let Some(end) = walk.on(&self.code, |c| constants.push(c.map(fp::sanitize))) {
                self.code.truncate(end);
                (self.sampled, self.hash) = (walk.sampled, walk.structure());
                return self.find(rsx, host).is_some_and(|place| {
                    self.place = place;
                    true
                });
            }
        }
        if !self.code.is_empty() {
            // SAFETY: null or 16 bytes the host maps.
            unsafe {
                rsx_fp_no_end(
                    self.code.len() as u32,
                    self.register,
                    start.location,
                    start.offset,
                    first,
                );
            }
        }
        false
    }
}

/// # Safety
///
/// `len` readable bytes at `p`, a pointer that was exposed; or `len` is 0.
const unsafe fn bytes<'a>(p: usize, len: u32) -> &'a [u8] {
    if len == 0 {
        &[]
    } else {
        // SAFETY: the caller's contract.
        unsafe { std::slice::from_raw_parts(std::ptr::with_exposed_provenance(p), len as usize) }
    }
}

/// What the last draws ran.
pub struct Programs {
    vertex: Vertex,
    ways: Box<[Fragment]>,
    /// The way of this draw's program; None when there is none.
    now: Option<usize>,
    serials: u32,
    all: Layout,
}

impl Default for Programs {
    fn default() -> Self {
        Self {
            vertex: Vertex {
                of: None,
                start: 0,
                instrs: 0,
                hash: 0,
                branches: false,
                layout: Layout::new(ALL_INPUTS),
                known: Box::new([(0, false, Layout::default()); KNOWN]),
            },
            ways: (0..WAYS).map(|_| Fragment::default()).collect(),
            now: None,
            serials: 0,
            all: Layout::new(ALL_INPUTS),
        }
    }
}

impl Programs {
    /// Looks at the programs `rsx` names. Once at the top of a draw: nothing in a draw writes
    /// guest memory.
    pub fn read<H: Host>(&mut self, rsx: &Rsx, host: &H) {
        self.vertex.read(rsx);
        self.now = None;
        // The location is in the low two bits, never 0: a zero register is no program.
        let register = rsx.reg(FRAGMENT_PROGRAM);
        if register == 0 {
            return;
        }
        // Programs start at multiples of 64: the bits below say nothing, and small ones that
        // follow one another must not share a way.
        let at = (register >> 6 ^ register >> 12) as usize % WAYS;
        let way = &mut self.ways[at];
        if way.register != register || !way.current(rsx, host) {
            way.register = register;
            if !way.read(rsx, host) {
                way.register = 0;
                return;
            }
            self.serials += 1;
            way.serial = self.serials;
        }
        self.now = Some(at);
    }

    #[must_use]
    pub fn fragment(&self) -> Option<&Fragment> {
        self.now.map(|at| &self.ways[at])
    }

    /// Both programs of the draw, or None when it runs the built-in pair.
    #[must_use]
    pub fn pair(&self) -> Option<(&Vertex, &Fragment)> {
        self.fragment()
            .filter(|_| self.vertex.instrs != 0)
            .map(|f| (&self.vertex, f))
    }

    /// The attributes the draw reads. The built-in vertex program declares all of them.
    #[must_use]
    pub fn layout(&self) -> &Layout {
        self.pair().map_or(&self.all, |(v, _)| &v.layout)
    }

    /// The units the draw samples; all of them for the built-in pair.
    #[must_use]
    pub fn sampled(&self) -> u32 {
        self.pair().map_or(0xFFFF, |(_, f)| f.sampled)
    }
}

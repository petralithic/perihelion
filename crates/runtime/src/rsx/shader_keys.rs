//! Shader keys: the first play's pipelines compiled before they are drawn, from a list that
//! names the game's shader programs without holding them.
//!
//! A profile's first play has no shader or pipeline cache, so every new area's first draws
//! wait for glslang, SPIRV-Tools and the driver: a frame of 50 to 100 ms each time. The
//! pre-warm (`RSX_PIPELINE_LIST`, `RSX_PROGRAM_LIST`) fixes later plays, but it needs the
//! programs' bytes, which are the game's own data and cannot ship with a port.
//!
//! What ships instead is a key list ([`List`]): for each vertex and fragment program the
//! game was seen to draw with, a hash of its bytes, a fingerprint of its first instruction
//! and its length; for each program pair the draw engine's other inputs
//! (`rsx_prog_inputs`) and the SPIR-V hashes it translated to when recorded; and the
//! pipeline variants (`vk_vdesc` records, Vulkan state only) built from each pair. A game
//! registers its list ([`register`]); while it plays, a background thread scans the memory
//! the RSX can read (local memory and the IO-mapped main memory) for programs on the list
//! ([`scan_block`]). The game puts a level's fragment programs into local memory and its
//! vertex programs into command buffers when the level loads, well before most are first
//! drawn. A program counts as found only when its bytes hash to the listed key. Once both
//! programs of a pair are found, a worker generates the pair's shader text at this run's
//! settings, translates it into the SPIR-V cache and builds the listed variants with those
//! programs, keeping each pipeline for the draw that first needs it ([`take`]).
//!
//! Vertex programs are found as the game uploads them: in command buffers, each run of up
//! to 32 words behind an NV4097 `SET_TRANSFORM_PROGRAM` method header, big-endian. Fragment
//! programs are found where the RSX reads them (16-byte aligned), with their inline
//! constants left out of the hash: the game patches those per draw, and the shader text
//! reads them from a constant buffer instead.
//!
//! The renderer (ps3recomp's `rsx_vulkan_backend.c`) supplies everything that touches the
//! GPU through [`Ops`]. Nothing here holds the game's bytes beyond the run: found programs
//! live in memory until their pair is translated.

use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// The key list's first bytes.
pub const MAGIC: &[u8; 8] = b"PHSKEY01";
/// The key list's layout version (after the magic).
pub const VERSION: u32 = 1;
/// The program list (`RSX_PROGRAM_LIST`) the key list is made from.
pub const PROGRAM_LIST_MAGIC: &[u8; 8] = b"RSXPRG02";
/// The pipeline list (`RSX_PIPELINE_LIST`).
pub const PIPELINE_LIST_MAGIC: &[u8; 8] = b"RSXPLS01";
/// A pair with no guest programs (the draw engine's built-in pair) names this program.
pub const NONE: u32 = u32::MAX;
/// The longest vertex program: 544 instructions of 16 bytes (`RSX_DSP_VP_INSTR`, the transform
/// program slots).
pub const VP_MAX_BYTES: usize = 544 * 16;
/// The longest fragment program the draw engine reads (`ENG_FP_MAX_BYTES`).
pub const FP_MAX_BYTES: usize = 0x10000;

/// The program list's record header (`vk_prog_hdr`): key, vertex and fragment SPIR-V hashes,
/// their word counts, then `rsx_prog_inputs`.
const PROG_HDR_FIXED: usize = 32;
/// Within `rsx_prog_inputs`: version, fixed, vp_bytes, fp_bytes (u32 each).
const IN_FIXED: usize = 4;
const IN_VP_BYTES: usize = 8;
const IN_FP_BYTES: usize = 12;

/// FNV-1a, 64-bit, as the renderer's `vk_fnv1a64`.
pub fn fnv1a64(bytes: &[u8], seed: u64) -> u64 {
    bytes.iter().fold(seed, |h, &b| {
        (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3)
    })
}
const FNV_SEED: u64 = 0xcbf2_9ce4_8422_2325;

/// The fingerprint of a program's first 16 bytes, as they sit in guest memory.
pub fn head16(b: &[u8; 16]) -> u64 {
    let a = u64::from_le_bytes(b[..8].try_into().unwrap());
    let c = u64::from_le_bytes(b[8..].try_into().unwrap());
    let h = a.wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ c.wrapping_mul(0xC2B2_AE3D_27D4_EB4F).rotate_left(31);
    h ^ (h >> 29)
}

/// A fragment program word as the RSX reads it: big-endian with its 16-bit halves swapped
/// (`rsx_fp_read_word`).
fn fp_word(b: &[u8]) -> u32 {
    u32::from_be_bytes(b[..4].try_into().unwrap()).rotate_left(16)
}

/// Walks the fragment program at the start of `b`: its length in bytes (instructions and
/// their inline constants, as `rsx_fp_program_size`) and a hash of its instructions alone,
/// or `None` when it does not end within `b`.
pub fn fp_walk(b: &[u8]) -> Option<(usize, u64)> {
    let mut h = FNV_SEED;
    let mut off = 0;
    while off + 16 <= b.len() {
        let w = [0, 4, 8, 12].map(|i| fp_word(&b[off + i..]));
        h = fnv1a64(&b[off..off + 16], h);
        off += 16;
        // A source of register type 2 (constant) reads the 16 bytes after the instruction.
        if w[1..].iter().any(|s| s & 3 == 2) {
            if off + 16 > b.len() {
                return None;
            }
            off += 16;
        }
        if w[0] & 1 != 0 {
            return Some((off, h ^ off as u64));
        }
    }
    None
}

/// One program on the list.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Prog {
    /// Vertex: [`fnv1a64`] of its bytes in host order (as the program list holds them).
    /// Fragment: [`fp_walk`]'s hash.
    pub hash: u64,
    /// [`head16`] of its first 16 bytes as guest memory holds them.
    pub head: u64,
    pub bytes: u32,
}

/// One program pair: what the draw engine generates one pipeline's shader text from.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Pair {
    /// Indices into [`List::vps`] and [`List::fps`], [`NONE`] for the built-in pair.
    pub vp: u32,
    pub fp: u32,
    /// The SPIR-V its text translated to when recorded: what the listed variants name.
    pub vs_hash: u64,
    pub fs_hash: u64,
    pub vs_words: u32,
    pub fs_words: u32,
    /// `rsx_prog_inputs`, as the renderer lays it out.
    pub inputs: Vec<u8>,
}

/// A key list.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct List {
    pub inputs_bytes: u32,
    pub vdesc_bytes: u32,
    pub vps: Vec<Prog>,
    pub fps: Vec<Prog>,
    pub pairs: Vec<Pair>,
    /// `vk_vdesc` records, `vdesc_bytes` each.
    pub vdescs: Vec<u8>,
}

struct Rd<'a> {
    b: &'a [u8],
    p: usize,
}
impl<'a> Rd<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        let s = self
            .b
            .get(self.p..self.p + n)
            .ok_or_else(|| format!("shader keys: cut off at byte {}", self.p))?;
        self.p += n;
        Ok(s)
    }
    fn u32(&mut self) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn u64(&mut self) -> Result<u64, String> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
}

/// The SPIR-V names a `vk_vdesc` starts with: vertex hash, fragment hash, their word counts.
pub fn vdesc_programs(v: &[u8]) -> (u64, u64, u32, u32) {
    (
        u64::from_le_bytes(v[0..8].try_into().unwrap()),
        u64::from_le_bytes(v[8..16].try_into().unwrap()),
        u32::from_le_bytes(v[16..20].try_into().unwrap()),
        u32::from_le_bytes(v[20..24].try_into().unwrap()),
    )
}

impl List {
    pub fn parse(b: &[u8]) -> Result<List, String> {
        let mut r = Rd { b, p: 0 };
        if r.take(8)? != MAGIC {
            return Err("shader keys: not a key list".into());
        }
        if r.u32()? != VERSION {
            return Err("shader keys: another version".into());
        }
        let mut l = List {
            inputs_bytes: r.u32()?,
            vdesc_bytes: r.u32()?,
            ..List::default()
        };
        let (nv, nf, np, nd) = (r.u32()?, r.u32()?, r.u32()?, r.u32()?);
        if l.vdesc_bytes < 24 || l.inputs_bytes < 16 {
            return Err("shader keys: record sizes".into());
        }
        let prog = |r: &mut Rd| -> Result<Prog, String> {
            let p = Prog {
                hash: r.u64()?,
                head: r.u64()?,
                bytes: r.u32()?,
            };
            r.u32()?;
            Ok(p)
        };
        for _ in 0..nv {
            l.vps.push(prog(&mut r)?);
        }
        for _ in 0..nf {
            l.fps.push(prog(&mut r)?);
        }
        for _ in 0..np {
            let p = Pair {
                vp: r.u32()?,
                fp: r.u32()?,
                vs_hash: r.u64()?,
                fs_hash: r.u64()?,
                vs_words: r.u32()?,
                fs_words: r.u32()?,
                inputs: r.take(l.inputs_bytes as usize)?.to_vec(),
            };
            let ok = |i: u32, n: usize| i == NONE || (i as usize) < n;
            if !ok(p.vp, l.vps.len()) || !ok(p.fp, l.fps.len()) || (p.vp == NONE) != (p.fp == NONE)
            {
                return Err("shader keys: a pair names no program".into());
            }
            // The renderer reads as many program bytes as the inputs say, from buffers as long
            // as the programs found: the two agree, within the draw engine's limits.
            if p.vp != NONE {
                let rd = |o: usize| u32::from_le_bytes(p.inputs[o..o + 4].try_into().unwrap());
                let (vb, fb) = (rd(IN_VP_BYTES), rd(IN_FP_BYTES));
                let (v, f) = (&l.vps[p.vp as usize], &l.fps[p.fp as usize]);
                if vb != v.bytes
                    || fb != f.bytes
                    || vb as usize > VP_MAX_BYTES
                    || fb as usize > FP_MAX_BYTES
                {
                    return Err("shader keys: a pair's program sizes".into());
                }
            }
            l.pairs.push(p);
        }
        l.vdescs = r.take(nd as usize * l.vdesc_bytes as usize)?.to_vec();
        if r.p != b.len() {
            return Err("shader keys: bytes after the last record".into());
        }
        Ok(l)
    }

    pub fn write(&self) -> Vec<u8> {
        let mut o = MAGIC.to_vec();
        let n_vdesc = self.vdescs.len() / self.vdesc_bytes.max(1) as usize;
        for v in [
            VERSION,
            self.inputs_bytes,
            self.vdesc_bytes,
            self.vps.len() as u32,
            self.fps.len() as u32,
            self.pairs.len() as u32,
            n_vdesc as u32,
        ] {
            o.extend_from_slice(&v.to_le_bytes());
        }
        for p in self.vps.iter().chain(&self.fps) {
            o.extend_from_slice(&p.hash.to_le_bytes());
            o.extend_from_slice(&p.head.to_le_bytes());
            o.extend_from_slice(&p.bytes.to_le_bytes());
            o.extend_from_slice(&0u32.to_le_bytes());
        }
        for p in &self.pairs {
            o.extend_from_slice(&p.vp.to_le_bytes());
            o.extend_from_slice(&p.fp.to_le_bytes());
            o.extend_from_slice(&p.vs_hash.to_le_bytes());
            o.extend_from_slice(&p.fs_hash.to_le_bytes());
            o.extend_from_slice(&p.vs_words.to_le_bytes());
            o.extend_from_slice(&p.fs_words.to_le_bytes());
            o.extend_from_slice(&p.inputs);
        }
        o.extend_from_slice(&self.vdescs);
        o
    }

    pub fn vdesc_count(&self) -> usize {
        self.vdescs.len() / self.vdesc_bytes.max(1) as usize
    }

    pub fn vdesc(&self, i: usize) -> &[u8] {
        let n = self.vdesc_bytes as usize;
        &self.vdescs[i * n..(i + 1) * n]
    }

    /// For each pair, the variants (indices) built from it.
    pub fn pair_variants(&self) -> Vec<Vec<u32>> {
        let mut by: HashMap<(u64, u64, u32, u32), Vec<u32>> = HashMap::new();
        for (i, p) in self.pairs.iter().enumerate() {
            by.entry((p.vs_hash, p.fs_hash, p.vs_words, p.fs_words))
                .or_default()
                .push(i as u32);
        }
        let mut out = vec![Vec::new(); self.pairs.len()];
        for d in 0..self.vdesc_count() {
            // A text two pairs share (the same SPIR-V) builds the variant once, from the first.
            if let Some(ps) = by.get(&vdesc_programs(self.vdesc(d))) {
                out[ps[0] as usize].push(d as u32);
            }
        }
        out
    }

    /// A key list from recorded program lists (`RSXPRG02`) and pipeline lists (`RSXPLS01`):
    /// every recorded pair, and every listed variant built from one of them. No program
    /// bytes are kept, only their hashes.
    pub fn build(program_lists: &[&[u8]], pipeline_lists: &[&[u8]]) -> Result<List, String> {
        let mut l = List::default();
        let mut vps: HashMap<(u64, u32), u32> = HashMap::new();
        let mut fps: HashMap<(u64, u32), u32> = HashMap::new();
        let mut pairs: HashMap<(u32, u32, Vec<u8>), ()> = HashMap::new();
        let mut texts: HashMap<(u64, u64, u32, u32), ()> = HashMap::new();
        for pl in program_lists {
            let mut r = Rd { b: pl, p: 0 };
            if r.take(8)? != PROGRAM_LIST_MAGIC {
                return Err("program list: not RSXPRG02".into());
            }
            while r.p < pl.len() {
                let len = r.u32()? as usize;
                let rec = r.take(len)?;
                // header, bytes, u32 check
                if len < PROG_HDR_FIXED + IN_FP_BYTES + 4 + 4 {
                    return Err("program list: short record".into());
                }
                let inputs_bytes = len - (PROG_HDR_FIXED + 4);
                let rd = |o: usize| u32::from_le_bytes(rec[o..o + 4].try_into().unwrap());
                let fixed = rd(PROG_HDR_FIXED + IN_FIXED);
                let (vb, fb) = (
                    rd(PROG_HDR_FIXED + IN_VP_BYTES) as usize,
                    rd(PROG_HDR_FIXED + IN_FP_BYTES) as usize,
                );
                let inputs_bytes = inputs_bytes
                    .checked_sub(vb + fb)
                    .ok_or("program list: record sizes")?;
                if l.inputs_bytes == 0 {
                    l.inputs_bytes = inputs_bytes as u32;
                } else if l.inputs_bytes as usize != inputs_bytes {
                    return Err("program list: inputs of two sizes".into());
                }
                let check = u32::from_le_bytes(rec[len - 4..].try_into().unwrap());
                let mut c: u32 = 0x811c_9dc5;
                for &b in &rec[..len - 4] {
                    c = (c ^ u32::from(b)).wrapping_mul(0x0100_0193);
                }
                if c != check {
                    break; // a torn tail
                }
                let hdr = &rec[..PROG_HDR_FIXED];
                let inputs = &rec[PROG_HDR_FIXED..PROG_HDR_FIXED + inputs_bytes];
                let vp = &rec[PROG_HDR_FIXED + inputs_bytes..][..vb];
                let fp = &rec[PROG_HDR_FIXED + inputs_bytes + vb..][..fb];
                let (vi, fi) = if fixed != 0 {
                    (NONE, NONE)
                } else {
                    if vp.len() < 16 || fp.len() < 16 || vp.len() % 16 != 0 {
                        continue;
                    }
                    let Some((flen, fhash)) = fp_walk(fp) else {
                        continue;
                    };
                    if flen != fp.len() {
                        continue;
                    }
                    let vguest = vp_guest_order(vp);
                    let vh = fnv1a64(vp, FNV_SEED);
                    let n = l.vps.len() as u32;
                    let vi = *vps.entry((vh, vp.len() as u32)).or_insert_with(|| {
                        l.vps.push(Prog {
                            hash: vh,
                            head: head16(vguest[..16].try_into().unwrap()),
                            bytes: vp.len() as u32,
                        });
                        n
                    });
                    let n = l.fps.len() as u32;
                    let fi = *fps.entry((fhash, flen as u32)).or_insert_with(|| {
                        l.fps.push(Prog {
                            hash: fhash,
                            head: head16(fp[..16].try_into().unwrap()),
                            bytes: flen as u32,
                        });
                        n
                    });
                    (vi, fi)
                };
                // The same pair with other inline constants is the same text.
                if pairs.insert((vi, fi, inputs.to_vec()), ()).is_some() {
                    continue;
                }
                let u64at = |o: usize| u64::from_le_bytes(hdr[o..o + 8].try_into().unwrap());
                let u32at = |o: usize| u32::from_le_bytes(hdr[o..o + 4].try_into().unwrap());
                let p = Pair {
                    vp: vi,
                    fp: fi,
                    vs_hash: u64at(8),
                    fs_hash: u64at(16),
                    vs_words: u32at(24),
                    fs_words: u32at(28),
                    inputs: inputs.to_vec(),
                };
                texts.insert((p.vs_hash, p.fs_hash, p.vs_words, p.fs_words), ());
                l.pairs.push(p);
            }
        }
        let mut seen: HashMap<Vec<u8>, ()> = HashMap::new();
        for pl in pipeline_lists {
            let mut r = Rd { b: pl, p: 0 };
            if r.take(8)? != PIPELINE_LIST_MAGIC {
                return Err("pipeline list: not RSXPLS01".into());
            }
            let size = r.u32()?;
            r.u32()?;
            if l.vdesc_bytes == 0 {
                l.vdesc_bytes = size;
            } else if l.vdesc_bytes != size {
                return Err("pipeline list: records of two sizes".into());
            }
            if size < 24 {
                return Err("pipeline list: record size".into());
            }
            while r.p + size as usize <= pl.len() {
                let v = r.take(size as usize)?;
                if texts.contains_key(&vdesc_programs(v)) && seen.insert(v.to_vec(), ()).is_none() {
                    l.vdescs.extend_from_slice(v);
                }
            }
        }
        if l.vdesc_bytes == 0 {
            return Err("no pipeline list".into());
        }
        Ok(l)
    }
}

/// A vertex program's bytes as guest memory holds them (big-endian words) from host order.
pub fn vp_guest_order(host: &[u8]) -> Vec<u8> {
    host.as_chunks::<4>()
        .0
        .iter()
        .flat_map(|w| [w[3], w[2], w[1], w[0]])
        .collect()
}

/// A [`List`]'s programs by fingerprint, for the scan.
pub struct Index {
    bloom: Vec<u64>,
    vp: HashMap<u64, Vec<u32>>,
    fp: HashMap<u64, Vec<u32>>,
    vp_max: usize,
}

const BLOOM_BITS: u32 = 16;

impl Index {
    pub fn new(l: &List) -> Index {
        let mut ix = Index {
            bloom: vec![0; 1 << (BLOOM_BITS - 6)],
            vp: HashMap::new(),
            fp: HashMap::new(),
            vp_max: 0,
        };
        for (i, p) in l.vps.iter().enumerate() {
            ix.vp.entry(p.head).or_default().push(i as u32);
            ix.set(p.head);
            ix.vp_max = ix.vp_max.max(p.bytes as usize);
        }
        for (i, p) in l.fps.iter().enumerate() {
            ix.fp.entry(p.head).or_default().push(i as u32);
            ix.set(p.head);
        }
        ix
    }
    fn set(&mut self, h: u64) {
        let b = (h >> (64 - BLOOM_BITS)) as usize;
        self.bloom[b >> 6] |= 1 << (b & 63);
    }
    #[inline]
    fn maybe(&self, h: u64) -> bool {
        let b = (h >> (64 - BLOOM_BITS)) as usize;
        self.bloom[b >> 6] & (1 << (b & 63)) != 0
    }
}

/// Programs found so far: each one's bytes (vertex in host order, fragment as in memory).
#[derive(Default)]
pub struct Found {
    pub vp: Vec<Option<Vec<u8>>>,
    pub fp: Vec<Option<Vec<u8>>>,
    /// What the last [`scan_block`] calls found, for the log: kind (`b'u'` a vertex program in
    /// an upload, `b'v'` one stored whole, `b'f'` a fragment program), index, offset in the block.
    pub hits: Vec<(u8, u32, usize)>,
}

impl Found {
    pub fn new(l: &List) -> Found {
        Found {
            vp: vec![None; l.vps.len()],
            fp: vec![None; l.fps.len()],
            hits: Vec::new(),
        }
    }
    pub fn counts(&self) -> (usize, usize) {
        (
            self.vp.iter().filter(|v| v.is_some()).count(),
            self.fp.iter().filter(|v| v.is_some()).count(),
        )
    }
}

/// An NV4097 `SET_TRANSFORM_PROGRAM` method header (big-endian word): how many words follow.
#[inline]
fn vp_header(w: u32) -> Option<usize> {
    // No jump, call or return; subchannel 0; methods 0x0B80..0x0BFC.
    if w & 0xA003_E003 != 0 || !(0x0B80..=0x0BFC).contains(&(w & 0x1FFC)) {
        return None;
    }
    let n = ((w >> 18) & 0x7FF) as usize;
    (1..=32).contains(&n).then_some(n)
}

/// Looks for listed programs in `data` (guest memory from `ea`), at positions before `limit`
/// (the bytes after it are only read to finish a program that starts before it). Returns
/// how many programs it found that were not found before.
pub fn scan_block(l: &List, ix: &Index, found: &mut Found, data: &[u8], limit: usize) -> usize {
    let mut new = 0;
    let limit = limit.min(data.len());
    let mut vbuf = Vec::with_capacity(VP_MAX_BYTES);
    let mut off = 0;
    while off < limit && off + 16 <= data.len() {
        // Fragment programs, and vertex programs stored whole (big-endian words, where the
        // game keeps them before it uploads them), 16-byte aligned.
        if off & 15 == 0 {
            let h = head16(data[off..off + 16].try_into().unwrap());
            if ix.maybe(h)
                && let Some(c) = ix.vp.get(&h)
            {
                for &i in c {
                    let p = &l.vps[i as usize];
                    let b = p.bytes as usize;
                    if found.vp[i as usize].is_some() || off + b > data.len() {
                        continue;
                    }
                    vbuf.clear();
                    for w in data[off..off + b].as_chunks::<4>().0 {
                        vbuf.extend_from_slice(&[w[3], w[2], w[1], w[0]]);
                    }
                    if fnv1a64(&vbuf, FNV_SEED) == p.hash {
                        found.vp[i as usize] = Some(vbuf.clone());
                        found.hits.push((b'v', i, off));
                        new += 1;
                    }
                }
            }
            if ix.maybe(h)
                && let Some(c) = ix.fp.get(&h)
            {
                for &i in c {
                    let p = &l.fps[i as usize];
                    if found.fp[i as usize].is_some() {
                        continue;
                    }
                    let end = (off + p.bytes as usize).min(data.len());
                    if let Some((n, fh)) = fp_walk(&data[off..end])
                        && n == p.bytes as usize
                        && fh == p.hash
                    {
                        found.fp[i as usize] = Some(data[off..off + n].to_vec());
                        found.hits.push((b'f', i, off));
                        new += 1;
                    }
                }
            }
        }
        // Vertex programs, uploaded behind a method header: a program starts at any
        // instruction of a run (the game uploads several back to back).
        if let Some(n) = data
            .get(off..off + 4)
            .and_then(|w| vp_header(u32::from_be_bytes(w.try_into().unwrap())))
        {
            for k in 0..n / 4 {
                let at = off + 4 + 16 * k;
                let Some(first) = data.get(at..at + 16) else {
                    break;
                };
                let h = head16(first.try_into().unwrap());
                if !ix.maybe(h) {
                    continue;
                }
                let Some(c) = ix.vp.get(&h) else { continue };
                if c.iter().all(|&i| found.vp[i as usize].is_some()) {
                    continue;
                }
                vp_collect(data, off, 4 * k, ix.vp_max, &mut vbuf);
                for &i in c {
                    let p = &l.vps[i as usize];
                    let b = p.bytes as usize;
                    if found.vp[i as usize].is_none()
                        && vbuf.len() >= b
                        && fnv1a64(&vbuf[..b], FNV_SEED) == p.hash
                    {
                        found.vp[i as usize] = Some(vbuf[..b].to_vec());
                        found.hits.push((b'u', i, at));
                        new += 1;
                    }
                }
            }
        }
        off += 4;
    }
    new
}

/// The vertex program words behind the header at `off` from its `skip`-th word on, and the
/// headers that continue it, in host order, up to `max` bytes.
fn vp_collect(data: &[u8], mut off: usize, mut skip: usize, max: usize, out: &mut Vec<u8>) {
    out.clear();
    while out.len() < max && off + 4 <= data.len() {
        let Some(n) = vp_header(u32::from_be_bytes(data[off..off + 4].try_into().unwrap())) else {
            break;
        };
        off += 4;
        let Some(words) = data.get(off + skip * 4..off + n * 4) else {
            break;
        };
        for w in words.as_chunks::<4>().0 {
            out.extend_from_slice(&[w[3], w[2], w[1], w[0]]);
        }
        off += n * 4;
        skip = 0;
    }
}

/// The pairs whose programs are all found, by index.
pub fn ready_pairs(l: &List, found: &Found) -> Vec<u32> {
    l.pairs
        .iter()
        .enumerate()
        .filter(|(_, p)| {
            p.vp == NONE || (found.vp[p.vp as usize].is_some() && found.fp[p.fp as usize].is_some())
        })
        .map(|(i, _)| i as u32)
        .collect()
}

// ---- the run: registration, the scan thread, the compile workers and the kept pipelines ----

/// What the renderer supplies (`rsx_skeys_ops`, `rsx_shader_keys.h`). Valid for the run.
#[repr(C)]
pub struct Ops {
    pub version: u32,
    /// `sizeof(rsx_prog_inputs)` and `sizeof(vk_vdesc)`: a list made for other ones is not used.
    pub inputs_bytes: u32,
    pub vdesc_bytes: u32,
    pub guest_base: *mut u8,
    /// The guest ranges the RSX reads, as (ea, bytes) pairs; returns the count.
    pub regions: Option<unsafe extern "C" fn(pairs: *mut u32, max: u32) -> u32>,
    /// Generates a pair's shader text at this run's settings and translates it (into the
    /// SPIR-V cache): the SPIR-V hashes and word counts and two shader modules. 0 when done.
    pub translate: Option<
        unsafe extern "C" fn(
            inputs: *const u8,
            vp: *const u8,
            fp: *const u8,
            hash: *mut u64,
            words: *mut u32,
            modules: *mut u64,
        ) -> i32,
    >,
    /// A listed variant with its programs replaced, into `out` (`vdesc_bytes`): its key, or 0
    /// when it is not to be built here (invalid, or the start's pre-warm keeps it).
    pub variant: Option<
        unsafe extern "C" fn(
            vdesc: *const u8,
            hash: *const u64,
            words: *const u32,
            out: *mut u8,
        ) -> u64,
    >,
    /// Builds a variant from [`Ops::variant`]'s output with the modules: the pipeline, or 0.
    pub build: Option<unsafe extern "C" fn(vdesc: *const u8, modules: *const u64) -> u64>,
    pub destroy_pipeline: Option<unsafe extern "C" fn(pipe: u64)>,
    pub destroy_modules: Option<unsafe extern "C" fn(modules: *const u64)>,
    /// Nonzero while a draw waits for a pipeline: the workers hold off.
    pub busy: Option<unsafe extern "C" fn() -> i32>,
}

/// `RSX_SKEYS_OPS_VERSION`.
pub const OPS_VERSION: u32 = 1;

#[derive(Clone, Copy)]
struct OpsCopy {
    inputs_bytes: u32,
    vdesc_bytes: u32,
    guest_base: usize,
    regions: unsafe extern "C" fn(*mut u32, u32) -> u32,
    translate:
        unsafe extern "C" fn(*const u8, *const u8, *const u8, *mut u64, *mut u32, *mut u64) -> i32,
    variant: unsafe extern "C" fn(*const u8, *const u64, *const u32, *mut u8) -> u64,
    build: unsafe extern "C" fn(*const u8, *const u64) -> u64,
    destroy_pipeline: unsafe extern "C" fn(u64),
    destroy_modules: unsafe extern "C" fn(*const u64),
    busy: unsafe extern "C" fn() -> i32,
}

/// The kept pipelines by variant key.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Slot {
    /// A worker is building it.
    Building,
    Ready(u64),
    /// A draw took it, or built its own after asking first: never built here.
    Taken,
    /// A draw asked before it was listed.
    Missed,
}

#[derive(Default)]
struct Stats {
    scans: AtomicU32,
    scan_us: AtomicU64,
    scanned_mb: AtomicU64,
    translated: AtomicU32,
    /// Pairs whose variants the start's pre-warm already keeps.
    prewarmed: AtomicU32,
    failed: AtomicU32,
    built: AtomicU32,
    taken: AtomicU32,
    waited: AtomicU32,
    /// Draws that built a variant themselves (none was kept for them).
    missed: AtomicU32,
    late: AtomicU32,
}

/// A pair ready to compile: its index and its programs (vertex in host order, fragment as found).
type Job = (u32, Vec<u8>, Vec<u8>);

struct Run {
    ops: OpsCopy,
    list: Arc<List>,
    variants: Vec<Vec<u32>>,
    t0: Instant,
    stop: AtomicBool,
    kick: AtomicBool,
    /// When the renderer last made a pipeline from new programs: ms since `t0`, plus one.
    last_kick: AtomicU64,
    wake: (Mutex<()>, Condvar),
    jobs: (Mutex<VecDeque<Job>>, Condvar),
    table: Mutex<HashMap<u64, Slot>>,
    stats: Stats,
    verbose: bool,
    /// Jobs a worker has taken and not finished (raised under the jobs lock, so a job is
    /// always either queued or counted here), and jobs finished: [`progress`].
    active: AtomicU32,
    finished: AtomicU32,
    /// Set once the first scan has queued what it found: until then "nothing pending" does not
    /// mean there is nothing to do.
    scanned: AtomicBool,
    /// When a draw last waited for a pipeline a worker is building (ms since `t0`, plus 1).
    last_wait: AtomicU64,
}

/// A taken job, counted in [`Run::active`] until it ends, however it ends.
struct JobGuard<'a>(&'a Run);

impl Drop for JobGuard<'_> {
    fn drop(&mut self) {
        self.0.finished.fetch_add(1, Ordering::Relaxed);
        self.0.active.fetch_sub(1, Ordering::Release);
    }
}

/// The shader keys' work, for the up-front compile.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Progress {
    /// Pairs finished.
    pub done: u32,
    /// Pairs found and waiting or compiling.
    pub pending: u32,
    /// The first scan of the game's memory is still to finish: more pairs are likely to come.
    pub scanning: bool,
}

/// The keys' work so far; all zero when no run is active.
pub fn progress() -> Progress {
    let Some(run) = RUN
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .map(|(r, _)| r.clone())
    else {
        return Progress::default();
    };
    // Before the queue is read: the scan sets it after queueing, so work seen missing here
    // with the flag set really is not there.
    let scanning = !run.scanned.load(Ordering::Acquire);
    let queued = run.jobs.0.lock().unwrap_or_else(|e| e.into_inner()).len();
    Progress {
        done: run.finished.load(Ordering::Relaxed),
        pending: u32::try_from(queued)
            .unwrap_or(u32::MAX)
            .saturating_add(run.active.load(Ordering::Acquire)),
        scanning,
    }
}

static REGISTERED: OnceLock<Arc<List>> = OnceLock::new();
type Running = (Arc<Run>, Vec<JoinHandle<()>>);
static RUN: Mutex<Option<Running>> = Mutex::new(None);
/// A cheap check for the draw path: a run is active.
static ACTIVE: AtomicBool = AtomicBool::new(false);

/// Registers the game's key list (its bytes, as [`List::write`] makes them). The first call
/// wins. Without one, `RSX_SHADER_KEYS=<file>` names a list; `RSX_SHADER_KEYS=0` turns the
/// whole thing off.
pub fn register(bytes: &[u8]) -> Result<(), String> {
    let l = List::parse(bytes)?;
    let _ = REGISTERED.set(Arc::new(l));
    Ok(())
}

/// `RSX_SHADER_KEYS`: `0` none, a file that list, unset the registered one.
fn the_list() -> Option<Arc<List>> {
    match std::env::var_os("RSX_SHADER_KEYS") {
        Some(v) if v == "0" => None,
        Some(v) if !v.is_empty() => {
            match std::fs::read(&v)
                .map_err(|e| e.to_string())
                .and_then(|b| List::parse(&b))
            {
                Ok(l) => Some(Arc::new(l)),
                Err(e) => {
                    eprintln!("[shader keys] {}: {e}", v.to_string_lossy());
                    REGISTERED.get().cloned()
                }
            }
        }
        _ => REGISTERED.get().cloned(),
    }
}

fn log(run: &Run, msg: std::fmt::Arguments) {
    eprintln!(
        "[shader keys] {:.1} s: {msg}",
        run.t0.elapsed().as_secs_f64()
    );
}

/// Starts the scan and the workers. Called once the renderer is up.
///
/// # Safety
///
/// `ops` points to an [`Ops`] whose functions and `guest_base` stay valid until [`stop`]
/// returns.
pub unsafe fn start(ops: *const Ops) {
    // SAFETY: the caller passes a valid Ops (or null).
    let Some(o) = (unsafe { ops.as_ref() }) else {
        return;
    };
    let Some(list) = the_list() else { return };
    let (
        OPS_VERSION,
        Some(regions),
        Some(translate),
        Some(variant),
        Some(build),
        Some(destroy_pipeline),
        Some(destroy_modules),
        Some(busy),
    ) = (
        o.version,
        o.regions,
        o.translate,
        o.variant,
        o.build,
        o.destroy_pipeline,
        o.destroy_modules,
        o.busy,
    )
    else {
        eprintln!("[shader keys] the renderer's interface is another version; not used");
        return;
    };
    if list.inputs_bytes != o.inputs_bytes
        || list.vdesc_bytes != o.vdesc_bytes
        || o.guest_base.is_null()
    {
        eprintln!(
            "[shader keys] the list was made for other records ({}/{} bytes, this renderer {}/{}); not used",
            list.inputs_bytes, list.vdesc_bytes, o.inputs_bytes, o.vdesc_bytes
        );
        return;
    }
    let ops = OpsCopy {
        inputs_bytes: o.inputs_bytes,
        vdesc_bytes: o.vdesc_bytes,
        guest_base: o.guest_base as usize,
        regions,
        translate,
        variant,
        build,
        destroy_pipeline,
        destroy_modules,
        busy,
    };
    start_with(ops, list);
}

fn start_with(ops: OpsCopy, list: Arc<List>) {
    let mut g = RUN.lock().unwrap_or_else(|e| e.into_inner());
    if g.is_some() {
        return;
    }
    let run = Arc::new(Run {
        ops,
        variants: list.pair_variants(),
        list,
        t0: Instant::now(),
        stop: AtomicBool::new(false),
        kick: AtomicBool::new(false),
        last_kick: AtomicU64::new(0),
        wake: (Mutex::new(()), Condvar::new()),
        jobs: (Mutex::new(VecDeque::new()), Condvar::new()),
        table: Mutex::new(HashMap::new()),
        stats: Stats::default(),
        verbose: std::env::var_os("RSX_SHADER_KEYS_LOG").is_some_and(|v| v == "1"),
        active: AtomicU32::new(0),
        finished: AtomicU32::new(0),
        scanned: AtomicBool::new(false),
        last_wait: AtomicU64::new(0),
    });
    log(
        &run,
        format_args!(
            "{} vertex and {} fragment programs, {} pairs, {} variants listed",
            run.list.vps.len(),
            run.list.fps.len(),
            run.list.pairs.len(),
            run.list.vdesc_count()
        ),
    );
    let workers: u32 = std::env::var("RSX_SHADER_KEYS_THREADS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(2)
        .clamp(1, 8);
    let mut threads = Vec::new();
    let r = run.clone();
    if let Ok(t) = std::thread::Builder::new()
        .name("shader compile scan".into())
        .spawn(move || scan_thread(&r))
    {
        threads.push(t);
    } else {
        run.scanned.store(true, Ordering::Release); // nothing to wait for
    }
    for i in 0..workers {
        let r = run.clone();
        if let Ok(t) = std::thread::Builder::new()
            .name(format!("shader compile keys {i}"))
            .spawn(move || worker(&r, i))
        {
            threads.push(t);
        }
    }
    ACTIVE.store(true, Ordering::Release);
    *g = Some((run, threads));
}

impl Run {
    /// Tells every thread to stop. Each wake goes through its waiters' lock: a thread that has
    /// checked `stop` but not parked yet would otherwise miss it and sleep for good.
    fn halt(&self) {
        self.stop.store(true, Ordering::Release);
        {
            let _g = self.wake.0.lock().unwrap_or_else(|e| e.into_inner());
            self.wake.1.notify_all();
        }
        let _g = self.jobs.0.lock().unwrap_or_else(|e| e.into_inner());
        self.jobs.1.notify_all();
    }
}

/// Stops the threads and destroys the pipelines no draw took. Called before the renderer's
/// device goes.
pub fn stop() {
    let Some((run, threads)) = RUN.lock().unwrap_or_else(|e| e.into_inner()).take() else {
        return;
    };
    ACTIVE.store(false, Ordering::Release);
    run.halt();
    for t in threads {
        let _ = t.join();
    }
    let mut left = 0;
    for s in run
        .table
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .values_mut()
    {
        if let Slot::Ready(p) = *s {
            // SAFETY: a pipeline from Ops::build no draw took; the renderer is still up.
            unsafe { (run.ops.destroy_pipeline)(p) };
            *s = Slot::Taken;
            left += 1;
        }
    }
    summary(&run, left);
}

fn summary(run: &Run, unused: u32) {
    let s = &run.stats;
    log(
        run,
        format_args!(
            "{} scans ({} MB, {:.0} ms in all); {} pairs translated ({} failed, {} pre-warmed at the start), {} variants built, \
             {} taken by draws ({} waited for), {} unused, {} asked for before they were built",
            s.scans.load(Ordering::Relaxed),
            s.scanned_mb.load(Ordering::Relaxed),
            s.scan_us.load(Ordering::Relaxed) as f64 / 1e3,
            s.translated.load(Ordering::Relaxed),
            s.failed.load(Ordering::Relaxed),
            s.prewarmed.load(Ordering::Relaxed),
            s.built.load(Ordering::Relaxed),
            s.taken.load(Ordering::Relaxed),
            s.waited.load(Ordering::Relaxed),
            unused,
            s.late.load(Ordering::Relaxed),
        ),
    );
}

/// The renderer made a pipeline from programs it had not translated before: new programs may
/// be in memory, so the scan runs soon. Cheap; any thread.
pub fn kick() {
    if !ACTIVE.load(Ordering::Acquire) {
        return;
    }
    if let Some((run, _)) = RUN.try_lock().ok().as_deref().and_then(|r| r.as_ref()) {
        run.last_kick
            .store(run.t0.elapsed().as_millis() as u64 + 1, Ordering::Release);
        if !run.kick.swap(true, Ordering::AcqRel) {
            // Through the scan thread's lock, so the notice can't land between its check of
            // the flag and its wait (it would sleep out the interval).
            drop(run.wake.0.lock().unwrap_or_else(|e| e.into_inner()));
            run.wake.1.notify_one();
        }
    }
}

/// What [`take`] found.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Take {
    /// Not kept here: the draw builds it (and it never will be).
    None,
    /// The pipeline, now the draw's.
    Ready(u64),
    /// A worker is building it: ask again.
    Building,
}

/// A draw's first need of the variant with this key (`vk_vdesc_key`).
pub fn take(key: u64) -> Take {
    if !ACTIVE.load(Ordering::Acquire) {
        return Take::None;
    }
    let g = RUN.lock().unwrap_or_else(|e| e.into_inner());
    let Some((run, _)) = g.as_ref() else {
        return Take::None;
    };
    take_in(run, key)
}

fn take_in(run: &Run, key: u64) -> Take {
    let mut t = run.table.lock().unwrap_or_else(|e| e.into_inner());
    match t.get(&key).copied() {
        Some(Slot::Ready(p)) => {
            t.insert(key, Slot::Taken);
            run.stats.taken.fetch_add(1, Ordering::Relaxed);
            Take::Ready(p)
        }
        Some(Slot::Building) => {
            run.stats.waited.fetch_add(1, Ordering::Relaxed);
            run.last_wait
                .store(run.t0.elapsed().as_millis() as u64 + 1, Ordering::Relaxed);
            Take::Building
        }
        Some(Slot::Taken | Slot::Missed) => Take::None,
        None => {
            t.insert(key, Slot::Missed);
            let n = run.stats.missed.fetch_add(1, Ordering::Relaxed);
            if run.verbose && n < 400 {
                log(run, format_args!("a draw builds variant {key:016x} itself"));
            }
            Take::None
        }
    }
}

/// What the scan reads, as host address ranges, merged: the ranges the RSX reads (local
/// memory, the IO mappings) and the guest's main memory, where the game keeps its programs
/// before it uploads them. Only resident pages of them are read ([`readable`]).
fn ranges(run: &Run) -> Vec<(usize, usize)> {
    const MAIN: (u32, u32) = (0x0001_0000, 0x3FFF_0000);
    let mut r: Vec<(usize, usize)> = regions(run)
        .into_iter()
        .chain(std::iter::once(MAIN))
        .map(|(ea, len)| {
            // From a page boundary, so every block starts 8-byte aligned ([`block_sum`]).
            let a = run.ops.guest_base + ea as usize;
            (a & !0xFFF, a + len as usize)
        })
        .collect();
    r.sort_unstable();
    let mut out: Vec<(usize, usize)> = Vec::with_capacity(r.len());
    for (a, b) in r {
        match out.last_mut() {
            Some(last) if a <= last.1 => last.1 = last.1.max(b),
            _ => out.push((a, b)),
        }
    }
    out
}

fn regions(run: &Run) -> Vec<(u32, u32)> {
    let mut pairs = [0u32; 64];
    // SAFETY: room for 32 pairs, as passed.
    let n = unsafe { (run.ops.regions)(pairs.as_mut_ptr(), 32) }.min(32) as usize;
    pairs[..2 * n]
        .as_chunks::<2>()
        .0
        .iter()
        .map(|p| (p[0], p[1]))
        .filter(|&(_, len)| len >= 0x10000)
        .collect()
}

/// Which pages of `[addr, addr + len)` (page aligned) are resident, a byte each: reading one
/// that is not would make the OS back it with memory.
#[cfg(unix)]
fn resident(addr: usize, len: usize, page: usize, out: &mut Vec<u8>) -> bool {
    out.clear();
    out.resize(len.div_ceil(page), 0);
    // SAFETY: `addr` is page aligned, `out` has a byte for every page of the range.
    unsafe { libc::mincore(addr as *mut libc::c_void, len, out.as_mut_ptr().cast()) == 0 }
}

/// The parts of `[start, end)` worth reading, as absolute ranges: its resident pages. None
/// where residency cannot be asked (Windows has no `mincore`; `QueryWorkingSetEx` would do),
/// since reading an untouched page makes the OS back it.
fn readable(start: usize, end: usize, res: &mut Vec<u8>) -> Vec<(usize, usize)> {
    #[cfg(unix)]
    {
        // SAFETY: sysconf has no preconditions.
        let page = (unsafe { libc::sysconf(libc::_SC_PAGESIZE) } as usize).max(4096);
        let a = start & !(page - 1);
        if resident(a, end - a, page, res) {
            let mut runs = Vec::new();
            let mut i = 0;
            while i < res.len() {
                if res[i] & 1 == 0 {
                    i += 1;
                    continue;
                }
                let s = i;
                while i < res.len() && res[i] & 1 != 0 {
                    i += 1;
                }
                runs.push(((a + s * page).max(start), (a + i * page).min(end)));
            }
            return runs;
        }
    }
    let _ = (start, end, res);
    Vec::new()
}

/// A quick checksum of a block, to skip one that has not changed since the last pass.
///
/// # Safety
///
/// `[at, at + len)` is readable, `at` 8-byte aligned and `len` a multiple of 32 (whole pages).
/// Another thread may write it: the reads are volatile, and a torn sum only rescans a block.
unsafe fn block_sum(at: usize, len: usize) -> u64 {
    let p = at as *const u64;
    let mut a = [0x9E37_79B9_7F4A_7C15u64, 1, 2, 3];
    for j in (0..len / 8).step_by(4) {
        for (i, x) in a.iter_mut().enumerate() {
            // SAFETY: inside the range, as the caller promises.
            let w = unsafe { p.add(j + i).read_volatile() };
            *x = (*x ^ w).wrapping_mul(0x0100_0000_01B3);
        }
    }
    a[0] ^ a[1].rotate_left(16) ^ a[2].rotate_left(32) ^ a[3].rotate_left(48)
}

/// One pass over the memory the RSX reads: programs found that were not before, bytes read,
/// bytes scanned (blocks unchanged since the last pass are skipped; `sums` keeps their sums).
fn scan_once(
    run: &Run,
    ix: &Index,
    found: &mut Found,
    sums: &mut HashMap<usize, (usize, u64)>,
) -> (usize, u64, u64) {
    const CHUNK: usize = 1 << 20;
    // Enough to finish a program that starts at the end of a chunk.
    const TAIL: usize = VP_MAX_BYTES * 2 + 1024;
    let mut buf = vec![0u8; CHUNK + TAIL];
    let mut res = Vec::new();
    let (mut new, mut bytes, mut scanned) = (0, 0u64, 0u64);
    for (base, end) in ranges(run) {
        let mut host = base;
        while host < end && !run.stop.load(Ordering::Relaxed) {
            let next = (host + CHUNK).min(end);
            for (lo, hi) in readable(host, (next + TAIL).min(end), &mut res) {
                if lo >= next {
                    continue;
                }
                bytes += (hi.min(next) - lo) as u64;
                // The sum covers the tail too: a program that starts in this block and was
                // finished past its end since the last pass is looked for again.
                let m = hi - lo;
                // SAFETY: resident pages of the guest arena, `lo` page aligned.
                let sum = unsafe { block_sum(lo, m & !31) };
                if sums.insert(lo, (m, sum)) == Some((m, sum)) {
                    continue;
                }
                // SAFETY: inside the guest arena, resident. Another thread may be writing it:
                // the copy can be torn, and a program counts only when its bytes match its key.
                unsafe { std::ptr::copy_nonoverlapping(lo as *const u8, buf.as_mut_ptr(), m) };
                scanned += m as u64;
                new += scan_block(&run.list, ix, found, &buf[..m], next - lo);
                if run.verbose {
                    for (k, i, off) in found.hits.drain(..) {
                        let ea = lo + off - run.ops.guest_base;
                        let what = match k {
                            b'u' => "vertex program (upload)",
                            b'v' => "vertex program (whole)",
                            _ => "fragment program",
                        };
                        log(run, format_args!("{what} {i} at 0x{ea:08X}"));
                    }
                }
                found.hits.clear();
            }
            host = next;
        }
    }
    (new, bytes, scanned)
}

fn scan_thread(run: &Arc<Run>) {
    crate::thread::thread_started(c"shader compile scan");
    let ix = Index::new(&run.list);
    let mut found = Found::new(&run.list);
    let mut queued = vec![false; run.list.pairs.len()];
    let mut interval = Duration::from_secs(1);
    let mut last: Option<Instant> = None;
    let mut sums = HashMap::new();
    loop {
        {
            let g = run.wake.0.lock().unwrap_or_else(|e| e.into_inner());
            let _ = run
                .wake
                .1
                .wait_timeout_while(g, interval, |_| {
                    !run.stop.load(Ordering::Acquire) && !run.kick.load(Ordering::Acquire)
                })
                .unwrap_or_else(|e| e.into_inner());
        }
        if run.stop.load(Ordering::Acquire) {
            return;
        }
        // At most one scan a second, and not while the renderer compiles: a kick means new
        // programs are coming into memory, and the scan waits until it has been quiet for
        // half a second (up to 5 s), so it does not compete with the draws' own compiles.
        if let Some(t) = last {
            let gap = Duration::from_secs(1).saturating_sub(t.elapsed());
            if !gap.is_zero() {
                std::thread::sleep(gap);
            }
        }
        let kicked = run.kick.swap(false, Ordering::AcqRel);
        let w0 = Instant::now();
        // SAFETY: a plain query of the renderer's counters.
        while (since_kick(run) < 500 || unsafe { (run.ops.busy)() } != 0)
            && w0.elapsed() < Duration::from_secs(5)
            && !run.stop.load(Ordering::Relaxed)
        {
            std::thread::sleep(Duration::from_millis(50));
        }
        let t = Instant::now();
        let (new, bytes, scanned) = scan_once(run, &ix, &mut found, &mut sums);
        last = Some(Instant::now());
        let us = t.elapsed().as_micros() as u64;
        let s = &run.stats;
        let n = s.scans.fetch_add(1, Ordering::Relaxed) + 1;
        s.scan_us.fetch_add(us, Ordering::Relaxed);
        s.scanned_mb.fetch_add(bytes >> 20, Ordering::Relaxed);
        let mut jobs = Vec::new();
        for p in ready_pairs(&run.list, &found) {
            // A pair with no listed variant has nothing to build: not work, for the workers or
            // the progress bar.
            if !std::mem::replace(&mut queued[p as usize], true)
                && !run.variants[p as usize].is_empty()
            {
                let pr = &run.list.pairs[p as usize];
                let get = |v: &Vec<Option<Vec<u8>>>, i: u32| {
                    if i == NONE {
                        Vec::new()
                    } else {
                        v[i as usize].clone().unwrap_or_default()
                    }
                };
                jobs.push((p, get(&found.vp, pr.vp), get(&found.fp, pr.fp)));
            }
        }
        let all = queued.iter().all(|&q| q);
        if new > 0 || run.verbose || n <= 3 {
            let (v, f) = found.counts();
            log(
                run,
                format_args!(
                    "scan {n}: {} MB read, {} MB scanned in {:.1} ms, {new} programs new ({v} of {} vertex, {f} of {} fragment \
                     found), {} pairs ready to compile; draws: {} took a kept pipeline, {} waited for one, {} built \
                     their own ({} listed later)",
                    bytes >> 20,
                    scanned >> 20,
                    us as f64 / 1e3,
                    run.list.vps.len(),
                    run.list.fps.len(),
                    jobs.len(),
                    s.taken.load(Ordering::Relaxed),
                    s.waited.load(Ordering::Relaxed),
                    s.missed.load(Ordering::Relaxed),
                    s.late.load(Ordering::Relaxed),
                ),
            );
        }
        if !jobs.is_empty() {
            let mut q = run.jobs.0.lock().unwrap_or_else(|e| e.into_inner());
            q.extend(jobs);
            run.jobs.1.notify_all();
        }
        run.scanned.store(true, Ordering::Release);
        if all {
            log(run, format_args!("every listed pair found; the scan stops"));
            return;
        }
        // Back off while nothing new turns up, to 4 s (a level streams its later areas in
        // a few seconds ahead); a kick or a find brings it back to a second.
        interval = if new > 0 || kicked {
            Duration::from_secs(1)
        } else {
            (interval * 2).min(Duration::from_secs(4))
        };
    }
}

/// Whether a draw waited for one of the workers' pipelines in the last second.
fn draw_waits(run: &Run) -> bool {
    match run.last_wait.load(Ordering::Relaxed) {
        0 => false,
        w => (run.t0.elapsed().as_millis() as u64 + 1).saturating_sub(w) < 1000,
    }
}

/// Milliseconds since the renderer last made a pipeline from new programs.
fn since_kick(run: &Run) -> u64 {
    match run.last_kick.load(Ordering::Acquire) {
        0 => u64::MAX,
        k => (run.t0.elapsed().as_millis() as u64 + 1).saturating_sub(k),
    }
}

/// Holds a worker off while a draw waits for a pipeline or the renderer has just made one (it
/// is translating its text then): the driver compiles one pipeline at a time, and a draw
/// behind a worker's compile is the hitch this is meant to remove.
fn wait_quiet(run: &Run) {
    // SAFETY: a plain query of the renderer's counters.
    while (unsafe { (run.ops.busy)() } != 0 || since_kick(run) < 200)
        && !run.stop.load(Ordering::Relaxed)
    {
        std::thread::sleep(Duration::from_millis(2));
    }
}

fn worker(run: &Arc<Run>, i: u32) {
    let name = std::ffi::CString::new(format!("shader compile keys {i}")).unwrap_or_default();
    crate::thread::thread_started(&name);
    let mut vbuf = vec![0u8; run.ops.vdesc_bytes as usize];
    loop {
        let job = {
            let mut q = run.jobs.0.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                if run.stop.load(Ordering::Acquire) {
                    return;
                }
                if let Some(j) = q.pop_front() {
                    run.active.fetch_add(1, Ordering::Relaxed);
                    break j;
                }
                q = run.jobs.1.wait(q).unwrap_or_else(|e| e.into_inner());
            }
        };
        let _job = JobGuard(run);
        crate::thread::compile_class(crate::prewarm::ffi::held() || draw_waits(run));
        let (p, vp, fp) = job;
        let pair = &run.list.pairs[p as usize];
        debug_assert_eq!(pair.inputs.len(), run.ops.inputs_bytes as usize);
        // At the recorded settings the text is the recorded one: when the start's pre-warm
        // already keeps every variant under its recorded name (a warm profile), there is
        // nothing to do. Another resolution names WPOS programs differently: translated.
        let (rh, rw) = ([pair.vs_hash, pair.fs_hash], [pair.vs_words, pair.fs_words]);
        if run.variants[p as usize].iter().all(|&d| {
            // SAFETY: a listed vdesc and a buffer of vdesc_bytes.
            let key = unsafe {
                (run.ops.variant)(
                    run.list.vdesc(d as usize).as_ptr(),
                    rh.as_ptr(),
                    rw.as_ptr(),
                    vbuf.as_mut_ptr(),
                )
            };
            key == 0
        }) {
            run.stats.prewarmed.fetch_add(1, Ordering::Relaxed);
            continue;
        }
        wait_quiet(run);
        let t = Instant::now();
        let (mut hash, mut words, mut mods) = ([0u64; 2], [0u32; 2], [0u64; 2]);
        let ptr = |v: &Vec<u8>| {
            if v.is_empty() {
                std::ptr::null()
            } else {
                v.as_ptr()
            }
        };
        // SAFETY: inputs is inputs_bytes long (checked at start), the programs are their listed
        // lengths, and the outputs have room for two each.
        let rc = unsafe {
            (run.ops.translate)(
                pair.inputs.as_ptr(),
                ptr(&vp),
                ptr(&fp),
                hash.as_mut_ptr(),
                words.as_mut_ptr(),
                mods.as_mut_ptr(),
            )
        };
        if rc != 0 {
            run.stats.failed.fetch_add(1, Ordering::Relaxed);
            continue;
        }
        run.stats.translated.fetch_add(1, Ordering::Relaxed);
        let tr = t.elapsed();
        let mut built = 0;
        for &d in &run.variants[p as usize] {
            if run.stop.load(Ordering::Relaxed) {
                break;
            }
            wait_quiet(run);
            // SAFETY: a listed vdesc and a buffer of vdesc_bytes.
            let key = unsafe {
                (run.ops.variant)(
                    run.list.vdesc(d as usize).as_ptr(),
                    hash.as_ptr(),
                    words.as_ptr(),
                    vbuf.as_mut_ptr(),
                )
            };
            if key == 0 {
                continue;
            }
            {
                let mut t = run.table.lock().unwrap_or_else(|e| e.into_inner());
                match t.get(&key) {
                    None => {
                        t.insert(key, Slot::Building);
                    }
                    Some(Slot::Missed) => {
                        run.stats.late.fetch_add(1, Ordering::Relaxed);
                        if run.verbose {
                            log(
                                run,
                                format_args!(
                                    "pair {p}: variant {key:016x} was drawn before it was built"
                                ),
                            );
                        }
                        t.insert(key, Slot::Taken);
                        continue;
                    }
                    Some(_) => continue,
                }
            }
            // SAFETY: the vdesc Ops::variant wrote and this pair's modules.
            let pipe = unsafe { (run.ops.build)(vbuf.as_ptr(), mods.as_ptr()) };
            let mut t = run.table.lock().unwrap_or_else(|e| e.into_inner());
            if pipe != 0 {
                t.insert(key, Slot::Ready(pipe));
                built += 1;
                run.stats.built.fetch_add(1, Ordering::Relaxed);
            } else {
                t.remove(&key);
            }
        }
        // SAFETY: the modules translate made; no build uses them any more.
        unsafe { (run.ops.destroy_modules)(mods.as_ptr()) };
        if run.verbose {
            log(
                run,
                format_args!(
                    "pair {p}: translated in {:.1} ms, {built} variants built in {:.1} ms",
                    tr.as_secs_f64() * 1e3,
                    (t.elapsed() - tr).as_secs_f64() * 1e3
                ),
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A fragment program: `n` instructions, the second reading an inline constant, the last
    /// with END. Words halfword-swapped big-endian, as in guest memory.
    fn fp_prog(n: usize, seed: u8) -> Vec<u8> {
        let mut o = Vec::new();
        for i in 0..n {
            let mut w = [(u32::from(seed) << 8) | (i as u32 * 4), 1, 1, 1]; // sources: inputs
            if i == 1 {
                w[1] = 2; // a constant source
            }
            if i == n - 1 {
                w[0] |= 1;
            }
            for x in w {
                o.extend_from_slice(&x.rotate_left(16).to_be_bytes());
            }
            if i == 1 {
                o.extend_from_slice(&[0x3f, 0x80, 0, 0].repeat(4));
            }
        }
        o
    }

    fn vp_prog(n: usize, seed: u32) -> Vec<u8> {
        (0..n * 4)
            .flat_map(|i| (seed.wrapping_mul(7919) ^ i as u32).to_le_bytes())
            .collect()
    }

    /// A program list record: header, inputs, vp, fp, check.
    fn prog_rec(fixed: bool, vp: &[u8], fp: &[u8], vs: u64, fs: u64, extra: u32) -> Vec<u8> {
        let mut inputs = vec![0u8; 304];
        inputs[0..4].copy_from_slice(&2u32.to_le_bytes());
        inputs[4..8].copy_from_slice(&u32::from(fixed).to_le_bytes());
        inputs[8..12].copy_from_slice(&(vp.len() as u32).to_le_bytes());
        inputs[12..16].copy_from_slice(&(fp.len() as u32).to_le_bytes());
        inputs[16..20].copy_from_slice(&extra.to_le_bytes());
        let mut r = Vec::new();
        r.extend_from_slice(&1u64.to_le_bytes());
        r.extend_from_slice(&vs.to_le_bytes());
        r.extend_from_slice(&fs.to_le_bytes());
        r.extend_from_slice(&100u32.to_le_bytes());
        r.extend_from_slice(&200u32.to_le_bytes());
        r.extend_from_slice(&inputs);
        r.extend_from_slice(vp);
        r.extend_from_slice(fp);
        let mut c: u32 = 0x811c_9dc5;
        for &b in &r {
            c = (c ^ u32::from(b)).wrapping_mul(0x0100_0193);
        }
        r.extend_from_slice(&c.to_le_bytes());
        let mut o = (r.len() as u32).to_le_bytes().to_vec();
        o.extend_from_slice(&r);
        o
    }

    fn vdesc(vs: u64, fs: u64, topo: u32) -> Vec<u8> {
        let mut v = vec![0u8; 64];
        v[0..8].copy_from_slice(&vs.to_le_bytes());
        v[8..16].copy_from_slice(&fs.to_le_bytes());
        v[16..20].copy_from_slice(&100u32.to_le_bytes());
        v[20..24].copy_from_slice(&200u32.to_le_bytes());
        v[24..28].copy_from_slice(&topo.to_le_bytes());
        v
    }

    fn sample() -> (List, Vec<Vec<u8>>, Vec<Vec<u8>>) {
        let vps = [vp_prog(10, 1), vp_prog(40, 2)];
        let fps = [fp_prog(3, 1), fp_prog(5, 2)];
        let mut pl = PROGRAM_LIST_MAGIC.to_vec();
        pl.extend(prog_rec(false, &vps[0], &fps[0], 11, 21, 0));
        pl.extend(prog_rec(false, &vps[1], &fps[1], 12, 22, 0));
        // The same pair with another constant: the same text.
        let mut f2 = fps[0].clone();
        f2[32] ^= 0xFF;
        pl.extend(prog_rec(false, &vps[0], &f2, 11, 21, 0));
        pl.extend(prog_rec(true, &[], &[], 13, 23, 0));
        let mut pp = PIPELINE_LIST_MAGIC.to_vec();
        pp.extend_from_slice(&64u32.to_le_bytes());
        pp.extend_from_slice(&1u32.to_le_bytes());
        for v in [
            vdesc(11, 21, 3),
            vdesc(11, 21, 4),
            vdesc(12, 22, 3),
            vdesc(99, 98, 3),
            vdesc(13, 23, 3),
        ] {
            pp.extend(v);
        }
        let l = List::build(&[&pl], &[&pp]).expect("build");
        (l, vps.to_vec(), fps.to_vec())
    }

    #[test]
    fn builds_and_round_trips() {
        let (l, ..) = sample();
        assert_eq!(l.vps.len(), 2);
        assert_eq!(l.fps.len(), 2);
        assert_eq!(l.pairs.len(), 3, "the constant change is not another pair");
        assert_eq!(
            l.vdesc_count(),
            4,
            "the variant of unlisted programs is dropped"
        );
        assert_eq!(l.pairs[2].vp, NONE);
        assert_eq!(l.pair_variants(), vec![vec![0, 1], vec![2], vec![3]]);
        assert_eq!(List::parse(&l.write()).expect("parse"), l);
        let mut bad = l.write();
        bad.push(0);
        assert!(List::parse(&bad).is_err());
        // A pair whose inputs say more vertex program bytes than the program has.
        let mut big = l.clone();
        let vb = u32::from_le_bytes(big.pairs[0].inputs[IN_VP_BYTES..][..4].try_into().unwrap());
        big.pairs[0].inputs[IN_VP_BYTES..][..4].copy_from_slice(&(vb + 16).to_le_bytes());
        assert!(List::parse(&big.write()).is_err());
    }

    /// Guest memory with the vertex programs in a command buffer (32-word method runs) and the
    /// fragment programs at 16-byte boundaries, one with its constant patched.
    fn memory(vps: &[Vec<u8>], fps: &[Vec<u8>]) -> Vec<u8> {
        let mut m = vec![0xAAu8; 52];
        for vp in vps {
            let g = vp_guest_order(vp);
            m.extend_from_slice(&0x0004_1E9Cu32.to_be_bytes()); // TRANSFORM_PROGRAM_LOAD
            m.extend_from_slice(&0u32.to_be_bytes());
            for c in g.chunks(128) {
                let h = ((c.len() as u32 / 4) << 18) | 0x0B80;
                m.extend_from_slice(&h.to_be_bytes());
                m.extend_from_slice(c);
            }
        }
        while !m.len().is_multiple_of(16) {
            m.push(0);
        }
        for fp in fps {
            let mut f = fp.clone();
            f[40] ^= 0x55; // the constant the game patched
            m.extend_from_slice(&f);
            m.extend_from_slice(&[0u8; 48]);
        }
        m
    }

    #[test]
    fn scan_finds_programs_in_command_buffers_and_local_memory() {
        let (l, vps, fps) = sample();
        let ix = Index::new(&l);
        let m = memory(&vps, &fps);
        let mut found = Found::new(&l);
        assert_eq!(scan_block(&l, &ix, &mut found, &m, m.len()), 4);
        assert_eq!(found.vp[0].as_deref(), Some(&vps[0][..]));
        assert_eq!(
            found.vp[1].as_deref(),
            Some(&vps[1][..]),
            "a program over several method runs"
        );
        assert_eq!(found.fp[1].as_ref().map(Vec::len), Some(fps[1].len()));
        assert_eq!(ready_pairs(&l, &found), vec![0, 1, 2]);
        // A changed instruction is not the program.
        let mut m2 = memory(&vps, &fps);
        let at = m2.len() - fps[1].len() - 48;
        m2[at + 4] ^= 1;
        let mut f2 = Found::new(&l);
        scan_block(&l, &ix, &mut f2, &m2, m2.len());
        assert!(f2.fp[1].is_none());
        // Split into blocks, a program starting before the limit is still read to its end.
        let mut f3 = Found::new(&l);
        let cut = 52 + 8 + 20;
        scan_block(&l, &ix, &mut f3, &m[..], cut);
        assert!(f3.vp[0].is_some());
        scan_block(&l, &ix, &mut f3, &m[cut..], m.len() - cut);
        assert_eq!(f3.counts(), (2, 2));
    }

    #[test]
    fn scan_finds_a_vertex_program_uploaded_after_another() {
        let (l, vps, _) = sample();
        let ix = Index::new(&l);
        // One upload of both programs back to back: the second starts at instruction 10,
        // inside the upload's first 32-word run.
        let mut both = vp_guest_order(&vps[0]);
        both.extend(vp_guest_order(&vps[1]));
        let mut m = Vec::new();
        for c in both.chunks(128) {
            m.extend_from_slice(&(((c.len() as u32 / 4) << 18) | 0x0B80).to_be_bytes());
            m.extend_from_slice(c);
        }
        let mut found = Found::new(&l);
        scan_block(&l, &ix, &mut found, &m, m.len());
        assert_eq!(found.vp[1].as_deref(), Some(&vps[1][..]));
        assert_eq!(found.vp[0].as_deref(), Some(&vps[0][..]));
    }

    #[test]
    fn scan_finds_a_vertex_program_stored_whole() {
        let (l, vps, _) = sample();
        let ix = Index::new(&l);
        let mut m = vec![0x11u8; 48];
        m.extend(vp_guest_order(&vps[1]));
        m.extend_from_slice(&[0x22; 64]);
        let mut found = Found::new(&l);
        assert_eq!(scan_block(&l, &ix, &mut found, &m, m.len()), 1);
        assert_eq!(found.vp[1].as_deref(), Some(&vps[1][..]));
        assert_eq!(found.hits, vec![(b'v', 1, 48)]);
    }

    #[test]
    fn fp_walk_skips_constants() {
        let a = fp_prog(4, 3);
        let mut b = a.clone();
        b[40] ^= 0xFF;
        assert_eq!(fp_walk(&a).map(|x| x.0), Some(a.len()));
        assert_eq!(fp_walk(&a), fp_walk(&b));
        assert_eq!(fp_walk(&a[..a.len() - 16]), None);
    }

    // A fake renderer for the run: pipelines are numbers.
    static FAKE_BUILT: AtomicU32 = AtomicU32::new(0);
    unsafe extern "C" fn f_regions(_: *mut u32, _: u32) -> u32 {
        0
    }
    unsafe extern "C" fn f_translate(
        _: *const u8,
        _: *const u8,
        _: *const u8,
        h: *mut u64,
        w: *mut u32,
        m: *mut u64,
    ) -> i32 {
        unsafe {
            *h = 7;
            *h.add(1) = 8;
            *w = 1;
            *w.add(1) = 1;
            *m = 1;
            *m.add(1) = 2;
        }
        0
    }
    unsafe extern "C" fn f_variant(
        v: *const u8,
        _: *const u64,
        _: *const u32,
        out: *mut u8,
    ) -> u64 {
        unsafe { std::ptr::copy_nonoverlapping(v, out, 64) };
        1000 + u64::from(unsafe { *v.add(24) })
    }
    unsafe extern "C" fn f_build(v: *const u8, _: *const u64) -> u64 {
        FAKE_BUILT.fetch_add(1, Ordering::Relaxed);
        5000 + u64::from(unsafe { *v.add(24) })
    }
    unsafe extern "C" fn f_destroy(_: u64) {}
    unsafe extern "C" fn f_destroy_m(_: *const u64) {}
    unsafe extern "C" fn f_busy() -> i32 {
        0
    }

    #[test]
    fn workers_keep_pipelines_for_the_draws() {
        let (l, ..) = sample();
        let ops = OpsCopy {
            inputs_bytes: 304,
            vdesc_bytes: 64,
            guest_base: 0,
            regions: f_regions,
            translate: f_translate,
            variant: f_variant,
            build: f_build,
            destroy_pipeline: f_destroy,
            destroy_modules: f_destroy_m,
            busy: f_busy,
        };
        let list = Arc::new(l);
        let run = Arc::new(Run {
            ops,
            variants: list.pair_variants(),
            list,
            t0: Instant::now(),
            stop: AtomicBool::new(false),
            kick: AtomicBool::new(false),
            last_kick: AtomicU64::new(0),
            wake: (Mutex::new(()), Condvar::new()),
            jobs: (Mutex::new(VecDeque::new()), Condvar::new()),
            table: Mutex::new(HashMap::new()),
            stats: Stats::default(),
            verbose: false,
            active: AtomicU32::new(0),
            finished: AtomicU32::new(0),
            scanned: AtomicBool::new(false),
            last_wait: AtomicU64::new(0),
        });
        // A draw asks for topology 4 first: it builds that one itself.
        assert_eq!(take_in(&run, 1004), Take::None);
        run.jobs.0.lock().unwrap().push_back((0, vec![], vec![]));
        run.stop.store(false, Ordering::Release);
        let r = run.clone();
        let t = std::thread::spawn(move || worker(&r, 0));
        for _ in 0..200 {
            if run.stats.built.load(Ordering::Relaxed) + run.stats.late.load(Ordering::Relaxed) >= 2
            {
                break;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        run.halt();
        t.join().unwrap();
        assert_eq!(run.stats.built.load(Ordering::Relaxed), 1);
        assert_eq!(run.stats.late.load(Ordering::Relaxed), 1);
        assert_eq!(take_in(&run, 1003), Take::Ready(5003));
        assert_eq!(take_in(&run, 1003), Take::None, "taken once");
        assert_eq!(take_in(&run, 1004), Take::None);
    }
}

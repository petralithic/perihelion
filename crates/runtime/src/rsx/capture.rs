//! GPU frame capture (`RSX_CAPTURE=<dir>`): a run of frames recorded from a game so that
//! crates/gpu-replay can feed them through the same RSX walker, draw engine and Vulkan backend
//! with no game, as often as it likes.
//!
//! The walker turns guest memory into draws, so a capture is guest memory plus the walker's
//! own state, taken at each drain the walker runs while the capture records:
//!
//! - at the start (a present, on the walker thread): the draw engine drops everything it
//!   caches (`engine_reset`; the replay does the same before every pass, so both start from
//!   the same engine), then `base.bin` gets every guest range the RSX can read (local memory,
//!   the IO mappings, the label and control window, the context), the walker's state
//!   variables and the engine's register file;
//! - before each drain that has work: `events.bin` gets a drain record with what changed in
//!   those ranges and variables since the last one (64-byte granularity), and the live clock,
//!   which the walker's timeouts read;
//! - after each present: a present record, and the Vulkan backend reads the frame it showed
//!   back ([`rsx_frame_output`]), whose hash goes to `frames.txt`;
//! - after `RSX_CAPTURE_FRAMES` presents (default 150) it stops and writes `meta.txt` (the
//!   settings, the variables' names and sizes, the environment, the last `[gpu-time]` window
//!   before the start). A capture without `meta.txt` is incomplete.
//!
//! It starts at the first present `RSX_CAPTURE_AT_S` seconds (default 60) after the first
//! present. With `RSX_CAPTURE_AFTER_FILE=PATH` it starts at the first present once `PATH`
//! has been written since the capture was armed (a marker left by an earlier run doesn't
//! count) and `RSX_CAPTURE_AT_S`, default 0 then, has passed: a driver that times its input
//! on its own clock (a scripted turn, a fight) writes the file when the moment it wants
//! recorded begins, so the capture and the input share that clock. A capture is game data:
//! keep it out of every repository.
//!
//! Recording costs a comparison of every readable range per drain (about 300 MB; spread over
//! up to eight threads), so the game runs at a few frames a second while it records. That
//! changes how the game's frames are cut into drains, which is fine: the replay replays the
//! drains the capture saw.
//!
//! Guest memory is shared with the game's threads, which keep writing while this reads it, so
//! every read of it goes through the C library's `memcmp` and `memcpy` on raw pointers, never
//! a Rust reference.

use std::collections::HashMap;
use std::ffi::{CStr, c_char, c_int, c_void};
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Instant, SystemTime};

/// `rsx_cap_var` (ps3recomp libs/video/rsx_capture.h).
#[repr(C)]
pub struct CapVar {
    pub name: *const c_char,
    pub ptr: *mut c_void,
    pub bytes: u32,
}

/// `rsx_cap_ops` (rsx_capture.h): what the C side hands over.
#[repr(C)]
pub struct CapOps {
    pub version: u32,
    pub n_vars: u32,
    pub vars: *const CapVar,
    pub guest_base: Option<unsafe extern "C" fn() -> *mut u8>,
    pub regions: Option<unsafe extern "C" fn(pairs: *mut u32, max: u32) -> u32>,
    pub pending: Option<unsafe extern "C" fn() -> c_int>,
    pub now_ms: Option<unsafe extern "C" fn() -> u64>,
    pub replay_ms: *mut u64,
    pub engine_reset: Option<unsafe extern "C" fn(dispatch: *const c_void, bytes: u32)>,
    pub engine_dispatch: Option<unsafe extern "C" fn(bytes: *mut u32) -> *const c_void>,
    pub display_buffers_to_engine: Option<unsafe extern "C" fn()>,
    pub backend_sync: Option<unsafe extern "C" fn()>,
}

// As `rsx_capture.h` asserts.
const _: () = {
    use std::mem::offset_of;
    assert!(size_of::<CapVar>() == 24 && offset_of!(CapVar, bytes) == 16);
    assert!(size_of::<CapOps>() == 88 && offset_of!(CapOps, vars) == 8);
    assert!(offset_of!(CapOps, now_ms) == 40 && offset_of!(CapOps, engine_reset) == 56);
    assert!(offset_of!(CapOps, backend_sync) == 80);
};

/// `RSX_CAP_OPS_VERSION`.
pub const OPS_VERSION: u32 = 1;
/// The format of the files, in `meta.txt`. 3 added [`EV_FX_PARAMS`] (with its count of float4s,
/// so captures outlive a change to `fx_params::N`); a reader takes 1 as well.
pub const FORMAT: u32 = 3;
/// `base.bin` and `events.bin` start with this.
pub const MAGIC_BASE: &[u8; 8] = b"PHRSXB01";
pub const MAGIC_EVENTS: &[u8; 8] = b"PHRSXE01";
/// `base.bin` records.
pub const BASE_REGION: u8 = 1;
pub const BASE_MEM: u8 = 2;
pub const BASE_VAR: u8 = 3;
pub const BASE_DISPATCH: u8 = 4;
/// `events.bin` records.
pub const EV_DRAIN: u8 = 1;
pub const EV_PRESENT: u8 = 2;
/// Before each present: the frame's [`super::fx_params`] as the game left them (the sun, the
/// camera's turn, a cutscene: what its replacement passes read), `N` float4s, little-endian.
pub const EV_FX_PARAMS: u8 = 3;
/// The diff granularity in bytes.
pub const BLOCK: usize = 64;
const PAGE: usize = 4096;
const MAX_REGIONS: usize = 256;

unsafe extern "C" {
    fn memcmp(a: *const c_void, b: *const c_void, n: usize) -> c_int;
    fn memcpy(d: *mut c_void, s: *const c_void, n: usize) -> *mut c_void;
}

/// `n` bytes at `a` and `b` are equal. The bytes may be written by other threads meanwhile.
///
/// # Safety
///
/// Both point to `n` readable bytes.
#[inline]
pub unsafe fn same(a: *const u8, b: *const u8, n: usize) -> bool {
    // SAFETY: the caller's contract; memcmp only reads.
    unsafe { memcmp(a.cast(), b.cast(), n) == 0 }
}

/// Copy `n` bytes from `s` to `d`, which do not overlap. `s` may be written meanwhile.
///
/// # Safety
///
/// `s` has `n` readable bytes and `d` `n` writable ones.
#[inline]
pub unsafe fn copy(d: *mut u8, s: *const u8, n: usize) {
    // SAFETY: the caller's contract.
    unsafe { memcpy(d.cast(), s.cast(), n) };
}

/// A fast 64-bit hash of an image's rows (`w * 4` bytes each, `pitch` apart): four lanes of
/// multiply-xor over 8-byte words, folded. Not cryptographic; it only has to change when a
/// pixel does.
pub fn frame_hash(rgba: &[u8], w: u32, h: u32, pitch: u32) -> u64 {
    const K: [u64; 4] = [
        0x9E37_79B9_7F4A_7C15,
        0xC2B2_AE3D_27D4_EB4F,
        0x1656_67B1_9E37_79F9,
        0x85EB_CA77_C2B2_AE63,
    ];
    let mut s = [K[0] ^ u64::from(w), K[1] ^ u64::from(h), K[2], K[3]];
    let row = w as usize * 4;
    for y in 0..h as usize {
        let r = &rgba[y * pitch as usize..y * pitch as usize + row];
        let (blocks, rest) = r.as_chunks::<32>();
        for b in blocks {
            for (l, v) in s.iter_mut().zip(b.as_chunks::<8>().0) {
                *l = (*l ^ u64::from_le_bytes(*v))
                    .wrapping_mul(K[1])
                    .rotate_left(29);
            }
        }
        for (i, &b) in rest.iter().enumerate() {
            s[i & 3] = (s[i & 3] ^ u64::from(b)).wrapping_mul(K[3]).rotate_left(17);
        }
    }
    let mut h = 0u64;
    for (i, l) in s.iter().enumerate() {
        h = (h ^ l.wrapping_mul(K[i]))
            .rotate_left(23)
            .wrapping_mul(K[0]);
    }
    h ^ (h >> 29)
}

/// What a frame consumer sees: the presented image's rows.
pub struct FrameView<'a> {
    pub rgba: &'a [u8],
    pub w: u32,
    pub h: u32,
    pub pitch: u32,
}

type FrameSink = Box<dyn FnMut(&FrameView) + Send>;
static OUTPUT_WANTED: AtomicBool = AtomicBool::new(false);
static FRAME_SINK: Mutex<Option<FrameSink>> = Mutex::new(None);

/// Ask the Vulkan backend to read every presented frame back into `sink` (or stop: `None`).
pub fn set_frame_sink(sink: Option<FrameSink>) {
    let on = sink.is_some();
    if let Ok(mut s) = FRAME_SINK.lock() {
        *s = sink;
    }
    OUTPUT_WANTED.store(on, Ordering::Release);
}

/// `int rsx_frame_output_wanted(void)`.
#[unsafe(no_mangle)]
pub extern "C" fn rsx_frame_output_wanted() -> c_int {
    c_int::from(OUTPUT_WANTED.load(Ordering::Acquire))
}

/// `void rsx_frame_output(const uint8_t* rgba, uint32_t w, uint32_t h, uint32_t pitch)`:
/// the frame a present just showed, in R, G, B, A bytes.
///
/// # Safety
///
/// `rgba` is null or points to `h` rows of `pitch` bytes, each holding `w * 4`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_frame_output(rgba: *const u8, w: u32, h: u32, pitch: u32) {
    if rgba.is_null() || w == 0 || h == 0 || pitch < w * 4 {
        return;
    }
    let n = pitch as usize * (h as usize - 1) + w as usize * 4;
    // SAFETY: the caller's contract; the backend's readback buffer is not written while
    // the present that filled it runs.
    let px = unsafe { std::slice::from_raw_parts(rgba, n) };
    if let Ok(mut s) = FRAME_SINK.lock()
        && let Some(f) = s.as_mut()
    {
        f(&FrameView {
            rgba: px,
            w,
            h,
            pitch,
        });
    }
}

/// The C side's variables, checked: (name, pointer, bytes).
pub fn vars(ops: &CapOps) -> Vec<(String, *mut u8, usize)> {
    if ops.vars.is_null() {
        return Vec::new();
    }
    // SAFETY: rsx_capture.h: `vars` has `n_vars` entries, each naming a live static.
    let v = unsafe { std::slice::from_raw_parts(ops.vars, ops.n_vars as usize) };
    v.iter()
        .map(|c| {
            let name = if c.name.is_null() {
                String::new()
            } else {
                // SAFETY: a string literal.
                unsafe { CStr::from_ptr(c.name) }
                    .to_string_lossy()
                    .into_owned()
            };
            (name, c.ptr.cast::<u8>(), c.bytes as usize)
        })
        .collect()
}

/// Names older captures record that nothing keeps any more. Nothing read them on a replay: the
/// reports are in guest memory now, the others were only ever cleared.
const RETIRED: [&str; 4] = [
    "s_report_data",
    "s_control",
    "s_labels",
    "s_default_fifo_size",
];

/// Where each variable a capture recorded, `(name, bytes)`, is in this build (`here`, from
/// [`vars`]). One of [`RETIRED`] gets no bytes to write to.
///
/// # Errors
/// A variable this build lacks, or has at another size.
pub fn bind(
    recorded: &[(String, usize)],
    here: &[(String, *mut u8, usize)],
) -> Result<Vec<(*mut u8, usize)>, String> {
    recorded
        .iter()
        .map(|(name, bytes)| match here.iter().find(|(h, ..)| h == name) {
            Some(&(_, p, n)) if n == *bytes => Ok((p, n)),
            Some((_, _, n)) => Err(format!(
                "{name} is {n} bytes here and {bytes} in the capture: replay with the build that captured"
            )),
            None if RETIRED.contains(&name.as_str()) => {
                Ok((std::ptr::NonNull::dangling().as_ptr(), 0))
            }
            None => Err(format!("the capture's variable {name} is not in this build")),
        })
        .collect()
}

/// The guest ranges the RSX can read now, merged where they overlap.
pub fn regions(ops: &CapOps) -> Vec<(u32, u32)> {
    let Some(f) = ops.regions else {
        return Vec::new();
    };
    let mut p = [0u32; MAX_REGIONS * 2];
    // SAFETY: room for MAX_REGIONS pairs.
    let n = unsafe { f(p.as_mut_ptr(), MAX_REGIONS as u32) } as usize;
    let mut r: Vec<(u64, u64)> = p[..n.min(MAX_REGIONS) * 2]
        .as_chunks::<2>()
        .0
        .iter()
        .filter(|c| c[1] != 0)
        .map(|c| (u64::from(c[0]), u64::from(c[0]) + u64::from(c[1])))
        .collect();
    r.sort_unstable();
    let mut out: Vec<(u64, u64)> = Vec::new();
    for (a, b) in r {
        match out.last_mut() {
            Some(l) if a <= l.1 => l.1 = l.1.max(b),
            _ => out.push((a, b)),
        }
    }
    out.into_iter()
        .map(|(a, b)| (a as u32, (b.min(1 << 32) - a) as u32))
        .collect()
}

/// Changes between `cur` (shared memory, `n` bytes) and `shadow`, at [`BLOCK`] granularity:
/// copies them into `shadow` and returns them as (offset, length) runs. Pages that match
/// are skipped with one comparison each.
///
/// # Safety
///
/// `cur` points to `shadow.len()` readable bytes.
pub unsafe fn diff_into(cur: *const u8, shadow: &mut [u8], runs: &mut Vec<(usize, usize)>) {
    let n = shadow.len();
    let mut off = 0;
    while off < n {
        let len = PAGE.min(n - off);
        // SAFETY: in range of both.
        if !unsafe { same(cur.add(off), shadow.as_ptr().add(off), len) } {
            let mut b = off;
            while b < off + len {
                let bl = BLOCK.min(off + len - b);
                // SAFETY: in range of both.
                if !unsafe { same(cur.add(b), shadow.as_ptr().add(b), bl) } {
                    // SAFETY: as above; the shadow is ours.
                    unsafe { copy(shadow.as_mut_ptr().add(b), cur.add(b), bl) };
                    match runs.last_mut() {
                        Some(r) if r.0 + r.1 == b => r.1 += bl,
                        _ => runs.push((b, bl)),
                    }
                }
                b += bl;
            }
        }
        off += len;
    }
}

/// [`diff_into`] over `threads` threads, each taking a page-aligned slice.
///
/// # Safety
///
/// As [`diff_into`].
pub unsafe fn diff_parallel(
    cur: *const u8,
    shadow: &mut [u8],
    threads: usize,
) -> Vec<(usize, usize)> {
    let n = shadow.len();
    if threads <= 1 || n < (8 << 20) {
        let mut runs = Vec::new();
        // SAFETY: the caller's contract.
        unsafe { diff_into(cur, shadow, &mut runs) };
        return runs;
    }
    let per = n.div_ceil(threads).div_ceil(PAGE) * PAGE;
    let base = cur as usize;
    let parts: Vec<Vec<(usize, usize)>> = std::thread::scope(|s| {
        let hs: Vec<_> = shadow
            .chunks_mut(per)
            .enumerate()
            .map(|(i, part)| {
                s.spawn(move || {
                    let mut runs = Vec::new();
                    // SAFETY: the caller's contract, for this slice of it.
                    unsafe { diff_into((base + i * per) as *const u8, part, &mut runs) };
                    runs.iter_mut().for_each(|r| r.0 += i * per);
                    runs
                })
            })
            .collect();
        hs.into_iter()
            .map(|h| h.join().unwrap_or_default())
            .collect()
    });
    let mut out: Vec<(usize, usize)> = Vec::new();
    for r in parts.into_iter().flatten() {
        match out.last_mut() {
            Some(l) if l.0 + l.1 == r.0 => l.1 += r.1,
            _ => out.push(r),
        }
    }
    out
}

fn put_u8(w: &mut impl Write, v: u8) -> std::io::Result<()> {
    w.write_all(&[v])
}
fn put_u32(w: &mut impl Write, v: u32) -> std::io::Result<()> {
    w.write_all(&v.to_le_bytes())
}
fn put_u64(w: &mut impl Write, v: u64) -> std::io::Result<()> {
    w.write_all(&v.to_le_bytes())
}

/// The environment a replay needs to render the same way: the renderer's and the driver's
/// switches. The capture's own are left out.
pub fn renderer_env() -> Vec<(String, String)> {
    const PREFIXES: [&str; 8] = [
        "APH_",
        "RSX_",
        "PS3RECOMP_",
        "PS3_",
        "MVK_",
        "VK_",
        "GCM_",
        "SDL_",
    ];
    let mut v: Vec<(String, String)> = std::env::vars()
        .filter(|(k, _)| PREFIXES.iter().any(|p| k.starts_with(p)) && !k.starts_with("RSX_CAPTURE"))
        .filter(|(_, v)| !v.contains('\n'))
        .collect();
    v.sort();
    v
}

#[derive(PartialEq)]
enum Phase {
    Armed,
    Recording,
    Done,
}

struct Region {
    ea: u32,
    shadow: Vec<u8>,
}

/// Fits the shadows to the readable ranges `now` (merged, as [`regions`] gives them). A range
/// that changed shape (a mapping added beside one, resized, or unmapped and mapped again) gets
/// a shadow holding what the replay's guest already has there, taken from the old shadows it
/// overlaps, and zero only where no shadow was: a zero shadow would make the next diff skip
/// every block that is zero now but held something earlier. Shadows of ranges gone from `now`
/// are dropped.
fn rebase(shadows: &mut HashMap<(u32, u32), Region>, now: &[(u32, u32)]) {
    let mut out: HashMap<(u32, u32), Region> = HashMap::with_capacity(now.len());
    for &(ea, len) in now {
        if let Some(r) = shadows.remove(&(ea, len)) {
            out.insert((ea, len), r);
            continue;
        }
        let mut shadow = vec![0u8; len as usize];
        let (lo, hi) = (u64::from(ea), u64::from(ea) + u64::from(len));
        for old in shadows.values() {
            let (olo, ohi) = (
                u64::from(old.ea),
                u64::from(old.ea) + old.shadow.len() as u64,
            );
            let (a, b) = (lo.max(olo), hi.min(ohi));
            if a < b {
                shadow[(a - lo) as usize..(b - lo) as usize]
                    .copy_from_slice(&old.shadow[(a - olo) as usize..(b - olo) as usize]);
            }
        }
        out.insert((ea, len), Region { ea, shadow });
    }
    *shadows = out;
}

struct Capture {
    ops: &'static CapOps,
    dir: PathBuf,
    frames: u32,
    at_s: f64,
    /// `RSX_CAPTURE_AFTER_FILE`: start only once this exists, written since arming.
    after_file: Option<PathBuf>,
    /// The marker's modification time when the capture was armed (`None`: it wasn't there).
    armed_marker: Option<SystemTime>,
    first_present: Option<Instant>,
    phase: Phase,
    regions: HashMap<(u32, u32), Region>,
    vars: Vec<(String, *mut u8, usize)>,
    var_shadow: Vec<Vec<u8>>,
    events: Option<BufWriter<File>>,
    presents: u32,
    drains: u64,
    mem_bytes: u64,
    base_bytes: u64,
    started: Option<Instant>,
    diff_s: f64,
    live_gpu: String,
    threads: usize,
}

// SAFETY: the raw pointers name C statics; only the walker thread touches a Capture (the
// mutex below orders it with nothing else).
unsafe impl Send for Capture {}

static CAPTURE: Mutex<Option<Capture>> = Mutex::new(None);
static HASHES: Mutex<Vec<(u32, u32, u64)>> = Mutex::new(Vec::new());

fn guest(ops: &CapOps) -> *mut u8 {
    // SAFETY: rsx_capture.h.
    ops.guest_base
        .map_or(std::ptr::null_mut(), |f| unsafe { f() })
}

impl Capture {
    fn log(&self, s: &str) {
        let _ = writeln!(std::io::stderr(), "[rsx capture] {s}");
    }

    fn start(&mut self) -> std::io::Result<()> {
        let ops = self.ops;
        let t0 = Instant::now();
        self.live_gpu = super::ffi::with_gpu_time(|w| w.last().map(|s| s.line()))
            .flatten()
            .unwrap_or_default();
        if let Some(f) = ops.engine_reset {
            // SAFETY: rsx_capture.h; on the walker thread, between drains.
            unsafe { f(std::ptr::null(), 0) };
        }
        std::fs::create_dir_all(&self.dir)?;
        let g = guest(ops);
        let mut b = BufWriter::with_capacity(8 << 20, File::create(self.dir.join("base.bin"))?);
        b.write_all(MAGIC_BASE)?;
        for (ea, len) in regions(ops) {
            let mut sh = vec![0u8; len as usize];
            // SAFETY: the C side names ranges of the guest space, which is mapped whole.
            unsafe { copy(sh.as_mut_ptr(), g.add(ea as usize), len as usize) };
            put_u8(&mut b, BASE_REGION)?;
            put_u32(&mut b, ea)?;
            put_u32(&mut b, len)?;
            // The non-zero pages, in runs.
            let mut p = 0usize;
            while p < sh.len() {
                let e = (p + PAGE).min(sh.len());
                if sh[p..e].iter().all(|&x| x == 0) {
                    p = e;
                    continue;
                }
                let mut q = e;
                while q < sh.len() {
                    let qe = (q + PAGE).min(sh.len());
                    if sh[q..qe].iter().all(|&x| x == 0) {
                        break;
                    }
                    q = qe;
                }
                put_u8(&mut b, BASE_MEM)?;
                put_u32(&mut b, ea + p as u32)?;
                put_u32(&mut b, (q - p) as u32)?;
                b.write_all(&sh[p..q])?;
                self.base_bytes += (q - p) as u64;
                p = q;
            }
            self.regions.insert((ea, len), Region { ea, shadow: sh });
        }
        self.vars = vars(ops);
        self.var_shadow.clear();
        for (i, (_, p, n)) in self.vars.iter().enumerate() {
            let mut v = vec![0u8; *n];
            // SAFETY: a C static of `n` bytes.
            unsafe { copy(v.as_mut_ptr(), *p, *n) };
            put_u8(&mut b, BASE_VAR)?;
            put_u32(&mut b, i as u32)?;
            put_u32(&mut b, *n as u32)?;
            b.write_all(&v)?;
            self.var_shadow.push(v);
        }
        if let Some(f) = ops.engine_dispatch {
            let mut n = 0u32;
            // SAFETY: rsx_capture.h.
            let p = unsafe { f(&mut n) };
            if !p.is_null() && n != 0 {
                // SAFETY: `n` bytes of the engine's dispatcher; the walker thread owns it.
                let d = unsafe { std::slice::from_raw_parts(p.cast::<u8>(), n as usize) };
                put_u8(&mut b, BASE_DISPATCH)?;
                put_u32(&mut b, n)?;
                b.write_all(d)?;
            }
        }
        b.flush()?;
        let mut e = BufWriter::with_capacity(8 << 20, File::create(self.dir.join("events.bin"))?);
        e.write_all(MAGIC_EVENTS)?;
        self.events = Some(e);
        if let Ok(mut h) = HASHES.lock() {
            h.clear();
        }
        let want = self.frames as usize;
        set_frame_sink(Some(Box::new(move |f: &FrameView| {
            if let Ok(mut h) = HASHES.lock() {
                h.push((f.w, f.h, frame_hash(f.rgba, f.w, f.h, f.pitch)));
                if h.len() >= want {
                    OUTPUT_WANTED.store(false, Ordering::Release);
                }
            }
        })));
        self.phase = Phase::Recording;
        self.started = Some(Instant::now());
        self.log(&format!(
            "recording {} frames into {} (base {:.0} MB of {} ranges in {:.2} s)",
            self.frames,
            self.dir.display(),
            self.base_bytes as f64 / 1e6,
            self.regions.len(),
            t0.elapsed().as_secs_f64()
        ));
        Ok(())
    }

    fn drain(&mut self) -> std::io::Result<()> {
        let ops = self.ops;
        // SAFETY: rsx_capture.h.
        if ops.pending.is_some_and(|f| unsafe { f() } == 0) {
            return Ok(());
        }
        let t0 = Instant::now();
        let g = guest(ops);
        let mut mem: Vec<(u32, &[u8])> = Vec::new();
        let now = regions(ops);
        rebase(&mut self.regions, &now);
        let threads = self.threads;
        type Runs = ((u32, u32), Vec<(usize, usize)>);
        let mut runs_all: Vec<Runs> = Vec::new();
        for &(ea, len) in &now {
            if let Some(r) = self.regions.get_mut(&(ea, len)) {
                // SAFETY: the guest space is mapped whole; the shadow is the range's size.
                let runs = unsafe { diff_parallel(g.add(r.ea as usize), &mut r.shadow, threads) };
                if !runs.is_empty() {
                    runs_all.push(((ea, len), runs));
                }
            }
        }
        for (k, runs) in &runs_all {
            let r = &self.regions[k];
            for &(o, n) in runs {
                mem.push((r.ea + o as u32, &r.shadow[o..o + n]));
            }
        }
        let mut var_runs: Vec<(u16, usize, usize)> = Vec::new();
        for (i, (_, p, _)) in self.vars.iter().enumerate() {
            let sh = &mut self.var_shadow[i];
            let mut runs = Vec::new();
            // SAFETY: a C static of the shadow's size.
            unsafe { diff_into(*p, sh, &mut runs) };
            var_runs.extend(runs.into_iter().map(|(o, n)| (i as u16, o, n)));
        }
        // SAFETY: rsx_capture.h.
        let ms = ops.now_ms.map_or(0, |f| unsafe { f() });
        let Some(e) = self.events.as_mut() else {
            return Ok(());
        };
        put_u8(e, EV_DRAIN)?;
        put_u64(e, ms)?;
        put_u32(e, mem.len() as u32)?;
        put_u32(e, var_runs.len() as u32)?;
        for (ea, d) in &mem {
            put_u32(e, *ea)?;
            put_u32(e, d.len() as u32)?;
            e.write_all(d)?;
            self.mem_bytes += d.len() as u64;
        }
        for &(i, o, n) in &var_runs {
            e.write_all(&i.to_le_bytes())?;
            put_u32(e, o as u32)?;
            put_u32(e, n as u32)?;
            e.write_all(&self.var_shadow[i as usize][o..o + n])?;
        }
        self.drains += 1;
        self.diff_s += t0.elapsed().as_secs_f64();
        Ok(())
    }

    fn display_id(&self) -> u32 {
        self.vars
            .iter()
            .find(|(n, _, b)| n == "s_current_display_buffer_id" && *b == 4)
            .map_or(0, |(_, p, _)| {
                let mut v = [0u8; 4];
                // SAFETY: a 4-byte C static.
                unsafe { copy(v.as_mut_ptr(), *p, 4) };
                u32::from_ne_bytes(v)
            })
    }

    fn present(&mut self) -> std::io::Result<()> {
        let now = Instant::now();
        let first = *self.first_present.get_or_insert(now);
        match self.phase {
            Phase::Armed
                if ready(
                    now.duration_since(first).as_secs_f64(),
                    self.at_s,
                    self.after_file
                        .as_deref()
                        .map(|f| marker_fresh(f, self.armed_marker)),
                ) =>
            {
                self.start()
            }
            Phase::Recording => {
                let id = self.display_id();
                if let Some(e) = self.events.as_mut() {
                    put_u8(e, EV_FX_PARAMS)?;
                    let p = super::fx_params::get();
                    #[allow(clippy::cast_possible_truncation)]
                    put_u32(e, p.len() as u32)?;
                    for v in p.iter().flatten() {
                        e.write_all(&v.to_le_bytes())?;
                    }
                    put_u8(e, EV_PRESENT)?;
                    put_u32(e, id)?;
                }
                self.presents += 1;
                if self.presents >= self.frames {
                    self.finish()?;
                }
                Ok(())
            }
            _ => Ok(()),
        }
    }

    fn finish(&mut self) -> std::io::Result<()> {
        if let Some(f) = self.ops.backend_sync {
            // SAFETY: rsx_capture.h; the walker thread.
            unsafe { f() };
        }
        set_frame_sink(None);
        if let Some(mut e) = self.events.take() {
            e.flush()?;
        }
        let hashes = HASHES.lock().map(|h| h.clone()).unwrap_or_default();
        std::fs::write(
            self.dir.join("frames.txt"),
            super::capfile::frames_text(&hashes),
        )?;
        let secs = self.started.map_or(0.0, |t| t.elapsed().as_secs_f64());
        let mut m = format!(
            "format={FORMAT}\nframes={}\nhashes={}\ndrains={}\nbase_bytes={}\nevent_mem_bytes={}\n\
             capture_secs={secs:.2}\ndiff_secs={:.2}\nlive_gpu={}\n",
            self.presents,
            hashes.len(),
            self.drains,
            self.base_bytes,
            self.mem_bytes,
            self.diff_s,
            self.live_gpu
        );
        for (n, _, b) in &self.vars {
            m += &format!("var={n}:{b}\n");
        }
        for (k, v) in renderer_env() {
            m += &format!("env.{k}={v}\n");
        }
        std::fs::write(self.dir.join("meta.txt"), m)?;
        self.phase = Phase::Done;
        self.regions.clear();
        self.var_shadow.clear();
        self.log(&format!(
            "done: {} frames, {} drains, {:.0} MB of changes in {secs:.1} s ({:.1} s comparing); {} frame hashes",
            self.presents,
            self.drains,
            self.mem_bytes as f64 / 1e6,
            self.diff_s,
            hashes.len()
        ));
        Ok(())
    }
}

/// Whether an armed capture starts at this present: `at_s` seconds after the first present
/// have passed and, with `RSX_CAPTURE_AFTER_FILE`, the file exists.
/// The marker's modification time, or `None` when it isn't there.
fn marker_mtime(f: &Path) -> Option<SystemTime> {
    std::fs::metadata(f).and_then(|m| m.modified()).ok()
}

/// Whether the marker `f` exists and was written since arming: its modification time differs
/// from `armed`, the one recorded then (`None` if it was absent). One left over from an earlier
/// run would otherwise start the capture at the first present. Comparing against the clock
/// instead fails on filesystems with coarse timestamps, where a marker written just after
/// arming can carry a time before it.
fn marker_fresh(f: &Path, armed: Option<SystemTime>) -> bool {
    marker_mtime(f).is_some_and(|t| Some(t) != armed)
}

fn ready(elapsed_s: f64, at_s: f64, file_exists: Option<bool>) -> bool {
    elapsed_s >= at_s && file_exists.unwrap_or(true)
}

fn with_capture(f: impl FnOnce(&mut Capture) -> std::io::Result<()>) {
    let Ok(mut g) = CAPTURE.lock() else { return };
    let Some(c) = g.as_mut() else { return };
    if c.phase == Phase::Done {
        return;
    }
    if let Err(e) = f(c) {
        c.log(&format!("stopped: {e}"));
        set_frame_sink(None);
        c.events = None;
        c.phase = Phase::Done;
    }
}

/// `int rsx_capture_enabled(const rsx_cap_ops* ops)`: 1 when `RSX_CAPTURE` names a folder
/// (and the C side's ops match this crate), keeping `ops` for the capture.
///
/// # Safety
///
/// `ops` is null or points to a `rsx_cap_ops` that lives for the rest of the process.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_capture_enabled(ops: *const CapOps) -> c_int {
    let Some(dir) = std::env::var_os("RSX_CAPTURE").filter(|d| !d.is_empty()) else {
        return 0;
    };
    // SAFETY: the caller's contract.
    let Some(ops) = (unsafe { ops.as_ref() }) else {
        return 0;
    };
    if ops.version != OPS_VERSION {
        let _ = writeln!(
            std::io::stderr(),
            "[rsx capture] the C side's ops are version {}, this needs {OPS_VERSION}: off",
            ops.version
        );
        return 0;
    }
    let num = |k: &str, d: f64| {
        std::env::var(k)
            .ok()
            .and_then(|v| v.trim().parse::<f64>().ok())
            .unwrap_or(d)
    };
    let after_file = std::env::var_os("RSX_CAPTURE_AFTER_FILE")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from);
    let c = Capture {
        ops,
        dir: Path::new(&dir).to_path_buf(),
        frames: num("RSX_CAPTURE_FRAMES", 150.0).clamp(1.0, 100_000.0) as u32,
        at_s: num(
            "RSX_CAPTURE_AT_S",
            if after_file.is_some() { 0.0 } else { 60.0 },
        )
        .max(0.0),
        armed_marker: after_file.as_deref().and_then(marker_mtime),
        after_file,
        first_present: None,
        phase: Phase::Armed,
        regions: HashMap::new(),
        vars: Vec::new(),
        var_shadow: Vec::new(),
        events: None,
        presents: 0,
        drains: 0,
        mem_bytes: 0,
        base_bytes: 0,
        started: None,
        diff_s: 0.0,
        live_gpu: String::new(),
        threads: std::thread::available_parallelism().map_or(4, |n| n.get().min(8)),
    };
    c.log(&format!(
        "armed: {} frames into {} from {:.0} s after the first present{}",
        c.frames,
        c.dir.display(),
        c.at_s,
        c.after_file
            .as_ref()
            .map_or(String::new(), |f| format!(" once {} exists", f.display()))
    ));
    if let Some(f) = c.after_file.as_deref().filter(|f| f.exists()) {
        c.log(&format!(
            "{} already exists (from an earlier run?): waiting for it to be written again",
            f.display()
        ));
    }
    if let Ok(mut g) = CAPTURE.lock() {
        *g = Some(c);
    }
    1
}

/// `void rsx_capture_drain(void)`: the walker is about to drain (under its FIFO lock).
#[unsafe(no_mangle)]
pub extern "C" fn rsx_capture_drain() {
    with_capture(|c| {
        if c.phase == Phase::Recording {
            c.drain()
        } else {
            Ok(())
        }
    });
}

/// `void rsx_capture_present(void)`: a present just finished, on the walker thread.
#[unsafe(no_mangle)]
pub extern "C" fn rsx_capture_present() {
    with_capture(Capture::present);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_older_capture_finds_its_variables_or_none_to_write() {
        let mut word = 0u32;
        let p = (&raw mut word).cast::<u8>();
        let here = [("s_flip_mode".to_owned(), p, 4)];
        let ask = |n: &str, bytes| bind(&[(n.to_owned(), bytes)], &here);
        assert_eq!(ask("s_flip_mode", 4), Ok(vec![(p, 4)]));
        assert_eq!(ask("s_report_data", 1 << 20).unwrap()[0].1, 0);
        assert!(ask("s_flip_mode", 8).is_err());
        assert!(ask("s_unheard_of", 4).is_err());
    }

    #[test]
    fn a_marker_file_holds_the_start_until_it_exists() {
        // Time alone.
        assert!(!ready(59.0, 60.0, None));
        assert!(ready(60.0, 60.0, None));
        // With a marker: not before it exists, whatever the time.
        assert!(!ready(500.0, 0.0, Some(false)));
        assert!(ready(0.5, 0.0, Some(true)));
        // Both, when both are given.
        assert!(!ready(5.0, 10.0, Some(true)));
    }

    #[test]
    fn a_marker_left_from_before_arming_does_not_count() {
        let f = std::env::temp_dir().join(format!("rsx-capture-marker-{}", std::process::id()));
        std::fs::write(&f, b"").unwrap();
        // There at arming and untouched since: stale.
        let armed = marker_mtime(&f);
        assert!(armed.is_some());
        assert!(!marker_fresh(&f, armed));
        // Written again since arming, even with a time older than the clock at arming (a
        // coarse filesystem timestamp): fresh.
        let old = SystemTime::now() - std::time::Duration::from_secs(3600);
        std::fs::File::options()
            .write(true)
            .open(&f)
            .unwrap()
            .set_modified(old)
            .unwrap();
        assert!(marker_fresh(&f, armed));
        // Absent at arming, written since: fresh. Absent now: not.
        assert!(marker_fresh(&f, None));
        std::fs::remove_file(&f).unwrap();
        assert!(!marker_fresh(&f, None));
    }

    #[test]
    fn diff_finds_changed_blocks_and_updates_the_shadow() {
        let mut cur = vec![0u8; 3 * PAGE + 100];
        let mut sh = cur.clone();
        cur[5] = 1;
        cur[70] = 2; // the next block: one run with the first
        cur[PAGE * 2 + 10] = 3;
        cur[3 * PAGE + 99] = 4; // the short tail
        let mut runs = Vec::new();
        unsafe { diff_into(cur.as_ptr(), &mut sh, &mut runs) };
        assert_eq!(runs, vec![(0, 128), (2 * PAGE, 64), (3 * PAGE + 64, 36)]);
        assert_eq!(sh, cur);
        runs.clear();
        unsafe { diff_into(cur.as_ptr(), &mut sh, &mut runs) };
        assert!(runs.is_empty());
    }

    #[test]
    fn parallel_diff_matches_the_serial_one() {
        let n = 9 << 20;
        let mut cur = vec![0u8; n];
        for i in (0..n).step_by(777_777) {
            cur[i] = 9;
        }
        cur[n - 1] = 1;
        // A run across the threads' boundary.
        let mid = n.div_ceil(4).div_ceil(PAGE) * PAGE;
        cur[mid - 1] = 5;
        cur[mid] = 5;
        let mut a = vec![0u8; n];
        let mut b = vec![0u8; n];
        let mut serial = Vec::new();
        unsafe { diff_into(cur.as_ptr(), &mut a, &mut serial) };
        let par = unsafe { diff_parallel(cur.as_ptr(), &mut b, 4) };
        assert_eq!(serial, par);
        assert_eq!(a, b);
    }

    #[test]
    fn a_range_that_grows_keeps_what_the_replay_holds_and_records_a_later_zero() {
        // Mapping A had vertex data, then B was mapped right after it (one merged range).
        let a = (0x2000_0000u32, 0x1000u32);
        let mut shadows = HashMap::new();
        shadows.insert(
            a,
            Region {
                ea: a.0,
                shadow: vec![7u8; a.1 as usize],
            },
        );
        let grown = (a.0, 0x2000u32);
        rebase(&mut shadows, &[grown]);
        assert_eq!(shadows.len(), 1, "the old range's shadow is dropped");
        let r = &shadows[&grown];
        assert!(r.shadow[..0x1000].iter().all(|&b| b == 7));
        assert!(r.shadow[0x1000..].iter().all(|&b| b == 0));
        // The game then clears part of A: the diff must record those zeros.
        let mut live = vec![7u8; 0x2000];
        live[..BLOCK].fill(0);
        live[0x1000..].fill(0);
        let mut runs = Vec::new();
        let mut shadow = shadows.remove(&grown).expect("grown").shadow;
        unsafe { diff_into(live.as_ptr(), &mut shadow, &mut runs) };
        assert_eq!(runs, vec![(0, BLOCK)]);
    }

    #[test]
    fn hash_sees_one_pixel_and_ignores_the_pitch_padding() {
        let (w, h, pitch) = (17u32, 9u32, 80u32);
        let mut a = vec![0u8; (pitch * h) as usize];
        for (i, x) in a.iter_mut().enumerate() {
            *x = (i * 31 % 251) as u8;
        }
        let base = frame_hash(&a, w, h, pitch);
        let mut b = a.clone();
        b[(pitch * 4 + 69) as usize] ^= 0xFF; // padding past w * 4 = 68
        assert_eq!(frame_hash(&b, w, h, pitch), base);
        b[(pitch * 4 + 3) as usize] ^= 1;
        assert_ne!(frame_hash(&b, w, h, pitch), base);
        assert_ne!(frame_hash(&a, w, h - 1, pitch), base);
    }
}

//! The draw engine's backend on its own thread (on by default; `RSX_BACKEND_THREAD=0` off).
//! Ported from ps3recomp's `libs/video/rsx_be_proxy.c` (MIT).
//!
//! The render thread walks the FIFO, decodes state, converts geometry and resolves textures
//! for every draw, then records it into the host API. In a draw-heavy scene (about 6600 draws
//! a frame) that thread is the frame rate, and the host-API half (command recording, the
//! driver, descriptor and constant copies) is about a fifth of it.
//!
//! [`rsx_be_proxy_wrap`] returns an `rsx_draw_backend` over the real one. Every call is
//! appended to a single-producer, single-consumer command ring ([`ring`]), its pointed-to
//! data copied in, and a worker thread ([`worker`]) replays them in order into the real
//! backend. Calls that return a handle get a virtual handle at once ([`handles`]); the worker
//! records which real handle each became. Views and snapshots, which the real backend reuses
//! per (target, size), are cached by key so the same virtual handle keeps naming them. Bind
//! calls that repeat what the worker already holds are not queued ([`shadow`]).
//!
//! Readbacks, whose result the engine reads, run on the render thread itself after a sync
//! (the ring drained and the worker asleep, so nothing else is in the backend). Pipeline
//! creates are queued like other creates, with a copy of the engine's program record, which is set on
//! the worker around the real call ([`prog_tls`]).
//!
//! Presents are throttled to two queued frames, and paced on the worker ([`pace`]).

pub mod backend;
mod blocks;
mod fallback;
mod handles;
pub(in crate::rsx) use handles::Fx;
mod pace;
pub(crate) mod prog_tls;
pub mod ring;
mod shadow;
mod worker;

use crate::rsx::draw::geometry::ahead::wanted as geometry_thread_wanted;
use backend::{Backend, Enum, MAX_COLOR_TARGETS, SamplerDesc};
use handles::{KeyCache, Kind, Table, VirtualHandles};
use pace::PaceCfg;
use ring::{Consumer, Producer, Shared};
use shadow::{ShadowState, Targets, Unit};
use std::cell::UnsafeCell;
use std::ffi::{CStr, c_char, c_int, c_void};
use std::mem::MaybeUninit;
use std::sync::atomic::{AtomicI32, Ordering::*};
use std::sync::{Mutex, OnceLock, PoisonError};
use std::thread::JoinHandle;
use std::time::Instant;
use worker::{Env, Replayer, WorkerStats, op, rec};

/// Frame pacing from Settings > Graphics > Frame pacing (`rsx_host_ui.c`): -1 not set there
/// (`APH_PRESENT_PACE` decides, and unset the platform default), else 0 or 1. Read by the
/// worker at every present. C declares it `volatile int`; an `AtomicI32` has its layout.
#[unsafe(no_mangle)]
#[allow(non_upper_case_globals)]
pub static g_aph_present_pace: AtomicI32 = AtomicI32::new(-1);

/// Where the geometry thread's handles begin.
const GEOM_HANDLES: u32 = handles::MAX_V / 2;

/// Presents queued behind the worker at most.
const MAX_QUEUED_PRESENTS: i32 = 2;

/// Settings read once.
struct Config {
    /// `RSX_BACKEND_THREAD_STATS=1`: where each side waits, every 240 presents.
    stats: bool,
    /// `APH_PRESENT_PACE` (else the platform default).
    pace: bool,
    /// `APH_PACE_STATS`.
    pace_stats: bool,
    /// `APH_PACE_SLIP` (on unless `0`).
    slip: bool,
}

fn env(name: &str) -> Option<String> {
    std::env::var(name).ok()
}

impl Config {
    fn read() -> Self {
        let pace = env("APH_PRESENT_PACE").filter(|e| !e.is_empty());
        Self {
            stats: env("RSX_BACKEND_THREAD_STATS")
                .is_some_and(|e| !e.is_empty() && !e.starts_with('0')),
            pace: pace.map_or_else(crate::host_defaults::present_pace, |e| !e.starts_with('0')),
            pace_stats: env("APH_PACE_STATS").is_some(),
            slip: !env("APH_PACE_SLIP").is_some_and(|e| e.starts_with('0')),
        }
    }
}

/// `RSX_BACKEND_RING_MB`: 8 to 64, a power of two; otherwise 16. Every byte is touched once a
/// lap, so all of it stays resident. 16 MB since 2026-12-10: in a 2x replay (7.2 MB a present
/// through the ring) the producer waits on the ring about once in eight presents and as much
/// less on the throttle, the walker and wall time unchanged over eight A/B runs, for 20 MB
/// less peak footprint than 32 MB. 8 MB saved 11 MB more but cost the walker 0.7%.
fn ring_bytes(e: Option<&str>) -> u32 {
    match e.and_then(|e| e.trim().parse::<u32>().ok()) {
        Some(mb @ 8..=64) if mb.is_power_of_two() => mb << 20,
        _ => 16 << 20,
    }
}

/// The render thread's state.
struct Front {
    tx: Producer<'static>,
    handles: VirtualHandles,
    keys: KeyCache,
    shadow: ShadowState,
    /// Syncs, throttle waits, and their microseconds; presents and when the last line went.
    syncs: (u64, u64),
    throttles: (u64, u64),
    presents: u32,
    last_line: Option<Instant>,
    /// Each geometry handle's latest upload number ([`Table::done`]); never 0 once uploaded.
    geom_seq: Box<[u16]>,
}

/// The geometry thread's half: what [`Front`] is to the render thread, for the geometry calls alone.
struct Geom {
    front: UnsafeCell<GeomFront>,
    table: Backend,
}

struct GeomFront {
    tx: Producer<'static>,
    handles: VirtualHandles,
    /// As [`Front::geom_seq`].
    seq: Box<[u16]>,
}

/// What a geometry call works on, on either thread.
struct Lane {
    p: &'static Proxy,
    tx: &'static mut Producer<'static>,
    handles: &'static mut VirtualHandles,
    seq: &'static mut [u16],
}

/// The consumers of the render thread's ring and of the geometry thread's.
type Rings = (Consumer<'static>, Option<Consumer<'static>>);

struct Proxy {
    real: Backend,
    /// Where the C table `real` was copied from: a second wrap of it gets the same proxy.
    real_at: usize,
    table: Backend,
    shared: &'static Shared,
    handles: Table,
    stats: WorkerStats,
    cfg: Config,
    clock: Instant,
    /// Touched only on the render thread, which makes every call of the table but
    /// `texture_failed` (atomics) and `depth_reads_whole` (fixed).
    front: UnsafeCell<Front>,
    /// None without a geometry thread. Its `front` is touched only on that thread.
    geom: Option<Geom>,
    /// The consumers while no worker runs, and the worker while one does.
    rx: Mutex<Option<Rings>>,
    worker: Mutex<Option<JoinHandle<Rings>>>,
}

// SAFETY: each `front` is used only on its own thread (see the fields); the rest is atomics,
// mutexes, immutable after construction, or the C backend table, which the worker and the
// render thread never call at once (the render thread calls it only after a sync).
unsafe impl Sync for Proxy {}
// SAFETY: as above.
unsafe impl Send for Proxy {}

static PROXY: OnceLock<Proxy> = OnceLock::new();

impl Proxy {
    fn now_us(&self) -> u64 {
        self.clock.elapsed().as_micros() as u64
    }

    /// # Safety
    ///
    /// On the render thread, and not while another `front` borrow lives.
    #[allow(clippy::mut_from_ref)]
    unsafe fn front(&self) -> &mut Front {
        // SAFETY: the caller's.
        unsafe { &mut *self.front.get() }
    }

    fn pace_cfg(&self) -> PaceCfg {
        let live = g_aph_present_pace.load(Relaxed);
        PaceCfg {
            pace: if live >= 0 { live != 0 } else { self.cfg.pace },
            stats: self.cfg.pace_stats,
            slip: self.cfg.slip,
        }
    }

    fn running(&self) -> bool {
        self.worker
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .is_some()
    }

    #[cold]
    fn spawn(&'static self) {
        let mut w = self.worker.lock().unwrap_or_else(PoisonError::into_inner);
        if w.is_some() {
            return;
        }
        let Some(mut rx) = self
            .rx
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take()
        else {
            return;
        };
        self.shared.quit(false);
        let spawned = std::thread::Builder::new()
            .name("rsx backend".into())
            .stack_size(1 << 20)
            .spawn(move || {
                started("rsx backend worker", c"rsx backend");
                let now = || self.now_us();
                let pace = || self.pace_cfg();
                let env = Env {
                    be: &self.real,
                    table: &self.handles,
                    stats: &self.stats,
                    timed: self.cfg.stats,
                    now_us: &now,
                    pace_cfg: &pace,
                    spin: spin_count(),
                };
                Replayer::new().run(&mut rx.0, rx.1.as_mut(), &env);
                rx
            });
        eprintln!(
            "[be-proxy] backend thread {}",
            if spawned.is_ok() { "running" } else { "FAILED" }
        );
        *w = spawned.ok();
    }

    /// Everything queued replayed and the worker asleep.
    fn sync(&self, f: &mut Front) {
        let t0 = self.cfg.stats.then(Instant::now);
        f.tx.sync();
        if let Some(t0) = t0 {
            f.syncs.0 += 1;
            f.syncs.1 += t0.elapsed().as_micros() as u64;
        }
    }
}

/// Pause iterations before the idle worker sleeps, where it doesn't nap instead: 3.6 us or 24 us of them,
/// briefer under 16 CPU threads, where the spin was 40% of the worker's time on a CPU the others need.
pub fn spin_count() -> u32 {
    unsafe extern "C" {
        fn aph_few_cpus() -> c_int;
        fn aph_spin_count(legacy: u32, ns: u32) -> u32;
    }
    // SAFETY: plain C functions with no preconditions.
    unsafe {
        if aph_few_cpus() != 0 {
            aph_spin_count(300, 3600)
        } else {
            aph_spin_count(2000, 24_000)
        }
    }
}

/// The calling thread names itself (and on Apple platforms takes its scheduling class) and says which
/// host thread it is.
#[cold]
pub fn started(what: &str, name: &CStr) {
    #[cfg(windows)]
    let tid = {
        unsafe extern "system" {
            fn GetCurrentThreadId() -> u32;
        }
        // SAFETY: no preconditions.
        u64::from(unsafe { GetCurrentThreadId() })
    };
    #[cfg(target_vendor = "apple")]
    let tid = {
        let mut t = 0u64;
        // SAFETY: the calling thread's id into a local.
        unsafe { libc::pthread_threadid_np(0, &raw mut t) };
        t
    };
    #[cfg(any(target_os = "linux", target_os = "android"))]
    // SAFETY: no preconditions.
    let tid = unsafe { libc::gettid() } as u64;
    #[cfg(not(any(
        windows,
        target_vendor = "apple",
        target_os = "linux",
        target_os = "android"
    )))]
    let tid = 0u64;
    eprintln!("[hosttid] {tid} {what}");
    crate::thread::thread_started(name);
}

/// The proxy and its render-thread state, for a thunk.
#[inline]
fn px() -> (&'static Proxy, &'static mut Front) {
    // SAFETY: the thunks are installed only once PROXY is set.
    let p = unsafe { PROXY.get().unwrap_unchecked() };
    // SAFETY: the thunks run on the render thread, one at a time, and none holds the borrow
    // past its return.
    (p, unsafe { p.front() })
}

/// The render thread's lane, or with `G` the geometry thread's.
#[inline]
fn lane<const G: bool>() -> Lane {
    if !G {
        let (p, f) = px();
        return Lane {
            p,
            tx: &mut f.tx,
            handles: &mut f.handles,
            seq: &mut f.geom_seq,
        };
    }
    let p = PROXY.get().expect("its table is in it");
    let geom = p.geom.as_ref().expect("its table is in it");
    // SAFETY: only the geometry thread calls through the table, one call at a time, and none holds
    // the borrow past its return.
    let f = unsafe { &mut *geom.front.get() };
    Lane {
        p,
        tx: &mut f.tx,
        handles: &mut f.handles,
        seq: &mut f.seq,
    }
}

fn bytes<'a, T>(p: *const T, n: usize) -> &'a [u8] {
    if p.is_null() || n == 0 {
        &[]
    } else {
        // SAFETY: the engine passes `n` readable bytes at `p` for the call.
        unsafe { std::slice::from_raw_parts(p.cast(), n) }
    }
}

// ---- the proxy's rsx_draw_backend ----------------------------------------------------------

unsafe extern "C" fn p_init(_: *mut c_void, w: u32, h: u32) -> c_int {
    let p = PROXY.get().expect("installed with the proxy");
    let rc = match p.real.init {
        // SAFETY: the real backend's init.
        Some(f) => unsafe { f(p.real.user, w, h) },
        None => 0,
    };
    if rc == 0 {
        p.spawn();
    }
    rc
}

unsafe extern "C" fn p_shutdown(_: *mut c_void) {
    let (p, f) = px();
    if p.running() {
        p.sync(f);
        f.tx.quit_and_wake();
        let h = p
            .worker
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take();
        if let Some(rx) = h.and_then(|h| h.join().ok()) {
            *p.rx.lock().unwrap_or_else(PoisonError::into_inner) = Some(rx);
        }
    }
    if let Some(sd) = p.real.shutdown {
        // SAFETY: the real backend's shutdown, the worker gone.
        unsafe { sd(p.real.user) };
    }
}

unsafe extern "C" fn p_submit(_: *mut c_void, reason: u32) {
    let (p, f) = px();
    f.tx.push(op::SUBMIT, reason, p.cfg.stats);
}

/// A create that returns a handle: a virtual one now, the record carrying it.
#[inline]
fn create<T: Copy>(code: u32, body: impl FnOnce(u32) -> T) -> u32 {
    let (p, f) = px();
    let Some(v) = f.handles.alloc() else { return 0 };
    f.tx.push(code, body(v), p.cfg.stats);
    v
}

/// A release: queued, then the handle (and anything keyed on it) freed.
fn release(code: u32, v: u32, keyed: bool) {
    if v == 0 {
        return;
    }
    let (p, f) = px();
    f.tx.push(code, v, p.cfg.stats);
    if keyed {
        f.keys.drop_owner(&mut f.handles, v);
    }
    f.handles.free(v);
}

#[allow(clippy::too_many_arguments)]
unsafe extern "C" fn p_tex_create(
    _: *mut c_void,
    fmt: Enum,
    w: u32,
    h: u32,
    mips: u32,
    faces: u32,
    remap: u32,
    rsx_fmt: u32,
) -> u32 {
    create(op::TEX_CREATE, |v| rec::TexCreate {
        v,
        fmt,
        w,
        h,
        mips,
        faces,
        remap,
        rsx_fmt,
    })
}

#[allow(clippy::too_many_arguments)]
unsafe extern "C" fn p_tex_upload(
    _: *mut c_void,
    tex: u32,
    face: u32,
    mip: u32,
    w: u32,
    h: u32,
    src: *const c_void,
    row_bytes: u32,
    rows: u32,
) {
    let (p, f) = px();
    let d = bytes(src, row_bytes as usize * rows as usize);
    f.tx.push_with(
        op::TEX_UPLOAD,
        [d],
        |[data]| rec::TexUpload {
            v: tex,
            face,
            mip,
            w,
            h,
            row_bytes,
            rows,
            data,
        },
        p.cfg.stats,
    );
}

unsafe extern "C" fn p_tex_maps(_: *mut c_void, tex: u32, maps: *const u32) {
    let (p, f) = px();
    // SAFETY: the engine passes three handles.
    let m = unsafe { maps.cast::<[u32; 3]>().read() };
    f.tx.push(op::TEX_MAPS, rec::TexMaps { v: tex, m }, p.cfg.stats);
}

unsafe extern "C" fn p_tex_release(_: *mut c_void, tex: u32) {
    release(op::TEX_RELEASE, tex, false);
}

unsafe extern "C" fn p_tex_failed(_: *mut c_void, tex: u32) -> c_int {
    PROXY.get().is_some_and(|p| p.handles.failed(tex)).into()
}

unsafe extern "C" fn p_color_create(
    _: *mut c_void,
    fmt: Enum,
    w: u32,
    h: u32,
    seed: *const c_void,
    seed_row: u32,
) -> u32 {
    let (p, f) = px();
    let Some(v) = f.handles.alloc() else { return 0 };
    let d = bytes(seed, seed_row as usize * h as usize);
    f.tx.push_with(
        op::COLOR_CREATE,
        [d],
        |[seed]| rec::ColorCreate {
            v,
            fmt,
            w,
            h,
            seed_row,
            seed,
        },
        p.cfg.stats,
    );
    v
}

unsafe extern "C" fn p_color_release(_: *mut c_void, s: u32) {
    release(op::COLOR_RELEASE, s, true);
}

unsafe extern "C" fn p_view(_: *mut c_void, surface: u32, remap: u32, rsx_format: u32) -> u32 {
    let (p, f) = px();
    let Some((v, fresh)) = f
        .keys
        .get(&mut f.handles, Kind::View, surface, remap, rsx_format)
    else {
        return 0;
    };
    if fresh {
        f.tx.push(
            op::VIEW,
            rec::View {
                v,
                surface,
                remap,
                rsx_format,
            },
            p.cfg.stats,
        );
    }
    v
}

unsafe extern "C" fn p_depth_create(_: *mut c_void, w: u32, h: u32) -> u32 {
    create(op::DEPTH_CREATE, |v| [v, w, h])
}

unsafe extern "C" fn p_depth_release(_: *mut c_void, d: u32) {
    release(op::DEPTH_RELEASE, d, true);
}

/// A snapshot is retaken on every call (its content is the target's now); the key only keeps
/// one virtual handle per (target, size).
fn snap(code: u32, kind: Kind, target: u32, (w, h): (u32, u32), (tw, th): (u32, u32)) -> u32 {
    let (p, f) = px();
    let Some((v, _)) = f.keys.get(&mut f.handles, kind, target, tw, th) else {
        return 0;
    };
    f.tx.push(
        code,
        rec::Snap {
            v,
            target,
            w,
            h,
            tw,
            th,
        },
        p.cfg.stats,
    );
    v
}

unsafe extern "C" fn p_dsnap(_: *mut c_void, depth: u32, w: u32, h: u32) -> u32 {
    snap(op::DSNAP, Kind::DepthSnap, depth, (w, h), (w, h))
}

unsafe extern "C" fn p_dsnap_sized(
    _: *mut c_void,
    depth: u32,
    w: u32,
    h: u32,
    tw: u32,
    th: u32,
) -> u32 {
    snap(
        op::DSNAP_SIZED,
        Kind::DepthSnapSized,
        depth,
        (w, h),
        (tw, th),
    )
}

unsafe extern "C" fn p_csnap(_: *mut c_void, color: u32, w: u32, h: u32) -> u32 {
    snap(op::CSNAP, Kind::ColorSnap, color, (w, h), (w, h))
}

/// Queued, reported as done: the engine only uses the result to skip its guest-memory
/// fallback, and its own checks have passed by then.
#[allow(clippy::too_many_arguments)]
unsafe extern "C" fn p_blit(
    _: *mut c_void,
    src: u32,
    sx: u32,
    sy: u32,
    sw: u32,
    sh: u32,
    dst: u32,
    dx: u32,
    dy: u32,
    dw: u32,
    dh: u32,
) -> c_int {
    if src == 0 || dst == 0 {
        return 0;
    }
    let (p, f) = px();
    f.tx.push(
        op::BLIT,
        rec::Blit {
            src,
            s: [sx, sy, sw, sh],
            dst,
            d: [dx, dy, dw, dh],
        },
        p.cfg.stats,
    );
    1
}

/// Queued like any create: a sync per new pipeline stalled Android's start for seconds, with hundreds
/// made before the first frame. The engine's program record goes with it.
#[allow(clippy::too_many_arguments)]
unsafe extern "C" fn p_pipe_create(
    _: *mut c_void,
    vs: *const c_char,
    ps: *const c_char,
    rs: *const c_void,
    layout: *const c_void,
    stride: u32,
    rt_fmt: Enum,
    rt_count: u32,
) -> u32 {
    if vs.is_null() || ps.is_null() || rs.is_null() || layout.is_null() {
        return 0;
    }
    let (p, f) = px();
    let Some(v) = f.handles.alloc() else { return 0 };
    // SAFETY: the engine's record on this thread, set for this call.
    let [inp, vp, fp] = unsafe { prog_tls::payloads(prog_tls::get()) };
    // SAFETY: NUL-terminated shader texts, and the engine's structs of these sizes.
    let (vs, ps) = unsafe { (CStr::from_ptr(vs), CStr::from_ptr(ps)) };
    worker::PipeSrc {
        vs: vs.to_bytes_with_nul(),
        ps: ps.to_bytes_with_nul(),
        inp,
        vp,
        fp,
        rs: bytes(rs, prog_tls::RENDER_STATE),
        layout: bytes(layout, prog_tls::LAYOUT_PLAN),
        stride,
        rt_fmt,
        rt_count,
    }
    .push(&mut f.tx, v, p.cfg.stats);
    v
}

unsafe extern "C" fn p_pipe_release(_: *mut c_void, pipe: u32) {
    release(op::PIPE_RELEASE, pipe, false);
}

unsafe extern "C" fn p_bind_targets(_: *mut c_void, s: *const u32, count: u32, depth: u32) {
    let (p, f) = px();
    let mut t = Targets {
        count: count.min(MAX_COLOR_TARGETS as u32),
        depth,
        s: [0; MAX_COLOR_TARGETS],
    };
    if !s.is_null() {
        for (i, d) in t.s.iter_mut().enumerate().take(t.count as usize) {
            // SAFETY: the engine passes `count` handles.
            *d = unsafe { s.add(i).read() };
        }
    }
    if f.shadow.targets(f.handles.generation, t) {
        f.tx.push(op::BIND_TARGETS, t, p.cfg.stats);
    }
}

unsafe extern "C" fn p_bind_pipe(_: *mut c_void, pipe: u32) {
    let (p, f) = px();
    if f.shadow.pipeline(f.handles.generation, pipe) {
        f.tx.push(op::BIND_PIPE, pipe, p.cfg.stats);
    }
}

fn constants(code: u32, data: *const c_void, n: u32) {
    let (p, f) = px();
    f.tx.push_with(
        code,
        [bytes(data, n as usize)],
        |[data]| rec::Const { bytes: n, data },
        p.cfg.stats,
    );
}

/// A full block, then deltas against it.
unsafe extern "C" fn p_vs_const(_: *mut c_void, data: *const c_void, n: u32) {
    constants(op::VS_CONST, data, n);
    px().1.shadow.vs_full_bytes = if data.is_null() { 0 } else { n };
}

/// Valid only after a full bind of the same size, which the engine always makes first;
/// anything else goes as a full bind.
unsafe extern "C" fn p_vs_delta(_: *mut c_void, data: *const c_void, n: u32, lo: u32, hi: u32) {
    if data.is_null() || n != px().1.shadow.vs_full_bytes || lo >= hi || hi > n {
        // SAFETY: the same arguments, a full block.
        unsafe { p_vs_const(std::ptr::null_mut(), data, n) };
        return;
    }
    let (p, f) = px();
    // SAFETY: `n` readable bytes at `data`; lo < hi <= n.
    let d = bytes(
        unsafe { data.cast::<u8>().add(lo as usize) },
        (hi - lo) as usize,
    );
    f.tx.push_with(
        op::VS_DELTA,
        [d],
        |[data]| rec::Delta {
            bytes: n,
            lo,
            hi,
            data,
        },
        p.cfg.stats,
    );
}

unsafe extern "C" fn p_ps_const(_: *mut c_void, data: *const c_void, n: u32) {
    constants(op::PS_CONST, data, n);
}

/// Only the units in the mask matter, to the worker and to the comparison with the set it
/// already holds: they alone go into the ring.
fn textures(vertex: bool, t: *const u32, s: *const SamplerDesc, mask: u32) {
    let (p, f) = px();
    // SAFETY: the engine's arrays hold every unit its mask names.
    let unit = |i| unsafe {
        Unit {
            t: if t.is_null() { 0 } else { t.add(i).read() },
            s: if s.is_null() {
                SamplerDesc::default()
            } else {
                s.add(i).read()
            },
        }
    };
    if f.shadow
        .textures(vertex, f.handles.generation, mask, !s.is_null(), unit)
    {
        // Not zeroed: that was a call for 768 bytes, for the two or three units of a draw.
        let mut units = [const { MaybeUninit::<Unit>::uninit() }; 32];
        let mut n = 0;
        for i in shadow::bits(mask) {
            units[n].write(unit(i));
            n += 1;
        }
        // Plain data, viewed as bytes: the first `n`, which the loop wrote.
        let raw = bytes(units.as_ptr().cast::<u8>(), n * size_of::<Unit>());
        let code = if vertex { op::BIND_VTEX } else { op::BIND_TEX };
        f.tx.push_with(code, [raw], |[units]| rec::Tex { mask, units }, p.cfg.stats);
    }
}

unsafe extern "C" fn p_bind_tex(_: *mut c_void, t: *const u32, s: *const SamplerDesc, mask: u32) {
    textures(false, t, s, mask);
}

unsafe extern "C" fn p_bind_vtex(_: *mut c_void, t: *const u32, s: *const SamplerDesc, mask: u32) {
    textures(true, t, s, mask);
}

unsafe extern "C" fn p_viewport(_: *mut c_void, x: f32, y: f32, w: f32, h: f32) {
    let (p, f) = px();
    if f.shadow.viewport([x, y, w, h]) {
        f.tx.push(op::VIEWPORT, [x, y, w, h], p.cfg.stats);
    }
}

unsafe extern "C" fn p_scissor(_: *mut c_void, x: u32, y: u32, w: u32, h: u32) {
    let (p, f) = px();
    if f.shadow.scissor([x, y, w, h]) {
        f.tx.push(op::SCISSOR, [x, y, w, h], p.cfg.stats);
    }
}

unsafe extern "C" fn p_stencil_ref(_: *mut c_void, r: u32) {
    let (p, f) = px();
    if f.shadow.stencil_ref(r) {
        f.tx.push(op::STENCIL_REF, r, p.cfg.stats);
    }
}

unsafe extern "C" fn p_half_rate(_: *mut c_void, on: u32) {
    let (p, f) = px();
    if f.shadow.half_rate(on) {
        f.tx.push(op::HALF_RATE, on, p.cfg.stats);
    }
}

unsafe extern "C" fn p_visibility(_: *mut c_void, what: u32, arg: u32) {
    let (p, f) = px();
    f.tx.push(op::VISIBILITY, [what, arg], p.cfg.stats);
}

unsafe extern "C" fn p_depth_bias(_: *mut c_void, units: f32, factor: f32) {
    let (p, f) = px();
    if f.shadow.depth_bias(units, factor) {
        f.tx.push(op::DEPTH_BIAS, [units, factor], p.cfg.stats);
    }
}

unsafe extern "C" fn p_blend_color(_: *mut c_void, rgba: *const f32) {
    let (p, f) = px();
    // SAFETY: the engine passes four floats.
    let c = unsafe { rgba.cast::<[f32; 4]>().read() };
    if f.shadow.blend_color(c) {
        f.tx.push(op::BLEND_COLOR, c, p.cfg.stats);
    }
}

unsafe extern "C" fn p_draw<const G: bool>(
    _: *mut c_void,
    topo: Enum,
    v: *const c_void,
    vcount: u32,
    stride: u32,
    idx: *const u32,
    icount: u32,
) {
    let Lane { p, tx, .. } = lane::<G>();
    let vd = bytes(v, vcount as usize * stride as usize);
    let id = bytes(idx, icount as usize * 4);
    tx.push_with(
        op::DRAW,
        [vd, id],
        |[v, i]| rec::Draw {
            topo,
            vcount,
            stride,
            icount,
            v,
            i,
        },
        p.cfg.stats,
    );
}

unsafe extern "C" fn p_clear_color(_: *mut c_void, s: u32, rgba: *const f32) {
    let (p, f) = px();
    // SAFETY: the engine passes four floats.
    let rgba = unsafe { rgba.cast::<[f32; 4]>().read() };
    f.tx.push(op::CLEAR_COLOR, rec::ClearColor { v: s, rgba }, p.cfg.stats);
}

unsafe extern "C" fn p_clear_ds(_: *mut c_void, d: u32, flags: u32, depth: f32, stencil: u8) {
    let (p, f) = px();
    f.tx.push(
        op::CLEAR_DS,
        rec::ClearDs {
            v: d,
            flags,
            depth,
            stencil,
        },
        p.cfg.stats,
    );
}

unsafe extern "C" fn p_put_scene(_: *mut c_void, colour: u32, depth: u32, w: u32, h: u32) {
    let (p, f) = px();
    f.tx.push(op::PUT_SCENE, [colour, depth, w, h], p.cfg.stats);
}

unsafe extern "C" fn p_present(_: *mut c_void, s: u32) {
    let (p, f) = px();
    p.shared.presents.fetch_add(1, SeqCst);
    f.tx.push(op::PRESENT, s, p.cfg.stats);
    f.tx.publish();
    if p.shared.presents.load(SeqCst) > MAX_QUEUED_PRESENTS {
        throttle(p, f);
    }
    if p.cfg.stats {
        stats_line(p, f);
    }
}

#[cold]
fn throttle(p: &Proxy, f: &mut Front) {
    let t0 = p.cfg.stats.then(Instant::now);
    f.tx.throttle(MAX_QUEUED_PRESENTS);
    if let Some(t0) = t0 {
        f.throttles.0 += 1;
        f.throttles.1 += t0.elapsed().as_micros() as u64;
    }
}

#[cold]
fn stats_line(p: &Proxy, f: &mut Front) {
    f.presents += 1;
    if !f.presents.is_multiple_of(240) {
        return;
    }
    let now = Instant::now();
    let span = f
        .last_line
        .map_or(1, |t| (now - t).as_micros().max(1) as u64);
    f.last_line = Some(now);
    let s = &p.stats;
    let busy = s.busy_us.swap(0, Relaxed);
    let cmds = s.cmds.swap(0, Relaxed);
    let mb = s.bytes.swap(0, Relaxed) as f64 / 1_048_576.0;
    eprintln!(
        "[be-proxy] 240 presents in {:.2} s: worker busy {:.0}% ({cmds} cmds, {mb:.1} MB); front waited: sync {}x {:.1} ms, \
         ring {}x {:.1} ms, throttle {}x {:.1} ms; blits failed {}; waited for geometry {}x {:.1} ms",
        span as f64 / 1e6,
        100.0 * busy as f64 / span as f64,
        f.syncs.0,
        f.syncs.1 as f64 / 1e3,
        f.tx.room_waits,
        f.tx.room_us as f64 / 1e3,
        f.throttles.0,
        f.throttles.1 as f64 / 1e3,
        s.blit_fails.load(Relaxed),
        s.geom_waits.swap(0, Relaxed),
        s.geom_us.swap(0, Relaxed) as f64 / 1e3,
    );
    f.syncs = (0, 0);
    f.throttles = (0, 0);
    f.tx.room_waits = 0;
    f.tx.room_us = 0;
}

/// Fixed once init has returned (before the worker starts): no queue, no sync.
unsafe extern "C" fn p_depth_reads_whole(_: *mut c_void) -> c_int {
    let p = PROXY.get().expect("installed with the proxy");
    // SAFETY: installed only when the real backend has it.
    p.real
        .depth_reads_whole
        .map_or(0, |f| unsafe { f(p.real.user) })
}

#[allow(clippy::too_many_arguments)]
unsafe extern "C" fn p_readback(
    _: *mut c_void,
    s: u32,
    x: u32,
    y: u32,
    w: u32,
    h: u32,
    out: *mut c_void,
    pitch: u32,
) -> c_int {
    let (p, f) = px();
    if p.running() {
        p.sync(f);
    }
    // SAFETY: installed only when the real backend has it; the worker sleeps.
    p.real.readback.map_or(1, |rb| unsafe {
        rb(p.real.user, p.handles.tr(s), x, y, w, h, out, pitch)
    })
}

unsafe extern "C" fn p_geom_upload<const G: bool>(
    _: *mut c_void,
    v: *const c_void,
    vbytes: u32,
    idx: *const u32,
    ibytes: u32,
) -> u32 {
    let Lane {
        p,
        tx,
        handles,
        seq,
    } = lane::<G>();
    let Some(gv) = handles.alloc() else {
        return 0;
    };
    let seq = &mut seq[gv as usize];
    *seq = seq.wrapping_add(1).max(1);
    let seq = *seq;
    let (vd, id) = (bytes(v, vbytes as usize), bytes(idx, ibytes as usize));
    tx.push_with(
        op::GEOM_UPLOAD,
        [vd, id],
        |[vtx, idx]| rec::Geom {
            v: gv,
            seq,
            vtx,
            idx,
        },
        p.cfg.stats,
    );
    gv
}

unsafe extern "C" fn p_geom_release<const G: bool>(_: *mut c_void, g: u32) {
    if g == 0 {
        return;
    }
    let Lane { p, tx, handles, .. } = lane::<G>();
    tx.push(op::GEOM_RELEASE, g, p.cfg.stats);
    handles.free(g);
}

/// Nonzero when `g` has no GPU block: its upload was refused, or the real backend evicted or
/// reset it. An upload still queued answers 0 (it may yet land); the sequence check keeps a
/// recycled handle from answering with the previous object's result. Only the thread whose the
/// handle is.
unsafe extern "C" fn p_geom_failed<const G: bool>(_: *mut c_void, g: u32) -> c_int {
    let Lane { p, seq, .. } = lane::<G>();
    if g == 0 || g >= handles::MAX_V {
        return 1;
    }
    if p.handles.done(g) != seq[g as usize] {
        return 0;
    }
    if p.handles.failed(g) {
        return 1;
    }
    match (p.handles.tr(g), p.real.geom_failed) {
        // SAFETY: the real backend's geom_failed, which the header allows from the render
        // thread while the backend thread runs.
        (r, Some(gf)) if r != 0 => c_int::from(unsafe { gf(p.real.user, r) } != 0),
        _ => 0,
    }
}

/// Every cached block dropped, ordered after the draws queued before it.
unsafe extern "C" fn p_geom_reset<const G: bool>(_: *mut c_void) {
    let Lane { p, tx, .. } = lane::<G>();
    tx.push(op::GEOM_RESET, 0u32, p.cfg.stats);
}

unsafe extern "C" fn p_draw_cached<const G: bool>(
    _: *mut c_void,
    topo: Enum,
    geom: u32,
    vcount: u32,
    stride: u32,
    icount: u32,
) {
    let Lane { p, tx, .. } = lane::<G>();
    tx.push(
        op::DRAW_CACHED,
        rec::DrawCached {
            topo,
            geom,
            vcount,
            stride,
            icount,
        },
        p.cfg.stats,
    );
}

#[allow(clippy::too_many_arguments)]
unsafe extern "C" fn p_draw_cached_vi<const G: bool>(
    _: *mut c_void,
    topo: Enum,
    geom: u32,
    vcount: u32,
    stride: u32,
    idx: *const u32,
    icount: u32,
    vofs: c_int,
) {
    let Lane { p, tx, .. } = lane::<G>();
    let d = bytes(idx, icount as usize * 4);
    tx.push_with(
        op::DRAW_CACHED_VI,
        [d],
        |[i]| rec::DrawCachedVi {
            topo,
            geom,
            vcount,
            stride,
            icount,
            vofs,
            i,
        },
        p.cfg.stats,
    );
}

/// The guest's big-endian indices go into the ring as they are (2 bytes each): the worker's
/// backend swaps them as it copies them into its own buffer.
unsafe extern "C" fn p_draw_cached_vi16<const G: bool>(
    _: *mut c_void,
    geom: u32,
    vcount: u32,
    stride: u32,
    be: *const u8,
    icount: u32,
    vofs: c_int,
) {
    let Lane { p, tx, .. } = lane::<G>();
    let d = bytes(be, icount as usize * 2);
    tx.push_with(
        op::DRAW_CACHED_VI16,
        [d],
        |[i]| rec::DrawCachedVi16 {
            geom,
            vcount,
            stride,
            icount,
            vofs,
            i,
        },
        p.cfg.stats,
    );
}

/// The guest's indices once, and then the list's name alone. The list is the worker's to know: null.
#[allow(clippy::too_many_arguments)]
unsafe extern "C" fn p_draw_cached_kept16<const G: bool>(
    _: *mut c_void,
    geom: u32,
    vcount: u32,
    stride: u32,
    be: *const u8,
    icount: u32,
    vofs: c_int,
    list: u32,
) -> *const u8 {
    let Lane { p, tx, .. } = lane::<G>();
    let sent = if be.is_null() { 0 } else { icount as usize * 2 };
    tx.push_with(
        op::DRAW_CACHED_KEPT16,
        [bytes(be, sent)],
        |[i]| rec::DrawCachedKept16 {
            geom,
            vcount,
            stride,
            icount,
            vofs,
            list,
            i,
        },
        p.cfg.stats,
    );
    std::ptr::null()
}

/// Virtualized geometry's cluster cut: the ranges go into the ring with the record (the
/// caller's array lives for the call only).
unsafe extern "C" fn p_draw_cached_ranges<const G: bool>(
    _: *mut c_void,
    geom: u32,
    vcount: u32,
    stride: u32,
    ranges: *const u32,
    nranges: u32,
) {
    if ranges.is_null() || nranges == 0 || nranges > u32::MAX / 8 {
        return;
    }
    let Lane { p, tx, .. } = lane::<G>();
    let d = bytes(ranges, nranges as usize * 8);
    tx.push_with(
        op::DRAW_CACHED_RANGES,
        [d],
        |[r]| rec::DrawCachedRanges {
            geom,
            vcount,
            stride,
            nranges,
            r,
        },
        p.cfg.stats,
    );
}

/// The proxy's table over `real`: optional slots only where the real backend has them.
fn table(real: &Backend) -> Backend {
    Backend {
        init: Some(p_init),
        shutdown: Some(p_shutdown),
        submit_and_wait: Some(p_submit),
        texture_create: Some(p_tex_create),
        texture_upload: Some(p_tex_upload),
        texture_release: Some(p_tex_release),
        texture_failed: Some(p_tex_failed),
        color_target_create: Some(p_color_create),
        color_target_release: Some(p_color_release),
        surface_view: real.surface_view.map(|_| p_view as _),
        depth_target_create: Some(p_depth_create),
        depth_target_release: Some(p_depth_release),
        depth_snapshot: real.depth_snapshot.map(|_| p_dsnap as _),
        color_snapshot: real.color_snapshot.map(|_| p_csnap as _),
        blit: real.blit.map(|_| p_blit as _),
        pipeline_create: Some(p_pipe_create),
        pipeline_release: Some(p_pipe_release),
        bind_targets: Some(p_bind_targets),
        bind_pipeline: Some(p_bind_pipe),
        bind_vs_constants: Some(p_vs_const),
        bind_ps_constants: Some(p_ps_const),
        bind_textures: Some(p_bind_tex),
        bind_vertex_textures: Some(p_bind_vtex),
        set_viewport: Some(p_viewport),
        set_scissor: Some(p_scissor),
        set_stencil_ref: Some(p_stencil_ref),
        set_half_rate: real.set_half_rate.map(|_| p_half_rate as _),
        draw: Some(p_draw::<false>),
        clear_color: Some(p_clear_color),
        clear_depth_stencil: Some(p_clear_ds),
        present: Some(p_present),
        readback: real.readback.map(|_| p_readback as _),
        depth_snapshot_sized: real.depth_snapshot_sized.map(|_| p_dsnap_sized as _),
        depth_reads_whole: real.depth_reads_whole.map(|_| p_depth_reads_whole as _),
        geom_upload: real.geom_upload.map(|_| p_geom_upload::<false> as _),
        geom_release: real.geom_release.map(|_| p_geom_release::<false> as _),
        draw_cached: real.draw_cached.map(|_| p_draw_cached::<false> as _),
        draw_cached_vi: real.draw_cached_vi.map(|_| p_draw_cached_vi::<false> as _),
        draw_cached_vi16: real
            .draw_cached_vi16
            .map(|_| p_draw_cached_vi16::<false> as _),
        draw_cached_kept16: real
            .draw_cached_kept16
            .map(|_| p_draw_cached_kept16::<false> as _),
        bind_vs_constants_delta: Some(p_vs_delta),
        set_depth_bias: real.set_depth_bias.map(|_| p_depth_bias as _),
        set_blend_color: real.set_blend_color.map(|_| p_blend_color as _),
        texture_maps: real.texture_maps.map(|_| p_tex_maps as _),
        draw_cached_ranges: real
            .draw_cached_ranges
            .map(|_| p_draw_cached_ranges::<false> as _),
        geom_failed: real.geom_upload.map(|_| p_geom_failed::<false> as _),
        geom_reset: real.geom_reset.map(|_| p_geom_reset::<false> as _),
        visibility: real.visibility.map(|_| p_visibility as _),
        put_scene: real.put_scene.map(|_| p_put_scene as _),
        ..Backend::EMPTY
    }
}

/// What the geometry thread calls of it.
fn geometry(real: &Backend) -> Backend {
    Backend {
        draw: Some(p_draw::<true>),
        geom_upload: real.geom_upload.map(|_| p_geom_upload::<true> as _),
        geom_release: real.geom_release.map(|_| p_geom_release::<true> as _),
        draw_cached: real.draw_cached.map(|_| p_draw_cached::<true> as _),
        draw_cached_vi: real.draw_cached_vi.map(|_| p_draw_cached_vi::<true> as _),
        draw_cached_vi16: real
            .draw_cached_vi16
            .map(|_| p_draw_cached_vi16::<true> as _),
        draw_cached_kept16: real
            .draw_cached_kept16
            .map(|_| p_draw_cached_kept16::<true> as _),
        draw_cached_ranges: real
            .draw_cached_ranges
            .map(|_| p_draw_cached_ranges::<true> as _),
        geom_failed: real.geom_upload.map(|_| p_geom_failed::<true> as _),
        geom_reset: real.geom_reset.map(|_| p_geom_reset::<true> as _),
        ..Backend::EMPTY
    }
}

/// Whether there is a [`geometry_table`] for an engine that draws through `be`.
pub fn takes_geometry(be: &Backend) -> bool {
    (PROXY.get()).is_some_and(|p| p.geom.is_some() && std::ptr::eq(be, &raw const p.table))
}

/// What the geometry thread draws through. Its own to call, and only after [`takes_geometry`].
pub fn geometry_table() -> &'static Backend {
    let p = PROXY.get().expect("it takes geometry");
    &p.geom.as_ref().expect("it takes geometry").table
}

/// Has `f` called before each publish of the render thread's queue. On that thread.
pub fn publish_first(f: fn()) {
    if PROXY.get().is_some() {
        px().1.tx.before = Some(f);
    }
}

/// Publishes what the render thread has queued. On that thread.
pub fn publish() {
    if PROXY.get().is_some() {
        px().1.tx.publish();
    }
}

/// Here the backend goes on with what the geometry thread has for it, up to its [`geom_end`]. On the
/// render thread, with a [`geometry_table`].
pub fn geom_turn() {
    let (p, f) = px();
    f.tx.push(op::GEOM_TURN, 0u32, p.cfg.stats);
}

/// The end of a turn, on the geometry thread.
pub fn geom_end() {
    let Lane { p, tx, .. } = lane::<true>();
    tx.push(op::GEOM_END, 0u32, p.cfg.stats);
}

/// Publishes what the geometry thread has queued. On that thread.
pub fn geom_publish() {
    lane::<true>().tx.publish();
}

/// `const rsx_draw_backend* rsx_be_proxy_wrap(const rsx_draw_backend* real)`: unless
/// `RSX_BACKEND_THREAD=0`, `real` driven from a worker thread through a command queue;
/// otherwise `real` itself.
///
/// # Safety
///
/// `real` is null or a backend table that stays valid for the rest of the run.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_be_proxy_wrap(real: *const Backend) -> *const Backend {
    static ON: OnceLock<bool> = OnceLock::new();
    if real.is_null() {
        return real;
    }
    // SAFETY: the caller's live table, called here before anything else has it.
    let real = unsafe { blocks::wrap(real) };
    if !*ON.get_or_init(|| !env("RSX_BACKEND_THREAD").is_some_and(|e| e.starts_with('0'))) {
        return real;
    }
    // SAFETY: the caller's table.
    let real_t = unsafe { *real };
    if let Some(p) = PROXY.get() {
        // Already wrapping: the same backend keeps its proxy; another stays on this thread.
        return if p.real_at == real as usize {
            &raw const p.table
        } else {
            real
        };
    }
    let Some(shared) = Shared::new(ring_bytes(env("RSX_BACKEND_RING_MB").as_deref())) else {
        eprintln!("[be-proxy] out of memory: backend stays on the render thread");
        return real;
    };
    let shared: &'static Shared = Box::leak(Box::new(shared));
    #[allow(unused_mut)]
    let (mut tx, rx) = shared.split();
    // `APH_PX_PUB_CMDS=<n>`: commands per hand-off to the worker on Android, where each wake
    // of an idle worker is a futex call (about 3% of the walker in a busy scene).
    #[cfg(target_os = "android")]
    if let Some(n) = env("APH_PX_PUB_CMDS").and_then(|e| e.trim().parse().ok()) {
        tx.set_pub_cmds(n);
    }
    let shared_geom = (geometry_thread_wanted() && real_t.geom_upload.is_some())
        .then(|| Shared::new(ring_bytes(None)))
        .flatten()
        .map(|s| &*Box::leak(Box::new(s)));
    let (geom, geom_rx) = match shared_geom {
        None => (None, None),
        Some(s) => {
            let (tx, rx) = s.split();
            let front = UnsafeCell::new(GeomFront {
                tx,
                handles: VirtualHandles::between(GEOM_HANDLES, handles::MAX_V),
                seq: vec![0; handles::MAX_V as usize].into_boxed_slice(),
            });
            let table = geometry(&real_t);
            (Some(Geom { front, table }), Some(rx))
        }
    };
    let proxy = PROXY.get_or_init(|| Proxy {
        real: real_t,
        real_at: real as usize,
        table: table(&real_t),
        shared,
        handles: Table::new(),
        stats: WorkerStats::default(),
        cfg: Config::read(),
        clock: Instant::now(),
        front: UnsafeCell::new(Front {
            tx,
            handles: if geom.is_some() {
                VirtualHandles::between(1, GEOM_HANDLES)
            } else {
                VirtualHandles::default()
            },
            keys: KeyCache::default(),
            shadow: ShadowState::default(),
            syncs: (0, 0),
            throttles: (0, 0),
            presents: 0,
            last_line: None,
            geom_seq: vec![0; handles::MAX_V as usize].into_boxed_slice(),
        }),
        geom,
        rx: Mutex::new(Some((rx, geom_rx))),
        worker: Mutex::new(None),
    });
    eprintln!("[be-proxy] the draw backend runs on its own thread (RSX_BACKEND_THREAD)");
    &raw const proxy.table
}

/// `void rsx_be_proxy_sync(void)`: every queued command replayed and the worker asleep;
/// nothing when the proxy is off. For a GPU capture's engine reset (`rsx_capture.h`), from the
/// thread that drives the engine.
#[unsafe(no_mangle)]
pub extern "C" fn rsx_be_proxy_sync() {
    if let Some(p) = PROXY.get()
        && p.running()
    {
        // SAFETY: called on the render thread (see above).
        p.sync(unsafe { p.front() });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ring_size_from_env() {
        assert_eq!(ring_bytes(None), 16 << 20);
        assert_eq!(ring_bytes(Some("8")), 8 << 20);
        assert_eq!(ring_bytes(Some("64")), 64 << 20);
        assert_eq!(ring_bytes(Some("48")), 16 << 20, "not a power of two");
        assert_eq!(ring_bytes(Some("4")), 16 << 20, "too small");
        assert_eq!(ring_bytes(Some("128")), 16 << 20, "too big");
        assert_eq!(ring_bytes(Some("x")), 16 << 20);
    }
}

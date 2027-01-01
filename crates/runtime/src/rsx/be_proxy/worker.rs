//! The commands, and the worker that replays them into the real backend.

use super::backend::{Backend, Enum, MAX_COLOR_TARGETS, MAX_TEXTURES, SamplerDesc};
use super::fallback::{Fallback, Indices, Plain};
use super::handles::Table;
use super::pace::{PaceCfg, Pacer};
use super::prog_tls;
use super::ring::{Blob, Consumer, OP_PAD, Producer, Rec};
use super::shadow::{Targets, Unit};
use std::ffi::{c_int, c_void};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// `RSX_TOPOLOGY_TRIANGLES`: `draw_cached_vi16` draws only triangle lists.
const TOPO_TRIANGLES: Enum = 4;

/// Record ops (`OP_PAD` is the ring's).
pub mod op {
    macro_rules! ops {
        ($($(#[$about:meta])* $name:ident = $number:literal;)*) => {
            $($(#[$about])* pub const $name: u32 = $number;)*

            /// Two of one number would be read as each other.
            const _: () = {
                let all = [$($number),*];
                let mut taken = 0u64;
                let mut i = 0;
                while i < all.len() {
                    assert!(taken >> all[i] & 1 == 0, "two records have one number");
                    taken |= 1 << all[i];
                    i += 1;
                }
            };
        };
    }

    ops! {
        TEX_CREATE = 2;
        TEX_UPLOAD = 3;
        TEX_RELEASE = 4;
        COLOR_CREATE = 5;
        COLOR_RELEASE = 6;
        VIEW = 7;
        DEPTH_CREATE = 8;
        DEPTH_RELEASE = 9;
        DSNAP = 10;
        DSNAP_SIZED = 11;
        CSNAP = 12;
        BLIT = 13;
        PIPE_RELEASE = 14;
        BIND_TARGETS = 15;
        BIND_PIPE = 16;
        VS_CONST = 17;
        PS_CONST = 18;
        BIND_TEX = 19;
        BIND_VTEX = 20;
        VIEWPORT = 21;
        SCISSOR = 22;
        STENCIL_REF = 23;
        DRAW = 24;
        CLEAR_COLOR = 25;
        CLEAR_DS = 26;
        PRESENT = 27;
        GEOM_UPLOAD = 28;
        GEOM_RELEASE = 29;
        DRAW_CACHED = 30;
        SUBMIT = 31;
        VS_DELTA = 32;
        DRAW_CACHED_VI = 33;
        DEPTH_BIAS = 34;
        BLEND_COLOR = 35;
        DRAW_CACHED_VI16 = 36;
        TEX_MAPS = 37;
        DRAW_CACHED_RANGES = 38;
        HALF_RATE = 39;
        GEOM_RESET = 40;
        PIPE_CREATE = 41;
        VISIBILITY = 42;
        /// The geometry thread's next records go here, up to its [`GEOM_END`].
        GEOM_TURN = 43;
        /// Only in the geometry thread's ring: the end of a turn.
        GEOM_END = 44;
        PUT_SCENE = 46;
        DRAW_CACHED_KEPT16 = 45;
    }
}

/// Record bodies (after the header).
pub mod rec {
    use super::{Blob, Enum};

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct TexCreate {
        pub v: u32,
        pub fmt: Enum,
        pub w: u32,
        pub h: u32,
        pub mips: u32,
        pub faces: u32,
        pub remap: u32,
        pub rsx_fmt: u32,
    }
    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct TexUpload {
        pub v: u32,
        pub face: u32,
        pub mip: u32,
        pub w: u32,
        pub h: u32,
        pub row_bytes: u32,
        pub rows: u32,
        pub data: Blob,
    }
    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct TexMaps {
        pub v: u32,
        pub m: [u32; 3],
    }
    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct ColorCreate {
        pub v: u32,
        pub fmt: Enum,
        pub w: u32,
        pub h: u32,
        pub seed_row: u32,
        pub seed: Blob,
    }
    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct View {
        pub v: u32,
        pub surface: u32,
        pub remap: u32,
        pub rsx_format: u32,
    }
    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct Snap {
        pub v: u32,
        pub target: u32,
        pub w: u32,
        pub h: u32,
        pub tw: u32,
        pub th: u32,
    }
    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct Blit {
        pub src: u32,
        pub s: [u32; 4],
        pub dst: u32,
        pub d: [u32; 4],
    }
    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct Const {
        pub bytes: u32,
        pub data: Blob,
    }
    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct Delta {
        pub bytes: u32,
        pub lo: u32,
        pub hi: u32,
        pub data: Blob,
    }
    /// The units of `mask`, lowest first, as [`super::Unit`]s.
    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct Tex {
        pub mask: u32,
        pub units: Blob,
    }
    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct Draw {
        pub topo: Enum,
        pub vcount: u32,
        pub stride: u32,
        pub icount: u32,
        pub v: Blob,
        pub i: Blob,
    }
    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct ClearColor {
        pub v: u32,
        pub rgba: [f32; 4],
    }
    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct ClearDs {
        pub v: u32,
        pub flags: u32,
        pub depth: f32,
        pub stencil: u8,
    }
    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct Geom {
        pub v: u32,
        /// The render thread's upload number for `v` ([`super::Table::done`]).
        pub seq: u16,
        pub vtx: Blob,
        pub idx: Blob,
    }
    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct DrawCached {
        pub topo: Enum,
        pub geom: u32,
        pub vcount: u32,
        pub stride: u32,
        pub icount: u32,
    }
    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct DrawCachedVi {
        pub topo: Enum,
        pub geom: u32,
        pub vcount: u32,
        pub stride: u32,
        pub icount: u32,
        pub vofs: i32,
        pub i: Blob,
    }
    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct DrawCachedVi16 {
        pub geom: u32,
        pub vcount: u32,
        pub stride: u32,
        pub icount: u32,
        pub vofs: i32,
        pub i: Blob,
    }
    /// `i` is empty for a list sent before.
    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct DrawCachedKept16 {
        pub geom: u32,
        pub vcount: u32,
        pub stride: u32,
        pub icount: u32,
        pub vofs: i32,
        pub list: u32,
        pub i: Blob,
    }
    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct DrawCachedRanges {
        pub geom: u32,
        pub vcount: u32,
        pub stride: u32,
        pub nranges: u32,
        pub r: Blob,
    }

    /// Shader texts with their NULs, the engine's program record (inputs, vertex and
    /// fragment program bytes, empty when absent) and the render state and layout, copied.
    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct Pipe {
        pub v: u32,
        pub stride: u32,
        pub rt_fmt: Enum,
        pub rt_count: u32,
        pub vs: Blob,
        pub ps: Blob,
        pub inp: Blob,
        pub vp: Blob,
        pub fp: Blob,
        pub rs: Blob,
        pub layout: Blob,
    }
}

/// A pipeline create's arguments on the render thread, queued like any create: the worker
/// sets the engine's program record (C thread-locals) around the real call, as the C proxy
/// did, so a create never waits for the ring to drain.
pub struct PipeSrc<'a> {
    pub vs: &'a [u8],
    pub ps: &'a [u8],
    pub inp: &'a [u8],
    pub vp: &'a [u8],
    pub fp: &'a [u8],
    pub rs: &'a [u8],
    pub layout: &'a [u8],
    pub stride: u32,
    pub rt_fmt: Enum,
    pub rt_count: u32,
}

impl PipeSrc<'_> {
    pub fn push(&self, tx: &mut Producer<'_>, v: u32, timed: bool) {
        let d = [
            self.vs,
            self.ps,
            self.inp,
            self.vp,
            self.fp,
            self.rs,
            self.layout,
        ];
        tx.push_with(
            op::PIPE_CREATE,
            d,
            |[vs, ps, inp, vp, fp, rs, layout]| rec::Pipe {
                v,
                stride: self.stride,
                rt_fmt: self.rt_fmt,
                rt_count: self.rt_count,
                vs,
                ps,
                inp,
                vp,
                fp,
                rs,
                layout,
            },
            timed,
        );
    }
}

/// A queued create's payload pointers: vs, ps, inputs, vertex and fragment programs, render
/// state, layout (null for an empty payload).
fn pipe_ptrs(r: &Rec, a: &rec::Pipe) -> [*const u8; 7] {
    [a.vs, a.ps, a.inp, a.vp, a.fp, a.rs, a.layout].map(|b| r.ptr(b))
}

/// What the worker counts for the stats line, read and reset by the render thread.
#[derive(Default)]
pub struct WorkerStats {
    pub busy_us: AtomicU64,
    pub bytes: AtomicU64,
    pub cmds: AtomicU64,
    pub blit_fails: AtomicU64,
    /// Waits for the geometry thread, and their microseconds.
    pub geom_waits: AtomicU64,
    pub geom_us: AtomicU64,
}

/// What the worker reads besides the ring.
pub struct Env<'a> {
    pub be: &'a Backend,
    pub table: &'a Table,
    pub stats: &'a WorkerStats,
    pub timed: bool,
    /// Microseconds on the proxy's clock.
    pub now_us: &'a (dyn Fn() -> u64 + Sync),
    /// The pacing switches, read at each present.
    pub pace_cfg: &'a (dyn Fn() -> PaceCfg + Sync),
    /// Pause iterations before the worker sleeps.
    pub spin: u32,
}

/// The worker's own state.
pub struct Replayer {
    /// The vertex constant block the real backend keeps a pointer to until the next bind, and
    /// a delta patches: grow-only, zero-filled.
    vs_block: Vec<u8>,
    pacer: Pacer,
    /// Uploads the real backend refused, drawn plainly meanwhile.
    fallback: Fallback,
}

macro_rules! call {
    ($be:expr, $f:ident($($a:expr),* $(,)?)) => {
        if let Some(f) = $be.$f {
            // SAFETY: the real backend's own function, with its user pointer and arguments
            // valid for the call (payloads in the ring or a heap block, alive until freed
            // after the call).
            unsafe { f($be.user, $($a),*) }
        } else {
            Default::default()
        }
    };
}

/// A record's payload as a typed pointer.
fn ptr<T>(r: &Rec, b: Blob) -> *const T {
    r.ptr(b).cast()
}

impl Replayer {
    pub fn new() -> Self {
        Self {
            vs_block: Vec::new(),
            pacer: Pacer::default(),
            fallback: Fallback::default(),
        }
    }

    /// Replay records until told to quit with the ring empty. `geom` is the geometry thread's ring,
    /// when there is one.
    pub fn run(
        &mut self,
        rx: &mut Consumer<'_>,
        mut geom: Option<&mut Consumer<'_>>,
        env: &Env<'_>,
    ) {
        loop {
            let Some(r) = rx.peek() else {
                if rx.idle(env.spin) {
                    continue;
                }
                return;
            };
            if r.op == op::GEOM_TURN {
                if let Some(g) = geom.as_deref_mut() {
                    self.turn(g, env);
                }
            } else if env.timed {
                self.replay_timed(rx, env, r);
            } else {
                self.replay(rx, env, r);
            }
            rx.advance(r);
        }
    }

    /// The geometry thread's records up to the end of its turn, waiting for them. Whoever queued
    /// the turn had published the work for it before.
    fn turn(&mut self, g: &mut Consumer<'_>, env: &Env<'_>) {
        loop {
            let Some(r) = g.peek() else {
                let t0 = env.timed.then(std::time::Instant::now);
                let on = g.idle(env.spin);
                if let Some(t0) = t0 {
                    env.stats.geom_waits.fetch_add(1, Relaxed);
                    (env.stats.geom_us).fetch_add(t0.elapsed().as_micros() as u64, Relaxed);
                }
                if on {
                    continue;
                }
                return;
            };
            let end = r.op == op::GEOM_END;
            if env.timed {
                self.replay_timed(g, env, r);
            } else {
                self.replay(g, env, r);
            }
            g.advance(r);
            if end {
                return;
            }
        }
    }

    #[cold]
    fn replay_timed(&mut self, rx: &Consumer<'_>, env: &Env<'_>, r: Rec) {
        let t0 = std::time::Instant::now();
        self.replay(rx, env, r);
        let d = t0.elapsed().as_micros() as u64;
        env.stats.busy_us.fetch_add(d, Relaxed);
        env.stats.bytes.fetch_add(u64::from(r.bytes), Relaxed);
        env.stats.cmds.fetch_add(1, Relaxed);
        if d >= 20_000 {
            eprintln!(
                "[be-proxy] slow call: op {} took {:.1} ms",
                r.op,
                d as f64 / 1e3
            );
        }
    }

    /// A cached draw of `geom`, which the real backend refused, through its plain `draw`
    /// from the kept bytes; nothing when none were kept. `d` is (vcount, stride, icount, vofs).
    #[cold]
    fn plain(
        &mut self,
        be: &Backend,
        geom: u32,
        topo: Enum,
        d: (u32, u32, u32, i32),
        ix: Indices<'_>,
    ) {
        let (vcount, stride, icount, vofs) = d;
        let Some(Plain { vtx, idx }) = self.fallback.plain(geom, vcount, stride, icount, vofs, ix)
        else {
            return;
        };
        let ip = if idx.is_empty() {
            std::ptr::null()
        } else {
            idx.as_ptr()
        };
        call!(
            be,
            draw(
                topo,
                vtx.as_ptr().cast(),
                vcount,
                stride,
                ip,
                idx.len() as u32
            )
        );
    }

    /// One record into the real backend.
    #[inline]
    fn replay(&mut self, rx: &Consumer<'_>, env: &Env<'_>, r: Rec) {
        let (be, t) = (env.be, env.table);
        // SAFETY (every `body` below): each op's record was pushed with the body type read.
        match r.op {
            op::DRAW_CACHED_VI16 => {
                let a: rec::DrawCachedVi16 = unsafe { r.body() };
                match t.tr(a.geom) {
                    0 => {
                        // SAFETY: the record's payload, `a.i.len()` bytes.
                        let i =
                            unsafe { std::slice::from_raw_parts(r.ptr(a.i), a.i.len() as usize) };
                        let ix = Indices::Be16(i);
                        self.plain(
                            be,
                            a.geom,
                            TOPO_TRIANGLES,
                            (a.vcount, a.stride, a.icount, a.vofs),
                            ix,
                        );
                    }
                    g => call!(
                        be,
                        draw_cached_vi16(g, a.vcount, a.stride, ptr(&r, a.i), a.icount, a.vofs)
                    ),
                }
                a.i.free();
            }
            op::DRAW_CACHED_KEPT16 => {
                let a: rec::DrawCachedKept16 = unsafe { r.body() };
                let geom = t.tr(a.geom);
                // SAFETY: the record's payload, and the live backend's function.
                let at = be.draw_cached_kept16.map(|f| unsafe {
                    f(
                        be.user,
                        geom,
                        a.vcount,
                        a.stride,
                        ptr(&r, a.i),
                        a.icount,
                        a.vofs,
                        a.list,
                    )
                });
                if let Some(at) = at.filter(|p| geom == 0 && !p.is_null()) {
                    // SAFETY: the backend's list, of `icount` indices, until the next frame's.
                    let i = unsafe { std::slice::from_raw_parts(at.cast(), a.icount as usize) };
                    let d = (a.vcount, a.stride, a.icount, a.vofs);
                    self.plain(be, a.geom, TOPO_TRIANGLES, d, Indices::U16(i));
                }
                a.i.free();
            }
            op::DRAW_CACHED_RANGES => {
                let a: rec::DrawCachedRanges = unsafe { r.body() };
                call!(
                    be,
                    draw_cached_ranges(t.tr(a.geom), a.vcount, a.stride, ptr(&r, a.r), a.nranges)
                );
                a.r.free();
            }
            op::DRAW_CACHED_VI => {
                let a: rec::DrawCachedVi = unsafe { r.body() };
                match t.tr(a.geom) {
                    0 => {
                        let i = ptr::<u32>(&r, a.i);
                        let i = if i.is_null() {
                            &[][..]
                        } else {
                            // SAFETY: the record's payload, `a.i.len()` bytes of u32s
                            // (16-byte aligned inline, or a heap block).
                            unsafe { std::slice::from_raw_parts(i, a.i.len() as usize / 4) }
                        };
                        let d = (a.vcount, a.stride, a.icount, a.vofs);
                        self.plain(be, a.geom, a.topo, d, Indices::U32(i));
                    }
                    g => call!(
                        be,
                        draw_cached_vi(
                            a.topo,
                            g,
                            a.vcount,
                            a.stride,
                            ptr(&r, a.i),
                            a.icount,
                            a.vofs
                        )
                    ),
                }
                a.i.free();
            }
            op::DRAW_CACHED => {
                let a: rec::DrawCached = unsafe { r.body() };
                match t.tr(a.geom) {
                    0 => {
                        let d = (a.vcount, a.stride, a.icount, 0);
                        self.plain(be, a.geom, a.topo, d, Indices::Own);
                    }
                    g => call!(be, draw_cached(a.topo, g, a.vcount, a.stride, a.icount)),
                }
            }
            op::DRAW => {
                let a: rec::Draw = unsafe { r.body() };
                call!(
                    be,
                    draw(
                        a.topo,
                        ptr(&r, a.v),
                        a.vcount,
                        a.stride,
                        ptr(&r, a.i),
                        a.icount
                    )
                );
                a.v.free();
                a.i.free();
            }
            op::BIND_TEX | op::BIND_VTEX => self.bind_tex(env, r),
            op::VS_DELTA => {
                let a: rec::Delta = unsafe { r.body() };
                let src = r.ptr(a.data);
                if !self.vs_block.is_empty()
                    && a.bytes as usize <= self.vs_block.len()
                    && !src.is_null()
                {
                    // SAFETY: `hi - lo` payload bytes; lo < hi <= bytes <= the block's length
                    // (checked on the render thread).
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            src,
                            self.vs_block.as_mut_ptr().add(a.lo as usize),
                            a.data.len() as usize,
                        );
                    }
                }
                let blk = if self.vs_block.is_empty() {
                    std::ptr::null()
                } else {
                    self.vs_block.as_ptr().cast()
                };
                call!(be, bind_vs_constants(blk, a.bytes));
                a.data.free();
            }
            op::VS_CONST => {
                let a: rec::Const = unsafe { r.body() };
                let src = r.ptr(a.data);
                if a.bytes as usize > self.vs_block.len() {
                    self.vs_block = vec![0; a.bytes as usize];
                }
                if !src.is_null() {
                    // SAFETY: `bytes` payload bytes into a block at least that long.
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            src,
                            self.vs_block.as_mut_ptr(),
                            a.bytes as usize,
                        )
                    };
                }
                let blk = if src.is_null() {
                    std::ptr::null()
                } else {
                    self.vs_block.as_ptr().cast()
                };
                call!(be, bind_vs_constants(blk, a.bytes));
                a.data.free();
            }
            op::PS_CONST => {
                let a: rec::Const = unsafe { r.body() };
                call!(be, bind_ps_constants(ptr(&r, a.data), a.bytes));
                a.data.free();
            }
            op::BIND_PIPE => {
                let v: u32 = unsafe { r.body() };
                call!(be, bind_pipeline(t.tr(v)));
            }
            op::BIND_TARGETS => {
                let a: Targets = unsafe { r.body() };
                let mut s = [0u32; MAX_COLOR_TARGETS];
                for (d, &v) in s.iter_mut().zip(&a.s).take(a.count as usize) {
                    *d = t.tr(v);
                }
                call!(be, bind_targets(s.as_ptr(), a.count, t.tr(a.depth)));
            }
            op::VIEWPORT => {
                let [x, y, w, h]: [f32; 4] = unsafe { r.body() };
                call!(be, set_viewport(x, y, w, h));
            }
            op::SCISSOR => {
                let [x, y, w, h]: [u32; 4] = unsafe { r.body() };
                call!(be, set_scissor(x, y, w, h));
            }
            op::STENCIL_REF => {
                let v: u32 = unsafe { r.body() };
                call!(be, set_stencil_ref(v));
            }
            op::HALF_RATE => {
                let v: u32 = unsafe { r.body() };
                call!(be, set_half_rate(v));
            }
            op::VISIBILITY => {
                let [what, arg]: [u32; 2] = unsafe { r.body() };
                call!(be, visibility(what, arg));
            }
            op::DEPTH_BIAS => {
                let [u, f]: [f32; 2] = unsafe { r.body() };
                call!(be, set_depth_bias(u, f));
            }
            op::BLEND_COLOR => {
                let c: [f32; 4] = unsafe { r.body() };
                call!(be, set_blend_color(c.as_ptr()));
            }
            op::PRESENT => {
                let v: u32 = unsafe { r.body() };
                self.present(rx, env, r, v);
            }
            OP_PAD | op::GEOM_END => {}
            _ => self.cold(env, r),
        }
    }

    fn bind_tex(&self, env: &Env<'_>, r: Rec) {
        // SAFETY: pushed as a Tex body, its payload the mask's units.
        let a: rec::Tex = unsafe { r.body() };
        let n = a.mask.count_ones() as usize;
        let units: &[Unit] = if n == 0 {
            &[]
        } else {
            // SAFETY: `n` Units, inline (16-byte aligned) in the record.
            unsafe { std::slice::from_raw_parts(r.ptr(a.units).cast::<Unit>(), n) }
        };
        let mut tx = [0u32; MAX_TEXTURES];
        let mut sx = [SamplerDesc::default(); MAX_TEXTURES];
        let bits = (0..MAX_TEXTURES).filter(|&i| a.mask >> i & 1 != 0);
        for (i, u) in bits.zip(units) {
            tx[i] = env.table.tr(u.t);
            sx[i] = u.s;
        }
        if r.op == op::BIND_TEX {
            call!(env.be, bind_textures(tx.as_ptr(), sx.as_ptr(), a.mask));
        } else {
            call!(
                env.be,
                bind_vertex_textures(tx.as_ptr(), sx.as_ptr(), a.mask)
            );
        }
    }

    fn present(&mut self, rx: &Consumer<'_>, env: &Env<'_>, r: Rec, surface: u32) {
        let cfg = (env.pace_cfg)();
        if let Some(at) = self
            .pacer
            .decide(cfg, (env.now_us)(), surface, || rx.more_behind(r))
        {
            wait_until(env.now_us, at);
            if let Some(line) = self.pacer.presented(cfg, (env.now_us)()) {
                eprintln!("{line}");
            }
        }
        call!(env.be, present(env.table.tr(surface)));
        rx.presented();
    }

    /// Creates, releases, uploads, clears, blits: everything not per draw.
    #[cold]
    #[inline(never)]
    fn cold(&mut self, env: &Env<'_>, r: Rec) {
        let (be, t) = (env.be, env.table);
        // SAFETY (every `body` below): each op's record was pushed with the body type read.
        match r.op {
            op::TEX_CREATE => {
                let a: rec::TexCreate = unsafe { r.body() };
                let h = call!(
                    be,
                    texture_create(a.fmt, a.w, a.h, a.mips, a.faces, a.remap, a.rsx_fmt)
                );
                t.set(a.v, h);
                t.set_failed(a.v, h == 0);
            }
            op::TEX_UPLOAD => {
                let a: rec::TexUpload = unsafe { r.body() };
                call!(
                    be,
                    texture_upload(
                        t.tr(a.v),
                        a.face,
                        a.mip,
                        a.w,
                        a.h,
                        ptr(&r, a.data),
                        a.row_bytes,
                        a.rows
                    )
                );
                a.data.free();
            }
            op::TEX_MAPS => {
                let a: rec::TexMaps = unsafe { r.body() };
                let m = a.m.map(|v| t.tr(v));
                call!(be, texture_maps(t.tr(a.v), m.as_ptr()));
            }
            op::TEX_RELEASE => {
                let v: u32 = unsafe { r.body() };
                call!(be, texture_release(t.tr(v)));
                t.set(v, 0);
                t.set_failed(v, false);
            }
            op::COLOR_CREATE => {
                let a: rec::ColorCreate = unsafe { r.body() };
                t.set(
                    a.v,
                    call!(
                        be,
                        color_target_create(a.fmt, a.w, a.h, ptr(&r, a.seed), a.seed_row)
                    ),
                );
                a.seed.free();
            }
            op::COLOR_RELEASE => {
                let v: u32 = unsafe { r.body() };
                call!(be, color_target_release(t.tr(v)));
                t.set(v, 0);
            }
            op::VIEW => {
                let a: rec::View = unsafe { r.body() };
                t.set(
                    a.v,
                    call!(be, surface_view(t.tr(a.surface), a.remap, a.rsx_format)),
                );
            }
            op::DEPTH_CREATE => {
                let [v, w, h]: [u32; 3] = unsafe { r.body() };
                t.set(v, call!(be, depth_target_create(w, h)));
            }
            op::DEPTH_RELEASE => {
                let v: u32 = unsafe { r.body() };
                call!(be, depth_target_release(t.tr(v)));
                t.set(v, 0);
            }
            op::DSNAP => {
                let a: rec::Snap = unsafe { r.body() };
                t.set(a.v, call!(be, depth_snapshot(t.tr(a.target), a.w, a.h)));
            }
            op::DSNAP_SIZED => {
                let a: rec::Snap = unsafe { r.body() };
                t.set(
                    a.v,
                    call!(
                        be,
                        depth_snapshot_sized(t.tr(a.target), a.w, a.h, a.tw, a.th)
                    ),
                );
            }
            op::CSNAP => {
                let a: rec::Snap = unsafe { r.body() };
                t.set(a.v, call!(be, color_snapshot(t.tr(a.target), a.w, a.h)));
            }
            op::BLIT => {
                let a: rec::Blit = unsafe { r.body() };
                let [sx, sy, sw, sh] = a.s;
                let [dx, dy, dw, dh] = a.d;
                let ok: c_int = call!(
                    be,
                    blit(t.tr(a.src), sx, sy, sw, sh, t.tr(a.dst), dx, dy, dw, dh)
                );
                if ok == 0 {
                    env.stats.blit_fails.fetch_add(1, Relaxed);
                }
            }
            op::PIPE_CREATE => {
                let a: rec::Pipe = unsafe { r.body() };
                let [vs, ps, inp, vp, fp, rs, layout] = pipe_ptrs(&r, &a);
                // The record's copies (16-byte aligned in the ring), alive until freed below.
                prog_tls::set([inp, vp, fp]);
                let h = call!(
                    be,
                    pipeline_create(
                        vs.cast(),
                        ps.cast(),
                        rs.cast(),
                        layout.cast(),
                        a.stride,
                        a.rt_fmt,
                        a.rt_count
                    )
                );
                prog_tls::set([std::ptr::null(); 3]);
                t.set(a.v, h);
                for b in [a.vs, a.ps, a.inp, a.vp, a.fp, a.rs, a.layout] {
                    b.free();
                }
            }
            op::PIPE_RELEASE => {
                let v: u32 = unsafe { r.body() };
                call!(be, pipeline_release(t.tr(v)));
                t.set(v, 0);
            }
            op::CLEAR_COLOR => {
                let a: rec::ClearColor = unsafe { r.body() };
                call!(be, clear_color(t.tr(a.v), a.rgba.as_ptr()));
            }
            op::CLEAR_DS => {
                let a: rec::ClearDs = unsafe { r.body() };
                call!(
                    be,
                    clear_depth_stencil(t.tr(a.v), a.flags, a.depth, a.stencil)
                );
            }
            op::PUT_SCENE => {
                let [colour, depth, w, h]: [u32; 4] = unsafe { r.body() };
                call!(be, put_scene(t.tr(colour), t.tr(depth), w, h));
            }
            op::GEOM_UPLOAD => {
                let a: rec::Geom = unsafe { r.body() };
                let h = call!(
                    be,
                    geom_upload(
                        ptr::<c_void>(&r, a.vtx),
                        a.vtx.len(),
                        ptr(&r, a.idx),
                        a.idx.len()
                    )
                );
                t.set(a.v, h);
                t.set_failed(a.v, h == 0);
                t.set_done(a.v, a.seq);
                if h == 0 && !a.vtx.is_empty() {
                    // Refused (the GPU geometry heap is full): keep the bytes, so draws queued
                    // behind it still draw until the engine sees `geom_failed`.
                    let vtx = a.vtx.take().unwrap_or_else(|| {
                        // SAFETY: the record's inline payload, `len` bytes.
                        unsafe { std::slice::from_raw_parts(r.ptr(a.vtx), a.vtx.len() as usize) }
                            .into()
                    });
                    let idx = r.ptr(a.idx);
                    let idx = if idx.is_null() {
                        &[][..]
                    } else {
                        // SAFETY: the record's payload, `len` bytes.
                        unsafe { std::slice::from_raw_parts(idx, a.idx.len() as usize) }
                    };
                    self.fallback.put(a.v, vtx, idx);
                } else {
                    a.vtx.free();
                }
                a.idx.free();
            }
            op::GEOM_RELEASE => {
                let v: u32 = unsafe { r.body() };
                match t.tr(v) {
                    0 => {}
                    g => call!(be, geom_release(g)),
                }
                self.fallback.drop_v(v);
                t.set(v, 0);
                t.set_failed(v, false);
            }
            op::GEOM_RESET => {
                self.fallback.clear();
                call!(be, geom_reset());
            }
            op::SUBMIT => {
                let reason: u32 = unsafe { r.body() };
                call!(be, submit_and_wait(reason));
            }
            _ => {}
        }
    }
}

/// Sleep, then spin, until `at` on the `now` clock. Elsewhere than on Windows and Android, sleep to
/// 1.5 ms before, yield to 0.3 ms before, spin the rest.
///
/// On Windows 11 a sleep of 1 to 8 ms ends about 0.3 ms late, one in ten 0.5 ms and one in a
/// hundred 0.6 to 0.7 ms (measured on a 5900X, idle and beside a game; the length hardly
/// matters). One of a fraction of a millisecond is less exact still, so the last is spun.
pub fn wait_until(now: &dyn Fn() -> u64, at: u64) {
    use std::time::Duration;
    /// How early to wake, and the shortest wait worth a sleep.
    const EARLY: (u64, u64) = if cfg!(windows) {
        (700, 1_200)
    } else {
        (250, 400)
    };
    loop {
        let t = now();
        if t >= at {
            return;
        }
        let left = at - t;
        if cfg!(any(windows, target_os = "android")) {
            if left > EARLY.1 {
                std::thread::sleep(Duration::from_micros(left - EARLY.0));
                continue;
            }
        } else if left > 2_000 {
            std::thread::sleep(Duration::from_micros(left - 1_500));
            continue;
        } else if left > 300 {
            std::thread::yield_now();
            continue;
        }
        std::hint::spin_loop();
    }
}

#[cfg(test)]
mod tests {
    use super::super::ring::Shared;
    use super::*;

    /// A pipeline create is queued like any create: on a ring no worker drains, the push
    /// returns at once (the round 6 port drained the ring here, seconds at Android startup)
    /// and the record carries every argument's bytes, the program record's empty parts null.
    #[test]
    fn pipeline_create_queues_without_a_drain() {
        let sh = Shared::new(64 << 10).unwrap();
        let (mut tx, mut rx) = sh.split();
        let (inp, vp, rs, layout) = ([1u8; 24], [2u8; 40], [3u8; 96], [4u8; 72]);
        for v in 1..=100u32 {
            PipeSrc {
                vs: b"vs\0",
                ps: b"ps text\0",
                inp: &inp,
                vp: &vp,
                fp: &[],
                rs: &rs,
                layout: &layout,
                stride: 32,
                rt_fmt: 5,
                rt_count: 1,
            }
            .push(&mut tx, v, false);
        }
        tx.publish();
        let mut n = 0u32;
        while let Some(r) = rx.peek() {
            if r.op != OP_PAD {
                assert_eq!(r.op, op::PIPE_CREATE);
                // SAFETY: pushed as rec::Pipe.
                let a: rec::Pipe = unsafe { r.body() };
                n += 1;
                assert_eq!((a.v, a.stride, a.rt_fmt, a.rt_count), (n, 32, 5, 1));
                let p = pipe_ptrs(&r, &a);
                let at = |i: usize, len: usize| {
                    // SAFETY: the payload's bytes.
                    unsafe { std::slice::from_raw_parts(p[i], len) }.to_vec()
                };
                assert_eq!(at(0, 3), b"vs\0");
                assert_eq!(at(1, 8), b"ps text\0");
                assert_eq!((at(2, 24), at(3, 40)), (inp.to_vec(), vp.to_vec()));
                assert!(p[4].is_null(), "no fragment program bytes");
                assert_eq!((at(5, 96), at(6, 72)), (rs.to_vec(), layout.to_vec()));
            }
            rx.advance(r);
        }
        assert_eq!(n, 100);
    }

    /// Each turn takes the geometry thread's records up to its end and no further, wherever they
    /// come in time, among the render thread's own.
    #[test]
    fn turns_keep_the_order_of_the_draws() {
        use std::cell::RefCell;
        unsafe extern "C" fn note(
            user: *mut c_void,
            _: Enum,
            _: *const c_void,
            vertices: u32,
            _: u32,
            _: *const u32,
            _: u32,
        ) {
            // SAFETY: the test's list.
            unsafe { &*user.cast::<RefCell<Vec<u32>>>() }
                .borrow_mut()
                .push(vertices);
        }
        fn draw(tx: &mut super::super::ring::Producer<'_>, n: u32) {
            tx.push_with(
                op::DRAW,
                [&[][..], &[][..]],
                |[v, i]| rec::Draw {
                    topo: 4,
                    vcount: n,
                    stride: 0,
                    icount: 0,
                    v,
                    i,
                },
                false,
            );
        }
        let (a, b) = (
            Shared::new(64 << 10).unwrap(),
            Shared::new(64 << 10).unwrap(),
        );
        let ((mut tx, mut rx), (mut geom, mut geom_rx)) = (a.split(), b.split());
        let drawn = RefCell::new(Vec::<u32>::new());
        let be = Backend {
            user: (&raw const drawn).cast_mut().cast(),
            draw: Some(note),
            ..Backend::EMPTY
        };
        std::thread::scope(|s| {
            // Every third turn has two draws, and every fifth none.
            s.spawn(move || {
                for i in 0..500u32 {
                    for k in 0..[1, 2][usize::from(i % 3 == 0)] * u32::from(i % 5 != 0) {
                        draw(&mut geom, i * 4 + 1 + k);
                    }
                    geom.push(op::GEOM_END, 0u32, false);
                    if i % 7 == 0 {
                        std::thread::sleep(std::time::Duration::from_micros(30));
                        geom.publish();
                    }
                }
                geom.publish();
            });
            for i in 0..500u32 {
                draw(&mut tx, i * 4);
                tx.push(op::GEOM_TURN, 0u32, false);
            }
            tx.publish();
            tx.quit_and_wake();
            let env = Env {
                be: &be,
                table: &Table::new(),
                stats: &WorkerStats::default(),
                timed: false,
                now_us: &|| 0,
                pace_cfg: &|| unreachable!("nothing is presented"),
                spin: 100,
            };
            Replayer::new().run(&mut rx, Some(&mut geom_rx), &env);
        });
        let want: Vec<u32> = (0..500u32)
            .flat_map(|i| {
                let n = if i % 5 == 0 {
                    0
                } else {
                    1 + u32::from(i % 3 == 0)
                };
                (0..=n).map(move |k| i * 4 + k)
            })
            .collect();
        assert_eq!(drawn.into_inner(), want);
    }
}

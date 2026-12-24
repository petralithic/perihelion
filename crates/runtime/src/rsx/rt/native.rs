//! Ray tracing on plain Vulkan (Windows, Linux, Android, and MoltenVK with
//! `PH_RT_NATIVE=1`): no Metal interop, the backend's buffers are its own host-visible
//! `VkBuffer`s, mapped.
//!
//! The backend builds the capture variants and hands each scene draw to
//! [`State::capture_with`], with the same bookkeeping as Metal ([`super::capture`]). Capture is
//! in ray space here (world capture stays off). Once a frame's GPU work has finished, the
//! backend calls [`State::trace`]: the frame's triangles go into one `perihelion_rt` scene mesh
//! (the core's BVH), and the filed shadow rays are traced on the CPU against it with the core's
//! reference traversal, the same one `ph_rt_sw.hlsli` runs on the GPU (the next step moves the
//! trace there). A ray that hits anything clears its bit in its pixel's visibility word, as the
//! Metal kernel does.

use std::sync::atomic::{AtomicU32, Ordering};

use perihelion_rt::math::{Affine, V3};
use perihelion_rt::scene::{Materials, MeshData, MeshFlags, MeshKind, Scene, Settings, prepare};
use perihelion_rt::trace::{Ray, any};

use perihelion_rt::world::{NO_SLOT, PlanDraw};

use super::capture::{Captured, Draw, Frame, Room, SLOTS, XFORM_VERTS, occurrences};

/// The request buffer's header and per-ray bytes (as [`super::hlsl`]'s shaders file them:
/// origin and visibility word, end and bit).
const REQUEST_HEADER: usize = 16;
const REQUEST_BYTES: usize = 32;
/// Rays a CPU thread takes at a time.
const RAYS_PER_TASK: usize = 4096;

/// The byte offset of world mode's transform in a capture buffer of `cap_len` vertices (as the
/// capture shader computes it from [`State::xform_slot`]).
const fn xform_offset(cap_len: u32) -> u64 {
    ((cap_len.saturating_sub(XFORM_VERTS) as u64 * 12) + 15) & !15
}

/// The frame's captured draws within the encoded indices, for the world planner (as Metal's
/// world mode adds them): each copy its own key, all copies one group, its model slot its
/// place in the frame's draws.
fn world_draws(f: &Frame, encoded: u32) -> Vec<PlanDraw> {
    let slots: std::collections::HashMap<u32, u32> = f
        .draws
        .iter()
        .enumerate()
        .map(|(i, d)| (d.1, i as u32))
        .collect();
    occurrences(&f.draws, encoded)
        .filter(|(_, (_, tris, _, vc, _))| *tris > 0 && *vc > 0)
        .map(|((key, n), (start, tris, base, vc, material))| PlanDraw {
            key: key ^ u64::from(n).wrapping_mul(0x9e37_79b9_7f4a_7c15),
            group: key,
            vertex_first: base,
            vertex_count: vc,
            index_first: start,
            triangles: tris,
            slot: slots.get(&start).copied().unwrap_or(NO_SLOT),
            volatile: false,
            material,
        })
        .collect()
}

/// The backend's mapped buffers.
#[derive(Clone, Copy, Debug)]
struct Mapped {
    /// Capture: `cap_len` vertices of three floats.
    cap: *const f32,
    /// Requests: a u32 count, padding, then `req_cap` rays.
    req: *mut u8,
    req_cap: u32,
    /// Visibility: `vis_words` u32s.
    vis: *mut u32,
    vis_words: usize,
}

/// The native backend's state.
pub struct State {
    f: Frame,
    /// The capture buffer's vertices (the backend's buffer).
    cap_len: u32,
    /// The frame's index lists, one per frame in flight.
    idx: [Vec<u32>; SLOTS],
    slot: usize,
    mapped: Option<Mapped>,
    /// Words of the visibility buffer the next trace zeroes after its rays.
    clear: Option<(usize, usize)>,
    /// The frame's structure (one mesh rebuilt each trace) and the rays traced so far.
    scene: Scene,
    traces: u32,
    rays: u64,
    /// The finite triangles handed to the scene (kept for its allocation).
    solid: Vec<u32>,
    /// The GPU tracer, where the device has ray query ([`super::rq`]); the CPU traces without.
    gpu: Option<Box<super::rq::Tracer>>,
    /// Capture in object space for the GPU tracer's world mode ([`Self::start_world`]).
    world: bool,
}

impl Default for State {
    fn default() -> Self {
        Self {
            f: Frame::default(),
            cap_len: 0,
            idx: Default::default(),
            slot: 0,
            mapped: None,
            clear: None,
            scene: Scene::new(Settings::default()),
            traces: 0,
            rays: 0,
            solid: Vec::new(),
            gpu: None,
            world: false,
        }
    }
}

impl State {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// The backend's mapped buffers: capture (`cap_verts` vertices), requests (`req_cap` rays
    /// after the header) and visibility (`vis_bytes`). Null pointers capture without tracing.
    ///
    /// # Safety
    /// Each non-null pointer is mapped, host-coherent memory of at least the size given, live
    /// until the next call, and the GPU doesn't touch it while [`Self::trace`] runs.
    pub unsafe fn set_buffers(
        &mut self,
        cap: *const f32,
        cap_verts: u32,
        req: *mut u8,
        req_cap: u32,
        vis: *mut u32,
        vis_bytes: usize,
    ) {
        self.cap_len = cap_verts;
        self.mapped = (!cap.is_null() && !req.is_null() && !vis.is_null()).then_some(Mapped {
            cap,
            req,
            req_cap,
            vis,
            vis_words: vis_bytes / 4,
        });
    }

    /// Takes a scene draw's triangles (as [`super::metal::State::capture_with`]).
    pub fn capture_with(
        &mut self,
        vertex_count: u32,
        indices: Option<&[u32]>,
        strip: bool,
        depth: u32,
        material: u32,
        may_skip: bool,
    ) -> Option<Captured> {
        let list = &mut self.idx[self.slot];
        if list.len() < self.f.want_idxs as usize {
            list.resize(self.f.want_idxs as usize, 0);
        }
        // World mode: a kept mesh with an arena copy may skip its capture (as on Metal).
        let gpu = &self.gpu;
        let arena = |key: u64| gpu.as_ref().is_some_and(|g| g.arena_of(key));
        let room = Room {
            verts: self.cap_len.saturating_sub(XFORM_VERTS),
            idxs: u32::try_from(list.len()).unwrap_or(u32::MAX),
            world: self.world,
            arena: &arena,
        };
        let d = Draw {
            vertex_count,
            indices,
            strip,
            depth,
            material,
            may_skip,
        };
        self.f
            .capture(&d, &room, |start, len| list.get_mut(start..start + len))
    }

    /// Has the next [`Self::trace`] zero `len` bytes of the visibility buffer from `off` after
    /// its rays.
    pub fn set_clear(&mut self, off: usize, len: usize) {
        self.clear = Some((off, len));
        if let Some(g) = &mut self.gpu {
            g.set_clear(off as u64, len as u64);
        }
    }

    /// Traces on the GPU from now on (ray query).
    pub fn set_gpu(&mut self, t: super::rq::Tracer) {
        self.gpu = Some(Box::new(t));
    }

    /// Starts the GPU tracer's world mode: draws are captured in object space from now on.
    /// False without a GPU tracer or when its kernels can't be made.
    pub fn start_world(&mut self) -> bool {
        self.world = self.gpu.as_mut().is_some_and(|g| {
            g.start_world()
                .inspect_err(|e| eprintln!("[rt] native world structures: {e}"))
                .is_ok()
        });
        self.world
    }

    /// GPU milliseconds of building, shadow rays and GI rays read back since the last call
    /// (the GPU tracer's timestamps; zeros on the CPU tracer or without timestamps).
    pub fn take_gpu_ms(&mut self) -> [f32; 3] {
        self.gpu.as_mut().map_or([0.0; 3], |g| g.take_gpu_ms())
    }

    /// World mode's last frame's counts.
    #[must_use]
    pub fn world_stats(&self) -> Option<perihelion_rt::world::WorldStats> {
        self.gpu.as_ref().and_then(|g| g.world_stats())
    }

    /// Hands GI's buffers and constants to the GPU tracer (ray query only). `None` without one
    /// or when its pipeline can't be made.
    pub fn set_gi(&mut self, bufs: super::rq::GiBufs, params: super::gip::GiParams) -> Option<()> {
        self.gpu
            .as_mut()?
            .set_gi(bufs, params)
            .inspect_err(|e| eprintln!("[rt] GI: native: {e}"))
            .ok()
    }

    /// GI's prepare pass for `frame` (parity `parity`) is in the submit before the next trace.
    pub fn gi_frame(&mut self, frame: u32, parity: u32) {
        if let Some(g) = &mut self.gpu {
            g.gi_frame(frame, parity);
        }
    }

    /// Whether the GPU traces ([`Self::record_gpu`]) rather than the CPU ([`Self::trace`]).
    #[must_use]
    pub const fn gpu(&self) -> bool {
        self.gpu.is_some()
    }

    /// The backend's buffers for the GPU tracer (its own `VkBuffer`s).
    pub fn set_gpu_buffers(
        &mut self,
        cap: ash::vk::Buffer,
        req: ash::vk::Buffer,
        req_cap: u32,
        vis: ash::vk::Buffer,
        vis_bytes: u64,
    ) -> bool {
        self.gpu.as_mut().is_some_and(|g| {
            g.set_buffers(cap, req, req_cap, vis, vis_bytes);
            true
        })
    }

    /// Records the frame's trace on the GPU into `cmd` (ray query): the frame's captured
    /// triangles into fresh structures, the filed rays traced, the request count and the
    /// cleared range zeroed. Returns whether it traced.
    ///
    /// # Safety
    /// `cmd` is recording on the backend's queue, outside a render pass, after the frame's
    /// draws.
    pub unsafe fn record_gpu(&mut self, cmd: ash::vk::CommandBuffer) -> bool {
        self.f.note_encoded(self.f.idxs);
        let verts = self.f.verts.min(self.cap_len);
        let list = &self.idx[self.slot];
        let idxs = (self.f.encoded as usize).min(list.len());
        let Some(g) = &mut self.gpu else { return false };
        let traced = if self.world {
            g.add_uncaptured(&self.f.uncaptured);
            let draws = world_draws(&self.f, idxs as u32);
            let xoff = xform_offset(self.cap_len);
            // SAFETY: the caller's contract; the draws are this frame's, in its capture.
            unsafe { g.record_world(cmd, verts, &list[..idxs], &draws, xoff) }
        } else {
            // SAFETY: the caller's contract.
            unsafe { g.record(cmd, verts, &list[..idxs]) }
        };
        self.clear = None;
        if traced {
            self.traces += 1;
        }
        traced
    }

    /// Traces the rays filed since the last trace against the frame's captured triangles, on
    /// the CPU (the backend has waited for the GPU). Returns whether it traced (the backend
    /// then reads the results; there is nothing on the GPU to wait for).
    pub fn trace(&mut self, _wait: u64, _signal: u64) -> bool {
        self.f.note_encoded(self.f.idxs);
        let Some(m) = self.mapped else {
            return false;
        };
        self.build(m);
        // SAFETY: `set_buffers`' contract: the request buffer holds its header and `req_cap`
        // rays, and only this thread touches it now.
        let req = unsafe {
            std::slice::from_raw_parts_mut(
                m.req,
                REQUEST_HEADER + m.req_cap as usize * REQUEST_BYTES,
            )
        };
        let n = u32::from_le_bytes(req[..4].try_into().unwrap_or_default()).min(m.req_cap) as usize;
        // SAFETY: as above, for the visibility buffer; bits are cleared atomically, as rays of
        // different draws share a word.
        let vis = unsafe {
            std::slice::from_raw_parts(m.vis.cast::<AtomicU32>().cast_const(), m.vis_words)
        };
        let rays = &req[REQUEST_HEADER..REQUEST_HEADER + n * REQUEST_BYTES];
        let view = self.scene.gpu();
        let trace_some = |chunk: &[u8]| {
            for r in chunk.as_chunks::<REQUEST_BYTES>().0 {
                let f = |i: usize| f32::from_le_bytes([r[i], r[i + 1], r[i + 2], r[i + 3]]);
                let u = |i: usize| u32::from_le_bytes([r[i], r[i + 1], r[i + 2], r[i + 3]]);
                let o: V3 = [f(0), f(4), f(8)];
                let e: V3 = [f(16), f(20), f(24)];
                let (word, bit) = (u(12) as usize, u(28) & 31);
                let ray = Ray {
                    o,
                    tmin: 0.0,
                    d: [e[0] - o[0], e[1] - o[1], e[2] - o[2]],
                    tmax: 1.0,
                };
                if word < vis.len() && any(&view, &ray, 0xff) {
                    vis[word].fetch_and(!(1u32 << bit), Ordering::Relaxed);
                }
            }
        };
        if n > RAYS_PER_TASK {
            std::thread::scope(|s| {
                let trace_some = &trace_some;
                for chunk in rays.chunks(RAYS_PER_TASK * REQUEST_BYTES) {
                    s.spawn(move || trace_some(chunk));
                }
            });
        } else {
            trace_some(rays);
        }
        req[..4].fill(0);
        if let Some((off, len)) = self.clear.take() {
            let (a, b) = (off / 4, (off + len) / 4);
            for w in vis.get(a..b.min(vis.len())).unwrap_or_default() {
                w.store(0, Ordering::Relaxed);
            }
        }
        self.traces += 1;
        self.rays += n as u64;
        true
    }

    /// The frame's captured triangles, from the capture buffer and this frame's index list,
    /// as one rebuilt mesh with one instance.
    fn build(&mut self, m: Mapped) {
        self.scene.begin_frame();
        let verts = self.f.verts.min(self.cap_len) as usize;
        let idxs = (self.f.encoded as usize).min(self.idx[self.slot].len());
        if verts > 0 && idxs >= 3 {
            // SAFETY: `set_buffers`' contract: the capture buffer holds `cap_len` vertices.
            let pos = unsafe { std::slice::from_raw_parts(m.cap.cast::<V3>(), verts) };
            // Only triangles with three finite corners: the capture stores NaN for sky
            // vertices and for what it leaves out (fur shells), and an index out of range
            // (never expected) drops its triangle too.
            let ok = |i: u32| {
                pos.get(i as usize)
                    .is_some_and(|p| p.iter().all(|c| c.is_finite()))
            };
            let mut list = std::mem::take(&mut self.solid);
            list.clear();
            list.extend(
                self.idx[self.slot][..idxs - idxs % 3]
                    .as_chunks::<3>()
                    .0
                    .iter()
                    .filter(|t| t.iter().all(|&i| ok(i)))
                    .flatten(),
            );
            let data = MeshData {
                positions: pos,
                indices: Some(&list),
                uvs: None,
                materials: Materials::One(0),
            };
            let flags = MeshFlags {
                double_sided: true,
                ..MeshFlags::default()
            };
            if !list.is_empty() {
                let id = self
                    .scene
                    .insert(0, prepare(&data, MeshKind::Static, flags));
                self.scene.add_instance(id, Affine::IDENTITY, 0xff, 0);
            }
            self.solid = list;
        }
        self.scene.end_frame();
    }

    /// The slot (in vertices) where world-mode capture leaves the frame's transform.
    #[must_use]
    pub const fn xform_slot(&self) -> u32 {
        self.cap_len.saturating_sub(XFORM_VERTS)
    }

    /// This frame's captured triangles and draws, and the traces and rays so far.
    #[must_use]
    pub const fn counts(&self) -> (u32, usize, u32, u64) {
        (self.f.idxs / 3, self.f.draws.len(), self.traces, self.rays)
    }

    /// The frame has been handed to the GPU: the next one starts empty, in the next slot.
    pub fn end_frame(&mut self) {
        self.f.end();
        self.slot = (self.slot + 1) % SLOTS;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn captures_without_any_buffers_and_never_claims_a_trace() {
        let mut s = State::new();
        // SAFETY: null buffers: capture only.
        unsafe {
            s.set_buffers(
                std::ptr::null(),
                1 << 20,
                std::ptr::null_mut(),
                0,
                std::ptr::null_mut(),
                0,
            )
        };
        let c = s.capture_with(6, Some(&[0, 1, 2, 2, 1, 3]), false, 9, 0, false);
        assert_eq!(c.map(|c| (c.base, c.idx_end)), Some((0, 6)));
        assert_eq!(s.counts(), (2, 1, 0, 0));
        assert!(!s.trace(0, 0));
        s.end_frame();
        assert_eq!(s.counts().0, 0);
    }

    /// One captured quad at z = 5 in front of two rays: the one through it loses its bit, the
    /// one beside it keeps it, the request count is reset and the cleared range is zeroed.
    #[test]
    fn rays_through_captured_triangles_clear_their_bits() {
        let mut cap = vec![0f32; (XFORM_VERTS as usize + 8) * 3];
        let quad: [V3; 4] = [
            [-1.0, -1.0, 5.0],
            [1.0, -1.0, 5.0],
            [-1.0, 1.0, 5.0],
            [1.0, 1.0, 5.0],
        ];
        // Then a triangle the capture left out (a NaN corner, as for sky or a fur shell) across
        // the second ray: dropped, not traced.
        let nan = f32::NAN;
        let left_out: [V3; 3] = [[4.0, -1.0, 5.0], [6.0, -1.0, 5.0], [nan, nan, nan]];
        for (k, p) in quad.iter().chain(&left_out).enumerate() {
            cap[k * 3..k * 3 + 3].copy_from_slice(p);
        }
        let mut req = vec![0u8; REQUEST_HEADER + 2 * REQUEST_BYTES];
        let put = |req: &mut [u8], i: usize, o: V3, word: u32, e: V3, bit: u32| {
            let at = REQUEST_HEADER + i * REQUEST_BYTES;
            for (k, v) in o.iter().chain(&e).enumerate() {
                let off = at + if k < 3 { k * 4 } else { 16 + (k - 3) * 4 };
                req[off..off + 4].copy_from_slice(&v.to_le_bytes());
            }
            req[at + 12..at + 16].copy_from_slice(&word.to_le_bytes());
            req[at + 28..at + 32].copy_from_slice(&bit.to_le_bytes());
        };
        put(&mut req, 0, [0.0, 0.0, 0.0], 0, [0.0, 0.0, 10.0], 3);
        put(&mut req, 1, [5.0, 0.0, 0.0], 1, [5.0, 0.0, 10.0], 3);
        req[..4].copy_from_slice(&2u32.to_le_bytes());
        let mut vis = vec![0xffu32, 0xff, 7, 7];
        let mut s = State::new();
        // SAFETY: the vectors outlive the trace and are the sizes given.
        unsafe {
            s.set_buffers(
                cap.as_ptr(),
                (cap.len() / 3) as u32,
                req.as_mut_ptr(),
                2,
                vis.as_mut_ptr(),
                vis.len() * 4,
            );
        }
        assert!(
            s.capture_with(4, Some(&[0, 1, 2, 2, 1, 3]), false, 1, 0, false)
                .is_some()
        );
        let c = s.capture_with(3, None, false, 2, 0, false);
        assert_eq!(c.map(|c| c.base), Some(4));
        s.set_clear(8, 8);
        assert!(s.trace(0, 0));
        assert_eq!(vis, [0xff & !(1 << 3), 0xff, 0, 0]);
        assert_eq!(u32::from_le_bytes(req[..4].try_into().unwrap()), 0);
        assert_eq!(s.counts().2, 1);
    }

    /// More rays than one task takes, so the trace splits across threads: even rays pass
    /// through the quad and lose their bit, odd rays miss it and keep theirs.
    #[test]
    fn rays_split_across_threads_all_get_traced() {
        let n = 2 * RAYS_PER_TASK + 5;
        let mut cap = vec![0f32; (XFORM_VERTS as usize + 4) * 3];
        let quad: [V3; 4] = [
            [-1.0, -1.0, 5.0],
            [1.0, -1.0, 5.0],
            [-1.0, 1.0, 5.0],
            [1.0, 1.0, 5.0],
        ];
        for (k, p) in quad.iter().enumerate() {
            cap[k * 3..k * 3 + 3].copy_from_slice(p);
        }
        let mut req = vec![0u8; REQUEST_HEADER + n * REQUEST_BYTES];
        for i in 0..n {
            let x = if i % 2 == 0 { 0.0f32 } else { 5.0 };
            let at = REQUEST_HEADER + i * REQUEST_BYTES;
            for (k, v) in [x, 0.0, 0.0].iter().enumerate() {
                req[at + k * 4..at + k * 4 + 4].copy_from_slice(&v.to_le_bytes());
            }
            for (k, v) in [x, 0.0, 10.0].iter().enumerate() {
                req[at + 16 + k * 4..at + 20 + k * 4].copy_from_slice(&v.to_le_bytes());
            }
            req[at + 12..at + 16].copy_from_slice(&((i / 32) as u32).to_le_bytes());
            req[at + 28..at + 32].copy_from_slice(&((i % 32) as u32).to_le_bytes());
        }
        req[..4].copy_from_slice(&(n as u32).to_le_bytes());
        let mut vis = vec![u32::MAX; n.div_ceil(32)];
        let mut s = State::new();
        // SAFETY: the vectors outlive the trace and are the sizes given.
        unsafe {
            s.set_buffers(
                cap.as_ptr(),
                (cap.len() / 3) as u32,
                req.as_mut_ptr(),
                n as u32,
                vis.as_mut_ptr(),
                vis.len() * 4,
            );
        }
        assert!(
            s.capture_with(4, Some(&[0, 1, 2, 2, 1, 3]), false, 1, 0, false)
                .is_some()
        );
        assert!(s.trace(0, 0));
        for i in 0..n {
            let kept = vis[i / 32] >> (i % 32) & 1 == 1;
            assert_eq!(kept, i % 2 == 1, "ray {i}");
        }
        assert_eq!(s.counts().3, n as u64);
    }
}

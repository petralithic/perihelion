//! Per-object motion for motion blur: where each pixel of the scene was last frame.
//!
//! The RSX draws no velocity, and the game's vertex programs know only this frame's constants.
//! While a title's motion blur asks for it ([`set_wanted`]), the Vulkan backend gives every
//! opaque, depth-writing scene pipeline a twin ([`patch_vs`], [`patch_ps`]): its vertex program
//! runs a second time on last frame's constants for the same draw (`vp_pc`, a second block after
//! the first in the same uniform buffer) and hands both clip positions to the pixel program,
//! which writes how far its pixel moved into `rsx_velocity` (a storage buffer, binding
//! [`BINDING`]). Skinned characters move by their bone constants and the world by the camera's,
//! so both come out of the same comparison.
//!
//! Draws are matched across frames by a key the backend builds (the pipeline, the geometry
//! block, the vertex and index counts) plus how many draws had that key before it this frame,
//! so identical meshes drawn in the same order (a crowd of the same enemy) pair up in order.
//! A draw with no match, or whose constants did not change (or changed only in the camera's,
//! [`set_camera_constants`]), draws with its plain pipeline and writes nothing: its pixels keep
//! the camera's motion, which readers (TAA, blur) fall back to by reprojecting the depth buffer.
//!
//! Buffer layout ([`HEADER`] bytes, then one `u32` a pixel of the scene's target, row-major):
//! 0 width, 4 height, 8 frame count, 12 [`CURVED`] once this frame's first writer cleared the
//! pixels, 0 when the frame wrote none (1 was a format in half pixels). A pixel is `0xFFFF_FFFF` when nothing wrote it, else
//! [`pack`]: depth in the top 16 bits, so `InterlockedMin` keeps the nearest fragment (the RSX's
//! LESS and LEQUAL depth tests), then x and y motion, each 128 plus 16 times its root, with its
//! sign (2 to 254): steps of 1/256 pixel for what barely moves, half a pixel at 16 and one at 62,
//! where a blur or an upscaler no longer sees the difference.
//!
//! Mesh replacements (Aphelion's mesh packs, wind) change a draw's vertices, not its
//! constants: the twin runs the replaced vertices through both frames' constants, so a replaced
//! mesh gets its previous position from last frame's transform of the same replaced vertices.
//! Animation that moves vertices themselves (wind sway written into the vertex data) shows no
//! velocity of its own, only its transform's.

use std::collections::HashMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

/// The storage buffer's binding in the backend's descriptor set (`RSX_SPIRV_TEXTURE_BINDING` +
/// 57; the frame inputs take 59 up).
pub const BINDING: u32 = 73;
/// Header bytes before the pixels.
pub const HEADER: u32 = 16;
/// The header's word for pixels as [`pack`] writes them.
pub const CURVED: u32 = 2;
/// A pixel nothing wrote.
pub const EMPTY: u32 = u32::MAX;
/// The engine's vertex constant block: 512 constants, then the viewport transform.
pub const BLOCK: u32 = (512 + 2) * 16;
/// The previous frame's constants the twin reads after the reordered block (`vp_pc`).
pub const PREV_BYTES: u32 = 512 * 16;

/// The constant block as the Vulkan backend reorders it (transform first, `vk_vp_xf_first`):
/// the twin needs this shape.
const XF_DECL: &str = "    float4 vp_posscale;\n    float4 vp_posoffset;\n    float4 vp_c[512];\n";
const BODY_START: &str = "    float4 cc[2]; cc[0] = (float4)0; cc[1] = (float4)0;\n";
const BODY_END: &str = "    VSOutput Out;\n";
const VS_OUT_LAST: &str = "    float4 t8:TEXCOORD8; float4 t9:TEXCOORD9;\n";
const VS_RETURN: &str = "    return Out;\n";
const VARYINGS: &str = "    float4 rsx_vcur:TEXCOORD10; float4 rsx_vprev:TEXCOORD11;\n";

static WANTED: AtomicBool = AtomicBool::new(false);
/// The camera's vertex constants (bit `n`: `c[n]`, for `c0` to `c63`), [`set_camera_constants`].
static CAMERA: AtomicU64 = AtomicU64::new(0);

/// A title's vertex constants that only the camera changes (its view-projection rows, the eye
/// position): bit `n` is `c[n]`. A draw whose constants changed only there moved only with the
/// camera, which a reader's reprojection from the depth buffer already gives exactly, so it keeps
/// its plain pipeline and writes nothing (no twin, no atomics, no pass break for it). Relaxed:
/// a mask read once a draw, publishing nothing else.
pub fn set_camera_constants(mask: u64) {
    CAMERA.store(mask, Ordering::Relaxed);
}

/// Whether `prev` and `cur` (constant rows of 16 bytes) differ only in the rows `camera` marks.
/// Bytes after the last whole row belong to no camera row, so they must match.
fn camera_only(prev: &[u8], cur: &[u8], camera: u64) -> bool {
    let (p_rows, p_tail) = prev.as_chunks::<16>();
    let (c_rows, c_tail) = cur.as_chunks::<16>();
    camera != 0
        && prev.len() == cur.len()
        && p_tail == c_tail
        && p_rows
            .iter()
            .zip(c_rows)
            .enumerate()
            .all(|(n, (p, c))| p == c || (n < 64 && camera >> n & 1 != 0))
}

/// A title's motion blur wants per-object motion (from the next pipeline and draw on).
/// Relaxed: a switch read once a draw, publishing nothing else.
pub fn set_wanted(on: bool) {
    WANTED.store(on, Ordering::Relaxed);
}

#[must_use]
pub fn wanted() -> bool {
    WANTED.load(Ordering::Relaxed)
}

/// One past the highest constant the vertex program reads (512 when it indexes them by an
/// address register): the bytes of `vp_c` worth keeping for next frame are this times 16.
#[must_use]
pub fn constants_read(vs: &str) -> u32 {
    let mut top = 0u32;
    let mut rest = vs;
    while let Some(i) = rest.find("vp_c[") {
        let after = &rest[i + 5..];
        let digits: String = after.chars().take_while(char::is_ascii_digit).collect();
        if digits.is_empty() {
            // The declaration (`vp_c[512]` is digits too) or a relative index.
            return 512;
        }
        let n: u32 = digits.parse().unwrap_or(512);
        if n >= 512 {
            // `vp_c[512];`, the declaration: not a read.
            rest = &after[digits.len()..];
            continue;
        }
        top = top.max(n + 1);
        rest = &after[digits.len()..];
    }
    top
}

/// The velocity twin of a decompiled vertex program (`rsx_vp_decompile`, its constant block
/// reordered by the Vulkan backend): the program's body runs again on `vp_pc`, last frame's
/// constants, and both clip positions go out as `rsx_vcur` and `rsx_vprev` (TEXCOORD10 and 11,
/// after every varying the game's programs use). `None` when the text isn't in that shape.
#[must_use]
pub fn patch_vs(vs: &str) -> Option<String> {
    if vs.contains("rsx_vprev") || vs.matches(XF_DECL).count() != 1 {
        return None;
    }
    let b0 = vs.find(BODY_START)? + BODY_START.len();
    let b1 = b0 + vs[b0..].find(BODY_END)?;
    let ret = vs.rfind(VS_RETURN)?;
    let out_last = vs.find(VS_OUT_LAST)? + VS_OUT_LAST.len();
    if ret < b1 || out_last > b0 {
        return None;
    }
    let body = vs[b0..b1].replace("vp_c[", "vp_pc[");
    let mut tail = String::with_capacity(body.len() + 512);
    tail.push_str("    Out.rsx_vcur = _hpos;\n    {\n");
    tail.push_str("        [unroll] for (int _vi=0;_vi<32;_vi++) r[_vi]=(float4)0;\n");
    tail.push_str("        [unroll] for (int _vj=0;_vj<16;_vj++) o[_vj]=float4(0,0,0,1);\n");
    tail.push_str("        a0 = (int4)0; a1 = (int4)0; cc[0] = (float4)0; cc[1] = (float4)0;\n");
    tail.push_str(&body);
    tail.push_str("    }\n    float4 _vpp = o[0];\n");
    tail.push_str(
        "    Out.rsx_vprev = float4(_vpp.xyz * vp_posscale.xyz + _vpp.w * vp_posoffset.xyz, _vpp.w);\n",
    );
    let decl = vs.find(XF_DECL)? + XF_DECL.len();
    let mut s = String::with_capacity(vs.len() + tail.len() + 128);
    s.push_str(&vs[..out_last]);
    s.push_str(VARYINGS);
    s.push_str(&vs[out_last..decl]);
    s.push_str("    float4 vp_pc[512];\n");
    s.push_str(&vs[decl..ret]);
    s.push_str(&tail);
    s.push_str(&vs[ret..]);
    Some(s)
}

const PS_HELPER: &str = "[[vk::binding(73, 0)]] RWByteAddressBuffer rsx_velocity;
// Where this pixel was last frame (rsx::velocity): the nearest fragment's motion.
void rsx_vel_store(float4 pos, float2 n, float4 prev, float2 d) {
    if (!(prev.w > 0.0) || !(abs(d.x) > 1e-9) || !(abs(d.y) > 1e-9)) return;
    uint vw = rsx_velocity.Load(0u), vh = rsx_velocity.Load(4u);
    uint2 p = uint2(pos.xy);
    if (rsx_velocity.Load(12u) == 0u || p.x >= vw || p.y >= vh) return;
    float2 v = (n - prev.xy / prev.w) / d;
    uint2 q = uint2(clamp(round(sign(v) * sqrt(abs(v)) * 16.0) + 128.0, 2.0, 254.0));
    uint packed = (uint(saturate(pos.z) * 65535.0) << 16) | (q.x << 8) | q.y;
    uint was;
    uint at = 16u + (p.y * vw + p.x) * 4u;
    // Within a frame a pixel only ever gets nearer (the clear, then minima): when what it holds
    // is already as near, the atomic would change nothing, so skip it (a plain load is far
    // cheaper than a device atomic; a stale load only ever reads a larger value, which atomics).
    if (packed < rsx_velocity.Load(at)) rsx_velocity.InterlockedMin(at, packed, was);
}
";
const PS_PROLOGUE: &str = "    float2 _rv_n = input.rsx_vcur.xy / input.rsx_vcur.w;
    float2 _rv_d = float2(ddx_fine(_rv_n.x), ddy_fine(_rv_n.y));
";
const PS_STORE: &str = "    rsx_vel_store(input.position, _rv_n, input.rsx_vprev, _rv_d);\n";

/// The velocity twin of a pixel program: it takes `rsx_vcur` and `rsx_vprev` (declaring
/// TEXCOORD8 and 9 first when it didn't, so the locations match the vertex program's) and,
/// before its last return, writes its pixel's motion. A program that never discards takes
/// `[earlydepthstencil]`: a pixel program that stores to memory otherwise runs its depth test
/// after itself, so every covered fragment of a moving draw, hidden ones too, ran the whole
/// material program (and on tile-based GPUs it loses hidden-surface removal). Early tests change
/// nothing for it: no discard and no depth output, so its depth test and write come out the
/// same, and a fragment that passes is the nearest so far, as `InterlockedMin` keeps. A program
/// that discards keeps late tests (an early depth write would land where it discards). `None`
/// for a program not in the
/// decompiler's shape, one that exports depth (its fragment's depth isn't the one stored), or
/// one already patched.
#[must_use]
pub fn patch_ps(ps: &str) -> Option<String> {
    if ps.contains("rsx_velocity") || ps.contains("_out.d =") || ps.contains("SV_Depth") {
        return None;
    }
    let st = ps.find("struct PSInput {\n")?;
    let st_end = st + ps[st..].find("};\n")?;
    let sig = ps.find("main(PSInput input)")?;
    let sig_line = ps[..sig].rfind('\n').map_or(0, |i| i + 1);
    let body = sig + ps[sig..].find("{\n")? + 2;
    let ret = ps.rfind("\n    return ")? + 1;
    if !(st_end < sig_line && body <= ret) {
        return None;
    }
    let mut fields = String::new();
    if !ps[st..st_end].contains("TEXCOORD9") {
        if ps[st..st_end].contains("TEXCOORD8") {
            return None;
        }
        fields.push_str("    float4 tc8:TEXCOORD8; float4 tc9:TEXCOORD9;\n");
    }
    fields.push_str(VARYINGS);
    // A system value (the face flag) may follow the varyings: it takes no location. Clip distances
    // do, and follow in the vertex program.
    let at = ps[st..st_end]
        .find("    float4 rsx_clip0:")
        .map_or(st_end, |i| st + i);
    let mut s = String::with_capacity(ps.len() + 1024);
    s.push_str(&ps[..at]);
    s.push_str(&fields);
    s.push_str(&ps[at..sig_line]);
    s.push_str(PS_HELPER);
    if !ps.contains("discard") && !ps.contains("clip(") {
        s.push_str("[earlydepthstencil]\n");
    }
    s.push_str(&ps[sig_line..body]);
    s.push_str(PS_PROLOGUE);
    s.push_str(&ps[body..ret]);
    s.push_str(PS_STORE);
    s.push_str(&ps[ret..]);
    Some(s)
}

/// A pixel's packed value, as the pixel program writes it: `depth` 0..1, motion in pixels of
/// the target (clamped to ±62, so no value is ever [`EMPTY`]).
#[must_use]
pub fn pack(depth: f32, vx: f32, vy: f32) -> u32 {
    let q = |v: f32| ((v.abs().sqrt() * 16.0).copysign(v).round() + 128.0).clamp(2.0, 254.0) as u32;
    let z = (depth.clamp(0.0, 1.0) * 65535.0) as u32;
    (z << 16) | (q(vx) << 8) | q(vy)
}

/// A packed pixel's depth and motion in pixels, `None` when nothing wrote it.
#[must_use]
pub fn unpack(p: u32) -> Option<(f32, f32, f32)> {
    if p == EMPTY {
        return None;
    }
    let d = (p >> 16) as f32 / 65535.0;
    let v = |b: u32| {
        let q = (b & 0xFF) as f32 - 128.0;
        q * q.abs() / 256.0
    };
    Some((d, v(p >> 8), v(p)))
}

/// What the backend does before a draw that reads the buffer ([`History::read_needs`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Read {
    /// Already ordered this frame.
    Nothing = 0,
    /// Writers drew this frame: a barrier between their stores and this read.
    Barrier = 1,
    /// Nothing wrote this frame: mark the header invalid (its pixels are an older frame's).
    Invalidate = 2,
}

/// What a twin's write needs first ([`History::write_needs`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Write {
    Nothing = 0,
    First = 1,
    Barrier = 2,
}

/// The per-frame bookkeeping (one, on the render thread).
#[derive(Debug, Default)]
pub struct History {
    /// This frame's and last frame's constants by draw key, as (offset, bytes) into their arena.
    cur: HashMap<u64, (usize, usize)>,
    prev: HashMap<u64, (usize, usize)>,
    cur_bytes: Vec<u8>,
    prev_bytes: Vec<u8>,
    /// Draws seen this frame per key (the occurrence makes the full key).
    seen: HashMap<u64, u32>,
    /// The buffer's size now, and the largest scene target this frame drew into.
    dims: (u32, u32),
    want: (u32, u32),
    /// This frame: a writer cleared the buffer; twins wrote since the last barrier before a
    /// reader; a reader drew since the last barrier before a writer; a reader was told the
    /// header is invalid (no writer yet).
    cleared: bool,
    pending: bool,
    read_since: bool,
    invalidated: bool,
    pub frame: u32,
    /// Draws drawn with their twin, all time (the log).
    pub twin_draws: u64,
}

impl History {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Forget every draw (a replay starting its loop again, or the setting turned off).
    pub fn reset(&mut self) {
        self.cur.clear();
        self.prev.clear();
        self.cur_bytes.clear();
        self.prev_bytes.clear();
        self.seen.clear();
        self.cleared = false;
        self.pending = false;
        self.read_since = false;
        self.invalidated = false;
    }

    /// The frame was presented: this frame's constants become last frame's. Returns the size
    /// the buffer must take before the next frame's first writer, when it changes.
    pub fn presented(&mut self) -> Option<(u32, u32)> {
        std::mem::swap(&mut self.cur, &mut self.prev);
        std::mem::swap(&mut self.cur_bytes, &mut self.prev_bytes);
        self.cur.clear();
        self.cur_bytes.clear();
        self.seen.clear();
        self.cleared = false;
        self.pending = false;
        self.read_since = false;
        self.invalidated = false;
        self.frame = self.frame.wrapping_add(1);
        let want = std::mem::take(&mut self.want);
        if want.0 * want.1 > 0 && want != self.dims {
            self.dims = want;
            // Pixels from another size would land in the wrong places.
            self.prev.clear();
            self.prev_bytes.clear();
            return Some(want);
        }
        None
    }

    /// The buffer now has `dims` (the backend made it).
    pub const fn sized(&mut self, dims: (u32, u32)) {
        self.dims = dims;
    }

    #[must_use]
    pub const fn dims(&self) -> (u32, u32) {
        self.dims
    }

    /// A scene draw with a twin: `key` names it, `block` is the engine's constant block (`vp_c`
    /// from 0), `top` how many constants its program reads, and `w`, `h` its target. Keeps its
    /// constants for next frame and returns last frame's when the twin should draw it: it was
    /// drawn last frame, its constants changed, and its target is the buffer's size.
    pub fn draw(&mut self, key: u64, block: &[u8], top: u32, w: u32, h: u32) -> Option<&[u8]> {
        if w * h > self.want.0 * self.want.1 {
            self.want = (w, h);
        }
        let n = self.seen.entry(key).or_insert(0);
        let full = mix(key, u64::from(*n));
        *n += 1;
        let len = (top.min(512) as usize * 16).min(block.len());
        let cur = &block[..len];
        let at = self.cur_bytes.len();
        self.cur_bytes.extend_from_slice(cur);
        self.cur.insert(full, (at, len));
        if (w, h) != self.dims {
            return None;
        }
        let &(po, pl) = self.prev.get(&full)?;
        let prev = &self.prev_bytes[po..po + pl];
        if pl == len && (prev == cur || camera_only(prev, cur, CAMERA.load(Ordering::Relaxed))) {
            return None;
        }
        self.twin_draws += 1;
        Some(prev)
    }

    /// A twin is about to draw: what the backend records first. [`Write::First`]: the frame's
    /// first, so it clears the pixels and writes the header, between barriers (reads so far,
    /// this frame's or last frame's, go before the clear; the clear before the draw);
    /// [`Write::Barrier`]: a reader drew since the last barrier, so its reads go before this
    /// write; else nothing. Changes nothing: [`Self::wrote`] does, once that is recorded.
    #[must_use]
    pub const fn write_needs(&self) -> Write {
        if !self.cleared {
            Write::First
        } else if self.read_since {
            Write::Barrier
        } else {
            Write::Nothing
        }
    }

    /// The twin's draw goes ahead, after what [`Self::write_needs`] asked was recorded.
    pub const fn wrote(&mut self) {
        self.cleared = true;
        self.pending = true;
        self.read_since = false;
    }

    /// A program that reads the buffer is about to draw: a barrier after the twins that wrote
    /// since the last one (several readers a frame, twins between them), or, before any twin
    /// this frame, the header marked invalid once. Changes nothing: [`Self::did_read`] does.
    #[must_use]
    pub const fn read_needs(&self) -> Read {
        if !self.cleared {
            if self.invalidated {
                Read::Nothing
            } else {
                Read::Invalidate
            }
        } else if self.pending {
            Read::Barrier
        } else {
            Read::Nothing
        }
    }

    /// The backend cleared the pixels and wrote the header for this frame at the last present,
    /// between barriers, outside any render pass: the frame's first twin then needs nothing
    /// first, so it no longer ends the scene's pass for the clear (a tile store and reload on
    /// tiled GPUs), and a reader before any twin finds no motion instead of invalidating.
    pub const fn cleared_early(&mut self) {
        self.cleared = true;
        self.pending = false;
        self.read_since = false;
    }

    /// The reader's draw goes ahead, after what [`Self::read_needs`] asked was recorded.
    pub const fn did_read(&mut self) {
        if self.cleared {
            self.pending = false;
            self.read_since = true;
        } else {
            self.invalidated = true;
        }
    }
}

const fn mix(a: u64, b: u64) -> u64 {
    (a ^ b.wrapping_mul(0x9E37_79B9_7F4A_7C15)).wrapping_mul(0xBF58_476D_1CE4_E5B9)
}

static HISTORY: Mutex<Option<History>> = Mutex::new(None);

/// The render thread's [`History`].
pub fn with<R>(f: impl FnOnce(&mut History) -> R) -> R {
    let mut g = HISTORY
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    f(g.get_or_insert_with(History::new))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A vertex program in the decompiler's shape, its block reordered as the backend does.
    fn vs() -> String {
        [
            "struct VSInput {\n    float4 a0:ATTR0;\n};\n",
            "struct VSOutput {\n    float4 pos:SV_Position; float4 col0:COLOR0; float4 col1:COLOR1;\n",
            "    float4 fog:FOG;\n",
            "    float4 t0:TEXCOORD0; float4 t1:TEXCOORD1; float4 t2:TEXCOORD2; float4 t3:TEXCOORD3;\n",
            "    float4 t4:TEXCOORD4; float4 t5:TEXCOORD5; float4 t6:TEXCOORD6; float4 t7:TEXCOORD7;\n",
            VS_OUT_LAST,
            "};\ncbuffer VPConst : register(b0) {\n",
            XF_DECL,
            "};\nVSOutput main(VSInput input) {\n",
            "    float4 v[16];\n    v[0]=input.a0;\n",
            "    precise float4 r[32]; precise float4 o[16];\n",
            "    int4 a0 = (int4)0; int4 a1 = (int4)0;\n",
            BODY_START,
            "    o[0] = float4(vp_dot4(v[0], vp_c[4]), vp_dot4(v[0], vp_c[5]), vp_dot4(v[0], vp_c[6]), vp_dot4(v[0], vp_c[(7u + a0.x) & 511u]));\n",
            BODY_END,
            "    float4 _p = o[0];\n",
            "    precise float4 _hpos = float4(_p.xyz * vp_posscale.xyz + _p.w * vp_posoffset.xyz, _p.w);\n",
            "    Out.pos = _hpos;\n",
            VS_RETURN,
            "}\n",
        ]
        .concat()
    }

    #[test]
    fn the_vertex_twin_runs_its_body_again_on_last_frames_constants() {
        let v = patch_vs(&vs()).unwrap();
        assert_eq!(
            v.matches("vp_c[").count(),
            4 + 1,
            "the original body and the declaration"
        );
        assert_eq!(
            v.matches("vp_pc[").count(),
            4 + 1,
            "the copy and its declaration"
        );
        assert!(v.contains("vp_pc[(7u + a0.x) & 511u]"));
        // The second block follows the first, so it starts at the reordered block's end.
        let d = v.find("float4 vp_c[512];").unwrap();
        assert!(v[d..].starts_with("float4 vp_c[512];\n    float4 vp_pc[512];\n"));
        // Both positions go out, after TEXCOORD9, before the return.
        assert!(v.find(VARYINGS).unwrap() > v.find("TEXCOORD9").unwrap());
        let r = v.rfind(VS_RETURN).unwrap();
        assert!(
            v.find("Out.rsx_vprev").unwrap() < r && v.find("Out.rsx_vcur = _hpos").unwrap() < r
        );
        // Patched once only, and only in the reordered shape.
        assert!(patch_vs(&v).is_none());
        assert!(patch_vs(&vs().replace(XF_DECL, "    float4 vp_c[512];\n")).is_none());
    }

    fn ps(tc9: bool) -> String {
        let mut s = String::from(
            "struct PSInput {\n    float4 position : SV_POSITION; float4 col0 : COLOR0; float4 col1 : COLOR1;\n    float4 fog : FOG;\n    float4 tc0:TEXCOORD0;\n",
        );
        if tc9 {
            s.push_str("    float4 tc8:TEXCOORD8; float4 tc9:TEXCOORD9;\n");
        }
        s.push_str("    bool _rsx_front : SV_IsFrontFace;\n};\nfloat4 helper(float4 a) {\n    return a;\n}\n");
        s.push_str("float4 main(PSInput input) : SV_TARGET {\n    float4 h[2];\n    if (h[0].x < 0.0) discard;\n");
        s.push_str("    float4 _o = h[0];\n    return (_o == _o) ? _o : (float4)0;\n}\n");
        s
    }

    #[test]
    fn the_pixel_twin_stores_its_motion_before_its_last_return() {
        for tc9 in [false, true] {
            let p = patch_ps(&ps(tc9)).unwrap();
            assert_eq!(p.matches("TEXCOORD8").count(), 1);
            let st = &p[..p.find("};\n").unwrap()];
            assert!(
                st.contains("rsx_vprev:TEXCOORD11") && st.find("TEXCOORD9") < st.find("TEXCOORD10")
            );
            // The helper sits before main, not inside the input struct or another function.
            assert!(
                p.find("RWByteAddressBuffer rsx_velocity").unwrap()
                    > p.find("float4 helper").unwrap()
            );
            assert!(
                p.find("RWByteAddressBuffer rsx_velocity").unwrap()
                    < p.find("float4 main(").unwrap()
            );
            // Derivatives first in main; the store just before the final return, after discard.
            let m = p.find("float4 main(").unwrap();
            assert!(p[m..].find("_rv_d").unwrap() < p[m..].find("discard").unwrap());
            let store = p.find(PS_STORE).unwrap();
            assert!(store > p.find("discard").unwrap() && store < p.rfind("    return ").unwrap());
            assert!(patch_ps(&p).is_none());
            // It discards: late depth tests, as before.
            assert!(!p.contains("[earlydepthstencil]"));
        }
        // No discard: early depth tests, declared right before main.
        let opaque = ps(true).replace("    if (h[0].x < 0.0) discard;\n", "");
        let p = patch_ps(&opaque).unwrap();
        assert!(p.contains("[earlydepthstencil]\nfloat4 main(PSInput input)"));
        assert_eq!(p.matches("[earlydepthstencil]").count(), 1);
        let depth = ps(true).replace("    return (_o", "    _out.d = 0.5;\n    return (_o");
        assert!(patch_ps(&depth).is_none());
    }

    #[test]
    fn a_packed_pixel_keeps_depth_first_and_small_motion_finely() {
        let near = pack(0.25, 4.0, -0.0625);
        let far = pack(0.75, 0.0, 0.0);
        assert!(near < far, "the nearest fragment wins InterlockedMin");
        assert_eq!(unpack(near).map(|u| (u.1, u.2)), Some((4.0, -0.0625)));
        assert!(unpack(EMPTY).is_none());
        assert_eq!(
            unpack(pack(0.5, 500.0, -500.0)).map(|u| (u.1, u.2)),
            Some((62.015_625, -62.015_625))
        );
        for i in -620..=620 {
            let v = i as f32 * 0.1;
            let (_, x, y) = unpack(pack(0.5, v, -v)).unwrap();
            assert!((x - v).abs() <= v.abs().sqrt() / 16.0 + 0.004, "{v}: {x}");
            assert!((x + y).abs() < 1e-6);
        }
        assert!(pack(1.0, 63.5, 63.5) < EMPTY);
    }

    #[test]
    fn constants_read_stop_at_the_highest_or_take_all_when_relative() {
        assert_eq!(constants_read("x = vp_c[3] + vp_c[10];"), 11);
        assert_eq!(constants_read("    float4 vp_c[512];\n x = vp_c[2];"), 3);
        assert_eq!(constants_read("x = vp_c[(7u + a0.x) & 511u];"), 512);
    }

    fn block(seed: u8) -> Vec<u8> {
        (0..BLOCK).map(|i| (i as u8).wrapping_add(seed)).collect()
    }

    #[test]
    fn a_draw_twins_only_when_it_was_drawn_last_frame_and_moved() {
        let mut h = History::new();
        let (a, b) = (block(0), block(1));
        // First frame: no history, and the buffer has no size yet.
        assert!(h.draw(1, &a, 8, 640, 360).is_none());
        assert_eq!(h.presented(), Some((640, 360)));
        // The buffer was resized: history from the old size is gone.
        assert!(h.draw(1, &a, 8, 640, 360).is_none());
        assert_eq!(h.presented(), None);
        // Same constants: nothing moved.
        assert!(h.draw(1, &a, 8, 640, 360).is_none());
        assert_eq!(h.presented(), None);
        // Moved: last frame's constants, only those the program reads.
        assert_eq!(h.draw(1, &b, 8, 640, 360), Some(&a[..128]));
        // A smaller target (a reflection or a half-size pass) never twins.
        assert!(h.draw(2, &b, 8, 320, 180).is_none());
        assert_eq!(h.twin_draws, 1);
    }

    #[test]
    fn a_draw_moved_only_by_the_camera_is_left_to_reprojection() {
        let a = block(0);
        let mut b = a.clone();
        let cam = 0b1111_1000u64; // c3..c7
        b[5 * 16] ^= 1; // c5: the camera
        assert!(camera_only(&a, &b, cam));
        assert!(
            !camera_only(&a, &b, 0),
            "no camera named: every change twins"
        );
        b[9 * 16 + 3] ^= 1; // c9: the draw's own
        assert!(!camera_only(&a, &b, cam));
        assert!(!camera_only(&a[..64], &b[..80], cam), "different lengths");
        // A change in a trailing partial row is the draw's own, not the camera's.
        let mut c = a[..5 * 16 + 8].to_vec();
        let d = c.clone();
        c[5 * 16 + 2] ^= 1;
        assert!(!camera_only(&d, &c, cam), "partial last row");
        c[5 * 16 + 2] ^= 1;
        c[4 * 16] ^= 1; // c4: the camera, whole row
        assert!(camera_only(&d, &c, cam));
    }

    #[test]
    fn identical_meshes_pair_up_in_draw_order() {
        let mut h = History::new();
        h.sized((64, 64));
        let (a, b, c) = (block(0), block(1), block(2));
        assert!(h.draw(9, &a, 4, 64, 64).is_none());
        assert!(h.draw(9, &b, 4, 64, 64).is_none());
        assert_eq!(h.presented(), None);
        assert_eq!(h.draw(9, &c, 4, 64, 64), Some(&a[..64]));
        assert_eq!(h.draw(9, &c, 4, 64, 64), Some(&b[..64]));
        // A third one is new this frame.
        assert!(h.draw(9, &c, 4, 64, 64).is_none());
    }

    /// For a compile check of real programs: `RSX_VEL_SAMPLES=DIR` holding `NAME.vs.hlsl` and
    /// `NAME.ps.hlsl` pairs as the engine dumps them; writes each twin pair to `DIR/vel/` (the
    /// vertex block reordered as the Vulkan backend does) for glslangValidator.
    #[test]
    #[ignore = "needs dumped programs: RSX_VEL_SAMPLES=DIR"]
    fn write_twins_of_dumped_programs() {
        let dir = std::path::PathBuf::from(std::env::var("RSX_VEL_SAMPLES").unwrap());
        let out = dir.join("vel");
        std::fs::create_dir_all(&out).unwrap();
        let (mut vs_n, mut ps_n) = (0, 0);
        for e in std::fs::read_dir(&dir).unwrap() {
            let p = e.unwrap().path();
            let name = p.file_name().unwrap().to_string_lossy().into_owned();
            let Ok(t) = std::fs::read_to_string(&p) else {
                continue;
            };
            if let Some(stem) = name.strip_suffix(".vs.hlsl") {
                let t = t.replace(
                    "    float4 vp_c[512];\n    float4 vp_posscale;\n    float4 vp_posoffset;\n",
                    XF_DECL,
                );
                if let Some(v) = patch_vs(&t) {
                    std::fs::write(out.join(format!("{stem}.vs.hlsl")), v).unwrap();
                    vs_n += 1;
                }
            } else if let Some(stem) = name.strip_suffix(".ps.hlsl")
                && let Some(v) = patch_ps(&t)
            {
                std::fs::write(out.join(format!("{stem}.ps.hlsl")), v).unwrap();
                ps_n += 1;
            }
        }
        eprintln!("{vs_n} vertex and {ps_n} pixel twins in {}", out.display());
    }

    #[test]
    fn readers_are_ordered_once_a_frame_and_see_no_stale_pixels() {
        fn write(h: &mut History) -> Write {
            let w = h.write_needs();
            h.wrote();
            w
        }
        fn read(h: &mut History) -> Read {
            let r = h.read_needs();
            h.did_read();
            r
        }
        let mut h = History::new();
        // Asking alone changes nothing (the backend could not record, say).
        assert_eq!(h.write_needs(), Write::First);
        assert_eq!(h.write_needs(), Write::First);
        assert_eq!(read(&mut h), Read::Invalidate);
        assert_eq!(read(&mut h), Read::Nothing);
        // A twin after the invalid read clears, writes the header and orders after the reader;
        // the next reader then waits for it.
        assert_eq!(write(&mut h), Write::First);
        assert_eq!(read(&mut h), Read::Barrier);
        let _ = h.presented();
        assert_eq!(write(&mut h), Write::First);
        assert_eq!(write(&mut h), Write::Nothing);
        assert_eq!(read(&mut h), Read::Barrier);
        assert_eq!(read(&mut h), Read::Nothing);
        // A twin between two readers (the blur, then TAA): it waits for the first's reads, and
        // the second waits for its writes.
        assert_eq!(write(&mut h), Write::Barrier);
        assert_eq!(read(&mut h), Read::Barrier);
        assert_eq!(read(&mut h), Read::Nothing);
        // Cleared at the present: the first twin records nothing (no pass break), its reader
        // still waits for it, and a reader before any twin needs nothing either.
        let _ = h.presented();
        h.cleared_early();
        assert_eq!(write(&mut h), Write::Nothing);
        assert_eq!(read(&mut h), Read::Barrier);
        let _ = h.presented();
        h.cleared_early();
        assert_eq!(read(&mut h), Read::Nothing);
    }
}

//! The shared upscaler interface for the Vulkan backend ([`vulkan`](super::vulkan)).
//!
//! The scene renders at an internal size (`render_scale` times the swapchain size) and one
//! upscale pass brings the finished frame to the swapchain size just before present. Every
//! upscaler gets the same [`Inputs`]:
//!
//! - `color`: the frame at internal size, after tone mapping (spatial upscalers read only this).
//! - `depth`, `motion`: the scene depth and per-pixel motion vectors (pixels of internal size,
//!   current minus previous) the TAA history pass already keeps; 0 when this frame has none.
//! - `jitter_x`, `jitter_y`: this frame's sub-pixel offset in internal pixels, the same Halton
//!   2, 3 sequence TAA uses ([`super::frame_fx::jitter`]), so the two never disagree.
//! - `exposure`: the scene's exposure (1.0 when the game gives none), for temporal upscalers
//!   that work in linear light.
//! - `reset`: history is invalid (a cut, a resize, the setting changed).
//!
//! An upscaler is a [`Kind`] that names its passes ([`passes`]): each is a GLSL fragment shader
//! drawn as a full-screen triangle, reading the previous pass's output on binding 0 and its
//! constants from a 16-float push-constant block ([`constants`]). The last pass writes the
//! swapchain-sized image. FSR 2/3, MetalFX and DLSS plug in as further kinds: a kind that
//! cannot run on the device falls back to [`Kind::Bilinear`] ([`Kind::resolve`]).
//!
//! Settings come from the same table on every platform (`PH_RENDER_SCALE`, `PH_UPSCALER`), so
//! desktop and Android take one code path. Render scale 1.0 (the default) turns it all off.

use std::ffi::{CStr, c_char};

/// Which upscaler runs.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// One bilinear tap: the fallback every device has.
    Bilinear = 0,
    /// AMD FSR 1 style: an edge-adaptive spatial upscale (EASU) then contrast-adaptive
    /// sharpening (RCAS). Our own GLSL, written from AMD's published (MIT) description.
    Fsr1 = 1,
}

impl Kind {
    /// The setting's text to a kind; unknown text is bilinear.
    #[must_use]
    pub fn parse(text: Option<&str>) -> Self {
        match text.map(str::trim).map(str::to_ascii_lowercase).as_deref() {
            Some("fsr" | "fsr1" | "fsr 1") => Self::Fsr1,
            _ => Self::Bilinear,
        }
    }

    /// The kind that runs given what the device supports (`supported` is a bit per kind).
    #[must_use]
    pub const fn resolve(self, supported: u32) -> Self {
        if supported & (1 << self as u32) != 0 {
            self
        } else {
            Self::Bilinear
        }
    }
}

/// The settings that drive upscaling.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Settings {
    /// Internal size over output size, 0.25..=1.0; 1.0 is off.
    pub render_scale: f32,
    pub kind: Kind,
    /// RCAS sharpness in stops (0 = sharpest, 2 = soft).
    pub sharpness: f32,
}

impl Settings {
    /// Off: native resolution, no pass.
    pub const OFF: Self = Self {
        render_scale: 1.0,
        kind: Kind::Bilinear,
        sharpness: 0.2,
    };

    /// From the settings table's text values.
    #[must_use]
    pub fn parse(scale: Option<&str>, kind: Option<&str>, sharpness: Option<&str>) -> Self {
        let num = |t: Option<&str>| {
            t.and_then(|s| s.trim().parse::<f32>().ok())
                .filter(|v| v.is_finite())
        };
        Self {
            render_scale: num(scale).map_or(1.0, |v| v.clamp(0.25, 1.0)),
            kind: Kind::parse(kind),
            sharpness: num(sharpness).map_or(Self::OFF.sharpness, |v| v.clamp(0.0, 2.0)),
        }
    }

    /// From the environment (`PH_RENDER_SCALE`, `PH_UPSCALER`, `PH_UPSCALE_SHARPNESS`).
    #[must_use]
    pub fn from_env() -> Self {
        let v = |k| std::env::var(k).ok();
        Self::parse(
            v("PH_RENDER_SCALE").as_deref(),
            v("PH_UPSCALER").as_deref(),
            v("PH_UPSCALE_SHARPNESS").as_deref(),
        )
    }

    /// Whether any upscale pass runs.
    #[must_use]
    pub fn enabled(&self) -> bool {
        self.render_scale < 1.0
    }
}

/// The internal render size for an output size: scaled, rounded to even, at least 2.
#[must_use]
pub fn internal_size(out_w: u32, out_h: u32, scale: f32) -> (u32, u32) {
    let f = |v: u32| {
        #[allow(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            clippy::cast_precision_loss
        )]
        let s = (v as f32 * scale.clamp(0.25, 1.0)).round() as u32;
        if s >= v { v } else { (s & !1).max(2) }
    };
    (f(out_w), f(out_h))
}

/// What every upscaler reads. Texture fields are engine handles (0 = none).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Inputs {
    pub color: u32,
    pub depth: u32,
    pub motion: u32,
    pub reset: u32,
    pub render_w: u32,
    pub render_h: u32,
    pub out_w: u32,
    pub out_h: u32,
    pub jitter_x: f32,
    pub jitter_y: f32,
    pub exposure: f32,
    pub sharpness: f32,
}

/// One pass of an upscaler: its GLSL and the size it writes.
#[derive(Clone, Copy, Debug)]
pub struct Pass {
    pub name: &'static str,
    pub glsl: &'static CStr,
    /// Writes at output size (else internal size).
    pub at_output: bool,
}

/// The vertex shader every pass draws with: a full-screen triangle, uv in 0..1.
pub const FULLSCREEN_VS: &CStr = c"#version 450
layout(location=0) out vec2 uv;
void main(){ uv=vec2((gl_VertexIndex<<1)&2,gl_VertexIndex&2); gl_Position=vec4(uv*2.0-1.0,0.0,1.0); }
";

const BILINEAR_FS: &CStr = c"#version 450
layout(location=0) in vec2 uv;
layout(location=0) out vec4 o;
layout(binding=0) uniform sampler2D src;
void main(){ o=texture(src,uv); }
";

/// Edge-adaptive spatial upscale. Per output pixel: the 12 input texels around it (the 4x4
/// block less its corners), a direction and length from the luma gradient of the centre 2x2,
/// and a Lanczos-2 style kernel stretched along that edge; the result is clamped to the centre
/// 2x2's range so it never rings. Push constants: c[0] = (in/out scale x, y, offset x, y),
/// c[1].xy = 1/input texture size, c[1].zw = the rendered area in texels (the texture may be
/// larger: taps stay inside the rendered part rather than read its stale padding).
const EASU_FS: &CStr = c"#version 450
layout(location=0) in vec2 uv;
layout(location=0) out vec4 o;
layout(binding=0) uniform sampler2D src;
layout(push_constant) uniform P { vec4 c[4]; } p;
float luma(vec3 c){ return dot(c, vec3(0.5, 1.0, 0.5)); }
vec3 tap(vec2 t){ return texture(src, clamp(t, vec2(0.5), p.c[1].zw - 0.5) * p.c[1].xy).rgb; }
void acc(inout vec3 sum, inout float w, vec2 off, vec2 dir, vec2 len, float lob, vec3 c){
  vec2 v = vec2(dot(off, dir), dot(off, vec2(-dir.y, dir.x))) * len;
  float d2 = min(dot(v, v), 4.0);
  float a = 0.4 * d2 - 1.0, b = lob * d2 - 1.0;
  float k = (1.5625 * a * a - 0.5625) * (b * b);
  sum += c * k; w += k;
}
void main(){
  vec2 pp = gl_FragCoord.xy * p.c[0].xy + p.c[0].zw;
  vec2 fp = floor(pp); vec2 f = pp - fp; vec2 base = fp + 0.5;
  vec3 b = tap(base + vec2(0,-1)), c = tap(base + vec2(1,-1));
  vec3 e = tap(base + vec2(-1,0)), F = tap(base), g = tap(base + vec2(1,0)), h = tap(base + vec2(2,0));
  vec3 i = tap(base + vec2(-1,1)), j = tap(base + vec2(0,1)), k = tap(base + vec2(1,1)), l = tap(base + vec2(2,1));
  vec3 n = tap(base + vec2(0,2)), q = tap(base + vec2(1,2));
  float lb=luma(b),lc=luma(c),le=luma(e),lf=luma(F),lg=luma(g),lh=luma(h),li=luma(i),lj=luma(j),lk=luma(k),ll=luma(l),ln=luma(n),lq=luma(q);
  vec2 dir = vec2(0); float len = 0.0;
  // Each of the centre 2x2 adds its gradient, weighted bilinearly by where the pixel falls.
  float w;
  w=(1.0-f.x)*(1.0-f.y); dir+=w*vec2(lg-le, lj-lb); len+=w*(abs(lg-le)+abs(lj-lb))/max(max(max(lg,le),max(lf,1e-5))-min(min(lg,le),lf),1e-5)*0.5;
  w=f.x*(1.0-f.y);       dir+=w*vec2(lh-lf, lk-lc); len+=w*(abs(lh-lf)+abs(lk-lc))/max(max(max(lh,lf),max(lg,1e-5))-min(min(lh,lf),lg),1e-5)*0.5;
  w=(1.0-f.x)*f.y;       dir+=w*vec2(lk-li, ln-lf); len+=w*(abs(lk-li)+abs(ln-lf))/max(max(max(lk,li),max(lj,1e-5))-min(min(lk,li),lj),1e-5)*0.5;
  w=f.x*f.y;             dir+=w*vec2(ll-lj, lq-lg); len+=w*(abs(ll-lj)+abs(lq-lg))/max(max(max(ll,lj),max(lk,1e-5))-min(min(ll,lj),lk),1e-5)*0.5;
  float d2 = dot(dir, dir); dir = d2 < 1.0/32768.0 ? vec2(1,0) : dir * inversesqrt(d2);
  len = clamp(len * 0.5, 0.0, 1.0); len *= len;
  float stretch = dot(dir, dir) / max(abs(dir.x), abs(dir.y));
  vec2 len2 = vec2(1.0 + (stretch - 1.0) * len, 1.0 - 0.5 * len);
  float lob = 0.5 + (0.25 - 0.04 - 0.5) * len;
  vec3 sum = vec3(0); float ws = 0.0;
  acc(sum,ws,vec2(0,-1)-f,dir,len2,lob,b); acc(sum,ws,vec2(1,-1)-f,dir,len2,lob,c);
  acc(sum,ws,vec2(-1,1)-f,dir,len2,lob,i); acc(sum,ws,vec2(0,1)-f,dir,len2,lob,j);
  acc(sum,ws,vec2(0,0)-f,dir,len2,lob,F);  acc(sum,ws,vec2(-1,0)-f,dir,len2,lob,e);
  acc(sum,ws,vec2(1,1)-f,dir,len2,lob,k);  acc(sum,ws,vec2(2,1)-f,dir,len2,lob,l);
  acc(sum,ws,vec2(2,0)-f,dir,len2,lob,h);  acc(sum,ws,vec2(1,0)-f,dir,len2,lob,g);
  acc(sum,ws,vec2(1,2)-f,dir,len2,lob,q);  acc(sum,ws,vec2(0,2)-f,dir,len2,lob,n);
  vec3 mn = min(min(F,g),min(j,k)), mx = max(max(F,g),max(j,k));
  o = vec4(clamp(sum / max(ws, 1e-5), mn, mx), 1.0);
}
";

/// Contrast-adaptive sharpening on the upscaled image: a 5-tap cross whose negative lobe is
/// as large as it can be without the result leaving the neighbourhood's range, scaled by
/// c[0].x = exp2(-sharpness).
const RCAS_FS: &CStr = c"#version 450
layout(location=0) in vec2 uv;
layout(location=0) out vec4 o;
layout(binding=0) uniform sampler2D src;
layout(push_constant) uniform P { vec4 c[4]; } p;
void main(){
  // Neighbours clamped to the image: an out-of-range texelFetch is undefined.
  ivec2 q = ivec2(gl_FragCoord.xy), hi = textureSize(src, 0) - 1;
  vec3 b = texelFetch(src, clamp(q + ivec2(0,-1), ivec2(0), hi), 0).rgb, d = texelFetch(src, clamp(q + ivec2(-1,0), ivec2(0), hi), 0).rgb;
  vec3 e = texelFetch(src, q, 0).rgb;
  vec3 f = texelFetch(src, clamp(q + ivec2(1,0), ivec2(0), hi), 0).rgb, h = texelFetch(src, clamp(q + ivec2(0,1), ivec2(0), hi), 0).rgb;
  vec3 mn = min(min(b,d),min(f,h)), mx = max(max(b,d),max(f,h));
  vec3 hitMin = mn / (4.0 * mx + 1e-5);
  vec3 hitMax = (1.0 - mx) / (4.0 * mn - 4.0 - 1e-5);
  vec3 lobeRGB = max(-hitMin, hitMax);
  float lobe = max(-0.1875, min(max(lobeRGB.r, max(lobeRGB.g, lobeRGB.b)), 0.0)) * p.c[0].x;
  o = vec4((lobe * (b + d + f + h) + e) / (4.0 * lobe + 1.0), 1.0);
}
";

const BILINEAR_PASSES: [Pass; 1] = [Pass {
    name: "bilinear",
    glsl: BILINEAR_FS,
    at_output: true,
}];
const FSR1_PASSES: [Pass; 2] = [
    Pass {
        name: "easu",
        glsl: EASU_FS,
        at_output: true,
    },
    Pass {
        name: "rcas",
        glsl: RCAS_FS,
        at_output: true,
    },
];

/// The passes a kind draws, in order.
#[must_use]
pub const fn passes(kind: Kind) -> &'static [Pass] {
    match kind {
        Kind::Bilinear => &BILINEAR_PASSES,
        Kind::Fsr1 => &FSR1_PASSES,
    }
}

/// The 16 push-constant floats for pass `pass` of `kind`. `tex_w`, `tex_h` are the input
/// texture's allocated size (it may be larger than the rendered area).
#[must_use]
#[allow(clippy::cast_precision_loss)]
pub fn constants(kind: Kind, pass: usize, inp: &Inputs, tex_w: u32, tex_h: u32) -> [f32; 16] {
    let mut c = [0.0f32; 16];
    match (kind, pass) {
        (Kind::Fsr1, 0) => {
            let sx = inp.render_w as f32 / inp.out_w.max(1) as f32;
            let sy = inp.render_h as f32 / inp.out_h.max(1) as f32;
            // Output pixel centre (`gl_FragCoord`, already x + 0.5) to input texel space,
            // where texel i's centre is at i: (x + 0.5) * s - 0.5.
            c[..4].copy_from_slice(&[sx, sy, -0.5, -0.5]);
            c[4] = 1.0 / tex_w.max(1) as f32;
            c[5] = 1.0 / tex_h.max(1) as f32;
            c[6] = inp.render_w.min(tex_w).max(1) as f32;
            c[7] = inp.render_h.min(tex_h).max(1) as f32;
        }
        (Kind::Fsr1, _) => c[0] = (-inp.sharpness).exp2(),
        _ => {}
    }
    c
}

/// This frame's jitter in internal pixels, for a picture `sharper` times as large: TAA's sequence,
/// so one jitter serves both.
#[must_use]
pub fn jitter(frame: u32, sharper: f32) -> (f32, f32) {
    super::frame_fx::jitter(frame, super::frame_fx::jitter_cycle(sharper))
}

/// C mirror of [`Settings`] for the backend.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct CSettings {
    pub render_scale: f32,
    pub kind: u32,
    pub sharpness: f32,
}

/// `void rsx_upscale_settings(rsx_upscale_settings_t* out)`: the settings table's values.
///
/// # Safety
/// `out` is null or points to a writable `CSettings`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_upscale_settings(out: *mut CSettings) {
    if out.is_null() {
        return;
    }
    let s = Settings::from_env();
    // SAFETY: the caller's contract.
    unsafe {
        out.write(CSettings {
            render_scale: s.render_scale,
            kind: s.kind as u32,
            sharpness: s.sharpness,
        })
    };
}

/// `void rsx_upscale_internal_size(uint32_t w, uint32_t h, float scale, uint32_t out[2])`.
///
/// # Safety
/// `out` is null or points to 2 writable `u32`s.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_upscale_internal_size(w: u32, h: u32, scale: f32, out: *mut u32) {
    if out.is_null() {
        return;
    }
    let (iw, ih) = internal_size(w, h, scale);
    // SAFETY: the caller's contract.
    unsafe {
        out.write(iw);
        out.add(1).write(ih);
    }
}

/// `uint32_t rsx_upscale_pass_count(uint32_t kind)`.
#[unsafe(no_mangle)]
pub extern "C" fn rsx_upscale_pass_count(kind: u32) -> u32 {
    #[allow(clippy::cast_possible_truncation)]
    let n = passes(kind_of(kind)).len() as u32;
    n
}

/// `const char* rsx_upscale_pass_glsl(uint32_t kind, uint32_t pass)`: the pass's fragment
/// shader (static, NUL-terminated), or the shared vertex shader for `pass == UINT32_MAX`;
/// null past the last pass.
#[unsafe(no_mangle)]
pub extern "C" fn rsx_upscale_pass_glsl(kind: u32, pass: u32) -> *const c_char {
    if pass == u32::MAX {
        return FULLSCREEN_VS.as_ptr();
    }
    passes(kind_of(kind))
        .get(pass as usize)
        .map_or(std::ptr::null(), |p| p.glsl.as_ptr())
}

/// `void rsx_upscale_constants(uint32_t kind, uint32_t pass, const rsx_upscale_inputs_t* in,
/// uint32_t tex_w, uint32_t tex_h, float out[16])`.
///
/// # Safety
/// `inp` points to a readable `Inputs` and `out` to 16 writable floats; either null does nothing.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_upscale_constants(
    kind: u32,
    pass: u32,
    inp: *const Inputs,
    tex_w: u32,
    tex_h: u32,
    out: *mut f32,
) {
    if inp.is_null() || out.is_null() {
        return;
    }
    // SAFETY: the caller's contract.
    let c = constants(kind_of(kind), pass as usize, unsafe { &*inp }, tex_w, tex_h);
    // SAFETY: the caller's contract.
    unsafe { std::ptr::copy_nonoverlapping(c.as_ptr(), out, 16) };
}

const fn kind_of(k: u32) -> Kind {
    if k == Kind::Fsr1 as u32 {
        Kind::Fsr1
    } else {
        Kind::Bilinear
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn off_by_default() {
        let s = Settings::parse(None, None, None);
        assert_eq!(s, Settings::OFF);
        assert!(!s.enabled());
        assert_eq!(internal_size(1920, 1080, 1.0), (1920, 1080));
    }

    #[test]
    fn parses_and_clamps() {
        let s = Settings::parse(Some("0.5"), Some("FSR1"), Some("9"));
        assert!(s.enabled());
        assert_eq!(s.kind, Kind::Fsr1);
        assert!((s.sharpness - 2.0).abs() < f32::EPSILON);
        assert!(
            (Settings::parse(Some("0.01"), None, None).render_scale - 0.25).abs() < f32::EPSILON
        );
        assert!((Settings::parse(Some("nan"), None, None).render_scale - 1.0).abs() < f32::EPSILON);
    }

    #[test]
    fn internal_sizes_are_even() {
        assert_eq!(internal_size(3840, 2160, 0.5), (1920, 1080));
        assert_eq!(internal_size(1281, 721, 0.67), (858, 482));
        assert_eq!(internal_size(3, 3, 0.25), (2, 2));
    }

    #[test]
    fn unsupported_kinds_fall_back() {
        assert_eq!(Kind::Fsr1.resolve(1), Kind::Bilinear);
        assert_eq!(Kind::Fsr1.resolve(3), Kind::Fsr1);
    }

    #[test]
    fn passes_and_constants() {
        assert_eq!(passes(Kind::Fsr1).len(), 2);
        assert!(!rsx_upscale_pass_glsl(1, 1).is_null());
        assert!(rsx_upscale_pass_glsl(1, 2).is_null());
        let inp = Inputs {
            render_w: 1920,
            render_h: 1080,
            out_w: 3840,
            out_h: 2160,
            sharpness: 1.0,
            ..Inputs::default()
        };
        let c = constants(Kind::Fsr1, 0, &inp, 2048, 1080);
        assert!((c[0] - 0.5).abs() < 1e-6);
        // Output pixel 0's centre (0.5) is input position 0.25, a quarter texel before input
        // texel 0's centre (0 in this space): 0.5 * 0.5 + c[2] = -0.25.
        assert!((0.5f32.mul_add(c[0], c[2]) + 0.25).abs() < 1e-6);
        assert_eq!((c[6], c[7]), (1920.0, 1080.0));
        assert!((constants(Kind::Fsr1, 1, &inp, 0, 0)[0] - 0.5).abs() < 1e-6);
    }

    #[test]
    fn jitter_is_taas() {
        assert_eq!(jitter(5, 1.0), super::super::frame_fx::jitter(5, 8));
    }
}

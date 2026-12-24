//! The effects on top of the queries, as HLSL compute passes plus their parameter blocks.
//!
//! Every effect is a setting with a raster fallback: when the backend plan says
//! [`crate::backend::BackendKind::Off`], or the game's switch is off, none of these run.
//!
//! - **RTGI** (`ph_rtgi.hlsl`): one-bounce diffuse indirect light at half resolution. Each
//!   pixel traces `rays_per_pixel` (0.25 to 1) cosine-weighted rays from its depth-buffer
//!   position; a hit is lit by the sun (one shadow ray) and the sky, times its albedo (from
//!   the material table by material id, or the instance's user value), and a miss takes the
//!   sky. The result goes through `ph_denoise.hlsl` (temporal reprojection from depth, then
//!   an edge-aware a-trous filter) and is added to the lit image by the game's composite.
//! - **AO** (`ph_rtao.hlsl`): short any-hit rays, same denoiser.
//! - **Reflections**: closest hit along the reflected view ray on glossy pixels (planned).
//! - **Path-traced reference** (`ph_pathtrace.hlsl`): multi-bounce with the sun sampled at
//!   every hit, progressive accumulation
//!   for screenshots and comparisons, not real time.
//!
//! The parameter blocks are `#[repr(C)]` and match the shaders' constant buffers.

/// Shared per-frame camera block: reconstructs world positions from the depth buffer and
/// reprojects them into the previous frame.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct FrameParams {
    /// World to clip (row-major, column vectors: `clip = view_proj * world`).
    pub view_proj: [[f32; 4]; 4],
    /// Clip to world.
    pub inv_view_proj: [[f32; 4]; 4],
    /// World to the previous frame's clip.
    pub prev_view_proj: [[f32; 4]; 4],
    /// Camera position in world space, w unused.
    pub cam_pos: [f32; 4],
    /// Unit vector toward the sun, w = sun angular radius (radians).
    pub sun_dir: [f32; 4],
    /// Sun radiance (linear RGB), w = scene scale (ray offsets are this times 1e-3).
    pub sun_color: [f32; 4],
    /// Sky radiance for missed rays (linear RGB), w = the longest GI ray (0: unbounded).
    pub sky_color: [f32; 4],
    /// Full-resolution size, then the effect's own size (half or quarter).
    pub full_size: [u32; 2],
    pub size: [u32; 2],
    pub frame: u32,
    /// Rays per pixel times 4 (1 = a quarter of the pixels each frame, 4 = one ray each).
    pub rays_x4: u32,
    /// Depth convention: 0 = 0 near 1 far, 1 = reversed.
    pub reversed_z: u32,
    /// Bit 0: world normals are given (`normal_in`), else they come from depth. Bit 1: reuse
    /// a block-mate's ray for pixels not traced this frame (`temporal`).
    pub flags: u32,
}

impl FrameParams {
    /// Threads the `trace` and `ao` passes dispatch (one per ray, not per pixel), as
    /// `[x, y]`; divide by 8 (rounding up) for workgroups. Matches `ray_pixel` in
    /// `ph_rtgi.hlsl`.
    #[must_use]
    pub const fn ray_grid(&self) -> [u32; 2] {
        let [w, h] = self.size;
        match self.rays_x4 {
            4.. => [w, h],
            2 | 3 => [w.div_ceil(2), h],
            _ => [w.div_ceil(2), h.div_ceil(2)],
        }
    }
}

const _: () = assert!(size_of::<FrameParams>() == 288);

/// The denoiser's settings.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DenoiseParams {
    /// History weight cap (0.9 to 0.97; lower follows changes faster).
    pub max_history: f32,
    /// Depth edge stop (relative depth difference that halves a weight).
    pub depth_sigma: f32,
    /// Normal edge stop (power on the normals' dot product).
    pub normal_power: f32,
    /// Luminance edge stop.
    pub luma_sigma: f32,
    /// This a-trous iteration's step (1, 2, 4, ...).
    pub step: u32,
    pub size: [u32; 2],
    pub pad: u32,
}

const _: () = assert!(size_of::<DenoiseParams>() == 32);

impl Default for DenoiseParams {
    fn default() -> Self {
        Self {
            max_history: 0.95,
            depth_sigma: 0.02,
            normal_power: 32.0,
            luma_sigma: 4.0,
            step: 1,
            size: [0, 0],
            pad: 0,
        }
    }
}

/// The effect shaders, by file name (for the include handler and offline compiles).
pub const SHADERS: &[(&str, &str)] = &[
    (
        "ph_rt_test.hlsl",
        include_str!("../shaders/ph_rt_test.hlsl"),
    ),
    ("ph_rtgi.hlsl", include_str!("../shaders/ph_rtgi.hlsl")),
    (
        "ph_rt_shadow.hlsl",
        include_str!("../shaders/ph_rt_shadow.hlsl"),
    ),
    (
        "ph_rt_gi_trace.hlsl",
        include_str!("../shaders/ph_rt_gi_trace.hlsl"),
    ),
    (
        "ph_pathtrace.hlsl",
        include_str!("../shaders/ph_pathtrace.hlsl"),
    ),
];

/// Every compute entry point, by file: what an offline build compiles (`rt-spirv`).
pub const ENTRIES: &[(&str, &[&str])] = &[
    ("ph_rt_test.hlsl", &["main"]),
    ("ph_rt_shadow.hlsl", &["main"]),
    (
        "ph_rt_gi_trace.hlsl",
        &["main", "ddgi_frame", "ddgi_update"],
    ),
    (
        "ph_rtgi.hlsl",
        &[
            "prepare",
            "trace",
            "temporal",
            "atrous",
            "ao",
            "reflect_pass",
        ],
    ),
    ("ph_pathtrace.hlsl", &["pathtrace"]),
];

/// One compute shader as a single HLSL text with entry point `main`, for compilers that take
/// neither include paths nor an entry name (a renderer's own HLSL translator): `defines`
/// (`NAME` or `NAME=VALUE`, e.g. `PH_RT_SW`) first, then `entry` renamed to `main`, then
/// `file` (a [`SHADERS`] name) with every include inlined once. `None` when `file` or an
/// include is unknown.
#[must_use]
pub fn compute_source(file: &str, entry: &str, defines: &[&str]) -> Option<String> {
    compute_source_text(file, find(file)?, entry, defines)
}

fn find(name: &str) -> Option<&'static str> {
    crate::abi::INCLUDES
        .iter()
        .chain(SHADERS)
        .find(|(n, _)| *n == name)
        .map(|(_, s)| *s)
}

/// [`compute_source`] over a caller's own top-level text `src` (named `name`, so it isn't
/// inlined into itself), whose quoted includes are [`SHADERS`] or the core's headers: a tool's
/// own passes over the core's shaders, compiled where no include path exists (on a device).
#[must_use]
pub fn compute_source_text(name: &str, src: &str, entry: &str, defines: &[&str]) -> Option<String> {
    use std::fmt::Write as _;
    fn inline(src: &str, seen: &mut Vec<String>, out: &mut String) -> Option<()> {
        for line in src.lines() {
            if let Some(name) = line
                .trim_start()
                .strip_prefix("#include")
                .map(str::trim)
                .and_then(|r| r.strip_prefix('"'))
                .map(|r| r.trim_end_matches('"'))
            {
                // Quoted includes are ours and get inlined. System ones (`<metal_stdlib>`, under
                // `__METAL_VERSION__`) pass through for the preprocessor to skip.
                if !seen.iter().any(|s| s == name) {
                    seen.push(name.to_owned());
                    inline(find(name)?, seen, out)?;
                }
                continue;
            }
            out.push_str(line);
            out.push('\n');
        }
        Some(())
    }
    let mut out = String::new();
    for d in defines {
        let (k, v) = d.split_once('=').unwrap_or((d, "1"));
        let _ = writeln!(out, "#define {k} {v}");
    }
    if entry != "main" {
        let _ = writeln!(out, "#define {entry} main");
    }
    let mut seen = vec![name.to_owned()];
    inline(src, &mut seen, &mut out)?;
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Russian roulette divides the throughput by its survival chance `q`; a path whose
    /// throughput reached zero (a black hit) must end before that, not become NaN.
    #[test]
    fn the_path_tracers_roulette_never_divides_by_zero() {
        let s = include_str!("../shaders/ph_pathtrace.hlsl");
        let div = s.find("thr /= q;").expect("the roulette's divide");
        let guard = s[..div].rfind("if (q <= 0.0").expect("a guard on q");
        assert!(s[guard..div].contains("break;"));
    }

    #[test]
    fn compute_source_inlines_every_include_once() {
        let s = compute_source("ph_pathtrace.hlsl", "pathtrace", &["PH_RT_SW"]).unwrap();
        assert!(!s.contains("#include \""));
        assert_eq!(s.matches("#ifndef PH_DDGI_H").count(), 1);
        assert!(s.starts_with("#define PH_RT_SW 1\n#define pathtrace main\n"));
        assert_eq!(s.matches("#ifndef PH_RT_HLSLI").count(), 1);
        assert_eq!(s.matches("#ifndef PH_RTGI_HLSL").count(), 1);
        assert!(compute_source("nope.hlsl", "main", &[]).is_none());
        // Where glslang is installed, the text compiles as a compute shader with entry main.
        let path = std::env::temp_dir().join(format!("ph_rt_src_{}.hlsl", std::process::id()));
        std::fs::write(&path, &s).unwrap();
        let spv = path.with_extension("spv");
        if let Ok(o) = std::process::Command::new("glslangValidator")
            .args(["-V", "-D", "-S", "comp", "-e", "main", "-g0"])
            .arg("-o")
            .arg(&spv)
            .arg(&path)
            .output()
        {
            assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stdout));
        }
        let _ = std::fs::remove_file(&path);
        let _ = std::fs::remove_file(&spv);
    }
}

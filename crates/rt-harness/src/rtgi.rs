//! `--rtgi`: runs the core's RTGI passes (prepare, trace, temporal, a-trous) over a
//! ray-traced stand-in G-buffer for a number of frames, timing each pass, and writes the
//! composite with GI on, the raster fallback (flat ambient) and the GI term alone.

use std::path::{Path, PathBuf};

use perihelion_rt::effects::FrameParams;
use perihelion_rt::math::{V3, cross, normalize, sub};

use ash::vk;
use perihelion_rt::scene::{Dirty, GpuView};
use perihelion_rt_vk::{Config, Ctx, Effect, Fx, SceneBuffers};

use crate::gpu::{Bind, Buffer, Gpu, Pipeline};

pub struct Opts {
    pub width: u32,
    pub height: u32,
    pub frames: u32,
    pub rays_x4: u32,
    pub orbit: bool,
    pub png: Option<PathBuf>,
    /// Path-traced reference: samples per pixel (0 = none) and bounces.
    pub pt_spp: u32,
    pub pt_bounces: u32,
    /// Extra HLSL defines (`--define NAME[=VALUE]`), for A/B runs of traversal settings.
    pub defines: Vec<String>,
    /// Longest GI ray in scene units (0: unbounded); the AO radius with `ao`.
    pub gi_dist: f32,
    /// Trace RT AO instead of GI.
    pub ao: bool,
    /// Trace RT reflections instead of GI.
    pub reflect: bool,
    /// Effect resolution divisor (2 half, 4 quarter).
    pub scale: u32,
    /// Reuse a block-mate's ray for pixels not traced this frame.
    pub reuse: bool,
}

type M4 = [[f32; 4]; 4];

fn mul(a: &M4, b: &M4) -> M4 {
    let mut r = [[0.0; 4]; 4];
    for i in 0..4 {
        for j in 0..4 {
            r[i][j] = (0..4).map(|k| a[i][k] * b[k][j]).sum();
        }
    }
    r
}

fn inverse(m: &M4) -> M4 {
    let mut a = [[0.0f64; 8]; 4];
    for i in 0..4 {
        for j in 0..4 {
            a[i][j] = f64::from(m[i][j]);
        }
        a[i][4 + i] = 1.0;
    }
    for c in 0..4 {
        let p = (c..4)
            .max_by(|&x, &y| a[x][c].abs().total_cmp(&a[y][c].abs()))
            .unwrap_or(c);
        a.swap(c, p);
        let d = a[c][c];
        for v in &mut a[c] {
            *v /= d;
        }
        for r in 0..4 {
            if r != c {
                let k = a[r][c];
                for j in 0..8 {
                    a[r][j] -= k * a[c][j];
                }
            }
        }
    }
    let mut out = [[0.0f32; 4]; 4];
    for i in 0..4 {
        for j in 0..4 {
            out[i][j] = a[i][4 + j] as f32;
        }
    }
    out
}

/// World to clip for a camera at `pos` looking at `target` (depth 0 near, 1 far, y up).
fn view_proj(pos: V3, target: V3, aspect: f32, fov: f32, near: f32, far: f32) -> M4 {
    let fwd = normalize(sub(target, pos));
    let right = normalize(cross([0.0, 1.0, 0.0], fwd));
    let up = cross(fwd, right);
    let d = |a: V3| -(a[0] * pos[0] + a[1] * pos[1] + a[2] * pos[2]);
    let view = [
        [right[0], right[1], right[2], d(right)],
        [up[0], up[1], up[2], d(up)],
        [fwd[0], fwd[1], fwd[2], d(fwd)],
        [0.0, 0.0, 0.0, 1.0],
    ];
    let t = (fov * 0.5).tan();
    let q = far / (far - near);
    let proj = [
        [1.0 / (t * aspect), 0.0, 0.0, 0.0],
        [0.0, 1.0 / t, 0.0, 0.0],
        [0.0, 0.0, q, -near * q],
        [0.0, 0.0, 1.0, 0.0],
    ];
    mul(&proj, &view)
}

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(f64::total_cmp);
    v.get(v.len() / 2).copied().unwrap_or(0.0)
}

/// A mesh's material word ([`perihelion_rt::material`]) and gloss: one in thirteen glows
/// (a warm lamp), so GI's emissive hits show.
fn material(user: u32) -> (u32, f32) {
    let [r, g, b, gloss] = albedo(user);
    let glow = (user % 13 == 5)
        .then(|| perihelion_rt::material::glowing([4.0, 2.4, 1.0]))
        .flatten();
    (
        glow.unwrap_or_else(|| perihelion_rt::material::plain([r, g, b])),
        gloss,
    )
}

fn albedo(user: u32) -> [f32; 4] {
    if user == 0 {
        // The ground: a glossy floor, so reflections show.
        return [0.55, 0.55, 0.52, 0.8];
    }
    let h = user.wrapping_mul(2_654_435_761);
    let c = |s: u32| ((h >> s) & 255) as f32 / 255.0 * 0.55 + 0.2;
    // Alpha is gloss (reflections): one mesh in four is shiny.
    let gloss = if h >> 30 == 0 { 0.7 } else { 0.0 };
    [c(8), c(16), c(24), gloss]
}

pub fn run(gpu: &Gpu, view: &GpuView, gs: f32, users: u32, o: &Opts) {
    let (w, h) = (o.width, o.height);
    let full = u64::from(w * h);
    let ctx = Ctx {
        device: gpu.device.clone(),
        mem_props: gpu.mem_props,
    };
    // The probe grid (32x16x32) spans the harness's scene, which is `gs` units across, rather than
    // the core's default spacing, sized for a game's world, unless `--define` sets it.
    let spacing = format!("PH_DDGI_SPACING={:.4}", gs / 16.0);
    let mut defines: Vec<&str> = o.defines.iter().map(String::as_str).collect();
    if !defines.iter().any(|d| d.starts_with("PH_DDGI_SPACING")) {
        defines.push(&spacing);
    }
    let effect = if o.ao {
        Effect::Ao
    } else if o.reflect {
        Effect::Reflections
    } else {
        Effect::Gi
    };
    let cfg = Config {
        width: w,
        height: h,
        scale: o.scale,
        effect,
        defines: &defines,
    };
    let mut fx =
        Fx::new(ctx, &mut perihelion_rt_vk::compile::hlsl_compute, &cfg).unwrap_or_else(|e| {
            eprintln!("rt-trace: {e}");
            std::process::exit(1)
        });
    let [hw, hh] = fx.size();
    let mut scene = SceneBuffers::default();
    let table: Vec<(u32, f32)> = (0..=users).map(material).collect();
    let synced = scene
        .sync(fx.ctx(), view, &Dirty::default(), &mut |_| {})
        .and_then(|()| fx.set_materials(&table));
    if let Err(e) = synced {
        eprintln!("rt-trace: {e}");
        std::process::exit(1);
    }
    let gbuf = gpu.buffer(full * 32);
    let direct = gpu.buffer(full * 4);
    let out = gpu.buffer(full * 4);
    let accum = gpu.buffer(full * 16);
    // Every binding the core uses (0 to 16, 21 and the DDGI probes at 22) plus the harness's 17 to 20.
    let slots = 23;
    let mut binds = vec![Bind::Storage; slots];
    binds[5] = Bind::Uniform;
    // The harness's own passes see the core's buffers at the core's bindings and add the
    // stand-in G-buffer, direct light, output and path-tracing accumulation at 17 to 20.
    let all = |parity: u32| {
        let mut v = vec![(vk::Buffer::null(), 0u64); slots];
        for (i, b) in scene.bufs.iter().enumerate() {
            v[i] = (b.buf, b.size);
        }
        for (b, buf, size) in fx.bindings(parity) {
            v[b as usize] = (buf, size);
        }
        for (i, b) in [&gbuf, &direct, &out, &accum].into_iter().enumerate() {
            v[17 + i] = (b.buf, b.size);
        }
        v
    };
    let mine = include_str!("../shaders/rtgi_scene.hlsl");
    let defs: Vec<&str> = std::iter::once("PH_RT_SW")
        .chain(defines.iter().copied())
        .collect();
    let build = |entry: &str| {
        gpu.pipeline("rtgi_scene.hlsl", mine, entry, &defs, &binds, 16)
            .unwrap_or_else(|e| {
                eprintln!("rt-trace: {entry}: {e}");
                std::process::exit(1)
            })
    };
    let primary = build("primary");
    let shadow = build("shadow");
    let composite = build("composite");
    let pathtrace = build("pathtrace");
    let dp = gpu.descriptor_pool(8);
    let sets = |p: &Pipeline| [0, 1].map(|par| gpu.set_raw(dp, p, &binds, &all(par)));
    let (s_pri, s_sh, s_co, s_pt) = (
        sets(&primary),
        sets(&shadow),
        sets(&composite),
        sets(&pathtrace),
    );
    let gfull = [w.div_ceil(8), h.div_ceil(8), 1];
    let push = |step: u32, parity: u32, src: u32, dst: u32| {
        let mut b = [0u8; 16];
        for (k, v) in [step, parity, src, dst].iter().enumerate() {
            b[k * 4..k * 4 + 4].copy_from_slice(&v.to_le_bytes());
        }
        b
    };
    let target = [0.45 * gs, 0.0, 0.45 * gs];
    let sun = normalize([0.45, 0.75, -0.3]);
    let mut prev_vp: Option<M4> = None;
    let mut times: [Vec<f64>; 5] = Default::default();
    let mut last_fp = FrameParams::default();
    let compose = if o.ao {
        4
    } else if o.reflect {
        6
    } else {
        1
    };
    for frame in 0..o.frames {
        let ang = if o.orbit { frame as f32 * 0.01 } else { 0.0 };
        let r = 0.53 * gs * std::f32::consts::SQRT_2;
        let base = std::f32::consts::FRAC_PI_4 * 5.0 + ang;
        let pos = [
            target[0] + r * base.cos(),
            0.22 * gs,
            target[2] + r * base.sin(),
        ];
        let vp = view_proj(
            pos,
            target,
            w as f32 / h as f32,
            55f32.to_radians(),
            0.01 * gs,
            4.0 * gs,
        );
        let parity = (frame & 1) as usize;
        last_fp = FrameParams {
            view_proj: vp,
            inv_view_proj: inverse(&vp),
            prev_view_proj: prev_vp.unwrap_or(vp),
            cam_pos: [pos[0], pos[1], pos[2], 0.0],
            sun_dir: [sun[0], sun[1], sun[2], 0.02],
            sun_color: [1.7, 1.55, 1.35, gs],
            sky_color: [0.32, 0.42, 0.6, o.gi_dist],
            full_size: [w, h],
            size: [hw, hh],
            frame,
            rays_x4: o.rays_x4,
            reversed_z: 0,
            flags: if o.reuse { 2 } else { 0 },
        };
        prev_vp = Some(vp);
        let p = frame & 1;
        let ts = gpu.run(7, |cb, qp| {
            fx.write_frame(&last_fp);
            gpu.stamp(cb, qp, 0);
            gpu.dispatch(cb, &primary, s_pri[parity], &push(0, p, 0, 0), gfull);
            gpu.barrier(cb);
            gpu.dispatch(cb, &shadow, s_sh[parity], &push(0, p, 0, 0), gfull);
            gpu.barrier(cb);
            gpu.stamp(cb, qp, 1);
            fx.record(cb, &scene, &last_fp, Some((qp, 2)));
            gpu.dispatch(cb, &composite, s_co[parity], &push(compose, p, 0, 0), gfull);
            gpu.stamp(cb, qp, 6);
        });
        if frame >= 4 {
            times[0].push(ts[2] - ts[1]);
            times[1].push(ts[3] - ts[2]);
            times[2].push(ts[4] - ts[3]);
            times[3].push(ts[5] - ts[4]);
            times[4].push(ts[1]);
        }
    }
    let [pre, tr, te, at, gb] = times.each_mut().map(|v| median(v));
    let total = pre + tr + te + at;
    let rays = f64::from(hw * hh) * f64::from(o.rays_x4) / 4.0;
    println!(
        "rtgi {w}x{h} (effect {hw}x{hh}, {:.2} rays/px there): prepare {pre:.3} trace {tr:.3} temporal {te:.3} a-trous x3 {at:.3} = {total:.3} ms GPU (median of {} frames); trace ~{:.0} Mrays/s counting the hit's shadow ray once; stand-in G-buffer {gb:.2} ms",
        f64::from(o.rays_x4) / 4.0,
        o.frames.saturating_sub(4),
        rays / tr / 1e3,
    );
    if o.pt_spp > 0 {
        let mut fp = last_fp;
        let mut ms = 0.0;
        for s in 0..o.pt_spp {
            fp.frame = 1000 + s;
            let p = fx.write_frame(&fp);
            let ts = gpu.run(2, |cb, qp| {
                gpu.stamp(cb, qp, 0);
                gpu.dispatch(
                    cb,
                    &pathtrace,
                    s_pt[p as usize],
                    &push(o.pt_bounces, p, u32::from(s == 0), 0),
                    gfull,
                );
                gpu.stamp(cb, qp, 1);
            });
            ms += ts[1];
        }
        println!(
            "path-traced reference: {} spp x {} bounces at {w}x{h} in {ms:.0} ms GPU ({:.1} ms a sample)",
            o.pt_spp,
            o.pt_bounces,
            ms / f64::from(o.pt_spp)
        );
        // Back to the last effect frame's parameters for the composites below.
        fx.write_frame(&last_fp);
    }
    if let Some(png) = &o.png {
        let parity = last_fp.frame & 1;
        let stem = png.with_extension("");
        let modes: &[(u32, &str)] = if o.reflect {
            &[(6, "refl"), (0, "raster"), (7, "refl-only")]
        } else if o.ao {
            &[(4, "ao"), (0, "raster"), (5, "ao-only")]
        } else if o.pt_spp > 0 {
            &[(1, "gi"), (0, "raster"), (2, "gi-only"), (3, "pathtraced")]
        } else {
            &[(1, "gi"), (0, "raster"), (2, "gi-only")]
        };
        for &(mode, suffix) in modes {
            gpu.run(0, |cb, _| {
                gpu.dispatch(
                    cb,
                    &composite,
                    s_co[parity as usize],
                    &push(mode, parity, 0, 0),
                    gfull,
                );
            });
            let path = PathBuf::from(format!("{}-{suffix}.png", stem.display()));
            write_png(&path, &out, w, h);
            println!("wrote {}", path.display());
        }
    }
}

pub fn write_png(path: &Path, buf: &Buffer, w: u32, h: u32) {
    let rgba: Vec<u32> = buf.read((w * h) as usize);
    let bytes: Vec<u8> = rgba.iter().flat_map(|p| p.to_le_bytes()).collect();
    let Ok(f) = std::fs::File::create(path) else {
        eprintln!("rt-trace: can't write {}", path.display());
        return;
    };
    let mut e = png::Encoder::new(std::io::BufWriter::new(f), w, h);
    e.set_color(png::ColorType::Rgba);
    e.set_depth(png::BitDepth::Eight);
    if let Err(err) = e
        .write_header()
        .and_then(|mut wr| wr.write_image_data(&bytes))
    {
        eprintln!("rt-trace: png: {err}");
    }
}

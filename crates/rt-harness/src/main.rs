//! rt-trace: the ray tracing core's standalone GPU check.
//!
//! Loads glTF meshes (a mesh dump), builds one bottom-level BVH per mesh on all cores, lays
//! the meshes out as instances on a ground plane, uploads the packed scene, and traces a
//! primary (closest-hit) and a sun shadow (any-hit) ray per pixel in a Vulkan compute shader
//! with the software traversal. Writes a PNG, checks pixels against the CPU reference, and
//! prints build times, sizes and rays per second.
//!
//! `rt-trace --mesh-dir DIR [--limit N] [--size WxH] [--iters N] [--png FILE]`
//! `  [--rtgi [--rtgi-size WxH] [--frames N] [--rays-x4 N] [--orbit] [--rtgi-png FILE]`
//! `   [--pt-spp N] [--pt-bounces N]] [--define NAME[=VALUE]]... [--gi-dist D] [--ao] [--reflect] [--gi-scale 2|4] [--gi-reuse]`

mod glb;
mod gpu;
mod rtgi;

use std::path::{Path, PathBuf};
use std::time::Instant;

use perihelion_rt::math::{Affine, V3, cross, normalize, sub};
use perihelion_rt::scene::{
    self, Materials, MeshData, MeshFlags, MeshKind, Prepared, Scene, Settings,
};
use perihelion_rt::trace;

use gpu::{Bind, Gpu};

struct Args {
    mesh_dir: PathBuf,
    limit: usize,
    width: u32,
    height: u32,
    iters: usize,
    png: Option<PathBuf>,
    rtgi: Option<rtgi::Opts>,
    defines: Vec<String>,
}

fn args() -> Result<Args, String> {
    let mut a = Args {
        mesh_dir: PathBuf::new(),
        limit: usize::MAX,
        width: 1280,
        height: 720,
        iters: 10,
        png: None,
        rtgi: None,
        defines: Vec::new(),
    };
    let mut rt = rtgi::Opts {
        width: 2560,
        height: 1440,
        frames: 24,
        rays_x4: 2,
        orbit: false,
        png: None,
        pt_spp: 0,
        pt_bounces: 4,
        defines: Vec::new(),
        gi_dist: 0.0,
        ao: false,
        reflect: false,
        scale: 2,
        reuse: false,
    };
    let mut want_rtgi = false;
    let mut it = std::env::args().skip(1);
    while let Some(k) = it.next() {
        let mut v = || it.next().ok_or_else(|| format!("{k} needs a value"));
        match k.as_str() {
            "--mesh-dir" => a.mesh_dir = v()?.into(),
            "--limit" => a.limit = v()?.parse().map_err(|e| format!("{e}"))?,
            "--iters" => a.iters = v()?.parse().map_err(|e| format!("{e}"))?,
            "--png" => a.png = Some(v()?.into()),
            "--rtgi" => want_rtgi = true,
            "--rtgi-png" => rt.png = Some(v()?.into()),
            "--frames" => rt.frames = v()?.parse().map_err(|e| format!("{e}"))?,
            "--rays-x4" => rt.rays_x4 = v()?.parse().map_err(|e| format!("{e}"))?,
            "--orbit" => rt.orbit = true,
            "--define" => rt.defines.push(v()?),
            "--reflect" => {
                rt.reflect = true;
                want_rtgi = true;
            }
            "--gi-reuse" => rt.reuse = true,
            "--gi-scale" => rt.scale = v()?.parse().map_err(|e| format!("{e}"))?,
            "--ao" => {
                rt.ao = true;
                want_rtgi = true;
            }
            "--gi-dist" => rt.gi_dist = v()?.parse().map_err(|e| format!("{e}"))?,
            "--pt-spp" => rt.pt_spp = v()?.parse().map_err(|e| format!("{e}"))?,
            "--pt-bounces" => rt.pt_bounces = v()?.parse().map_err(|e| format!("{e}"))?,
            "--rtgi-size" => {
                let s = v()?;
                let (w, h) = s.split_once('x').ok_or("--rtgi-size WxH")?;
                rt.width = w.parse().map_err(|e| format!("{e}"))?;
                rt.height = h.parse().map_err(|e| format!("{e}"))?;
            }
            "--size" => {
                let s = v()?;
                let (w, h) = s.split_once('x').ok_or("--size WxH")?;
                a.width = w.parse().map_err(|e| format!("{e}"))?;
                a.height = h.parse().map_err(|e| format!("{e}"))?;
            }
            _ => return Err(format!("unknown argument {k}")),
        }
    }
    if a.mesh_dir.as_os_str().is_empty() {
        return Err("--mesh-dir DIR is required".into());
    }
    a.defines.clone_from(&rt.defines);
    if want_rtgi {
        a.rtgi = Some(rt);
    }
    Ok(a)
}

/// Meshes loaded and built in parallel: (name hash, bounds, prepared).
fn load(dir: &Path, limit: usize) -> Vec<(u64, perihelion_rt::math::Aabb, Prepared)> {
    let mut files: Vec<PathBuf> = std::fs::read_dir(dir)
        .map_or_default(|r| r.filter_map(|e| e.ok().map(|e| e.path())).collect());
    files.retain(|p| p.extension().is_some_and(|e| e == "glb"));
    files.sort();
    files.truncate(limit);
    let threads = std::thread::available_parallelism().map_or(4, std::num::NonZero::get);
    let chunk = files.len().div_ceil(threads).max(1);
    std::thread::scope(|s| {
        #[allow(
            clippy::needless_collect,
            reason = "spawn every thread before joining any"
        )]
        let handles: Vec<_> = files
            .chunks(chunk)
            .map(|c| {
                s.spawn(move || {
                    let mut out = Vec::new();
                    for f in c {
                        let Ok(bytes) = std::fs::read(f) else {
                            continue;
                        };
                        let Some(m) = glb::read(&bytes) else { continue };
                        if m.indices.len() < 3 {
                            continue;
                        }
                        let p = scene::prepare(
                            &MeshData {
                                positions: &m.positions,
                                indices: Some(&m.indices),
                                uvs: m.uvs.as_deref(),
                                materials: Materials::One(0),
                            },
                            MeshKind::Static,
                            MeshFlags {
                                alpha_tested: false,
                                double_sided: true,
                            },
                        );
                        if p.bvh().order.is_empty() {
                            continue;
                        }
                        let key = f
                            .file_stem()
                            .and_then(|s| s.to_str())
                            .and_then(|s| u64::from_str_radix(s, 16).ok())
                            .unwrap_or(out.len() as u64);
                        out.push((key, p.bvh().bounds, p));
                    }
                    out
                })
            })
            .collect();
        handles
            .into_iter()
            .flat_map(|h| h.join().unwrap_or_default())
            .collect()
    })
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Params {
    cam_pos: [f32; 4],
    cam_fwd: [f32; 4],
    cam_right: [f32; 4],
    cam_up: [f32; 4],
    sun: [f32; 4],
    width: u32,
    height: u32,
    pass_index: u32,
    frame: u32,
}

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

fn main() {
    let a = match args() {
        Ok(a) => a,
        Err(e) => {
            eprintln!("rt-trace: {e}");
            std::process::exit(2);
        }
    };
    let t0 = Instant::now();
    let meshes = load(&a.mesh_dir, a.limit);
    let build_s = t0.elapsed().as_secs_f64();
    let tris: usize = meshes.iter().map(|m| m.2.triangles()).sum();
    println!(
        "meshes {} triangles {tris} load+build {build_s:.2} s (all cores)",
        meshes.len()
    );
    if meshes.is_empty() {
        eprintln!("rt-trace: no meshes");
        std::process::exit(1);
    }

    // Lay out: a square grid of unit cells, each mesh scaled to fit its cell and turned.
    let mut scene = Scene::new(Settings {
        evict_after: 0,
        ..Settings::default()
    });
    scene.begin_frame();
    let n = meshes.len();
    let g = (n as f32).sqrt().ceil() as usize;
    for (i, (key, b, p)) in meshes.into_iter().enumerate() {
        let id = scene.insert(key, p);
        let ext = sub(b.max, b.min);
        let s = 0.9 / ext[0].max(ext[1]).max(ext[2]).max(1e-6);
        let yaw = (i as f32) * 2.399_963;
        let (sn, cs) = yaw.sin_cos();
        let cx = (i % g) as f32 + 0.5;
        let cz = (i / g) as f32 + 0.5;
        let c = b.center();
        // translate(cell) * rotateY(yaw) * scale(s) * translate(-bottom centre)
        let o = [c[0], b.min[1], c[2]];
        let r = [[cs * s, 0.0, sn * s], [0.0, s, 0.0], [-sn * s, 0.0, cs * s]];
        let t = |row: [f32; 3], cell: f32| cell - (row[0] * o[0] + row[1] * o[1] + row[2] * o[2]);
        let xf = Affine([
            [r[0][0], r[0][1], r[0][2], t(r[0], cx)],
            [r[1][0], r[1][1], r[1][2], t(r[1], 0.0)],
            [r[2][0], r[2][1], r[2][2], t(r[2], cz)],
        ]);
        scene.add_instance(id, xf, 1, i as u32 + 1);
    }
    let gs = g as f32;
    let ground: [V3; 4] = [
        [-1.0, 0.0, -1.0],
        [gs + 1.0, 0.0, -1.0],
        [gs + 1.0, 0.0, gs + 1.0],
        [-1.0, 0.0, gs + 1.0],
    ];
    let gi = [0u32, 1, 2, 0, 2, 3];
    let gid = scene.mesh(u64::MAX, MeshKind::Static, MeshFlags::default(), || {
        MeshData {
            positions: &ground,
            indices: Some(&gi),
            uvs: None,
            materials: Materials::One(0),
        }
    });
    scene.add_instance(gid, Affine::IDENTITY, 1, 0);
    let t1 = Instant::now();
    let st = scene.end_frame();
    let tlas_ms = t1.elapsed().as_secs_f64() * 1e3;
    let view = scene.gpu();
    println!(
        "instances {} tlas {:.2} ms ({} nodes) blas nodes {} gpu bytes {:.1} MB",
        st.instances,
        tlas_ms,
        st.tlas_nodes,
        view.blas_nodes.len(),
        scene.gpu_bytes() as f64 / 1e6
    );

    // Camera over one corner looking across the grid, sun from the side.
    let pos = [-0.08 * gs, 0.22 * gs, -0.08 * gs];
    let target = [0.45 * gs, 0.0, 0.45 * gs];
    let fwd = normalize(sub(target, pos));
    let right = normalize(cross([0.0, 1.0, 0.0], fwd));
    let up = cross(fwd, right);
    let sun = normalize([0.45, 0.75, -0.3]);
    let aspect = a.width as f32 / a.height as f32;
    let tan = (55f32.to_radians() * 0.5).tan();
    let mut params = Params {
        cam_pos: [pos[0], pos[1], pos[2], tan],
        cam_fwd: [fwd[0], fwd[1], fwd[2], aspect],
        cam_right: [right[0], right[1], right[2], 0.0],
        cam_up: [up[0], up[1], up[2], 0.0],
        sun: [sun[0], sun[1], sun[2], gs],
        width: a.width,
        height: a.height,
        pass_index: 0,
        frame: 0,
    };

    // SAFETY: the context owns its objects for the life of the process.
    let gpu = match unsafe { Gpu::new() } {
        Ok(g) => g,
        Err(e) => {
            eprintln!("rt-trace: {e}");
            std::process::exit(1);
        }
    };
    println!("device {} (vendor {:#06x})", gpu.name, gpu.vendor);
    let bufs = [
        gpu.upload(view.blas_nodes),
        gpu.upload(view.tris),
        gpu.upload(view.attrs),
        gpu.upload(view.tlas_nodes),
        gpu.upload(view.instances),
    ];
    let px = (a.width * a.height) as usize;
    let p0 = gpu.upload(std::slice::from_ref(&params));
    params.pass_index = 1;
    let p1 = gpu.upload(std::slice::from_ref(&params));
    let out = gpu.buffer(px as u64 * 4);
    let gb = gpu.buffer(px as u64 * 32);
    let binds = [
        Bind::Storage,
        Bind::Storage,
        Bind::Storage,
        Bind::Storage,
        Bind::Storage,
        Bind::Uniform,
        Bind::Storage,
        Bind::Storage,
    ];
    let shader = perihelion_rt::effects::SHADERS
        .iter()
        .find(|(n, _)| *n == "ph_rt_test.hlsl")
        .map_or("", |(_, s)| *s);
    let defs: Vec<&str> = std::iter::once("PH_RT_SW")
        .chain(a.defines.iter().map(String::as_str))
        .collect();
    let pipe = match gpu.pipeline("ph_rt_test.hlsl", shader, "main", &defs, &binds, 0) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("rt-trace: shader: {e}");
            std::process::exit(1);
        }
    };
    let dp = gpu.descriptor_pool(4);
    let s0 = gpu.set(
        dp,
        &pipe,
        &binds,
        &[
            &bufs[0], &bufs[1], &bufs[2], &bufs[3], &bufs[4], &p0, &out, &gb,
        ],
    );
    let s1 = gpu.set(
        dp,
        &pipe,
        &binds,
        &[
            &bufs[0], &bufs[1], &bufs[2], &bufs[3], &bufs[4], &p1, &out, &gb,
        ],
    );
    let groups = [a.width.div_ceil(8), a.height.div_ceil(8), 1];
    let mut prim_ms = Vec::new();
    let mut shadow_ms = Vec::new();
    for it in 0..=a.iters {
        let ts = gpu.run(3, |cb, qp| {
            gpu.stamp(cb, qp, 0);
            gpu.dispatch(cb, &pipe, s0, &[], groups);
            gpu.barrier(cb);
            gpu.stamp(cb, qp, 1);
            gpu.dispatch(cb, &pipe, s1, &[], groups);
            gpu.stamp(cb, qp, 2);
        });
        if it > 0 {
            prim_ms.push(ts[1]);
            shadow_ms.push(ts[2] - ts[1]);
        }
    }
    let g: Vec<[f32; 4]> = gb.read(px * 2);
    let hits = (0..px).filter(|&i| g[i * 2][3] >= 0.0).count();
    let shadow_rays = (0..px)
        .filter(|&i| {
            g[i * 2][3] >= 0.0 && {
                let n = g[i * 2 + 1];
                n[0] * sun[0] + n[1] * sun[1] + n[2] * sun[2] > 0.0
            }
        })
        .count();
    let pm = median(&mut prim_ms);
    let sm = median(&mut shadow_ms);
    println!(
        "{}x{}: primary {pm:.2} ms ({:.1} Mrays/s, {hits} hits), shadow {sm:.2} ms ({shadow_rays} rays, {:.1} Mrays/s), median of {}",
        a.width,
        a.height,
        px as f64 / pm / 1e3,
        shadow_rays as f64 / sm / 1e3,
        a.iters
    );

    // Check against the CPU reference on a spread of pixels.
    let (mut agree, mut checked) = (0u32, 0u32);
    let t2 = Instant::now();
    for k in 0..2000usize {
        let i = (k * 7919) % px;
        let (x, y) = ((i % a.width as usize) as f32, (i / a.width as usize) as f32);
        let ndc = [
            (x + 0.5) / a.width as f32 * 2.0 - 1.0,
            (y + 0.5) / a.height as f32 * 2.0 - 1.0,
        ];
        let d = normalize([
            fwd[0] + right[0] * ndc[0] * tan * aspect - up[0] * ndc[1] * tan,
            fwd[1] + right[1] * ndc[0] * tan * aspect - up[1] * ndc[1] * tan,
            fwd[2] + right[2] * ndc[0] * tan * aspect - up[2] * ndc[1] * tan,
        ]);
        let r = trace::Ray {
            o: pos,
            tmin: 0.0,
            d,
            tmax: 1e30,
        };
        let cpu = trace::closest(&view, &r, 0xff).map_or(-1.0, |h| h.t);
        let gput = g[i * 2][3];
        checked += 1;
        if (cpu < 0.0 && gput < 0.0) || (cpu - gput).abs() <= 1e-3 * cpu.abs().max(1.0) {
            agree += 1;
        }
    }
    let cpu_rays_s = f64::from(checked) / t2.elapsed().as_secs_f64();
    println!(
        "cpu reference agrees on {agree} of {checked} pixels (cpu 1 thread {:.2} Mrays/s)",
        cpu_rays_s / 1e6
    );

    if let Some(path) = &a.png {
        rtgi::write_png(path, &out, a.width, a.height);
        println!("wrote {}", path.display());
    }
    if let Some(o) = &a.rtgi {
        rtgi::run(&gpu, &view, gs, n as u32, o);
    }
}

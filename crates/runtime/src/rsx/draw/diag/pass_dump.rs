//! `RSX_ENGINE_PASS_DUMP=<dir>`: which pass of a frame of many first comes out wrong.
//!
//! A pass is a run of draws and clears into the same targets. When one ends, its colour targets
//! are written to the directory as `pass<n>_t<k>.ppm` and its depth buffer as `pass<n>_z.pgm`,
//! with a line in `passes.txt`: targets, depth range, clears, and the first draw's state and
//! textures. Each present writes `present<n>.ppm`. Every picture waits for the GPU.
//!
//! It starts after `_AFTER` seconds, or with the frame after one of `_MINDRAWS` guest draws, and
//! stops after `_MAX` passes. `_DRAWS=1` adds a line a draw in `draws.txt`.

use std::fmt::Write as _;
use std::fs::File;
use std::io::{self, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use super::view::{Draw, Surface, Targets, View, units};

const SCISSOR_HORIZONTAL: u32 = 0x08C0;
const SCISSOR_VERTICAL: u32 = 0x08C4;
const POLY_OFFSET_FILL: u32 = 0x0A68;
const POLY_OFFSET_FACTOR: u32 = 0x0A78;
const POLY_OFFSET_BIAS: u32 = 0x0A7C;

/// `RSX_ENGINE_PASS_DUMP` and its `_MINDRAWS`, `_AFTER`, `_MAX` and `_DRAWS`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Options {
    pub dir: PathBuf,
    pub min_draws: u32,
    /// 0 waits for a frame of `min_draws` instead.
    pub after_s: u32,
    pub max_passes: u32,
    pub each_draw: bool,
}

pub struct PassDump {
    options: Options,
    start: Instant,
    state: State,
}

enum State {
    Waiting,
    Writing(Dump),
    Done,
}

struct Dump {
    index: BufWriter<File>,
    draws: Option<BufWriter<File>>,
    number: u32,
    open: Option<Pass>,
}

struct Pass {
    targets: Targets,
    /// The image each colour slot held when the pass began, then the depth slot's.
    color: Vec<u32>,
    depth: u32,
    draws: u32,
    clears: u32,
    about: String,
}

impl Pass {
    fn new(v: &View, targets: Targets) -> Self {
        Self {
            targets,
            color: targets
                .color()
                .iter()
                .map(|&i| v.surfaces.get(i).map_or(0, |s| s.handle))
                .collect(),
            depth: depth_image(v, &targets),
            draws: 0,
            clears: 0,
            about: String::new(),
        }
    }

    /// Whether work into `t` belongs to this pass. A clear of colour alone names no depth
    /// buffer: it goes with whatever the draws around it use.
    fn takes(&self, v: &View, t: &Targets, clear: bool) -> bool {
        let depth_agrees = t.depth() == self.targets.depth() && depth_image(v, t) == self.depth
            || clear && t.depth().is_none()
            || self.targets.depth().is_none() && self.draws == 0;
        self.targets.color() == t.color()
            && depth_agrees
            && t.color()
                .iter()
                .zip(&self.color)
                .all(|(&i, &image)| v.surfaces.get(i).is_some_and(|s| s.handle == image))
    }
}

fn depth_image(v: &View, t: &Targets) -> u32 {
    t.depth()
        .and_then(|i| v.depths.get(i))
        .map_or(0, |z| z.handle)
}

impl PassDump {
    pub fn new(options: Options) -> Self {
        Self {
            options,
            start: Instant::now(),
            state: State::Waiting,
        }
    }

    pub const fn done(&self) -> bool {
        matches!(self.state, State::Done)
    }

    /// The first failure to write ends the dump.
    fn ran(&mut self, result: io::Result<()>) {
        if let Err(e) = result {
            eprintln!(
                "[rsx engine] pass dump to {}: {e}",
                self.options.dir.display()
            );
            self.state = State::Done;
        }
    }

    fn begin(&mut self, why: &str) -> io::Result<()> {
        let create = |name| File::create(self.options.dir.join(name)).map(BufWriter::new);
        let mut dump = Dump {
            index: create("passes.txt")?,
            draws: self
                .options
                .each_draw
                .then(|| create("draws.txt"))
                .transpose()?,
            number: 0,
            open: None,
        };
        writeln!(dump.index, "{why}")?;
        self.state = State::Writing(dump);
        Ok(())
    }

    /// Begins once the time asked for has passed.
    fn due(&mut self, v: &View) -> io::Result<()> {
        let after = self.options.after_s;
        if matches!(self.state, State::Waiting)
            && after != 0
            && self.start.elapsed() >= Duration::from_secs(after.into())
        {
            self.begin(&format!("from a draw of frame {}, {after} s in", v.frame))?;
        }
        Ok(())
    }

    /// The pass `targets` belong to, the one before it closed if they begin another.
    fn pass(&mut self, v: &View, targets: &Targets, clear: bool) -> io::Result<Option<&mut Dump>> {
        self.due(v)?;
        if let State::Writing(d) = &self.state
            && d.open.as_ref().is_some_and(|p| !p.takes(v, targets, clear))
        {
            self.close(v)?;
        }
        let State::Writing(d) = &mut self.state else {
            return Ok(None);
        };
        let pass = d.open.get_or_insert_with(|| Pass::new(v, *targets));
        if pass.targets.depth().is_none() && targets.depth().is_some() {
            pass.targets = *targets;
            pass.depth = depth_image(v, targets);
        }
        Ok(Some(d))
    }

    /// A draw, before the backend has it.
    pub fn draw(&mut self, v: &View, draw: &Draw) {
        let r = self.try_draw(v, draw);
        self.ran(r);
    }

    fn try_draw(&mut self, v: &View, draw: &Draw) -> io::Result<()> {
        let Some(d) = self.pass(v, &draw.targets, false)? else {
            return Ok(());
        };
        let number = d.number;
        let Some(pass) = &mut d.open else {
            return Ok(());
        };
        if let Some(out) = &mut d.draws {
            writeln!(out, "{}", draw_line(v, draw, number, pass.draws))?;
        }
        if pass.draws == 0 {
            describe(&mut pass.about, v, draw);
        }
        pass.draws += 1;
        Ok(())
    }

    /// A clear, before the backend has it. `targets` names a depth buffer only when that is
    /// cleared.
    pub fn clear(&mut self, v: &View, targets: &Targets) {
        let r = self.pass(v, targets, true).map(|d| {
            if let Some(pass) = d.and_then(|d| d.open.as_mut()) {
                pass.clears += 1;
                let (h, w) = (v.rsx.reg(SCISSOR_HORIZONTAL), v.rsx.reg(SCISSOR_VERTICAL));
                let _ = write!(
                    pass.about,
                    " [clear after {} draws, scissor {},{} {}x{}]",
                    pass.draws,
                    h & 0xFFFF,
                    w & 0xFFFF,
                    h >> 16,
                    w >> 16
                );
            }
        });
        self.ran(r);
    }

    /// The end of a frame that shows colour target `shown`.
    pub fn present(&mut self, v: &View, shown: u32) {
        let r = self.try_present(v, shown);
        self.ran(r);
    }

    fn try_present(&mut self, v: &View, shown: u32) -> io::Result<()> {
        if matches!(self.state, State::Waiting) {
            if self.options.after_s == 0 && v.guest_draws >= self.options.min_draws {
                self.begin(&format!(
                    "frame {} (after a frame of {} guest draws)",
                    v.frame.wrapping_add(1),
                    v.guest_draws
                ))?;
            }
            return Ok(());
        }
        self.close(v)?;
        if let (State::Writing(d), Some(s)) = (&mut self.state, v.surfaces.get(shown)) {
            let n = d.number;
            let picture = self.options.dir.join(format!("present{n:03}.ppm"));
            writeln!(
                d.index,
                "present{n:03}: surface {shown} 0x{:08X}, {} guest draws{}",
                s.offset,
                v.guest_draws,
                color_picture(v, s, &picture)?
            )?;
            d.index.flush()?;
        }
        Ok(())
    }

    /// Writes the open pass, if there is one.
    fn close(&mut self, v: &View) -> io::Result<()> {
        let State::Writing(d) = &mut self.state else {
            return Ok(());
        };
        let Some(pass) = d.open.take() else {
            return Ok(());
        };
        let n = d.number;
        write!(
            d.index,
            "pass {n:03}: draws {} clears {} |",
            pass.draws, pass.clears
        )?;
        for ((k, &slot), &image) in ('A'..).zip(pass.targets.color()).zip(&pass.color) {
            // The engine may have given the slot to another target since the pass's last draw.
            let Some(s) = v.surfaces.get(slot).filter(|s| s.handle == image) else {
                write!(d.index, " {k} gone, its slot was reused")?;
                continue;
            };
            let i = k as u32 - 'A' as u32;
            let picture = self.options.dir.join(format!("pass{n:03}_t{i}.ppm"));
            write!(
                d.index,
                " {k} 0x{:08X} fmt {} {}x{} p{}{}",
                s.offset,
                s.format,
                s.w,
                s.h,
                s.pitch,
                color_picture(v, s, &picture)?
            )?;
        }
        if let Some(slot) = pass.targets.depth() {
            if let Some(z) = v.depths.get(slot).filter(|z| z.handle == pass.depth) {
                let picture = self.options.dir.join(format!("pass{n:03}_z.pgm"));
                write!(d.index, " | zeta 0x{:08X} p{} ", z.offset, z.pitch)?;
                match depth_picture(v, z, &picture)? {
                    Some((lo, hi)) => write!(d.index, "depth {lo}..{hi}")?,
                    None => write!(d.index, "not read back")?,
                }
                write!(
                    d.index,
                    " ({}x{}, written {}x{})",
                    z.w, z.h, z.used_w, z.used_h
                )?;
            } else {
                write!(d.index, " | zeta gone, its slot was reused")?;
            }
        }
        writeln!(d.index, " |{}", pass.about)?;
        d.number += 1;
        if d.number >= self.options.max_passes {
            writeln!(d.index, "stopped after {} passes", d.number)?;
            eprintln!(
                "[rsx engine] pass dump: {} passes written to {}",
                d.number,
                self.options.dir.display()
            );
        }
        // Whatever ends the game, what is on disk is whole passes.
        d.index.flush()?;
        if let Some(draws) = &mut d.draws {
            draws.flush()?;
        }
        if d.number >= self.options.max_passes {
            self.state = State::Done;
        }
        Ok(())
    }
}

fn draw_line(v: &View, draw: &Draw, pass: u32, number: u32) -> String {
    let rs = draw.rs;
    let mut s = format!(
        "pass {pass:03} draw {number}: pipe {} cmask {:08X} blend {} {:X}/{:X} dt {} dw {} at {} |",
        draw.pipeline,
        rs.color_mask,
        rs.blend_enable,
        rs.sf_rgb,
        rs.df_rgb,
        rs.depth_test,
        rs.depth_write,
        rs.alpha_test_enable
    );
    if v.rsx.reg(POLY_OFFSET_FILL) & 1 != 0 {
        let f = |m| f32::from_bits(v.rsx.reg(m));
        let _ = write!(s, " po {}/{}", f(POLY_OFFSET_FACTOR), f(POLY_OFFSET_BIAS));
    }
    for u in units(draw.bound) {
        let t = v.rsx.texture(u);
        let _ = write!(
            s,
            " t{u} {}:0x{:08X} f{:02X} {}x{}",
            t.location, t.offset, t.format, t.width, t.height
        );
    }
    s
}

/// A pass's first draw.
fn describe(s: &mut String, v: &View, draw: &Draw) {
    let (sf, vp, rs) = (v.rsx.surface(), v.rsx.viewport(), draw.rs);
    let window = v.rsx.window_offset();
    let _ = write!(
        s,
        " rt_sel {} cfmt {} zfmt {} clip {},{} {}x{} window {},{} | pipe {} dt {} dw {} df {} cmask {:08X} blend {} \
         {:X}/{:X} stencil {} vpz {}+{} |",
        sf.color_target,
        sf.color_format,
        sf.depth_format,
        sf.clip_x,
        sf.clip_y,
        sf.clip_w,
        sf.clip_h,
        window[0],
        window[1],
        draw.pipeline,
        rs.depth_test,
        rs.depth_write,
        rs.depth_func,
        rs.color_mask,
        rs.blend_enable,
        rs.sf_rgb,
        rs.df_rgb,
        rs.stencil_enable,
        vp.scale[2],
        vp.translate[2]
    );
    for u in units(draw.bound) {
        let t = v.rsx.texture(u);
        let _ = write!(
            s,
            " t{u} {}:0x{:08X} f{:02X} {}x{} p{}{} r{:04X} zf{} {}",
            t.location,
            t.offset,
            t.format,
            t.width,
            t.height,
            t.pitch,
            if t.cubemap != 0 { " cube" } else { "" },
            t.remap & 0xFFFF,
            t.wrap >> 28,
            v.holders(t.location, t.offset)
        );
    }
}

/// `rsx_be_format` values of colour targets.
const RGBA8: i32 = 3;
const RGBA16F: i32 = 10;
const R32F: i32 = 11;
const RGBA32F: i32 = 12;

/// A half as a float. Not a number is 0, which is black.
fn half(h: u16) -> f32 {
    let (e, m) = (i32::from(h >> 10 & 0x1F), f32::from(h & 0x3FF));
    let v = match e {
        0 => m / 16_777_216.0,
        31 if m != 0.0 => 0.0,
        31 => f32::INFINITY,
        _ => (1.0 + m / 1024.0) * 2f32.powi(e - 15),
    };
    if h & 0x8000 == 0 { v } else { -v }
}

/// 0 to 1 as a byte.
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "0 to 255; a cast of no number is 0"
)]
fn unit(v: f32) -> u8 {
    v.clamp(0.0, 1.0).mul_add(255.0, 0.5) as u8
}

/// Writes a colour target as a PPM without its alpha, floats cut to 0 to 1. What to add to its
/// line in the index: why there is no picture.
fn color_picture(v: &View, s: &Surface, to: &Path) -> io::Result<&'static str> {
    let bpp = match s.format {
        RGBA8 | R32F => 4,
        RGBA16F => 8,
        RGBA32F => 16,
        _ => return Ok(" (no picture of this format)"),
    };
    let Some(px) = v.read_color(s, bpp) else {
        return Ok(" (not read back)");
    };
    let float = |b: &[u8]| unit(f32::from_ne_bytes([b[0], b[1], b[2], b[3]]));
    let rgb: Vec<u8> = px
        .chunks_exact(bpp as usize)
        .flat_map(|p| match s.format {
            RGBA8 => [p[0], p[1], p[2]],
            RGBA16F => [0, 2, 4].map(|i| unit(half(u16::from_ne_bytes([p[i], p[i + 1]])))),
            RGBA32F => [0, 4, 8].map(|i| float(&p[i..])),
            _ => [float(p); 3],
        })
        .collect();
    let mut f = File::create(to)?;
    write!(f, "P6\n{} {}\n255\n", s.w, s.h)?;
    f.write_all(&rgb)?;
    Ok("")
}

/// Writes the drawn part of a depth buffer as a PGM, stretched from its least to its greatest
/// value so a shallow range still shows. That range.
fn depth_picture(v: &View, z: &super::view::Depth, to: &Path) -> io::Result<Option<(f32, f32)>> {
    let drawn = |used: u32, all: u32| if used == 0 { all } else { used.min(all) };
    let (w, h) = (drawn(z.used_w, z.w), drawn(z.used_h, z.h));
    let Some(px) = v.read_depth(z, w, h) else {
        return Ok(None);
    };
    let (lo, hi) = px
        .iter()
        .fold((1f32, 0f32), |(lo, hi), &d| (lo.min(d), hi.max(d)));
    let span = if hi > lo { hi - lo } else { 1.0 };
    let grey: Vec<u8> = px.iter().map(|d| unit((d - lo) / span)).collect();
    let mut f = File::create(to)?;
    write!(f, "P5\n{w} {h}\n255\n")?;
    f.write_all(&grey)?;
    Ok(Some((lo, hi)))
}

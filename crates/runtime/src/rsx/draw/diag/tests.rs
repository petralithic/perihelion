use std::ffi::{OsString, c_int, c_void};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU32, Ordering::Relaxed};

use super::counts::{Counts, SUBMITTED};
use super::frame_log::FrameLog;
use super::hitch::{Hitch, Waits};
use super::pass_dump::{Options, PassDump};
use super::shader_dump::{self, Fragment};
use super::stats::{Held, Stats, Watch};
use super::units::Unbound;
use super::view::{Depth, Draw, Rows, Surface, Targets, View};
use super::{Config, flag};
use crate::rsx::be_proxy::backend::Backend;
use crate::rsx::dispatch::Rsx;
use crate::rsx::draw::render_state::RenderState;

fn config(vars: &[(&str, &str)]) -> Config {
    Config::new(|k| {
        vars.iter()
            .find(|(n, _)| *n == k)
            .map(|(_, v)| OsString::from(v))
    })
}

#[test]
fn nothing_asked_for_is_no_flag() {
    let hitch = if cfg!(target_os = "android") {
        flag::HITCH
    } else {
        0
    };
    assert_eq!(config(&[]).flags(), hitch);
    assert_eq!(config(&[("RSX_ENGINE_PASS_DUMP", "")]).flags(), hitch);
}

#[test]
fn each_variable_sets_its_flag() {
    let f = |k, v| config(&[("RSX_HITCH", "off"), (k, v)]).flags();
    assert_eq!(f("RSX_ENG_STATS", "1"), flag::STATS);
    assert_eq!(f("RSX_ENGINE_PASS_DUMP", "/x"), flag::DRAWS);
    assert_eq!(f("RSX_ENG_FRAMELOG_GATE", "/x"), flag::DRAWS);
    assert_eq!(f("RSX_ENGINE_SHADER_DUMP", "/x"), flag::SHADERS);
    assert_eq!(f("RSX_ENG_VERIFY", "7"), 7 << flag::VERIFY_SHIFT);
    assert_eq!(f("RSX_ENG_VERIFY", "0x8"), flag::VERIFY_UNITS | flag::DRAWS);
}

/// `atol` read `off` as 0: every frame was a hitch.
#[test]
fn a_hitch_time_that_is_no_number_turns_it_off() {
    let ms = |v| config(&[("RSX_HITCH", v)]).hitch_ms;
    assert_eq!(ms("off"), None);
    assert_eq!(ms("-1"), None);
    assert_eq!(ms("50"), Some(50));
    assert_eq!(ms("0"), Some(0));
}

#[test]
fn a_hitch_says_what_its_frame_did() {
    let mut h = Hitch::new(50);
    let mut c = Counts::default();
    c.outcome[SUBMITTED] = 10;
    c.tex_uploads = 3;
    let mut w = Waits {
        drain: 9_000,
        ..Waits::default()
    };
    assert_eq!(h.frame(1, 49_999, 1, c, w), None);
    c.outcome[SUBMITTED] = 14;
    c.tex_uploads = 4;
    c.color_targets = 2;
    c.depth_snapshots = 1;
    c.depth_as_color = 1;
    w.drain += 20_000;
    w.present += 5_000;
    w.gpu += 1_500;
    let line = h.frame(2, 70_800, 2, c, w).unwrap();
    assert_eq!(
        line,
        "[hitch] frame 2 70.8 ms: 4 draws, sink 0.0 ms, 1 tex uploads 0.0 ms, 0 new pipelines \
         0.0 ms (backend 0.0), 2 new targets (0 depth) 0.0 ms, 2 snapshots 0.0 ms, GPU waits \
         1.5 ms | drain 20.0 ms, present 5.0 ms, idle 45.8 ms"
    );
}

/// The rate was a guess, 3,000 ticks a microsecond, until a frame of 1 ms to 1 s had passed. An
/// ARM64 counter runs at 24 to 1,000, so the first hitch, often a load of a second or more, had
/// its parts divided by up to 125.
#[test]
#[cfg(target_arch = "aarch64")]
fn arm64_times_are_right_from_the_first_frame() {
    let super::hitch::Rate::Exact(per_us) = super::hitch::Rate::new() else {
        panic!("no counter frequency")
    };
    let mut h = Hitch::new(50);
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let c = Counts {
        draw_ticks: (per_us * 1_200_000.0) as u64,
        ..Counts::default()
    };
    let line = h.frame(1, 1_500_000, 1, c, Waits::default()).unwrap();
    assert!(line.contains("sink 1200.0 ms"), "{line}");
}

/// Both reports read one set of counts.
#[test]
fn a_report_counts_from_the_one_before() {
    let mut s = Stats::default();
    let mut c = Counts::default();
    let (held, ww) = (Held::default(), Watch::default());
    c.calls = 5;
    c.outcome[SUBMITTED] = 4;
    c.stage_ticks[0] = 1000;
    s.report(100, c, &held, &ww);
    c.calls = 15;
    c.outcome[SUBMITTED] = 7;
    c.outcome[6] = 7;
    c.stage_ticks[0] = 1500;
    c.stage_ticks[2] = 1500;
    let text = s.report(4100, c, &held, &ww);
    assert!(
        text.contains("no-target=7 no-pipeline=0 submitted=3"),
        "{text}"
    );
    assert!(
        text.contains("10 calls, 0.20 kcycles each [50% of the thread]: geometry 25%"),
        "{text}"
    );
    assert!(text.contains("textures 75%"), "{text}");
}

/// A directory of the test's own.
struct Dir(PathBuf);

impl Dir {
    fn new() -> Self {
        static N: AtomicU32 = AtomicU32::new(0);
        let n = N.fetch_add(1, Relaxed);
        let d = std::env::temp_dir().join(format!("rsx-diag-{}-{n}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        Self(d)
    }
    fn text(&self, name: &str) -> String {
        std::fs::read_to_string(self.0.join(name)).unwrap()
    }
    fn has(&self, name: &str) -> bool {
        self.0.join(name).exists()
    }
}

impl Drop for Dir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// A backend whose image `n` is all bytes `n`, and depth all 0.25 but the first, 0.5. Image 99
/// cannot be read.
unsafe extern "C" fn read(
    _: *mut c_void,
    image: u32,
    _: u32,
    _: u32,
    w: u32,
    h: u32,
    to: *mut c_void,
    pitch: u32,
) -> c_int {
    if image == 99 {
        return -1;
    }
    assert!(pitch >= w);
    // SAFETY: the caller's buffer holds `h` rows.
    unsafe { std::ptr::write_bytes(to.cast::<u8>(), image as u8, (pitch * h) as usize) };
    0
}

unsafe extern "C" fn read_depth(
    _: *mut c_void,
    _: u32,
    _: u32,
    _: u32,
    w: u32,
    h: u32,
    to: *mut f32,
    _: u32,
) -> c_int {
    // SAFETY: the caller's buffer holds `w * h`.
    let px = unsafe { std::slice::from_raw_parts_mut(to, (w * h) as usize) };
    px.fill(0.25);
    px[0] = 0.5;
    0
}

struct World {
    be: Backend,
    rsx: Box<Rsx>,
    surfaces: Vec<Surface>,
    depths: Vec<Depth>,
    frame: u32,
    guest_draws: u32,
}

impl World {
    fn new() -> Self {
        let surface = |offset, handle| Surface {
            offset,
            handle,
            w: 2,
            h: 1,
            pitch: 8,
            format: 3,
            serial: u64::from(handle),
            ..Surface::default()
        };
        let depth = Depth {
            offset: 0x9000,
            handle: 50,
            w: 2,
            h: 2,
            pitch: 8,
            used_w: 2,
            used_h: 1,
            serial: 7,
            ..Depth::default()
        };
        Self {
            be: Backend {
                readback: Some(read),
                depth_readback: Some(read_depth),
                ..Backend::EMPTY
            },
            rsx: crate::rsx::dispatch::tests::file(),
            surfaces: vec![surface(0x1000, 11), surface(0x2000, 12)],
            depths: vec![depth],
            frame: 0,
            guest_draws: 1,
        }
    }

    fn view(&self) -> View<'_> {
        View {
            be: &self.be,
            rsx: &self.rsx,
            surfaces: Rows::new(&self.surfaces),
            depths: Rows::new(&self.depths),
            frame: self.frame,
            guest_draws: self.guest_draws,
        }
    }

    /// Unit `u` reads `offset`.
    fn texture(&mut self, u: usize, offset: u32) {
        self.rsx.regs[0x1A00 / 4 + u * 8] = offset;
        self.rsx.regs[0x1A04 / 4 + u * 8] = 1;
        self.rsx.regs[0x1A0C / 4 + u * 8] = 1 << 31;
    }
}

static RS: RenderState = {
    // SAFETY: all of its fields are words that may be 0.
    unsafe { std::mem::zeroed() }
};
static NO_TEXTURES: [u32; 16] = [0; 16];

const fn draw(targets: Targets) -> Draw<'static> {
    Draw {
        targets,
        rs: &RS,
        textures: &NO_TEXTURES,
        fp_hash: 0xF00D,
        pipeline: 4,
        primitive: 5,
        count: 6,
        bound: 0,
        sampled: 0,
        from_gpu: 0,
    }
}

fn dump(dir: &Dir, w: &World, max_passes: u32) -> PassDump {
    let mut p = PassDump::new(Options {
        dir: dir.0.clone(),
        min_draws: 1,
        after_s: 0,
        max_passes,
        each_draw: true,
    });
    p.present(&w.view(), 0);
    p
}

#[test]
fn a_pass_is_a_run_of_work_into_the_same_targets() {
    let (dir, w) = (Dir::new(), World::new());
    let mut p = dump(&dir, &w, 2);
    let (a, b) = (Targets::new(&[0], Some(0)), Targets::new(&[1], None));
    p.draw(&w.view(), &draw(a));
    p.draw(&w.view(), &draw(a));
    p.draw(&w.view(), &draw(b));
    p.present(&w.view(), 1);
    assert!(p.done());
    let index = dir.text("passes.txt");
    assert!(index.contains("pass 000: draws 2 clears 0 | A 0x00001000 fmt 3 2x1 p8 | zeta 0x00009000 p8 depth 0.25..0.5"), "{index}");
    assert!(
        index.contains("pass 001: draws 1 clears 0 | A 0x00002000"),
        "{index}"
    );
    assert!(index.contains("stopped after 2 passes"), "{index}");
    assert_eq!(
        std::fs::read(dir.0.join("pass000_t0.ppm")).unwrap(),
        b"P6\n2 1\n255\n\x0b\x0b\x0b\x0b\x0b\x0b"
    );
    assert_eq!(
        std::fs::read(dir.0.join("pass000_z.pgm")).unwrap(),
        b"P5\n2 1\n255\n\xff\x00"
    );
    assert_eq!(dir.text("draws.txt").lines().count(), 3);
}

/// The C asked for the depth buffer of a clear of colour alone, which made one, and changed the
/// area drawn of one there.
#[test]
fn a_clear_of_colour_alone_joins_the_draws_around_it() {
    let (dir, w) = (Dir::new(), World::new());
    let mut p = dump(&dir, &w, 1);
    let (whole, color) = (Targets::new(&[0], Some(0)), Targets::new(&[0], None));
    p.clear(&w.view(), &color);
    p.draw(&w.view(), &draw(whole));
    p.clear(&w.view(), &color);
    p.draw(&w.view(), &draw(color));
    let index = dir.text("passes.txt");
    assert!(index.contains("pass 000: draws 1 clears 2 |"), "{index}");
    assert!(index.contains("zeta 0x00009000"), "{index}");
}

/// The C wrote the picture of whatever had the slot by then.
#[test]
fn a_target_whose_slot_went_to_another_is_gone() {
    let (dir, mut w) = (Dir::new(), World::new());
    let mut p = dump(&dir, &w, 1);
    p.draw(&w.view(), &draw(Targets::new(&[0], Some(0))));
    w.surfaces[0].handle = 13;
    w.depths[0].handle = 51;
    p.draw(&w.view(), &draw(Targets::new(&[0], Some(0))));
    let index = dir.text("passes.txt");
    assert!(
        index.contains("draws 1 clears 0 | A gone, its slot was reused | zeta gone"),
        "{index}"
    );
    assert!(!dir.has("pass000_t0.ppm") && !dir.has("pass000_z.pgm"));
}

/// The C wrote a black picture.
#[test]
fn a_target_that_cannot_be_read_has_no_picture() {
    let (dir, mut w) = (Dir::new(), World::new());
    w.surfaces[0].handle = 99;
    let mut p = dump(&dir, &w, 1);
    p.draw(&w.view(), &draw(Targets::new(&[0], None)));
    p.present(&w.view(), 0);
    let index = dir.text("passes.txt");
    assert!(index.contains("2x1 p8 (not read back)"), "{index}");
    assert!(!dir.has("pass000_t0.ppm"));
}

#[test]
fn a_directory_that_is_not_there_ends_the_dump() {
    let w = World::new();
    let gone = Dir(PathBuf::from("/nonexistent/rsx-diag"));
    assert!(dump(&gone, &w, 1).done());
}

#[test]
fn the_frame_log_covers_the_frame_after_its_file() {
    let (dir, mut w) = (Dir::new(), World::new());
    let gate = dir.0.join("gate");
    let mut log = FrameLog::new(gate.clone());
    w.texture(0, 0x2000);
    w.texture(1, 0x9000);
    let d = Draw {
        bound: 0b11,
        from_gpu: 0b10,
        ..draw(Targets::new(&[0], Some(0)))
    };
    assert_eq!(log.present(0), None);
    w.frame = 1;
    assert_eq!(log.draw(&w.view(), &d), None);
    std::fs::write(&gate, "").unwrap();
    assert_eq!(log.present(1).unwrap(), "[framelog] armed for frame 2");
    assert!(!gate.exists());
    w.frame = 2;
    let line = log.draw(&w.view(), &d).unwrap();
    assert!(
        line.contains("f2 d0 prim 5 n 6 tgt 0:00001000 2x1"),
        "{line}"
    );
    // Unit 0 reads memory where a target is.
    assert!(
        line.contains("t0 0:00002000") && line.contains("<G t1"),
        "{line}"
    );
    w.frame = 4;
    assert_eq!(log.draw(&w.view(), &d), None);
}

#[test]
fn what_is_at_an_address_is_a_target_a_depth_buffer_or_memory() {
    let mut w = World::new();
    w.depths[0].offset = 0x2000;
    let at = |w: &World, o| w.view().holders(0, o).to_string();
    assert_eq!(at(&w, 0x1000), "S0@11");
    assert_eq!(at(&w, 0x2000), "S1@12,Z0@7");
    assert_eq!(at(&w, 0x3000), "G");
    w.surfaces[1].handle = 0;
    assert_eq!(at(&w, 0x2000), "Z0@7");
}

#[test]
fn an_unbound_unit_is_named_once() {
    let w = World::new();
    let mut textures = NO_TEXTURES;
    textures[1] = 8;
    let d = Draw {
        textures: &textures,
        sampled: 0b111,
        ..draw(Targets::new(&[0], None))
    };
    let mut u = Unbound::default();
    let lines = u.draw(&w.view(), &d);
    assert_eq!(lines.len(), 2);
    assert!(lines[1].contains("unit 2 with nothing bound: DISABLED unit"));
    assert!(u.draw(&w.view(), &d).is_empty());
}

/// Each failure was `pipe0`, over the one before.
#[test]
fn failed_pipelines_keep_their_programs() {
    let dir = Dir::new();
    let failed = AtomicU32::new(0);
    let fp = Fragment {
        code: &[1, 2],
        location: 1,
        offset: 0x40,
        control: 2,
        hash: 0xAB,
    };
    let write = |handle, ps: &[u8]| {
        shader_dump::write(&dir.0, &failed, handle, b"v", ps, Some(&fp)).unwrap();
    };
    write(0, b"a");
    write(0, b"b");
    write(3, b"c");
    assert_eq!(dir.text("failed0.ps.hlsl"), "a");
    assert_eq!(dir.text("failed1.ps.hlsl"), "b");
    assert_eq!(dir.text("pipe3.ps.hlsl"), "c");
    assert_eq!(
        dir.text("pipe3.fp.txt"),
        "location 1 offset 0x00000040 size 2 ctrl 0x00000002\nfp 00000000000000ab\n"
    );
}

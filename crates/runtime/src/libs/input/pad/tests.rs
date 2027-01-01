//! cellPad on a scripted host: a fake clock, fake controllers and options.
//!
//! The pad's state is global, so the tests take [`SERIAL`] and start from [`setup`].

use super::*;
use crate::host_options::HostOptions;
use crate::pad::Event;
use std::path::PathBuf;

/// The fake clock, in milliseconds.
pub static NOW: AtomicU64 = AtomicU64::new(1000);

#[derive(Default)]
pub struct State {
    pub pads: [Option<Snapshot>; ports::HOST],
    pub opts: HostOptions,
    pub capturing: bool,
    pub cutscene: bool,
    pub prewarm: bool,
    pub events: Vec<(Event, usize)>,
    pub rumble: Vec<(usize, u16, u16, u32)>,
    pub menu: u32,
    pub skips: u32,
    pub touch: Option<Touch>,
    pub toggles: crate::hold::Toggles,
}

pub struct Fake(pub Mutex<State>);

pub static FAKE: LazyLock<Fake> = LazyLock::new(|| Fake(Mutex::new(State::default())));

fn st() -> MutexGuard<'static, State> {
    FAKE.0.lock().unwrap_or_else(PoisonError::into_inner)
}

impl Host for Fake {
    fn update(&self) -> Vec<(Event, usize)> {
        std::mem::take(&mut st().events)
    }
    fn snapshot(&self, port: usize) -> Option<Snapshot> {
        st().pads.get(port).copied().flatten()
    }
    fn rumble(&self, port: usize, lo: u16, hi: u16, ms: u32) {
        st().rumble.push((port, lo, hi, ms));
    }
    fn button_from_string(&self, name: &str) -> i32 {
        remap::default_input(name)
    }
    fn now_ms(&self) -> u64 {
        NOW.load(Ordering::Relaxed)
    }
    fn options(&self) -> HostOptions {
        st().opts
    }
    fn cutscene_start(&self) -> bool {
        st().cutscene
    }
    fn capturing(&self) -> bool {
        st().capturing
    }
    fn request_menu(&self) {
        st().menu += 1;
    }
    fn prewarm_held(&self) -> bool {
        st().prewarm
    }
    fn prewarm_skip(&self) {
        st().skips += 1;
    }
    fn camera_active(&self, _: u64) -> bool {
        true
    }
    fn hold_toggles(&self, modes: u32, in_play: bool, s: &mut crate::hold::Shoulders) {
        st().toggles.apply(modes, in_play, s);
    }
    fn touch_active(&self) -> bool {
        st().touch.is_some()
    }
    fn touch_poll(&self, _: f32) -> Touch {
        st().touch.unwrap_or_default()
    }
}

/// The library's state is one for the process, `DS_PAD` included.
pub static SERIAL: Mutex<()> = Mutex::new(());

/// A fresh pad and host at t = 1000 ms, with `cfg`.
fn setup(cfg: Config) -> MutexGuard<'static, ()> {
    let g = SERIAL.lock().unwrap_or_else(PoisonError::into_inner);
    *lock() = Pad::new();
    *st() = State::default();
    NOW.store(1000, Ordering::Relaxed);
    set_config(cfg);
    REMAP.store(std::ptr::null_mut(), Ordering::Release);
    HUMAN_MS.store(0, Ordering::Release);
    HOSTPRESS_N.store(0, Ordering::Release);
    START_PRESSES.store(0, Ordering::Release);
    START_TAKEN.store(0, Ordering::Release);
    FIRE_MS.store(0, Ordering::Release);
    guest::reset();
    g
}

const DATA: u32 = 0x1000;

fn next_report() {
    NOW.fetch_add(POLL_INTERVAL_MS, Ordering::Relaxed);
}

/// One read of `port`: its `len`.
fn read(port: u32) -> i32 {
    assert_eq!(cellPadGetData(port, DATA), CELL_OK);
    guest::r32(DATA).cast_signed()
}

fn word(i: u32) -> u16 {
    guest::r16(DATA + 4 + i * 2)
}

fn buttons() -> u16 {
    word(2) | word(3) << 8
}

fn drains(n: usize) {
    for _ in 0..n {
        assert_eq!(read(0), 0);
    }
}

fn held_reports(n: usize, held: u16, after: u16) {
    for k in 0..n {
        next_report();
        assert!(read(0) > 0, "report {k}");
        assert_eq!(buttons(), held, "report {k}");
        drains(100);
    }
    next_report();
    assert!(read(0) > 0);
    assert_eq!(buttons(), after);
}

struct TempFile(PathBuf);

impl TempFile {
    fn new(name: &str) -> Self {
        let p = std::env::temp_dir().join(format!("cellpad-{name}-{}.txt", std::process::id()));
        std::fs::write(&p, "").unwrap();
        Self(p)
    }
    fn publish(&self, text: &str) {
        std::fs::write(&self.0, text).unwrap();
    }
    fn len(&self) -> u64 {
        std::fs::metadata(&self.0).unwrap().len()
    }
}

impl Drop for TempFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn with_file(name: &str) -> (MutexGuard<'static, ()>, TempFile) {
    let f = TempFile::new(name);
    let g = setup(Config {
        pad_file: Some(f.0.clone()),
        ..Config::default()
    });
    (g, f)
}

fn open() {
    assert_eq!(cellPadInit(7), CELL_OK);
    // The first read takes the report from cellPadInit's poll.
    assert!(read(0) > 0);
}

fn pad(buttons: u32) -> Snapshot {
    Snapshot {
        buttons,
        axes: [0, 0, 0, 0, 0, 0],
        kind: 1,
        attached: true,
    }
}

#[test]
fn a_hold_counts_reports_not_reads() {
    let (_g, f) = with_file("drains");
    open();
    f.publish("0x4000 4\n");
    assert_eq!(read(0), 0);
    assert_eq!(
        f.len(),
        0,
        "taking the line empties the file, without a report"
    );
    drains(200);
    held_reports(4, ctrl::CROSS, 0);
}

#[test]
fn a_line_without_a_count_holds_for_40_reports() {
    let (_g, f) = with_file("default");
    open();
    f.publish("0x4000\n");
    assert_eq!(read(0), 0);
    drains(100);
    held_reports(40, ctrl::CROSS, 0);
}

#[test]
fn bad_calls_are_refused_and_other_ports_leave_the_file_alone() {
    let (_g, f) = with_file("ports");
    assert_eq!(cellPadGetData(0, DATA), NOT_OPENED);
    open();
    f.publish("0x4000 2\n");
    assert_eq!(cellPadGetData(7, DATA), INVALID);
    assert_eq!(cellPadGetData(0, 0), INVALID);
    assert!(f.len() > 0);
    assert_eq!(read(1), 0);
    assert!(f.len() > 0);
    assert_eq!(cellPadClearBuf(0), CELL_OK);
    assert_eq!(cellPadClearBuf(7), INVALID);
    assert_eq!(read(0), 0);
    assert_eq!(f.len(), 0);
    for _ in 0..100 {
        assert_eq!(read(1), 0);
    }
    held_reports(2, ctrl::CROSS, 0);
    assert_eq!(cellPadInit(1), ALREADY);
    assert_eq!(cellPadEnd(), CELL_OK);
    assert_eq!(cellPadEnd(), NOT_OPENED);
}

#[test]
fn a_person_on_a_real_pad_stops_the_script() {
    let (_g, f) = with_file("physical");
    open();
    st().pads[0] = Some(pad(1 << 1)); // B: Circle
    f.publish("0x4000 2\n");
    assert_eq!(read(0), 0);
    next_report();
    assert!(read(0) > 0);
    assert_eq!(buttons(), ctrl::CIRCLE);
    st().pads[0] = Some(pad(0));
    next_report();
    assert!(read(0) > 0);
    assert_eq!(buttons(), 0);
    st().pads[0] = None;
    next_report();
    assert!(read(0) > 0);
    assert_eq!(buttons(), 0);
}

#[test]
fn pressure_and_sensor_packets_carry_the_hold() {
    let (_g, f) = with_file("press");
    open();
    assert_eq!(
        cellPadSetPortSetting(0, SETTING_PRESS | SETTING_SENSOR),
        CELL_OK
    );
    f.publish("0x4000 2\n");
    assert_eq!(read(0), 0);
    drains(100);
    for _ in 0..2 {
        next_report();
        assert_eq!(read(0), LEN_SENSOR);
        assert_eq!(
            (word(0), word(1)),
            (0, 0x7E),
            "reserved word, mode and len/2"
        );
        assert_eq!(buttons(), ctrl::CROSS);
        assert_eq!(word(14), 255, "Cross pressure");
        assert_eq!(word(20), 512, "sensor X");
        assert_eq!(word(21), 399, "sensor Y");
        drains(100);
    }
    next_report();
    assert_eq!(read(0), LEN_SENSOR);
    assert_eq!(buttons(), 0);
    assert_eq!(word(14), 0);
}

#[test]
fn always_change_gives_a_packet_per_read() {
    let f = TempFile::new("always");
    let _g = setup(Config {
        pad_file: Some(f.0.clone()),
        always_change: true,
        ..Config::default()
    });
    open();
    f.publish("0x4000 3\n");
    for _ in 0..3 {
        assert!(read(0) > 0);
        assert_eq!(buttons(), ctrl::CROSS);
    }
    assert!(read(0) > 0);
    assert_eq!(buttons(), 0);
}

#[test]
fn pad_script_and_pad_stick_still_press() {
    let _g = setup(Config {
        script: vec![(0.0, ctrl::RIGHT)],
        stick: Some(([140, 150, 160, 170], 0.0, 1e30)),
        ..Config::default()
    });
    open();
    next_report();
    assert!(read(0) > 0);
    assert_eq!(buttons(), ctrl::RIGHT);
    assert_eq!([word(6), word(7), word(4), word(5)], [140, 150, 160, 170]);
    assert_eq!(read(0), 0);
}

#[test]
fn a_sequence_runs_its_steps_in_turn() {
    let (_g, f) = with_file("seq");
    open();
    f.publish("0x4000 1 ; 0x2000 1\n");
    assert_eq!(read(0), 0);
    assert_eq!(f.len(), 0);
    held_reports(1, ctrl::CROSS, ctrl::CIRCLE);
    next_report();
    assert!(read(0) > 0);
    assert_eq!(buttons(), 0);
}

/// Behaviour change: the C read an unusable line and left it in the file, so the file stayed
/// blocked and every read reopened it. The line is now taken (and logged) like any other.
#[test]
fn a_bad_line_is_taken_not_left_blocking_the_file() {
    let (_g, f) = with_file("bad");
    open();
    f.publish("hello\n");
    assert_eq!(read(0), 0);
    assert_eq!(f.len(), 0);
    // UTF-16, as Windows PowerShell's `>` writes it.
    std::fs::write(&f.0, b"\xFF\xFE0\0x\x004\x000\0\n\0").unwrap();
    assert_eq!(read(0), 0);
    assert_eq!(f.len(), 0);
}

/// Steps two and on pressed their buttons once the person had put the pad down again.
#[test]
fn a_person_ends_the_whole_sequence() {
    let (_g, f) = with_file("seqhuman");
    let mut p = script::PadFile::default();
    let (mut analog, mut connected) = ([128; 4], false);
    f.publish("0x4000 1 ; 0x2000 1 ; 0x1000 1\n");
    let mut step = |p: &mut script::PadFile| p.step(&f.0, true, true, &mut analog, &mut connected);
    assert_eq!(step(&mut p), 0x4000);
    p.stand_down(&f.0, &mut [128; 4]);
    assert_eq!(step(&mut p), 0);
}

/// Behaviour change: the C bumped the START counter and a separate taken counter without one
/// atomic step, so two takers could both see one press. Now exactly one take sees it.
#[test]
fn a_start_press_is_taken_once() {
    let _g = setup(Config::default());
    open();
    clear_start_press();
    host_press(ctrl::START, 1);
    next_report();
    assert!(read(0) > 0);
    assert_eq!(buttons(), ctrl::START);
    assert!(take_start_press());
    assert!(!take_start_press());
    assert!(!host_busy());
}

#[test]
fn the_host_press_stands_down_for_a_person() {
    let _g = setup(Config::default());
    open();
    host_press(ctrl::CROSS, 3);
    assert!(read(0) == 0);
    assert!(host_busy());
    host_cancel();
    next_report();
    assert!(read(0) > 0);
    assert_eq!(buttons(), 0);
    assert!(!host_busy());
    assert!(player_active());
}

#[test]
fn info_reports_port_0_and_flags_a_new_pad_once() {
    let _g = setup(Config::default());
    assert_eq!(cellPadInit(8), CELL_OK);
    assert_eq!(cellPadGetInfo2(DATA), CELL_OK);
    assert_eq!(guest::r32(DATA), 7, "max_connect clamps to 7");
    assert_eq!(guest::r32(DATA + 4), 1);
    assert_eq!(guest::r32(DATA + 12), STATUS_CONNECTED);
    assert_eq!(guest::r32(DATA + 12 + 4), 0);
    assert_eq!(guest::r32(DATA + 12 + 56), CAPABILITY);
    st().pads[1] = Some(pad(0));
    next_report();
    assert_eq!(cellPadGetInfo2(DATA), CELL_OK);
    assert_eq!(guest::r32(DATA + 4), 2);
    assert_eq!(
        guest::r32(DATA + 16),
        STATUS_CONNECTED | STATUS_ASSIGN_CHANGES
    );
    assert_eq!(cellPadGetInfo2(DATA), CELL_OK);
    assert_eq!(guest::r32(DATA + 16), STATUS_CONNECTED);
    assert_eq!(cellPadGetInfo(DATA), CELL_OK);
    assert_eq!(guest::r16(DATA + 0x0C), 0x054C);
    assert_eq!(guest::r16(DATA + 0x10A + 2), 0x0268);
    assert_eq!(guest::read(DATA + 0x208, 3), [1, 1, 0]);
    assert_eq!(cellPadPeriphGetInfo(DATA), CELL_OK);
    assert_eq!(guest::r32(DATA + 4), 2);
}

#[test]
fn rumble_scales_by_the_setting_and_renews() {
    let _g = setup(Config::default());
    st().pads[0] = Some(pad(0));
    st().opts.ds_rumble = 100;
    open();
    guest::w16(0x2000, 0x0180); // small on, large 0x80
    assert_eq!(cellPadSetActDirect(0, 0x2000), CELL_OK);
    assert_eq!(
        st().rumble.pop(),
        Some((0, 0x80 * 257, 0xFFFF, RUMBLE_HOLD_MS))
    );
    NOW.fetch_add(RUMBLE_RENEW_MS, Ordering::Relaxed);
    read(0);
    assert_eq!(
        st().rumble.pop(),
        Some((0, 0x80 * 257, 0xFFFF, RUMBLE_HOLD_MS))
    );
    assert_eq!(cellPadSetActDirect(7, 0x2000), INVALID);
    assert_eq!(cellPadSetActDirect(0, 0), INVALID);
}

#[test]
fn select_taps_reach_the_game_and_holds_open_the_menu() {
    let _g = setup(Config::default());
    st().pads[0] = Some(pad(1 << remap::BACK));
    open();
    for _ in 0..20 {
        next_report();
        read(0);
        assert_eq!(
            buttons() & ctrl::SELECT,
            0,
            "held Select is the menu's until known"
        );
    }
    st().pads[0] = Some(pad(0));
    next_report();
    read(0);
    assert_eq!(buttons() & ctrl::SELECT, ctrl::SELECT, "a tap, on release");
    st().pads[0] = Some(pad(1 << remap::BACK));
    NOW.fetch_add(SELECT_HOLD_MS + 4, Ordering::Relaxed);
    read(0);
    NOW.fetch_add(SELECT_HOLD_MS + 4, Ordering::Relaxed);
    read(0);
    assert_eq!(st().menu, 1);
}

#[test]
fn select_that_opened_photo_mode_opens_nothing_more() {
    let _g = setup(Config::default());
    st().pads[0] = Some(pad(1 << remap::BACK));
    open();
    next_report();
    read(0);
    // Select + R3: the window thread opens photo mode, with Select still down.
    st().capturing = true;
    next_report();
    read(0);
    NOW.fetch_add(SELECT_HOLD_MS + 4, Ordering::Relaxed);
    read(0);
    assert_eq!(st().menu, 0, "no settings menu over it");
    // Closed again before Select is up: no tap of it either.
    st().capturing = false;
    st().pads[0] = Some(pad(0));
    next_report();
    read(0);
    next_report();
    read(0);
    assert_eq!(buttons() & ctrl::SELECT, 0);
}

#[test]
fn prewarm_shows_a_pad_at_rest_and_circle_skips() {
    let _g = setup(Config::default());
    st().pads[0] = Some(pad(1 << 1));
    open();
    st().prewarm = true;
    next_report();
    read(0);
    assert_eq!(buttons(), 0);
    assert_eq!(word(4), 0x80);
    assert_eq!(st().skips, 1);
}

#[test]
fn the_settings_menu_holds_the_pad_idle_until_buttons_are_up() {
    let _g = setup(Config::default());
    st().pads[0] = Some(pad(1));
    st().capturing = true;
    open();
    next_report();
    read(0);
    assert_eq!(buttons(), 0);
    st().capturing = false;
    next_report();
    read(0);
    assert_eq!(buttons(), 0, "Cross still down from the menu");
    st().pads[0] = Some(pad(0));
    next_report();
    read(0);
    st().pads[0] = Some(pad(1));
    next_report();
    read(0);
    assert_eq!(buttons(), ctrl::CROSS);
}

#[test]
fn port_0_with_nothing_plugged_in_is_a_pad_at_rest() {
    let _g = setup(Config::default());
    assert_eq!(cellPadEnd(), NOT_OPENED);
    for _ in 0..2 {
        open();
        assert_eq!([word(4), word(5), word(6), word(7)], [128; 4]);
        assert_eq!(cellPadEnd(), CELL_OK);
        assert_eq!(cellPadEnd(), NOT_OPENED);
    }
}

/// A tiny deterministic generator for the parity trace.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

/// The parity trace: a random run of calls and controller changes on this port, with what
/// each returned, for the C replay (`peri-libs/parity-pad` in the scratch) to compare against.
#[test]
#[ignore = "parity: writes ops.txt and rust.txt under PAD_PARITY_DIR"]
#[allow(clippy::too_many_lines, reason = "one arm per call")]
fn parity_trace() {
    use std::fmt::Write as _;
    let Some(dir) = std::env::var_os("PAD_PARITY_DIR").map(PathBuf::from) else {
        return;
    };
    let n: usize = std::env::var("PAD_PARITY_OPS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(20_000);
    let seed: u64 = std::env::var("PAD_PARITY_SEED")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(1);
    let _g = setup(Config::default());
    let mut r = Rng(0x9E37_79B9_7F4A_7C15 ^ seed);
    let (mut ops, mut out) = (String::new(), String::new());
    let dump = |out: &mut String, at: u32, len: u32| {
        for b in guest::read(at, len) {
            let _ = write!(out, "{b:02x}");
        }
    };
    const AX: [i32; 8] = [-32768, -20000, -3000, 0, 100, 3000, 20000, 32767];
    for _ in 0..n {
        let k = r.below(1000);
        let line = match k {
            0..300 => format!("adv {}", r.below(11)),
            300..310 => format!("adv {}", 20_000 + r.below(2000)),
            310..600 => format!("read {}", if r.below(4) == 0 { r.below(8) } else { 0 }),
            600..700 => {
                let p = r.below(4);
                if r.below(10) < 3 {
                    format!("dev {p} 0 0 0 0 0 0 0 0")
                } else {
                    let mut b = 0u32;
                    for i in 0..21 {
                        if r.below(100) < 8 {
                            b |= 1 << i;
                        }
                    }
                    let a: Vec<String> = (0..6)
                        .map(|i| {
                            let v = AX[usize::try_from(r.below(8)).unwrap()];
                            if i >= 4 { v.max(0) } else { v }.to_string()
                        })
                        .collect();
                    format!("dev {p} 1 {b} {}", a.join(" "))
                }
            }
            700..730 => format!("set {} {}", r.below(8), r.below(8)),
            730..760 => format!("pmode {} {}", r.below(8), r.below(2)),
            760..790 => format!("smode {} {}", r.below(8), r.below(2)),
            790..810 => "info".to_owned(),
            810..830 => "info2".to_owned(),
            830..850 => "periph".to_owned(),
            850..890 => format!("act {} {} {}", r.below(8), r.below(2), r.below(256)),
            890..910 => format!("clear {}", r.below(8)),
            910..930 => format!("cap {}", r.below(8)),
            930..945 => format!("init {}", r.below(10)),
            945..950 => "end".to_owned(),
            _ => format!("hp {} {}", 1u64 << r.below(16), 1 + r.below(5)),
        };
        let w: Vec<&str> = line.split(' ').collect();
        let a = |i: usize| -> u32 { w[i].parse().unwrap() };
        let _ = write!(out, "{line} =");
        match w[0] {
            "adv" => {
                NOW.fetch_add(u64::from(a(1)), Ordering::Relaxed);
            }
            "read" => {
                let ret = cellPadGetData(a(1), DATA);
                let _ = write!(out, " {ret:x} ");
                dump(&mut out, DATA, 132);
            }
            "dev" => {
                let p = a(1) as usize;
                st().pads[p] = (a(2) != 0).then(|| Snapshot {
                    buttons: a(3),
                    axes: std::array::from_fn(|i| w[4 + i].parse().unwrap()),
                    kind: 0,
                    attached: true,
                });
            }
            "set" => {
                let _ = write!(out, " {:x}", cellPadSetPortSetting(a(1), a(2)));
            }
            "pmode" => {
                let _ = write!(
                    out,
                    " {:x} {:x}",
                    cellPadInfoPressMode(a(1)),
                    cellPadSetPressMode(a(1), a(2))
                );
            }
            "smode" => {
                let _ = write!(
                    out,
                    " {:x} {:x}",
                    cellPadInfoSensorMode(a(1)),
                    cellPadSetSensorMode(a(1), a(2))
                );
            }
            "info" | "info2" | "periph" => {
                guest::zero(DATA, 0x210);
                let (ret, len) = match w[0] {
                    "info" => (cellPadGetInfo(DATA), 0x20F),
                    "info2" => (cellPadGetInfo2(DATA), 12 + 4 * 28),
                    _ => (cellPadPeriphGetInfo(DATA), 12 + 4 * 42),
                };
                let _ = write!(out, " {ret:x} ");
                dump(&mut out, DATA, len);
            }
            "act" => {
                guest::w8(0x2000, u8::try_from(a(2)).unwrap());
                guest::w8(0x2001, u8::try_from(a(3)).unwrap());
                let _ = write!(out, " {:x}", cellPadSetActDirect(a(1), 0x2000));
            }
            "clear" => {
                let _ = write!(out, " {:x}", cellPadClearBuf(a(1)));
            }
            "cap" => {
                let ret = cellPadGetCapabilityInfo(a(1), DATA);
                let _ = write!(out, " {ret:x} ");
                dump(&mut out, DATA, 8);
            }
            "init" => {
                let _ = write!(out, " {:x}", cellPadInit(a(1)));
            }
            "end" => {
                let _ = write!(out, " {:x}", cellPadEnd());
            }
            _ => host_press(u16::try_from(a(1)).unwrap(), a(2).cast_signed()),
        }
        let rumble = std::mem::take(&mut st().rumble);
        let _ = writeln!(
            out,
            " | {} {} {} {} {rumble:?}",
            layout(),
            family(),
            i32::from(quickselect()),
            i32::from(keyboard_prompts())
        );
        ops.push_str(&line);
        ops.push('\n');
    }
    std::fs::write(dir.join("ops.txt"), ops).unwrap();
    std::fs::write(dir.join("rust.txt"), out).unwrap();
}

/// The replay bench, as the C one (`peri-libs/bench-pad-c`): a spin loop of draining reads,
/// then a game loop of one report and three draining reads, with a controller holding Cross.
#[test]
#[ignore = "speed: run with --release"]
#[allow(clippy::cast_precision_loss, reason = "timings")]
fn pad_read_speed() {
    let _g = setup(Config::default());
    st().pads[0] = Some(pad(1));
    open();
    let n = 2_000_000u32;
    let t = std::time::Instant::now();
    for _ in 0..n {
        std::hint::black_box(read(0));
    }
    let drain = t.elapsed().as_nanos() as f64 / f64::from(n);
    let m = 500_000u32;
    let t = std::time::Instant::now();
    for _ in 0..m {
        next_report();
        for _ in 0..4 {
            std::hint::black_box(read(0));
        }
    }
    let frame = t.elapsed().as_nanos() as f64 / f64::from(m * 4);
    println!("Rust drain read {drain:.1} ns, report+3 drains {frame:.1} ns/read");
}

/// Behaviour change: the C skipped cellPadInit's poll when the previous one was under 4 ms
/// old, so a title that ended and reopened the pad read an idle, empty port 0 and got an
/// assign change for every pad that had been there all along.
#[test]
fn reopening_reads_the_pads_at_once() {
    let _g = setup(Config::default());
    st().pads[0] = Some(pad(1));
    st().pads[1] = Some(pad(0));
    open();
    assert_eq!(buttons(), ctrl::CROSS);
    assert_eq!(cellPadEnd(), CELL_OK);
    assert_eq!(cellPadInit(7), CELL_OK);
    assert!(read(0) > 0);
    assert_eq!(buttons(), ctrl::CROSS);
    assert_eq!(cellPadGetInfo2(DATA), CELL_OK);
    assert_eq!(
        guest::r32(DATA + 16),
        STATUS_CONNECTED,
        "no assign change for a pad already there"
    );
}

/// START in a cutscene opens the host's card: the title sees none of that press, then a START of
/// its own once Skip cutscene is chosen, and the next press after the cutscene as ever.
#[test]
fn a_cutscenes_start_is_the_cards_until_skip() {
    let _g = setup(Config::default());
    let start = 1 << crate::host_ui::sdl::pad::START;
    st().cutscene = true;
    st().pads[0] = Some(pad(0));
    open();
    clear_start_press();
    st().pads[0] = Some(pad(start));
    for _ in 0..3 {
        next_report();
        read(0);
        assert_eq!(buttons() & ctrl::START, 0, "kept while it is down");
    }
    assert!(!take_start_press());
    st().pads[0] = Some(pad(0));
    next_report();
    read(0);
    skip_press();
    let mut seen = 0;
    for _ in 0..8 {
        next_report();
        read(0);
        seen += usize::from(buttons() & ctrl::START != 0);
    }
    assert_eq!(seen, SKIP_REPORTS as usize);
    assert!(take_start_press() && !take_start_press(), "one press");
    st().cutscene = false;
    st().pads[0] = Some(pad(start));
    next_report();
    read(0);
    assert_eq!(buttons() & ctrl::START, ctrl::START);
    assert!(take_start_press());
}

/// The touch stick's boost on the hoverboots with R2 set to press on, press off: the game reads R2
/// on every push, and up in between.
#[test]
fn a_button_the_touch_stick_holds_skips_the_toggle() {
    let _g = setup(Config::default());
    assert_eq!(cellPadInit(7), CELL_OK);
    st().opts.r2_toggle = 1;
    let r2 = |t: Touch| {
        st().touch = Some(t);
        next_report();
        read(0);
        buttons() & ctrl::R2 != 0
    };
    let push = Touch {
        held: ctrl::R2,
        ..Touch::default()
    };
    for n in 0..6 {
        assert!(r2(push), "push {n}");
        assert!(!r2(Touch::default()), "let go after push {n}");
    }
    // The R2 button itself still toggles.
    let press = Touch {
        buttons: ctrl::R2,
        ..Touch::default()
    };
    assert!(r2(press) && r2(Touch::default()));
    assert!(!r2(press) && !r2(Touch::default()));
}

/// Aim and the wrench set to toggle: on the hoverboots the same buttons drive, so they hold there,
/// and what was on before he got on doesn't stay on.
#[test]
fn the_toggles_of_l2_r2_and_l1_rest_on_the_hoverboots() {
    struct Off;
    impl Drop for Off {
        fn drop(&mut self) {
            set_hoverboots(false);
        }
    }
    let _g = setup(Config::default());
    assert_eq!(cellPadInit(7), CELL_OK);
    let _off = Off;
    {
        let mut s = st();
        s.opts.aim_toggle = 1;
        s.opts.r2_toggle = 1;
        s.opts.l1_toggle = 1;
        s.opts.r1_toggle = 1;
    }
    let get = |down: u16| {
        st().touch = Some(Touch {
            buttons: down,
            ..Touch::default()
        });
        next_report();
        read(0);
        buttons()
    };
    for b in [ctrl::L2, ctrl::R2, ctrl::L1] {
        set_hoverboots(false);
        get(b);
        assert_eq!(get(0), b, "{b:#x} is on on foot");
        set_hoverboots(true);
        assert_eq!(get(0), 0, "and off as he gets on");
        for _ in 0..3 {
            assert_eq!(get(b), b);
            assert_eq!(get(0), 0, "it holds");
        }
        // Held as he gets off: no press, so nothing turns on.
        get(b);
        set_hoverboots(false);
        assert_eq!((get(b), get(0)), (0, 0));
        // Held as he gets on: it holds at once, and lets go.
        get(b);
        set_hoverboots(true);
        assert_eq!((get(b), get(0)), (b, 0));
    }
    // R1 fires on the boots too, as it is set.
    get(ctrl::R1);
    assert_eq!(get(0), ctrl::R1);
}

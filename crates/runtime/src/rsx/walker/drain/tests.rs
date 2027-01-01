//! Drain passes over synthetic FIFO streams, against the rules of the C loop they replace
//! (`gcm_rsx_process_fifo_unlocked`, `cellGcmSys.c` before this port).

use super::*;

const BASE: u32 = 0x1000_0000;
const SIZE: u32 = 0x40_0000;
const CTL: u32 = 0x1038_0000;
const LABELS: u32 = 0x1039_0000;

#[derive(Clone, Debug, PartialEq, Eq)]
enum Ev {
    /// A method word reaching the engine or the 3D object, however it went.
    Word(u32, u32),
    Label(u32, u32),
    PublishGet(u32),
    Flip(u32),
    Resync(String),
    Sub2d(u32, u32, u32),
    Object1(u32),
    UserCommand(u32),
    FlipCommand(u32),
    WrittenOff,
}

struct T<'a> {
    r: &'a Regs,
    mem: Vec<u8>,
    env: Env,
    ev: Vec<Ev>,
    now: u64,
    hold: bool,
    flip_stops: bool,
    word_path: Vec<&'static str>,
}

impl<'a> T<'a> {
    fn new(r: &'a Regs) -> Self {
        // IO page 1 is not next to page 0 in guest memory.
        static TABLE: [AtomicU16; 65536] = {
            let mut t = [const { AtomicU16::new(0xFFFF) }; 65536];
            t[0] = AtomicU16::new((BASE >> 20) as u16);
            t[1] = AtomicU16::new((BASE >> 20) as u16 + 2);
            t[2] = AtomicU16::new((BASE >> 20) as u16 + 1);
            t
        };
        let env = Env {
            ea_table: &TABLE,
            control: CTL,
            labels: LABELS,
            legacy_live: false,
            engine: true,
            run_ok: false,
            fast_ok: true,
            get_eq_put: false,
        };
        Self {
            r,
            mem: vec![0; SIZE as usize],
            env,
            ev: Vec::new(),
            now: 1000,
            hold: false,
            flip_stops: true,
            word_path: Vec::new(),
        }
    }

    /// The legacy configuration: no draw engine, so no mirror, NOP runs and 3D runs.
    fn legacy(mut self) -> Self {
        self.env.engine = false;
        self.env.fast_ok = false;
        self.env.legacy_live = true;
        self
    }

    fn io2ea(&self, io: u32) -> u32 {
        self.env.io2ea(io)
    }

    fn put_words(&mut self, io: u32, words: &[u32]) {
        for (i, &w) in words.iter().enumerate() {
            let ea = self.io2ea(io + 4 * i as u32);
            self.poke(ea, w);
        }
    }

    fn poke(&mut self, ea: u32, v: u32) {
        let o = (ea - BASE) as usize;
        self.mem[o..o + 4].copy_from_slice(&v.to_be_bytes());
    }

    fn set_put(&mut self, put: u32) {
        self.poke(CTL, put);
    }

    fn drain(&mut self, l: &mut Local, s: &Settings) {
        let r = self.r;
        drain(r, l, s, self);
    }

    fn words(&self) -> Vec<(u32, u32)> {
        self.ev
            .iter()
            .filter_map(|e| match *e {
                Ev::Word(m, v) => Some((m, v)),
                _ => None,
            })
            .collect()
    }
}

impl Host for T<'_> {
    fn begin(&mut self) -> Option<Env> {
        Some(self.env)
    }
    fn read32(&mut self, ea: u32) -> u32 {
        if (BASE..BASE + SIZE - 3).contains(&ea) {
            let o = (ea - BASE) as usize;
            u32::from_be_bytes(self.mem[o..o + 4].try_into().unwrap())
        } else {
            0
        }
    }
    fn write32(&mut self, ea: u32, v: u32) {
        if ea == CTL + 4 {
            self.ev.push(Ev::PublishGet(v));
        } else if ea >= LABELS {
            self.ev.push(Ev::Label(ea - LABELS, v));
        }
        self.poke(ea, v);
    }
    fn plain_span(&mut self, ea: u32, n: u32) -> *const u8 {
        if ea >= BASE && u64::from(ea) + u64::from(n) <= u64::from(BASE + SIZE) {
            self.mem[(ea - BASE) as usize..].as_ptr()
        } else {
            std::ptr::null()
        }
    }
    fn ms_now(&mut self) -> u64 {
        self.now
    }
    fn ww_poll(&mut self) {}
    fn ww_poll_heap(&mut self) {}
    fn cf_push(&mut self, _: u8, _: u32, _: u32, _: u32) {}
    fn jump_taken(&mut self, _: u32) {}
    fn plain_run(&mut self, _: &[u8], _: u32, _: u32, _: &Trace) -> Option<Run> {
        None
    }
    fn stats_add(&mut self, _: u32, _: u32, _: u32) {}
    fn flip(&mut self, w: u32, _: u32) -> bool {
        self.ev.push(Ev::Flip(w));
        self.flip_stops
    }
    fn flips_written_off(&mut self) {
        self.ev.push(Ev::WrittenOff);
    }
    fn bad_branch(&mut self, _: &str, _: u32, _: u32) {}
    fn dump_around(&mut self, _: u32) {}
    fn resync(&mut self, why: &str, put: u32) {
        self.ev.push(Ev::Resync(why.to_string()));
        self.r.getoff.set(put);
    }
    fn park_grace_ms(&mut self) -> u64 {
        50
    }
    fn report_hold(&mut self) -> bool {
        self.hold
    }
    fn ft_now(&mut self) -> u64 {
        0
    }
    fn ft_sema(&mut self, _: u32, _: u32, _: u64, _: u64) {}
    fn method_3d(&mut self, m: u32, v: u32, _: bool, _: u32) {
        self.word_path.push("3d");
        self.ev.push(Ev::Word(m, v));
    }
    fn vp_run(&mut self, _: u32, _: u32, _: u32) -> bool {
        false
    }
    fn engine_methods(&mut self, method: u32, be: &[u8], count: u32, incrementing: bool) {
        self.word_path.push("packet");
        for i in 0..count {
            let m = if incrementing { method + 4 * i } else { method };
            let v = u32::from_be_bytes(be[4 * i as usize..4 * i as usize + 4].try_into().unwrap());
            self.ev.push(Ev::Word(m, v));
        }
    }
    fn engine_method(&mut self, m: u32, v: u32) {
        // The mirror of a slow word carries its subchannel; the 3D object gets it too.
        if m >> 13 == 0 && self.env.fast_ok && !walker_sees(m, m) {
            self.word_path.push("engine");
            self.ev.push(Ev::Word(m, v));
        }
    }
    fn method_2d(&mut self, subch: u32, m: u32, v: u32) {
        self.ev.push(Ev::Sub2d(subch, m, v));
    }
    fn subch1_object(&mut self, handle: u32) {
        self.ev.push(Ev::Object1(handle));
    }
    fn nv0039(&mut self, _: u32, _: u32) -> bool {
        false
    }
    fn user_command(&mut self, v: u32) {
        self.ev.push(Ev::UserCommand(v));
    }
    fn queue_user_command(&mut self, v: u32) {
        self.ev.push(Ev::UserCommand(v));
    }
    fn set_flip_command(&mut self, buffer: u32) {
        self.ev.push(Ev::FlipCommand(buffer));
    }
    fn recycle(&mut self, put: u32, _: bool) -> u32 {
        put
    }
    fn publish_ref(&mut self) {}
}

const fn hdr(method: u32, count: u32) -> u32 {
    (count << 18) | method
}
const fn hdr_ni(method: u32, count: u32) -> u32 {
    0x4000_0000 | (count << 18) | method
}
const fn hdr_sub(subch: u32, method: u32, count: u32) -> u32 {
    (count << 18) | (subch << 13) | method
}
const fn jump(to: u32) -> u32 {
    0x2000_0000 | to
}
const fn call(to: u32) -> u32 {
    to | 2
}
const RET: u32 = 0x0002_0000;

#[test]
fn walks_packets_jumps_calls_and_returns() {
    for legacy in [false, true] {
        let r = Regs::new();
        let mut t = T::new(&r);
        if legacy {
            t = t.legacy();
        }
        t.put_words(
            0,
            &[hdr(0x280, 2), 0xA, 0xB, 0, 0, call(0x800), jump(0x400)],
        );
        t.put_words(0x400, &[hdr_ni(0x1D94, 2), 1, 2, hdr(0x50, 1), 7]);
        t.put_words(0x800, &[hdr(0x1A00, 1), 0xC, RET]);
        t.set_put(0x414);
        t.drain(&mut Local::new(), &Settings::default());
        assert_eq!(r.getoff.get(), 0x414);
        assert_eq!(
            t.words(),
            [
                (0x280, 0xA),
                (0x284, 0xB),
                (0x1A00, 0xC),
                (0x1D94, 1),
                (0x1D94, 2),
                (0x50, 7)
            ]
        );
        // `get` is published at the JUMP and at the end of the pass.
        let pubs: Vec<_> =
            t.ev.iter()
                .filter(|e| matches!(e, Ev::PublishGet(_)))
                .cloned()
                .collect();
        assert_eq!(pubs, [Ev::PublishGet(0x400), Ev::PublishGet(0x414)]);
        assert_eq!(r.calloff.get(), 0);
    }
}

#[test]
fn engine_packets_go_whole_and_effects_go_word_by_word() {
    let r = Regs::new();
    let mut t = T::new(&r);
    t.put_words(0, &[hdr(0x1A00, 3), 1, 2, 3, hdr(0x4C, 2), 4, 5]);
    t.set_put(0x1C);
    t.drain(&mut Local::new(), &Settings::default());
    assert_eq!(t.word_path, ["packet", "engine", "3d"]);
    assert_eq!(
        t.words(),
        [(0x1A00, 1), (0x1A04, 2), (0x1A08, 3), (0x4C, 4), (0x50, 5)]
    );
}

/// They write to the title's memory, so the draw engine alone isn't enough: a title that waits for
/// a label in main memory, or a notify, stopped.
#[test]
fn notifies_and_the_labels_memory_reach_the_command_processor() {
    let r = Regs::new();
    let mut t = T::new(&r);
    let (memory, notify) = (0xFEED_0001, 0x6660_420F);
    t.put_words(0, &[hdr(0x1A4, 1), memory, hdr(0x180, 1), notify]);
    t.put_words(0x10, &[hdr(0x104, 1), 0, hdr(0x280, 1), 1]);
    t.set_put(0x20);
    t.drain(&mut Local::new(), &Settings::default());
    assert_eq!(t.word_path, ["3d", "3d", "3d", "packet"]);
    let words = [(0x1A4, memory), (0x180, notify), (0x104, 0), (0x280, 1)];
    assert_eq!(t.words(), words);
}

#[test]
fn reads_across_io_pages_that_are_apart_in_memory() {
    let r = Regs::new();
    let mut t = T::new(&r);
    // A packet whose data crosses from IO page 0 into page 1 (elsewhere in memory), then a
    // packet wholly in page 1.
    t.put_words(0xF_FFF8, &[hdr(0x280, 2)]);
    t.put_words(0xF_FFFC, &[0x11]);
    t.put_words(0x10_0000, &[0x22, hdr(0x300, 1), 0x33]);
    r.getoff.set(0xF_FFF8);
    r.get_published.set(0xF_FFF8);
    t.poke(CTL + 4, 0xF_FFF8);
    t.set_put(0x10_000C);
    t.drain(&mut Local::new(), &Settings::default());
    assert_eq!(t.words(), [(0x280, 0x11), (0x284, 0x22), (0x300, 0x33)]);
    assert_eq!(r.getoff.get(), 0x10_000C);
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 32) as u32
    }
}

/// The C loop's walk in its plainest form: every method word in order, releases as label
/// writes at the semaphore offset.
fn reference(mem: &[u32], put: u32) -> Vec<Ev> {
    let (mut get, mut call, mut sema, mut out) = (0u32, 0u32, 0u32, Vec::new());
    let word = |off: u32| mem.get((off / 4) as usize).copied().unwrap_or(0);
    while get != put {
        match decode(word(get)) {
            Word::Jump(t) => get = t,
            Word::Call(t) => {
                call = get + 4;
                get = t;
            }
            Word::Ret => {
                get = call;
                call = 0;
            }
            Word::Methods {
                method,
                count,
                incrementing,
                ..
            } => {
                for i in 0..count {
                    let m = if incrementing { method + i * 4 } else { method };
                    let v = word(get + 4 + i * 4);
                    match m {
                        0x64 => sema = v,
                        0x6C => out.push(Ev::Label(sema & 0xFFFF, v)),
                        _ => out.push(Ev::Word(m, v)),
                    }
                }
                get += 4 + count * 4;
            }
            Word::Other => get += 4,
        }
    }
    out
}

#[test]
fn synthetic_streams_match_the_c_loop_in_both_configurations() {
    let mut rng = Rng(0x2545_F491_4F6C_DD1D);
    let mut words = 0;
    for _ in 0..5_000 {
        let mut mem = vec![0u32; 0x210];
        let mut at = 0usize;
        while at < 120 {
            match rng.next() % 7 {
                0 => at += 1,
                1 => {
                    mem[at] = call(0x800);
                    at += 1;
                }
                2 => {
                    // A release at a fresh label offset.
                    mem[at..at + 4].copy_from_slice(&[
                        hdr(0x64, 1),
                        (rng.next() % 64) * 16,
                        hdr(0x6C, 1),
                        rng.next(),
                    ]);
                    at += 4;
                }
                _ => {
                    let count = 1 + rng.next() % 4;
                    let m = [0x280, 0x1A00, 0x1814, 0x1D94, 0x50, 0x1D70, 0x1FF0]
                        [(rng.next() % 7) as usize];
                    mem[at] = if rng.next().is_multiple_of(3) {
                        hdr_ni(m, count)
                    } else {
                        hdr(m, count)
                    };
                    for i in 0..count as usize {
                        mem[at + 1 + i] = rng.next();
                    }
                    at += 1 + count as usize;
                }
            }
        }
        mem[0x200..0x203].copy_from_slice(&[hdr(0x1A00, 1), rng.next(), RET]);
        let put = u32::try_from(at * 4).unwrap();
        let want = reference(&mem, put);
        let strip = |ev: &[Ev]| -> Vec<Ev> {
            ev.iter()
                .filter(|e| matches!(e, Ev::Word(..) | Ev::Label(..)))
                .cloned()
                .collect()
        };
        for legacy in [false, true] {
            let r = Regs::new();
            let mut t = T::new(&r);
            if legacy {
                t = t.legacy();
            }
            t.put_words(0, &mem);
            t.set_put(put);
            t.drain(&mut Local::new(), &Settings::default());
            assert_eq!(r.getoff.get(), put);
            assert_eq!(strip(&t.ev), want, "legacy {legacy}");
            words += want.len();
        }
    }
    assert!(words > 100_000);
}

#[test]
fn a_release_publishes_get_before_its_label() {
    let r = Regs::new();
    let mut t = T::new(&r);
    t.put_words(0, &[hdr(0x64, 1), 0x10, hdr(0x6C, 1), 5, hdr(0x280, 1), 1]);
    t.set_put(0x18);
    t.drain(&mut Local::new(), &Settings::default());
    let at = t.ev.iter().position(|e| *e == Ev::Label(0x10, 5)).unwrap();
    assert_eq!(t.ev[at - 1], Ev::PublishGet(0x10));
}

#[test]
fn an_acquire_holds_the_walker_until_its_label_matches() {
    let r = Regs::new();
    let mut t = T::new(&r);
    let mut l = Local::new();
    let s = Settings::default();
    t.put_words(0, &[hdr(0x64, 1), 0x20, hdr(0x68, 1), 9, hdr(0x280, 1), 1]);
    t.set_put(0x18);
    for _ in 0..20 {
        t.drain(&mut l, &s);
        assert_eq!(r.getoff.get(), 8);
        assert_eq!(r.sema_wait.get(), 1);
        t.now += 100;
    }
    assert!(t.words().is_empty());
    assert!(!t.ev.iter().any(|e| matches!(e, Ev::Resync(_))));
    t.poke(LABELS + 0x20, 9);
    t.drain(&mut l, &s);
    assert_eq!(r.getoff.get(), 0x18);
    assert_eq!(r.sema_wait.get(), 0);
    assert_eq!(t.words(), [(0x280, 1)]);

    // Held past 5 s, the walker gives up on the wait and follows put.
    let r = Regs::new();
    let mut t = T::new(&r);
    let mut l = Local::new();
    t.put_words(0, &[hdr(0x64, 1), 0x20, hdr(0x68, 1), 9, hdr(0x280, 1), 1]);
    t.put_words(0x18, &[jump(0x18)]);
    t.set_put(0x40);
    t.drain(&mut l, &s);
    t.now += 6000;
    t.drain(&mut l, &s);
    assert_eq!(r.sema_wait.get(), 0);
    assert_eq!(r.getoff.get(), 8);

    // GCM_SEMA_ACQUIRE=0 runs past it.
    let r = Regs::new();
    let mut t = T::new(&r);
    t.put_words(0, &[hdr(0x64, 1), 0x20, hdr(0x68, 1), 9, hdr(0x280, 1), 1]);
    t.set_put(0x18);
    let off = Settings::parse(|k| (k == "GCM_SEMA_ACQUIRE").then(|| "0".into()));
    t.drain(&mut Local::new(), &off);
    assert_eq!(r.getoff.get(), 0x18);
}

#[test]
fn a_self_jump_parks_and_put_is_followed_after_the_grace() {
    let r = Regs::new();
    let mut t = T::new(&r);
    let mut l = Local::new();
    let s = Settings::default();
    t.put_words(0x100, &[jump(0x100)]);
    r.getoff.set(0x100);
    r.get_published.set(0x100);
    t.poke(CTL + 4, 0x100);
    t.set_put(0x200);
    t.drain(&mut l, &s);
    assert_eq!((r.getoff.get(), r.park_off.get()), (0x100, 0x100));
    t.now += 40;
    t.drain(&mut l, &s);
    assert_eq!(r.getoff.get(), 0x100);
    t.now += 20;
    t.drain(&mut l, &s);
    assert_eq!(r.getoff.get(), 0x200);
    assert_eq!(t.ev.last(), Some(&Ev::PublishGet(0x200)));
    assert!(t.ev.contains(&Ev::Resync("jump-park".into())));
}

#[test]
fn an_unmapped_get_follows_put_and_writes_off_its_flips() {
    let r = Regs::new();
    let mut t = T::new(&r);
    r.getoff.set(0x50_0000);
    r.get_published.set(0x50_0000);
    t.poke(CTL + 4, 0x50_0000);
    t.set_put(0x40);
    t.drain(&mut Local::new(), &Settings::default());
    assert_eq!(r.getoff.get(), 0x40);
    assert!(t.ev.contains(&Ev::WrittenOff));
}

#[test]
fn a_flip_stops_the_pass_while_get_keeps_up() {
    let r = Regs::new();
    let mut t = T::new(&r);
    t.put_words(0, &[hdr(0x280, 1), 1, 0xFEAD_0101, hdr(0x280, 1), 2]);
    t.set_put(0x14);
    t.drain(&mut Local::new(), &Settings::default());
    assert_eq!(r.getoff.get(), 0xC);
    assert_eq!(t.words(), [(0x280, 1)]);
    assert!(t.ev.contains(&Ev::Flip(0xFEAD_0101)));
    t.flip_stops = false;
    t.drain(&mut Local::new(), &Settings::default());
    assert_eq!(t.words(), [(0x280, 1), (0x280, 2)]);
}

#[test]
fn a_walker_circling_follows_put_after_four_whole_budgets() {
    let r = Regs::new();
    let mut t = T::new(&r);
    let mut l = Local::new();
    // Published per JUMP, every lap would be a guest write here.
    t.env.get_eq_put = true;
    t.put_words(0, &[jump(4), jump(0)]);
    t.set_put(0x400);
    for pass in 1..=4 {
        t.drain(&mut l, &Settings::default());
        assert_eq!(r.getoff.get() == 0x400, pass == 4, "pass {pass}");
    }
    assert!(t.ev.contains(&Ev::Resync("circling".into())));
    assert!(r.back_jumps.load(Ordering::Relaxed) >= 3 * 0x8_0000);
}

#[test]
fn a_get_the_title_wrote_is_adopted() {
    let r = Regs::new();
    let mut t = T::new(&r);
    t.put_words(0x300, &[hdr(0x280, 1), 3]);
    t.poke(CTL + 4, 0x300);
    t.set_put(0x308);
    t.drain(&mut Local::new(), &Settings::default());
    assert_eq!(t.words(), [(0x280, 3)]);
    assert_eq!(r.get_published.get(), 0x308);
}

#[test]
fn a_held_report_stops_the_pass_on_its_packet() {
    let r = Regs::new();
    let mut t = T::new(&r);
    t.hold = true;
    t.put_words(0, &[hdr(0x280, 1), 1, hdr(0x1800, 1), 0x0100_0010]);
    t.set_put(0x10);
    t.drain(&mut Local::new(), &Settings::default());
    assert_eq!(r.getoff.get(), 8);
    t.hold = false;
    t.drain(&mut Local::new(), &Settings::default());
    assert_eq!(r.getoff.get(), 0x10);
    assert_eq!(t.words(), [(0x280, 1), (0x1800, 0x0100_0010)]);
}

#[test]
fn subchannels_route_as_the_c_loop_did() {
    let r = Regs::new();
    let mut t = T::new(&r);
    t.put_words(
        0,
        &[
            hdr_sub(7, 0xB00, 1),
            0x77,
            hdr_sub(7, 0x920, 1),
            0x0D,
            hdr_sub(7, 0xB04, 1),
            0x78,
            hdr_sub(1, 0, 1),
            0x3133_7000,
            hdr_sub(1, 0x1A80, 1),
            0x55,
            hdr_sub(3, 0x300, 1),
            0x66,
        ],
    );
    t.set_put(0x30);
    t.drain(&mut Local::new(), &Settings::default());
    let got: Vec<_> =
        t.ev.iter()
            .filter(|e| !matches!(e, Ev::PublishGet(_)))
            .cloned()
            .collect();
    assert_eq!(
        got,
        [
            Ev::UserCommand(0x77),
            Ev::FlipCommand(5),
            Ev::UserCommand(0x78),
            Ev::Object1(0x3133_7000),
            Ev::Word(0, 0x3133_7000),
            Ev::Word(0x1A80, 0x55),
            Ev::Sub2d(3, 0x300, 0x66),
        ]
    );
}

#[test]
fn settings_parse_like_atoi() {
    let s = Settings::parse(|k| match k {
        "GCM_SEMA_ACQUIRE_MS" => Some(" 25ms".into()),
        "GCM_SEMA_WW_POLL" => Some("0".into()),
        "GCM_FIFO_CIRCLE_PASSES" => Some("x".into()),
        "GCM_SUBCH1_2D" => Some("1".into()),
        _ => None,
    });
    assert!(s.sema_acquire);
    assert_eq!(s.sema_acquire_ms, 25);
    assert!(!s.sema_ww_poll);
    assert!(s.subch1_2d);
    assert_eq!(s.circle_passes, 0);
    assert_eq!(atoi("-7"), -7);
}

/// The title's frame end: a side block entered from the edge, whose memory is reused as soon as
/// `get` reaches its end, before the walker is back.
#[test]
fn a_late_walker_still_follows_the_side_blocks_jump_back() {
    // What the title leaves at the block's end: a pointer that reads as a JUMP (the player's
    // freeze), a plain packet header, and zero.
    for junk in [0x2004_4900, hdr(0x280, 1), 0] {
        for release in [false, true] {
            let r = Regs::new();
            let mut t = T::new(&r);
            let mut l = Local::new();
            let s = Settings::default();
            t.put_words(0x100, &[hdr(0x280, 1), 1]);
            r.getoff.set(0x100);
            r.get_published.set(0x100);
            t.poke(CTL + 4, 0x100);
            t.set_put(0x108);
            t.drain(&mut l, &s);
            // The side block at 0x300, ending in a JUMP back to 0x108.
            let last = if release { hdr(0x6C, 1) } else { hdr(0x280, 1) };
            t.put_words(0x300, &[last, 2, jump(0x108)]);
            t.put_words(0x108, &[jump(0x300)]);
            t.set_put(0x308);
            t.drain(&mut l, &s);
            assert_eq!(r.getoff.get(), 0x308);
            // An idle pass in between must not read the word again.
            t.put_words(0x308, &[junk]);
            t.drain(&mut l, &s);
            t.put_words(0x108, &[hdr(0x284, 1), 3]);
            t.set_put(0x110);
            t.drain(&mut l, &s);
            assert_eq!(r.getoff.get(), 0x110, "junk {junk:08X}");
            assert_eq!(t.words().last(), Some(&(0x284, 3)));
        }
    }
}

/// A side block that ends at the end of the ring: the title writes a JUMP to the ring's start over
/// the JUMP back and waits for `get` at the end of the side block it builds there.
#[test]
fn a_side_block_at_the_rings_end_goes_on_at_its_start() {
    let r = Regs::new();
    let mut t = T::new(&r);
    let mut l = Local::new();
    let s = Settings::default();
    t.put_words(0x100, &[hdr(0x280, 1), 1]);
    r.getoff.set(0x100);
    r.get_published.set(0x100);
    t.poke(CTL + 4, 0x100);
    t.set_put(0x108);
    t.drain(&mut l, &s);
    t.put_words(0x300, &[hdr(0x280, 1), 2, jump(0x108)]);
    t.put_words(0x108, &[jump(0x300)]);
    t.set_put(0x308);
    t.drain(&mut l, &s);
    // The old frame is still at F.
    t.put_words(0x108, &[hdr(0x284, 1), 3, jump(0x40)]);
    t.put_words(0x40, &[hdr(0x288, 1), 4, jump(0x308)]);
    t.put_words(0x308, &[jump(0x40)]);
    t.set_put(0x48);
    t.drain(&mut l, &s);
    assert_eq!(r.getoff.get(), 0x48);
    let words = t.words();
    assert_eq!(words.last(), Some(&(0x288, 4)));
    assert!(!words.contains(&(0x284, 3)), "the old frame ran again");
}

/// `test_gcm_get_on_jump.c`: a title that polls `get` sees the RSX leave a segment as it does.
#[test]
fn get_follows_the_walker_across_a_jump() {
    let r = Regs::new();
    let mut t = T::new(&r);
    t.put_words(0, &[jump(0x100)]);
    t.put_words(0x100, &[hdr(0x300, 1), 7]);
    t.set_put(0x108);
    t.drain(&mut Local::new(), &Settings::default());
    let get = |e: &Ev| matches!(e, Ev::PublishGet(0x100));
    let word = |e: &Ev| *e == Ev::Word(0x300, 7);
    assert!(t.ev.iter().position(get) < t.ev.iter().position(word));
    assert_eq!(t.ev.last(), Some(&Ev::PublishGet(0x108)));
}

/// `test_gcm_nop_runs.c`: a run of NOPs ends at a command, at put, and goes on past an IO page.
#[test]
fn a_run_of_nops_ends_where_it_should() {
    let r = Regs::new();
    let mut t = T::new(&r).legacy();
    t.put_words(0x400, &[hdr(0x300, 1), 1]);
    t.put_words(0x10_0010, &[hdr(0x304, 1), 2]);
    let mut l = Local::new();
    t.set_put(0x800);
    t.drain(&mut l, &Settings::default());
    assert_eq!((r.getoff.get(), t.words()), (0x800, vec![(0x300, 1)]));
    t.set_put(0x10_0018);
    t.drain(&mut l, &Settings::default());
    assert_eq!(t.words(), [(0x300, 1), (0x304, 2)]);
}

/// `test_gcm_park_reuse.c`: a park the walker has left is forgotten, so the next one at the same
/// place has its whole grace. At offset 0, the start of a ring, it was never forgotten.
#[test]
fn a_park_left_and_met_again_waits_anew() {
    let r = Regs::new();
    let mut t = T::new(&r);
    let (mut l, s) = (Local::new(), Settings::default());
    t.put_words(0, &[jump(0), 0]);
    t.set_put(8);
    t.drain(&mut l, &s);
    assert_ne!(r.park_since.get(), 0);
    // The title writes over it, and parks there again a lap later.
    t.put_words(0, &[0, jump(0)]);
    t.set_put(0);
    r.getoff.set(4);
    t.drain(&mut l, &s);
    t.put_words(0, &[jump(0), 0]);
    t.set_put(8);
    t.now += 1000;
    t.drain(&mut l, &s);
    assert!(!t.ev.iter().any(|e| matches!(e, Ev::Resync(_))));
    t.now += 1000;
    t.drain(&mut l, &s);
    assert_eq!(
        t.ev.iter().filter(|e| matches!(e, Ev::Resync(_))).count(),
        1
    );
}

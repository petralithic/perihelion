use super::{ReportClock, Word, covers, decode, nv4097_release_publishes_get};

/// The old C tests, in the walker's order (`gcm_fifo_jump_target`, the CALL, RETURN and
/// method-header branches of `gcm_rsx_process_fifo_unlocked`).
fn old_decode(w: u32) -> Word {
    if (w >> 29) == 1 {
        return Word::Jump(w & 0x1FFF_FFFC);
    }
    if (w & 0xE000_0003) == 1 {
        return Word::Jump(w & 0xFFFF_FFFC);
    }
    if (w & 3) == 2 {
        return Word::Call(w & 0x1FFF_FFFC);
    }
    if w == 0x0002_0000 {
        return Word::Ret;
    }
    let ty = w >> 29;
    if ty == 0 || ty == 2 {
        return Word::Methods {
            method: w & 0x1FFC,
            count: (w >> 18) & 0x7FF,
            subch: (w >> 13) & 7,
            incrementing: ty == 0,
        };
    }
    Word::Other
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

#[test]
fn decode_matches_the_old_c_on_every_shape_of_word() {
    let mut r = Rng(0x9E37_79B9_7F4A_7C15);
    for _ in 0..4_000_000 {
        let w = r.next();
        assert_eq!(decode(w), old_decode(w), "{w:#010X}");
    }
    // Every top-3-bit and low-2-bit combination with edge middles.
    for top in 0..8u32 {
        for low in 0..4u32 {
            for mid in [0, 0x0002_0000 >> 2, 0x7FF << 16, 0x07FF_FFFF, 0x1D70 >> 2] {
                let w = (top << 29) | (mid << 2) | low;
                assert_eq!(decode(w), old_decode(w), "{w:#010X}");
            }
        }
    }
    assert_eq!(decode(0x0002_0000), Word::Ret);
}

/// What a walk of a stream produces: each method word with its value and the IO offset
/// just past its command, and each release's published `get`.
#[derive(Debug, PartialEq, Eq)]
enum Ev {
    Method { m: u32, v: u32, end: u32 },
    PublishGet(u32),
    Release { m: u32, v: u32 },
}

/// A walk over a little FIFO (IO offsets index `mem` by 4), JUMP/CALL/RETURN followed, with
/// the release rule given: the old C loop's shape with its decode and release test.
fn walk(
    mem: &[u32],
    put: u32,
    dec: impl Fn(u32) -> Word,
    publishes: impl Fn(u32) -> bool,
) -> Vec<Ev> {
    let (mut get, mut call, mut budget, mut out) = (0u32, 0u32, 4096, Vec::new());
    let word = |off: u32| mem.get((off / 4) as usize).copied().unwrap_or(0);
    while get != put && budget > 0 {
        budget -= 1;
        match dec(word(get)) {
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
                subch,
                incrementing,
            } => {
                let end = get + 4 + count * 4;
                for i in 0..count {
                    let m = if incrementing { method + i * 4 } else { method };
                    let v = word(get + 4 + i * 4);
                    out.push(Ev::Method { m, v, end });
                    let release = m == 0x6C || (subch == 0 && publishes(m));
                    if release {
                        out.push(Ev::PublishGet(end));
                        out.push(Ev::Release { m, v });
                    }
                }
                get = end;
            }
            Word::Other => get += 4,
        }
    }
    out
}

/// The old C's release rule before #797: only NV406E RELEASE published `get` first.
fn old_release_rule(_m: u32) -> bool {
    false
}

#[test]
fn synthetic_streams_walk_in_the_same_order_with_the_same_values() {
    let mut r = Rng(0x2545_F491_4F6C_DD1D);
    let mut releases = 0;
    for _ in 0..20_000 {
        // A ring of method packets, a CALL into a subroutine block, NOPs and a JUMP to put.
        let mut mem = vec![0u32; 0x210];
        let mut at = 0usize;
        while at < 120 {
            match r.next() % 6 {
                0 => at += 1, // NOP
                1 => {
                    mem[at] = (0x200 << 2) | 2; // CALL 0x800
                    at += 1;
                }
                _ => {
                    let count = 1 + r.next() % 4;
                    let ni = r.next().is_multiple_of(3);
                    let m = [0x1D70, 0x1D74, 0x1D6C, 0x6C, 0x180, 0x1800][(r.next() % 6) as usize];
                    let subch = u32::from(r.next().is_multiple_of(4));
                    mem[at] = (u32::from(ni) << 30) | (count << 18) | (subch << 13) | m;
                    for i in 0..count as usize {
                        mem[at + 1 + i] = r.next();
                    }
                    at += 1 + count as usize;
                }
            }
        }
        // The subroutine at 0x800: one release and a RETURN.
        mem[0x200] = (1 << 18) | 0x1D74;
        mem[0x201] = r.next();
        mem[0x202] = 0x0002_0000;
        let put = u32::try_from(at * 4).unwrap();
        let new = walk(&mem, put, decode, nv4097_release_publishes_get);
        let old = walk(&mem, put, old_decode, nv4097_release_publishes_get);
        assert_eq!(new, old);
        // The method order and values are the old ones; #797 adds get publications.
        let strip = |v: &[Ev]| -> Vec<(u32, u32)> {
            v.iter()
                .filter_map(|e| match e {
                    Ev::Method { m, v, .. } => Some((*m, *v)),
                    _ => None,
                })
                .collect()
        };
        let before = walk(&mem, put, old_decode, old_release_rule);
        assert_eq!(strip(&new), strip(&before));
        releases += new
            .iter()
            .filter(|e| {
                matches!(
                    e,
                    Ev::Release {
                        m: 0x1D70 | 0x1D74,
                        ..
                    }
                )
            })
            .count();
    }
    assert!(releases > 1000);
}

#[test]
fn a_release_publishes_get_past_its_command() {
    // SET 0x1D74 count 1 at offset 0: get is published as 8 before the label lands.
    let mem = [(1 << 18) | 0x1D74, 0xAB];
    let ev = walk(&mem, 8, decode, nv4097_release_publishes_get);
    assert_eq!(
        ev,
        [
            Ev::Method {
                m: 0x1D74,
                v: 0xAB,
                end: 8
            },
            Ev::PublishGet(8),
            Ev::Release { m: 0x1D74, v: 0xAB }
        ]
    );
}

#[test]
fn the_put_kick_range_wraps_as_unsigned() {
    assert!(covers(0x1000, 4, 0x1000));
    assert!(covers(0x0FFC, 8, 0x1000));
    assert!(!covers(0x1000, 0, 0x1000));
    assert!(!covers(0x1004, 0xFFFF_FFF0, 0x1000));
    assert!(!covers(0x0F00, 0x100, 0x1000));
}

/// Upstream's `gcm_report_clock.h`, transcribed.
fn old_stamp(c: &ReportClock, now: u64, last: u64) -> u64 {
    #[allow(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::useless_let_if_seq,
        clippy::implicit_saturating_sub,
        clippy::manual_saturating_arithmetic,
        reason = "a transcription of the C"
    )]
    let t = {
        let mut t = now;
        if c.scale < 1.0 {
            let mut busy = c.busy_ns;
            if c.in_drain && now > c.drain_t0 {
                busy += now - c.drain_t0;
            }
            let hidden = (busy as f64 * (1.0 - c.scale)) as u64;
            t = if hidden < now { now - hidden } else { 0 };
        }
        t
    };
    if t <= last { last + 1 } else { t }
}

#[test]
fn report_stamps_rise_and_leave_out_the_drain_share() {
    for scale in [0.0, 0.25, 1.0] {
        let mut c = ReportClock::new(scale);
        let (mut now, mut last) = (1_000u64, 0u64);
        let mut r = Rng(7);
        for i in 0..10_000u32 {
            now += u64::from(r.next() % 5000);
            if i % 3 == 0 {
                c.drain_begin(now);
            } else if i % 3 == 2 {
                c.drain_end(now);
            }
            let t = c.stamp(now, last);
            assert_eq!(t, old_stamp(&c, now, last));
            assert!(t > last);
            last = t;
        }
    }
    let mut c = ReportClock::new(0.0);
    c.drain_begin(100);
    c.drain_end(600);
    assert_eq!(c.stamp(1000, 0), 500, "the 500 ns drain is left out");
    assert_eq!(ReportClock::new(1.0).stamp(1000, 0), 1000);
}

#[test]
fn the_scale_setting_parses_like_strtod_with_nothing_after() {
    assert!((ReportClock::parse_scale(None) - 1.0).abs() < f64::EPSILON);
    assert!((ReportClock::parse_scale(Some("")) - 1.0).abs() < f64::EPSILON);
    assert!((ReportClock::parse_scale(Some("off")) - 1.0).abs() < f64::EPSILON);
    assert!((ReportClock::parse_scale(Some("0x")) - 1.0).abs() < f64::EPSILON);
    assert!(ReportClock::parse_scale(Some("0")).abs() < f64::EPSILON);
    assert!((ReportClock::parse_scale(Some("0.5 ")) - 0.5).abs() < f64::EPSILON);
    assert!((ReportClock::new(2.0).scale - 1.0).abs() < f64::EPSILON);
    assert!((ReportClock::new(f64::NAN).scale - 1.0).abs() < f64::EPSILON);
}

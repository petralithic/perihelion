//! The C interpreter this replaces gave the same registers, local store and `pc` for 40,000 random
//! and special operands of every opcode, in both rounding modes: [`RESULTS`] are its results. The
//! ISA's own are checked against RPCS3 (`cargo test -p perihelion-ctests --test spu_diff`).

use super::*;
use crate::spu::mfc::ctx::test_ctx::Owned;

const AT: u32 = 0x4000;
/// `stop`.
const STOP: u32 = 0;

/// Instructions by their fields, as in chapter 2 of the ISA.
fn rr(op: u32, rb: u32, ra: u32, rt: u32) -> u32 {
    op << 21 | rb << 14 | ra << 7 | rt
}
fn ri10(op: u32, i: i32, ra: u32, rt: u32) -> u32 {
    op << 24 | (i.cast_unsigned() & 0x3FF) << 14 | ra << 7 | rt
}
fn ri16(op: u32, i: i32, rt: u32) -> u32 {
    op << 23 | (i.cast_unsigned() & 0xFFFF) << 7 | rt
}
fn ri18(op: u32, i: u32, rt: u32) -> u32 {
    op << 25 | i << 7 | rt
}

/// No image, so that nothing looks for lifted code.
fn program(at: u32, words: &[u32]) -> Owned {
    let mut c = Owned::new(-1);
    for (i, &w) in (0..).zip(words) {
        c.put32((at + 4 * i) & LS_MASK, w);
    }
    c.ctx().pc = at;
    c
}

fn interpret(c: &mut Owned, at: u32) -> End {
    // SAFETY: the test's own context.
    unsafe { run(c.ctx(), at, None) }
}

/// Where `insn` at `pc` goes.
fn jump(pc: u32, insn: u32) -> Option<u32> {
    let mut c = program(pc, &[insn]);
    // SAFETY: as above.
    match unsafe { step(Cpu::new(c.ctx())) } {
        Flow::Jump(to) => Some(to & PC_MASK),
        Flow::Next => None,
        Flow::Stop => panic!("stopped"),
    }
}

/// What `insn` leaves in register 4.
fn result(insn: u32, pc: u32, set: impl FnOnce(&mut Owned)) -> [u32; 4] {
    let mut c = program(pc, &[insn]);
    set(&mut c);
    // SAFETY: as above.
    assert!(matches!(unsafe { step(Cpu::new(c.ctx())) }, Flow::Next));
    c.ctx().gpr[4]
}

#[test]
fn immediates() {
    let load = |op, i| result(ri16(op, i, 4), AT, |_| ())[0];
    for (i, il, ilh, ilhu) in [
        (0, 0, 0, 0),
        (1, 1, 0x1_0001, 0x1_0000),
        (0x7FFF, 0x7FFF, 0x7FFF_7FFF, 0x7FFF_0000),
        (0x8000, 0xFFFF_8000, 0x8000_8000, 0x8000_0000),
        (0xBEEF, 0xFFFF_BEEF, 0xBEEF_BEEF, 0xBEEF_0000),
        (0xFFFF, 0xFFFF_FFFF, 0xFFFF_FFFF, 0xFFFF_0000),
    ] {
        assert_eq!(
            [load(0x81, i), load(0x83, i), load(0x82, i)],
            [il, ilh, ilhu]
        );
    }
    assert_eq!(load(0xC1, 0x8000), 0x8000);
    for i in [0x3_FFFF, 0x2_0000] {
        assert_eq!(result(ri18(0x21, i, 4), AT, |_| ()), [i; 4]);
    }
    let ten = |op, i| result(ri10(op, i, 3, 4), AT, |c| c.ctx().gpr[3] = [0x1000; 4])[0];
    assert_eq!(ten(0x1C, -1), 0xFFF);
    assert_eq!(ten(0x04, 511), 0x11FF);
    // Moves a scalar's bytes into the quadword at 0x1007: the count is unsigned, and wraps.
    let cbd = |i| result(rr(0x1F4, i, 3, 4), AT, |c| c.ctx().gpr[3] = [0x1000; 4]);
    assert_eq!(cbd(7), [0x1011_1213, 0x1415_1603, 0x1819_1A1B, 0x1C1D_1E1F]);
    assert_eq!(cbd(0x47), cbd(7));
}

#[test]
fn addresses() {
    // Relative to the instruction, round the end of local store.
    let br = |pc, i| jump(pc, ri16(0x64, i, 0));
    assert_eq!(br(0x200, 0x10), Some(0x240));
    assert_eq!(br(0x3_FFFC, 1), Some(0));
    assert_eq!(br(0, -1), Some(0x3_FFFC));
    // And from the start of it.
    let bra = |i| jump(0x100, ri16(0x60, i, 0));
    assert_eq!(bra(0x4000), Some(0x1_0000));
    assert_eq!(bra(-1), Some(0x3_FFFC));

    let load = |at: u32, pc, insn| {
        let r = result(insn, pc, |c| {
            c.ctx().gpr[3][0] = 0x1000;
            c.put32(at, 0x1234_5678);
        });
        assert_eq!(r[0], 0x1234_5678, "{insn:08X}");
    };
    load(0x100, 0x104, ri16(0x67, -1, 4));
    load(0x10, 0x3_FFF0, ri16(0x67, 8, 4));
    load(0x3_FFE0, 0x20, ri16(0x67, -16, 4));
    load(0x3_FFF0, AT, ri16(0x61, -1, 4));
    // By quadwords from a register.
    load(0x1030, AT, ri10(0x34, 3, 3, 4));
    load(0xFE0, AT, ri10(0x34, -2, 3, 4));
    load(0x3_F000, AT, ri10(0x34, -512, 3, 4));
}

#[test]
fn shufb_is_the_same_by_bytes() {
    let mut x = 0x9E37_79B9_7F4A_7C15_u128;
    let mut q = || {
        x = x
            .wrapping_mul(0x2360_ED05_1FC6_5DA4_4385_DF64_9FCC_F645)
            .wrapping_add(1);
        ops::from_number(x ^ x >> 64)
    };
    for _ in 0..10_000 {
        let (a, b, control) = (q(), q(), q());
        assert_eq!(ops::shufb(a, b, control), ops::shufb_plain(a, b, control));
    }
    for c in 0..=255_u8 {
        let (a, b) = (q(), q());
        let control = Q::splat(u32::from_be_bytes([c; 4]));
        assert_eq!(ops::shufb(a, b, control), ops::shufb_plain(a, b, control));
    }
}

/// `il 2,5; il 3,7; a 4,2,3; ai 4,4,100; rotqbyi 5,4,0; sf 6,2,3; stqd 4,0(1); stop`.
const SUM: [u32; 8] = [
    0x4080_0282,
    0x4080_0383,
    0x1800_C104,
    0x1C19_0204,
    0x3F80_0205,
    0x0800_C106,
    0x2400_0084,
    STOP,
];

#[test]
fn runs_to_a_stop() {
    let mut c = program(0, &SUM);
    c.ctx().gpr[1][0] = 0x100;
    assert_eq!(interpret(&mut c, 0), End::Stopped);
    let x = c.ctx();
    assert_eq!([2, 3, 4, 5, 6].map(|r| x.gpr[r][0]), [5, 7, 112, 112, 2]);
    assert_eq!((x.status, x.stop_code, x.pc), (STOPPED, 0, 0x20));
    assert_eq!(c.ls()[0x100..0x104], [0, 0, 0, 112]);
}

#[test]
fn loops() {
    // il 2,0; il 3,5; loop: ai 2,2,1; ceq 4,2,3; brz 4,loop; stop.
    let words = [
        0x4080_0002,
        0x4080_0283,
        0x1C00_4102,
        0x7800_C104,
        0x207F_FF04,
        STOP,
    ];
    let mut c = program(0, &words);
    assert_eq!(interpret(&mut c, 0), End::Stopped);
    assert_eq!(c.ctx().gpr[2][0], 5);
}

#[test]
fn hands_back_at_the_return_point() {
    let mut c = program(0, &SUM);
    c.ctx().image_id = 0;
    // SAFETY: the test's own context.
    let mut go = |sp| unsafe {
        let x = std::ptr::from_mut(c.ctx());
        (*x).drain_ret_sp = sp;
        (*x).gpr[1][0] = 0x100;
        (run(x, 0, Some(4)), (*x).pc)
    };
    assert_eq!(go(0), (End::HandedBack, 4));
    assert_eq!(go(0x100), (End::HandedBack, 4));
    // The same address, in a deeper call.
    assert_eq!(go(0x180), (End::Stopped, 0x20));
    // Without an image nothing is there to go on.
    c.ctx().image_id = -1;
    // SAFETY: as above.
    assert_eq!(unsafe { run(c.ctx(), 0, Some(4)) }, End::Stopped);
}

#[test]
fn assertions_and_unknown_instructions_halt() {
    // heqi 2,0 on a zero.
    let mut c = program(AT, &[0x7F00_0100]);
    assert_eq!(interpret(&mut c, AT), End::Stopped);
    let x = c.ctx();
    assert_eq!((x.status, x.stop_code, x.pc), (HALTED, ASSERTION, AT));

    // heqi 2,1 goes on.
    let mut c = program(AT, &[0x7F00_4100, STOP]);
    assert_eq!(interpret(&mut c, AT), End::Stopped);
    assert_eq!((c.ctx().status, c.ctx().pc), (STOPPED, AT + 8));
    // No instruction has this opcode.
    let mut c = program(AT, &[0x004 << 21]);
    assert_eq!(interpret(&mut c, AT), End::Stopped);
    assert_eq!((c.ctx().status, c.ctx().pc), (HALTED, AT));
}

#[test]
fn a_receive_gets_the_event_sent_to_it() {
    // stop 0x110; stop 1.
    let words = [RECEIVE_EVENT, 1];
    let mut c = program(AT, &words);
    let end = |c: &mut Owned| {
        let ran = with_event([7, 8, 9], || {
            // SAFETY: a live channel.
            unsafe { Channel::push(&raw mut c.ctx().ch_out_mbox, 0x55, 1) };
            assert_eq!(interpret(c, AT), End::Stopped);
            true
        });
        assert!(ran);
    };
    end(&mut c);
    assert_eq!(c.ctx().stop_code, 1);
    // SAFETY: as above.
    assert_eq!(unsafe { Channel::len(&raw const c.ctx().ch_out_mbox) }, 0);
    let got: Vec<_> = std::iter::from_fn(|| c.ctx().next_reply()).collect();
    assert_eq!(got, [0, 7, 8, 9]);
    // One event is one answer, and it isn't left for the next program.
    c.put32(AT + 4, RECEIVE_EVENT);
    end(&mut c);
    assert_eq!((c.ctx().stop_code, c.ctx().pc), (RECEIVE_EVENT, AT + 8));
    assert_eq!(interpret(&mut c, AT), End::Stopped);
    assert_eq!(c.ctx().pc, AT + 4);
}

/// A generator that is the same on every host.
struct Random(u64);

impl Random {
    fn next(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 16) as u32
    }

    /// Numbers that matter to some instruction: small ones, singles near 1, exponents and
    /// fractions at their ends, and the high words of such doubles.
    fn operand(&mut self) -> u32 {
        const SPECIAL: [u32; 16] = [
            0,
            1 << 31,
            1,
            u32::MAX >> 1,
            u32::MAX,
            0x3F80_0000,
            0x007F_FFFF,
            0x0080_0000,
            0x7F80_0000,
            0x7FC0_0000,
            0x7FF0_0000,
            0x3FF0_0000,
            0x000F_FFFF,
            0x4F00_0000,
            0x4EFF_FFFF,
            0x0001_0203,
        ];
        let v = self.next();
        match self.next() % 8 {
            0 | 1 => SPECIAL[v as usize % 16],
            2 => v & 0xFF,
            3 => v & 0x807F_FFFF | (112 + self.next() % 32) << 23,
            4 => SPECIAL[v as usize % 16] ^ 1 << (self.next() % 32),
            5 => v & 0x800F_FFFF | (1000 + self.next() % 48) << 20,
            _ => v,
        }
    }
}

/// What each instruction leaves behind for 200 operands, as one number.
fn digests() -> String {
    let mut out = String::new();
    for (name, first, bits) in table::all() {
        // The runtime's own tests cover the channels.
        if ["rdch", "wrch", "rchcnt"].contains(&name) {
            continue;
        }
        let mut r = Random(0x1234_5678_9ABC_DEF1);
        let mut c = program(0, &[]);
        let mut digest = 0_u32;
        let mut add = |v: u32| digest = (digest.rotate_left(5) ^ v).wrapping_mul(0x9E37_79B9);
        for _ in 0..200 {
            let insn = first | r.next() & u32::MAX >> bits;
            let pc = r.next() & PC_MASK;
            c.put32(pc, insn);
            let x = c.ctx();
            for n in [0, 7, 14, 21].map(|at| (insn >> at) as usize & 127) {
                x.gpr[n] = std::array::from_fn(|_| r.operand());
            }
            (x.pc, x.srr0, x.event_mask, x.stop_code) = (pc, r.next(), r.next() & 1, 0);
            x.event_status
                .store(1, std::sync::atomic::Ordering::Relaxed);
            let at = x.gpr[Word(insn).ra()][0] & LS_MASK & !15;
            // SAFETY: the test's own context.
            add(match unsafe { step(Cpu::new(x)) } {
                Flow::Next => 1,
                Flow::Jump(to) => to & PC_MASK,
                Flow::Stop => x.stop_code ^ x.pc,
            });
            for n in [Word(insn).rt(), Word(insn).rc()] {
                x.gpr[n].into_iter().for_each(&mut add);
            }
            add(x.int_enable);
            add(Ls::new(c.ls_mut()).w(at));
        }
        out += &format!("{name} {digest:08x}\n");
    }
    out
}

const RESULTS: &str = include_str!("results.txt");

#[test]
fn every_instruction_gives_the_recorded_results() {
    let check = |mode: &str, got: String| {
        let wrong: Vec<_> = got
            .lines()
            .zip(RESULTS.lines())
            .filter(|(a, b)| a != b)
            .collect();
        assert!(wrong.is_empty(), "{mode}: {wrong:?}");
        assert_eq!(got.lines().count(), RESULTS.lines().count());
    };
    if std::env::var_os("SPU_RESULTS_WRITE").is_some() {
        std::fs::write("src/spu/interp/results.txt", digests()).unwrap();
        return;
    }
    check("the host's mode", digests());
    let mode = crate::spu::float_mode::enter();
    let got = digests();
    crate::spu::float_mode::leave(&mode);
    check("the SPU's mode", got);
}

//! The vertex program decompiler's flow-control scan.
//!
//! [`super::vp_decompile`] writes a program with branches (BRA, BRI, CAL, CLI, RET, BRB, CLB) as a
//! block state machine: each block is `if (_pc == N) { ... _pc = next-or-target; }` inside a
//! bounded `[loop]`. [`scan`] finds what that needs before a line is written: where the program
//! ends, which instructions open a block (the entry, every branch target and the instruction
//! after every branch), and whether any branch that can be taken goes backward or calls, which
//! is the only way the machine runs more than one round.
//!
//! Two things it fixes over the C scan it replaces. A branch to the program's end or past it
//! (a "skip to the end", or the fall-through of a branch that is the last instruction) named no
//! block, so `_pc` matched nothing and the loop spun all of its 16,384 rounds for every vertex;
//! the decompiler now ends the program there (`_pc = -1`) for any destination at or past
//! [`Flow::len`]. And a program that can loop stops after [`rounds`] rounds (256 by default,
//! `RSX_VP_ROUNDS=<n>` for 8 to 16,384) instead of 16,384 when its loop never meets its exit;
//! programs that cannot loop keep the old bound, which they never reach, so the text (and the
//! shader-cache entry) of one that neither loops nor branches to its end stays the same. One
//! round runs every block in order, so a loop costs a round per backward branch it takes, not a
//! round per block.

use std::sync::OnceLock;

/// The decompiler's table bound (`RSX_VP_MAX_INSTR`): a program has at most this many slots.
pub const MAX_INSTR: usize = 1024;

/// The loop bound of a program that cannot loop: one round is all it ever runs.
pub const OLD_ROUNDS: u32 = 16_384;

/// The default bound of a program that can loop.
pub const DEFAULT_ROUNDS: u32 = 256;

/// What [`scan`] found.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Flow {
    /// Instructions up to and including the one with the end bit (or as many as fit).
    pub len: usize,
    /// Whether any instruction is a branch, so the program is written as a state machine.
    pub has_flow: bool,
    /// Whether a branch that can be taken goes backward, calls or returns from the entry's path:
    /// only then can the machine need a second round.
    pub loops: bool,
    /// `leader[i]`: instruction `i` opens a block. `MAX_INSTR + 1` entries, so the one after the
    /// last slot has a place.
    pub leader: Vec<bool>,
}

const BRA: u32 = 0x08;
const BRI: u32 = 0x09;
const CAL: u32 = 0x0A;
const CLI: u32 = 0x0B;
const RET: u32 = 0x0C;
const BRB: u32 = 0x11;
const CLB: u32 = 0x12;

const fn is_flow(op: u32) -> bool {
    matches!(op, BRA | BRI | CAL | CLI | RET | BRB | CLB)
}

/// One instruction's four words, as `rd_le` reads them (the program is in host order).
fn words(ucode: &[u8], i: usize) -> [u32; 4] {
    std::array::from_fn(|w| {
        let o = i * 16 + w * 4;
        u32::from_le_bytes([ucode[o], ucode[o + 1], ucode[o + 2], ucode[o + 3]])
    })
}

/// The branch target (NV40 layout): D0[23] << 9 | D2[0:5] << 3 | D3[29:31], an absolute slot,
/// made relative to the slot the program starts at.
const fn target(d: [u32; 4], base: u32) -> usize {
    let t = (((d[0] >> 23) & 1) << 9) | ((d[2] & 0x3F) << 3) | ((d[3] >> 29) & 7);
    (if t >= base { t - base } else { t }) as usize
}

/// The flow of the program in `ucode` (whole 16-byte instructions; a partial one is ignored),
/// starting at VP slot `base`, with `SET_TRANSFORM_BRANCH_BITS` `bits` deciding BRB and CLB.
#[must_use]
pub fn scan(ucode: &[u8], base: u32, bits: u32) -> Flow {
    let mut leader = vec![false; MAX_INSTR + 1];
    let (mut len, mut has_flow) = (0, false);
    while (len + 1) * 16 <= ucode.len() && len < MAX_INSTR {
        let d = words(ucode, len);
        if is_flow((d[1] >> 27) & 0x1F) {
            has_flow = true;
            let t = target(d, base);
            if t < MAX_INSTR {
                leader[t] = true;
            }
            leader[len + 1] = true;
        }
        len += 1;
        if d[3] & 1 != 0 {
            break;
        }
    }
    leader[0] = true;
    let loops = has_flow && can_loop(ucode, len, base, bits);
    Flow {
        len,
        has_flow,
        loops,
        leader,
    }
}

/// Whether a branch that can be taken, on a path from the entry that can run, goes backward or
/// is a call or return. A branch with condition 0 is never taken and one with condition 7 always
/// is; BRB and CLB are taken exactly when their branch bit has the value they test (the
/// decompiler bakes the bits in and ignores the condition for them).
fn can_loop(ucode: &[u8], len: usize, base: u32, bits: u32) -> bool {
    let mut reach = vec![false; len];
    let mut stack = vec![0usize];
    if len > 0 {
        reach[0] = true;
    }
    while let Some(i) = stack.pop() {
        if i >= len {
            continue;
        }
        let d = words(ucode, i);
        let op = (d[1] >> 27) & 0x1F;
        let end = d[3] & 1 != 0;
        let mut next = [None, None];
        if is_flow(op) {
            let (can, must) = if op == BRB || op == CLB {
                let taken = (bits >> ((d[3] >> 23) & 0x1F)) & 1 == (d[3] >> 28) & 1;
                (taken, taken)
            } else {
                let cond = (d[0] >> 10) & 7;
                (cond != 0, cond == 7)
            };
            if can {
                let t = target(d, base);
                if matches!(op, CAL | CLI | RET | CLB) || t <= i {
                    return true;
                }
                next[0] = Some(t);
            }
            if !must && !end {
                next[1] = Some(i + 1);
            }
        } else if !end {
            next[0] = Some(i + 1);
        }
        for s in next.into_iter().flatten() {
            if s < len && !reach[s] {
                reach[s] = true;
                stack.push(s);
            }
        }
    }
    false
}

/// The most rounds a program that can loop gets: `RSX_VP_ROUNDS` (clamped to 8..=16,384) or
/// [`DEFAULT_ROUNDS`], read once.
pub fn rounds() -> u32 {
    static R: OnceLock<u32> = OnceLock::new();
    *R.get_or_init(|| {
        std::env::var("RSX_VP_ROUNDS")
            .ok()
            .and_then(|v| v.trim().parse::<i64>().ok())
            .map_or(DEFAULT_ROUNDS, |n| n.clamp(8, OLD_ROUNDS as i64) as u32)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An instruction: scalar op `op`, condition `cond`, branch target `t` (absolute), end bit,
    /// and for BRB/CLB the branch bit index `bi` and the value `want` that takes it.
    fn ins(op: u32, cond: u32, t: u32, end: bool, bi: u32, want: u32) -> [u32; 4] {
        let d0 = (cond << 10) | (((t >> 9) & 1) << 23);
        let d1 = op << 27;
        let d2 = (t >> 3) & 0x3F;
        let d3 = ((t & 7) << 29) | (want << 28) | (bi << 23) | u32::from(end);
        [d0, d1, d2, d3]
    }

    fn alu(end: bool) -> [u32; 4] {
        ins(0x01, 7, 0, end, 0, 0) // MOV
    }

    fn prog(p: &[[u32; 4]]) -> Vec<u8> {
        p.iter().flatten().flat_map(|w| w.to_le_bytes()).collect()
    }

    /// The C scan this replaces (`rsx_vp_decompiler.c` before the port), word for word: the
    /// leaders, whether there is flow, and how many instructions it walked.
    fn old_scan(ucode: &[u8], base: u32) -> (Vec<bool>, bool, usize) {
        let mut leader = vec![false; MAX_INSTR + 1];
        let mut has_flow = false;
        let (mut o2, mut k) = (0usize, 0usize);
        while o2 + 16 <= ucode.len() && k < MAX_INSTR {
            let d = words(ucode, k);
            let so = (d[1] >> 27) & 0x1F;
            if [0x08, 0x09, 0x0A, 0x0B, 0x0C, 0x11, 0x12].contains(&so) {
                has_flow = true;
                let t = (((d[0] >> 23) & 1) << 9) | ((d[2] & 0x3F) << 3) | ((d[3] >> 29) & 7);
                let t = if t >= base { t - base } else { t } as usize;
                if t < MAX_INSTR {
                    leader[t] = true;
                }
                leader[k + 1] = true;
            }
            k += 1;
            o2 += 16;
            if d[3] & 1 != 0 {
                break;
            }
        }
        leader[0] = true;
        (leader, has_flow, k)
    }

    #[test]
    fn matches_the_old_scan_on_random_programs() {
        let mut s = 0x9E37_79B9_7F4A_7C15u64;
        let mut rnd = move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s as u32
        };
        for round in 0..20_000 {
            let n = 1 + (rnd() % 40) as usize + if round % 50 == 0 { 1100 } else { 0 };
            let mut bytes = Vec::with_capacity(n * 16 + 8);
            for _ in 0..n {
                let mut d = [rnd(), rnd(), rnd(), rnd()];
                // Mostly no end bit, some flow ops, so programs run on and branch.
                if rnd() % 8 != 0 {
                    d[3] &= !1;
                }
                if rnd() % 3 == 0 {
                    d[1] = (d[1] & !(0x1F << 27))
                        | ([8, 9, 10, 11, 12, 17, 18][rnd() as usize % 7] << 27);
                }
                bytes.extend(d.iter().flat_map(|w| w.to_le_bytes()));
            }
            bytes.truncate(bytes.len() - (rnd() % 3) as usize * 4); // a partial last instruction
            let base = rnd() % 600;
            let f = scan(&bytes, base, rnd());
            let (leader, has_flow, k) = old_scan(&bytes, base);
            assert_eq!(
                (f.leader, f.has_flow, f.len),
                (leader, has_flow, k),
                "round {round}"
            );
        }
    }

    #[test]
    fn length_ends_at_the_end_bit() {
        let f = scan(
            &prog(&[alu(false), alu(false), alu(true), alu(false)]),
            0,
            0,
        );
        assert_eq!((f.len, f.has_flow, f.loops), (3, false, false));
    }

    #[test]
    fn a_forward_branch_to_the_end_does_not_loop() {
        // @0 BRA 3 (cond GT), @1 MOV, @2 MOV end: the target is the program's length.
        let p = prog(&[ins(BRA, 4, 3, false, 0, 0), alu(false), alu(true)]);
        let f = scan(&p, 0, 0);
        assert_eq!((f.len, f.has_flow, f.loops), (3, true, false));
        assert!(f.leader[0] && f.leader[1] && f.leader[3]);
    }

    #[test]
    fn a_branch_that_is_the_last_instruction_does_not_loop() {
        let p = prog(&[alu(false), ins(BRA, 4, 0x105, true, 0, 0)]);
        let f = scan(&p, 0x100, 0);
        assert_eq!((f.len, f.loops), (2, false));
    }

    #[test]
    fn backward_branches_and_calls_loop_when_they_can_be_taken() {
        let back = |cond| prog(&[alu(false), ins(BRA, cond, 0, false, 0, 0), alu(true)]);
        assert!(scan(&back(2), 0, 0).loops);
        assert!(!scan(&back(0), 0, 0).loops, "condition 0 is never taken");
        let call = prog(&[
            ins(CAL, 7, 2, false, 0, 0),
            alu(true),
            alu(false),
            ins(RET, 7, 0, true, 0, 0),
        ]);
        assert!(scan(&call, 0, 0).loops);
    }

    #[test]
    fn branch_bits_decide_brb() {
        // @0 BRB 3 taken when bit 15 is 1, skipping @1 BRA 0 (a backward branch).
        let p = prog(&[
            ins(BRB, 7, 3, false, 15, 1),
            alu(false),
            ins(BRA, 7, 0, false, 0, 0),
            alu(true),
        ]);
        assert!(!scan(&p, 0, 1 << 15).loops, "taken: the loop is skipped");
        assert!(scan(&p, 0, 0).loops, "not taken: the backward branch runs");
    }

    #[test]
    fn an_always_taken_branch_skips_its_fall_through() {
        // @0 BRA 2 always, @1 BRA 0 (unreachable backward branch), @2 MOV end.
        let p = prog(&[
            ins(BRA, 7, 2, false, 0, 0),
            ins(BRA, 7, 0, false, 0, 0),
            alu(true),
        ]);
        assert!(!scan(&p, 0, 0).loops);
    }
}

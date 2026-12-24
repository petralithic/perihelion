//! Whole-image analyses the lifter runs before translating: which indirect branches are
//! returns and which are jumps, and the `--merge-chunks` groups.

use super::{branch_target, no_rt_write, reg};
use crate::tools::spu_disasm::{Insn, Mnemonic as M};
use std::collections::{HashMap, HashSet};

/// The register a `bi`/`biz`/`binz`/`bihz`/`bihnz` branches to.
fn bi_target_reg(i: &Insn) -> Option<String> {
    let ops = i.ops();
    match i.mn {
        M::Bi => ops.first().map(|o| reg(o).to_string()),
        M::Biz | M::Binz | M::Bihz | M::Bihnz if ops.len() >= 2 => Some(reg(ops[1]).to_string()),
        _ => None,
    }
}

/// `ai $rX,$rX,0` / `ori $rX,$rX,0`: writes rX without changing it.
fn is_identity_move(i: &Insn) -> bool {
    if !matches!(i.mn, M::Ai | M::Ori) {
        return false;
    }
    let ops = i.ops();
    ops.len() == 3 && ops[0] == ops[1] && matches!(ops[2], "0" | "0x0")
}

/// An unconditional flow break: what precedes it is another basic block.
const fn is_block_break(mn: M) -> bool {
    matches!(mn, M::Bi | M::Br | M::Bra | M::Iret | M::Stop | M::Stopd)
}

const fn writes(i: &Insn, r: u32) -> bool {
    !no_rt_write(i.mn) && i.dest_reg() == r
}

/// `insns` sorted by address (stable), with each address's index.
fn ordered(insns: &[Insn]) -> (Vec<&Insn>, HashMap<u32, usize>) {
    let mut v: Vec<&Insn> = insns.iter().collect();
    v.sort_by_key(|i| i.addr);
    let idx = v.iter().enumerate().map(|(k, i)| (i.addr, k)).collect();
    (v, idx)
}

/// The instructions of `ordered` in `[s, e)`.
fn within<'a>(ordered: &'a [&'a Insn], s: u32, e: u32) -> &'a [&'a Insn] {
    let lo = ordered.partition_point(|i| i.addr < s);
    let hi = ordered.partition_point(|i| i.addr < e);
    &ordered[lo..hi.max(lo)]
}

/// `compute_bi_r0_jumps`: the `bi $r0` sites (and conditional ones) where `$r0` was last
/// set by an absolute or immediate load (`lqa`/`lqr`/`il`/`ila`) in the same block, so the
/// branch is a computed jump, not a return; plus the interrupt-window idiom whose only
/// in-function write to `$r0` is an identity move, resolved by the `il`/`ila` up to 12
/// instructions before in address order.
pub fn bi_r0_jumps(insns: &[Insn], bounds: &[(u32, u32)]) -> HashSet<u32> {
    let mut jumps = HashSet::new();
    let (ordered, idx_of) = ordered(insns);
    for &(s, e) in bounds {
        let func = within(&ordered, s, e);
        for (idx, insn) in func.iter().enumerate() {
            if bi_target_reg(insn).as_deref() != Some("0") {
                continue;
            }
            let (mut decided, mut only_identity) = (false, false);
            for w in func[..idx].iter().rev() {
                if is_block_break(w.mn) {
                    break;
                }
                if !writes(w, 0) {
                    continue;
                }
                if is_identity_move(w) {
                    only_identity = true;
                    continue;
                }
                if matches!(w.mn, M::Lqa | M::Lqr | M::Il | M::Ila) {
                    jumps.insert(insn.addr);
                }
                decided = true;
                break;
            }
            if decided || !only_identity {
                continue;
            }
            let gi = idx_of[&insn.addr];
            for w in ordered[gi.saturating_sub(12)..gi].iter().rev() {
                if !writes(w, 0) || is_identity_move(w) {
                    continue;
                }
                if matches!(w.mn, M::Il | M::Ila) {
                    jumps.insert(insn.addr);
                }
                break;
            }
        }
    }
    jumps
}

/// `compute_link_returns`: `bi $rN` sites (N != 0, N a link register some call sets)
/// where rN is a pure live-in of the basic block and no block branching in computed it:
/// returns through a non-r0 link register.
pub fn link_returns(insns: &[Insn], bounds: &[(u32, u32)]) -> HashSet<u32> {
    let mut link_regs: HashSet<u32> = insns
        .iter()
        .filter(|i| matches!(i.mn, M::Brsl | M::Brasl | M::Bisl | M::Bisled))
        .map(|i| i.raw & 0x7F)
        .collect();
    link_regs.remove(&0);
    let mut returns = HashSet::new();
    if link_regs.is_empty() {
        return returns;
    }
    let (ordered, idx_of) = ordered(insns);
    // Every br/bra source per target.
    let mut preds: HashMap<i64, Vec<u32>> = HashMap::new();
    for i in ordered.iter().filter(|i| matches!(i.mn, M::Br | M::Bra)) {
        let mut i16v = i64::from((i.raw >> 7) & 0xFFFF);
        if i16v & 0x8000 != 0 {
            i16v -= 0x10000;
        }
        let t = if i.mn == M::Bra {
            i16v << 2
        } else {
            i64::from(i.addr) + (i16v << 2)
        };
        preds.entry(t & 0x3FFFF).or_default().push(i.addr);
    }
    let computes = |w: &Insn, rn: u32| writes(w, rn) && !is_identity_move(w);
    for &(s, e) in bounds {
        for insn in within(&ordered, s, e) {
            let Some(tr) = bi_target_reg(insn) else {
                continue;
            };
            if tr == "0" {
                continue;
            }
            let Ok(rn) = tr.parse::<u32>() else { continue };
            if !link_regs.contains(&rn) {
                continue;
            }
            let gi = idx_of[&insn.addr];
            let mut block_start = s;
            let mut written = false;
            for j in (0..gi).rev() {
                let w = ordered[j];
                if is_block_break(w.mn) {
                    block_start = ordered[j + 1].addr;
                    break;
                }
                if computes(w, rn) {
                    written = true;
                    break;
                }
            }
            if written {
                continue;
            }
            let entered_computed = preds.iter().any(|(&t, srcs)| {
                (i64::from(block_start)..=i64::from(insn.addr)).contains(&t)
                    && srcs.iter().any(|src| {
                        idx_of.get(src).is_some_and(|&k| {
                            ordered[k.saturating_sub(23)..k]
                                .iter()
                                .rev()
                                .take_while(|w| !is_block_break(w.mn))
                                .any(|w| computes(w, rn))
                        })
                    })
            });
            if !entered_computed {
                returns.insert(insn.addr);
            }
        }
    }
    returns
}

/// `merge_chunk_groups`: runs of contiguous bounds from a function start (a call target,
/// an entry point or the first bound after a gap) up to the next start or `max_insns`.
/// Returns `{group start: group end}` for groups of more than one bound.
pub fn merge_chunk_groups(
    insns: &[Insn],
    bounds: &[(u32, u32)],
    max_insns: i64,
    entry_points: impl IntoIterator<Item = u32>,
) -> HashMap<u32, u32> {
    let mut call_targets: HashSet<u32> = entry_points.into_iter().collect();
    call_targets.extend(
        insns
            .iter()
            .filter(|i| matches!(i.mn, M::Brsl | M::Brasl))
            .filter_map(branch_target),
    );
    let mut ordered = bounds.to_vec();
    ordered.sort_unstable();
    let len4 = |(s, e): (u32, u32)| (i64::from(e) - i64::from(s)).div_euclid(4);
    let mut groups = HashMap::new();
    let mut i = 0;
    while i < ordered.len() {
        let (start, mut end) = ordered[i];
        let mut n = len4(ordered[i]);
        let mut j = i + 1;
        while j < ordered.len()
            && ordered[j].0 == end
            && !call_targets.contains(&ordered[j].0)
            && n + len4(ordered[j]) <= max_insns
        {
            end = ordered[j].1;
            n += len4(ordered[j]);
            j += 1;
        }
        if j > i + 1 {
            groups.insert(start, end);
        }
        i = j;
    }
    groups
}

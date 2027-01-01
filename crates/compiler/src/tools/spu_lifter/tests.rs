//! Ports of ps3recomp's lifter tests (`test_spu_lifter_merge_chunks.py`,
//! `test_spu_interpreter_interrupt_branches.py`, `tests/test_spu_fnms_zero_extended.py`,
//! the SPU half of `test_lifter_dedupe.py`) on small synthetic programs. The C-compiling
//! halves of those tests check the runtime, not the lifter, and stay in `ps3recomp`.

use super::Lifter;
use super::analysis::merge_chunk_groups;
use super::cli::lift_regions;
use super::passes::{reg_cache, st_fuse};
use crate::tools::spu_disasm::{Mnemonic as M, decode, disassemble};
use std::fmt::Write as _;

const fn ri16(op9: u32, i16: i32, rt: u32) -> u32 {
    (op9 << 23) | (((i16 as u32) & 0xFFFF) << 7) | rt
}
const fn ri10(op8: u32, i10: i32, ra: u32, rt: u32) -> u32 {
    (op8 << 24) | (((i10 as u32) & 0x3FF) << 14) | (ra << 7) | rt
}
const fn rr(op11: u32, rb: u32, ra: u32, rt: u32) -> u32 {
    (op11 << 21) | (rb << 14) | (ra << 7) | rt
}

/// `il $3,0; loop: ai $3,$3,1; ceqi $6,$3,100; or $7,$5,$6; brz $7,loop; bi $0`, split
/// at the loop head as `find_spu_functions` splits it.
const PROGRAM: [u32; 6] = [
    ri16(0x081, 0, 3),
    ri10(0x1C, 1, 3, 3),
    ri10(0x7C, 100, 3, 6),
    rr(0x041, 6, 5, 7),
    ri16(0x040, (0x04 - 0x10) >> 2, 7),
    rr(0x1A8, 0, 0, 0),
];
const BOUNDS: [(u32, u32); 2] = [(0x00, 0x04), (0x04, 0x18)];

fn lift(merge: bool) -> Lifter {
    let bytes: Vec<u8> = PROGRAM.iter().flat_map(|w| w.to_be_bytes()).collect();
    let insns = disassemble(&bytes, 0);
    let mut l = Lifter::new(false, "", false);
    l.func_starts = BOUNDS.iter().map(|&(s, _)| s).collect();
    let groups = if merge {
        merge_chunk_groups(&insns, &BOUNDS, 4096, [0])
    } else {
        std::collections::HashMap::new()
    };
    for (s, e) in BOUNDS {
        l.lift_function(&insns, s, groups.get(&s).copied().unwrap_or(e), &[], None);
    }
    l
}

fn body(l: &Lifter, addr: u32) -> String {
    l.functions
        .iter()
        .find(|f| f.start == addr)
        .map_or_else(String::new, |f| f.body.join("\n"))
}

const CHECK: &str = "if (ctx->int_enable && (ctx->event_status & ctx->event_mask)) { ctx->pc = 0x4; SPU_TRAMP_OF(ctx) = spu_func_00000004; return; }";

#[test]
fn merged_entry_checks_for_pending_interrupt() {
    let merged = body(&lift(true), 0);
    assert!(
        merged.contains(&format!("loc_00000004:\n    {CHECK}")),
        "{merged}"
    );
    assert!(merged.contains("goto loc_00000004;"));
}

#[test]
fn unmerged_output_has_no_entry_check() {
    let l = lift(false);
    for addr in [0, 4] {
        assert!(!body(&l, addr).contains("ctx->event_mask"));
    }
}

/// Single-instruction lifts (the interrupt-enable/disable branch family and `fnms` with
/// every destination aliasing), against what `spu_lifter.py` wrote for them.
#[test]
fn single_instructions_match_python() {
    let want = include_str!("testdata/single_insn.txt");
    let mut got = String::new();
    for block in want.split('@').filter(|b| !b.is_empty()) {
        let code = u32::from_str_radix(&block[..8], 16).unwrap_or_default();
        let ins = decode(code, 0x4000);
        assert_ne!(ins.mn, M::Word);
        let mut l = Lifter::new(false, "t_", false);
        let k = l.lift_function(std::slice::from_ref(&ins), 0x4000, 0x4004, &[], None);
        let _ = writeln!(got, "@{code:08X} {} {}", ins.mn.as_str(), ins.operands);
        for line in &l.functions[k].body {
            got.push_str(line);
            got.push('\n');
        }
    }
    assert_eq!(got, want);
}

#[test]
fn fnms_decodes_for_every_destination() {
    for dest in [12, 3, 5, 7] {
        let code = (13 << 28) | (dest << 21) | (5 << 14) | (3 << 7) | 7;
        assert_eq!(decode(code, 0x100).mn, M::Fnms);
    }
}

#[test]
fn symbol_prefix_gets_trailing_underscore() {
    let l = Lifter::new(false, "libsre", false);
    assert_eq!(l.prefix, "libsre_");
    assert!(l.stderr.contains("no trailing underscore"));
    assert_eq!(Lifter::new(false, "libsre_", false).prefix, "libsre_");
    let none = Lifter::new(false, "", false);
    assert_eq!(none.prefix, "");
    assert_eq!(none.stderr, "");
}

#[test]
fn reg_cache_flushes_around_calls() {
    let body = vec![
        "ctx->gpr[3] = spu_ai(ctx->gpr[3], 1);".to_string(),
        "spu_func_00000100(ctx);".to_string(),
        "ctx->pc = 0x0; return;".to_string(),
    ];
    let (out, prologue) = reg_cache(&body);
    assert_eq!(prologue, ["    u128 _r3 = ctx->gpr[3];"]);
    assert_eq!(
        out,
        [
            "_r3 = spu_ai(_r3, 1);",
            "{ ctx->gpr[3] = _r3; }",
            "spu_func_00000100(ctx);",
            "{ _r3 = ctx->gpr[3]; }",
            "ctx->pc = 0x0; { ctx->gpr[3] = _r3; return; }",
        ]
    );
}

#[test]
fn st_fuse_rewrites_read_shuffle_store() {
    let body: Vec<String> = [
        "    ctx->gpr[4] = spu_ls_read128(ctx, ctx->gpr[2]._u32[0] + 16);",
        "    ctx->gpr[5] = spu_shufb(ctx->gpr[6], ctx->gpr[4], ctx->gpr[7]);",
        "    spu_ls_write128(ctx, ctx->gpr[2]._u32[0] + 16, ctx->gpr[5]);",
    ]
    .map(String::from)
    .to_vec();
    let out = st_fuse(&body);
    assert_eq!(
        out[2],
        "    spu_ls_write128_shufb(ctx, ctx->gpr[2]._u32[0] + 16, ctx->gpr[6], ctx->gpr[7]);"
    );
}

/// `brz $7,past; halt: nop; br halt; past: ai $3,$3,1; bi $0`: a failed check of the guest's own.
/// Merged with its neighbours the halt was `goto` itself, and the host thread never came back.
#[test]
fn a_halt_stays_out_of_regions() {
    let program = [
        ri16(0x040, 3, 7),
        0x4020_0000,
        ri16(0x064, -1, 0),
        ri10(0x1C, 1, 3, 3),
        rr(0x1A8, 0, 0, 0),
    ];
    let bytes: Vec<u8> = program.iter().flat_map(|w| w.to_be_bytes()).collect();
    let insns = disassemble(&bytes, 0);
    let bounds = [(0x00, 0x04), (0x04, 0x0C), (0x0C, 0x10), (0x10, 0x14)];
    let mut l = Lifter::new(false, "", false);
    l.func_starts = bounds.iter().map(|&(s, _)| s).collect();
    let mut log = String::new();
    lift_regions(&mut l, &insns, &bounds, &[], &mut log);
    let halt = l
        .functions
        .iter()
        .find(|f| f.start == 0x04)
        .expect("the halt has a function");
    assert!(halt.body.join("\n").contains("spu_halt(ctx); return;"));
    let regions: Vec<_> = l.functions.iter().filter(|f| f.is_region).collect();
    assert_eq!(regions.len(), 1, "{log}");
    assert_eq!((regions[0].start, regions[0].end), (0x0C, 0x14));
    assert!(
        l.functions
            .iter()
            .all(|f| !f.body.join("\n").contains("goto loc_00000004;"))
    );
}

/// In code that moves, the address a call comes back to is worked out before the call: the called
/// code may be another module, which leaves its own place in the context. Other code has it as a
/// constant.
#[test]
fn a_call_from_code_that_moves_keeps_its_return_address() {
    // bisl $0,$5; bisld and bisle $0,$5 (interrupts off and on); brsl $0,+8; brasl $0,0x18; two
    // functions of one instruction for them.
    const CALLS: [(&str, u32); 5] = [
        ("bisl", rr(0x1A9, 0, 5, 0)),
        ("bisld", rr(0x1A9, 0, 5, 0) | 0x20 << 14),
        ("bisle", rr(0x1A9, 0, 5, 0) | 0x10 << 14),
        ("brsl", ri16(0x066, 2, 0)),
        ("brasl", ri16(0x062, 0x18 / 4, 0)),
    ];
    let ret = rr(0x1A8, 0, 0, 0);
    let program = CALLS.map(|c| c.1).into_iter().chain([ret, ret]);
    let bytes: Vec<u8> = program.flat_map(u32::to_be_bytes).collect();
    let insns = disassemble(&bytes, 0);
    for moves in [false, true] {
        let mut l = Lifter::new(false, "", moves);
        l.lift_function(&insns, 0, 0x14, &[], None);
        let body = body(&l, 0);
        let calls: Vec<&str> = body
            .lines()
            .filter(|line| line.contains("spu_drain_call("))
            .collect();
        assert_eq!(calls.len(), CALLS.len(), "{body}");
        for (line, (ret, (name, _))) in calls.iter().zip((4..).step_by(4).zip(CALLS)) {
            if moves {
                let at = format!(
                    "const uint32_t _ret = ((0x{ret:X}u + ctx->ls_delta + (uint32_t)ctx->reloc_delta) & 0x3FFFFu);"
                );
                let kept = line.find(&at).unwrap_or_else(|| panic!("{name}: {line}"));
                let call = line.find("ctx->host_depth++;").unwrap();
                assert!(kept < call, "{name}: {line}");
                assert!(
                    line.contains("spu_drain_call(ctx, _ret);"),
                    "{name}: {line}"
                );
            } else {
                assert!(
                    line.contains(&format!("spu_drain_call(ctx, 0x{ret:X});"))
                        && !line.contains("_ret"),
                    "{name}: {line}"
                );
            }
        }
    }
}

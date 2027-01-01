//! The lifter's checks, ported from ps3recomp's `tools/test_ppu_*.py` (the ones that read
//! the emitted text; the ones that compile and run the C are in `crates/compiler/tests`).

use super::jumptables::discover;
use super::translate::{In, Tr};
use super::*;
use crate::ppu::disasm::decode;

const BASE: u32 = 0x10000;

const fn w_ld(rt: u32, ra: u32, d: i32) -> u32 {
    (58 << 26) | (rt << 21) | (ra << 16) | (d.cast_unsigned() & 0xFFFC)
}
const fn w_std(rs: u32, ra: u32, d: i32) -> u32 {
    (62 << 26) | (rs << 21) | (ra << 16) | (d.cast_unsigned() & 0xFFFC)
}
const fn w_stdu(rs: u32, ra: u32, d: i32) -> u32 {
    w_std(rs, ra, d) | 1
}
const fn w_addi(rt: u32, ra: u32, s: i32) -> u32 {
    (14 << 26) | (rt << 21) | (ra << 16) | (s.cast_unsigned() & 0xFFFF)
}
const fn w_li(rt: u32, s: i32) -> u32 {
    w_addi(rt, 0, s)
}
const fn w_addic(rt: u32, ra: u32, s: i32) -> u32 {
    (12 << 26) | (rt << 21) | (ra << 16) | (s.cast_unsigned() & 0xFFFF)
}
const fn w_mr(ra: u32, rs: u32) -> u32 {
    (31 << 26) | (rs << 21) | (ra << 16) | (rs << 11) | (444 << 1)
}
const fn w_blr() -> u32 {
    (19 << 26) | (20 << 21) | (16 << 1)
}
const fn w_bctr() -> u32 {
    (19 << 26) | (20 << 21) | (528 << 1)
}
const fn w_cmpwi(bf: u32, ra: u32, si: i32) -> u32 {
    (11 << 26) | (bf << 23) | (ra << 16) | (si.cast_unsigned() & 0xFFFF)
}
const fn w_cmplwi(bf: u32, ra: u32, ui: u32) -> u32 {
    (10 << 26) | (bf << 23) | (ra << 16) | (ui & 0xFFFF)
}
const fn w_bc(bo: u32, bi: u32, rel: i32) -> u32 {
    (16 << 26) | (bo << 21) | (bi << 16) | (rel.cast_unsigned() & 0xFFFC)
}
const fn w_b(rel: i32) -> u32 {
    (18 << 26) | (rel.cast_unsigned() & 0x03FF_FFFC)
}
const fn w_lwz(rt: u32, ra: u32, d: i32) -> u32 {
    (32 << 26) | (rt << 21) | (ra << 16) | (d.cast_unsigned() & 0xFFFF)
}
const fn w_lwzx(rt: u32, ra: u32, rb: u32) -> u32 {
    (31 << 26) | (rt << 21) | (ra << 16) | (rb << 11) | (23 << 1)
}
const fn w_lwax(rt: u32, ra: u32, rb: u32) -> u32 {
    (31 << 26) | (rt << 21) | (ra << 16) | (rb << 11) | (341 << 1)
}
const fn w_add(rt: u32, ra: u32, rb: u32) -> u32 {
    (31 << 26) | (rt << 21) | (ra << 16) | (rb << 11) | (266 << 1)
}
const fn w_slwi(ra: u32, rs: u32, n: u32) -> u32 {
    (21 << 26) | (rs << 21) | (ra << 16) | (n << 11) | ((31 - n) << 1)
}
const fn spr(n: u32) -> u32 {
    ((n & 0x1F) << 5) | ((n >> 5) & 0x1F)
}
const fn w_mtctr(rs: u32) -> u32 {
    (31 << 26) | (rs << 21) | (spr(9) << 11) | (467 << 1)
}
const fn w_mflr(rt: u32) -> u32 {
    (31 << 26) | (rt << 21) | (spr(8) << 11) | (339 << 1)
}
const fn w_mtlr(rs: u32) -> u32 {
    (31 << 26) | (rs << 21) | (spr(8) << 11) | (467 << 1)
}
const fn w_stvx(vs: u32, ra: u32, rb: u32) -> u32 {
    (31 << 26) | (vs << 21) | (ra << 16) | (rb << 11) | (231 << 1)
}

fn decode_all(at: u32, words: &[u32]) -> Vec<Insn> {
    (0u32..)
        .zip(words)
        .map(|(i, &w)| decode(w, at + 4 * i))
        .collect()
}

fn lift_at(s: &Settings, at: u32, words: &[u32]) -> Lifted {
    let insns = decode_all(at, words);
    #[allow(clippy::cast_possible_truncation, reason = "a short test function")]
    let end = at + 4 * words.len() as u32;
    lift_function(s, &insns, at, end).expect("lift")
}

fn body(words: &[u32]) -> String {
    lift_at(&Settings::default(), BASE, words).lines.join("\n")
}

fn emit(mn: &str, ops: &str) -> String {
    let s = Settings::default();
    let mut tr = Tr {
        s: &s,
        start: 0x1000,
        end: 0x2000,
        calls: Vec::new(),
        call_targets: Vec::new(),
        branch_targets: Vec::new(),
    };
    tr.op(&In::new(0x1000, 0, mn, ops))
}

/// `test_ppu_cs_restore`: a second reload of a register from another slot stays a load.
#[test]
fn second_slot_reload_stays_a_real_load() {
    let b = body(&[
        w_ld(23, 1, 0x918),
        w_addi(23, 23, 1),
        w_ld(23, 1, 0x888),
        w_blr(),
    ]);
    assert!(
        b.contains("uint64_t _cs_23 = vm_read64(ctx->gpr[1] + 0x888);"),
        "{b}"
    );
    assert!(
        b.contains("ctx->gpr[23] = vm_read64(ctx->gpr[1] + 0x918);"),
        "{b}"
    );
}

/// `test_ppu_cs_carry_forms`: a carry-form definition counts as the register's first write.
#[test]
fn carry_form_definition_is_seen() {
    let lift = |def| {
        body(&[
            def,
            w_std(22, 1, 0xA8),
            w_mr(3, 4),
            w_ld(22, 1, 0xA8),
            w_blr(),
        ])
    };
    let b = lift(w_addic(22, 27, 1));
    assert!(b.contains("ctx->gpr[22] = _r;"), "{b}");
    assert!(!b.contains("_cs_22"), "{b}");
    assert!(
        b.contains("ctx->gpr[22] = vm_read64(ctx->gpr[1] + 0xA8);"),
        "{b}"
    );
    let b = lift(w_addi(22, 27, 1));
    assert!(!b.contains("_cs_22"), "{b}");
    assert!(
        b.contains("ctx->gpr[22] = vm_read64(ctx->gpr[1] + 0xA8);"),
        "{b}"
    );
}

/// `test_ppu_cs_epilogue_restore`: a frame local read back is a load; epilogue restores snap.
#[test]
fn local_reload_after_indexed_store_is_not_snapshotted() {
    let b = lift_at(
        &Settings::default(),
        0x4F_5000,
        &[
            w_li(28, 0xD0),
            w_stvx(1, 1, 28),
            w_ld(27, 1, 0xD0),
            w_ld(25, 1, 0xD8),
            w_std(27, 1, 0x90),
            w_std(25, 1, 0x98),
            w_ld(26, 1, 0x190),
            w_ld(31, 1, 0x1B8),
            w_addi(1, 1, 0x1C0),
            w_blr(),
        ],
    )
    .lines
    .join("\n");
    let up = b.to_uppercase();
    assert!(!b.contains("_cs_27") && !b.contains("_cs_25"), "{b}");
    assert!(
        up.contains("CTX->GPR[27] = VM_READ64(CTX->GPR[1] + 0XD0);"),
        "{b}"
    );
    assert!(
        up.contains("CTX->GPR[25] = VM_READ64(CTX->GPR[1] + 0XD8);"),
        "{b}"
    );
    assert!(b.contains("ctx->gpr[26] = _cs_26;"), "{b}");
    assert!(b.contains("ctx->gpr[31] = _cs_31;"), "{b}");

    let b = body(&[
        w_ld(29, 1, 0x78),
        w_ld(30, 1, 0x80),
        w_ld(31, 1, 0x88),
        w_addi(1, 1, 0x90),
        w_blr(),
    ]);
    for r in [29, 30, 31] {
        assert!(b.contains(&format!("ctx->gpr[{r}] = _cs_{r};")), "{b}");
        assert!(
            b.contains(&format!("uint64_t _cs_{r} = vm_read64(ctx->gpr[1] + ")),
            "{b}"
        );
    }

    let b = body(&[
        w_ld(31, 1, 0xB0),
        w_mtlr(31),
        w_ld(31, 1, 0x98),
        w_addi(1, 1, 0xA0),
        w_blr(),
    ])
    .to_uppercase();
    assert!(
        b.contains("CTX->GPR[31] = VM_READ64(CTX->GPR[1] + 0XB0);"),
        "{b}"
    );
}

#[test]
fn is_epilogue_restore_helper() {
    let v = |l: &[&str]| l.iter().map(|s| (*s).to_string()).collect::<Vec<_>>();
    let load = "    ctx->gpr[27] = vm_read64(ctx->gpr[1] + 0xD0);";
    assert!(is_epilogue_restore(
        &v(&[
            load,
            "    ctx->gpr[28] = vm_read64(ctx->gpr[1] + 0xD8);",
            "    ctx->gpr[1] = ctx->gpr[1] + (int64_t)(0x1C0);",
            "    { g_trampoline_fn = (void(*)(void*))func_00012345; return; }",
        ]),
        0,
        27,
        "0xD0"
    ));
    assert!(is_epilogue_restore(
        &v(&[load, "    return;"]),
        0,
        27,
        "0xD0"
    ));
    for after in [
        &[
            "    ctx->lr = 0x1234; func_00001000(ctx); DRAIN_TRAMPOLINE(ctx);",
            "    return;",
        ][..],
        &["loc_00001000:", "    return;"],
        &["    goto loc_00001000;"],
        &[
            "    vm_write64(ctx->gpr[1] + 0x90, ctx->gpr[27]);",
            "    return;",
        ],
    ] {
        let mut l = v(&["x"]);
        l.extend(v(after));
        assert!(!is_epilogue_restore(&l, 0, 27, "0xD0"), "{after:?}");
    }
}

/// `test_ppu_branches`: blr returns; blrl and bnelrl call through LR and continue.
#[test]
fn branch_dispatch_shapes() {
    assert_eq!(emit("blr", ""), "return;");
    let blrl = emit("blrl", "");
    assert!(
        blrl.contains("ps3_indirect_call") && blrl.contains("ctx->lr") && !blrl.contains("return;")
    );
    let bnelrl = emit("bnelrl", "cr7");
    assert!(bnelrl.contains("ps3_indirect_call"), "{bnelrl}");
    assert!(
        bnelrl.find("ctx->lr = ").unwrap() < bnelrl.find("if (").unwrap(),
        "{bnelrl}"
    );
    assert_eq!(
        emit("bctrl", ""),
        "ctx->lr = 0x00001004; ps3_indirect_call(ctx); DRAIN_TRAMPOLINE(ctx);"
    );
    let bdnz = emit("bdnz", "0x1000");
    assert!(bdnz.starts_with("if ("), "{bdnz}");
    assert!(!last_line_is_terminator(&[format!("    {bdnz}")]));
}

/// `test_ppu_fallthrough`: a function ending in a conditional branch or `sc` falls through.
#[test]
fn fallthrough_after_conditional_or_syscall() {
    let t = |l: &str| last_line_is_terminator(&[l.to_string()]);
    assert!(!t(
        "        if ((!((ctx->cr >> 0) & 2))) goto loc_00010000;"
    ));
    assert!(!t(
        "        if (((ctx->ctr = (uint32_t)(ctx->ctr - 1)) != 0)) goto loc_00010000;"
    ));
    assert!(!t(
        "        if (((ctx->cr >> 0) & 2)) { g_trampoline_fn = (void(*)(void*))func_00010100; return; }"
    ));
    assert!(t("        goto loc_00010000;"));
    assert!(t("        return;"));
    assert!(!t("        lv2_syscall(ctx);"));
    let s = Settings::default();
    assert_eq!(
        lift_at(&s, BASE, &[w_cmpwi(0, 3, 0), w_bc(4, 2, -4)]).fallthrough_to,
        BASE + 8
    );
    assert_eq!(
        lift_at(&s, BASE, &[w_li(11, 141), 0x4400_0002]).fallthrough_to,
        BASE + 8
    );
    assert_eq!(
        lift_at(&s, BASE, &[w_cmpwi(0, 3, 0), w_blr()]).fallthrough_to,
        0
    );
}

/// `test_lifter_dedupe`: an import stub stays callable past `--code-end`.
#[test]
fn outside_code_exempts_import_stubs() {
    let mut s = Settings {
        code_lo: 0x10000,
        code_hi: Some(0x1D718),
        ..Settings::default()
    };
    s.hle_stub_nids.insert(0x1DA98, 0xEBE5_F72F);
    assert!(!s.outside_code(0x1DA98));
    assert!(s.outside_code(0x1E000));
    assert!(!s.outside_code(0x12000));
    s.code_hi = None;
    assert!(!s.outside_code(0x1E000));
}

#[test]
fn import_stub_lifts_to_an_hle_call() {
    let mut s = Settings::default();
    s.hle_stub_nids.insert(BASE, 0x1234_5678);
    let l = lift_at(&s, BASE, &[w_blr()]);
    assert_eq!(
        l.lines,
        ["    ps3_hle_call(0x12345678u, ctx); return;  /* import stub */"]
    );
}

#[test]
fn straight_line_needs_the_threshold_and_a_final_blr() {
    let words = [w_li(3, 1), w_li(4, 2), w_li(5, 3), w_blr()];
    let mut s = Settings {
        straight_min: 4,
        ..Settings::default()
    };
    assert!(lift_at(&s, BASE, &words).straight);
    s.straight_min = 5;
    assert!(!lift_at(&s, BASE, &words).straight);
    s.straight_min = 4;
    s.prefix = "libsre_".into();
    assert!(!lift_at(&s, BASE, &words).straight);
}

// test_ppu_jumptables: which `lwzx` operand is the table base.
const TEXT_LO: i128 = 0x10000;
const TEXT_HI: i128 = 0x20000;
const TOC: i128 = 0x10_0000;

fn tables(
    words: &[u32],
    mem: &[(i128, u32)],
    toc: &[i128],
    starts: &[i128],
    hi: i128,
) -> Option<Vec<u32>> {
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "test addresses"
    )]
    let insns = decode_all(TEXT_LO as u32, words);
    let map: HashMap<i128, u32> = mem.iter().copied().collect();
    let read = |a: i128| map.get(&(a & 0xFFFF_FFFF)).copied();
    let last = insns.last()?.addr;
    discover(&insns, &read, toc, TEXT_LO, hi, starts)
        .into_iter()
        .find(|(d, _)| *d == last)
        .map(|(_, t)| t)
}

fn jt(words: &[u32], mem: &[(i128, u32)]) -> Option<Vec<u32>> {
    tables(words, mem, &[TOC], &[], TEXT_HI)
}

#[test]
fn absolute_table_base_is_the_second_operand() {
    let t = 0x20_0400;
    let mem = [
        (TOC + 8, 0),
        (TOC + 16, t),
        (i128::from(t), 0x13000),
        (i128::from(t) + 4, 0x13004),
        (i128::from(t) + 8, 0x13008),
        (i128::from(t) + 12, 0),
    ];
    let words = [
        w_cmplwi(0, 9, 2),
        w_lwz(9, 2, 8),
        w_lwz(11, 2, 16),
        w_lwzx(0, 9, 11),
        w_mtctr(0),
        w_bctr(),
    ];
    assert_eq!(jt(&words, &mem), Some(vec![0x13000, 0x13004, 0x13008]));
}

#[test]
fn offset_table_gcc_idiom() {
    let t: i128 = 0x11000;
    let mem = [
        (TOC + 16, 0x11000),
        (t, 0x100),
        (t + 4, 0x200),
        (t + 8, 0x300),
        (t + 12, 0xFFFF_FFFF),
    ];
    let words = [
        w_cmplwi(0, 3, 2),
        w_lwz(11, 2, 16),
        w_slwi(9, 3, 2),
        w_lwzx(0, 9, 11),
        w_add(0, 0, 11),
        w_mtctr(0),
        w_bctr(),
    ];
    assert_eq!(jt(&words, &mem), Some(vec![0x11100, 0x11200, 0x11300]));
    let words = [
        w_cmplwi(0, 3, 2),
        w_lwz(11, 2, 16),
        w_slwi(9, 3, 2),
        w_lwax(0, 9, 11),
        w_add(0, 0, 11),
        w_mtctr(0),
        w_bctr(),
    ];
    let mem = [
        (TOC + 16, 0x11000),
        (t, 0x100),
        (t + 4, 0xFFFF_FE00),
        (t + 8, 0x300),
        (t + 12, 0xFFFF_FFFF),
    ];
    assert_eq!(jt(&words, &mem), Some(vec![0x10E00, 0x11100, 0x11300]));
}

#[test]
fn offset_table_with_both_operands_toc_loaded() {
    let (t, o): (i128, i128) = (0x11000, 0x20_0700);
    let mem = [
        (TOC + 8, 0x20_0700),
        (o, 0x16000),
        (o + 4, 0),
        (TOC + 16, 0x11000),
        (t, 0x100),
        (t + 4, 0x200),
        (t + 8, 0xFFFF_FFFF),
    ];
    let words = [
        w_cmplwi(0, 9, 2),
        w_lwz(9, 2, 8),
        w_lwz(11, 2, 16),
        w_lwzx(0, 9, 11),
        w_add(0, 0, 11),
        w_mtctr(0),
        w_bctr(),
    ];
    assert_eq!(jt(&words, &mem), Some(vec![0x11100, 0x11200]));
}

#[test]
fn tie_between_operands_keeps_the_first() {
    let (a, b): (i128, i128) = (0x20_0500, 0x20_0600);
    let mem = [
        (TOC + 8, 0x20_0500),
        (a, 0x14000),
        (a + 4, 0x14004),
        (a + 8, 0),
        (TOC + 16, 0x20_0600),
        (b, 0x15000),
        (b + 4, 0x15004),
        (b + 8, 0),
    ];
    let words = [
        w_cmplwi(0, 9, 2),
        w_lwz(9, 2, 8),
        w_lwz(11, 2, 16),
        w_lwzx(0, 9, 11),
        w_mtctr(0),
        w_bctr(),
    ];
    assert_eq!(jt(&words, &mem), Some(vec![0x14000, 0x14004]));
}

#[test]
fn two_level_base_past_an_early_exit() {
    let (mid, t): (i128, i128) = (0x20_0800, 0x11000);
    let mem = [
        (TOC + 8, 0x20_0800),
        (mid - 16, 0x11000),
        (t, 0x100),
        (t + 4, 0x200),
        (t + 8, 0xFFFF_FFFF),
    ];
    let words = |exit| {
        [
            w_lwz(30, 2, 8),
            w_cmplwi(0, 3, 2),
            w_bc(4, 1, 12),
            w_ld(30, 1, 0),
            exit,
            w_lwz(11, 30, -16),
            w_slwi(9, 3, 2),
            w_lwzx(0, 9, 11),
            w_add(0, 0, 11),
            w_mtctr(0),
            w_bctr(),
        ]
    };
    let want = Some(vec![0x11100, 0x11200]);
    assert_eq!(
        tables(&words(w_blr()), &mem, &[TOC], &[TEXT_LO], TEXT_HI),
        want
    );
    assert_eq!(
        tables(&words(w_b(-0x110)), &mem, &[TOC], &[TEXT_LO], TEXT_HI),
        want
    );
    assert_eq!(
        tables(
            &words(w_b(0x100 - 16)),
            &mem,
            &[TOC],
            &[TEXT_LO, TEXT_LO + 0x100],
            TEXT_HI
        ),
        want
    );
    assert_eq!(
        tables(&words(w_b(-0x110)), &mem, &[TOC], &[], TEXT_HI),
        want
    );
}

#[test]
fn multi_toc_prefers_targets_near_the_dispatcher() {
    let (wrong, right, near, far): (i128, i128, i128, i128) =
        (0x20_0000, 0x30_0000, 0x11000, 0x80_0000);
    let mem = [
        (wrong + 16, 0x80_0000),
        (far, 0x10),
        (far + 4, 0x20),
        (far + 8, 0x30),
        (far + 12, 0xFFFF_FFFF),
        (right + 16, 0x11000),
        (near, 0x100),
        (near + 4, 0x200),
        (near + 8, 0xFFFF_FFFF),
    ];
    let words = [
        w_cmplwi(0, 3, 2),
        w_lwz(11, 2, 16),
        w_slwi(9, 3, 2),
        w_lwzx(0, 9, 11),
        w_add(0, 0, 11),
        w_mtctr(0),
        w_bctr(),
    ];
    assert_eq!(
        tables(&words, &mem, &[wrong, right], &[], 0x0100_0000),
        Some(vec![0x11100, 0x11200])
    );
}

const fn w_addis(rt: u32, ra: u32, s: i32) -> u32 {
    (15 << 26) | (rt << 21) | (ra << 16) | (s.cast_unsigned() & 0xFFFF)
}
const fn w_ori(ra: u32, rs: u32, ui: u32) -> u32 {
    (24 << 26) | (rs << 21) | (ra << 16) | (ui & 0xFFFF)
}

/// The jump-table vectors' words decode as they assume (`slwi` is `rlwinm`).
#[test]
fn jump_table_encodings() {
    let got: Vec<String> = decode_all(
        BASE,
        &[
            w_cmplwi(0, 9, 3),
            w_lwz(11, 2, 16),
            w_lwzx(0, 9, 11),
            w_add(0, 0, 11),
            w_slwi(9, 3, 2),
            w_mtctr(0),
            w_bctr(),
            w_lwax(0, 9, 11),
            w_ori(20, 20, 1),
            w_addis(8, 8, 1),
        ],
    )
    .iter()
    .map(|i| i.mnem.to_string())
    .collect();
    assert_eq!(
        got,
        [
            "cmplwi", "lwz", "lwzx", "add", "rlwinm", "mtctr", "bctr", "lwax", "ori", "addis"
        ]
    );
}

/// The base is loaded before a split point the previous instruction falls into (GH3
/// 0x0076571C); a store of the base register reads it and must not end the scan.
#[test]
fn base_before_a_fallthrough_split() {
    let (mid, t): (i128, i128) = (0x20_0900, 0x11000);
    let mem = [
        (TOC + 8, 0x20_0900),
        (mid - 16, 0x11000),
        (t, 0x100),
        (t + 4, 0x200),
        (t + 8, 0xFFFF_FFFF),
    ];
    let words = [
        w_lwz(30, 2, 8),
        w_std(30, 1, 0x450),
        w_slwi(9, 3, 2),
        w_lwz(11, 30, -16),
        w_lwzx(0, 9, 11),
        w_add(0, 0, 11),
        w_mtctr(0),
        w_bctr(),
    ];
    assert_eq!(
        tables(&words, &mem, &[TOC], &[TEXT_LO, TEXT_LO + 12], TEXT_HI),
        Some(vec![0x11100, 0x11200])
    );
}

/// The bounds compare sits 33 instructions before the bctr (Toro Lets Party
/// func_000A2EC8): all 300 entries are read, not the 256 fallback.
#[test]
fn bound_compare_beyond_the_window() {
    let (n, t) = (300u32, 0x11000u32);
    let first = t + 4 * n;
    let mut mem = vec![(TOC + 16, t)];
    mem.extend((0..n).map(|k| (i128::from(t + 4 * k), first + 4 * k - t)));
    let mut words = vec![w_cmplwi(0, 3, n - 1), w_lwz(11, 2, 16)];
    words.extend((0..31).map(|k| w_ori(20, 20, k)));
    words.extend([
        w_slwi(9, 3, 2),
        w_lwzx(0, 9, 11),
        w_add(0, 0, 11),
        w_mtctr(0),
        w_bctr(),
    ]);
    assert_eq!(
        jt(&words, &mem),
        Some((0..n).map(|k| first + 4 * k).collect())
    );
}

/// The SDK memset's jump into its unrolled tail: no table, a constant base; every word
/// through the blr is a landing site. A base loaded from memory is not the idiom.
#[test]
fn constant_base_computed_jump() {
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "test address"
    )]
    let base = (TEXT_LO + 0x14) as u32;
    let mut mem: Vec<(i128, u32)> = (0..3)
        .map(|k| (i128::from(base + 4 * k), w_stdu(4, 3, 8)))
        .collect();
    mem.push((i128::from(base + 12), w_blr()));
    let words = [
        w_li(8, 0x14),
        w_addis(8, 8, 1),
        w_add(8, 8, 7),
        w_mtctr(8),
        w_bctr(),
    ];
    assert_eq!(
        jt(&words, &mem),
        Some(vec![base, base + 4, base + 8, base + 12])
    );
    let mem = [(i128::from(base), w_blr()), (TOC + 8, base)];
    let words = [w_lwz(8, 2, 8), w_add(8, 8, 7), w_mtctr(8), w_bctr()];
    assert_eq!(jt(&words, &mem), None);
}

/// The base is TOC-loaded, spilled, reloaded at the dispatch, and its register reused for
/// the case address. A reload of a slot nothing stored is not a base.
#[test]
fn spilled_base_reused_as_the_target() {
    let t: i128 = 0x11000;
    let mem = [
        (TOC + 16, 0x11000),
        (t, 0x100),
        (t + 4, 0x200),
        (t + 8, 0x300),
        (t + 12, 0xFFFF_FFFF),
    ];
    let mut words = [
        w_lwz(10, 2, 16),
        w_std(10, 1, 0x2D0),
        w_li(5, 0),
        w_cmplwi(0, 0, 2),
        w_ld(11, 1, 0x2D0),
        w_slwi(9, 0, 2),
        w_lwzx(0, 9, 11),
        w_add(11, 0, 11),
        w_mtctr(11),
        w_bctr(),
    ];
    assert_eq!(jt(&words, &mem), Some(vec![0x11100, 0x11200, 0x11300]));
    words[1] = w_std(10, 1, 0x2D8);
    assert_eq!(jt(&words, &mem), None);
}

/// A scratch directory under the system temp dir, removed when dropped.
struct Tmp(PathBuf);

impl Tmp {
    fn new(tag: &str) -> Self {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let p = std::env::temp_dir().join(format!(
            "ppu-lift-test-{tag}-{}-{nanos}",
            std::process::id()
        ));
        fs::create_dir_all(&p).expect("temp dir");
        Self(p)
    }

    fn file(&self, name: &str, data: &[u8]) -> String {
        let p = self.0.join(name);
        fs::write(&p, data).expect("write");
        p.to_string_lossy().into_owned()
    }

    fn sources(&self, dir: &str) -> String {
        let mut names: Vec<PathBuf> = fs::read_dir(self.0.join(dir))
            .expect("output")
            .filter_map(Result::ok)
            .map(|e| e.path())
            .filter(|p| p.extension().is_some_and(|x| x == "c" || x == "cpp"))
            .collect();
        names.sort();
        names
            .iter()
            .map(|p| fs::read_to_string(p).expect("read"))
            .collect()
    }
}

impl Drop for Tmp {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn raw_args(t: &Tmp, code: &[u8], funcs: &str, out: &str) -> Args {
    Args {
        input: t.file("code.bin", code),
        raw: true,
        base: 0x10000,
        functions: Some(t.file("functions.json", funcs.as_bytes())),
        jobs: 1,
        output: t.0.join(out).to_string_lossy().into_owned(),
        ..Args::default()
    }
}

/// `test_lifter_header_name`: a custom header name reaches split and single-file sources.
#[test]
fn custom_header_name_in_both_layouts() {
    let t = Tmp::new("hdr");
    for (single, out) in [(false, "split"), (true, "single")] {
        let mut a = raw_args(
            &t,
            &[0x4E, 0x80, 0x00, 0x20],
            r#"[{"start": "0x10000", "end": "0x10004"}]"#,
            out,
        );
        a.header_name = "module.h".into();
        a.source_name = "module.c".into();
        a.symbol_prefix = "module_".into();
        a.single_file = single;
        run(&a).expect("lift");
        assert!(t.0.join(out).join("module.h").is_file());
        let src = t.sources(out);
        assert!(
            src.contains("#include \"module.h\"") && !src.contains("#include \"ppu_recomp.h\"")
        );
    }
}

/// `test_ppu_lifter_insn_patches`: both forms behind the guard; a mismatch stops the lift.
#[test]
fn insn_patches_lift_both_forms() {
    let t = Tmp::new("patch");
    let code = [0x2F83_0002u32, 0x419D_0008, 0x3860_0002, 0x4E80_0020]
        .iter()
        .flat_map(|w| w.to_be_bytes())
        .collect::<Vec<u8>>();
    let funcs = r#"[{"start": "0x10000", "end": "0x10010"}]"#;
    let good = r#"{"patches": [
        {"addr": "0x10004", "orig": "0x419D0008", "new": "0x60000000", "guard": "g_a"},
        {"addr": "0x10008", "orig": "0x38600002", "new": "0x38600001", "guard": "g_b"}]}"#;
    let mut a = raw_args(&t, &code, funcs, "out");
    a.insn_patches = Some(t.file("patches.json", good.as_bytes()));
    run(&a).expect("lift");
    let text = t.sources("out");
    assert!(
        text.contains("extern \"C\" int g_a;") && text.contains("extern \"C\" int g_b;"),
        "{text}"
    );
    assert!(
        text.contains("if (g_a) { /* nop */; } else { if ("),
        "{text}"
    );
    assert!(
        text.contains("goto loc_0001000C; }  /* insn patch 0x00010004: 419D0008 -> 60000000 */"),
        "{text}"
    );
    assert!(text.contains(
        "if (g_b) { ctx->gpr[3] = (int64_t)(int32_t)(1); } else { ctx->gpr[3] = (int64_t)(int32_t)(2); }"
    ));
    assert!(text.contains("loc_0001000C:"));

    let bad = r#"{"patches": [{"addr": "0x10004", "orig": "0x419D0010", "new": "0x60000000", "guard": "g_a"}]}"#;
    for jobs in [1, 2] {
        let mut a = raw_args(&t, &code, funcs, "bad");
        a.jobs = jobs;
        a.insn_patches = Some(t.file("bad.json", bad.as_bytes()));
        let e = run(&a).expect_err("mismatch");
        assert!(e.contains("the patch expects 0x419D0010"), "{e}");
    }
    let nowhere = r#"{"patches": [{"addr": "0x20000", "orig": "0x419D0008", "new": "0x60000000", "guard": "g_a"}]}"#;
    let mut a = raw_args(&t, &code, funcs, "nowhere");
    a.insn_patches = Some(t.file("nowhere.json", nowhere.as_bytes()));
    assert!(run(&a).expect_err("unlanded").contains("0x00020000"));
}

/// `test_ppu_jumptable_extent`: a switch whose cases lie past the declared end (after an
/// early `blr`) is extended over them, with a table base spilled to the stack.
#[test]
#[allow(
    clippy::too_many_lines,
    reason = "builds the whole ELF the Python test built"
)]
fn switch_function_spans_its_cases() {
    const DATA: u32 = 0x10000;
    const TEXT: u32 = 0x20000;
    const STOC: u32 = DATA + 0x8000;
    const TABLE: u32 = DATA + 0x100;
    let mut w: Vec<u32> = Vec::new();
    let mut at: HashMap<&str, u32> = HashMap::new();
    #[allow(clippy::cast_possible_truncation, reason = "a short test image")]
    let here = |w: &Vec<u32>| TEXT + 4 * w.len() as u32;
    at.insert("func", here(&w));
    w.extend([
        w_mflr(0),
        w_stdu(1, 1, -0x300),
        w_std(0, 1, 0x310),
        w_lwz(10, 2, 16),
        w_std(10, 1, 0x2D0),
        w_li(0, 1),
        w_cmplwi(0, 0, 2),
    ]);
    let bgt = w.len();
    w.push(0);
    w.extend([
        w_ld(11, 1, 0x2D0),
        w_slwi(9, 0, 2),
        w_lwzx(0, 9, 11),
        w_add(11, 0, 11),
        w_mtctr(11),
        w_bctr(),
    ]);
    at.insert("early", here(&w));
    w.extend([w_li(3, -1), w_addi(1, 1, 0x300), w_blr()]);
    at.insert("first_end", here(&w));
    let mut branches = Vec::new();
    for n in 0..3 {
        at.insert(["case0", "case1", "case2"][n], here(&w));
        #[allow(
            clippy::cast_possible_wrap,
            clippy::cast_possible_truncation,
            reason = "small"
        )]
        w.push(w_li(3, 10 + n as i32));
        branches.push(w.len());
        w.push(0);
    }
    at.insert("done", here(&w));
    w.extend([w_ld(0, 1, 0x310), w_mtlr(0), w_addi(1, 1, 0x300), w_blr()]);
    at.insert("next", here(&w));
    w.extend([w_mflr(0), w_stdu(1, 1, -0x80), w_addi(1, 1, 0x80), w_blr()]);
    at.insert("end", here(&w));
    #[allow(
        clippy::cast_possible_wrap,
        clippy::cast_possible_truncation,
        reason = "small"
    )]
    let rel = |to: u32, k: usize| (i64::from(to) - i64::from(TEXT + 4 * k as u32)) as i32;
    w[bgt] = w_bc(12, 1, rel(at["early"], bgt));
    for k in branches {
        w[k] = w_b(rel(at["done"], k));
    }
    let text: Vec<u8> = w.iter().flat_map(|x| x.to_be_bytes()).collect();
    let mut data = vec![0u8; 0x8000 + 0x100];
    data[0..4].copy_from_slice(&at["func"].to_be_bytes());
    data[4..8].copy_from_slice(&STOC.to_be_bytes());
    let slot = (STOC + 16 - DATA) as usize;
    data[slot..slot + 4].copy_from_slice(&TABLE.to_be_bytes());
    for (n, c) in ["case0", "case1", "case2"].iter().enumerate() {
        let o = (TABLE - DATA) as usize + 4 * n;
        data[o..o + 4].copy_from_slice(&at[c].wrapping_sub(TABLE).to_be_bytes());
    }
    // A big-endian ELF64 with an RX text and an RW data PT_LOAD; entry = the OPD at DATA.
    let off_text = 0x1000usize;
    let off_data = off_text + ((text.len() + 0xFFF) & !0xFFF);
    let mut img = vec![0u8; off_data + data.len()];
    img[..8].copy_from_slice(b"\x7fELF\x02\x02\x01\x00");
    let mut put = |o: usize, b: &[u8]| img[o..o + b.len()].copy_from_slice(b);
    put(16, &2u16.to_be_bytes());
    put(18, &21u16.to_be_bytes());
    put(20, &1u32.to_be_bytes());
    put(24, &u64::from(DATA).to_be_bytes());
    put(32, &64u64.to_be_bytes());
    put(52, &64u16.to_be_bytes());
    put(54, &56u16.to_be_bytes());
    put(56, &2u16.to_be_bytes());
    put(58, &64u16.to_be_bytes());
    for (k, (flags, off, va, len)) in [
        (5u32, off_text, TEXT, text.len()),
        (6, off_data, DATA, data.len()),
    ]
    .into_iter()
    .enumerate()
    {
        let p = 64 + 56 * k;
        put(p, &1u32.to_be_bytes());
        put(p + 4, &flags.to_be_bytes());
        put(p + 8, &(off as u64).to_be_bytes());
        put(p + 16, &u64::from(va).to_be_bytes());
        put(p + 24, &u64::from(va).to_be_bytes());
        put(p + 32, &(len as u64).to_be_bytes());
        put(p + 40, &(len as u64).to_be_bytes());
        put(p + 48, &0x10000u64.to_be_bytes());
    }
    put(off_text, &text);
    put(off_data, &data);
    let t = Tmp::new("extent");
    let funcs = format!(
        r#"[{{"start": "{:#x}", "end": "{:#x}"}}, {{"start": "{:#x}", "end": "{:#x}"}}]"#,
        at["func"], at["first_end"], at["next"], at["end"]
    );
    let a = Args {
        input: t.file("switch.elf", &img),
        functions: Some(t.file("functions.json", funcs.as_bytes())),
        output: t.0.join("lifted").to_string_lossy().into_owned(),
        jobs: 1,
        ..Args::default()
    };
    run(&a).expect("lift");
    let src = t.sources("lifted");
    let body_of = |addr: u32| {
        let head = format!("void func_{addr:08X}(ppu_context* PPU_NOALIAS ctx) {{\n");
        let from = src.find(&head)? + head.len();
        let to = src[from..].find("\n}\n")? + from;
        Some(src[from..to].to_string())
    };
    let f = body_of(at["func"]).expect("switch function");
    for c in ["case0", "case1", "case2"] {
        let a = at[c];
        assert!(
            f.contains(&format!("case 0x{a:08X}u: goto loc_{a:08X};")),
            "{f}"
        );
        assert!(f.contains(&format!("loc_{a:08X}:")), "{f}");
    }
    assert!(f.contains(&format!("loc_{:08X}:", at["done"])), "{f}");
    assert!(
        !f.replace("default: ps3_indirect_call(ctx); return; }", "")
            .contains("ps3_indirect_call"),
        "{f}"
    );
    assert!(body_of(at["next"]).is_some());
}

/// Tools of Destruction's third TOC base is past the end of its segment. It was dropped, and 130
/// switch statements had no jump table.
#[test]
fn a_toc_base_can_be_past_its_segment() {
    let (lo, hi) = (0x1_0000, 0x2_0000);
    let data = |toc: u32, n: u32| -> Vec<u8> {
        let one = |k: u32| [0x1_0000 + 4 * k, toc].map(u32::to_be_bytes).concat();
        (0..n).flat_map(one).collect()
    };
    let at = 0x20_0000;
    let tocs = |d: &[u8]| descriptor_tocs(&[(at, at + d.len() as i128, d)], lo, hi);
    let end = 0x20_0000 + 64 * 8;
    assert_eq!(tocs(&data(end + 0x7FFC, 64)), [i128::from(end) + 0x7FFC]);
    assert!(tocs(&data(end + 0x8000, 64)).is_empty(), "no table there");
    assert!(tocs(&data(0x20_0000, 63)).is_empty(), "too few");
}

/// A base of r0 is the number zero in every load and store with a displacement, not the register.
#[test]
fn a_base_of_r0_is_zero() {
    for (mn, reg) in [
        ("lwa", "r3"),
        ("lwz", "r3"),
        ("ld", "r3"),
        ("stw", "r3"),
        ("lmw", "r30"),
        ("stmw", "r30"),
        ("lfs", "f3"),
        ("lfd", "f3"),
        ("stfs", "f3"),
        ("stfd", "f3"),
    ] {
        let zero = emit(mn, &format!("{reg}, 0x20(r0)"));
        assert!(zero.contains("0 + 0x20"), "{mn}: {zero}");
        assert!(!zero.contains("gpr[0]"), "{mn}: {zero}");
        let four = emit(mn, &format!("{reg}, 0x20(r4)"));
        assert!(four.contains("ctx->gpr[4] + 0x20"), "{mn}: {four}");
    }
}

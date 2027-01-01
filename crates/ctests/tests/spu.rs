//! SPU and SPURS fixtures (`runtime/spu/tests`, `tests/test_spu*`, `tests/test_spurs*`), built
//! against the Rust runtime.
#![cfg(unix)]

use perihelion_compiler::tools::{spu_disasm, spu_jobmods, spu_lifter::Lifter};
use perihelion_ctests::{Build, Output, Run, Scratch, harness};
use std::path::PathBuf;

const TMP: &str = env!("CARGO_TARGET_TMPDIR");

/// A fixture over the SPU layer.
fn spu(fixture: &str) -> Build {
    Build::c()
        .inc(&["runtime/spu", "runtime/spu/tests", "runtime/platform"])
        .src(&[fixture])
        .fixture()
        .rust()
}

fn build(name: &str, b: &Build) -> (Scratch, PathBuf) {
    let s = Scratch::new(TMP, name);
    let exe = b.build(&s.join("test"));
    (s, exe)
}

/// Builds `fixture` over the whole layer and runs it once per mode argument
/// (none when `modes` is empty), in its scratch directory.
fn spu_case(name: &str, fixture: &str, modes: &[&str], timeout: u64) {
    let (s, exe) = build(name, &spu(fixture));
    if modes.is_empty() {
        Run::new(&exe).cwd(s.path()).timeout(timeout).ok();
    }
    for m in modes {
        Run::new(&exe).arg(m).cwd(s.path()).timeout(timeout).ok();
    }
}

#[test]
fn spu_channel_semantics() {
    spu_case(
        "spu_channel_semantics",
        "runtime/spu/tests/test_spu_channel_semantics.c",
        &[],
        60,
    );
}

/// Lists stalled in the same tag group of twelve contexts, resumed one by one.
#[test]
fn spu_mfc_slots() {
    spu_case(
        "spu_mfc_slots",
        "runtime/spu/tests/test_spu_mfc_slots.c",
        &[],
        30,
    );
}

/// The channel event producers against concurrent reservation writes.
#[test]
fn spu_lockline_peer() {
    spu_case(
        "spu_lockline_peer",
        "runtime/spu/tests/test_spu_lockline_peer.c",
        &[],
        // 8 s alone: two threads meet 200,000 times, which a busy Mac draws out.
        120,
    );
}

/// The coherence layer on its own (`spu::coherency`, once `spu_coherency.c`).
#[test]
fn spu_coherency() {
    for name in ["test_spu_coherency", "test_spu_coh_soft"] {
        let b = Build::c()
            .inc(&["runtime/spu", "runtime/spu/tests", "runtime/platform"])
            .src(&[&format!("runtime/spu/tests/{name}.c")])
            .fixture()
            .rust();
        let (_s, exe) = build(name, &b);
        Run::new(&exe).timeout(30).ok();
    }
}

/// `SPU_DIRECT`: lifted known-target branches tail-call when the drain has nothing to do.
#[test]
fn spu_direct() {
    let (s, exe) = build("spu_direct", &spu("runtime/spu/tests/test_spu_direct.c"));
    for mode in ["direct", "off", "irq", "reset-hint", "ls0", "nested"] {
        let mut r = Run::new(&exe).arg(mode).cwd(s.path());
        if mode == "off" {
            r = r.env("PS3_SPU_DIRECT", "0");
        }
        r.ok();
    }
}

fn drain_build(s: &Scratch, name: &str, debug: bool, sanitize: bool) -> PathBuf {
    let mut b =
        spu("runtime/spu/tests/test_spu_drain_launch.c").opt(if debug { "-O0" } else { "-O2" });
    if sanitize {
        b = b.arg(&["-fsanitize=undefined", "-fno-sanitize-recover=all"]);
    }
    b.build(&s.join(name))
}

fn depth_history(o: &Output) -> Vec<u32> {
    let line = o
        .stderr
        .lines()
        .find(|l| l.contains("[spu-depth] recent drain sites"))
        .unwrap_or_else(|| panic!("no depth ring: {}{}", o.stdout, o.stderr));
    let (_, pcs) = line.split_once(':').expect("colon");
    pcs.split_whitespace()
        .map(|p| u32::from_str_radix(p.trim_start_matches("0x"), 16).expect("pc"))
        .collect()
}

/// A run's steps: the history, a stack switch, a job's end, interrupts and the depth guard.
#[test]
fn spu_drain_launch() {
    let s = Scratch::new(TMP, "spu_drain_launch");
    let o2 = drain_build(&s, "o2", false, false);
    Run::new(&o2).timeout(15).ok();
    for (limit, arg, want) in [
        (Some("8"), "depth", vec![0xA010, 0xA014, 0xA01C, 0xA020]),
        (Some("0x8"), "depth", vec![0xA010, 0xA014, 0xA01C, 0xA020]),
        (Some("0"), "depth-small", vec![0xA000]),
        (Some("1"), "depth-small", vec![0xA000, 0xA004]),
        (None, "depth-default", vec![0xAFA0, 0xAFA4, 0xBF3C, 0xBF40]),
    ] {
        let mut r = Run::new(&o2).arg(arg).timeout(15);
        if let Some(l) = limit {
            r = r.env("SPU_HOST_DEPTH_MAX", l);
        }
        assert_eq!(depth_history(&r.ok()), want, "limit {limit:?}");
    }
    let debug = drain_build(&s, "debug", true, false);
    Run::new(&debug).timeout(15).ok();
    let o = Run::new(&o2)
        .env("SPU_STEPTRACE", "906")
        .env("SPU_EXITTRACE", "906")
        .timeout(15)
        .ok();
    assert!(
        o.stderr.contains("[step]") && o.stderr.contains("[spu-exit]"),
        "{}",
        o.stderr
    );
    Run::new(&o2)
        .arg("lockstep")
        .env("SPU_LOCKSTEP", "1")
        .env("SPU_LOCKSTEP_QUANTUM", "8")
        .timeout(15)
        .ok();
    let ubsan = drain_build(&s, "ubsan", false, true);
    Run::new(&ubsan).timeout(15).ok();
}

/// `SPU_WrEventAck` keeps a stall-and-notify pending while a DMA list is parked.
#[test]
fn spu_event_ack_sn() {
    spu_case(
        "spu_event_ack_sn",
        "runtime/spu/tests/test_spu_event_ack_sn.c",
        &[],
        10,
    );
}

/// `event_status` updates keep every bit when two host threads update it at once.
#[test]
fn spu_event_atomic() {
    let b = Build::c()
        .opt("-O2")
        .inc(&["runtime/spu", "runtime/platform"])
        .src(&["runtime/spu/tests/test_spu_event_atomic.c"]);
    let (_s, exe) = build("spu_event_atomic", &b);
    Run::new(&exe).timeout(120).ok();
}

/// `SPU_FLOAT_RZ`: round toward zero inside `spu_run_with_halt`, the caller's mode after.
#[test]
fn spu_float_rz_mode() {
    let (s, exe) = build(
        "spu_float_rz_mode",
        &spu("runtime/spu/tests/test_spu_float_rz_mode.c"),
    );
    for rz in ["0", "1"] {
        Run::new(&exe)
            .env("SPU_FLOAT_RZ", rz)
            .cwd(s.path())
            .timeout(10)
            .ok();
    }
}

/// Interpretation and drain boundaries without game binaries.
#[test]
fn spu_interpreter_handoff() {
    let (s, exe) = build(
        "spu_interpreter_handoff",
        &spu("runtime/spu/tests/test_spu_interpreter_handoff.c"),
    );
    for mode in [
        "top",
        "top-zero",
        "nested-return",
        "nested-return-unlifted",
        "nested-calls",
        "stop-zero",
        "nested-stop",
        "stop-code",
        "halt",
        "run-into-loop",
        "smc",
        "smc-ldst",
        "smc-ldst-diag",
        "pure-interpreter",
        "no-image",
    ] {
        Run::new(&exe).arg(mode).cwd(s.path()).timeout(10).ok();
    }
}

/// One function per instruction word from the Rust SPU lifter, as C.
fn lifted(
    prefix_of: impl Fn(u32) -> String,
    words: &[u32],
    at: u32,
) -> Vec<(u32, String, Vec<String>)> {
    words
        .iter()
        .map(|&w| {
            let insn = spu_disasm::decode(w, at);
            assert_ne!(insn.mn.as_str(), ".word", "{w:#x}");
            let mut l = Lifter::new(false, &prefix_of(w), false);
            let i = l.lift_function(std::slice::from_ref(&insn), at, at + 4, &[], None);
            let f = &l.functions[i];
            (w, f.name.clone(), f.body.clone())
        })
        .collect()
}

/// The interrupt-enable bits of the indirect branches, interpreted, micro-stepped and lifted.
#[test]
fn spu_interpreter_interrupt_branches() {
    let mut codes = vec![
        0x3508_0000u32,
        0x3508_2500,
        0x3504_0100,
        0x3508_0000 | (7 << 7),
    ];
    for op in [0x1a8u32, 0x1a9, 0x1aa, 0x128, 0x129, 0x12a, 0x12b] {
        for bits in [0, 0x40000, 0x80000] {
            codes.push((op << 21) | bits | (7 << 7) | 5);
        }
    }
    for op in 0x128u32..0x12c {
        codes.push((op << 21) | 0x80000 | (7 << 7) | 7);
    }
    codes.sort_unstable();
    codes.dedup();
    let mut h = Vec::new();
    let mut cases = Vec::new();
    for (w, name, body) in lifted(|w| format!("irq_{w:x}_"), &codes, 0x4000) {
        h.push(format!("static void {name}(spu_context* ctx) {{"));
        h.extend(body);
        let mn = spu_disasm::decode(w, 0x4000).mn.as_str();
        if ["biz", "binz", "bihz", "bihnz"].contains(&mn) {
            h.push("ctx->pc=0x4004;".into()); // the single instruction's local fall-through
        }
        h.push("}".into());
        cases.push(format!("case 0x{w:X}: {name}(ctx);return;"));
    }
    h.push("static void lifted_run(uint32_t opcode,spu_context* ctx){switch(opcode){".into());
    h.extend(cases);
    h.push("default:abort();}}".into());
    let s = Scratch::new(TMP, "spu_interpreter_interrupt_branches");
    s.write("interrupt_branches_lifted.h", h.join("\n") + "\n");
    for lifted in [false, true] {
        let mut b =
            spu("runtime/spu/tests/test_spu_interpreter_interrupt_branches.c").inc_path(s.path());
        if lifted {
            b = b.arg(&["-DBRANCH_LIFTED"]);
        }
        let exe = b.build(&s.join(if lifted { "lifted" } else { "interp" }));
        Run::new(&exe).cwd(s.path()).timeout(10).ok();
    }
}

/// FNMS from the helper, the interpreter and the lifter's own output, with every register
/// alias, under `UBSan`.
#[test]
fn spu_fnms_zero_extended() {
    let words: Vec<u32> = [12u32, 3, 5, 7]
        .iter()
        .map(|&dest| (13 << 28) | (dest << 21) | (5 << 14) | (3 << 7) | 7)
        .collect();
    let mut h = vec![r#"#include "spu_helpers.h""#.to_string()];
    for (k, (w, name, body)) in lifted(|_| String::new(), &words, 0x100)
        .into_iter()
        .enumerate()
    {
        assert_eq!(spu_disasm::decode(w, 0x100).mn.as_str(), "fnms");
        let name = name.replacen("spu_func", &format!("alias{k}_spu_func"), 1);
        h.push(format!("void {name}(spu_context *ctx) {{"));
        h.extend(body);
        h.push("}".into());
    }
    let s = Scratch::new(TMP, "spu_fnms_zero_extended");
    let lifted = s.write("fnms_test_lifted.c", h.join("\n") + "\n");
    let exe = Build::c()
        .opt("-O2")
        .arg(&["-fsanitize=undefined", "-fno-sanitize-recover=all"])
        .inc_path(s.path())
        .inc(&["runtime", "runtime/spu"])
        .src(&["tests/test_spu_fnms_zero_extended.c"])
        .path(lifted)
        .fixture()
        .rust()
        .build(&s.join("fixture"));
    Run::new(&exe).timeout(15).ok();
}

/// The machine-status channel.
#[test]
fn spu_machine_status() {
    spu_case(
        "spu_machine_status",
        "runtime/spu/tests/test_spu_machine_status.c",
        &[],
        10,
    );
}

/// Which lifted code runs at an address, with streamed, relocated and overlaid code, and the
/// driver around it.
#[test]
fn spu_code_lookup() {
    spu_case(
        "spu_code_lookup",
        "runtime/spu/tests/test_spu_code_lookup.c",
        &[],
        60,
    );
}

/// A WWS job module of `body` for LS 0x4000, entered at 0x34.
fn job_module(tag: u32, body: &[u32]) -> Vec<u8> {
    let ila = |imm: u32| 0x21 << 25 | imm << 7 | 3;
    let size = 0x30 + 4 * u32::try_from(body.len()).expect("small") + 32;
    let mut words: Vec<u32> = (0..4).map(|i| ila(tag + i)).collect();
    words.extend([0x34, size, 0, 0, 0xC0DE_C0DE, 0, 0x4000, 0]);
    words.extend(body);
    words.iter().flat_map(|w| w.to_be_bytes()).collect()
}

/// `ps3-tools lift-jobmods` on a program of two small modules, one of them there twice: the
/// lifted C and its registration against the real runtime (`test_lift_jobmods_verified.py`).
#[test]
fn spu_job_modules() {
    const VA: u32 = 0x0080_0000;
    const BI_R0: u32 = 0x3500_0000;
    // il $r3, 1; brsl $r0, +8; stop; ai $r3, $r3, 1; bi $r0; then data.
    let a = job_module(
        0x10,
        &[
            BI_R0,
            0x4080_0083,
            0x3300_0100,
            0,
            0x1C00_4183,
            BI_R0,
            0x3200_0080,
            0x1234_5678,
            0xDEAD_BEEF,
            0,
            0x0102_0304,
            0,
            0,
            0,
        ],
    );
    // ila $r0, 0x50; a $r0, $r0, $r126; br +8; lnop; il $r3, 7; bi $r0; lnop; il $r4, 2; bi $r0.
    let b = job_module(
        0x20,
        &[
            BI_R0,
            0x4200_2800,
            0x181F_8000,
            0x3200_0100,
            0x0020_0000,
            0x4080_0383,
            BI_R0,
            0x0020_0000,
            0x4080_0104,
            BI_R0,
            0xCAFE_F00D,
            0,
            0,
            0,
        ],
    );
    let mut elf = b"\x7fELF\x02\x02\x01".to_vec();
    elf.resize(16, 0);
    elf.extend([0, 2, 0, 21, 0, 0, 0, 1]);
    elf.extend([0u64, 0x40, 0].iter().flat_map(|x| x.to_be_bytes()));
    elf.extend([0; 4]);
    elf.extend(
        [0x40u16, 0x38, 1, 0x40, 0, 0]
            .iter()
            .flat_map(|x| x.to_be_bytes()),
    );
    elf.extend([0, 0, 0, 1, 0, 0, 0, 5]);
    let load = [0x100, VA.into(), VA.into(), 0x800u64, 0x800, 16];
    elf.extend(load.iter().flat_map(|x| x.to_be_bytes()));
    elf.resize(0x900, 0);
    for (at, m) in [(0x100, &a), (0x400, &b), (0x700, &a)] {
        elf[0x100 + at..0x100 + at + m.len()].copy_from_slice(m);
    }

    let s = Scratch::new(TMP, "spu_job_modules");
    let found = spu_jobmods::run(&spu_jobmods::Args {
        input: s.write("game.elf", elf),
        out: s.join("lift"),
        symbol_prefix: "synth".into(),
        ..spu_jobmods::Args::default()
    });
    assert_eq!(found, Ok(3));
    let array = |n: &str, m: &[u8]| {
        format!("const uint8_t {n}[] = {{{}}};\n", {
            let bytes: Vec<String> = m.iter().map(ToString::to_string).collect();
            bytes.join(",")
        })
    };
    let facts = [
        ("mod_a_len", u32::try_from(a.len()).expect("small")),
        ("mod_b_len", u32::try_from(b.len()).expect("small")),
        ("a_ea", VA + 0x100),
        ("a2_ea", VA + 0x700),
        ("b_ea", VA + 0x400),
        ("a_end", 0x4048),
    ];
    let facts = facts
        .map(|(n, v)| format!("const uint32_t {n} = {v}u;\n"))
        .concat();
    let data = s.write(
        "modules.c",
        format!(
            "#include <stdint.h>\n{}{}{facts}",
            array("mod_a", &a),
            array("mod_b", &b)
        ),
    );
    let mut build = Build::c()
        .inc(&["runtime/spu", "runtime/spu/tests", "runtime/platform"])
        .path(harness("spu_jobmods.c"))
        .path(data)
        .path(s.join("lift/jobmods_register.c"))
        .fixture()
        .rust();
    for dir in std::fs::read_dir(s.join("lift")).expect("the lift") {
        let c = dir.expect("an entry").path().join("spu_recomp.c");
        if c.exists() {
            build = build.path(c);
        }
    }
    Run::new(&build.build(&s.join("test")))
        .cwd(s.path())
        .timeout(60)
        .ok();
}

/// lv2's SPU thread groups by system call, on the real channels: random calls, every event, reply
/// and exit status checked.
#[cfg(unix)]
#[test]
fn spu_groups() {
    let b = spu("libs/video/sys_rsx.c")
        .without("libs/video/sys_rsx.c")
        .path(perihelion_ctests::harness("spu_groups.c"));
    let (s, exe) = build("spu_groups", &b);
    for seed in ["1", "2"] {
        Run::new(&exe)
            .arg("30000")
            .arg(seed)
            .cwd(s.path())
            .timeout(120)
            .ok();
    }
}

/// `WAIT_SIGNAL` sees guest writes promptly and invents no bits.
#[test]
fn spurs_task_signal() {
    spu_case(
        "spurs_task_signal",
        "tests/test_spurs_task_signal.c",
        &[],
        30,
    );
}

/// A task that waits for a signal wakes when an SPU sets its bit, and only then.
#[test]
fn spu_taskset_wake() {
    spu_case(
        "spu_taskset_wake",
        "runtime/spu/tests/test_spu_taskset_wake.c",
        &[],
        30,
    );
}

/// A signal from the host and an SPU's commit to the same bitset both last.
#[test]
fn spurs_signalled_atomic() {
    spu_case(
        "spurs_signalled_atomic",
        "runtime/spu/tests/test_spurs_signalled_atomic.c",
        &[],
        30,
    );
}

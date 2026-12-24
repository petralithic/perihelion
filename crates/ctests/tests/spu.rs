//! SPU and SPURS fixtures (`runtime/spu/tests`, `tests/test_spu*`, `tests/test_spurs*`), built
//! against the SPU channel layer's C plus the Rust runtime.
#![cfg(unix)]

use perihelion_compiler::tools::{spu_disasm, spu_lifter::Lifter};
use perihelion_ctests::{Build, Output, Run, Scratch, block, harness, ps3recomp, read};
use std::path::PathBuf;

const TMP: &str = env!("CARGO_TARGET_TMPDIR");
const SIGABRT: i32 = 6;

/// The SPU channel layer's C translation units.
const CHANNELS: &str = "runtime/spu/spu_channels.c";
const DRAIN: &str = "runtime/spu/spu_drain.c";
const COHERENCY: &str = "runtime/spu/spu_coherency.c";
const REST: [&str; 5] = [
    "runtime/spu/spu_workload.c",
    "runtime/spu/spurs_policy.c",
    "runtime/spu/spu_tsp_weak.c",
    "runtime/spu/spurs_policy_blob_weak.c",
    "runtime/spu/spu_interp.c",
];

/// A fixture over the SPU layer, leaving out the units it `#include`s itself.
fn spu(fixture: &str, exclude: &[&str]) -> Build {
    let units: Vec<&str> = [CHANNELS, DRAIN, COHERENCY]
        .into_iter()
        .chain(REST)
        .filter(|u| !exclude.contains(u))
        .collect();
    Build::c()
        .inc(&["runtime/spu", "runtime/platform"])
        .src(&[fixture])
        .src(&units)
        .fixture()
        .rust()
}

fn build(name: &str, b: &Build) -> (Scratch, PathBuf) {
    let s = Scratch::new(TMP, name);
    let exe = b.build(&s.join("test"));
    (s, exe)
}

/// Builds `fixture` over the whole layer (less `exclude`) and runs it once per mode argument
/// (none when `modes` is empty), in its scratch directory.
fn spu_case(name: &str, fixture: &str, exclude: &[&str], modes: &[&str], timeout: u64) {
    let (s, exe) = build(name, &spu(fixture, exclude));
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
        &[CHANNELS],
        &[],
        60,
    );
}

#[test]
fn spu_decrementer() {
    spu_case(
        "spu_decrementer",
        "runtime/spu/tests/test_spu_decrementer.c",
        &[CHANNELS],
        &[],
        60,
    );
}

/// MFC ownership and reservations with more than eight live contexts.
#[test]
fn spu_mfc_slots() {
    spu_case(
        "spu_mfc_slots",
        "runtime/spu/tests/test_spu_mfc_slots.c",
        &[CHANNELS],
        &[],
        30,
    );
}

#[test]
fn spu_mfc_shared_lookup() {
    spu_case(
        "spu_mfc_shared_lookup",
        "runtime/spu/tests/test_spu_mfc_shared_lookup.c",
        &[CHANNELS],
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
        &[CHANNELS],
        &[],
        30,
    );
}

#[test]
fn spu_mfc_env_once() {
    spu_case(
        "spu_mfc_env_once",
        "runtime/spu/tests/test_spu_mfc_env_once.c",
        &[CHANNELS],
        &[],
        30,
    );
}

/// `spu_coherency.c` on its own (both fixtures include it).
#[test]
fn spu_coherency() {
    for name in ["test_spu_coherency", "test_spu_coh_soft"] {
        let b = Build::c()
            .inc(&["runtime/spu", "runtime/platform"])
            .src(&[&format!("runtime/spu/tests/{name}.c")])
            .fixture();
        let (_s, exe) = build(name, &b);
        Run::new(&exe).timeout(30).ok();
    }
}

/// An allocation failure in the MFC or coherency registry aborts and says why.
#[test]
fn spu_registry_allocation() {
    let (_s, exe) = build(
        "spu_registry_allocation",
        &spu(
            "runtime/spu/tests/test_spu_registry_allocation.c",
            &[CHANNELS, COHERENCY],
        ),
    );
    for (mode, diagnostic) in [
        ("mfc", "cannot allocate private MFC engine"),
        ("coh", "cannot register reservation holder"),
    ] {
        let o = Run::new(&exe).arg(mode).timeout(10).output();
        assert_eq!(o.signal(), Some(SIGABRT), "{mode}: {o:?}");
        assert!(o.stderr.contains(diagnostic), "{mode}: {}", o.stderr);
    }
}

/// `SPU_DIRECT`: lifted known-target branches tail-call when the drain has nothing to do.
#[test]
fn spu_direct() {
    let (s, exe) = build(
        "spu_direct",
        &spu("runtime/spu/tests/test_spu_direct.c", &[]),
    );
    for mode in ["direct", "off", "irq", "reset-hint", "ls0", "nested"] {
        let mut r = Run::new(&exe).arg(mode).cwd(s.path());
        if mode == "off" {
            r = r.env("PS3_SPU_DIRECT", "0");
        }
        r.ok();
    }
}

/// A dispatch miss logs one error per dropped program; `SPU_MISS_FATAL=1` aborts on the first.
#[test]
fn spu_dispatch_miss() {
    let (_s, exe) = build(
        "spu_dispatch_miss",
        &spu("tests/test_spu_dispatch_miss.c", &[]).arg(&["-D_GNU_SOURCE"]),
    );
    let errors = |o: &Output| -> Vec<String> {
        o.stderr
            .lines()
            .filter(|l| l.contains("[spu_workload] ERROR:"))
            .map(str::to_string)
            .collect()
    };
    let o = Run::new(&exe).timeout(15).ok();
    assert!(o.stderr.contains("dispatch-miss: done r=0"), "{}", o.stderr);
    let e = errors(&o);
    assert_eq!(e.len(), 2, "one ERROR per dropped program: {e:#?}");
    let fp = |l: &str| l.split("fp=0x").nth(1).map(|x| x[..16].to_string());
    assert_ne!(fp(&e[0]), fp(&e[1]), "{e:#?}");
    assert!(
        e[0].contains("sync dispatch") && e[0].contains("owner=0x00001000"),
        "{}",
        e[0]
    );
    assert!(
        e[1].contains("async task dispatch") && e[1].contains("owner=0x00004000"),
        "{}",
        e[1]
    );
    assert!(e.iter().all(|l| l.contains("DROPPED")), "{e:#?}");

    let o = Run::new(&exe)
        .env("SPU_MISS_FATAL", "1")
        .timeout(15)
        .output();
    assert_eq!(o.signal(), Some(SIGABRT), "{o:?}");
    assert!(!o.stderr.contains("dispatch-miss: done"), "{}", o.stderr);
    let e = errors(&o);
    assert!(
        e.len() == 1 && e[0].contains("sync dispatch"),
        "{}",
        o.stderr
    );
}

/// The drain's launch, IRQ and guard preservation, from `drain` (the real `spu_drain.c`, or a
/// bug control of it).
fn drain_build(s: &Scratch, name: &str, drain: &str, debug: bool, sanitize: bool) -> PathBuf {
    let path = s.write(&format!("{name}.c"), drain);
    let mut b = spu("runtime/spu/tests/test_spu_drain_launch.c", &[DRAIN])
        .path(path)
        .opt(if debug { "-O0" } else { "-O2" });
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

#[test]
fn spu_drain_launch() {
    let s = Scratch::new(TMP, "spu_drain_launch");
    let source = read(DRAIN);
    let o2 = drain_build(&s, "o2", &source, false, false);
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
    let debug = drain_build(&s, "debug", &source, true, false);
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
    let ubsan = drain_build(&s, "ubsan", &source, false, true);
    Run::new(&ubsan).timeout(15).ok();
}

/// Bug controls: each edit removes a real side effect of `spu_drain.c`, and the fixture must
/// fail on it. Run with `--ignored` after changing the fixture.
#[test]
#[ignore = "bug controls for the drain-launch fixture itself"]
fn spu_drain_launch_rejects_bug_controls() {
    let s = Scratch::new(TMP, "spu_drain_launch_mutants");
    let source = read(DRAIN);
    let history = source
        .lines()
        .find(|l| {
            (l.contains(".pc[") || l.contains("->pc["))
                && l.contains("SPU_LS_MASK")
                && l.contains("++")
        })
        .expect("history line")
        .to_string();
    let controls = [
        ("history", history.as_str(), ""),
        ("steps", "ctx->steps++;", "/* missing hot step increment */"),
        (
            "reset",
            "spu_check_stack_reset(ctx, (void (*)(spu_context*))fn);",
            "(void)fn;",
        ),
        (
            "irq",
            "if (ctx->int_enable && (ctx->event_status & ctx->event_mask)) {",
            "if (0) {",
        ),
        (
            "flow",
            "g_pm_flow_buf[g_pm_flow_n++] = ctx->pc;",
            "(void)ctx;",
        ),
        ("lockstep", "yz_lockstep_tick(ctx);", "(void)ctx;"),
    ];
    for (name, old, new) in controls {
        assert_eq!(source.matches(old).count(), 1, "{name}");
        let exe = drain_build(&s, name, &source.replace(old, new), false, false);
        let o = Run::new(&exe).timeout(15).output();
        assert!(
            !o.status.success() && o.stdout.contains("FAIL:"),
            "{name}: {o:?}"
        );
    }
    let old = "if (ctx->host_depth < s_max / 2) return;";
    assert_eq!(source.matches(old).count(), 1);
    let exe = drain_build(
        &s,
        "half_ring",
        &source.replace(old, "if (ctx->host_depth < s_max) return;"),
        false,
        false,
    );
    let o = Run::new(&exe)
        .arg("depth")
        .env("SPU_HOST_DEPTH_MAX", "8")
        .timeout(15)
        .output();
    assert!(
        !o.status.success() || depth_history(&o) != [0xA010, 0xA014, 0xA01C, 0xA020],
        "half-ring: {o:?}"
    );
}

/// `SPU_WrEventAck` keeps a stall-and-notify pending while a DMA list is parked.
#[test]
fn spu_event_ack_sn() {
    spu_case(
        "spu_event_ack_sn",
        "runtime/spu/tests/test_spu_event_ack_sn.c",
        &[],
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
        &spu("runtime/spu/tests/test_spu_float_rz_mode.c", &[]),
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
        &spu("runtime/spu/tests/test_spu_interpreter_handoff.c", &[]),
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
        "smc",
        "smc-ldst",
        "smc-ldst-diag",
        "pure-interpreter",
        "stepcap",
        "negative-stepcap",
    ] {
        let mut r = Run::new(&exe).arg(mode).cwd(s.path()).timeout(10);
        if mode.ends_with("stepcap") {
            r = r.env("YDKJ_SPU_TRACE", "1").env("SPU_STEPCAP", "2");
        }
        r.ok();
    }
}

/// The interpreter's immediate loads and its own self-test.
#[test]
fn spu_interpreter_ilh() {
    for name in ["test_spu_interpreter_ilh", "spu_interp_selftest"] {
        let b = Build::c()
            .inc(&["runtime/spu"])
            .src(&[
                &format!("runtime/spu/tests/{name}.c"),
                "runtime/spu/spu_interp.c",
            ])
            .fixture()
            .rust();
        let (s, exe) = build(name, &b);
        Run::new(&exe).cwd(s.path()).timeout(10).ok();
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
        let mut b = spu(
            "runtime/spu/tests/test_spu_interpreter_interrupt_branches.c",
            &[],
        )
        .inc_path(s.path());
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
        h.push(format!("static void {name}(spu_context *ctx) {{"));
        h.extend(body);
        h.push("}".into());
    }
    let s = Scratch::new(TMP, "spu_fnms_zero_extended");
    s.write("fnms_test_lifted.h", h.join("\n") + "\n");
    let exe = Build::c()
        .opt("-O2")
        .arg(&["-fsanitize=undefined", "-fno-sanitize-recover=all"])
        .inc_path(s.path())
        .inc(&["runtime", "runtime/spu"])
        .src(&[
            "tests/test_spu_fnms_zero_extended.c",
            "runtime/spu/spu_interp.c",
        ])
        .fixture()
        .build(&s.join("fixture"));
    Run::new(&exe).timeout(15).ok();
}

/// `SPU_IRQWAIT_DIAG`: a report every 2^22 interrupt-wait dispatches, off by default.
#[test]
fn spu_irqwait_diag() {
    let (s, exe) = build(
        "spu_irqwait_diag",
        &spu("runtime/spu/tests/test_spu_irqwait_diag.c", &[]),
    );
    Run::new(&exe).arg("off").cwd(s.path()).ok();
    Run::new(&exe)
        .arg("on")
        .arg(s.join("log"))
        .env("SPU_IRQWAIT_DIAG", "1")
        .env("SPU_IRQWAIT_LS", "12A0")
        .cwd(s.path())
        .ok();
}

/// The machine-status channel.
#[test]
fn spu_machine_status() {
    spu_case(
        "spu_machine_status",
        "runtime/spu/tests/test_spu_machine_status.c",
        &[],
        &[],
        10,
    );
}

/// Registry locks, the cached lookup's lifetime and multi-owner DMA, with the lookup cache
/// default, off and on.
#[test]
fn spu_mfc_lookup_cache() {
    let (_s, exe) = build(
        "spu_mfc_lookup_cache",
        &spu("runtime/spu/tests/test_spu_mfc_lookup_cache.c", &[CHANNELS]).opt("-O2"),
    );
    for mode in [None, Some("0"), Some("1")] {
        let mut r = Run::new(&exe);
        if let Some(m) = mode {
            r = r.env("SPU_MFC_LOOKUP_CACHE", m);
        }
        r.ok();
    }
}

/// `spu_channels.c` with the overlay discovery's observation points added: a counter of
/// all-size scans and a call when a signature is published.
fn allsize_instrument(text: &str) -> String {
    let spu_dir = ps3recomp().join("runtime");
    let mut text = text.replace(
        "#include \"../",
        &format!("#include \"{}/", spu_dir.display()),
    );
    let needle = "for (int i = 0; i < nsrc; i++) {";
    assert_eq!(text.matches(needle).count(), 1);
    text = text.replace(needle, &format!("{needle}\n        ++allsize_scans;"));
    let start = text
        .find("void spu_overlay_register_sig(")
        .expect("register_sig");
    let end = start + text[start..].find("\n}").expect("end of register_sig");
    let body = &text[start..end];
    let mut needle = "__atomic_store_n(&s_ovl_src_count, s_ovl_src_count + 1, __ATOMIC_RELEASE);";
    if !body.contains(needle) {
        needle = "s_ovl_src_count++;";
    }
    assert_eq!(body.matches(needle).count(), 1);
    let body = body.replace(
        needle,
        &format!("{needle}\n        allsize_sig_published();"),
    );
    format!(
        "static unsigned allsize_scans;\nvoid allsize_sig_published(void);\n{}{body}{}",
        &text[..start],
        &text[end..]
    )
}

/// Builds one all-size variant of `channels` and runs it in every dispatch-cache mode and
/// case; true when all of them passed.
fn allsize_variant(s: &Scratch, name: &str, channels: &str, sanitize: bool) -> Vec<Output> {
    let fixture = read("runtime/spu/tests/test_spu_mfc_slots.c")
        .replace(
            "#include \"../spu_channels.c\"",
            "#include \"allsize_channels.c\"",
        )
        .replace(
            "#include \"../spu_lifted_job.h\"",
            &format!(
                "#include \"{}\"",
                ps3recomp().join("runtime/spu/spu_lifted_job.h").display()
            ),
        );
    s.write("allsize_fixture.h", fixture);
    let dir = s.join(name);
    std::fs::create_dir_all(&dir).expect("variant dir");
    std::fs::write(dir.join("allsize_channels.c"), allsize_instrument(channels)).expect("write");
    let mut b = spu("runtime/spu/tests/test_spu_overlay_allsize.c", &[CHANNELS])
        .opt("-O2")
        .inc_path(&dir)
        .inc_path(s.path());
    if sanitize {
        b = b.arg(&["-fsanitize=undefined", "-fno-sanitize-recover=all"]);
    }
    let exe = b.build(&dir.join("fixture"));
    let mut out = Vec::new();
    for mode in ["0", "1", "shadow"] {
        for case in ["core", "full"] {
            out.push(
                Run::new(&exe)
                    .arg(case)
                    .env("SPU_DISPATCH_CACHE", mode)
                    .timeout(15)
                    .output(),
            );
        }
    }
    out
}

/// GET discovery, residency and code epochs, list stalls and publication of overlays of every
/// size.
#[test]
fn spu_overlay_allsize() {
    let s = Scratch::new(TMP, "spu_overlay_allsize");
    let channels = read(CHANNELS);
    for (name, san) in [("o2", false), ("ubsan", true)] {
        for o in allsize_variant(&s, name, &channels, san) {
            assert!(o.status.success(), "{name}: {o:?}");
        }
    }
}

#[test]
#[ignore = "bug controls for the overlay fixture itself"]
fn spu_overlay_allsize_rejects_bug_controls() {
    let s = Scratch::new(TMP, "spu_overlay_allsize_mutants");
    let channels = read(CHANNELS);
    let changes = [
        ("reject-matches", "!spu_ovl_ea_known(ea)", "1"),
        (
            "drop-residency",
            "    for (unsigned slot = 0; slot < 4; ++slot) {\n        if (!ctx->resident_code[slot].image_id) continue;",
            "    for (unsigned slot = 4; slot < 4; ++slot) {\n        if (!ctx->resident_code[slot].image_id) continue;",
        ),
        (
            "ignore-signatures",
            "!atomic_load_explicit(&s_ovl_has_sig, memory_order_acquire)",
            "1",
        ),
        (
            "late-signature-flag",
            "        atomic_store_explicit(&s_ovl_has_sig, 1, memory_order_release);\n        __atomic_store_n(&s_ovl_src_count, s_ovl_src_count + 1, __ATOMIC_RELEASE);",
            "        __atomic_store_n(&s_ovl_src_count, s_ovl_src_count + 1, __ATOMIC_RELEASE);\n        atomic_store_explicit(&s_ovl_has_sig, 1, memory_order_release);",
        ),
    ];
    for (name, old, new) in changes {
        assert_eq!(channels.matches(old).count(), 1, "{name}");
        let outs = allsize_variant(&s, name, &channels.replace(old, new), false);
        assert!(
            outs.iter()
                .any(|o| !o.status.success() && o.stdout.contains("FAIL:")),
            "{name} was not caught"
        );
    }
}

/// `SPU_RunCntl = 0` stops a raw SPU parked in a channel wait; the next start runs the new
/// program.
#[test]
fn spu_raw_runcntl_stop() {
    spu_case(
        "spu_raw_runcntl_stop",
        "runtime/spu/tests/test_spu_raw_runcntl_stop.c",
        &[],
        &[],
        30,
    );
}

/// `SPU_RunCntl` runs a raw SPU's program on a host thread of its own (`spu_raw.c`).
#[test]
fn spu_raw_start() {
    let b = Build::c()
        .inc(&["runtime/spu", "runtime/platform"])
        .src(&["runtime/spu/tests/test_spu_raw_start.c"])
        .fixture()
        .rust();
    let (s, exe) = build("spu_raw_start", &b);
    Run::new(&exe).cwd(s.path()).timeout(30).ok();
}

/// The SMC micro-interpreter's `lqa`/`stqa` address the local store at I16 << 2.
#[test]
fn spu_smc_lqa_stqa() {
    let src = read(CHANNELS);
    let func = block(
        &src,
        r"static int spu_smc_microstep\(spu_context\* ctx\)\s*\{",
    );
    let s = Scratch::new(TMP, "spu_smc_lqa_stqa");
    let text = std::fs::read_to_string(harness("spu_smc_lqa_stqa.c")).expect("harness");
    let c = s.write("smc_lqa_stqa.c", text.replace("SPU_SMC_MICROSTEP", &func));
    let exe = Build::c()
        .inc(&["runtime/spu", "runtime"])
        .path(c)
        .build(&s.join("smc_lqa_stqa"));
    Run::new(&exe).ok();
}

/// The taskset requeue and ELF parsing of `spu_workload.c`, with synthetic tagged ELFs.
#[test]
fn spu_taskset_elf_flags() {
    let source = read("runtime/spu/spu_workload.c");
    let functions: Vec<String> = [
        "rd_be16",
        "rd_be32",
        "spu_elf_image_size",
        "ts_running",
        "ts_lock",
        "ts_unlock",
        "spu_taskset_task_exited",
    ]
    .iter()
    .map(|n| block(&source, &format!(r"(?m)^.*\b{n}\([^;\n]*\)\s*\{{")))
    .collect();
    let tables =
        perihelion_ctests::between(&source, "#define TS_TRACK ", "static uint8_t* ts_running(");
    let fixture = read("runtime/spu/tests/test_spu_taskset_elf_flags.c").replace(
        "/* PRODUCTION_FUNCTIONS */",
        &(tables + &functions.join("\n")),
    );
    let s = Scratch::new(TMP, "spu_taskset_elf_flags");
    let c = s.write("test.c", fixture);
    let exe = Build::c()
        .warnings()
        .arg(&["-Wall", "-Wextra"])
        .path(c)
        .build(&s.join("test"));
    Run::new(&exe).cwd(s.path()).timeout(10).ok();
}

/// A raw-SPU image registered with its parameter area masked out is found whatever that area
/// holds.
#[test]
fn spu_workload_masked() {
    let b = Build::c()
        .inc(&["runtime", "runtime/spu"])
        .src(&["runtime/spu/tests/test_spu_workload_masked.c"])
        .fixture()
        .rust();
    let (s, exe) = build("spu_workload_masked", &b);
    Run::new(&exe).cwd(s.path()).timeout(30).ok();
}

/// `WAIT_SIGNAL` sees guest writes promptly and invents no bits.
#[test]
fn spurs_task_signal() {
    let b = spu("tests/test_spurs_task_signal.c", &[])
        .arg(&["-Dpthread_cond_timedwait=signal_test_cond_wait"]);
    let (_s, exe) = build("spurs_task_signal", &b);
    Run::new(&exe).timeout(15).ok();
}

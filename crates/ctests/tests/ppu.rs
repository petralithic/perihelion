//! PPU runtime fixtures: the Rust runtime seen from C++, through the lifter's own header.

#![cfg(unix)]

use perihelion_compiler::ppu::{emit::PROGRAM, lift::HEADER_PREAMBLE};
use perihelion_ctests::{Build, Run, Scratch, harness, ppu_elf, ppu_recomp_stub};
use std::path::PathBuf;

const TMP: &str = env!("CARGO_TARGET_TMPDIR");

/// A scratch directory holding the stub `ppu_recomp.h`, the lifter's header preamble, and
/// `ppu_program.h`, what it writes after the function table.
fn with_stub(name: &str) -> Scratch {
    let s = Scratch::new(TMP, name);
    s.write("ppu_recomp.h", ppu_recomp_stub(HEADER_PREAMBLE));
    s.write("ppu_program.h", PROGRAM);
    s
}

/// A harness from `harness/` with `marker` replaced by `text`, written into `s`.
fn harness_with(s: &Scratch, file: &str, pairs: &[(&str, &str)]) -> PathBuf {
    let mut text = std::fs::read_to_string(harness(file)).expect("harness");
    for (marker, with) in pairs {
        assert!(text.contains(marker), "{file}: no {marker}");
        text = text.replace(marker, with);
    }
    s.write(file, text)
}

/// The runtime with one of `runtime/ppu/tests`' drivers.
fn loader(s: &Scratch, test: &str, objects: &[PathBuf]) -> PathBuf {
    let mut b = Build::cxx()
        .inc_path(s.path())
        .inc(&["runtime/platform"])
        .src(&[test]);
    for o in objects {
        b = b.path(o);
    }
    b.rust().build(&s.join("test"))
}

/// HLE-to-guest callbacks get a stack per host thread, and a nested one starts below its
/// caller.
#[test]
fn ppu_guest_call_stack() {
    let s = with_stub("ppu_guest_call_stack");
    let exe = loader(&s, "runtime/ppu/tests/test_ppu_guest_call_stack.cpp", &[]);
    Run::new(&exe).ok();
}

/// The ELF loader and entry path on an overlapping synthetic image: image and heap
/// preserved, the argv/env ABI and frame lifetime, invalid storage refused.
#[test]
fn ppu_entry_arguments() {
    let s = with_stub("ppu_entry_arguments");
    let exe = Build::cxx()
        .inc_path(s.path())
        .inc(&["runtime/platform"])
        .src(&["runtime/ppu/tests/test_ppu_entry_arguments.cpp"])
        .fixture()
        .rust()
        .build(&s.join("test"));
    let image = |overlap_stack: bool| {
        // Entry OPD, and a sentinel exactly where the old argv scratch lived.
        let opd = [0u8, 1, 0, 0, 0, 1, 0, 0];
        let sentinel = b"QRST".repeat(64);
        let mut loads: Vec<(u64, &[u8], u64)> =
            vec![(0x10000, &opd, 0x1000), (0xB0_0000, &sentinel, 0x1000)];
        if overlap_stack {
            // A sparse image whose BSS-only segment covers the entry stack top.
            loads.push((0xD00F_0000, &[], 0x10000));
        }
        ppu_elf(&loads, &[])
    };
    let boot = "/dev_bdvd/PS3_GAME/USRDIR/bin/test.self";
    for (label, bad_stack) in [("single", false), ("image-stack-overlap", true)] {
        let elf = s.write(&format!("{label}.elf"), image(bad_stack));
        Run::new(&exe)
            .arg(&elf)
            .arg(if bad_stack { "reject" } else { "run" })
            .env("PS3_BOOT_PATH", boot)
            .timeout(15)
            .ok();
    }
    let elf = s.join("single.elf");
    for mode in ["low", "outside"] {
        Run::new(&exe)
            .arg(&elf)
            .arg(mode)
            .env("PS3_BOOT_PATH", boot)
            .timeout(15)
            .ok();
    }
    Run::new(&exe)
        .arg(&elf)
        .arg("reject")
        .env("PS3_BOOT_PATH", "x".repeat(65536))
        .timeout(15)
        .ok();
}

/// Loaded ELF data and BSS survive user and mapper allocations.
#[test]
fn loaded_image_memory() {
    let s = with_stub("loaded_image_memory");
    let qrst = b"QRST".repeat(64);
    let abcd = b"ABCD".repeat(64);
    let maps = b"MAPS".repeat(64);
    let elf = s.write(
        "image.elf",
        ppu_elf(
            &[
                (0x1000_0000, &qrst, 0x71000),
                (0x1008_0000, &abcd, 0x70_0000),
                (0x4000_0000, &maps, 0x18_0001),
                (0x4020_0000, &[], 0x10000),
            ],
            &[],
        ),
    );
    let empty = s.write("empty.elf", ppu_elf(&[], &[]));
    let exe = Build::cxx()
        .inc_path(s.path())
        .inc(&["runtime/platform"])
        .src(&["tests/test_loaded_image_memory.cpp"])
        .fixture()
        .rust()
        .build(&s.join("fixture"));
    Run::new(&exe).arg(elf).arg(empty).timeout(20).ok();
}

/// The resolved guest-call body: a never-dispatched call told apart from one that returned
/// 0, 64-bit arguments and result, the trampoline, and the context restored on an exception.
#[test]
fn guest_call_completion() {
    let s = Scratch::new(TMP, "guest_call_completion");
    let exe = Build::cxx()
        .std("c++20")
        .inc(&["runtime/ppu"])
        .path(harness("guest_call_completion.cpp"))
        .fixture()
        .rust()
        .build(&s.join("fixture"));
    Run::new(&exe).timeout(5).ok();
}

/// lwarx/stwcx. from the Rust lifter against an ABA-prone Treiber stack. `old` builds the
/// pre-fix lwarx (load, then publish, nothing ordering them), the negative control.
fn resv_aba(old: bool) -> perihelion_ctests::Output {
    use perihelion_compiler::ppu::lift::{
        Settings,
        translate::{In, Tr},
    };
    let settings = Settings::default();
    let mut tr = Tr {
        s: &settings,
        start: 0x1000,
        end: 0x2000,
        calls: Vec::new(),
        call_targets: Vec::new(),
        branch_targets: Vec::new(),
    };
    let mut lwarx = tr.op(&In::new(0x1000, 0, "lwarx", "r3,0,r4"));
    let stwcx = tr.op(&In::new(0x1000, 0, "stwcx.", "r5,0,r4"));
    let publish_at = lwarx.find("ppu_resv_publish").expect("lwarx publishes");
    assert!(
        publish_at < lwarx.find("vm_read32").expect("lwarx loads"),
        "{lwarx}"
    );
    let late_publish = if old {
        lwarx = "{ uint64_t ea = ctx->gpr[4]; ctx->gpr[3] = vm_read32(ea); ctx->reserve_value = ctx->gpr[3]; }".into();
        "TEST_WINDOW(); ctx->reserve_addr = HEAD;"
    } else {
        lwarx = lwarx.replacen("vm_read32(ea);", "vm_read32(ea); TEST_WINDOW();", 1);
        ""
    };
    let s = with_stub(if old {
        "ppu_resv_aba_old"
    } else {
        "ppu_resv_aba"
    });
    let c = harness_with(
        &s,
        "ppu_resv_aba.cpp",
        &[
            ("LATE_PUBLISH", late_publish),
            (
                "LATE_PUSH",
                if old { "ctx->reserve_addr = HEAD;" } else { "" },
            ),
            ("LWARX", &lwarx),
            ("STWCX", &stwcx),
        ],
    );
    let exe = Build::cxx()
        .opt("-O2")
        .inc_path(s.path())
        .inc(&["runtime/platform"])
        .path(c)
        .fixture()
        .rust()
        .build(&s.join("test"));
    Run::new(&exe).timeout(120).output()
}

#[test]
fn ppu_resv_aba() {
    let o = resv_aba(false);
    assert!(o.status.success(), "{o:?}");
}

/// The negative control: the old lwarx must lose the race somewhere in the run.
#[test]
#[ignore = "negative control for the ABA fixture; timing-dependent"]
fn ppu_resv_aba_old_lwarx_fails() {
    assert!(
        !resv_aba(true).status.success(),
        "found no ABA (window too narrow?)"
    );
}

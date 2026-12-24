//! PPU runtime fixtures: the loader (`ppu_loader.cpp`) and the context-style HLE
//! (`ppu_sysprx.cpp`), whole or as functions cut out of them, plus the scaffold check that
//! both still compile against the lifter's own header preamble.

use perihelion_compiler::ppu::lift::HEADER_PREAMBLE;
#[cfg(unix)]
use perihelion_ctests::between;
#[cfg(unix)]
use perihelion_ctests::ppu_elf;
use perihelion_ctests::{Build, Run, Scratch, block, define, harness, ppu_recomp_stub, read};
use std::path::PathBuf;

const TMP: &str = env!("CARGO_TARGET_TMPDIR");

/// A scratch directory holding the stub `ppu_recomp.h`, the lifter's header preamble.
fn with_stub(name: &str) -> Scratch {
    let s = Scratch::new(TMP, name);
    s.write("ppu_recomp.h", ppu_recomp_stub(HEADER_PREAMBLE));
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

/// The whole loader with one of `runtime/ppu/tests`' drivers.
#[cfg(unix)]
fn loader(s: &Scratch, test: &str, objects: &[PathBuf]) -> PathBuf {
    let mut b = Build::cxx()
        .inc_path(s.path())
        .inc(&["runtime/platform"])
        .src(&["runtime/ppu/ppu_loader.cpp", test]);
    for o in objects {
        b = b.path(o);
    }
    b.rust().build(&s.join("test"))
}

/// HLE-to-guest callbacks get a stack per host thread, and a nested one starts below its
/// caller.
#[cfg(unix)]
#[test]
fn ppu_guest_call_stack() {
    let s = with_stub("ppu_guest_call_stack");
    let exe = loader(&s, "runtime/ppu/tests/test_ppu_guest_call_stack.cpp", &[]);
    Run::new(&exe).ok();
}

#[cfg(unix)]
fn sys_memory_object(s: &Scratch) -> PathBuf {
    Build::c()
        .src(&["runtime/syscalls/sys_memory.c"])
        .object(&s.join("memory.o"))
}

/// The ELF loader and entry path on an overlapping synthetic image: image and heap
/// preserved, the argv/env ABI and frame lifetime, invalid storage refused.
#[cfg(unix)]
#[test]
fn ppu_entry_arguments() {
    let s = with_stub("ppu_entry_arguments");
    let memory = sys_memory_object(&s);
    let exe = Build::cxx()
        .inc_path(s.path())
        .inc(&["runtime/platform"])
        .src(&[
            "runtime/ppu/ppu_loader.cpp",
            "runtime/ppu/tests/test_ppu_entry_arguments.cpp",
        ])
        .fixture()
        .path(memory)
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
#[cfg(unix)]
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
    let memory = sys_memory_object(&s);
    let exe = Build::cxx()
        .inc_path(s.path())
        .inc(&["runtime/platform"])
        .src(&[
            "runtime/ppu/ppu_loader.cpp",
            "tests/test_loaded_image_memory.cpp",
        ])
        .fixture()
        .path(memory)
        .rust()
        .build(&s.join("fixture"));
    Run::new(&exe).arg(elf).arg(empty).timeout(20).ok();
}

/// The loader's own `sys_mmapper` cases (330 and 337) over the real allocator.
#[cfg(unix)]
#[test]
fn loader_memory_domain() {
    let src = read("runtime/ppu/ppu_loader.cpp");
    let cases = between(&src, "    case 330:", "    case 403:");
    let map = block(&src, r"static int64_t mmapper_search_and_map\(");
    let s = Scratch::new(TMP, "loader_memory_domain");
    let cpp = harness_with(
        &s,
        "loader_memory_domain.cpp",
        &[
            ("/* LOADER_FUNCTIONS */", &map),
            ("/* LOADER_CASES */", &cases),
        ],
    );
    let memory = sys_memory_object(&s);
    let exe = Build::cxx()
        .inc(&["runtime/syscalls", "tests"])
        .path(cpp)
        .path(memory)
        .rust()
        .build(&s.join("fixture"));
    Run::new(&exe).timeout(10).ok();
}

/// The resolved guest-call body: a never-dispatched call told apart from one that returned
/// 0, 64-bit arguments and result, the trampoline, and the context restored on an exception.
#[cfg(unix)]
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

fn sysprx_function(src: &str, name: &str) -> String {
    block(
        src,
        &format!(r"static void {name}\(ppu_context\* ctx\)\s*\{{"),
    )
}

/// The lwmutex attribute word, trylock nesting and contended trylock's `CELL_EBUSY`.
#[test]
fn lwmutex_semantics() {
    let src = read("runtime/ppu/ppu_sysprx.cpp");
    let defines = ["LWM_OWNER", "LWM_RECUR", "LWM_SELF", "LWM_ATTR"]
        .iter()
        .filter(|n| src.contains(&format!("#define {n}")))
        .map(|n| define(&src, n))
        .collect::<Vec<_>>()
        .join("\n");
    let functions = [
        sysprx_function(&src, "sys_lwmutex_create"),
        sysprx_function(&src, "sys_lwmutex_trylock"),
    ]
    .join("\n");
    let s = Scratch::new(TMP, "lwmutex_semantics");
    let cpp = harness_with(
        &s,
        "lwmutex.cpp",
        &[
            ("/* LWM_DEFINES */", &defines),
            ("/* LWM_FUNCTIONS */", &functions),
        ],
    );
    let exe = Build::cxx().no_gc().path(cpp).build(&s.join("t"));
    Run::new(&exe).ok();
}

/// `sys_lwcond_t` is +0x00 the lwmutex EA, +0x04 the queue id.
#[test]
fn lwcond_layout() {
    let src = read("runtime/ppu/ppu_sysprx.cpp");
    let functions = [
        sysprx_function(&src, "sys_lwcond_create"),
        sysprx_function(&src, "sys_lwcond_wait"),
    ]
    .join("\n");
    let s = Scratch::new(TMP, "lwcond_layout");
    let cpp = harness_with(
        &s,
        "lwcond_layout.cpp",
        &[("/* LWCOND_FUNCTIONS */", &functions)],
    );
    let exe = Build::cxx().no_gc().path(cpp).build(&s.join("t"));
    Run::new(&exe).ok();
}

/// The `sys_spinlock` helpers on four-byte guest words.
#[cfg(unix)]
#[test]
fn spinlock_word_width() {
    let src = read("runtime/ppu/ppu_sysprx.cpp");
    let helpers = between(
        &src,
        "#define SPINLOCK_BE1",
        "extern \"C\" void ppu_sysprx_register",
    );
    let s = Scratch::new(TMP, "spinlock_word_width");
    let cpp = harness_with(
        &s,
        "spinlock_word_width.cpp",
        &[("/* SPINLOCK_HELPERS */", &helpers)],
    );
    let exe = Build::cxx()
        .opt("-O2")
        .no_gc()
        .inc(&["runtime/platform"])
        .path(cpp)
        .fixture()
        .build(&s.join("spinlock"));
    Run::new(&exe).timeout(10).ok();
}

/// lwarx/stwcx. from the Rust lifter against an ABA-prone Treiber stack. `old` builds the
/// pre-fix lwarx (load, then publish, nothing ordering them), the negative control.
#[cfg(unix)]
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
    let loader = read("runtime/ppu/ppu_loader.cpp");
    let line = |src: &str, start: &str| {
        let at = src
            .find(start)
            .unwrap_or_else(|| panic!("{start} not found"));
        src[at..at + src[at..].find('\n').expect("newline")].to_string()
    };
    let lit = |s: &str| regex::escape(s);
    let production = [
        line(&loader, "#define PPU_RESV_MAX"),
        line(&loader, "#define PPU_RESV_INVALID"),
        line(&loader, "static ppu_context* g_resv_ctxs["),
        line(&loader, "static volatile LONG g_resv_ctx_n"),
        line(&loader, "#define PPU_RESV_LOCKS"),
        line(&loader, "static volatile LONG g_resv_locks["),
        line(&loader, "static inline void ppu_resv_store_fence"),
        line(&loader, "static inline uint64_t resv_addr_load"),
        line(&loader, "static inline void resv_addr_break"),
        line(&loader, "uint8_t ppu_resv_line_g["),
        block(&loader, &lit("static inline int resv_line_marked(")),
        line(&loader, "static inline volatile LONG* resv_slot"),
        block(&loader, &lit("static inline void resv_lock(")),
        line(&loader, "static inline void resv_unlock("),
        block(&loader, &lit("static inline void ppu_resv_break(")),
        block(
            &loader,
            &lit("template <class T> static inline int resv_store_conditional("),
        ),
        block(&loader, &lit("extern \"C\" int ppu_stwcx32(")),
    ]
    .join("\n")
    .replace("extern \"C\" ", "");
    let publish = format!(
        "{}{}\n{}",
        between(
            HEADER_PREAMBLE,
            "/* XER[SO] as compares",
            "/* Lifted functions take"
        ),
        line(HEADER_PREAMBLE, "extern uint8_t ppu_resv_line_g["),
        block(
            HEADER_PREAMBLE,
            &lit("static inline void ppu_resv_publish(")
        )
    );
    let s = Scratch::new(
        TMP,
        if old {
            "ppu_resv_aba_old"
        } else {
            "ppu_resv_aba"
        },
    );
    let c = harness_with(
        &s,
        "ppu_resv_aba.cpp",
        &[
            ("/* PUBLISH */", &publish),
            ("/* PRODUCTION */", &production),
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
        .no_gc()
        .path(c)
        .build(&s.join("test"));
    Run::new(&exe).timeout(120).output()
}

#[cfg(unix)]
#[test]
fn ppu_resv_aba() {
    let o = resv_aba(false);
    assert!(o.status.success(), "{o:?}");
}

/// The negative control: the old lwarx must lose the race somewhere in the run.
#[cfg(unix)]
#[test]
#[ignore = "negative control for the ABA fixture; timing-dependent"]
fn ppu_resv_aba_old_lwarx_fails() {
    assert!(
        !resv_aba(true).status.success(),
        "found no ABA (window too narrow?)"
    );
}

/// The loader and the context-style HLE compile against the lifter's own
/// header preamble, with no errors (the old per-toolchain error-count baseline is gone: every
/// count in it was 0).
#[test]
fn ppu_scaffold_compiles() {
    let s = with_stub("ppu_scaffold");
    for src in ["runtime/ppu/ppu_loader.cpp", "runtime/ppu/ppu_sysprx.cpp"] {
        let r = Build::cxx()
            .std("c++20")
            .inc_path(s.path())
            .inc(&[
                "runtime/ppu",
                "runtime/spu",
                "runtime/memory",
                "runtime/syscalls",
                "runtime/platform",
                "libs/video",
            ])
            .src(&[src])
            .syntax_only();
        if let Err(e) = r {
            panic!("{src} no longer compiles against the lifter's header:\n{e}");
        }
    }
}

/// A `tests/syscalls/` driver over the C syscalls it includes or is linked with.
#[cfg(unix)]
fn syscall_fixture(name: &str, src: &[&str]) {
    let s = Scratch::new(TMP, name);
    let exe = Build::c()
        .arg(&["-D_GNU_SOURCE", "-UNDEBUG"])
        .inc(&["runtime", "runtime/syscalls"])
        .src(&[&format!("tests/syscalls/test_{name}.c")])
        .src(src)
        .fixture()
        .rust()
        .build(&s.join("test"));
    Run::new(&exe).cwd(s.path()).timeout(120).ok();
}

/// The raw file system calls on real files: open flags, seek, mkdir, unlink and rmdir codes,
/// readdir, descriptor limits and concurrency.
#[cfg(unix)]
#[test]
fn sys_fs() {
    syscall_fixture("sys_fs", &["runtime/syscalls/sys_fs.c"]);
}

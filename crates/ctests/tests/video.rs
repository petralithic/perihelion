//! Video fixtures: cellGcmSys's command walker, IO mappings and flips, the draw engine, the
//! live-draw sampler key and the Metal backend's checks on a real device.

use perihelion_compiler::tools::hle_nids;
use perihelion_ctests::{Build, Run, Scratch, block, harness, read};

const TMP: &str = env!("CARGO_TARGET_TMPDIR");

/// A `libs/video/tests` fixture that compiles cellGcmSys.c in.
#[cfg(unix)]
fn gcm(name: &str) -> (Scratch, std::path::PathBuf) {
    let s = Scratch::new(TMP, name);
    let exe = Build::c()
        .inc(&["libs/video"])
        .src(&[&format!("libs/video/tests/test_{name}.c")])
        .fixture()
        .rust()
        .build(&s.join("test"));
    (s, exe)
}

/// A `tests/` fixture that includes cellGcmSys.c (IO address translation).
#[cfg(unix)]
fn gcm_io(name: &str, args: &[&str]) {
    let s = Scratch::new(TMP, name);
    let exe = Build::c()
        .arg(&["-D_GNU_SOURCE"])
        .arg(args)
        .src(&[&format!("tests/test_{name}.c")])
        .fixture()
        .rust()
        .build(&s.join("test"));
    Run::new(&exe).ok();
}

/// The flip status against a late flip completion.
#[cfg(unix)]
#[test]
#[ignore = "the fixture includes ../rsx_tiling.c, which the video port moved to Rust"]
fn gcm_flip_status() {
    let (_s, exe) = gcm("gcm_flip_status");
    Run::new(&exe).ok();
}

/// A flip in the command stream: the label wait goes into the context and the flip completes
/// when the drain reaches it.
#[cfg(unix)]
#[test]
#[ignore = "the fixture includes ../rsx_tiling.c, which the video port moved to Rust"]
fn gcm_flip_stream() {
    let (_s, exe) = gcm("gcm_flip_stream");
    Run::new(&exe).timeout(30).ok();
}

/// The control register's get follows the walker across a JUMP.
#[cfg(unix)]
#[test]
#[ignore = "the fixture includes ../rsx_tiling.c, which the video port moved to Rust"]
fn gcm_get_on_jump() {
    let (_s, exe) = gcm("gcm_get_on_jump");
    Run::new(&exe).timeout(30).ok();
}

/// The get is past a semaphore RELEASE when its label lands; `GCM_GET_EQ_PUT=1` keeps its own.
#[cfg(unix)]
#[test]
#[ignore = "the fixture includes ../rsx_tiling.c, which the video port moved to Rust"]
fn gcm_get_on_release() {
    let (_s, exe) = gcm("gcm_get_on_release");
    Run::new(&exe).timeout(30).ok();
    Run::new(&exe)
        .arg("eq-put")
        .env("GCM_GET_EQ_PUT", "1")
        .timeout(30)
        .ok();
}

/// The walker hands `rsx_state` only the methods that matter without a vtable backend, every
/// method under `RSX_TRACE`.
#[cfg(unix)]
#[test]
#[ignore = "the fixture includes ../rsx_tiling.c, which the video port moved to Rust"]
fn gcm_legacy_state_filter() {
    let (_s, exe) = gcm("gcm_legacy_state_filter");
    Run::new(&exe).timeout(30).ok();
    Run::new(&exe).arg("trace").timeout(30).ok();
}

/// NOP runs are passed over at once, in order, stopping at put and at an IO page end.
#[cfg(unix)]
#[test]
#[ignore = "the fixture includes ../rsx_tiling.c, which the video port moved to Rust"]
fn gcm_nop_runs() {
    let (_s, exe) = gcm("gcm_nop_runs");
    Run::new(&exe).timeout(30).ok();
}

/// A self-JUMP park the walker left is forgotten, so the same put starts a new grace.
#[cfg(unix)]
#[test]
#[ignore = "the fixture includes ../rsx_tiling.c, which the video port moved to Rust"]
fn gcm_park_reuse() {
    let (_s, exe) = gcm("gcm_park_reuse");
    Run::new(&exe).timeout(30).ok();
}

/// A FIFO resync replays the label releases it skips.
#[cfg(unix)]
#[test]
#[ignore = "the fixture includes ../rsx_tiling.c, which the video port moved to Rust"]
fn gcm_resync_labels() {
    let (_s, exe) = gcm("gcm_resync_labels");
    Run::new(&exe).timeout(30).ok();
}

/// `RSX_WALKER_PROF`: armed only when set, bounded by `RSX_WALKER_PROF_SECONDS`, one sample a
/// line.
#[cfg(unix)]
#[test]
#[ignore = "the fixture includes ../rsx_tiling.c, which the video port moved to Rust"]
fn gcm_walker_prof() {
    let (s, exe) = gcm("gcm_walker_prof");
    Run::new(&exe).arg("off").arg(s.join("off.txt")).ok();
    Run::new(&exe)
        .arg("on")
        .arg(s.join("on.txt"))
        .env("RSX_WALKER_PROF", s.join("on.txt"))
        .env("RSX_WALKER_PROF_SECONDS", "1")
        .ok();
}

/// The bounded EA-to-IO lookup behind the SPU PUT hook agrees with a full-table walk.
#[cfg(unix)]
#[test]
fn gcm_ea2io_range() {
    gcm_io("gcm_ea2io_range", &[]);
}

/// cellGcmMapMainMemory's IO allocation: first fit, nothing mapped before Init.
#[cfg(unix)]
#[test]
fn gcm_io_alloc() {
    gcm_io("gcm_io_alloc", &[]);
}

/// Strict IO mapping through the real tables and translators, and its registration.
#[test]
fn gcm_map_flags() {
    let name = "cellGcmMapEaIoAddressWithFlags";
    assert_eq!(hle_nids::compute_nid(name), 0x626E_8518);
    assert!(
        hle_nids::scan(&read("libs/video/cellGcmSys.c")).contains(&(0x626E_8518, name.into())),
        "missing flagged IO mapping registration"
    );
    // A small table: the capacity check fills every slot with 1 MB maps, and the default of
    // 512 would run past the 256 MB aperture.
    #[cfg(unix)]
    gcm_io("gcm_map_flags", &["-DCELL_GCM_MAX_IO_MAPPINGS=16"]);
}

/// The IO mapping table (the real functions cut out of cellGcmSys.c over a stub guest
/// memory): many mappings, no leak on refusal, no slot reuse, and the guest's copy of the
/// offset tables follows maps and unmaps.
#[cfg(unix)]
#[test]
fn gcm_io_mappings() {
    let src = read("libs/video/cellGcmSys.c");
    let hdr = read("libs/video/cellGcmSys.h");
    let num = |text: &str, name: &str| {
        let line = perihelion_ctests::define(text, name);
        line.split_whitespace().nth(2).expect("value").to_string()
    };
    let parts: Vec<String> = [
        r"static void gcm_mirror_offset_entry\(u32 ea_page, u32 io_page\)",
        r"static void populate_offset_table\(u32 ea, u32 io, u32 size\)",
        r"static void clear_offset_table\(u32 ea, u32 io, u32 size\)",
        r"static IoMapping\* find_mapping_by_io\(u32 io\)",
        r"static IoMapping\* find_free_mapping\(void\)",
        r"static u32 gcm_io_alloc\(u32 size\)\n\{",
        r"s32 cellGcmMapMainMemory\(u32 ea, u32 size, u32\* offset\)",
        r"s32 cellGcmUnmapIoAddress\(u32 io\)",
        r"void cellGcm_syscall_iomap\(u32 ea, u32 io, u32 size\)",
    ]
    .iter()
    .map(|p| block(&src, p))
    .collect();
    let text = std::fs::read_to_string(harness("gcm_io_mappings.c"))
        .expect("harness")
        .replace(
            "GCM_MAX_IO_MAPPINGS_VALUE",
            &num(&hdr, "CELL_GCM_MAX_IO_MAPPINGS"),
        )
        .replace("GCM_IO_PAGES_VALUE", &num(&src, "GCM_IO_PAGES"))
        .replace("/* GCM_IO_FUNCTIONS */", &parts.join("\n"));
    let s = Scratch::new(TMP, "gcm_io_mappings");
    let c = s.write("io.c", text);
    let exe = Build::c().no_gc().path(c).build(&s.join("io"));
    Run::new(&exe).timeout(10).ok();
}

/// The neutral draw engine's regressions, immediate vertices among them.
#[cfg(unix)]
#[test]
#[ignore = "the fixture includes ../rsx_tiling.c, which the video port moved to Rust"]
fn rsx_draw_engine() {
    let s = Scratch::new(TMP, "rsx_draw_engine");
    let exe = Build::c()
        .opt("-O0")
        .no_gc()
        .inc(&["libs/video"])
        .src(&[
            "libs/video/tests/test_rsx_draw_engine.c",
            "libs/video/rsx_draw_engine.c",
            "libs/video/rsx_dispatch.c",
        ])
        .fixture()
        .rust()
        .build(&s.join("test_rsx_draw_engine"));
    Run::new(&exe).cwd(&perihelion_ctests::ps3recomp()).ok();
}

/// Every method outside cellGcmSys.c's `gcm_legacy_method_has_effect` acts only on the
/// `rsx_state` it is handed; the set is read from cellGcmSys.c.
#[cfg(unix)]
#[test]
fn rsx_legacy_effect_methods() {
    let src = read("libs/video/cellGcmSys.c");
    let body = block(
        &src,
        r"static int gcm_legacy_method_has_effect\(u32 m\)\s*\{",
    );
    let re = regex::Regex::new(r"case\s+0x([0-9A-Fa-f]+)u?\s*:").expect("pattern");
    let methods: Vec<&str> = re
        .captures_iter(&body)
        .map(|c| c.get(1).expect("method").as_str())
        .collect();
    assert!(
        !methods.is_empty(),
        "gcm_legacy_method_has_effect has no cases"
    );
    let s = Scratch::new(TMP, "rsx_legacy_effect_methods");
    let exe = Build::c()
        .no_gc()
        .inc(&["libs/video"])
        .src(&[
            "libs/video/tests/test_rsx_legacy_effect_methods.c",
            "libs/video/rsx_commands.c",
        ])
        .fixture()
        .rust()
        .build(&s.join("test"));
    Run::new(&exe).args(&methods).ok();
}

//! Video fixtures: the draw engine.

use perihelion_ctests::{Build, Run, Scratch};

const TMP: &str = env!("CARGO_TARGET_TMPDIR");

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
        ])
        .fixture()
        .rust()
        .build(&s.join("test_rsx_draw_engine"));
    Run::new(&exe).cwd(&perihelion_ctests::ps3recomp()).ok();
}

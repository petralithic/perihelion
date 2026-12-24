//! Builds ps3recomp's SPU runtime (the channels, the MFC engine, the lock lines and what they
//! link against) the way the game builds it (`-O3 -fwrapv`), for the replay to drive.

use std::path::PathBuf;

fn main() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../ps3recomp");
    let files = [
        "runtime/spu/spu_channels.c",
        "runtime/spu/spu_drain.c",
        "runtime/spu/spu_coherency.c",
        "runtime/spu/spu_workload.c",
        "runtime/spu/spurs_policy.c",
        "runtime/spu/spu_tsp_weak.c",
        "runtime/spu/spurs_policy_blob_weak.c",
        "runtime/spu/spu_interp.c",
        "runtime/syscalls/spu_fallback.c",
        "runtime/syscalls/sdk_version_weak.c",
    ];
    println!(
        "cargo:rerun-if-changed={}",
        root.join("runtime/spu").display()
    );
    for f in &files {
        println!("cargo:rerun-if-changed={}", root.join(f).display());
    }
    cc::Build::new()
        .std("gnu17")
        .warnings(false)
        .opt_level(3)
        .flag("-fwrapv")
        .include(root.join("include"))
        .include(root.join("runtime/spu"))
        .include(root.join("runtime/platform"))
        .files(files.iter().map(|f| root.join(f)))
        .compile("spu_runtime");
}

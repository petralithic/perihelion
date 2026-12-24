//! `rt-spirv OUT_DIR`: the ray tracing core's offline SPIR-V build. Every compute entry
//! point (`perihelion_rt::effects::ENTRIES`) for both traversal backends:
//!
//! - `PH_RT_SW` (software traversal) with glslangValidator, `-g0`;
//! - `PH_RT_RQ` (`VK_KHR_ray_query`) with Slang's `slangc` (glslang's HLSL front end has no
//!   `RayQuery`), SPIR-V 1.4.
//!
//! - native Vulkan's world kernels (`ph_rt_world_vk.slang`, `perihelion_rt::world::VK_SOURCE`),
//!   one module an entry, with `slangc`, writing `ph_rt_world_vk.ENTRY.spv`.
//!
//! Each module is checked with `spirv-val` (Vulkan 1.2). Writes `NAME.ENTRY.{sw,rq}.spv`;
//! the binaries are build output, not sources. Exits 1 on the first failure.

use std::path::{Path, PathBuf};
use std::process::Command;

use perihelion_rt::effects::{ENTRIES, compute_source};

fn run(cmd: &mut Command) -> Result<(), String> {
    let o = cmd.output().map_err(|e| format!("{cmd:?}: {e}"))?;
    if o.status.success() {
        Ok(())
    } else {
        Err(format!(
            "{cmd:?}:\n{}{}",
            String::from_utf8_lossy(&o.stdout),
            String::from_utf8_lossy(&o.stderr)
        ))
    }
}

/// Builds and validates every entry into `out`; returns the modules written.
fn build(out: &Path) -> Result<Vec<PathBuf>, String> {
    std::fs::create_dir_all(out).map_err(|e| e.to_string())?;
    let mut done = Vec::new();
    for (file, entries) in ENTRIES {
        let stem = file.trim_end_matches(".hlsl");
        for entry in *entries {
            for (tag, define) in [("sw", "PH_RT_SW"), ("rq", "PH_RT_RQ")] {
                let src = compute_source(file, entry, &[define]).ok_or("unknown shader")?;
                let hlsl = out.join(format!("{stem}.{entry}.{tag}.hlsl"));
                let spv = out.join(format!("{stem}.{entry}.{tag}.spv"));
                std::fs::write(&hlsl, src).map_err(|e| e.to_string())?;
                if tag == "sw" {
                    run(Command::new("glslangValidator")
                        .args(["-V", "-D", "-S", "comp", "-e", "main"])
                        .args(["--target-env", "vulkan1.2", "-g0", "-o"])
                        .arg(&spv)
                        .arg(&hlsl))?;
                } else {
                    run(Command::new("slangc")
                        .arg(&hlsl)
                        .args(["-entry", "main", "-stage", "compute", "-target", "spirv"])
                        .args(["-profile", "spirv_1_4+spvRayQueryKHR", "-o"])
                        .arg(&spv))?;
                }
                let _ = std::fs::remove_file(&hlsl);
                run(Command::new("spirv-val")
                    .args(["--target-env", "vulkan1.2"])
                    .arg(&spv))?;
                done.push(spv);
            }
        }
    }
    // Native Vulkan's world kernels: Slang only (buffer device addresses), one module an entry.
    let src = out.join("ph_rt_world_vk.slang");
    std::fs::write(&src, perihelion_rt::world::VK_SOURCE).map_err(|e| e.to_string())?;
    for entry in perihelion_rt::world::VK_ENTRIES {
        let spv = out.join(format!("ph_rt_world_vk.{entry}.spv"));
        run(Command::new("slangc")
            .arg(&src)
            .args(["-entry", entry, "-stage", "compute", "-target", "spirv"])
            .args(["-profile", "spirv_1_4", "-o"])
            .arg(&spv))?;
        run(Command::new("spirv-val")
            .args(["--target-env", "vulkan1.2"])
            .arg(&spv))?;
        done.push(spv);
    }
    let _ = std::fs::remove_file(&src);
    Ok(done)
}

fn main() {
    let Some(out) = std::env::args().nth(1) else {
        eprintln!("usage: rt-spirv OUT_DIR");
        std::process::exit(2);
    };
    match build(Path::new(&out)) {
        Ok(v) => println!("rt-spirv: {} modules built and valid in {out}", v.len()),
        Err(e) => {
            eprintln!("rt-spirv: {e}");
            std::process::exit(1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every entry builds for both backends and passes spirv-val. Needs glslangValidator,
    /// slangc and spirv-val on the path (Brewfile: glslang, spirv-tools; Slang from its
    /// release, see docs/raytracing-core.md).
    #[test]
    fn every_entry_builds_and_validates() {
        let out = std::env::temp_dir().join(format!("rt-spirv-test-{}", std::process::id()));
        let r = build(&out);
        let _ = std::fs::remove_dir_all(&out);
        let v = r.unwrap();
        let n: usize = ENTRIES.iter().map(|(_, e)| e.len()).sum();
        assert_eq!(v.len(), n * 2 + perihelion_rt::world::VK_ENTRIES.len());
    }
}

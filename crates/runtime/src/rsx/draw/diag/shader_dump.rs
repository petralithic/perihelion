//! `RSX_ENGINE_SHADER_DUMP=<dir>`: each new pipeline's programs as `pipe<handle>.vs.hlsl` and
//! `.ps.hlsl`, by the handles the pass dump names, and a guest fragment program's own bytes as
//! `.fp.bin` with its address and hash in `.fp.txt`. A pipeline that failed has no handle: those
//! are `failed<n>`.

use std::path::Path;
use std::sync::atomic::{AtomicU32, Ordering::Relaxed};

/// A guest fragment program.
pub struct Fragment<'a> {
    pub code: &'a [u8],
    pub location: u32,
    pub offset: u32,
    pub control: u32,
    /// The hash `RSX_FP_DEBUG` takes.
    pub hash: u64,
}

/// `failed` counts the pipelines without a handle.
pub fn write(
    dir: &Path,
    failed: &AtomicU32,
    handle: u32,
    vs: &[u8],
    ps: &[u8],
    fp: Option<&Fragment>,
) -> std::io::Result<()> {
    let name = if handle == 0 {
        format!("failed{}", failed.fetch_add(1, Relaxed))
    } else {
        format!("pipe{handle}")
    };
    let put =
        |suffix: &str, bytes: &[u8]| std::fs::write(dir.join(format!("{name}.{suffix}")), bytes);
    put("vs.hlsl", vs)?;
    put("ps.hlsl", ps)?;
    if let Some(fp) = fp {
        put("fp.bin", fp.code)?;
        let about = format!(
            "location {} offset 0x{:08X} size {} ctrl 0x{:08X}\nfp {:016x}\n",
            fp.location,
            fp.offset,
            fp.code.len(),
            fp.control,
            fp.hash
        );
        put("fp.txt", about.as_bytes())?;
    }
    Ok(())
}

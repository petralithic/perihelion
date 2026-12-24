//! ppu-emit REQUEST.json: the PPU lifter's output stage (perihelion_compiler::ppu::emit) for
//! ps3recomp's `tools/ppu_lifter.py`, which writes the request and reads back `out`.
//!
//! The request is `{"op": OP, "lift": {...}, "out": PATH, ...}` with OP one of
//! - `header`: the header text to `out`;
//! - `source`: the single-file source text to `out`;
//! - `preamble`: the source preamble lines, as a JSON list, to `out`;
//! - `files`: the chunked sources written to `out_dir` (`base`, `ext`, `max_lines`,
//!   `chunks`), the list of their paths as JSON to `out`.

use perihelion_compiler::ppu::emit::Lift;
use serde::Deserialize;
use std::path::PathBuf;
use std::process::ExitCode;

#[derive(Deserialize)]
struct Request {
    op: String,
    lift: Lift,
    out: PathBuf,
    #[serde(default)]
    out_dir: PathBuf,
    #[serde(default)]
    base: String,
    #[serde(default)]
    ext: String,
    #[serde(default)]
    max_lines: usize,
    #[serde(default)]
    chunks: usize,
}

fn run() -> Result<(), String> {
    let path = std::env::args()
        .nth(1)
        .ok_or("usage: ppu-emit REQUEST.json")?;
    // Parsed as it is read: holding the whole request (every lifted body, about 2.5 GB on a
    // whole game) as bytes beside the parsed copy doubled the peak.
    let file = std::fs::File::open(&path).map_err(|e| format!("{path}: {e}"))?;
    let req: Request = serde_json::from_reader(std::io::BufReader::with_capacity(1 << 20, file))
        .map_err(|e| format!("{path}: {e}"))?;
    let out = match req.op.as_str() {
        "header" => req.lift.header(),
        "source" => req.lift.source().map_err(|e| format!("source: {e}"))?,
        "preamble" => serde_json::to_string(&req.lift.preamble_lines()).unwrap(),
        "files" => {
            let paths = req
                .lift
                .write_source_files(&req.out_dir, &req.base, &req.ext, req.max_lines, req.chunks)
                .map_err(|e| format!("{}: {e}", req.out_dir.display()))?;
            let paths: Vec<String> = paths.iter().map(|p| p.to_string_lossy().into()).collect();
            serde_json::to_string(&paths).unwrap()
        }
        op => return Err(format!("ppu-emit: unknown op {op}")),
    };
    std::fs::write(&req.out, out).map_err(|e| format!("{}: {e}", req.out.display()))
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("{e}");
            ExitCode::FAILURE
        }
    }
}

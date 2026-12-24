//! shader-keys: makes and checks a game's shader key list (perihelion-runtime's
//! `rsx::shader_keys`), the list that lets a first play compile its pipelines before they are
//! drawn without shipping the game's shader programs.
//!
//! ```text
//! shader-keys build -o OUT --programs FILE... --pipelines FILE...
//! shader-keys show KEYS
//! shader-keys check KEYS CAPTURE_DIR
//! ```
//!
//! `build` reads program lists (`RSX_PROGRAM_LIST`, `program-list.bin`) and pipeline lists
//! (`RSX_PIPELINE_LIST`, `pipeline-list.bin`) recorded by warm runs, and writes the key list:
//! hashes, fingerprints and lengths of the programs, each pair's inputs and recorded SPIR-V
//! names, and the variants built from them. No program bytes. The inputs are the game's data
//! and stay where they were recorded; the output can ship.
//!
//! `check` runs the same scan the runtime runs over a GPU capture's starting memory
//! (`RSX_CAPTURE`'s `base.bin`): how many listed programs and pairs it finds, and how long the
//! scan takes. Exit 0 done, 1 failed, 2 bad arguments.

use perihelion_runtime::rsx::capfile;
use perihelion_runtime::rsx::shader_keys::{Found, Index, List, ready_pairs, scan_block};
use std::path::Path;
use std::process::ExitCode;
use std::time::Instant;

fn usage() -> ExitCode {
    eprintln!(
        "usage: shader-keys build -o OUT --programs FILE... --pipelines FILE...\n       shader-keys show KEYS\n       shader-keys check KEYS CAPTURE_DIR"
    );
    ExitCode::from(2)
}

fn read(p: &str) -> Result<Vec<u8>, String> {
    std::fs::read(p).map_err(|e| format!("{p}: {e}"))
}

fn build(args: &[String]) -> Result<(), String> {
    let (mut out, mut progs, mut pipes) = (None, Vec::new(), Vec::new());
    let mut into: Option<&mut Vec<Vec<u8>>> = None;
    let mut it = args.iter();
    while let Some(a) = it.next() {
        match a.as_str() {
            "-o" => out = it.next().cloned(),
            "--programs" => into = Some(&mut progs),
            "--pipelines" => into = Some(&mut pipes),
            f => into
                .as_deref_mut()
                .ok_or("a file before --programs or --pipelines")?
                .push(read(f)?),
        }
    }
    let out = out.ok_or("no -o")?;
    let p: Vec<&[u8]> = progs.iter().map(Vec::as_slice).collect();
    let q: Vec<&[u8]> = pipes.iter().map(Vec::as_slice).collect();
    let l = List::build(&p, &q)?;
    std::fs::write(&out, l.write()).map_err(|e| format!("{out}: {e}"))?;
    show(&l);
    Ok(())
}

fn show(l: &List) {
    let fixed = l.pairs.iter().filter(|p| p.vp == u32::MAX).count();
    println!(
        "{} vertex programs, {} fragment programs, {} pairs ({fixed} built-in), {} variants; records {} and {} bytes; {} bytes in all",
        l.vps.len(),
        l.fps.len(),
        l.pairs.len(),
        l.vdesc_count(),
        l.inputs_bytes,
        l.vdesc_bytes,
        l.write().len()
    );
}

fn check(keys: &str, cap: &str) -> Result<(), String> {
    let l = List::parse(&read(keys)?)?;
    let b = read(&Path::new(cap).join("base.bin").to_string_lossy())?;
    let base = capfile::parse_base(&b).map_err(|e| e.to_string())?;
    let ix = Index::new(&l);
    let mut found = Found::new(&l);
    let t = Instant::now();
    let mut bytes = 0usize;
    for (_, m) in &base.mem {
        bytes += m.len();
        scan_block(&l, &ix, &mut found, m, m.len());
    }
    let ms = t.elapsed().as_secs_f64() * 1e3;
    let (v, f) = found.counts();
    println!(
        "scanned {} MB in {ms:.0} ms: {v} of {} vertex and {f} of {} fragment programs, {} of {} pairs",
        bytes >> 20,
        l.vps.len(),
        l.fps.len(),
        ready_pairs(&l, &found).len(),
        l.pairs.len()
    );
    Ok(())
}

fn main() -> ExitCode {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let r = match a.first().map(String::as_str) {
        Some("build") => build(&a[1..]),
        Some("show") if a.len() == 2 => read(&a[1]).and_then(|b| List::parse(&b)).map(|l| show(&l)),
        Some("check") if a.len() == 3 => check(&a[1], &a[2]),
        _ => return usage(),
    };
    match r {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("shader-keys: {e}");
            ExitCode::FAILURE
        }
    }
}

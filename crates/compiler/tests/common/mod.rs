//! Compile a generated C or C++ file with the host compiler and run it.
//!
//! The compiler is `$CC`/`$CXX`, else `cc`/`c++`. Files and binaries go under Cargo's
//! per-target scratch directory, one directory per test, and are rebuilt on every run.

#![allow(dead_code, reason = "each test binary uses part of the helper")]

use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

/// The ps3recomp tree beside this crate.
#[must_use]
pub fn ps3recomp() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../ps3recomp")
}

/// What a run printed and how it ended.
pub struct Run {
    pub code: Option<i32>,
    pub stdout: String,
    pub stderr: String,
}

/// Writes `src` as `name`.c or `name`.cpp (by `cxx`), compiles it with `flags`, runs it with
/// a 60 s limit and returns the run. Panics with the compiler's output when it does not build.
#[must_use]
pub fn compile_run(name: &str, cxx: bool, src: &str, flags: &[&str]) -> Run {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(name);
    std::fs::create_dir_all(&dir).expect("scratch dir");
    let file = dir.join(if cxx { "t.cpp" } else { "t.c" });
    let exe = dir.join(if cfg!(windows) { "t.exe" } else { "t" });
    std::fs::write(&file, src).expect("write source");
    let (var, default) = if cxx { ("CXX", "c++") } else { ("CC", "cc") };
    let compiler = std::env::var(var).unwrap_or_else(|_| default.into());
    let built = Command::new(&compiler)
        .args(flags)
        .arg("-o")
        .arg(&exe)
        .arg(&file)
        .output()
        .unwrap_or_else(|e| panic!("{compiler}: {e}"));
    assert!(
        built.status.success(),
        "{name}: the generated {} does not compile ({}):\n{}",
        file.display(),
        compiler,
        String::from_utf8_lossy(&built.stderr)
    );
    let mut child = Command::new(&exe)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("run");
    // Drain the pipes on threads so a chatty binary can't block on a full pipe.
    let mut out = child.stdout.take().expect("stdout");
    let mut err = child.stderr.take().expect("stderr");
    let o = std::thread::spawn(move || {
        let mut s = String::new();
        std::io::Read::read_to_string(&mut out, &mut s).ok();
        s
    });
    let e = std::thread::spawn(move || {
        let mut s = String::new();
        std::io::Read::read_to_string(&mut err, &mut s).ok();
        s
    });
    let start = Instant::now();
    let status = loop {
        if let Some(s) = child.try_wait().expect("wait") {
            break s;
        }
        if start.elapsed() > Duration::from_secs(60) {
            child.kill().ok();
            panic!("{name}: still running after 60 s");
        }
        std::thread::sleep(Duration::from_millis(5));
    };
    Run {
        code: status.code(),
        stdout: o.join().unwrap_or_default(),
        stderr: e.join().unwrap_or_default(),
    }
}

/// A seeded xorshift64*, so the random vectors are the same on every run.
pub struct Rng(u64);

impl Rng {
    #[must_use]
    pub const fn new(seed: u64) -> Self {
        Self(seed | 1)
    }

    pub const fn next_u64(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    pub fn bytes16(&mut self) -> [u8; 16] {
        let mut b = [0; 16];
        b[..8].copy_from_slice(&self.next_u64().to_le_bytes());
        b[8..].copy_from_slice(&self.next_u64().to_le_bytes());
        b
    }
}

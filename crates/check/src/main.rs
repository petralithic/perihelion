//! Every static check of a change in one command, with a line for each:
//!
//! ```text
//! cargo run -q -p perihelion-check -- [-p CRATE]... [--only LIST] [--root DIR] [--base REF]
//! ```
//!
//! Format; clippy with warnings as errors for this machine, Windows, Linux and Android; and the
//! syntax of the C and C++ files changed since `--base`. Nothing is linked and nothing runs, so
//! this passes for code that has never worked: tests are separate.
//!
//! - `-p`: the crates to lint. Without it, Perihelion's four main ones here and the runtime for
//!   the other platforms.
//! - `--only`: a comma-separated part of `fmt,host,windows,linux,android,c`.
//! - `--root`: another workspace, such as an Aphelion checkout (then `-p` is needed).
//! - `--base`: what the C files are compared with, `origin/main` if not given.
//!
//! The full output of each is in `target/check/NAME.txt`. A check whose tools are missing counts
//! as failed unless `--only` leaves it out: a platform that wasn't looked at isn't a pass.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};
use std::time::Instant;
use std::{env, fs};

const ALL: [&str; 6] = ["fmt", "host", "windows", "linux", "android", "c"];
const HERE: [&str; 4] = [
    "perihelion-runtime",
    "perihelion-ctests",
    "perihelion-compiler",
    "perihelion-gpu-replay",
];
const ELSEWHERE: [&str; 1] = ["perihelion-runtime"];
/// Problems shown for a failed check.
const SHOWN: usize = 10;

struct Args {
    crates: Vec<String>,
    only: Vec<String>,
    root: PathBuf,
    base: String,
}

fn parse(args: impl Iterator<Item = String>) -> Result<Args, String> {
    let mut out = Args {
        crates: Vec::new(),
        only: ALL.map(String::from).to_vec(),
        root: PathBuf::from("."),
        base: "origin/main".into(),
    };
    let mut args = args;
    let mut rooted = false;
    while let Some(a) = args.next() {
        let mut value = || args.next().ok_or_else(|| format!("{a} needs a value"));
        match a.as_str() {
            "-p" => out.crates.push(value()?),
            "--only" => out.only = value()?.split(',').map(String::from).collect(),
            "--root" => {
                out.root = value()?.into();
                rooted = true;
            }
            "--base" => out.base = value()?,
            _ => return Err(format!("unknown argument {a}")),
        }
    }
    if let Some(bad) = out.only.iter().find(|n| !ALL.contains(&n.as_str())) {
        return Err(format!("--only: no check {bad:?}, only {}", ALL.join(",")));
    }
    if rooted && out.crates.is_empty() {
        return Err("--root needs the crates to lint (-p)".into());
    }
    Ok(out)
}

/// The Android NDK: `ANDROID_NDK_HOME`, else the newest one installed.
fn ndk() -> Option<PathBuf> {
    if let Some(p) = env::var_os("ANDROID_NDK_HOME") {
        return Some(p.into());
    }
    let sdk = env::var_os("ANDROID_HOME").map_or_else(
        || env::home_dir().map(|h| h.join("Library/Android/sdk")),
        |p| Some(p.into()),
    )?;
    let version = |p: &PathBuf| -> Vec<u32> {
        let name = p.file_name().unwrap_or_default().to_string_lossy();
        name.split('.').filter_map(|n| n.parse().ok()).collect()
    };
    fs::read_dir(sdk.join("ndk"))
        .ok()?
        .flatten()
        .map(|e| e.path())
        .max_by_key(version)
}

/// The clippy command for `check`, or why it can't be run.
fn clippy(check: &str, crates: &[String]) -> Result<Command, String> {
    let host = check == "host";
    let mut c = Command::new(if matches!(check, "windows" | "linux") {
        "cargo-zigbuild"
    } else {
        "cargo"
    });
    c.args(["clippy", "--message-format", "short"]);
    if crates.is_empty() {
        let own: &[&str] = if host { &HERE } else { &ELSEWHERE };
        c.args(own.iter().flat_map(|n| ["-p", n]));
    } else {
        c.args(crates.iter().flat_map(|n| ["-p", n.as_str()]));
    }
    match check {
        "windows" => c.args(["--all-targets", "--target", "x86_64-pc-windows-gnu"]),
        "linux" => c.args(["--all-targets", "--target", "x86_64-unknown-linux-gnu"]),
        "android" => {
            let ndk = ndk().ok_or("no Android NDK (ANDROID_NDK_HOME)")?;
            let bin = fs::read_dir(ndk.join("toolchains/llvm/prebuilt"))
                .ok()
                .and_then(|mut d| d.next()?.ok())
                .ok_or_else(|| format!("no compiler in {}", ndk.display()))?
                .path()
                .join("bin");
            c.env(
                "CC_aarch64_linux_android",
                bin.join("aarch64-linux-android30-clang"),
            )
            .env("AR_aarch64_linux_android", bin.join("llvm-ar"))
            .env("ANDROID_NDK_HOME", ndk)
            .args(["--lib", "--target", "aarch64-linux-android"])
        }
        _ => c.arg("--all-targets"),
    };
    c.args(["--", "-D", "warnings"]);
    Ok(c)
}

/// The C and C++ files changed since `base`, committed or not, from `root`.
fn changed_c(root: &Path, base: &str) -> Result<Vec<String>, String> {
    let git = |args: &[&str]| -> Result<String, String> {
        let out = Command::new("git").arg("-C").arg(root).args(args).output();
        let out = out.map_err(|e| format!("git: {e}"))?;
        if out.status.success() {
            Ok(String::from_utf8_lossy(&out.stdout).into_owned())
        } else {
            Err(String::from_utf8_lossy(&out.stderr).trim().to_owned())
        }
    };
    let from = git(&["merge-base", base, "HEAD"])?;
    let mut names = git(&["diff", "--name-only", "--diff-filter=d", from.trim()])?;
    names += &git(&["ls-files", "--others", "--exclude-standard"])?;
    let c = |n: &&str| {
        let ext = Path::new(n).extension().and_then(|e| e.to_str());
        n.starts_with("ps3recomp/") && matches!(ext, Some("c" | "cpp"))
    };
    Ok(names.lines().filter(c).map(String::from).collect())
}

/// What the lifter writes for each game that a test includes, by the name it has there: the start
/// of its header, and what follows its function table.
const LIFTED: [(&str, &str); 2] = [
    (
        "crates/compiler/src/ppu/lift/header_preamble.h",
        "ppu_recomp.h",
    ),
    ("crates/compiler/src/ppu/lift/program.h", "ppu_program.h"),
];

fn syntax(root: &Path, file: &str, include: &Path) -> Command {
    let cpp = Path::new(file).extension().is_some_and(|e| e == "cpp");
    let mut c = Command::new(if cpp { "clang++" } else { "clang" });
    c.current_dir(root.join("ps3recomp"))
        .arg(if cpp { "-std=c++20" } else { "-std=gnu11" })
        .args(["-fsyntax-only", "-Wall", "-Werror", "-I.", "-Iinclude"])
        .args([
            "-Ilibs/video",
            "-Iruntime",
            "-Iruntime/spu",
            "-Iruntime/ppu",
        ])
        .args([
            "-Iruntime/memory",
            "-Iruntime/syscalls",
            "-Iruntime/platform",
        ])
        .arg("-I")
        .arg(include)
        .arg(file.trim_start_matches("ps3recomp/"));
    c
}

/// A folder with [`LIFTED`], as an absolute path: clang runs in another folder. Not `canonicalize`,
/// whose `\\?\C:\` paths on Windows clang finds no header in.
fn lifted_headers(root: &Path) -> Result<PathBuf, String> {
    let dir = root.join("target/check/include");
    fs::create_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    for (from, to) in LIFTED {
        fs::copy(root.join(from), dir.join(to)).map_err(|e| format!("{from}: {e}"))?;
    }
    std::path::absolute(&dir).map_err(|e| format!("{}: {e}", dir.display()))
}

/// Runs `c`: whether it passed, and all it printed.
fn run(c: &mut Command) -> (bool, String) {
    match c.output() {
        Ok(o) => {
            let text = [o.stdout, o.stderr].concat();
            (o.status.success(), String::from_utf8_lossy(&text).into())
        }
        Err(e) => (
            false,
            format!("error: {} didn't start: {e}", c.get_program().display()),
        ),
    }
}

/// The problems in a check's output, each once, in order.
fn problems(text: &str) -> Vec<&str> {
    let mut seen = BTreeSet::new();
    let bad = |l: &&str| l.contains("error") || l.contains("warning:") || l.starts_with("Diff in ");
    let sum = |l: &&str| !l.contains("could not compile") && !l.contains("generated");
    let lines = text.lines().map(str::trim).filter(bad).filter(sum);
    lines.filter(|l| seen.insert(*l)).collect()
}

fn check(name: &str, a: &Args) -> (bool, String, String) {
    let one = |c: Result<Command, String>| match c {
        Ok(mut c) => run(c.current_dir(&a.root)),
        Err(why) => (false, format!("error: not checked: {why}")),
    };
    let (ok, text) = match name {
        "fmt" => {
            let mut c = Command::new("cargo");
            c.args(["fmt", "--all", "--check"]);
            one(Ok(c))
        }
        "c" => match changed_c(&a.root, &a.base) {
            Ok(files) => {
                let mut all = (true, String::new());
                let include = match lifted_headers(&a.root) {
                    Ok(dir) => dir,
                    Err(why) => {
                        return (false, format!("error: not checked: {why}"), String::new());
                    }
                };
                for f in &files {
                    let (ok, text) = run(&mut syntax(&a.root, f, &include));
                    all.0 &= ok;
                    all.1 += &text;
                }
                return (all.0, all.1, format!(", {} changed files", files.len()));
            }
            Err(why) => (false, format!("error: not checked: {why}")),
        },
        _ => one(clippy(name, &a.crates)),
    };
    (ok, text, String::new())
}

fn main() -> ExitCode {
    let a = match parse(env::args().skip(1)) {
        Ok(a) => a,
        Err(why) => {
            eprintln!("check: {why}");
            return ExitCode::from(2);
        }
    };
    let logs = a.root.join("target/check");
    if let Err(e) = fs::create_dir_all(&logs) {
        eprintln!("check: {}: {e}", logs.display());
        return ExitCode::from(2);
    }
    let mut failed = 0;
    for name in ALL.iter().filter(|n| a.only.iter().any(|o| o == *n)) {
        let t = Instant::now();
        let (ok, text, note) = check(name, &a);
        let log = logs.join(format!("{name}.txt"));
        if let Err(e) = fs::write(&log, &text) {
            eprintln!("check: {}: {e}", log.display());
        }
        let word = if ok { "ok" } else { "FAILED" };
        println!("{name:<8}{word} ({:.0} s{note})", t.elapsed().as_secs_f64());
        if ok {
            continue;
        }
        failed += 1;
        let list = problems(&text);
        for l in list.iter().take(SHOWN) {
            println!("  {}", l.chars().take(200).collect::<String>());
        }
        if list.is_empty() || list.len() > SHOWN {
            println!("  {} problems, all in {}", list.len(), log.display());
        }
    }
    ExitCode::from(u8::from(failed != 0))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(line: &str) -> Result<Args, String> {
        parse(line.split_whitespace().map(String::from))
    }

    #[test]
    fn a_misspelt_check_is_refused_rather_than_skipped() {
        assert!(args("--only fmt,widnows").is_err());
        assert_eq!(args("--only fmt,c").unwrap().only, ["fmt", "c"]);
        assert!(args("--root /x").is_err(), "nothing named to lint");
        assert!(args("-p").is_err());
    }

    #[test]
    fn a_problem_is_shown_once_and_totals_are_not() {
        let text = "src/a.rs:1:2: error[E0425]: no `x`\n\
                    src/a.rs:1:2: error[E0425]: no `x`\n   Compiling a\n\
                    error: could not compile `a` (lib) due to 1 previous error\n";
        assert_eq!(problems(text), ["src/a.rs:1:2: error[E0425]: no `x`"]);
        assert_eq!(problems("Diff in a.rs:3:\n-x\n").len(), 1);
    }

    #[test]
    fn clang_gets_a_path_it_can_search() {
        let dir = lifted_headers(&Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")).unwrap();
        assert!(dir.is_absolute() && dir.join("ppu_recomp.h").is_file());
        assert!(!dir.to_string_lossy().starts_with(r"\\?\"), "{dir:?}");
    }
}

//! Builds ps3recomp's standalone C and C++ fixtures and runs them, for the integration tests in
//! `tests/`.
//!
//! A fixture is a `main()` program (in `ps3recomp/tests`, a library's `tests` directory, or
//! `harness/` here) compiled with a few runtime sources. Runtime code that moved to Rust is
//! linked from `perihelion-ffi`'s static library, which cargo builds as a dev-dependency of the
//! tests; [`Build::rust`] adds it. Each test case is one `#[test]` function, so the group that
//! ports a fixture's C to Rust deletes that function (and the fixture) when its own unit test
//! takes over.
//!
//! Every fixture runs in a clean environment (only `PATH`, `HOME`, `TMPDIR`, `USER`, `LANG`
//! and `SYSTEMROOT` pass through) so a developer's `SPU_*`, `PS3_*` or `RSX_*` switches never
//! change a result; a case sets what it tests with [`Run::env`].

use std::ffi::OsString;
use std::fmt::Write as _;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitStatus, Stdio};
use std::sync::OnceLock;
use std::time::{Duration, Instant};

/// The ps3recomp tree.
#[must_use]
pub fn ps3recomp() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../ps3recomp")
}

/// This crate's `harness/` directory: fixture sources that live with the tests.
#[must_use]
pub fn harness(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("harness")
        .join(name)
}

/// A file of the ps3recomp tree as text (Latin-1 bytes kept as chars, CRLF as LF).
#[must_use]
pub fn read(rel: &str) -> String {
    let p = ps3recomp().join(rel);
    let bytes = std::fs::read(&p).unwrap_or_else(|e| panic!("{}: {e}", p.display()));
    let text: String = match String::from_utf8(bytes) {
        Ok(s) => s,
        Err(e) => e.into_bytes().into_iter().map(char::from).collect(),
    };
    text.replace("\r\n", "\n")
}

/// A per-case scratch directory under cargo's test temp dir, emptied first; removed when the
/// case passes, kept (and named in the panic) when it fails.
pub struct Scratch {
    dir: PathBuf,
}

impl Scratch {
    /// # Panics
    /// When the directory can't be made.
    #[must_use]
    pub fn new(tmpdir: &str, name: &str) -> Self {
        let dir = Path::new(tmpdir).join(name);
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap_or_else(|e| panic!("{}: {e}", dir.display()));
        Self { dir }
    }

    #[must_use]
    pub fn path(&self) -> &Path {
        &self.dir
    }

    #[must_use]
    pub fn join(&self, p: &str) -> PathBuf {
        self.dir.join(p)
    }

    /// Writes `text` to `name` in the scratch directory and returns its path.
    ///
    /// # Panics
    /// When the write fails.
    pub fn write(&self, name: &str, text: impl AsRef<[u8]>) -> PathBuf {
        let p = self.dir.join(name);
        if let Some(d) = p.parent() {
            std::fs::create_dir_all(d).unwrap_or_else(|e| panic!("{}: {e}", d.display()));
        }
        std::fs::write(&p, text).unwrap_or_else(|e| panic!("{}: {e}", p.display()));
        p
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        if std::thread::panicking() {
            eprintln!("scratch kept: {}", self.dir.display());
        } else {
            let _ = std::fs::remove_dir_all(&self.dir);
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Lang {
    C,
    Cxx,
    ObjC,
}

/// One compile-and-link of a fixture.
#[derive(Clone, Debug)]
pub struct Build {
    lang: Lang,
    std: Option<String>,
    opt: String,
    sources: Vec<PathBuf>,
    includes: Vec<PathBuf>,
    args: Vec<OsString>,
    link: Vec<OsString>,
    rust: bool,
    gc: bool,
    warnings: bool,
}

impl Build {
    fn new(lang: Lang, std: Option<&str>) -> Self {
        Self {
            lang,
            std: std.map(str::to_string),
            opt: "-O1".into(),
            sources: Vec::new(),
            includes: vec![ps3recomp().join("include")],
            args: Vec::new(),
            link: Vec::new(),
            rust: false,
            gc: true,
            warnings: false,
        }
    }

    /// A C program (`-std=gnu17`).
    #[must_use]
    pub fn c() -> Self {
        Self::new(Lang::C, Some("gnu17"))
    }

    /// A C++ program (`-std=c++17`).
    #[must_use]
    pub fn cxx() -> Self {
        Self::new(Lang::Cxx, Some("c++17"))
    }

    /// An Objective-C program with ARC (macOS).
    #[must_use]
    pub fn objc() -> Self {
        let mut b = Self::new(Lang::ObjC, None);
        b.args.push("-fobjc-arc".into());
        b
    }

    #[must_use]
    pub fn std(mut self, std: &str) -> Self {
        self.std = Some(std.into());
        self
    }

    #[must_use]
    pub fn opt(mut self, opt: &str) -> Self {
        opt.clone_into(&mut self.opt);
        self
    }

    /// Sources relative to the ps3recomp tree.
    #[must_use]
    pub fn src(mut self, rel: &[&str]) -> Self {
        let root = ps3recomp();
        self.sources.extend(rel.iter().map(|r| root.join(r)));
        self
    }

    /// Sources anywhere (generated files, `harness/`).
    #[must_use]
    pub fn path(mut self, p: impl Into<PathBuf>) -> Self {
        self.sources.push(p.into());
        self
    }

    /// Include directories relative to the ps3recomp tree (`include` is always there).
    #[must_use]
    pub fn inc(mut self, rel: &[&str]) -> Self {
        let root = ps3recomp();
        self.includes.extend(rel.iter().map(|r| root.join(r)));
        self
    }

    /// An include directory anywhere.
    #[must_use]
    pub fn inc_path(mut self, p: impl Into<PathBuf>) -> Self {
        self.includes.push(p.into());
        self
    }

    /// Compiler arguments (defines, `-f` flags, sanitizers).
    #[must_use]
    pub fn arg(mut self, args: &[&str]) -> Self {
        self.args.extend(args.iter().map(OsString::from));
        self
    }

    /// Linker arguments after the objects.
    #[must_use]
    pub fn link(mut self, args: &[&str]) -> Self {
        self.link.extend(args.iter().map(OsString::from));
        self
    }

    /// `tests/aphelion_link_fixture.c`: weak definitions, the runtime with its game hooks off.
    #[must_use]
    pub fn fixture(self) -> Self {
        self.src(&["tests/aphelion_link_fixture.c"])
    }

    /// Drops a source added before (relative to the ps3recomp tree).
    #[must_use]
    pub fn without(mut self, rel: &str) -> Self {
        let p = ps3recomp().join(rel);
        self.sources.retain(|s| *s != p);
        self
    }

    /// Links `perihelion-ffi`, the runtime functions that are Rust now. Always with section
    /// garbage collection: an archive member the fixture needs also holds code that calls into
    /// the rest of the runtime, and only the linker's dead-code pass drops those references.
    #[must_use]
    pub const fn rust(mut self) -> Self {
        self.rust = true;
        self.gc = true;
        self
    }

    /// No section garbage collection at link time.
    #[must_use]
    pub const fn no_gc(mut self) -> Self {
        self.gc = false;
        self
    }

    /// Keeps the compiler's warnings (a case that builds with `-Werror` wants them).
    #[must_use]
    pub const fn warnings(mut self) -> Self {
        self.warnings = true;
        self
    }

    fn compiler(&self) -> OsString {
        match self.lang {
            Lang::C => std::env::var_os("CC").unwrap_or_else(|| "cc".into()),
            Lang::Cxx => std::env::var_os("CXX").unwrap_or_else(|| "c++".into()),
            Lang::ObjC => "clang".into(),
        }
    }

    /// The command line, without the output.
    fn command(&self) -> Command {
        let mut cmd = Command::new(self.compiler());
        if let Some(std) = &self.std {
            cmd.arg(format!("-std={std}"));
        }
        cmd.arg(&self.opt).arg("-UNDEBUG").arg("-pthread");
        if !self.warnings {
            cmd.arg("-w");
        }
        if self.gc {
            cmd.args(["-ffunction-sections", "-fdata-sections"]);
        }
        for i in &self.includes {
            cmd.arg("-I").arg(i);
        }
        cmd.args(&self.args);
        cmd
    }

    /// C sources of a C++ or Objective-C program, compiled as C (a C++ driver would compile
    /// them as C++ and mangle their names).
    fn c_sources(&self) -> impl Iterator<Item = &PathBuf> {
        let split = !matches!(self.lang, Lang::C);
        self.sources
            .iter()
            .filter(move |p| split && p.extension().is_some_and(|e| e == "c"))
    }

    /// Compiles and links to `out`.
    ///
    /// # Panics
    /// When the compiler fails, with its output.
    #[must_use]
    pub fn build(&self, out: &Path) -> PathBuf {
        let mut cmd = self.command();
        let c: Vec<&PathBuf> = self.c_sources().collect();
        for src in &self.sources {
            if c.contains(&src) {
                let mut as_c = Self::new(Lang::C, Some("gnu17"));
                as_c.opt.clone_from(&self.opt);
                as_c.includes.clone_from(&self.includes);
                as_c.args = self
                    .args
                    .iter()
                    .filter(|a| !a.to_string_lossy().starts_with("-std="))
                    .cloned()
                    .collect();
                as_c.gc = self.gc;
                as_c.sources = vec![src.clone()];
                let name = format!(
                    "{}.{}.o",
                    out.display(),
                    src.file_stem().unwrap_or_default().to_string_lossy()
                );
                cmd.arg(as_c.object(Path::new(&name)));
            } else {
                cmd.arg(src);
            }
        }
        cmd.arg("-o").arg(out);
        if self.gc {
            cmd.arg(if cfg!(target_vendor = "apple") {
                "-Wl,-dead_strip"
            } else {
                "-Wl,--gc-sections"
            });
        }
        cmd.args(&self.link);
        if self.rust {
            cmd.arg(ffi_archive());
            cmd.args(native_libs());
        }
        if !cfg!(target_vendor = "apple") {
            cmd.arg("-lm");
        }
        let o = cmd
            .output()
            .unwrap_or_else(|e| panic!("{}: {e}", self.compiler().display()));
        assert!(
            o.status.success(),
            "build failed: {cmd:?}\n{}{}",
            String::from_utf8_lossy(&o.stdout),
            String::from_utf8_lossy(&o.stderr)
        );
        out.to_path_buf()
    }

    /// Compiles the one source to an object file at `out`.
    ///
    /// # Panics
    /// When the compiler fails, with its output.
    #[must_use]
    pub fn object(&self, out: &Path) -> PathBuf {
        let mut cmd = self.command();
        cmd.args(&self.sources);
        cmd.arg("-c").arg("-o").arg(out);
        let o = cmd.output().unwrap_or_else(|e| panic!("{cmd:?}: {e}"));
        assert!(
            o.status.success(),
            "compile failed: {cmd:?}\n{}",
            String::from_utf8_lossy(&o.stderr)
        );
        out.to_path_buf()
    }

    /// Compiles the one source to assembly and returns it, or the compiler's error.
    ///
    /// # Errors
    /// The compiler's diagnostics when it fails.
    pub fn assembly(&self, out: &Path) -> Result<String, String> {
        let mut cmd = self.command();
        cmd.args(&self.sources);
        cmd.arg("-S").arg("-o").arg(out);
        let o = cmd.output().map_err(|e| e.to_string())?;
        if !o.status.success() {
            return Err(String::from_utf8_lossy(&o.stderr).into_owned());
        }
        std::fs::read_to_string(out).map_err(|e| e.to_string())
    }

    /// `-fsyntax-only`: the diagnostics of a failed parse, or `Ok`.
    ///
    /// # Errors
    /// The compiler's diagnostics when the sources don't compile.
    pub fn syntax_only(&self) -> Result<(), String> {
        let mut cmd = self.command();
        cmd.args(&self.sources);
        cmd.arg("-fsyntax-only");
        let o = cmd.output().map_err(|e| e.to_string())?;
        if o.status.success() {
            Ok(())
        } else {
            Err(String::from_utf8_lossy(&o.stderr).into_owned())
        }
    }
}

/// `perihelion-ffi`'s static library, the newest one cargo built.
///
/// Beside this test binary (`target/<profile>/deps`), or under the build directory's own
/// `perihelion-ffi/<hash>/out` (cargo's per-crate build-dir layout).
///
/// # Panics
/// When cargo built none (the dev-dependency is missing).
#[must_use]
pub fn ffi_archive() -> PathBuf {
    static LIB: OnceLock<PathBuf> = OnceLock::new();
    LIB.get_or_init(|| {
        let exe = std::env::current_exe().expect("test binary path");
        let here = exe.parent().expect("test binary dir").to_path_buf();
        let (prefix, suffix) = if cfg!(target_env = "msvc") {
            ("perihelion_ffi-", ".lib")
        } else {
            ("libperihelion_ffi-", ".a")
        };
        let mut dirs = vec![here.clone()];
        for up in exe.ancestors() {
            let crate_dir = up.join("perihelion-ffi");
            if let Ok(hashes) = std::fs::read_dir(&crate_dir) {
                dirs.extend(hashes.flatten().map(|h| h.path().join("out")));
                break;
            }
        }
        dirs.iter()
            .filter_map(|d| std::fs::read_dir(d).ok())
            .flat_map(Iterator::flatten)
            .filter(|e| {
                let n = e.file_name();
                let n = n.to_string_lossy();
                n.starts_with(prefix) && n.ends_with(suffix)
            })
            .max_by_key(|e| e.metadata().and_then(|m| m.modified()).ok())
            .map_or_else(
                || panic!("no {prefix}*{suffix} beside {}", here.display()),
                |e| e.path(),
            )
    })
    .clone()
}

/// What Rust's std and the runtime's platform crates need from the system in a static library
/// (`--print native-static-libs`).
const fn native_libs() -> &'static [&'static str] {
    if cfg!(target_os = "macos") {
        &[
            "-lobjc",
            "-liconv",
            "-framework",
            "Foundation",
            "-framework",
            "AppKit",
            "-framework",
            "Metal",
            "-framework",
            "CoreFoundation",
        ]
    } else if cfg!(target_os = "android") {
        &["-ldl", "-llog", "-lunwind"]
    } else if cfg!(windows) {
        &[
            "-lkernel32",
            "-lntdll",
            "-luserenv",
            "-lws2_32",
            "-ldbghelp",
            "-lsynchronization",
        ]
    } else {
        &["-ldl", "-lrt", "-lutil", "-lgcc_s"]
    }
}

/// One run of a fixture.
pub struct Run {
    cmd: Command,
    timeout: Duration,
    what: String,
}

/// What a run printed and how it ended.
#[derive(Debug)]
pub struct Output {
    pub status: ExitStatus,
    pub stdout: String,
    pub stderr: String,
}

impl Output {
    /// The signal that ended the process (POSIX).
    #[must_use]
    #[allow(
        clippy::missing_const_for_fn,
        reason = "const only where there are no signals"
    )]
    pub fn signal(&self) -> Option<i32> {
        #[cfg(unix)]
        {
            use std::os::unix::process::ExitStatusExt;
            self.status.signal()
        }
        #[cfg(not(unix))]
        {
            None
        }
    }
}

const PASS_ENV: [&str; 6] = ["PATH", "HOME", "TMPDIR", "USER", "LANG", "SYSTEMROOT"];

impl Run {
    #[must_use]
    pub fn new(exe: &Path) -> Self {
        let mut cmd = Command::new(exe);
        cmd.env_clear();
        for k in PASS_ENV {
            if let Some(v) = std::env::var_os(k) {
                cmd.env(k, v);
            }
        }
        if let Some(dir) = exe.parent() {
            cmd.current_dir(dir);
        }
        Self {
            cmd,
            timeout: Duration::from_secs(60),
            what: exe.display().to_string(),
        }
    }

    #[must_use]
    pub fn arg(mut self, a: impl AsRef<std::ffi::OsStr>) -> Self {
        self.what.push(' ');
        self.what.push_str(&a.as_ref().to_string_lossy());
        self.cmd.arg(a);
        self
    }

    #[must_use]
    pub fn args<I: IntoIterator<Item = S>, S: AsRef<std::ffi::OsStr>>(mut self, a: I) -> Self {
        for x in a {
            self = self.arg(x);
        }
        self
    }

    #[must_use]
    pub fn env(mut self, k: &str, v: impl AsRef<std::ffi::OsStr>) -> Self {
        let _ = write!(self.what, " [{k}={}]", v.as_ref().to_string_lossy());
        self.cmd.env(k, v);
        self
    }

    #[must_use]
    pub fn cwd(mut self, dir: &Path) -> Self {
        self.cmd.current_dir(dir);
        self
    }

    #[must_use]
    pub const fn timeout(mut self, secs: u64) -> Self {
        self.timeout = Duration::from_secs(secs);
        self
    }

    /// Runs to the end, killing it past the timeout.
    ///
    /// # Panics
    /// When it can't start or overruns its timeout.
    #[must_use]
    pub fn output(mut self) -> Output {
        self.cmd
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        let mut child = self
            .cmd
            .spawn()
            .unwrap_or_else(|e| panic!("{}: {e}", self.what));
        let pipe = |r: Option<Box<dyn Read + Send>>| {
            std::thread::spawn(move || {
                let mut buf = Vec::new();
                if let Some(mut r) = r {
                    let _ = r.read_to_end(&mut buf);
                }
                String::from_utf8_lossy(&buf).into_owned()
            })
        };
        let out = pipe(
            child
                .stdout
                .take()
                .map(|s| Box::new(s) as Box<dyn Read + Send>),
        );
        let err = pipe(
            child
                .stderr
                .take()
                .map(|s| Box::new(s) as Box<dyn Read + Send>),
        );
        let start = Instant::now();
        let status = loop {
            if let Some(s) = child.try_wait().expect("wait") {
                break s;
            }
            if start.elapsed() > self.timeout {
                let _ = child.kill();
                let _ = child.wait();
                let (o, e) = (
                    out.join().unwrap_or_default(),
                    err.join().unwrap_or_default(),
                );
                panic!(
                    "{} ran past {:?}\n--- stdout\n{o}\n--- stderr\n{}",
                    self.what,
                    self.timeout,
                    tail(&e)
                );
            }
            std::thread::sleep(Duration::from_millis(5));
        };
        Output {
            status,
            stdout: out.join().unwrap_or_default(),
            stderr: err.join().unwrap_or_default(),
        }
    }

    /// Runs and asserts exit status 0.
    ///
    /// # Panics
    /// When the fixture fails, with its output.
    #[allow(
        clippy::must_use_candidate,
        reason = "most cases need only the assertion"
    )]
    pub fn ok(self) -> Output {
        let what = self.what.clone();
        let o = self.output();
        assert!(
            o.status.success(),
            "{what}: {}\n--- stdout\n{}\n--- stderr\n{}",
            o.status,
            o.stdout,
            tail(&o.stderr)
        );
        o
    }
}

fn tail(s: &str) -> &str {
    let n = s.len().saturating_sub(4000);
    let mut i = n;
    while !s.is_char_boundary(i) {
        i += 1;
    }
    &s[i..]
}

/// The text of the brace-delimited block that starts at the first match of `pattern` in `src`:
/// from the match's start through the `}` that closes the first `{` at or after it.
///
/// # Panics
/// When the pattern doesn't match or the braces don't close.
#[must_use]
pub fn block(src: &str, pattern: &str) -> String {
    let re = regex::Regex::new(pattern).expect("pattern");
    let m = re
        .find(src)
        .unwrap_or_else(|| panic!("`{pattern}` not found"));
    let open = m.start()
        + src[m.start()..]
            .find('{')
            .unwrap_or_else(|| panic!("no block after `{pattern}`"));
    let mut depth = 0i32;
    for (i, c) in src[open..].char_indices() {
        match c {
            '{' => depth += 1,
            '}' => {
                depth -= 1;
                if depth == 0 {
                    return src[m.start()..=open + i].to_string();
                }
            }
            _ => {}
        }
    }
    panic!("unclosed block after `{pattern}`");
}

/// The text of `src` from the first `from` up to (not including) the next `to`.
///
/// # Panics
/// When either is missing.
#[must_use]
pub fn between(src: &str, from: &str, to: &str) -> String {
    let a = src
        .find(from)
        .unwrap_or_else(|| panic!("`{from}` not found"));
    let b = a + src[a..]
        .find(to)
        .unwrap_or_else(|| panic!("`{to}` not found after `{from}`"));
    src[a..b].to_string()
}

/// The `#define NAME ...` line.
///
/// # Panics
/// When there's none.
#[must_use]
pub fn define(src: &str, name: &str) -> String {
    let re = regex::Regex::new(&format!(r"(?m)^#define {name}\b.*$")).expect("pattern");
    re.find(src)
        .unwrap_or_else(|| panic!("#define {name} not found"))
        .as_str()
        .to_string()
}

/// A synthetic big-endian PPU ELF64 executable: entry 0x10000, one `PT_LOAD` per
/// `(vaddr, data, memsz)` and any extra raw program headers `(type, offset, vaddr, size)`.
#[must_use]
pub fn ppu_elf(loads: &[(u64, &[u8], u64)], extra: &[(u32, u64, u64, u64, u64)]) -> Vec<u8> {
    let phnum = loads.len() + extra.len();
    let mut out = vec![0u8; 0x1000];
    out[..7].copy_from_slice(b"\x7fELF\x02\x02\x01");
    let put16 =
        |o: &mut Vec<u8>, at: usize, v: u16| o[at..at + 2].copy_from_slice(&v.to_be_bytes());
    let put32 =
        |o: &mut Vec<u8>, at: usize, v: u32| o[at..at + 4].copy_from_slice(&v.to_be_bytes());
    let put64 =
        |o: &mut Vec<u8>, at: usize, v: u64| o[at..at + 8].copy_from_slice(&v.to_be_bytes());
    put16(&mut out, 16, 2); // ET_EXEC
    put16(&mut out, 18, 21); // EM_PPC64
    put32(&mut out, 20, 1);
    put64(&mut out, 24, 0x10000);
    put64(&mut out, 32, 64);
    put16(&mut out, 52, 64);
    put16(&mut out, 54, 56);
    put16(&mut out, 56, u16::try_from(phnum).expect("phnum"));
    for (i, (addr, data, memsz)) in loads.iter().enumerate() {
        let ph = 64 + i * 56;
        let off = out.len() as u64;
        put32(&mut out, ph, 1);
        put32(&mut out, ph + 4, 6);
        put64(&mut out, ph + 8, off);
        put64(&mut out, ph + 16, *addr);
        put64(&mut out, ph + 24, *addr);
        put64(&mut out, ph + 32, data.len() as u64);
        put64(&mut out, ph + 40, *memsz);
        put64(&mut out, ph + 48, 0x1000);
        out.extend_from_slice(data);
    }
    for (j, (ty, off, vaddr, size, align)) in extra.iter().enumerate() {
        let ph = 64 + (loads.len() + j) * 56;
        put32(&mut out, ph, *ty);
        put64(&mut out, ph + 8, *off);
        put64(&mut out, ph + 16, *vaddr);
        put64(&mut out, ph + 24, *vaddr);
        put64(&mut out, ph + 32, *size);
        put64(&mut out, ph + 40, *size);
        put64(&mut out, ph + 48, *align);
    }
    out
}

/// The lifter's header preamble as a stub `ppu_recomp.h`, plus the generated header's
/// registration extern that the PPU scaffold calls.
#[must_use]
pub fn ppu_recomp_stub(preamble: &str) -> String {
    format!(
        "{preamble}\n#ifdef __cplusplus\nextern \"C\" {{\n#endif\nvoid ppu_recomp_register(void);\n#ifdef __cplusplus\n}}\n#endif\n"
    )
}

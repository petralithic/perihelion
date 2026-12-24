//! Self-contained fixtures and source checks: error bases, host clocks, the
//! harvested NID table, thread-local qualifiers under MinGW and the SDK's SPU ISA contract for
//! `CMake` consumers.

#[cfg(unix)]
use perihelion_ctests::{Build, Run};
use perihelion_ctests::{Scratch, ps3recomp, read};
use std::path::{Path, PathBuf};

const TMP: &str = env!("CARGO_TARGET_TMPDIR");

#[cfg(unix)]
fn plain(name: &str, timeout: u64) {
    let s = Scratch::new(TMP, name);
    let exe = Build::c()
        .src(&[&format!("tests/test_{name}.c")])
        .build(&s.join("test"));
    Run::new(&exe).timeout(timeout).ok();
}

/// Every module's error base is distinct and in its facility.
#[cfg(unix)]
#[test]
fn error_bases() {
    plain("error_bases", 10);
}

/// Every entry of `tools/nid_from_protos.json` (names whose hash matches a real imported NID)
/// satisfies `compute_nid(name) == nid`.
#[test]
fn nid_from_protos() {
    use perihelion_compiler::tools::hle_nids::compute_nid;
    let db: serde_json::Value =
        serde_json::from_str(&read("tools/nid_from_protos.json")).expect("json");
    let mut total = 0;
    for (library, funcs) in db.as_object().expect("libraries") {
        for (name, nid) in funcs.as_object().unwrap_or_else(|| panic!("{library}")) {
            let nid = nid.as_str().expect("nid string");
            let nid = u32::from_str_radix(nid.trim_start_matches("0x"), 16).expect("hex nid");
            assert_eq!(compute_nid(name), nid, "{library}::{name}");
            total += 1;
        }
    }
    assert!(
        total >= 300,
        "expected the harvested set, got only {total} entries"
    );
}

/// Files under `dir` with a C or C++ extension, outside `tests/` directories.
fn sources(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    let mut entries: Vec<_> = entries.flatten().map(|e| e.path()).collect();
    entries.sort();
    for p in entries {
        if p.is_dir() {
            if p.file_name().is_some_and(|n| n != "tests") {
                sources(&p, out);
            }
        } else if p
            .extension()
            .is_some_and(|e| e == "c" || e == "h" || e == "cpp")
        {
            out.push(p);
        }
    }
}

/// Each `#define NAME __declspec(thread)` in runtime/ and libs/, with the preprocessor
/// conditionals around it and NAME's other definitions inside them.
fn tls_sites() -> Vec<(String, String, String)> {
    let re = |p: &str| regex::Regex::new(p).expect("pattern");
    let define = re(r"^\s*#\s*define\s+(\w+)\s+__declspec\(thread\)\s*$");
    let open = re(r"^\s*#\s*if");
    let mid = re(r"^\s*#\s*(else|elif)\b");
    let end = re(r"^\s*#\s*endif\b");
    let root = ps3recomp();
    let mut files = Vec::new();
    sources(&root.join("runtime"), &mut files);
    sources(&root.join("libs"), &mut files);
    let mut found = Vec::new();
    for path in files {
        let text = String::from_utf8_lossy(&std::fs::read(&path).expect("source")).into_owned();
        let lines: Vec<&str> = text.lines().collect();
        let mut stack = Vec::new();
        for (i, line) in lines.iter().enumerate() {
            if open.is_match(line) {
                stack.push(i);
            } else if end.is_match(line) {
                stack.pop();
            }
            let (Some(m), Some(&start)) = (define.captures(line), stack.last()) else {
                continue;
            };
            let name = m[1].to_string();
            let mut depth = 0;
            let mut stop = lines.len() - 1;
            for (j, l) in lines.iter().enumerate().skip(start) {
                if open.is_match(l) {
                    depth += 1;
                } else if end.is_match(l) {
                    depth -= 1;
                    if depth == 0 {
                        stop = j;
                        break;
                    }
                }
            }
            let own = re(&format!(r"^\s*#\s*define\s+{name}\b"));
            let keep: Vec<&str> = lines[start..=stop]
                .iter()
                .copied()
                .filter(|l| {
                    open.is_match(l) || mid.is_match(l) || end.is_match(l) || own.is_match(l)
                })
                .collect();
            let rel = path.strip_prefix(&root).expect("under root").display();
            found.push((format!("{rel}:{}", i + 1), name, keep.join("\n")));
        }
    }
    found
}

/// Whether `code` compiled by `cmd` accesses thread-local storage (`None`: it doesn't compile).
fn tls_probe(s: &Scratch, cmd: &[String], code: &str) -> Option<bool> {
    let tls = regex::Regex::new(
        r"(?i)\.tls|__emutls|%fs:|@tpoff|@tlsgd|@gottpoff|tprel|tlsdesc|tpidr_el0",
    )
    .expect("pattern");
    let src = s.write("probe.c", code);
    let asm = s.join("probe.s");
    let ok = std::process::Command::new(&cmd[0])
        .args(&cmd[1..])
        .args(["-O1", "-S", "-o"])
        .arg(&asm)
        .arg(&src)
        .output()
        .ok()?
        .status
        .success();
    ok.then(|| tls.is_match(&std::fs::read_to_string(&asm).unwrap_or_default()))
}

/// Every thread-local qualifier in the runtime is thread-local under MinGW, whose GCC ignores
/// `__declspec(thread)`. Uses x86_64-w64-mingw32-gcc when present; otherwise, on an ELF host,
/// the host compiler with MinGW's view of the platform (after two controls); otherwise skips.
#[test]
fn mingw_tls() {
    let s = Scratch::new(TMP, "mingw_tls");
    let has = |tool: &str| {
        std::process::Command::new(tool)
            .arg("--version")
            .output()
            .is_ok_and(|o| o.status.success())
    };
    let cmd: Vec<String> = if has("x86_64-w64-mingw32-gcc") {
        vec!["x86_64-w64-mingw32-gcc".into()]
    } else if cfg!(any(target_vendor = "apple", windows)) {
        eprintln!("SKIP: no x86_64-w64-mingw32-gcc, and the emulation needs an ELF host");
        return;
    } else {
        let cc = std::env::var("CC").unwrap_or_else(|_| "cc".into());
        let yes = tls_probe(
            &s,
            std::slice::from_ref(&cc),
            "static __thread int v;\nint* get(void) { return &v; }\n",
        );
        let no = tls_probe(
            &s,
            std::slice::from_ref(&cc),
            "static int v;\nint* get(void) { return &v; }\n",
        );
        if yes != Some(true) || no != Some(false) {
            eprintln!("SKIP: cannot tell thread-local from global in {cc} output");
            return;
        }
        vec![
            cc,
            "-D_WIN32".into(),
            "-U_MSC_VER".into(),
            "-D__declspec(x)=__attribute__((x))".into(),
        ]
    };
    let found = tls_sites();
    assert!(!found.is_empty(), "no __declspec(thread) definitions found");
    let bad: Vec<String> = found
        .iter()
        .filter_map(|(at, name, block)| {
            let code = format!("{block}\nstatic {name} int v;\nint* get(void) {{ return &v; }}\n");
            match tls_probe(&s, &cmd, &code) {
                Some(true) => None,
                Some(false) => Some(format!("{at} {name}: process-wide global")),
                None => Some(format!("{at} {name}: probe does not compile")),
            }
        })
        .collect();
    assert!(
        bad.is_empty(),
        "thread-local qualifiers process-wide under MinGW: {bad:#?}"
    );
}

/// `CMake` C and C++ consumers of the SDK inherit its probed SPU ISA contract (and the forced
/// unsupported-probe fallback works).
#[cfg(unix)]
#[test]
fn spu_isa_consumer() {
    let tool = |var: &str, default: &str| std::env::var(var).unwrap_or_else(|_| default.into());
    let (cmake, ninja) = (tool("CMAKE", "cmake"), tool("NINJA", "ninja"));
    let (cc, cxx) = (tool("CC", "cc"), tool("CXX", "c++"));
    for t in [&cmake, &ninja] {
        if std::process::Command::new(t)
            .arg("--version")
            .output()
            .is_err()
        {
            eprintln!("SKIP: {t} not found");
            return;
        }
    }
    let run = |cmd: &mut std::process::Command| {
        let o = cmd.output().expect("spawn");
        assert!(
            o.status.success(),
            "{cmd:?}\n{}{}",
            String::from_utf8_lossy(&o.stdout),
            String::from_utf8_lossy(&o.stderr)
        );
        String::from_utf8_lossy(&o.stdout).into_owned()
    };
    let root = ps3recomp();
    let s = Scratch::new(TMP, "spu_isa_consumer");
    let source = root.join("runtime/spu/tests/test_spu_isa_consumer.c");
    let include = format!("#include \"{}\"\n", source.display());
    s.write("consumer.c", &include);
    s.write("consumer.cpp", &include);
    s.write(
        "CMakeLists.txt",
        format!(
            "cmake_minimum_required(VERSION 3.20)\nproject(spu_isa_consumer C CXX)\n\
             set(CMAKE_C_STANDARD 17)\nset(CMAKE_CXX_STANDARD 20)\nset(CMAKE_EXPORT_COMPILE_COMMANDS ON)\n\
             add_subdirectory(\"{}\" sdk EXCLUDE_FROM_ALL)\n\
             add_executable(consumer_c consumer.c)\ntarget_link_libraries(consumer_c PRIVATE ps3recomp_runtime)\n\
             add_library(consumer_cxx OBJECT consumer.cpp)\ntarget_link_libraries(consumer_cxx PRIVATE ps3recomp_runtime)\n\
             if(PS3RECOMP_HAS_MSSE41)\n\
             \x20   target_compile_definitions(consumer_c PRIVATE SPU_CONSUMER_REQUIRE_SSE41=1)\n\
             \x20   target_compile_definitions(consumer_cxx PRIVATE SPU_CONSUMER_REQUIRE_SSE41=1)\n\
             endif()\n",
            root.display()
        ),
    );
    let enabled_re =
        regex::Regex::new(r"(?m)^PS3RECOMP_HAS_MSSE41:(?:INTERNAL|BOOL)=(?:1|ON|TRUE)$")
            .expect("pattern");
    let obj_re = regex::Regex::new(r"(?:^| )-o ([^ ]+)").expect("pattern");
    for (label, extra) in [
        ("probed", None),
        ("probe-false", Some("-DPS3RECOMP_HAS_MSSE41:BOOL=OFF")),
    ] {
        let build = s.join(label);
        let mut cfg = std::process::Command::new(&cmake);
        cfg.arg("-S")
            .arg(s.path())
            .arg("-B")
            .arg(&build)
            .args(["-G", "Ninja"]);
        cfg.arg(format!("-DCMAKE_MAKE_PROGRAM={ninja}"))
            .arg("-DCMAKE_BUILD_TYPE=Release")
            .arg(format!("-DCMAKE_C_COMPILER={cc}"))
            .arg(format!("-DCMAKE_CXX_COMPILER={cxx}"));
        cfg.args(extra);
        run(&mut cfg);
        let cache = std::fs::read_to_string(build.join("CMakeCache.txt")).expect("cache");
        let enabled = enabled_re.is_match(&cache);
        let commands: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(build.join("compile_commands.json"))
                .expect("compile commands"),
        )
        .expect("json");
        let consumers: Vec<&serde_json::Value> = commands
            .as_array()
            .expect("array")
            .iter()
            .filter(|row| {
                Path::new(row["file"].as_str().unwrap_or_default()).parent() == Some(s.path())
            })
            .collect();
        assert_eq!(consumers.len(), 2, "{label}");
        for row in consumers {
            let cmd = row["command"].as_str().expect("command");
            let obj = row["output"].as_str().map_or_else(
                || {
                    obj_re.captures(cmd).expect("-o")[1]
                        .trim_matches('"')
                        .to_string()
                },
                str::to_string,
            );
            let obj = Path::new(&obj)
                .strip_prefix(&build)
                .map_or_else(|_| obj.clone(), |p| p.display().to_string());
            run(std::process::Command::new(&ninja)
                .arg("-C")
                .arg(&build)
                .arg(&obj));
            let cpp = row["file"]
                .as_str()
                .is_some_and(|f| Path::new(f).extension().is_some_and(|e| e == "cpp"));
            let exe = s.join(&format!("{label}-{}", if cpp { "cxx" } else { "c" }));
            run(std::process::Command::new(&cxx)
                .arg(build.join(&obj))
                .args(["-pthread", "-lm", "-o"])
                .arg(&exe));
            run(&mut std::process::Command::new(&exe));
            assert_eq!(cmd.contains("-msse4.1"), enabled, "{cmd}");
        }
        if label == "probe-false" {
            assert!(!enabled, "forced unsupported-probe path ignored");
        }
    }
}

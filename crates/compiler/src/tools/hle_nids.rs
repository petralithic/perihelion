//! The HLE registration unit, `ppu_hle_register_all()` (was `tools/gen_hle_nids.py`).
//!
//! Every exported-looking function of the runtime's C HLE libraries
//! (`ps3recomp/libs/**/<module>.c`) is registered by NID; the file is the one the Python wrote.
//!
//! The NID is computed from the name (SHA-1 of the name and the firmware suffix, first four
//! bytes little-endian), not read from comments. A module name that matches no file is an
//! error, never a warning: its NIDs would go unregistered and the dispatcher would answer them
//! with a fake `CELL_OK`.

use regex::Regex;
use sha1_smol::Sha1;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::sync::LazyLock;

/// Appended to a name before hashing (`PS3_NID_SUFFIX` in `include/ps3emu/nid.h`).
const NID_SUFFIX: [u8; 16] = [
    0x67, 0x59, 0x65, 0x99, 0x04, 0x25, 0x04, 0x90, 0x56, 0x64, 0x27, 0x49, 0x94, 0x89, 0x74, 0x1A,
];

/// The library directories `CMakeLists.txt` compiles into the runtime, scanned by `--all`.
const LIB_DIRS: [&str; 12] = [
    "system",
    "filesystem",
    "input",
    "audio",
    "video",
    "network",
    "spurs",
    "sync",
    "codec",
    "font",
    "misc",
    "hardware",
];

/// The firmware NID of an exported function name.
#[must_use]
pub fn compute_nid(name: &str) -> u32 {
    let mut h = Sha1::new();
    h.update(name.as_bytes());
    h.update(&NID_SUFFIX);
    let d = h.digest().bytes();
    u32::from_le_bytes([d[0], d[1], d[2], d[3]])
}

/// A non-static, top-level function definition whose name looks exported. The Python's
/// pattern began with `(?!static)`; `scan` rejects those matches instead.
static DEF_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?m)^[A-Za-z_][\w \t\*]*?\b(_?(?:cell|sys|sce|_sys)\w+)\s*\([^;]*?\)\s*\{")
        .expect("valid pattern")
});

/// `(nid, name)` for each definition in `text`, in file order.
#[must_use]
pub fn scan(text: &str) -> Vec<(u32, String)> {
    let mut out = Vec::new();
    let mut at = 0;
    while let Some(c) = DEF_RE.captures_at(text, at) {
        let Some(whole) = c.get(0) else { break };
        if whole.as_str().starts_with("static") {
            // The lookahead failed at this line start: try the next one.
            at = whole.start() + 1;
            continue;
        }
        let name = &c[1];
        out.push((compute_nid(name), name.to_string()));
        at = whole.end().max(whole.start() + 1);
    }
    out
}

/// A file read as Latin-1, as the Python read it: every byte one character.
fn read_latin1(path: &Path) -> Result<String, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(bytes.into_iter().map(char::from).collect())
}

/// Every `.c` file under `dir`, recursively, sorted by path.
fn c_files(dir: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let mut stack = vec![dir.to_path_buf()];
    while let Some(d) = stack.pop() {
        let Ok(rd) = std::fs::read_dir(&d) else {
            continue;
        };
        for e in rd.flatten() {
            let p = e.path();
            if p.is_dir() {
                stack.push(p);
            } else if p.extension().is_some_and(|x| x == "c") {
                out.push(p);
            }
        }
    }
    out.sort();
    out
}

fn stem(p: &Path) -> &str {
    p.file_stem().and_then(|s| s.to_str()).unwrap_or_default()
}

/// The module names `--all` registers: every `cell*`, `sce*` or `sys*` file in the runtime's
/// library directories, sorted and deduplicated.
#[must_use]
pub fn discover_all(root: &Path) -> Vec<String> {
    let mut names: Vec<String> = LIB_DIRS
        .iter()
        .filter_map(|d| std::fs::read_dir(root.join("libs").join(d)).ok())
        .flat_map(|rd| rd.flatten().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x == "c"))
        .map(|p| stem(&p).to_string())
        .filter(|n| {
            ["cell", "sce", "sys"].iter().any(|s| n.starts_with(s))
                && !n.starts_with("test_")
                && !n.starts_with("validate_")
        })
        .collect();
    names.sort();
    names.dedup();
    names
}

/// The generated unit and the summary line, for `modules` under `root` (the ps3recomp tree).
///
/// # Errors
/// A module that matches no `libs/**/<module>.c` (with the files whose names come close), or
/// an unreadable source.
pub fn generate(root: &Path, modules: &[String]) -> Result<(String, String), String> {
    let all = c_files(&root.join("libs"));
    let mut regs: Vec<(u32, String)> = Vec::new();
    let mut seen = std::collections::HashSet::new();
    let mut found = 0usize;
    let mut missing = Vec::new();
    for lib in modules {
        let Some(path) = all.iter().find(|p| stem(p) == lib) else {
            missing.push(lib.as_str());
            continue;
        };
        found += 1;
        for (nid, name) in scan(&read_latin1(path)?) {
            if seen.insert(nid) {
                regs.push((nid, name));
            }
        }
    }
    if !missing.is_empty() {
        let mut have: Vec<&str> = all.iter().map(|p| stem(p)).collect();
        have.sort_unstable();
        let mut msg = String::from(
            "these module names match no libs/**/<name>.c, so every NID they export would go \
             unregistered and silently fake CELL_OK:",
        );
        for lib in missing {
            let l = lib.to_lowercase();
            let near: Vec<&str> = have
                .iter()
                .copied()
                .filter(|h| {
                    let h = h.to_lowercase();
                    h.contains(&l) || l.contains(&h)
                })
                .collect();
            let hint = if near.is_empty() {
                "  no similar file -- implement it or drop it from the list".to_string()
            } else {
                format!("  did you mean: {}", near.join(", "))
            };
            let _ = write!(msg, "\n  {lib}.c NOT FOUND\n{hint}");
        }
        return Err(msg);
    }
    Ok((
        unit(&regs),
        format!("{} NID handlers from {found} module(s)", regs.len()),
    ))
}

/// The C++ registration unit for `regs`.
fn unit(regs: &[(u32, String)]) -> String {
    let mut s = String::from("/* Auto-generated by gen_hle_nids.py -- do not edit. */\n");
    s.push_str(
        "extern \"C\" void ps3_hle_register(unsigned int nid, const char* name, void* handler);\n",
    );
    s.push_str("extern \"C\" {\n");
    for (_, name) in regs {
        let _ = writeln!(s, "    void {name}(void);");
    }
    s.push_str("}\n");
    let autoload = regs.iter().any(|(_, n)| n == "cellSaveDataListAutoLoad");
    if autoload {
        s.push_str("struct ppu_context;\n");
        s.push_str("extern \"C\" void ps3_savedata_list_auto_load(ppu_context*);\n");
        s.push_str("extern \"C\" void ps3_savedata_list_auto_save(ppu_context*);\n");
        s.push_str(
            "extern \"C\" void ps3_hle_register_ctx(unsigned, const char*, void (*)(ppu_context*));\n",
        );
    }
    s.push_str("extern \"C\" void ppu_hle_register_all(void) {\n");
    for (nid, name) in regs {
        let _ = writeln!(
            s,
            "    ps3_hle_register(0x{nid:08X}u, \"{name}\", (void*){name});"
        );
    }
    if autoload {
        s.push_str("    ps3_hle_register_ctx(0x21425307u, \"cellSaveDataListAutoLoad\", ps3_savedata_list_auto_load);\n");
        // Nine arguments as well (userdata in the parameter save area).
        s.push_str("    ps3_hle_register_ctx(0x4DD03A4Eu, \"cellSaveDataListAutoSave\", ps3_savedata_list_auto_save);\n");
    }
    s.push_str("}\n");
    s
}

/// `ps3-tools gen-hle-nids [--root DIR] [--all] [--out FILE] [MODULE...]`.
///
/// # Errors
/// No modules and not `all`, a missing module, or an unwritable output. With `all`, a runtime
/// whose handlers are all Rust has none left in C: the unit then registers nothing.
pub fn run(root: &Path, all: bool, extra: &[String], out: &Path) -> Result<String, String> {
    let mut modules = if all { discover_all(root) } else { Vec::new() };
    modules.extend_from_slice(extra);
    if modules.is_empty() && !all {
        return Err("no modules given; pass module names or --all".into());
    }
    let (text, summary) = generate(root, &modules)?;
    if let Some(dir) = out.parent().filter(|d| !d.as_os_str().is_empty()) {
        std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    }
    std::fs::write(out, text).map_err(|e| format!("{}: {e}", out.display()))?;
    Ok(format!("wrote {}: {summary}", out.display()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nids_match_firmware() {
        // Known firmware NIDs.
        assert_eq!(compute_nid("cellSysutilCheckCallback"), 0x189A_74DA);
        assert_eq!(compute_nid("socket"), 0x9C05_6962);
    }

    #[test]
    fn scan_skips_static_and_declarations() {
        let src = "static int cellFoo(void) {\n}\nint cellBar(int a,\n  int b)\n{\n}\n\
                   int cellDecl(void);\nvoid notExported(void) {}\nvoid* _sys_baz(void) {\n";
        let names: Vec<String> = scan(src).into_iter().map(|(_, n)| n).collect();
        assert_eq!(names, ["cellBar", "_sys_baz"]);
    }

    #[test]
    fn a_runtime_without_c_handlers_makes_an_empty_unit() {
        let d = std::env::temp_dir().join(format!("hle-nids-{}", std::process::id()));
        std::fs::create_dir_all(d.join("libs")).unwrap();
        let out = d.join("unit.cpp");
        run(&d, true, &[], &out).unwrap();
        let u = std::fs::read_to_string(&out).unwrap();
        assert!(u.contains("void ppu_hle_register_all(void) {\n}\n"));
        assert!(run(&d, false, &[], &out).is_err());
        std::fs::remove_dir_all(&d).unwrap();
    }

    #[test]
    fn unit_registers_in_order() {
        let regs = vec![(0x1234_5678, "cellA".to_string())];
        let u = unit(&regs);
        assert!(u.contains("    void cellA(void);\n"));
        assert!(u.contains("    ps3_hle_register(0x12345678u, \"cellA\", (void*)cellA);\n"));
        assert!(!u.contains("ps3_hle_register_ctx"));
    }
}

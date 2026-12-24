//! `tools/spu_program_pipeline.py`, `build_spu_workloads --input`: finds every embedded
//! SPU ELF in the inputs, dedups by SHA-256, lifts each supported one fresh into a staged
//! copy of the owned output directory, checks the lift (no unsupported instruction, the
//! entry and every direct target generated, nothing outside the executable ranges),
//! writes the registry, `sources.cmake` and `inventory.json`, and swaps the stage in.

// Local-store values follow the Python's integer arithmetic (casts covered by the parity
// runs), and functions keep the Python's shapes.
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::must_use_candidate,
    clippy::missing_errors_doc,
    clippy::too_long_first_doc_paragraph,
    clippy::too_many_lines,
    clippy::similar_names,
    clippy::many_single_char_names,
    clippy::struct_excessive_bools,
    reason = "local-store casts, Python-shaped functions and the Python's flag sets"
)]

use super::pyjson::{Json, Obj, dumps_indent};
use super::spu_functions::{detect, parse_int0};
use super::spu_image::{SpuElf, scan};
use super::spu_lifter::cli::{Args as LiftArgs, run as lift};
use super::spu_workloads::{Args, Image, Registry, debase_includes, fnv1a64, write_registry};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};

fn sha256(b: &[u8]) -> String {
    Sha256::digest(b)
        .iter()
        .fold(String::with_capacity(64), |mut s, x| {
            let _ = write!(s, "{x:02x}");
            s
        })
}

/// An I/O error as Python's `str(OSError)` reads.
fn os_err(e: &std::io::Error, path: &Path) -> String {
    let text = e.to_string();
    let desc = text.split(" (os error").next().unwrap_or(&text);
    e.raw_os_error().map_or_else(
        || format!("{desc}: '{}'", path.display()),
        |n| format!("[Errno {n}] {desc}: '{}'", path.display()),
    )
}

fn read(path: &Path) -> Result<Vec<u8>, String> {
    fs::read(path).map_err(|e| os_err(&e, path))
}

fn write(path: &Path, data: impl AsRef<[u8]>) -> Result<(), String> {
    fs::write(path, data).map_err(|e| os_err(&e, path))
}

fn int(x: u64) -> Json {
    Json::Int(x.into())
}

/// `code_ranges`: the executable ranges to lift, or why the layout is unsupported.
fn code_ranges(info: &SpuElf) -> Result<Vec<(u64, u64)>, String> {
    let mut loads: Vec<(u64, u64)> = info
        .loads
        .iter()
        .filter(|p| p.memsz != 0)
        .map(|p| (p.addr, p.addr + p.memsz))
        .collect();
    loads.sort_unstable();
    let overlap = |v: &[(u64, u64)]| v.windows(2).any(|w| w[0].1 > w[1].0);
    if overlap(&loads) {
        return Err("overlapping PT_LOAD memory ranges (including BSS) are unsupported".into());
    }
    let [segment] = info.executable.as_slice() else {
        return Err("automated lifting requires exactly one executable PT_LOAD".into());
    };
    let (start, end) = (segment.addr, segment.addr + segment.filesz);
    let mut ranges: Vec<(u64, u64)> = info
        .sections
        .iter()
        .filter(|s| s.flags & 4 != 0 && s.size != 0)
        .map(|s| (s.addr, s.addr + s.size))
        .collect();
    ranges.sort_unstable();
    if ranges.is_empty() {
        ranges.push((start, end));
    }
    if ranges.iter().any(|&(a, b)| a < start || b > end) {
        return Err("executable sections outside supported text segment".into());
    }
    if overlap(&ranges) {
        return Err("overlapping executable sections are unsupported".into());
    }
    if !ranges
        .iter()
        .any(|&(a, b)| a <= info.entry && info.entry < b)
    {
        return Err("ELF entry is not in an executable file range".into());
    }
    Ok(ranges)
}

/// `publish`: replaces `destination` with `stage` as a unit.
fn publish(stage: &Path, destination: &Path) -> Result<(), String> {
    let mut name = destination.file_name().unwrap_or_default().to_os_string();
    name.push(".previous");
    let backup = destination.with_file_name(name);
    if backup.exists() {
        return Err(format!(
            "previous interrupted publication exists: {}",
            backup.display()
        ));
    }
    if destination.exists() {
        fs::rename(destination, &backup).map_err(|e| os_err(&e, destination))?;
    }
    if let Err(e) = fs::rename(stage, destination) {
        if backup.exists() {
            let _ = fs::rename(&backup, destination);
        }
        return Err(os_err(&e, stage));
    }
    if backup.exists() {
        fs::remove_dir_all(&backup).map_err(|e| os_err(&e, &backup))?;
    }
    Ok(())
}

/// One discovered program: its inventory entry plus what the lift needs.
struct Program {
    obj: Obj,
    digest: String,
    blob: Vec<u8>,
    info: SpuElf,
}

impl Program {
    fn status(&self) -> &str {
        match self.obj.get("status") {
            Some(Json::Str(s)) => s,
            _ => "",
        }
    }
    fn image_id(&self) -> i64 {
        match self.obj.get("image_id") {
            Some(&Json::Int(i)) => i64::try_from(i).unwrap_or(0),
            _ => 0,
        }
    }
    fn mark(&mut self, status: &str, reason: &str) {
        self.obj.set("status", status.into());
        self.obj.set("reason", reason.into());
    }
}

/// A report entry: a discovered program (by its index in `programs`) or an invalid
/// candidate.
enum Entry {
    Program(String),
    Invalid(Obj),
}

struct State {
    inputs: Vec<Json>,
    entries: Vec<Entry>,
    errors: Vec<String>,
    provenance: Obj,
    programs: BTreeMap<String, Program>,
    /// Discovery order of `programs`.
    order: Vec<String>,
    complete: bool,
    outputs: Option<Obj>,
}

impl State {
    fn inventory(&self) -> Json {
        let programs = self
            .entries
            .iter()
            .map(|e| match e {
                Entry::Program(d) => Json::Obj(self.programs[d].obj.clone()),
                Entry::Invalid(o) => Json::Obj(o.clone()),
            })
            .collect();
        let mut o = Obj::new()
            .with("schema_version", Json::Int(1))
            .with("generator", "build_spu_workloads".into())
            .with("complete", Json::Bool(self.complete))
            .with("inputs", Json::List(self.inputs.clone()))
            .with("programs", Json::List(programs))
            .with(
                "errors",
                Json::List(self.errors.iter().map(|e| e.as_str().into()).collect()),
            )
            .with("provenance", Json::Obj(self.provenance.clone()));
        if let Some(out) = &self.outputs {
            o.set("outputs", Json::Obj(out.clone()));
        }
        Json::Obj(o)
    }
}

fn json_of(v: &serde_json::Value) -> Json {
    match v {
        serde_json::Value::Null => Json::Null,
        serde_json::Value::Bool(b) => Json::Bool(*b),
        serde_json::Value::Number(n) => n
            .as_i64()
            .map_or_else(|| n.to_string().into(), |i| Json::Int(i.into())),
        serde_json::Value::String(s) => s.as_str().into(),
        serde_json::Value::Array(a) => Json::List(a.iter().map(json_of).collect()),
        serde_json::Value::Object(m) => {
            let mut o = Obj::new();
            for (k, v) in m {
                o.set(k.as_str(), json_of(v));
            }
            Json::Obj(o)
        }
    }
}

fn read_json_map(path: &Path) -> Result<serde_json::Map<String, serde_json::Value>, String> {
    let text = read(path)?;
    match serde_json::from_slice(&text).map_err(|e| e.to_string())? {
        serde_json::Value::Object(m) => Ok(m),
        _ => Err(format!("{}: expected a JSON object", path.display())),
    }
}

/// The discovery, lift and checks. An `Err` aborts generation (the Python's
/// `ValueError`/`OSError` path); the state keeps what was found.
#[allow(clippy::too_many_lines, reason = "build_programs, step by step")]
fn generate(
    args: &Args,
    s: &mut State,
    inputs: &[String],
    stage: &Path,
    destination: &Path,
    registry: &Path,
    out: &mut String,
) -> Result<bool, String> {
    if args.skip_lift {
        return Err("--input always generates fresh code; --skip-lift is incompatible".into());
    }
    let ident = !args.register_fn.is_empty()
        && !args.register_fn.starts_with(|c: char| c.is_ascii_digit())
        && args
            .register_fn
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '_');
    if !ident {
        return Err("--register-fn must be a C identifier".into());
    }
    let exe = std::env::current_exe().map_err(|e| e.to_string())?;
    let handled = match &args.handled {
        Some(p) => read_json_map(p)?,
        None => serde_json::Map::new(),
    };
    let pinned = args
        .image_ids
        .as_ref()
        .map(|p| read_json_map(p))
        .transpose()?;
    if !handled
        .values()
        .all(|v| v.as_str().is_some_and(|s| !s.is_empty()))
    {
        return Err("--handled maps sha256 to a non-empty reason".into());
    }
    let pinned: Option<HashMap<String, i64>> = match pinned {
        None => None,
        Some(m) => {
            let ids: Vec<Option<i64>> = m
                .values()
                .map(|v| v.as_i64().filter(|&i| 0 < i && i < 0x8000_0000))
                .collect();
            let distinct: BTreeSet<_> = ids.iter().collect();
            if ids.iter().any(Option::is_none) || distinct.len() != ids.len() {
                return Err("--image-ids maps sha256 to distinct positive image ids".into());
            }
            Some(
                m.iter()
                    .filter_map(|(k, v)| Some((k.clone(), v.as_i64()?)))
                    .collect(),
            )
        }
    };
    let exe_bytes = read(&exe)?;
    s.provenance = Obj::new()
        .with(
            "tools",
            Json::Obj(Obj::new().with(exe.display().to_string(), sha256(&exe_bytes).into())),
        )
        .with(
            "compiler",
            format!("perihelion-compiler {}", env!("CARGO_PKG_VERSION")).into(),
        )
        .with(
            "options",
            Json::Obj(
                Obj::new()
                    .with("register_fn", args.register_fn.as_str().into())
                    .with("constructor", Json::Bool(args.constructor))
                    .with(
                        "extra_funcs",
                        Json::List(args.extra_funcs.iter().map(|x| x.as_str().into()).collect()),
                    )
                    .with("allow_partial", Json::Bool(args.allow_partial))
                    .with(
                        "handled",
                        json_of(&serde_json::Value::Object(handled.clone())),
                    )
                    .with(
                        "image_ids",
                        args.image_ids.as_ref().map_or(Json::Null, |p| {
                            read_json_map(p)
                                .map_or(Json::Null, |m| json_of(&serde_json::Value::Object(m)))
                        }),
                    ),
            ),
        );

    for path in inputs {
        let buf = match fs::read(path) {
            Ok(b) => b,
            Err(e) => {
                s.errors.push(os_err(&e, Path::new(path)));
                continue;
            }
        };
        s.inputs.push(Json::Obj(
            Obj::new()
                .with("path", path.as_str().into())
                .with("sha256", sha256(&buf).into())
                .with("size", int(buf.len() as u64)),
        ));
        for (offset, found) in scan(&buf) {
            let occurrence = Json::Obj(
                Obj::new()
                    .with("path", path.as_str().into())
                    .with("offset", int(offset as u64)),
            );
            let info = match found {
                Ok(i) => i,
                Err(why) => {
                    s.entries.push(Entry::Invalid(
                        Obj::new()
                            .with("status", "invalid".into())
                            .with("reason", why.into())
                            .with("occurrences", Json::List(vec![occurrence])),
                    ));
                    continue;
                }
            };
            let end = offset.saturating_add(usize::try_from(info.size).unwrap_or(usize::MAX));
            let blob = buf[offset..end.min(buf.len())].to_vec();
            let digest = sha256(&blob);
            if let Some(p) = s.programs.get_mut(&digest) {
                if p.blob != blob {
                    return Err("SHA256 collision between distinct images".into());
                }
                if let Some(Json::List(occ)) = p.obj.get("occurrences").cloned() {
                    let mut occ = occ;
                    occ.push(occurrence);
                    p.obj.set("occurrences", Json::List(occ));
                }
                continue;
            }
            let name = format!("spu_{digest}");
            // Positive signed-int range, away from the legacy ids, unless pinned.
            let image_id = pinned
                .as_ref()
                .and_then(|m| m.get(&digest))
                .copied()
                .unwrap_or_else(|| {
                    0x1000_0000 | i64::from_str_radix(&digest[..7], 16).unwrap_or(0)
                });
            let obj = Obj::new()
                .with("name", name.as_str().into())
                .with("sha256", digest.as_str().into())
                .with("size", int(blob.len() as u64))
                .with("entry", int(info.entry))
                .with("image_id", Json::Int(image_id.into()))
                .with("fingerprint", format!("{:016X}", fnv1a64(&blob)).into())
                .with("status", "discovered".into())
                .with("occurrences", Json::List(vec![occurrence]));
            s.programs.insert(
                digest.clone(),
                Program {
                    obj,
                    digest: digest.clone(),
                    blob,
                    info,
                },
            );
            s.order.push(digest.clone());
            s.entries.push(Entry::Program(digest));
        }
    }

    // Runtime keys cannot tell colliding programs apart.
    let mut owners: BTreeMap<String, Vec<String>> = BTreeMap::new();
    let mut ids: BTreeMap<i64, Vec<String>> = BTreeMap::new();
    for (digest, p) in &mut s.programs {
        if let [x] = p.info.executable.as_slice() {
            let lo = usize::try_from(x.off)
                .unwrap_or(usize::MAX)
                .min(p.blob.len());
            let hi = usize::try_from(x.off + x.filesz)
                .unwrap_or(usize::MAX)
                .min(p.blob.len());
            let tf = format!("{:016X}", fnv1a64(&p.blob[lo..hi.max(lo)]));
            p.obj.set("text_fingerprint", tf.into());
        }
        let mut keys = BTreeSet::new();
        for k in ["fingerprint", "text_fingerprint"] {
            if let Some(Json::Str(v)) = p.obj.get(k) {
                keys.insert(v.clone());
            }
        }
        for k in keys {
            owners.entry(k).or_default().push(digest.clone());
        }
        ids.entry(p.image_id()).or_default().push(digest.clone());
    }
    for group in owners.values().chain(ids.values()) {
        if group.len() > 1 {
            for d in group {
                if let Some(p) = s.programs.get_mut(d) {
                    p.mark(
                        "unsupported",
                        "ambiguous runtime fingerprint or image-id collision",
                    );
                }
            }
        }
    }
    for d in &s.order {
        let Some(p) = s.programs.get_mut(d) else {
            continue;
        };
        if p.status() != "discovered" {
            continue;
        }
        if let Some(reason) = handled.get(d).and_then(|v| v.as_str()) {
            p.mark("handled", reason);
            p.obj.remove("image_id");
        } else if pinned.as_ref().is_some_and(|m| !m.contains_key(d)) {
            p.mark("unsupported", "no pinned image id (--image-ids)");
        }
    }
    let stale: BTreeSet<&String> = handled
        .keys()
        .chain(pinned.iter().flat_map(HashMap::keys))
        .filter(|k| !s.programs.contains_key(*k))
        .collect();
    if !stale.is_empty() {
        s.errors.push(format!(
            "--handled/--image-ids name programs that were not discovered: {}",
            stale.into_iter().cloned().collect::<Vec<_>>().join(", ")
        ));
    }
    let names: BTreeSet<String> = s.programs.keys().map(|d| format!("spu_{d}")).collect();
    let mut extra: HashMap<String, Vec<i64>> = HashMap::new();
    for spec in &args.extra_funcs {
        let (name, value) = spec.split_once('=').unwrap_or((spec, ""));
        if !spec.contains('=') || !names.contains(name) {
            return Err("--extra-funcs requires discovered content name=ADDR[,ADDR...]".into());
        }
        let addrs = value
            .split(',')
            .map(|x| {
                parse_int0(x.trim())
                    .ok_or_else(|| format!("invalid literal for int() with base 0: '{}'", x.trim()))
            })
            .collect::<Result<Vec<_>, _>>()?;
        extra.insert(name.to_string(), addrs);
    }

    let mut imgs = Vec::new();
    let digests: Vec<String> = s.programs.keys().cloned().collect();
    for digest in &digests {
        let Some(p) = s.programs.get_mut(digest) else {
            continue;
        };
        if matches!(p.status(), "unsupported" | "handled") {
            continue;
        }
        let name = format!("spu_{}", p.digest);
        let prefix = format!("{name}_");
        let outdir = stage.join(&name);
        fs::create_dir(&outdir).map_err(|e| os_err(&e, &outdir))?;
        write(&outdir.join("image.elf"), &p.blob)?;
        match lift_one(
            p,
            &name,
            &prefix,
            &outdir,
            extra.get(&name),
            args.merge_chunks,
        ) {
            Ok(()) => {
                p.obj.set("status", "registered".into());
                imgs.push(Image {
                    name: name.clone(),
                    prefix,
                    fp: u64::from_str_radix(&fnv_hex(p, "fingerprint"), 16).unwrap_or(0),
                    entry: p.info.entry,
                    text_fp: u64::from_str_radix(&fnv_hex(p, "text_fingerprint"), 16).ok(),
                    id: Some(p.image_id()),
                });
            }
            Err(why) => p.mark("unsupported", &why),
        }
    }
    let registrations: usize = imgs
        .iter()
        .map(|i| if i.text_fp == Some(i.fp) { 1 } else { 2 })
        .sum();
    if registrations > 256 {
        s.errors
            .push("generated registrations exceed default runtime capacity (256)".into());
    }
    let functions: usize = s
        .programs
        .values()
        .filter(|p| p.status() == "registered")
        .map(|p| {
            match p.obj.get("diagnostics").and_then(|d| match d {
                Json::Obj(o) => o.get("functions"),
                _ => None,
            }) {
                Some(Json::List(f)) => f.len(),
                _ => 0,
            }
        })
        .sum();
    if functions > 262_144 {
        s.errors
            .push("generated functions exceed default runtime registry capacity (262144)".into());
    }
    s.complete = s.errors.is_empty()
        && s.entries.iter().all(|e| match e {
            Entry::Program(d) => matches!(s.programs[d].status(), "registered" | "handled"),
            Entry::Invalid(_) => false,
        });
    let usable = s.errors.is_empty() && (s.complete || args.allow_partial);
    let regname = registry.file_name().unwrap_or_default();
    if usable {
        let reg = Registry {
            out: &stage.join(regname),
            title: "discovered SPU programs",
            register_fn: &args.register_fn,
            constructor: args.constructor,
        };
        out.push_str(&write_registry(&reg, &imgs)?);
        let mut cmake = String::from("set(SPU_GENERATED_SOURCES\n");
        for src in imgs
            .iter()
            .map(|i| destination.join(&i.name).join("spu_recomp.c"))
            .chain([registry.to_path_buf()])
        {
            let _ = writeln!(cmake, "  [==[{}]==]", src.display());
        }
        cmake.push_str(")\n");
        write(&stage.join("sources.cmake"), cmake)?;
    } else {
        for p in s.programs.values_mut() {
            if p.status() == "registered" {
                p.mark(
                    "generated",
                    "registration omitted because coverage is incomplete",
                );
            }
        }
    }
    for p in s.programs.values_mut() {
        let dir = stage.join(format!("spu_{}", p.digest));
        if dir.exists() {
            let mut files: Vec<PathBuf> = fs::read_dir(&dir)
                .map_err(|e| os_err(&e, &dir))?
                .filter_map(Result::ok)
                .map(|e| e.path())
                .filter(|f| f.is_file())
                .collect();
            files.sort();
            let mut o = Obj::new();
            for f in files {
                let rel = f.strip_prefix(stage).unwrap_or(&f).display().to_string();
                o.set(rel, sha256(&read(&f)?).into());
            }
            p.obj.set("outputs", Json::Obj(o));
        }
    }
    let mut outputs = Obj::new();
    for f in [Path::new(regname), Path::new("sources.cmake")] {
        let full = stage.join(f);
        if full.is_file() {
            outputs.set(f.display().to_string(), sha256(&read(&full)?).into());
        }
    }
    s.outputs = Some(outputs);
    Ok(usable)
}

fn fnv_hex(p: &Program, key: &str) -> String {
    match p.obj.get(key) {
        Some(Json::Str(s)) => s.clone(),
        _ => String::new(),
    }
}

/// Lifts one program into `outdir` and checks the result; `Err` is the reason it is
/// unsupported.
fn lift_one(
    p: &mut Program,
    name: &str,
    prefix: &str,
    outdir: &Path,
    extra: Option<&Vec<i64>>,
    merge_chunks: bool,
) -> Result<(), String> {
    let ranges = code_ranges(&p.info)?;
    let found = detect(&p.blob, None, false)?;
    let ranges_i: Vec<(i64, i64)> = ranges
        .iter()
        .map(|&(a, b)| (i64::try_from(a).unwrap_or(0), i64::try_from(b).unwrap_or(0)))
        .collect();
    let bounds: BTreeSet<(i64, i64)> = found
        .funcs
        .iter()
        .flat_map(|&(s, e)| {
            ranges_i
                .iter()
                .map(move |&(a, b)| (s.max(a), e.min(b)))
                .filter(|(lo, hi)| lo < hi)
        })
        .collect();
    for &address in extra.into_iter().flatten() {
        if !ranges_i
            .iter()
            .any(|&(a, b)| a <= address && address < b && address % 4 == 0)
        {
            return Err("extra function address is outside executable ranges".into());
        }
    }
    p.obj.set(
        "executable_ranges",
        Json::List(
            ranges
                .iter()
                .map(|&(a, b)| Json::List(vec![int(a), int(b)]))
                .collect(),
        ),
    );
    let off = usize::try_from(found.text_off)
        .unwrap_or(0)
        .min(p.blob.len());
    let code = &p.blob[off..off.saturating_add(found.size).min(p.blob.len())];
    write(&outdir.join("code.bin"), code)?;
    let funcs = Json::List(
        bounds
            .iter()
            .map(|&(s, e)| {
                Json::Obj(
                    Obj::new()
                        .with("start", Json::Int(s.into()))
                        .with("end", Json::Int(e.into())),
                )
            })
            .collect(),
    );
    write(&outdir.join("functions.json"), dumps_indent(&funcs, None))?;
    let la = LiftArgs {
        input: Some(outdir.join("code.bin")),
        base: found.base,
        functions: Some(outdir.join("functions.json")),
        symbol_prefix: prefix.to_string(),
        report: Some(outdir.join("lift.json")),
        output: outdir.to_path_buf(),
        extra_funcs: extra.map_or_else(String::new, |v| {
            v.iter()
                .map(|a| format!("{a:#x}"))
                .collect::<Vec<_>>()
                .join(",")
        }),
        merge_chunks,
        ..LiftArgs::default()
    };
    let r = match lift(&la) {
        Ok(r) => r,
        Err(e) => {
            write(&outdir.join("lift.log"), format!("spu_lifter: {e}\n"))?;
            return Err(format!("lifter failed; see {name}/lift.log"));
        }
    };
    write(
        &outdir.join("lift.log"),
        format!("{}{}", r.stdout, r.stderr),
    )?;
    p.obj.set("diagnostics", r.report.clone());
    if r.unsupported != 0 {
        return Err("unsupported instructions emitted by lifter".into());
    }
    let starts: BTreeSet<u32> = r.functions.iter().map(|&(s, _)| s).collect();
    if u32::try_from(p.info.entry).map_or(true, |e| !starts.contains(&e)) {
        return Err("lifter did not generate the ELF entry".into());
    }
    if r.functions.iter().any(|&(s, e)| {
        !ranges
            .iter()
            .any(|&(a, b)| a <= u64::from(s) && s < e && u64::from(e) <= b)
    }) {
        return Err("generated function extends beyond executable ranges".into());
    }
    if !r.targets.is_subset(&starts) {
        return Err("direct branch/call targets lack generated function entries".into());
    }
    for f in ["spu_recomp.c", "spu_recomp.h"] {
        if !outdir.join(f).is_file() {
            return Err(format!("lifter output missing {f}"));
        }
        debase_includes(&outdir.join(f));
    }
    let expected = format!("{prefix}spu_func_{:08X}(", p.info.entry);
    let text = |f: &str| read(&outdir.join(f)).map(|b| String::from_utf8_lossy(&b).into_owned());
    if text("spu_recomp.c")?.contains("/* TODO spu:") {
        return Err("unresolved instruction or branch emitted by lifter".into());
    }
    if !text("spu_recomp.h")?.contains(&expected) {
        return Err("generated header is missing entry symbol".into());
    }
    Ok(())
}

/// `build_programs`: the `--input` mode. Returns the exit code.
pub fn main(args: &Args) -> u8 {
    match build(args) {
        Ok(code) => code,
        Err(e) => {
            eprintln!("{e}");
            1
        }
    }
}

fn build(args: &Args) -> Result<u8, String> {
    let destination = std::path::absolute(&args.lifted).map_err(|e| e.to_string())?;
    let registry = std::path::absolute(&args.out).map_err(|e| e.to_string())?;
    if destination.is_symlink() {
        return Err("--input output directory must not be a symlink".into());
    }
    if registry.parent() != Some(destination.as_path()) {
        return Err("--input --out must be directly inside the owned --lifted directory".into());
    }
    if destination.exists() && fs::read_dir(&destination).is_ok_and(|mut d| d.next().is_some()) {
        let owned = fs::read(destination.join("inventory.json"))
            .ok()
            .and_then(|b| serde_json::from_slice::<serde_json::Value>(&b).ok())
            .is_some_and(|v| {
                v.get("generator").and_then(|g| g.as_str()) == Some("build_spu_workloads")
                    && v.get("schema_version").and_then(serde_json::Value::as_i64) == Some(1)
            });
        if !owned {
            return Err(
                "--input requires an empty or previously generated output directory".into(),
            );
        }
    }
    let inputs: Vec<String> = args
        .input
        .iter()
        .map(|p| {
            fs::canonicalize(p)
                .or_else(|_| std::path::absolute(p))
                .map_or_else(|_| p.display().to_string(), |p| p.display().to_string())
        })
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    let dest_real = fs::canonicalize(&destination).unwrap_or_else(|_| destination.clone());
    if inputs.iter().any(|p| Path::new(p).starts_with(&dest_real)) {
        return Err("input files must be outside the owned output directory".into());
    }
    let parent = destination.parent().unwrap_or_else(|| Path::new("/"));
    fs::create_dir_all(parent).map_err(|e| os_err(&e, parent))?;
    let stage = make_stage(parent, &destination)?;
    let mut s = State {
        inputs: Vec::new(),
        entries: Vec::new(),
        errors: Vec::new(),
        provenance: Obj::new(),
        programs: BTreeMap::new(),
        order: Vec::new(),
        complete: false,
        outputs: None,
    };
    let mut out = String::new();
    let result = generate(
        args,
        &mut s,
        &inputs,
        &stage,
        &destination,
        &registry,
        &mut out,
    );
    print!("{out}");
    let finish = |s: &State| -> Result<(), String> {
        write(
            &stage.join("inventory.json"),
            dumps_indent(&s.inventory(), Some(2)) + "\n",
        )?;
        publish(&stage, &destination)
    };
    let code = match result.and_then(|usable| finish(&s).map(|()| usable)) {
        Ok(usable) => {
            let registered = if usable {
                s.programs
                    .values()
                    .filter(|p| p.status() == "registered")
                    .count()
            } else {
                0
            };
            println!(
                "[build_spu_workloads] {registered}/{} candidates registered; complete={}; report={}",
                s.entries.len(),
                if s.complete { "True" } else { "False" },
                destination.join("inventory.json").display()
            );
            u8::from(!usable)
        }
        Err(error) => {
            s.complete = false;
            s.errors.push(error.clone());
            let regname = registry.file_name().unwrap_or_default();
            let _ = fs::remove_file(stage.join(regname));
            let _ = fs::remove_file(stage.join("sources.cmake"));
            let published = finish(&s);
            eprintln!("[build_spu_workloads] generation failed: {error}");
            if let Err(e) = published {
                eprintln!("{e}");
            }
            1
        }
    };
    if stage.exists() {
        let _ = fs::remove_dir_all(&stage);
    }
    Ok(code)
}

/// `tempfile.mkdtemp(prefix=NAME + '.stage-', dir=parent)`.
fn make_stage(parent: &Path, destination: &Path) -> Result<PathBuf, String> {
    let name = destination
        .file_name()
        .map_or_else(String::new, |n| n.to_string_lossy().into_owned());
    let seed = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    for k in 0..100u32 {
        let p = parent.join(format!(
            "{name}.stage-{:x}{k}",
            seed ^ u128::from(std::process::id())
        ));
        match fs::create_dir(&p) {
            Ok(()) => return Ok(p),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {}
            Err(e) => return Err(os_err(&e, &p)),
        }
    }
    Err("could not create a stage directory".into())
}

#[cfg(test)]
mod tests {
    //! `test_spu_program_pipeline.py` on its synthetic ELFs (the cases that need a C
    //! compiler or `cmake` stay in `ps3recomp`).
    use super::super::spu_workloads::{Args, build_images};
    use super::{main, sha256};
    use serde_json::Value;
    use std::fs;
    use std::path::{Path, PathBuf};

    fn put32(d: &mut [u8], o: usize, v: u32) {
        d[o..o + 4].copy_from_slice(&v.to_be_bytes());
    }
    fn put16(d: &mut [u8], o: usize, v: u16) {
        d[o..o + 2].copy_from_slice(&v.to_be_bytes());
    }

    #[derive(Default, Clone, Copy)]
    struct Shape {
        bad_bounds: bool,
        unsupported: bool,
        multi: bool,
        rodata: bool,
    }

    /// `il $3,VALUE; bi $0` as an SPU ELF at local-store 0x100 (the Python test's `elf()`).
    fn elf(value: u32, s: Shape) -> Vec<u8> {
        let mut code = Vec::new();
        code.extend(
            if s.unsupported {
                0x0100_0000
            } else {
                0x4080_0003 | (value << 7)
            }
            .to_be_bytes(),
        );
        code.extend(0x3500_0000u32.to_be_bytes());
        let payload = 0x100;
        let tail = if s.rodata || s.multi { 8 } else { 0 };
        let mut d = vec![0u8; payload + code.len() + tail];
        d[..7].copy_from_slice(b"\x7fELF\x01\x02\x01");
        let shoff = if s.rodata { d.len() } else { 0 };
        put16(&mut d, 16, 2);
        put16(&mut d, 18, 23);
        put32(&mut d, 20, 1);
        put32(&mut d, 24, 0x100);
        put32(&mut d, 28, 52);
        put32(&mut d, 32, u32::try_from(shoff).unwrap_or(0));
        put16(&mut d, 40, 52);
        put16(&mut d, 42, 32);
        put16(&mut d, 44, if s.multi { 2 } else { 1 });
        put16(&mut d, 46, if s.rodata { 40 } else { 0 });
        put16(&mut d, 48, if s.rodata { 2 } else { 0 });
        let rl = if s.rodata { 8 } else { 0 };
        let filesz = if s.bad_bounds { 0x10000 } else { 8 + rl };
        for (k, v) in [1, 0x100, 0x100, 0, filesz, 8 + rl, 5, 16]
            .into_iter()
            .enumerate()
        {
            put32(&mut d, 52 + 4 * k, v);
        }
        d[payload..payload + 8].copy_from_slice(&code);
        if s.multi {
            for (k, v) in [1, 0x108, 0x200, 0, 8, 8, 5, 16].into_iter().enumerate() {
                put32(&mut d, 84 + 4 * k, v);
            }
            d[payload + 8..].copy_from_slice(&code);
        }
        if s.rodata {
            d[payload + 8..payload + 16].copy_from_slice(&[1, 0, 0, 0, 1, 0, 0, 0]);
            for sh in [
                [0, 1, 6, 0x100, 0x100, 8, 0, 0, 4, 0],
                [0, 1, 2, 0x108, 0x108, 8, 0, 0, 4, 0],
            ] {
                d.extend(sh.iter().flat_map(|v: &u32| v.to_be_bytes()));
            }
        }
        d
    }

    fn plain(value: u32) -> Vec<u8> {
        elf(value, Shape::default())
    }

    struct Fixture {
        root: PathBuf,
        output: PathBuf,
    }

    impl Fixture {
        fn new(name: &str) -> Self {
            let root = std::env::temp_dir().join(format!(
                "perihelion-spu-pipeline-{name}-{}",
                std::process::id()
            ));
            let _ = fs::remove_dir_all(&root);
            fs::create_dir_all(&root).unwrap_or_else(|e| panic!("{e}"));
            let output = root.join("generated");
            Self { root, output }
        }

        fn run(&self, blob: &[u8], partial: bool, extra: impl FnOnce(&mut Args)) -> u8 {
            let input = self.root.join("input.bin");
            fs::write(&input, blob).unwrap_or_else(|e| panic!("{e}"));
            let mut args = Args {
                input: vec![input],
                lifted: self.output.clone(),
                out: self.output.join("spu_workloads.c"),
                register_fn: "spu_register_all".into(),
                title: "spu".into(),
                allow_partial: partial,
                ..Args::default()
            };
            extra(&mut args);
            main(&args)
        }

        fn manifest(&self) -> Value {
            serde_json::from_slice(
                &fs::read(self.output.join("inventory.json")).unwrap_or_default(),
            )
            .unwrap_or(Value::Null)
        }

        fn programs(&self) -> Vec<Value> {
            self.manifest()["programs"]
                .as_array()
                .cloned()
                .unwrap_or_default()
        }

        fn has(&self, f: &str) -> bool {
            self.output.join(f).exists()
        }

        fn write(&self, name: &str, text: &str) -> PathBuf {
            let p = self.root.join(name);
            fs::write(&p, text).unwrap_or_else(|e| panic!("{e}"));
            p
        }
    }

    impl Drop for Fixture {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.root);
        }
    }

    fn statuses(ps: &[Value]) -> Vec<String> {
        let mut v: Vec<String> = ps
            .iter()
            .map(|p| p["status"].as_str().unwrap_or("").to_string())
            .collect();
        v.sort();
        v
    }

    #[test]
    fn exact_dedup_and_same_address_isolation() {
        let f = Fixture::new("dedup");
        let blob = [b"prefix".to_vec(), plain(7), plain(9), plain(7)].concat();
        assert_eq!(f.run(&blob, false, |_| {}), 0);
        assert_eq!(f.manifest()["complete"], Value::Bool(true));
        let ps = f.programs();
        assert_eq!(ps.len(), 2);
        let occ: usize = ps
            .iter()
            .map(|p| p["occurrences"].as_array().map_or(0, Vec::len))
            .sum();
        assert_eq!(occ, 3);
        assert_ne!(ps[0]["image_id"], ps[1]["image_id"]);
        for p in &ps {
            assert!(p["image_id"].as_i64().unwrap_or(0) > 22);
            assert_eq!(p["status"], "registered");
            assert!(f.has(&format!(
                "{}/spu_recomp.c",
                p["name"].as_str().unwrap_or("")
            )));
        }
        assert!(f.has("sources.cmake"));
    }

    #[test]
    fn bad_bounds_and_unsupported_are_reported_without_registration() {
        let f = Fixture::new("bad");
        for (shape, status) in [
            (
                Shape {
                    bad_bounds: true,
                    ..Shape::default()
                },
                "invalid",
            ),
            (
                Shape {
                    unsupported: true,
                    ..Shape::default()
                },
                "unsupported",
            ),
            (
                Shape {
                    multi: true,
                    ..Shape::default()
                },
                "unsupported",
            ),
        ] {
            assert_ne!(f.run(&elf(7, shape), false, |_| {}), 0);
            assert_eq!(f.manifest()["complete"], Value::Bool(false));
            assert_eq!(f.programs()[0]["status"], status);
            assert!(!f.has("spu_workloads.c") && !f.has("sources.cmake"));
        }
    }

    #[test]
    fn partial_is_explicit_and_rodata_is_not_lifted() {
        let f = Fixture::new("partial");
        let blob = [
            elf(
                7,
                Shape {
                    rodata: true,
                    ..Shape::default()
                },
            ),
            elf(
                7,
                Shape {
                    unsupported: true,
                    ..Shape::default()
                },
            ),
        ]
        .concat();
        assert_eq!(f.run(&blob, true, |_| {}), 0);
        assert_eq!(f.manifest()["complete"], Value::Bool(false));
        let ps = f.programs();
        assert_eq!(statuses(&ps), ["registered", "unsupported"]);
        let reg = ps
            .iter()
            .find(|p| p["status"] == "registered")
            .cloned()
            .unwrap_or(Value::Null);
        let src = fs::read_to_string(
            f.output
                .join(reg["name"].as_str().unwrap_or(""))
                .join("spu_recomp.c"),
        )
        .unwrap_or_default();
        assert!(!src.is_empty() && !src.contains("TODO spu"));
    }

    #[test]
    fn fresh_rerun_cannot_register_stale_code() {
        let f = Fixture::new("rerun");
        assert_eq!(f.run(&plain(7), false, |_| {}), 0);
        let old = f.programs()[0]["name"].as_str().unwrap_or("").to_string();
        assert_ne!(
            f.run(
                &elf(
                    7,
                    Shape {
                        unsupported: true,
                        ..Shape::default()
                    }
                ),
                false,
                |_| {}
            ),
            0
        );
        assert!(!f.has(&old) && !f.has("spu_workloads.c"));
    }

    #[test]
    fn ambiguous_text_fingerprint_is_rejected() {
        let f = Fixture::new("ambiguous");
        let a = plain(7);
        let mut b = a.clone();
        b[15] = 1;
        assert_ne!(f.run(&[a, b].concat(), false, |_| {}), 0);
        assert!(f.programs().iter().all(|p| p["status"] == "unsupported"));
        assert!(!f.has("spu_workloads.c"));
    }

    #[test]
    fn strict_mixed_inventory_omits_all_registrations() {
        let f = Fixture::new("strict");
        let blob = [
            plain(7),
            elf(
                7,
                Shape {
                    unsupported: true,
                    ..Shape::default()
                },
            ),
        ]
        .concat();
        assert_ne!(f.run(&blob, false, |_| {}), 0);
        assert_eq!(statuses(&f.programs()), ["generated", "unsupported"]);
        assert!(!f.has("spu_workloads.c"));
    }

    #[test]
    fn changed_generation_options_cannot_leave_stale_registry() {
        let f = Fixture::new("options");
        assert_eq!(f.run(&plain(7), false, |_| {}), 0);
        assert_ne!(
            f.run(&plain(7), false, |a| a
                .extra_funcs
                .push("unknown=0x100".into())),
            0
        );
        assert!(!f.has("spu_workloads.c"));
        assert_eq!(f.manifest()["complete"], Value::Bool(false));
        assert!(!f.manifest()["errors"].as_array().is_none_or(Vec::is_empty));
    }

    #[test]
    fn missing_lifted_entry_is_an_explicit_failure() {
        let f = Fixture::new("entry");
        let mut blob = plain(7);
        let symbol_offset = blob.len();
        blob.extend([0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 8, 2, 0, 0, 0]);
        let section_offset = blob.len();
        for sh in [
            [0, 1, 6, 0x100, 0x100, 8, 0, 0, 4, 0],
            [
                0,
                2,
                0,
                0,
                u32::try_from(symbol_offset).unwrap_or(0),
                16,
                0,
                0,
                4,
                16,
            ],
        ] {
            blob.extend(sh.iter().flat_map(|v: &u32| v.to_be_bytes()));
        }
        put32(&mut blob, 24, 0x104);
        put32(&mut blob, 32, u32::try_from(section_offset).unwrap_or(0));
        put16(&mut blob, 46, 40);
        put16(&mut blob, 48, 2);
        assert_ne!(f.run(&blob, false, |_| {}), 0);
        assert!(
            f.programs()[0]["reason"]
                .as_str()
                .unwrap_or("")
                .contains("ELF entry")
        );
        assert!(!f.has("spu_workloads.c"));
    }

    #[test]
    fn handled_programs_are_covered_without_a_second_registration() {
        let f = Fixture::new("handled");
        let (a, b) = (plain(7), plain(9));
        let (da, db) = (sha256(&a), sha256(&b));
        let handled = f.write(
            "handled.json",
            &format!("{{\"{da}\": \"registered by the title build as image 102\"}}"),
        );
        assert_eq!(
            f.run(&[a, b].concat(), false, |x| x.handled = Some(handled)),
            0
        );
        assert_eq!(f.manifest()["complete"], Value::Bool(true));
        let ps = f.programs();
        let by = |d: &str| {
            ps.iter()
                .find(|p| p["sha256"] == d)
                .cloned()
                .unwrap_or(Value::Null)
        };
        assert_eq!(by(&da)["status"], "handled");
        assert_eq!(
            by(&da)["reason"],
            "registered by the title build as image 102"
        );
        assert!(!f.has(by(&da)["name"].as_str().unwrap_or("")));
        assert_eq!(by(&db)["status"], "registered");
        let registry = fs::read_to_string(f.output.join("spu_workloads.c")).unwrap_or_default();
        assert!(!registry.contains(by(&da)["fingerprint"].as_str().unwrap_or("?")));
        assert!(registry.contains(by(&db)["fingerprint"].as_str().unwrap_or("?")));
    }

    #[test]
    fn pinned_image_ids_are_used_and_required() {
        let f = Fixture::new("pinned");
        let (a, b) = (plain(7), plain(9));
        let (da, db) = (sha256(&a), sha256(&b));
        let blob = [a, b].concat();
        let ids = f.write("ids.json", &format!("{{\"{da}\": 120, \"{db}\": 121}}"));
        assert_eq!(f.run(&blob, false, |x| x.image_ids = Some(ids.clone())), 0);
        for p in f.programs() {
            let want = if p["sha256"] == da.as_str() { 120 } else { 121 };
            assert_eq!(p["image_id"], want);
        }
        let registry = fs::read_to_string(f.output.join("spu_workloads.c")).unwrap_or_default();
        assert!(registry.contains("spu_begin_image(120)"));
        f.write("ids.json", &format!("{{\"{da}\": 120}}"));
        assert_ne!(f.run(&blob, false, |x| x.image_ids = Some(ids)), 0);
        assert_eq!(f.manifest()["complete"], Value::Bool(false));
        let ps = f.programs();
        assert_eq!(
            ps.iter()
                .find(|p| p["sha256"] == db.as_str())
                .map(|p| p["status"].clone()),
            Some(Value::from("unsupported"))
        );
    }

    #[test]
    fn stale_handled_or_pinned_entries_fail() {
        let f = Fixture::new("stale");
        let stale = f.write(
            "stale.json",
            &format!("{{\"{}\": \"gone\"}}", "0".repeat(64)),
        );
        assert_ne!(f.run(&plain(7), false, |x| x.handled = Some(stale)), 0);
        assert_eq!(f.manifest()["complete"], Value::Bool(false));
        assert!(f.manifest()["errors"].as_array().is_some_and(|e| {
            e.iter()
                .any(|e| e.as_str().unwrap_or("").contains("not discovered"))
        }));
    }

    #[test]
    fn legacy_images_mode_still_builds() {
        let f = Fixture::new("images");
        let images = f.root.join("images");
        fs::create_dir_all(&images).unwrap_or_else(|e| panic!("{e}"));
        fs::write(images.join("sample.elf"), plain(7)).unwrap_or_else(|e| panic!("{e}"));
        let args = Args {
            lifted: f.output.clone(),
            out: f.output.join("registry.c"),
            register_fn: "spu_register_all".into(),
            title: "spu".into(),
            ..Args::default()
        };
        assert_eq!(build_images(&args, &images), Ok(()));
        let registry = fs::read_to_string(f.output.join("registry.c")).unwrap_or_default();
        assert!(registry.contains("sample_spu_func_00000100"));
        assert!(Path::new(&f.output.join("sample/spu_recomp.c")).exists());
    }
}

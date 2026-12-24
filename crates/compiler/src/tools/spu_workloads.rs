//! `tools/build_spu_workloads.py`: lift a title's SPU
//! images under per-image symbol prefixes and write the C registry that registers each
//! with the runtime's workload dispatch by FNV-1a-64 fingerprint. `--input` discovery is
//! [`super::spu_pipeline`].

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
    reason = "local-store casts and Python-shaped functions"
)]

use super::spu_lifter::cli::{Args as LiftArgs, run as lift};
use regex::Regex;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::LazyLock;

fn be16(b: &[u8], o: usize) -> u64 {
    b.get(o..o + 2)
        .map_or(0, |w| u64::from(u16::from_be_bytes([w[0], w[1]])))
}

fn be32(b: &[u8], o: usize) -> u64 {
    b.get(o..o + 4).map_or(0, |w| {
        u64::from(u32::from_be_bytes([w[0], w[1], w[2], w[3]]))
    })
}

fn at(x: u64) -> usize {
    usize::try_from(x).unwrap_or(usize::MAX)
}

/// The on-disk extent over the section table and every `PT_LOAD` and non-`NOBITS`
/// section (`spu_elf_image_size()` in the runtime).
pub fn img_size(b: &[u8]) -> usize {
    let (phoff, shoff) = (be32(b, 0x1C), be32(b, 0x20));
    let (phes, phnum) = (be16(b, 0x2A), be16(b, 0x2C));
    let (shes, shnum) = (be16(b, 0x2E), be16(b, 0x30));
    let mut end = shoff + shnum * shes;
    for k in 0..phnum {
        let po = at(phoff + k * phes);
        if po.saturating_add(0x14) > b.len() {
            break;
        }
        end = end.max(be32(b, po + 4) + be32(b, po + 0x10));
    }
    for k in 0..shnum {
        let so = at(shoff + k * shes);
        if so.saturating_add(0x18) > b.len() {
            break;
        }
        if be32(b, so + 4) != 8 {
            end = end.max(be32(b, so + 0x10) + be32(b, so + 0x14));
        }
    }
    at(end).min(b.len())
}

/// FNV-1a 64 as `spu_workload_fingerprint()` computes it. Its offset basis is the
/// runtime's own 1469598103934665603 (the standard basis with its last digit dropped),
/// not the standard FNV one.
pub fn fnv1a64(b: &[u8]) -> u64 {
    b.iter().fold(0x1465_0FB0_739D_0383, |h, &x| {
        (h ^ u64::from(x)).wrapping_mul(0x0000_0100_0000_01B3)
    })
}

/// The fingerprint of the first executable `PT_LOAD`'s file bytes, what a raw SPU's
/// proxy-DMA load hands the runtime.
fn text_fp(b: &[u8]) -> Option<u64> {
    let (phoff, phes, phn) = (be32(b, 0x1C), be16(b, 0x2A), be16(b, 0x2C));
    (0..phn).find_map(|i| {
        let o = at(phoff + i * phes);
        (be32(b, o) == 1 && be32(b, o + 0x18) & 1 != 0).then(|| {
            let (off, fsz) = (at(be32(b, o + 4)), at(be32(b, o + 0x10)));
            let lo = off.min(b.len());
            fnv1a64(&b[lo..off.saturating_add(fsz).min(b.len())])
        })
    })
}

fn is_spu_elf(b: &[u8]) -> bool {
    b.len() >= 0x34 && &b[..4] == b"\x7fELF" && b[4] == 1 && b[5] == 2 && be16(b, 0x12) == 0x17
}

/// A C identifier from an image name.
pub fn sanitize(name: &str) -> String {
    let s: String = name
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect();
    if s.is_empty() || s.starts_with(|c: char| c.is_ascii_digit()) {
        format!("img_{s}")
    } else {
        s
    }
}

static INC_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r#"#include\s+"(?:\.\./)+runtime/spu/([A-Za-z0-9_]+\.h)""#)
        .unwrap_or_else(|e| unreachable!("{e}"))
});

/// Rewrites the lifter's `../../runtime/spu/X.h` includes to `X.h`, so the lifted tree
/// builds from anywhere with `runtime/spu` on the include path.
pub fn debase_includes(path: &Path) {
    let Ok(bytes) = fs::read(path) else { return };
    let txt = String::from_utf8_lossy(&bytes).replace('\u{FFFD}', "");
    let new = INC_RE.replace_all(&txt, "#include \"$1\"");
    if new != txt {
        let _ = fs::write(path, new.as_bytes());
    }
}

/// One registered image: name, symbol prefix, fingerprint, entry.
pub struct Image {
    pub name: String,
    pub prefix: String,
    pub fp: u64,
    pub entry: u64,
    /// The text-segment fingerprint, registered as `NAME.text` when present and nonzero.
    pub text_fp: Option<u64>,
    /// The image id; `None` numbers images from 1.
    pub id: Option<i64>,
}

/// The registry file's settings.
pub struct Registry<'a> {
    pub out: &'a Path,
    pub title: &'a str,
    pub register_fn: &'a str,
    pub constructor: bool,
}

/// `write_registry`: the C file registering `imgs`. Returns what it printed.
pub fn write_registry(r: &Registry<'_>, imgs: &[Image]) -> Result<String, String> {
    let base = r
        .out
        .file_name()
        .map_or_else(String::new, |n| n.to_string_lossy().into_owned());
    let mut l = vec![
        format!("/* {base} -- GENERATED by tools/build_spu_workloads.py."),
        format!(
            " * Registers the {} lifted SPU images of \"{}\" with the workload",
            imgs.len(),
            r.title
        ),
        " * dispatch registry (by FNV-1a-64 image fingerprint) and populates each image's".into(),
        " * indirect-branch table under a distinct image id. cellSpurs AddWorkload/".into(),
        " * CreateTask/RunJobChain call spu_workload_dispatch(), which fingerprints the".into(),
        " * guest image, finds the lifted entry here, and runs it on a fresh local store.".into(),
        " * Build note: add <repo>/runtime/spu to this target's include dirs (the lifted".into(),
        " * sources use bare #include \"spu_context.h\" etc.). */".into(),
        "#include \"spu_workload.h\"".into(),
        String::new(),
        "extern void spu_begin_image(int image_id);".into(),
        String::new(),
        "/* per-image extern decls (prefixed entry fn + recomp_register) */".into(),
    ];
    for i in imgs {
        l.push(format!(
            "extern void {}spu_func_{:08X}(spu_context*);",
            i.prefix, i.entry
        ));
        l.push(format!(
            "extern void {}spu_recomp_register(void);",
            i.prefix
        ));
    }
    l.push(String::new());
    l.push(format!("void {}(void)", r.register_fn));
    l.push("{".into());
    for (index, img) in (1..).zip(imgs) {
        let id = img.id.unwrap_or(index);
        let (p, e, n) = (&img.prefix, img.entry, &img.name);
        l.push(format!(
            "    spu_begin_image({id}); {p}spu_recomp_register();"
        ));
        l.push(format!(
            "    spu_workload_register_img(0x{:016X}ULL, {p}spu_func_{e:08X}, {id}, \"{n}\");",
            img.fp
        ));
        if let Some(t) = img.text_fp.filter(|&t| t != 0) {
            l.push(format!(
                "    spu_workload_register_img(0x{t:016X}ULL, {p}spu_func_{e:08X}, {id}, \"{n}.text\");"
            ));
        }
    }
    l.push("    spu_begin_image(0);".into());
    l.push("}".into());
    if r.constructor {
        l.push(String::new());
        l.push(
            "/* Auto-register at startup (before the game adds any SPURS workload/task). */".into(),
        );
        l.push(format!(
            "__attribute__((constructor)) static void {}_ctor(void)",
            r.register_fn
        ));
        l.push("{".into());
        l.push(format!("    {}();", r.register_fn));
        l.push("}".into());
    }
    l.push(String::new());
    let abs = std::path::absolute(r.out).map_err(|e| e.to_string())?;
    if let Some(dir) = abs.parent() {
        fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    }
    fs::write(r.out, l.join("\n")).map_err(|e| format!("{}: {e}", r.out.display()))?;
    Ok(format!(
        "[build_spu_workloads] wrote {} with {} images (register fn: {}{})\n",
        r.out.display(),
        imgs.len(),
        r.register_fn,
        if r.constructor { ", +constructor" } else { "" }
    ))
}

/// `build_spu_workloads.py`'s arguments.
#[derive(Clone, Debug, Default)]
#[allow(clippy::struct_excessive_bools, reason = "the Python's flags")]
pub struct Args {
    pub input: Vec<PathBuf>,
    pub images: Option<PathBuf>,
    pub lifted: PathBuf,
    pub out: PathBuf,
    pub register_fn: String,
    pub title: String,
    pub extra_funcs: Vec<String>,
    pub constructor: bool,
    pub relift: bool,
    pub skip_lift: bool,
    pub allow_partial: bool,
    pub merge_chunks: bool,
    pub handled: Option<PathBuf>,
    pub image_ids: Option<PathBuf>,
}

impl Args {
    /// Parses the Python's arguments (`--opt VALUE` or `--opt=VALUE`).
    pub fn parse(argv: &[String]) -> Result<Self, String> {
        let mut a = Self {
            register_fn: "spu_register_all".into(),
            title: "spu".into(),
            ..Self::default()
        };
        let (mut lifted, mut out) = (None, None);
        let mut it = argv.iter();
        while let Some(arg) = it.next() {
            let (key, inline) = match arg.split_once('=') {
                Some((k, v)) if k.starts_with("--") => (k, Some(v.to_string())),
                _ => (arg.as_str(), None),
            };
            let mut val = || {
                inline
                    .clone()
                    .or_else(|| it.next().cloned())
                    .ok_or_else(|| format!("argument {key}: expected one argument"))
            };
            match key {
                "--input" => a.input.push(val()?.into()),
                "--images" => a.images = Some(val()?.into()),
                "--lifted" => lifted = Some(PathBuf::from(val()?)),
                "--out" => out = Some(PathBuf::from(val()?)),
                "--register-fn" => a.register_fn = val()?,
                "--title" => a.title = val()?,
                // The lift runs in-process; the Python's lifter path has no meaning here.
                "--lifter" => {
                    val()?;
                }
                "--extra-funcs" => a.extra_funcs.push(val()?),
                "--handled" => a.handled = Some(val()?.into()),
                "--image-ids" => a.image_ids = Some(val()?.into()),
                "--constructor" => a.constructor = true,
                "--relift" => a.relift = true,
                "--skip-lift" => a.skip_lift = true,
                "--allow-partial" => a.allow_partial = true,
                "--merge-chunks" => a.merge_chunks = true,
                s => return Err(format!("unrecognized arguments: {s}")),
            }
        }
        match (a.input.is_empty(), &a.images) {
            (true, None) => {
                return Err("one of the arguments --input --images is required".into());
            }
            (false, Some(_)) => {
                return Err("argument --images: not allowed with argument --input".into());
            }
            _ => {}
        }
        let missing: Vec<&str> = [("--lifted", lifted.is_none()), ("--out", out.is_none())]
            .into_iter()
            .filter_map(|(n, m)| m.then_some(n))
            .collect();
        if !missing.is_empty() {
            return Err(format!(
                "the following arguments are required: {}",
                missing.join(", ")
            ));
        }
        a.lifted = lifted.unwrap_or_default();
        a.out = out.unwrap_or_default();
        Ok(a)
    }
}

/// `--images DIR`: lifts every `*.elf` there (unless already lifted) and writes the
/// registry. Prints as it goes; an `Err` is the Python's `sys.exit` message.
pub fn build_images(args: &Args, dir: &Path) -> Result<(), String> {
    let elfs = elf_files(dir);
    if elfs.is_empty() {
        return Err(format!(
            "[build_spu_workloads] no *.elf in {}",
            dir.display()
        ));
    }
    let mut extra = std::collections::HashMap::new();
    for spec in &args.extra_funcs {
        let (k, v) = spec.split_once('=').ok_or_else(|| {
            format!("[build_spu_workloads] --extra-funcs wants IMAGE=ADDR, got '{spec}'")
        })?;
        extra.insert(k.trim().to_string(), v.trim().to_string());
    }
    let mut imgs = Vec::new();
    for e in &elfs {
        let b = fs::read(e).map_err(|err| format!("{}: {err}", e.display()))?;
        if !is_spu_elf(&b) {
            println!("[build_spu_workloads] skip non-SPU ELF: {}", e.display());
            continue;
        }
        let img = e
            .file_stem()
            .map_or_else(String::new, |s| s.to_string_lossy().into_owned());
        let prefix = format!("{}_", sanitize(&img));
        let outdir = args.lifted.join(&img);
        let srcc = outdir.join("spu_recomp.c");
        if !args.skip_lift && (args.relift || !srcc.exists()) {
            fs::create_dir_all(&outdir).map_err(|err| format!("{}: {err}", outdir.display()))?;
            if args.merge_chunks
                && let Some(v) = extra.get(&img)
            {
                // (The Python printed this for every image with --merge-chunks and
                // failed on one without --extra-funcs.)
                println!("[build_spu_workloads] {img}: extra entries {v}");
            }
            println!("[build_spu_workloads] LIFT {img}  (prefix {prefix})");
            let la = LiftArgs {
                input: Some(e.clone()),
                auto_functions: Some(e.clone()),
                symbol_prefix: prefix.clone(),
                output: outdir.clone(),
                extra_funcs: extra.get(&img).cloned().unwrap_or_default(),
                merge_chunks: args.merge_chunks,
                ..LiftArgs::default()
            };
            match lift(&la) {
                Ok(r) => {
                    print!("{}", r.stdout);
                    eprint!("{}", r.stderr);
                }
                Err(err) => {
                    eprintln!("spu_lifter: {err}");
                    return Err(format!("[build_spu_workloads] lift FAILED for {img}"));
                }
            }
        }
        debase_includes(&outdir.join("spu_recomp.h"));
        debase_includes(&srcc);
        let sz = img_size(&b);
        imgs.push(Image {
            name: img,
            prefix,
            fp: fnv1a64(&b[..sz]),
            entry: be32(&b, 0x18),
            text_fp: text_fp(&b),
            id: None,
        });
    }
    if imgs.is_empty() {
        return Err("[build_spu_workloads] no SPU images lifted".into());
    }
    for i in &imgs {
        let hdr = args.lifted.join(&i.name).join("spu_recomp.h");
        let sym = format!("{}spu_func_{:08X}", i.prefix, i.entry);
        if let Ok(text) = fs::read(&hdr)
            && !String::from_utf8_lossy(&text).contains(&format!("{sym}("))
        {
            println!(
                "[build_spu_workloads] WARNING: entry symbol {sym} not found for {} (e_entry=0x{:X}); registration may not link",
                i.name, i.entry
            );
        }
    }
    let reg = Registry {
        out: &args.out,
        title: &args.title,
        register_fn: &args.register_fn,
        constructor: args.constructor,
    };
    print!("{}", write_registry(&reg, &imgs)?);
    Ok(())
}

/// `ps3-tools build-spu-workloads ARGS...`.
pub fn main(argv: &[String]) -> u8 {
    let args = match Args::parse(argv) {
        Ok(a) => a,
        Err(e) => {
            eprintln!("usage: build_spu_workloads [options]\nbuild_spu_workloads: error: {e}");
            return 2;
        }
    };
    if let Some(dir) = args.images.clone() {
        return match build_images(&args, &dir) {
            Ok(()) => 0,
            Err(e) => {
                eprintln!("{e}");
                1
            }
        };
    }
    super::spu_pipeline::main(&args)
}

/// The `*.elf` files in `dir` (not hidden), sorted, as `glob("*.elf")` lists them.
fn elf_files(dir: &Path) -> Vec<PathBuf> {
    let mut v: Vec<PathBuf> = fs::read_dir(dir).map_or_else(
        |_| Vec::new(),
        |rd| {
            rd.filter_map(Result::ok)
                .map(|e| e.path())
                .filter(|p| {
                    p.file_name().is_some_and(|n| {
                        let n = n.to_string_lossy();
                        !n.starts_with('.') && n.ends_with(".elf")
                    })
                })
                .collect()
        },
    );
    v.sort();
    v
}

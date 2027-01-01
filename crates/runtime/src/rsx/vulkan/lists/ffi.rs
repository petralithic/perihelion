//! The files of this run: for the threads that build what they list (`vulkan::pipelines`), and for the
//! draws, which add to them (`vulkan::programs`).
use super::lock;
use super::programs::{Programs, Record};
use super::regen::{self, Prepared, Regen};
use super::variants::{Variant, Variants};
use crate::rsx::be_proxy::prog_tls;
use crate::rsx::draw::programs::text::Inputs;
use crate::rsx::shader_cache::Id;
use crate::rsx::vulkan::pipelines::sibling;
use std::path::{Path, PathBuf};
use std::sync::{LazyLock, Mutex};
use std::time::Instant;

static VARIANTS: LazyLock<Mutex<Variants>> = LazyLock::new(Mutex::default);
static PROGRAMS: LazyLock<Mutex<Programs>> = LazyLock::new(Mutex::default);

/// Reads the pipeline list at `path` and keeps it open to add to: its variants, oldest first, and
/// whether some must be built whatever the driver's cache holds. `None` when it can't be written.
pub fn open_variants(path: &Path, clamps: bool) -> Option<(Vec<Variant>, bool)> {
    let Ok(opened) = Variants::open(path, clamps) else {
        eprintln!(
            "[RSX vulkan] pipeline list: cannot write {}; variants are not recorded",
            path.display()
        );
        return None;
    };
    eprintln!(
        "[RSX vulkan] pipeline list: {}, {} variants{}",
        path.display(),
        opened.records.len(),
        unwritable(opened.list.is_writable())
    );
    if opened.upgraded > 0 {
        eprintln!(
            "[RSX vulkan] pipeline list: {} variants take the blend constant now",
            opened.upgraded
        );
    }
    *lock(&VARIANTS) = opened.list;
    Some((opened.records, opened.upgraded > 0))
}

const fn unwritable(writable: bool) -> &'static str {
    if writable { "" } else { " (cannot write)" }
}

/// Records a variant that was built.
pub fn add_variant(v: &Variant) {
    lock(&VARIANTS).add(v);
}

/// The program list: `RSX_PROGRAM_LIST`, or the one beside the pipeline cache when that names none.
pub fn programs_path() -> Option<PathBuf> {
    std::env::var_os("RSX_PROGRAM_LIST")
        .filter(|p| !p.is_empty())
        .map(PathBuf::from)
        .or_else(|| sibling("program-list.bin"))
}

/// Opens the program list, to add to.
pub fn open_programs(path: &Path) {
    let list = Programs::open(path);
    eprintln!(
        "[RSX vulkan] program list: {}, {} programs{}",
        path.display(),
        list.len(),
        unwritable(list.is_writable())
    );
    *lock(&PROGRAMS) = list;
}

/// The record of the pair whose pipeline this thread is creating, when there is something to record:
/// for [`add_program`], once its SPIR-V is known.
pub fn claim() -> Option<Record> {
    let current = prog_tls::get();
    // SAFETY: the engine's own record on this thread.
    let [inputs, vertex, fragment] = unsafe { prog_tls::payloads(current) };
    if inputs.len() != size_of::<Inputs>() {
        return None;
    }
    // SAFETY: as long as the struct, which is integers; read unaligned.
    let inputs = unsafe { inputs.as_ptr().cast::<Inputs>().read_unaligned() };
    lock(&PROGRAMS).claim(Record::new(inputs, vertex, fragment)?)
}

/// Writes it with its SPIR-V's names.
pub fn add_program(mut record: Record, spirv: [Id; 2]) {
    record.spirv = spirv;
    lock(&PROGRAMS).add(&record);
}

/// Generates the recorded programs again and adds the listed variants with this build's.
pub fn scan(records: &mut Vec<Variant>) -> Regen {
    let file = programs_path().and_then(|p| std::fs::read(p).ok());
    let mut regen = Regen::scan(&file.unwrap_or_default());
    regen.extend(records);
    if regen.programs > 0 {
        eprintln!(
            "[RSX vulkan] pipeline list: {} recorded programs generated again, {} shader stages \
             differ in this build, {} more variants to pre-warm ({} stages to translate first)",
            regen.programs,
            regen.changed,
            regen.added,
            regen.waiting()
        );
    }
    regen
}

/// Translates what the scan found no SPIR-V of, and adds variants once more. Runs for seconds.
pub fn translate(regen: &mut Regen, records: &mut Vec<Variant>, stopped: impl Fn() -> bool) {
    if regen.waiting() == 0 {
        return;
    }
    let from = Instant::now();
    let done = regen.translate(stopped);
    if done > 0 {
        regen.extend(records);
    }
    eprintln!(
        "[RSX vulkan] pipeline pre-warm: {done} shader stages translated for this build in {:.1} s, \
         {} variants added for it in all",
        from.elapsed().as_secs_f64(),
        regen.added
    );
}

/// [`regen::prepare`] on both files. `progress` gets how many programs are done, of how many.
pub fn prepare(records: &mut Vec<Variant>, progress: impl FnMut(usize, usize)) -> Prepared {
    let Some((at, file)) = programs_path().and_then(|p| std::fs::read(&p).ok().map(|f| (p, f)))
    else {
        return Prepared::default();
    };
    let from = Instant::now();
    let (done, renamed) = regen::prepare(&file, records, progress);
    let secs = from.elapsed().as_secs_f64();
    let warn = |path: &Path, written: std::io::Result<()>| {
        if written.is_err() {
            eprintln!(
                "[RSX vulkan] shader prepare: cannot rewrite {}",
                path.display()
            );
        }
    };
    if let Some(programs) = renamed {
        if let Some(at) = std::env::var_os("RSX_PIPELINE_LIST").filter(|p| !p.is_empty()) {
            let at = PathBuf::from(at);
            warn(&at, lock(&VARIANTS).rewrite(&at, records));
        }
        warn(&at, lock(&PROGRAMS).rewrite(&at, programs.into_iter()));
    }
    eprintln!(
        "[RSX vulkan] shader prepare: {} programs regenerated in {secs:.1} s: {} shader stages changed, \
         {} variants remapped, {} failed, {} from an older recorder",
        done.programs, done.changed, done.renamed, done.failed, done.skipped
    );
    done
}

/// Closes both files.
pub fn close() {
    *lock(&VARIANTS) = Variants::default();
    *lock(&PROGRAMS) = Programs::default();
}

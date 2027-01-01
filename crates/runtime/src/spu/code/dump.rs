//! Code nobody lifted, written out so that it can be.

use std::ffi::c_int;
use std::path::PathBuf;
use std::sync::{Mutex, OnceLock};

use super::table::Store;
use super::with_table;
use crate::spurs::lock;

/// The directory an environment variable names, read once into `cell`.
fn dir(cell: &'static OnceLock<Option<PathBuf>>, name: &str) -> Option<&'static PathBuf> {
    cell.get_or_init(|| {
        std::env::var_os(name)
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
    })
    .as_ref()
}

fn write(path: &PathBuf, bytes: &[u8]) {
    if let Err(e) = std::fs::write(path, bytes) {
        eprintln!("[spu-dump] {}: {e}", path.display());
    }
}

/// `SPU_DUMP_JOBS=<dir>`: a job a policy module ran that no lifted image has, as the whole local
/// store, once per job (told by the 16 bytes at LS 0x100, where jobs with a header start). A job
/// that is decompressed at run time is in no file to lift it from.
pub(super) fn unknown_job(ls: &Store, image: c_int, addr: u32) {
    /// Above this are a policy module's own stubs, written as it runs.
    const STUBS: u32 = 0x3_F000;
    static DIR: OnceLock<Option<PathBuf>> = OnceLock::new();
    static SEEN: Mutex<Vec<[u8; 16]>> = Mutex::new(Vec::new());
    let Some(d) = dir(&DIR, "SPU_DUMP_JOBS") else {
        return;
    };
    let id: [u8; 16] = *ls[0x100..].first_chunk().expect("inside the local store");
    let mut seen = lock(&SEEN);
    if addr >= STUBS || seen.len() >= 64 || seen.contains(&id) {
        return;
    }
    seen.push(id);
    let path = d.join(format!(
        "job_{:032x}_pc{addr:05X}.ls",
        u128::from_be_bytes(id)
    ));
    write(&path, ls);
    eprintln!(
        "[spu-dump] unlifted job in img {image} at LS 0x{addr:05X} -> {}",
        path.display()
    );
}

/// What a GET brings into local store, for the timeline and `SPU_DUMP_OVL`.
pub(super) fn streamed(ls: &Store, ea: u32, lsa: u32, size: u32) {
    static ON: OnceLock<bool> = OnceLock::new();
    if *ON.get_or_init(|| crate::timeline::on() || std::env::var_os("SPU_DUMP_OVL").is_some()) {
        let bytes = &ls[lsa as usize..][..size as usize];
        note_module(bytes, lsa);
        dump_body(bytes, ea, lsa);
    }
}

/// `M` in the timeline: a module with a 16-byte header (its first word is `ila r2, ...`).
#[cold]
fn note_module(bytes: &[u8], lsa: u32) {
    if bytes.len() < 256 {
        return;
    }
    let w = u32::from_be_bytes(*bytes.first_chunk().expect("256 bytes"));
    if w & 0xF000_00FF == 0x4000_0002 {
        let lane = crate::timeline::thread_index() & 15;
        crate::timeline::event(b'M', w, (lsa & !15) | lane);
    }
}

/// `SPU_DUMP_OVL=<dir>[,<lsa>]`: every program streamed to `lsa` (0x5000), once per guest address,
/// as `ovl_<address>.bin`. One larger than a transfer comes as several, each going on where the
/// last ended.
#[cold]
fn dump_body(bytes: &[u8], ea: u32, lsa: u32) {
    use std::cell::Cell;
    use std::io::Write;
    /// The file a thread is writing: its address, and where the next part would come from and go.
    #[derive(Clone, Copy)]
    struct Open {
        id: u32,
        ea: u32,
        lsa: u32,
    }
    thread_local!(static OPEN: Cell<Option<Open>> = const { Cell::new(None) });
    static WHERE: OnceLock<Option<(PathBuf, u32)>> = OnceLock::new();
    static SEEN: Mutex<Vec<u32>> = Mutex::new(Vec::new());
    let at = WHERE.get_or_init(|| {
        let v = std::env::var("SPU_DUMP_OVL").ok()?;
        let (d, at) = v.split_once(',').unwrap_or((&v, "0x5000"));
        let at = u32::from_str_radix(at.trim_start_matches("0x"), 16).ok()?;
        (!d.is_empty()).then(|| (d.into(), at))
    });
    let Some((d, at)) = at else { return };
    let file = |id: u32| d.join(format!("ovl_{id:08X}.bin"));
    let id = if lsa == *at && bytes.len() >= 256 {
        OPEN.set(None);
        let mut seen = lock(&SEEN);
        if seen.len() >= 256 || seen.contains(&ea) {
            return;
        }
        seen.push(ea);
        write(&file(ea), bytes);
        ea
    } else if let Some(o) = OPEN.take().filter(|o| (o.ea, o.lsa) == (ea, lsa)) {
        let more = std::fs::OpenOptions::new()
            .append(true)
            .open(file(o.id))
            .and_then(|mut f| f.write_all(bytes));
        if more.is_err() {
            return;
        }
        o.id
    } else {
        return;
    };
    let size = bytes.len() as u32;
    OPEN.set(Some(Open {
        id,
        ea: ea.wrapping_add(size),
        lsa: lsa + size,
    }));
}

/// `SPU_MISS_DUMP=<dir>`: the local store at a branch nothing lifted answered.
pub(super) fn miss(ls: &Store, addr: u32) {
    static DIR: OnceLock<Option<PathBuf>> = OnceLock::new();
    static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    if let Some(d) = dir(&DIR, "SPU_MISS_DUMP")
        && crate::spurs::first(&N, 400)
    {
        let id = u32::from_be_bytes(*ls[0x100..].first_chunk().expect("inside the local store"));
        write(&d.join(format!("miss_{id:08x}_{addr:05X}.ls")), ls);
    }
}

/// `SPU_MISS_DIAG=1`: why the interpreter had to be entered at `addr`.
pub(super) fn explain(ls: &Store, image: c_int, addr: u32) {
    static ON: OnceLock<bool> = OnceLock::new();
    miss(ls, addr);
    if *ON.get_or_init(|| std::env::var_os("SPU_MISS_DIAG").is_some()) {
        let q: Vec<String> = ls[addr as usize..]
            .as_chunks::<4>()
            .0
            .iter()
            .take(2)
            .map(|w| format!("{:08X}", u32::from_be_bytes(*w)))
            .collect();
        eprintln!(
            "[miss-diag] img={image} LS 0x{addr:05X} words {}:{}",
            q.join(" "),
            with_table(|t| t.explain(ls, addr))
        );
    }
}

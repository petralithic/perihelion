//! The translated shaders, HLSL text to SPIR-V, kept so that each is translated once.
//!
//! glslang takes 20 to 150 ms a program on the thread that needs it, and a level brings hundreds
//! the moment new scenery comes into view. With `RSX_SHADER_CACHE=<file>` the translations are kept
//! on disk: only an index stays in memory, and a hit reads its words from the file. With
//! `PS3RECOMP_SPIRV_CACHE=<directory>` alone the file is `shaders.rsxspv` in there. With neither
//! they are kept in memory for the run.
//!
//! The file is `RSXSPV01`, then records of two 64-bit hashes of the text, the word count, a check of
//! it, and the words, all little-endian. `RSX_SHADER_CACHE_MB` (192) is the most it may hold: a
//! full playthrough must fit, or every start would translate a level again. A larger file is
//! rewritten with its newest half when it is opened, and a last record that was cut off as the
//! game was killed is taken off. The Vulkan backend's
//! pipeline pre-warm knows its programs by their words alone ([`Id`]) and finds them with
//! [`Programs`].
//!
//! glslang itself is driven by `rsx/glslang.rs`, in a build with the feature `glslang`.

use std::collections::{HashMap, HashSet};
use std::ffi::{CStr, c_char, c_int};
use std::fs::{File, OpenOptions};
use std::io::{self, BufReader, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard, PoisonError};

const MAGIC: &[u8; 8] = b"RSXSPV01";
/// A record's bytes before its words.
const HEAD: u64 = 24;
const CHECK: u32 = 0x5350_565A;
/// No program is larger, in words.
const MOST_WORDS: u32 = (64 << 20) / 4;
/// Part of every key: change it whenever `translate` drives glslang differently.
const SALT: &str = "hlsl->spv glslang vk1.0 spv1.0 invertY shifted legalized v1";

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
struct Key(u64, u64);

fn fnv(bytes: &[u8], from: u64) -> u64 {
    bytes.iter().fold(from, |h, &b| {
        (h ^ u64::from(b)).wrapping_mul(1_099_511_628_211)
    })
}

impl Key {
    /// Of the text, its stage and `salt`. The second hash starts elsewhere and has the length in
    /// it, so two texts must agree in both to be taken for one.
    fn new(hlsl: &[u8], stage: i32, salt: &str) -> Self {
        let a = fnv(salt.as_bytes(), 1_469_598_103_934_665_603);
        let a = fnv(hlsl, fnv(&stage.to_le_bytes(), a));
        let b = fnv(
            &(hlsl.len() as u64).to_le_bytes(),
            0x8422_2325_CBF2_9CE4 ^ stage as u64,
        );
        Self(a, fnv(salt.as_bytes(), fnv(hlsl, b)))
    }
}

/// Where a program's record starts in the file, and its words.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Record {
    at: u64,
    words: u32,
}

impl Record {
    const fn end(self) -> u64 {
        self.at + HEAD + self.words as u64 * 4
    }
}

/// In the order they were made.
type Records = Vec<(Key, Record)>;

/// The records of `file`, and whether it ends with the last of them. `None` when it isn't a cache.
fn index(file: &File) -> io::Result<Option<(Records, bool)>> {
    let len = file.metadata()?.len();
    let mut r = BufReader::new(file);
    let mut magic = [0; 8];
    if len < 8 || r.read_exact(&mut magic).is_err() || &magic != MAGIC {
        return Ok(None);
    }
    let (mut records, mut at) = (Vec::new(), 8);
    while at + HEAD <= len {
        let mut head = [0; HEAD as usize];
        r.read_exact(&mut head)?;
        let long = |i: usize| u64::from(word(&head, i)) | u64::from(word(&head, i + 1)) << 32;
        let (key, words, check) = (Key(long(0), long(2)), word(&head, 4), word(&head, 5));
        let record = Record { at, words };
        // The words too must be there: a game that was killed while it wrote leaves half of them.
        if check != words ^ CHECK || !(1..=MOST_WORDS).contains(&words) || record.end() > len {
            break;
        }
        r.seek_relative(i64::from(words) * 4)?;
        records.push((key, record));
        at = record.end();
    }
    Ok(Some((records, at == len)))
}

/// The `i`th little-endian word of `bytes`.
fn word(bytes: &[u8], i: usize) -> u32 {
    u32::from_le_bytes([
        bytes[i * 4],
        bytes[i * 4 + 1],
        bytes[i * 4 + 2],
        bytes[i * 4 + 3],
    ])
}

/// Writes `path` anew with the bytes `from..to` of its records.
fn rewrite(path: &Path, from: u64, to: u64) -> io::Result<()> {
    let mut name = path.as_os_str().to_owned();
    name.push(".tmp");
    let new = PathBuf::from(name);
    let copy = || {
        let mut old = File::open(path)?;
        old.seek(SeekFrom::Start(from))?;
        let mut out = File::create(&new)?;
        out.write_all(MAGIC)?;
        if io::copy(&mut old.take(to - from), &mut out)? != to - from {
            return Err(io::ErrorKind::UnexpectedEof.into());
        }
        drop(out);
        std::fs::rename(&new, path)
    };
    copy().inspect_err(|_| {
        let _ = std::fs::remove_file(&new);
    })
}

/// How many requests each place answered.
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
#[repr(C)]
pub struct Stats {
    memory_hits: u32,
    disk_hits: u32,
    /// Runs of glslang that succeeded.
    translations: u32,
}

#[derive(Default)]
struct Cache {
    path: PathBuf,
    /// Appends at the end, reads anywhere. `None` keeps the words in memory.
    file: Option<File>,
    index: HashMap<Key, Record>,
    memory: HashMap<Key, Box<[u32]>>,
    stats: Stats,
}

impl Cache {
    /// The cache in `path`, of at most `cap` bytes.
    fn open(path: &Path, cap: u64) -> Self {
        let found = File::open(path).and_then(|f| index(&f));
        let (mut records, file) = if let Ok(Some((records, whole))) = found {
            let mut file = appendable(path);
            let end = records.last().map_or(8, |(_, r)| r.end());
            if end > cap {
                drop(file);
                Self::shrink(path, records, end, cap)
            } else {
                if !whole && file.is_ok() {
                    eprintln!(
                        "[spirv-cache] {}: its last program was cut off",
                        path.display()
                    );
                    // Left there, it would hide everything added after it.
                    if let Err(e) = cut(path, end) {
                        file = Err(e);
                    }
                }
                (records, file)
            }
        } else {
            (Vec::new(), begin(path))
        };
        if file.is_err() {
            records.clear();
        }
        eprintln!(
            "[spirv-cache] {}: {} programs indexed{}",
            path.display(),
            records.len(),
            if file.is_ok() {
                ""
            } else {
                " (cannot open: in-memory only)"
            }
        );
        Self {
            path: path.to_owned(),
            file: file.ok(),
            index: records.into_iter().collect(),
            ..Self::default()
        }
    }

    /// Leaves the newest of `records`, up to half of `cap`, in the file of `path`, or all of them if
    /// that fails. They are in the order they were made, up to byte `end`.
    fn shrink(
        path: &Path,
        mut records: Records,
        end: u64,
        cap: u64,
    ) -> (Records, io::Result<File>) {
        let first = records.partition_point(|(_, r)| end - r.at > cap / 2);
        let from = records.get(first).map_or(end, |(_, r)| r.at);
        match rewrite(path, from, end) {
            Ok(()) => {
                eprintln!(
                    "[spirv-cache] {}: over its cap, kept {} of {} programs",
                    path.display(),
                    records.len() - first,
                    records.len()
                );
                records.drain(..first);
                for (_, r) in &mut records {
                    r.at -= from - 8;
                }
            }
            Err(e) => eprintln!(
                "[spirv-cache] {}: over its cap, but cannot be rewritten: {e}",
                path.display()
            ),
        }
        let file = appendable(path);
        (records, file)
    }

    /// The words of `key` and how many, into `out`. `Err` has their count when `out` is too small.
    fn get(&mut self, key: Key, out: &mut [u32]) -> Option<Result<usize, usize>> {
        if let (Some(r), Some(file)) = (self.index.get(&key), &self.file) {
            let n = r.words as usize;
            let Some(out) = out.get_mut(..n) else {
                return Some(Err(n));
            };
            if read_at(file, r.at + HEAD, out).is_ok() {
                self.stats.disk_hits += 1;
                return Some(Ok(n));
            }
            // Not there after all: it is made again, and kept.
            self.index.remove(&key);
            return None;
        }
        let words = self.memory.get(&key)?;
        let Some(out) = out.get_mut(..words.len()) else {
            return Some(Err(words.len()));
        };
        out.copy_from_slice(words);
        self.stats.memory_hits += 1;
        Some(Ok(words.len()))
    }

    /// Keeps a new translation. Two threads may have made the same one.
    fn put(&mut self, key: Key, words: &[u32]) {
        self.stats.translations += 1;
        if self.index.contains_key(&key) || self.memory.contains_key(&key) {
            return;
        }
        if let Some(file) = &mut self.file {
            let end = file.seek(SeekFrom::End(0));
            let made = match &end {
                Ok(at) => append(file, *at, key, words),
                Err(e) => Err(e.kind().into()),
            };
            match made {
                Ok(record) => {
                    self.index.insert(key, record);
                    return;
                }
                Err(e) => {
                    eprintln!("[spirv-cache] a program is kept in memory only: {e}");
                    // Half a record would hide those after it.
                    if let Ok(at) = end
                        && let Err(e) = cut(&self.path, at)
                    {
                        eprintln!("[spirv-cache] and so are all from now on: {e}");
                        self.file = None;
                        self.index.clear();
                    }
                }
            }
        }
        self.memory.insert(key, words.into());
    }
}

/// A cache file's handle. In append mode, so that two games at once don't write over each other's records.
fn appendable(path: &Path) -> io::Result<File> {
    OpenOptions::new().read(true).append(true).open(path)
}

/// Ends a cache file at byte `end`. Through a handle of its own: Windows doesn't let one in append mode do it.
fn cut(path: &Path, end: u64) -> io::Result<()> {
    OpenOptions::new().write(true).open(path)?.set_len(end)
}

/// A new, empty cache file.
fn begin(path: &Path) -> io::Result<File> {
    File::create(path)?.write_all(MAGIC)?;
    appendable(path)
}

/// The words at a byte of the file, wherever its handle stands.
fn read_at(file: &File, at: u64, out: &mut [u32]) -> io::Result<()> {
    let mut bytes = vec![0; out.len() * 4];
    #[cfg(unix)]
    std::os::unix::fs::FileExt::read_exact_at(file, &mut bytes, at)?;
    #[cfg(windows)]
    {
        let mut n = 0;
        while n < bytes.len() {
            let from = at + n as u64;
            match std::os::windows::fs::FileExt::seek_read(file, &mut bytes[n..], from)? {
                0 => return Err(io::ErrorKind::UnexpectedEof.into()),
                got => n += got,
            }
        }
    }
    for (i, w) in out.iter_mut().enumerate() {
        *w = word(&bytes, i);
    }
    Ok(())
}

/// Adds a record at the file's end, byte `at`. In one write, so that a crash leaves at most one cut off.
fn append(file: &mut File, at: u64, key: Key, words: &[u32]) -> io::Result<Record> {
    let n = u32::try_from(words.len()).map_err(io::Error::other)?;
    let mut bytes = Vec::with_capacity(HEAD as usize + words.len() * 4);
    bytes.extend(key.0.to_le_bytes());
    bytes.extend(key.1.to_le_bytes());
    bytes.extend(n.to_le_bytes());
    bytes.extend((n ^ CHECK).to_le_bytes());
    bytes.extend(words.iter().flat_map(|w| w.to_le_bytes()));
    file.write_all(&bytes)?;
    Ok(Record { at, words: n })
}

/// A program by its words: a hash of them and how many there are.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
#[repr(C)]
pub struct Id {
    hash: u64,
    words: u32,
}

impl Id {
    pub const fn new(hash: u64, words: u32) -> Self {
        Self { hash, words }
    }

    pub fn of(words: &[u32]) -> Self {
        Self::new(name(words), words.len() as u32)
    }

    /// The hash and the word count.
    pub const fn parts(self) -> (u64, u32) {
        (self.hash, self.words)
    }
}

/// The hash of an [`Id`]. `pipelinelist.bin` has it, so it must not change.
fn name(words: &[u32]) -> u64 {
    let from = 1_469_598_103_934_665_603 ^ words.len() as u64;
    words.iter().fold(from, |h, &w| {
        (h ^ u64::from(w)).wrapping_mul(1_099_511_628_211)
    })
}

/// Some of the file's programs by their words, on a handle of its own that any thread may read.
pub struct Programs {
    file: File,
    /// Where the words start.
    at: HashMap<Id, u64>,
}

impl Programs {
    /// Those of `wanted` that are among `records`, until `stopped`. Only programs as long as one
    /// still missing are read.
    fn find(
        path: &Path,
        mut records: Vec<Record>,
        wanted: &HashSet<Id>,
        stopped: impl Fn() -> bool,
    ) -> io::Result<Self> {
        let file = File::open(path)?;
        let mut missing: HashMap<u32, u32> = HashMap::new();
        for id in wanted {
            *missing.entry(id.words).or_default() += 1;
        }
        records.retain(|r| missing.contains_key(&r.words));
        records.sort_unstable_by_key(|r| r.at);
        let (mut at, mut words) = (HashMap::new(), Vec::new());
        for r in records {
            if at.len() == wanted.len() || stopped() {
                break;
            }
            let left = missing.get_mut(&r.words).filter(|left| **left != 0);
            let Some(left) = left else { continue };
            words.resize(r.words as usize, 0);
            if read_at(&file, r.at + HEAD, &mut words).is_err() {
                continue;
            }
            let id = Id {
                hash: name(&words),
                words: r.words,
            };
            // Two texts may give the same words.
            if wanted.contains(&id) && at.insert(id, r.at + HEAD).is_none() {
                *left -= 1;
            }
        }
        Ok(Self { file, at })
    }

    /// How many there are.
    #[must_use]
    pub fn len(&self) -> usize {
        self.at.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.at.is_empty()
    }

    #[must_use]
    pub fn has(&self, id: Id) -> bool {
        self.at.contains_key(&id)
    }

    /// Reads the words of `id` into `out`, which has room for just them.
    pub fn read(&self, id: Id, out: &mut [u32]) -> bool {
        self.at
            .get(&id)
            .is_some_and(|&at| read_at(&self.file, at, out).is_ok() && name(out) == id.hash)
    }
}

/// Reads the file through once in the background, so that the system has it in memory: from a cold
/// hard disk each hit is a seek of about 10 ms, and an area that brings in dozens of programs the
/// run has not seen waited 0.4 to 1.7 s with idle processors (a player's log, 2026-11-23).
/// `RSX_SHADER_CACHE_WARM=0` is off.
fn warm(path: PathBuf) {
    if std::env::var_os("RSX_SHADER_CACHE_WARM").is_some_and(|v| v.as_encoded_bytes()[..] == *b"0")
    {
        return;
    }
    let work = move || {
        crate::thread::thread_started(c"shader cache warm");
        yield_to_the_game();
        let begun = std::time::Instant::now();
        let mut total = 0;
        if let Ok(mut f) = File::open(&path) {
            let mut buffer = vec![0; 1 << 20];
            while let Ok(n @ 1..) = f.read(&mut buffer) {
                total += n;
            }
        }
        eprintln!(
            "[spirv-cache] warmed {:.1} MB in {} ms (read once, so hits do not wait on the disk)",
            total as f64 / 1_048_576.0,
            begun.elapsed().as_millis()
        );
    };
    // Without it a hit may wait for the disk, no more.
    let _ = std::thread::Builder::new()
        .name("shader cache warm".to_owned())
        .spawn(work);
}

/// This thread goes last. On Apple's systems its name has seen to it.
pub(crate) fn yield_to_the_game() {
    #[cfg(any(target_os = "linux", target_os = "android"))]
    // SAFETY: 0 is the calling thread; a refusal leaves it as it was.
    unsafe {
        libc::setpriority(libc::PRIO_PROCESS, 0, 19)
    };
    #[cfg(windows)]
    // SAFETY: the calling thread's own handle, always valid.
    unsafe {
        use windows_sys::Win32::System::Threading::{
            GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_LOWEST,
        };
        SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_LOWEST);
    }
}

/// `None` until the first request.
static CACHE: Mutex<Option<Cache>> = Mutex::new(None);

fn lock() -> MutexGuard<'static, Option<Cache>> {
    CACHE.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Where the environment has the file, and the most bytes it may hold.
fn place() -> Option<(PathBuf, u64)> {
    let set = |name| std::env::var_os(name).filter(|v| !v.is_empty());
    let path = set("RSX_SHADER_CACHE").map(PathBuf::from).or_else(|| {
        set("PS3RECOMP_SPIRV_CACHE").map(|d| PathBuf::from(d).join("shaders.rsxspv"))
    })?;
    let mb = std::env::var("RSX_SHADER_CACHE_MB")
        .ok()
        .and_then(|v| v.trim().parse().ok())
        .filter(|&n| n > 0)
        .unwrap_or(192_u32);
    Some((path, u64::from(mb) << 20))
}

fn opened(cache: &mut Option<Cache>) -> &mut Cache {
    cache.get_or_insert_with(|| {
        let Some((path, cap)) = place() else {
            return Cache::default();
        };
        let c = Cache::open(&path, cap);
        if c.file.is_some() && !c.index.is_empty() {
            warm(path);
        }
        c
    })
}

/// Opens the file now, and rewrites it if it must be: the shader prepare then reads it on handles
/// of its own and translates nothing.
pub fn open() {
    opened(&mut lock());
}

/// The programs of `ids` no longer than `max_words`, until `stopped`. `None` without a file.
pub fn programs(ids: &HashSet<Id>, max_words: u32, stopped: impl Fn() -> bool) -> Option<Programs> {
    let (path, records) = {
        let mut cache = lock();
        let c = opened(&mut cache);
        c.file.as_ref()?;
        let fits = c.index.values().filter(|r| r.words <= max_words);
        (c.path.clone(), fits.copied().collect())
    };
    Programs::find(&path, records, ids, stopped).ok()
}

/// The salt with glslang's version: another may give the same text other words.
fn salt() -> &'static str {
    static WITH_VERSION: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    WITH_VERSION.get_or_init(|| format!("{SALT} glslang {}", host::version()))
}

/// The words of `hlsl` for `stage` if it was translated before, and how many.
pub fn cached(hlsl: &[u8], stage: i32, out: &mut [u32]) -> Option<Result<usize, usize>> {
    opened(&mut lock()).get(Key::new(hlsl, stage, salt()), out)
}

/// As [`cached`], translated now if it was not. Several threads may translate at once.
pub fn translated(hlsl: &CStr, stage: i32, out: &mut [u32]) -> Result<usize, String> {
    let words = match cached(hlsl.to_bytes(), stage, out) {
        Some(Ok(n)) => return Ok(n),
        Some(Err(n)) => return Err(too_large(n, out.len())),
        None => host::translate(hlsl, stage)?,
    };
    let Some(to) = out.get_mut(..words.len()) else {
        return Err(too_large(words.len(), out.len()));
    };
    to.copy_from_slice(&words);
    opened(&mut lock()).put(Key::new(hlsl.to_bytes(), stage, salt()), &words);
    Ok(words.len())
}

fn too_large(n: usize, room: usize) -> String {
    format!("SPIR-V output too large: {n} words, room for {room}")
}

/// `RSX_HLSL_FAIL_DUMP=<directory>`: keeps the first 16 texts glslang could not read, so that a
/// fault of the decompilers can be read and not guessed from a line number.
#[cfg(all(not(test), feature = "glslang"))]
fn keep_unreadable(hlsl: &CStr, stage: i32) {
    use std::sync::atomic::{AtomicU32, Ordering};
    static KEPT: AtomicU32 = AtomicU32::new(0);
    let Some(dir) = std::env::var_os("RSX_HLSL_FAIL_DUMP").filter(|d| !d.is_empty()) else {
        return;
    };
    let n = KEPT.fetch_add(1, Ordering::Relaxed);
    if n < 16 {
        let kind = match stage {
            0 => "vs",
            1 => "fs",
            _ => "cs",
        };
        let path = Path::new(&dir).join(format!("hlsl_fail_{n:02}_{kind}.hlsl"));
        if let Err(e) = std::fs::write(&path, hlsl.to_bytes()) {
            eprintln!("[spirv] {}: {e}", path.display());
        }
    }
}

#[cfg(all(not(test), feature = "glslang"))]
mod host {
    use std::ffi::CStr;

    use crate::rsx::glslang::{self, Failed};

    pub const AVAILABLE: bool = true;
    pub use glslang::version;

    pub fn translate(hlsl: &CStr, stage: i32) -> Result<Vec<u32>, String> {
        glslang::translate(hlsl, stage).map_err(|e| match e {
            Failed::Unreadable(log) => {
                super::keep_unreadable(hlsl, stage);
                log
            }
            Failed::Other(log) => log,
        })
    }
}

#[cfg(all(not(test), not(feature = "glslang")))]
mod host {
    use std::ffi::CStr;

    pub const AVAILABLE: bool = false;

    pub fn version() -> String {
        "none".to_owned()
    }

    pub fn translate(_: &CStr, _: i32) -> Result<Vec<u32>, String> {
        Err("HLSL -> SPIR-V translation not built (no glslang)".to_owned())
    }
}

#[cfg(test)]
mod host {
    use std::ffi::CStr;

    pub const AVAILABLE: bool = true;

    pub fn version() -> String {
        "0.0.0".to_owned()
    }

    /// The text's own bytes and stage; one with `{` alone is an error.
    pub fn translate(hlsl: &CStr, stage: i32) -> Result<Vec<u32>, String> {
        let b = hlsl.to_bytes();
        if b == b"{" {
            return Err("HLSL parse: {".to_owned());
        }
        Ok(b.iter()
            .map(|&b| u32::from(b))
            .chain([stage as u32])
            .collect())
    }
}

pub use host::AVAILABLE;

/// Requests answered from what is kept, and runs of glslang, since the start or the last reset.
pub fn counts() -> (u32, u32) {
    let s = lock().as_ref().map_or_else(Stats::default, |c| c.stats);
    (s.memory_hits + s.disk_hits, s.translations)
}

pub mod ffi {
    //! `libs/video/rsx_shader_spirv.h`.
    use super::{CACHE, CStr, PoisonError, c_char, c_int, translated};

    /// `int rsx_hlsl_to_spirv_available(void)`: 1 in a build with glslang.
    #[unsafe(no_mangle)]
    pub extern "C" fn rsx_hlsl_to_spirv_available() -> c_int {
        super::host::AVAILABLE.into()
    }

    /// The arguments of the two calls below, `None` for ones they refuse.
    ///
    /// # Safety
    /// As [`rsx_hlsl_to_spirv`].
    unsafe fn arguments<'a>(
        hlsl: *const c_char,
        stage: c_int,
        words: *mut u32,
        max_words: u32,
        out_words: *mut u32,
    ) -> Option<(&'a CStr, &'a mut [u32], &'a mut u32)> {
        // SAFETY: the caller's contract.
        unsafe {
            let out_words = out_words.as_mut()?;
            *out_words = 0;
            if hlsl.is_null() || words.is_null() || max_words == 0 || !(0..=2).contains(&stage) {
                return None;
            }
            Some((
                CStr::from_ptr(hlsl),
                std::slice::from_raw_parts_mut(words, max_words as usize),
                out_words,
            ))
        }
    }

    /// Translates the shader `hlsl`, whose entry point is `main`, for `stage` (0 vertex, 1
    /// fragment, 2 compute), or finds it translated: 0, the words and their count. -1 and a line in
    /// `log` when it cannot.
    ///
    /// # Safety
    /// `hlsl` is a C string; `words`, `out_words` and `log` are null or valid for `max_words`
    /// words, one and `log_size` bytes.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn rsx_hlsl_to_spirv(
        hlsl: *const c_char,
        stage: c_int,
        words: *mut u32,
        max_words: u32,
        out_words: *mut u32,
        log: *mut c_char,
        log_size: u32,
    ) -> c_int {
        // SAFETY: the caller's contract.
        let a = unsafe { arguments(hlsl, stage, words, max_words, out_words) };
        let done = a
            .ok_or_else(|| "bad arguments".to_owned())
            .and_then(|(hlsl, words, count)| {
                *count = translated(hlsl, stage, words)? as u32;
                Ok(())
            });
        let Err(why) = done else {
            return 0;
        };
        if !log.is_null() && log_size != 0 {
            let n = why.len().min(log_size as usize - 1);
            // SAFETY: the caller's contract, and `n` leaves room for the NUL.
            unsafe {
                log.cast::<u8>().copy_from_nonoverlapping(why.as_ptr(), n);
                log.add(n).write(0);
            }
        }
        -1
    }

    /// Forgets everything in memory; the next request reads the environment and the file again.
    #[unsafe(no_mangle)]
    pub extern "C" fn rsx_hlsl_to_spirv_cache_reset() {
        *CACHE.lock().unwrap_or_else(PoisonError::into_inner) = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const CAP: u64 = 1 << 20;

    struct Dir(PathBuf);

    impl Dir {
        fn new(name: &str) -> Self {
            let d = std::env::temp_dir().join(format!("ph-spirv-{name}-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&d);
            std::fs::create_dir_all(&d).unwrap();
            Self(d)
        }
        fn file(&self) -> PathBuf {
            self.0.join("cache")
        }
    }

    impl Drop for Dir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn key(n: u32) -> Key {
        Key(u64::from(n), !u64::from(n))
    }

    /// Program `n`, `n + 1` words long.
    fn program(n: u32) -> Vec<u32> {
        (0..=n).map(|i| n << 8 | i).collect()
    }

    fn get(c: &mut Cache, n: u32) -> Option<Vec<u32>> {
        let mut out = [0; 256];
        c.get(key(n), &mut out).map(|r| out[..r.unwrap()].to_vec())
    }

    /// A file of programs 0 to `n`.
    fn filled(path: &Path, n: u32) -> Cache {
        let mut c = Cache::open(path, CAP);
        for i in 0..n {
            assert_eq!(get(&mut c, i), None);
            c.put(key(i), &program(i));
        }
        c
    }

    #[test]
    fn keys_are_those_of_the_files_players_have() {
        // From the C++ this replaces, with the same salt.
        let k = Key::new(
            b"float4 main() : SV_Target0 { return 1; }",
            1,
            "hlsl->spv glslang vk1.0 spv1.0 invertY shifted legalized v1 glslang 16.0.0",
        );
        assert_eq!(k, Key(0x3264_ADE7_9223_E931, 0x6FA8_8F7E_F3BF_4E0A));
        assert_ne!(Key::new(b"a", 0, ""), Key::new(b"a", 1, ""));
    }

    #[test]
    fn the_next_run_reads_what_this_one_kept() {
        let d = Dir::new("next");
        let mut c = filled(&d.file(), 5);
        assert_eq!(get(&mut c, 3), Some(program(3)));
        c.put(key(9), &program(9));
        assert_eq!(get(&mut c, 0), Some(program(0)));
        assert_eq!(
            c.stats,
            Stats {
                memory_hits: 0,
                disk_hits: 2,
                translations: 6
            }
        );
        // Kept once, though two threads made it.
        c.put(key(9), &program(9));
        drop(c);
        let mut c = Cache::open(&d.file(), CAP);
        assert_eq!(c.index.len(), 6);
        for i in [0, 1, 2, 3, 4, 9] {
            assert_eq!(get(&mut c, i), Some(program(i)));
        }
        assert_eq!(c.get(key(9), &mut [0; 9]), Some(Err(10)));
    }

    #[test]
    fn a_record_cut_off_anywhere_loses_only_itself() {
        let d = Dir::new("torn");
        drop(filled(&d.file(), 4));
        let whole = std::fs::read(d.file()).unwrap();
        let last = whole.len() - HEAD as usize - 16;
        for cut in last + 1..whole.len() {
            std::fs::write(d.file(), &whole[..cut]).unwrap();
            let mut c = Cache::open(&d.file(), CAP);
            assert_eq!(c.index.len(), 3, "cut at {cut}");
            assert_eq!(get(&mut c, 3), None);
            c.put(key(3), &program(3));
            c.put(key(7), &program(7));
            drop(c);
            let mut c = Cache::open(&d.file(), CAP);
            for i in [0, 1, 2, 3, 7] {
                assert_eq!(get(&mut c, i), Some(program(i)), "cut at {cut}");
            }
        }
    }

    #[test]
    fn over_the_cap_the_newest_half_stays() {
        let d = Dir::new("cap");
        drop(filled(&d.file(), 100));
        let size = std::fs::metadata(d.file()).unwrap().len();
        let mut c = Cache::open(&d.file(), size - 1);
        let now = std::fs::metadata(d.file()).unwrap().len();
        assert!(
            now <= size / 2 + 8 && now > size / 2 - 1000,
            "{now} of {size}"
        );
        let kept = c.index.len() as u32;
        assert_eq!(get(&mut c, 99 - kept), None);
        for i in 100 - kept..100 {
            assert_eq!(get(&mut c, i), Some(program(i)));
        }
        // At the cap it is left alone.
        drop(c);
        assert_eq!(Cache::open(&d.file(), now).index.len() as u32, kept);
    }

    #[test]
    fn a_file_that_is_none_is_begun_anew_and_one_that_cannot_be_is_done_without() {
        let d = Dir::new("other");
        std::fs::write(d.file(), b"something else").unwrap();
        drop(filled(&d.file(), 2));
        assert_eq!(Cache::open(&d.file(), CAP).index.len(), 2);
        let mut c = filled(&d.0.join("no/such/place"), 2);
        assert_eq!(get(&mut c, 1), Some(program(1)));
        assert_eq!(c.stats.memory_hits, 1);
    }

    #[test]
    fn a_record_that_cannot_be_read_is_made_again() {
        let d = Dir::new("gone");
        let mut c = filled(&d.file(), 3);
        File::options()
            .write(true)
            .open(d.file())
            .unwrap()
            .set_len(8)
            .unwrap();
        assert_eq!(get(&mut c, 1), None);
        c.put(key(1), &program(1));
        assert_eq!(get(&mut c, 1), Some(program(1)));
    }

    #[test]
    fn the_pre_warm_finds_programs_by_their_words() {
        let d = Dir::new("words");
        let mut c = filled(&d.file(), 6);
        // The same words from another text.
        c.put(key(50), &program(2));
        let id = |words: &[u32]| Id {
            hash: name(words),
            words: words.len() as u32,
        };
        let of = |n| id(&program(n));
        let records: Vec<Record> = c.index.values().copied().collect();
        // 4 twice over in size: one there, one not. 9 is nowhere.
        let other = Id { hash: 1, ..of(4) };
        let wanted = HashSet::from([of(2), of(4), other, of(9)]);
        let p = Programs::find(&d.file(), records.clone(), &wanted, || false).unwrap();
        assert_eq!(p.at.len(), 2);
        for n in [2, 4] {
            let mut out = program(n);
            out.fill(0);
            assert!(p.read(of(n), &mut out));
            assert_eq!(out, program(n));
        }
        assert!(!p.read(of(9), &mut [0; 10]) && !p.read(of(0), &mut [0]));
        let p = Programs::find(&d.file(), records, &wanted, || true).unwrap();
        assert!(p.at.is_empty());
        // As the lists players have name them.
        assert_eq!(name(&[0x0723_0203, 1, 2]), 0x3150_6B2B_E99D_1CBE);
    }

    #[test]
    fn the_calls() {
        let ask = |text: &CStr, room: u32| {
            let (mut words, mut n, mut log) = ([0; 64], 9, [0_u8; 32]);
            // SAFETY: buffers of the sizes given.
            let r = unsafe {
                ffi::rsx_hlsl_to_spirv(
                    text.as_ptr(),
                    1,
                    words.as_mut_ptr(),
                    room,
                    &raw mut n,
                    log.as_mut_ptr().cast(),
                    32,
                )
            };
            let log = CStr::from_bytes_until_nul(&log).unwrap().to_str().unwrap();
            (r, words[..n as usize].to_vec(), log.to_owned())
        };
        // Keys of this test's own: the cache is the process's.
        let want: Vec<u32> = b"the_calls"
            .iter()
            .map(|&b| u32::from(b))
            .chain([1])
            .collect();
        let look = || cached(b"the_calls", 1, &mut [0; 64]);
        assert_eq!(look(), None);
        assert_eq!(ask(c"the_calls", 64), (0, want.clone(), String::new()));
        assert_eq!(look(), Some(Ok(10)));
        assert_eq!(ask(c"the_calls", 64), (0, want, String::new()));
        let (r, w, log) = ask(c"the_calls", 9);
        assert_eq!((r, w.len()), (-1, 0));
        assert_eq!(log, "SPIR-V output too large: 10 wor", "cut to its room");
        assert_eq!(ask(c"{", 64).2, "HLSL parse: {");
        assert_eq!(ask(c"x", 0).2, "bad arguments");
    }
}

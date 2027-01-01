//! cellFs and lv2's file system calls over the host file system (ported from ps3recomp's
//! `runtime/ppu/ppu_fs.cpp` and `runtime/syscalls/sys_fs.c`, MIT, see CREDITS.md).
//!
//! Backs the game's file I/O with real host files so it can load its data, config and assets.
//! Guest PS3 paths (`/dev_bdvd/...`, `/app_home/...`, `/dev_hdd0`, ...) map to a host root, the game
//! folder that holds `PS3_GAME`, which the boot harness sets from the EBOOT path or
//! `$PS3_VFS_ROOT` ([`ffi::ppu_vfs_root`]); `path.rs` has the one resolver. The system calls
//! (`syscalls.rs`) share the handlers and the descriptors here, as on the console, where cellFs is
//! a thin layer over them. The handlers are context-aware HLE: guest pointers
//! (paths, buffers, out-parameters) are read and written through `vm_base`, big-endian.
//!
//! Guest threads open, read and close concurrently (FIOS media threads, audio streamers):
//! descriptors live in one table under a lock, and each open file has its own lock, so two
//! opens never claim the same slot and a close never pulls a file from under a read.

// Guest registers are 64-bit and the arguments their low 32 bits, read with the C's casts;
// the short names follow the C they were checked against; "DualSense" is a product name;
// once-only statics sit beside their one use; extensions compare bytes, as the C did; lock
// guards are scoped by blocks; the long functions follow the C's.
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::many_single_char_names,
    clippy::doc_markdown,
    clippy::items_after_statements,
    clippy::case_sensitive_file_extension_comparisons,
    clippy::significant_drop_tightening,
    clippy::too_many_lines,
    reason = "see the comment above"
)]

mod dualsense;
mod host;
mod path;
mod stream;
pub mod syscalls;
#[cfg(test)]
mod tests;

use dualsense::Span;
use host::Ctx;
pub(crate) use path::host_path;
use path::{GUEST_MAX, HOST_MAX, cut, own_path};
use std::cell::Cell;
use std::ffi::CStr;
use std::fs::{File, ReadDir};
use std::sync::atomic::{AtomicI32, AtomicU32, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, PoisonError};
use stream::Stream;

pub const CELL_OK: u32 = 0;
/// 0x80010006. It was once 0x80010016, `CELL_ENOTCONN`.
pub const ENOENT: i32 = 0x8001_0006_u32 as i32;
pub const EISDIR: i32 = 0x8001_0012_u32 as i32;
/// 0x8001002B. It was once 0x80010001, `CELL_EAGAIN`, and a title that retries on EAGAIN spun
/// on a hard I/O failure.
pub const EIO: i32 = 0x8001_002B_u32 as i32;
pub const EBADF: i32 = 0x8001_002A_u32 as i32;
/// The host disk is full.
pub const ENOSPC: i32 = 0x8001_0023_u32 as i32;
pub const EEXIST: i32 = 0x8001_0014_u32 as i32;
pub const EMFILE: i32 = 0x8001_002C_u32 as i32;
pub const EINVAL: i32 = 0x8001_0002_u32 as i32;
pub const ENOSYS: i32 = 0x8001_0003_u32 as i32;
const EFAULT: u32 = 0x8001_000D;
const EBUSY: i32 = 0x8001_000A_u32 as i32;
const EROFS: i32 = 0x8001_0026_u32 as i32;
const EACCES: i32 = 0x8001_0029_u32 as i32;
const ENOTDIR: i32 = 0x8001_002E_u32 as i32;
const EXDEV: i32 = 0x8001_0030_u32 as i32;
const ENAMETOOLONG: i32 = 0x8001_0034_u32 as i32;
const ENOTEMPTY: i32 = 0x8001_0036_u32 as i32;
const ENOTSUP: i32 = 0x8001_0037_u32 as i32;
const S_IFDIR: u32 = 0x4000;
const S_IFREG: u32 = 0x8000;
const O_RDONLY: u32 = 0;
const O_WRONLY: u32 = 1;
#[cfg_attr(
    not(unix),
    allow(
        dead_code,
        reason = "the Windows open reads any access but write-only as readable"
    )
)]
const O_RDWR: u32 = 2;
/// The PS3 SDK's open flags (octal), as `libs/filesystem/cellFs.h` has them. Hex guesses once
/// here put the right numbers on the wrong names, and `O_RDWR | O_CREAT` (0x42) opened read-only
/// without creating the file.
const O_CREAT: u32 = 0o100;
const O_EXCL: u32 = 0o200;
const O_TRUNC: u32 = 0o1000;
const O_APPEND: u32 = 0o2000;
const SEEK_END: u32 = 2;
const TYPE_DIR: u8 = 1;
const TYPE_REG: u8 = 2;
/// Descriptor slots; 0-2 are never handed out.
pub const FS_MAX: usize = 256;
const FIRST: usize = 3;

// ---- small helpers ----

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

/// An environment switch, read once through the runtime's table (`ps3_env_once`).
fn env(name: &str) -> Option<&'static str> {
    let p = crate::env::get(name.as_bytes());
    // SAFETY: the table's values are NUL-terminated and never freed.
    (!p.is_null())
        .then(|| unsafe { CStr::from_ptr(p) }.to_str().ok())
        .flatten()
}

/// The leading integer of `s`, as `atoll`/`strtoll(s, 0, 0)` read it: 0x for hex, a leading 0
/// for octal when `radix0`, else decimal. 0 for none.
fn parse_int(s: &str, radix0: bool) -> i64 {
    let s = s.trim_start();
    let (neg, s) = s
        .strip_prefix('-')
        .map_or_else(|| (false, s.strip_prefix('+').unwrap_or(s)), |r| (true, r));
    let (radix, digits) = if radix0 && (s.starts_with("0x") || s.starts_with("0X")) {
        (16, &s[2..])
    } else if radix0 && s.starts_with('0') {
        (8, s)
    } else {
        (10, s)
    };
    let end = digits
        .find(|c: char| !c.is_digit(radix))
        .unwrap_or(digits.len());
    let v = i64::from_str_radix(&digits[..end], radix).unwrap_or(0);
    if neg { -v } else { v }
}

/// `atoll`.
fn atoll(s: &str) -> i64 {
    parse_int(s, false)
}

/// `atof`: the longest leading decimal number.
fn atof(s: &str) -> f32 {
    let s = s.trim_start();
    (1..=s.len())
        .rev()
        .filter(|&i| s.is_char_boundary(i))
        .find_map(|i| s[..i].parse().ok())
        .unwrap_or(0.0)
}

/// `PS3_LOG_FIRST`: true for the first `limit` calls.
fn first(n: &AtomicU32, limit: u32) -> bool {
    n.try_update(Relaxed, Relaxed, |v| (v < limit).then_some(v + 1))
        .is_ok()
}

/// The host folder the PS3 mount points map into.
fn vfs_root() -> String {
    // SAFETY: the port sets it before guest code runs, to a string it keeps.
    let p = unsafe { std::ptr::read_volatile(&raw const ffi::ppu_vfs_root) };
    // SAFETY: as above.
    let root = unsafe { host::text(p) }.unwrap_or_default();
    // A port that set none may have named it in the environment only.
    match env("PS3_VFS_ROOT").filter(|e| root == "." && !e.is_empty()) {
        Some(named) => named.to_owned(),
        None => root,
    }
}

// ---- guest memory ----

/// The highest guest address + 1 the loader allows.
fn limit() -> u64 {
    match host::size() {
        0 => 1 << 32,
        n => u64::from(n),
    }
}

/// `len` bytes of guest memory at `addr`. Under native-address mapping `vm_base` is 0 and the
/// guest address is the host one.
///
/// # Safety
/// The range is mapped guest memory nothing else holds a reference into.
unsafe fn guest<'a>(addr: u32, len: usize) -> &'a mut [u8] {
    if len == 0 {
        return &mut [];
    }
    // SAFETY: the caller's contract.
    unsafe { std::slice::from_raw_parts_mut(host::base().wrapping_add(addr as usize), len) }
}

fn rd8(a: u32) -> u8 {
    // SAFETY: one byte the guest named.
    unsafe { guest(a, 1)[0] }
}

/// A guest big-endian word, 0 past the loader's bound (the AIO control block's reader).
fn guest_be32(a: u32) -> u32 {
    if host::size() != 0 && u64::from(a) + 4 > u64::from(host::size()) {
        return 0;
    }
    // SAFETY: inside the guest space.
    u32::from_be_bytes(unsafe { guest(a, 4) }.try_into().unwrap_or([0; 4]))
}

fn guest_be64(a: u32) -> u64 {
    (u64::from(guest_be32(a)) << 32) | u64::from(guest_be32(a.wrapping_add(4)))
}

/// The guest path at `addr`. One too long for the console is refused, not cut: the cut one names
/// another file.
fn guest_path(addr: u32) -> Result<String, i32> {
    let mut s = Vec::new();
    for i in 0.. {
        if i as usize == GUEST_MAX {
            return Err(ENAMETOOLONG);
        }
        let a = addr.wrapping_add(i);
        if host::size() != 0 && a >= host::size() {
            break;
        }
        match rd8(a) {
            0 => break,
            c => s.push(c),
        }
    }
    // A name in another encoding is read byte by byte, so two different ones stay different.
    Ok(String::from_utf8(s)
        .unwrap_or_else(|e| e.as_bytes().iter().map(|&b| char::from(b)).collect()))
}

/// Pre-faults a guest range so the kernel can write into it.
///
/// The flat VM is reserved and each page committed on first access by a fault handler. That
/// covers lifted code, but a file read moves data through the kernel, and a kernel write to a
/// reserved page fails the I/O instead of faulting: Twisted Metal's second read into a fresh
/// page came back empty with an error, and the title gave up ("Short read ... disc eject").
/// Each page is touched here, read then write so nothing in the buffer changes, where the
/// handler can commit it.
fn prefault(buf: u32, len: u64) {
    if host::base().is_null() || len == 0 {
        return;
    }
    let p = host::base().wrapping_add(buf as usize);
    // The draw engine's watched pages: opened in one go, with no fault each.
    host::ww_open(p, usize::try_from(len).unwrap_or(usize::MAX));
    let touch = |o: u64| {
        let q = p.wrapping_add(usize::try_from(o).unwrap_or(0));
        // SAFETY: inside the guest range the call named.
        unsafe { q.write_volatile(q.read_volatile()) }
    };
    for o in (0..len).step_by(0x1000) {
        touch(o);
    }
    touch(len - 1);
}

fn write_stat(sb: u32, mode: u32, size: u64, t: (i64, i64, i64)) {
    // CellFsStat is 52 bytes, 4-byte aligned: its 64-bit members carry no pad after gid
    // (RPCS3's CHECK_SIZE_ALIGN(CellFsStat, 52, 4)). Laid out 8-byte aligned it overran by 4,
    // and a title that embeds one in a larger object (Dantelion's DLFileDeviceStream) had the
    // fd after it clobbered.
    host::write32(sb, mode);
    host::write32(sb + 0x04, 0); // uid
    host::write32(sb + 0x08, 0); // gid
    host::write64(sb + 0x0C, t.0.cast_unsigned());
    host::write64(sb + 0x14, t.1.cast_unsigned());
    host::write64(sb + 0x1C, t.2.cast_unsigned());
    host::write64(sb + 0x24, size);
    host::write64(sb + 0x2C, 0x200); // blksize
}

// ---- descriptors ----

/// An open file.
pub struct Open {
    stream: Mutex<Stream>,
    /// The guest path (diagnostics, DualSense routing), cut at 191 bytes.
    path: String,
    usm: bool,
    spans: Arc<[Span]>,
    mute: Mutex<dualsense::Mute>,
}

/// An open directory: "." and ".." first, then the host's entries.
struct Dir {
    path: String,
    dots: u8,
    entries: ReadDir,
}

impl Dir {
    /// The next name; `Err` for a listing error.
    fn next(&mut self) -> Option<Result<String, ()>> {
        if self.dots < 2 {
            self.dots += 1;
            return Some(Ok(if self.dots == 1 {
                ".".into()
            } else {
                "..".into()
            }));
        }
        self.entries.next().map(|e| {
            e.map(|e| e.file_name().to_string_lossy().into_owned())
                .map_err(|_| ())
        })
    }
}

enum Slot {
    Free,
    /// Promised to an open under way.
    Taken,
    File(Arc<Open>),
    Dir(Arc<Mutex<Dir>>),
}

/// The descriptors. A number comes back last, after every other free one: a title that closes one
/// twice, or late, would otherwise close the file that had just got the number.
struct Table {
    slots: [Slot; FS_MAX],
    /// Where the search for a free one starts.
    next: usize,
    /// The file each number last stood for, for the log.
    last: [String; FS_MAX],
}

static TABLE: Mutex<Table> = Mutex::new(Table {
    slots: [const { Slot::Free }; FS_MAX],
    next: FIRST,
    last: [const { String::new() }; FS_MAX],
});

/// A descriptor kept for a file about to be opened. Opening first and finding the table full after
/// left a file created, or emptied, by a call that failed.
struct Taken(usize);

impl Taken {
    fn new() -> Option<Self> {
        let mut t = lock(&TABLE);
        let i = (t.next..FS_MAX)
            .chain(FIRST..t.next)
            .find(|&i| matches!(t.slots[i], Slot::Free))?;
        t.slots[i] = Slot::Taken;
        t.next = if i + 1 < FS_MAX { i + 1 } else { FIRST };
        Some(Self(i))
    }

    /// Gives it to `s`; the descriptor.
    fn fill(self, s: Slot) -> u32 {
        let i = self.0;
        // Not ours from here on: closed at once and promised to another open, it would look like
        // this promise still, and the drop would take that one back.
        std::mem::forget(self);
        let mut t = lock(&TABLE);
        t.last[i] = match &s {
            Slot::File(f) => f.path.clone(),
            _ => String::new(),
        };
        t.slots[i] = s;
        i as u32
    }
}

impl Drop for Taken {
    fn drop(&mut self) {
        let s = &mut lock(&TABLE).slots[self.0];
        if matches!(s, Slot::Taken) {
            *s = Slot::Free;
        }
    }
}

/// Closes descriptor `fd` if it is what `kind` says. A read under way on another thread keeps its
/// file until it ends.
fn release(fd: i32, kind: fn(&Slot) -> bool) -> Option<Slot> {
    let i = usize::try_from(fd).ok()?;
    let mut t = lock(&TABLE);
    let s = t.slots.get_mut(i).filter(|s| kind(s))?;
    Some(std::mem::replace(s, Slot::Free))
}

fn file(fd: i32) -> Option<Arc<Open>> {
    let i = usize::try_from(fd).ok().filter(|&i| i < FS_MAX)?;
    match &lock(&TABLE).slots[i] {
        Slot::File(f) => Some(Arc::clone(f)),
        _ => None,
    }
}

fn dir(fd: i32) -> Option<Arc<Mutex<Dir>>> {
    let i = usize::try_from(fd).ok().filter(|&i| i < FS_MAX)?;
    match &lock(&TABLE).slots[i] {
        Slot::Dir(d) => Some(Arc::clone(d)),
        _ => None,
    }
}

/// A descriptor argument: the low word as a signed int, as the C read it.
const fn fd_arg(r: u64) -> i32 {
    (r as u32).cast_signed()
}

fn ret(c: &mut Ctx, rc: i32) {
    c.gpr[3] = i64::from(rc).cast_unsigned();
}

/// What cellFs answers for a transfer the host refused. As a count of 0 and `CELL_OK`, a failed
/// read was the end of the file, and a write to a full disk was one to try again, for good.
fn transfer_error(e: &std::io::Error) -> i32 {
    use std::io::ErrorKind::{
        FileTooLarge, InvalidInput, PermissionDenied, QuotaExceeded, StorageFull,
    };
    match e.kind() {
        StorageFull | QuotaExceeded | FileTooLarge => ENOSPC,
        // The descriptor isn't open for this: EBADF on Unix, access denied on Windows.
        PermissionDenied => EBADF,
        InvalidInput => EINVAL,
        #[cfg(unix)]
        _ if e.raw_os_error() == Some(libc::EBADF) => EBADF,
        _ => EIO,
    }
}

/// What the console answers for a call on a path that the host refused.
fn path_error(e: &std::io::Error) -> i32 {
    use std::io::ErrorKind as K;
    match e.kind() {
        K::NotFound | K::NotADirectory => ENOENT,
        K::AlreadyExists => EEXIST,
        K::IsADirectory => EISDIR,
        K::DirectoryNotEmpty => ENOTEMPTY,
        K::PermissionDenied => EACCES,
        K::ReadOnlyFilesystem => EROFS,
        K::ResourceBusy => EBUSY,
        K::CrossesDevices => EXDEV,
        K::InvalidInput => EINVAL,
        K::InvalidFilename => ENAMETOOLONG,
        K::Unsupported => ENOTSUP,
        K::StorageFull | K::QuotaExceeded | K::FileTooLarge => ENOSPC,
        _ => EIO,
    }
}

/// A transfer's count and the code it ends with.
fn outcome(r: std::io::Result<usize>, what: &str, path: &str) -> (usize, i32) {
    r.map_or_else(
        |e| {
            eprintln!("[fs] {what} '{path}': {e}");
            (0, transfer_error(&e))
        },
        |n| (n, 0),
    )
}

// ---- opening host files ----

/// Opens `path` with POSIX open semantics: the access mode and the create, truncate and append
/// modifiers, none implying another (`fopen` modes can't say `O_WRONLY` without create and
/// truncate, or `O_CREAT` without `O_TRUNC`).
#[cfg(unix)]
fn open_host(path: &str, flags: u32) -> std::io::Result<File> {
    use std::os::fd::FromRawFd;
    let acc = flags & 3;
    let mut o = match acc {
        O_RDWR => libc::O_RDWR,
        O_WRONLY => libc::O_WRONLY,
        _ => libc::O_RDONLY,
    } | libc::O_CLOEXEC;
    for (cell, host) in [
        (O_CREAT, libc::O_CREAT),
        (O_EXCL, libc::O_EXCL),
        (O_TRUNC, libc::O_TRUNC),
        (O_APPEND, libc::O_APPEND),
    ] {
        if flags & cell != 0 {
            o |= host;
        }
    }
    let c = std::ffi::CString::new(path).map_err(|_| std::io::ErrorKind::InvalidInput)?;
    // SAFETY: a C string; the descriptor is ours to own.
    let fd = unsafe { libc::open(c.as_ptr(), o, 0o666 as libc::c_uint) };
    if fd < 0 {
        return Err(std::io::Error::last_os_error());
    }
    // SAFETY: a fresh descriptor.
    Ok(unsafe { File::from_raw_fd(fd) })
}

/// As the Unix one, through the CRT's rules: create or truncate on a read-only open
/// happens first, since the platform API can't combine them.
#[cfg(not(unix))]
fn open_host(path: &str, flags: u32) -> std::io::Result<File> {
    let acc = flags & 3;
    let new = flags & (O_CREAT | O_EXCL) == O_CREAT | O_EXCL;
    let (create, trunc) = (flags & O_CREAT != 0, flags & O_TRUNC != 0);
    let first = (create || trunc) && acc == O_RDONLY;
    if first {
        std::fs::OpenOptions::new()
            .write(true)
            .create(create)
            .create_new(new)
            .truncate(trunc)
            .open(path)?;
    }
    std::fs::OpenOptions::new()
        .read(acc != O_WRONLY)
        // Not `append`: that handle can't be truncated. The stream finds the end itself.
        .write(acc != O_RDONLY)
        .create(create && !first)
        .create_new(new && !first)
        .truncate(trunc && !first)
        .open(path)
}

/// Opens `path`, trying again for three seconds while the host is only busy. On Windows a virus
/// scanner or the indexer may hold a file for a moment, which once ended a title's boot at random
/// ("Cg shader file could not be read"). A missing file is missing at once: titles look for files
/// that aren't there, and waiting for each looked like a hang.
fn open_patiently(path: &str, flags: u32) -> std::io::Result<File> {
    let busy = |e: &std::io::Error| {
        let code = e.raw_os_error();
        #[cfg(windows)]
        // Sharing and lock violations, no resources; access denied, which for a write is also
        // a read-only file's answer.
        return matches!(code, Some(32 | 33 | 1450)) || code == Some(5) && flags & 3 == O_RDONLY;
        #[cfg(not(windows))]
        return matches!(
            code,
            Some(libc::EMFILE | libc::ENFILE | libc::EINTR | libc::EAGAIN)
        );
    };
    for _ in 0..3000 {
        match open_host(path, flags) {
            // A second try with O_EXCL could meet the file its first one made.
            Err(e) if busy(&e) && flags & O_EXCL == 0 => {
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            done => return done,
        }
    }
    open_host(path, flags)
}

/// The hook the Android companion sets to hear which level is loading.
static LEVEL_HOOK: OnceLock<unsafe extern "C" fn(*const std::ffi::c_char)> = OnceLock::new();

// ---- handlers ----

/// `cellFsSdataOpen`, with `cellFsOpen`'s arguments. A file in Sony's encrypted container
/// (`NPD`) needs keys this runtime has none of: opening it would hand the title the encrypted
/// bytes. One that was decrypted beforehand opens as it is.
fn sdata_open(c: &mut Ctx) {
    use std::io::Read;
    let encrypted = guest_path(c.gpr[3] as u32).is_ok_and(|path| {
        let mut magic = [0; 4];
        let encrypted = File::open(host_path(&path))
            .is_ok_and(|mut f| f.read_exact(&mut magic).is_ok())
            && magic == *b"NPD\0";
        if encrypted {
            println!("[fs] {path} is encrypted SDATA: decrypt it first");
        }
        encrypted
    });
    if encrypted {
        return ret(c, EACCES);
    }
    open(c);
}

fn open(c: &mut Ctx) {
    let gpath = match guest_path(c.gpr[3] as u32) {
        Ok(p) => p,
        Err(e) => return ret(c, e),
    };
    let flags = c.gpr[4] as u32;
    let fd_ptr = c.gpr[5] as u32;
    let read_only = flags & (3 | O_CREAT | O_TRUNC | O_APPEND) == O_RDONLY;
    let hpath = host::menu_archive_path(&host_path(&gpath), HOST_MAX, read_only);
    // A bare device root ("/dev_bdvd") is a folder, and opening one fails on Windows. Real
    // cellFsOpen answers EISDIR, which a title reads as "the medium is mounted": YDKJ probes
    // the disc so before loading its Scaleform UI and FMOD banks, and ENOENT read as no disc.
    if std::fs::metadata(&hpath).is_ok_and(|m| m.is_dir()) {
        return ret(c, EISDIR);
    }
    // APH_SKIP_MOVIES=1 (Aphelion's switch): a Bink movie reads as absent, so the title skips it.
    static SKIP: OnceLock<bool> = OnceLock::new();
    if *SKIP.get_or_init(|| {
        env("APH_SKIP_MOVIES").is_some_and(|e| !e.is_empty() && !e.starts_with('0'))
    }) && gpath.len() > 4
        && gpath
            .get(gpath.len() - 4..)
            .is_some_and(|e| e.eq_ignore_ascii_case(".bik"))
    {
        eprintln!("[movies] skipping {gpath} (APH_SKIP_MOVIES)");
        return ret(c, ENOENT);
    }
    let Some(slot) = Taken::new() else {
        return ret(c, EMFILE);
    };
    let f = match open_patiently(&hpath, flags) {
        Ok(f) => f,
        // O_CREAT with O_EXCL: the title asked not to touch a file that is there.
        Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => return ret(c, EEXIST),
        Err(e) => {
            eprintln!("[fs] open FAIL '{gpath}' -> '{hpath}' (flags={flags:#X}): {e}");
            if env("PS3_FS_TRAP").is_some_and(|t| !t.is_empty() && gpath.contains(t)) {
                eprintln!("[fs] PS3_FS_TRAP hit");
                std::process::abort();
            }
            // Titles know this call's ENOENT; a disk that is full is another matter.
            return ret(
                c,
                if path_error(&e) == ENOSPC {
                    ENOSPC
                } else {
                    ENOENT
                },
            );
        }
    };
    let stream = Stream::new(f, flags & O_APPEND != 0 && flags & 3 != O_RDONLY);
    let path = cut(gpath.clone(), 192);
    // The archive a level streams from names the level being loaded (the Android companion's
    // weapon wheel and map). `level_cached.psarc` does not: A Crack in Time and Tools of
    // Destruction open the next level's ahead of time, while this one is played.
    if let Some(h) = LEVEL_HOOK.get()
        && gpath.contains("/packed/levels/")
        && gpath.contains("/level_uncached.psarc")
        && let Ok(s) = std::ffi::CString::new(gpath.as_str())
    {
        // SAFETY: the hook's contract: a C string for the length of the call.
        unsafe { h(s.as_ptr()) };
    }
    let spans = if gpath.len() <= 6 || !gpath.ends_with(".psarc") {
        Arc::default()
    } else if read_only {
        dualsense::psarc_index_once(&path, &hpath, &stream)
    } else {
        dualsense::psarc_forget(&hpath);
        // Only what is read needs spans.
        if flags & 3 == O_WRONLY {
            Arc::default()
        } else {
            dualsense::psarc_index(&path, &stream).into()
        }
    };
    let open = Open {
        stream: Mutex::new(stream),
        usm: gpath.contains(".usm"),
        path,
        spans,
        mute: Mutex::default(),
    };
    let fd = slot.fill(Slot::File(Arc::new(open)));
    if fd_ptr != 0 {
        host::write32(fd_ptr, fd);
    }
    eprintln!("[fs] open '{gpath}' -> fd {fd}");
    ret(c, 0);
}

fn close(c: &mut Ctx) {
    let open = close_file(c);
    ret(c, if open { 0 } else { EBADF });
}

/// Closes the file whose descriptor is the first argument; whether there was one.
fn close_file(c: &Ctx) -> bool {
    let fd = fd_arg(c.gpr[3]);
    let Some(Slot::File(f)) = release(fd, |s| matches!(s, Slot::File(_))) else {
        not_open(c, "close");
        return false;
    };
    if f.usm && env("PS3_FSLOG_READS").is_some() {
        eprintln!("[USMRD] CLOSE usm fd={fd}");
    }
    if env("FS_READ_ALL").is_some() {
        eprintln!("[fs] close fd={fd} '{}'{}", f.path, caller(c));
    }
    true
}

/// Says that `what` came for a descriptor that names nothing open of that kind, and what it named last: a close
/// that comes twice, or a call that comes late.
fn not_open(c: &Ctx, what: &str) {
    static LINES: AtomicU32 = AtomicU32::new(0);
    if !first(&LINES, 40) {
        return;
    }
    let fd = fd_arg(c.gpr[3]);
    let last = usize::try_from(fd)
        .ok()
        .and_then(|i| lock(&TABLE).last.get(i).cloned())
        .unwrap_or_default();
    eprintln!(
        "[fs] {what} of fd {fd}, which isn't open (last '{last}'){}",
        caller(c)
    );
}

/// The calling thread, where it returns to, and its callers up the stack's back chain: each one's
/// saved LR is 16 bytes into its frame.
fn caller(c: &Ctx) -> String {
    use std::fmt::Write;
    let mut out = format!(
        " t={}us thread={} lr={:#010X} callers",
        host::qpc_us(),
        c.thread_id,
        c.lr as u32
    );
    let mut sp = c.gpr[1] as u32;
    for _ in 0..4 {
        sp = guest_be32(sp.wrapping_add(4));
        if sp < 0x1_0000 {
            break;
        }
        let _ = write!(out, " {:08X}", guest_be32(sp.wrapping_add(20)));
    }
    out
}

thread_local! {
    /// This thread's last cellFsLseek: a read on that fd right after it must start where it
    /// put the position; otherwise another thread moved it in between ([fs] POSITION RACE).
    static SEEK: Cell<(i32, u64)> = const { Cell::new((-1, 0)) };
}

/// The read counters of the `[fs] read` log: the total and per-fd counts.
struct ReadLog {
    total: AtomicU64,
    lines: AtomicU32,
    count: [AtomicU32; FS_MAX],
}
static READS: ReadLog = ReadLog {
    total: AtomicU64::new(0),
    lines: AtomicU32::new(0),
    count: [const { AtomicU32::new(0) }; FS_MAX],
};

#[allow(
    clippy::too_many_lines,
    reason = "one handler and its diagnostics, as the C had it"
)]
fn read(c: &mut Ctx) {
    let fd = fd_arg(c.gpr[3]);
    let buf = c.gpr[4] as u32;
    let raw = c.gpr[5];
    let nread_ptr = c.gpr[6] as u32;
    let Some(o) = file(fd) else {
        return none_moved(c, nread_ptr);
    };
    let mut s = lock(&o.stream);
    let before = s.pos();
    let (sfd, spos) = SEEK.get();
    if sfd == fd {
        if before != spos {
            static RACES: AtomicU32 = AtomicU32::new(0);
            if first(&RACES, 64) {
                let n = RACES.load(Relaxed);
                eprintln!(
                    "[fs] POSITION RACE fd={fd}: this thread seeked to {spos}, the read starts at {before} ({n} so far)"
                );
            }
        }
        SEEK.set((-1, 0));
    }
    let want = raw.min(limit().saturating_sub(u64::from(buf)));
    prefault(buf, want);
    let len = usize::try_from(want).unwrap_or(0);
    // SAFETY: the guest buffer the call names, inside the guest space.
    let dst = unsafe { guest(buf, len) };
    let r = host::ww_bracket(dst.as_ptr(), len, || s.read(dst));
    let (mut n, err) = outcome(r, "read", &o.path);
    drop(s);
    dualsense::after_read(&o, before, &mut dst[..n]);
    // PS3_FSLOG_EOF=<fd>,<bytes>: end of file past <bytes> on one descriptor, so a movie the
    // port renders too slowly to watch to its end finishes. A testing knob, not a fix.
    static EOF: OnceLock<Option<(i32, i64)>> = OnceLock::new();
    if let Some((efd, elim)) = *EOF.get_or_init(|| {
        env("PS3_FSLOG_EOF").map(|e| {
            (
                i32::try_from(atoll(e)).unwrap_or(-1),
                e.split_once(',').map_or(0, |(_, l)| atoll(l)),
            )
        })
    }) && efd >= 0
        && fd == efd
        && elim > 0
        && before.cast_signed() >= elim
    {
        static ONCE: AtomicU32 = AtomicU32::new(0);
        if ONCE.fetch_add(1, Relaxed) == 0 {
            eprintln!("[fs] PS3_FSLOG_EOF: fd={fd} truncated at {elim} bytes");
        }
        n = 0;
    }
    // Of what was read: the buffer may end before four bytes, and with it guest memory.
    let mut head = [0u8; 4];
    let seen = n.min(4);
    head[..seen].copy_from_slice(&dst[..seen]);
    let magic = || format!("{:08X}", u32::from_be_bytes(head));
    if o.usm && env("PS3_FSLOG_READS").is_some() {
        eprintln!(
            "[USMRD] READ usm fd={fd} nbytes={want} -> {n} magic={} pos={before} lr={:#010X}",
            magic(),
            c.lr as u32
        );
    }
    // PS3_FSLOG_READS=<fd>: every read on one descriptor.
    if env("PS3_FSLOG_READS")
        .is_some_and(|w| i32::try_from(atoll(w)).is_ok_and(|w| w >= 0 && w == fd))
    {
        eprintln!("[fsread] fd={fd} want={want} got={n} pos={before}");
    }
    if env("PS3_FSLOG").is_some() {
        static LINES: AtomicU32 = AtomicU32::new(0);
        if first(&LINES, 20) {
            let eof = u8::from(n < len);
            eprintln!(
                "[FSDBG] fd={fd} raw_nbytes={raw:#X} clamped={want:#X} buf={buf:#010X} fpos_before={before} n={n} eof={eof} err=0"
            );
        }
        #[cfg(windows)]
        if buf == 0 && raw > 0x10000 {
            null_buffer_trace();
        }
    }
    // Per-fd first reads, not only the first 50 lines, so "opened and never read" can be told
    // from "read after the log ran out". FS_READ_ALL=1 logs every read, and every close.
    crate::rsx::shader_keys::read_from_disc(n as u64);
    let total = READS.total.fetch_add(n as u64, Relaxed) + n as u64;
    let first_for_fd = usize::try_from(fd)
        .ok()
        .and_then(|i| READS.count.get(i))
        .is_some_and(|k| k.fetch_add(1, Relaxed) == 0);
    if first(&READS.lines, 50) || first_for_fd || env("FS_READ_ALL").is_some() {
        let tag = if first_for_fd {
            "  <= FIRST READ ON THIS FD"
        } else {
            ""
        };
        eprintln!(
            "[fs] read fd={fd} nbytes={want} -> {n} (magic={}, total={total}){tag}",
            magic()
        );
        if env("FS_READ_PATH").is_some() && !o.path.is_empty() {
            eprintln!("        from {}", o.path);
        }
    }
    if env("PS3_FSLOG_TOC").is_some() && want >= 50_000 {
        // data.toc read: who parses it?
        eprintln!(
            "[TOC] data.toc read into buf={buf:#010X} n={n}; lr={:#010X}; guest-stack RAs:",
            c.lr
        );
        let sp = c.gpr[1] as u32;
        for i in 0..128u32 {
            let a = sp.wrapping_add(i * 4);
            if u64::from(a) + 4 > limit() {
                break;
            }
            let w = guest_be32(a);
            if (0x10000..0x60_0000).contains(&w) {
                eprintln!("[TOC]   ra {w:#010X} (@sp+{:#X})", i * 4);
            }
        }
    }
    if nread_ptr != 0 {
        host::write64(nread_ptr, n as u64);
    }
    ret(c, err);
}

/// PS3_FSLOG: the host return addresses (module offsets) of a read into guest address 0,
/// twice.
#[cfg(windows)]
fn null_buffer_trace() {
    use windows_sys::Win32::System::Diagnostics::Debug::RtlCaptureStackBackTrace;
    use windows_sys::Win32::System::LibraryLoader::GetModuleHandleA;
    static N: AtomicU32 = AtomicU32::new(0);
    if N.fetch_add(1, Relaxed) >= 2 {
        return;
    }
    let mut fr = [std::ptr::null_mut(); 30];
    // SAFETY: a frame array of 30.
    let n = unsafe { RtlCaptureStackBackTrace(0, 30, fr.as_mut_ptr(), std::ptr::null_mut()) };
    // SAFETY: the process's own module.
    let mb = unsafe { GetModuleHandleA(std::ptr::null()) } as usize;
    let rvas: Vec<String> = fr[..usize::from(n).min(16)]
        .iter()
        .map(|&f| format!("{:X}", (f as usize).wrapping_sub(mb)))
        .collect();
    eprintln!("[FSBT] null-buf read caller rvas: {}", rvas.join(" "));
}

/// A transfer on a descriptor that isn't open: `EBADF`, and a count of 0 for a caller that looks at
/// nothing else.
fn none_moved(c: &mut Ctx, count: u32) {
    not_open(c, "transfer");
    if count != 0 {
        host::write64(count, 0);
    }
    ret(c, EBADF);
}

fn write(c: &mut Ctx) {
    let fd = fd_arg(c.gpr[3]);
    let buf = c.gpr[4] as u32;
    let nbytes = c.gpr[5];
    let nwr_ptr = c.gpr[6] as u32;
    let Some(o) = file(fd) else {
        return none_moved(c, nwr_ptr);
    };
    let want = nbytes.min(limit().saturating_sub(u64::from(buf)));
    // The kernel reads the buffer: the same reserved-page trap.
    prefault(buf, want);
    let len = usize::try_from(want).unwrap_or(0);
    // SAFETY: the guest buffer the call names, inside the guest space.
    let r = lock(&o.stream).write(unsafe { guest(buf, len) });
    let (n, err) = outcome(r, "write", &o.path);
    if nwr_ptr != 0 {
        host::write64(nwr_ptr, n as u64);
    }
    ret(c, err);
}

/// `cellFsFGetBlockSize(fd, u64* sector, u64* block)` / `cellFsGetBlockSize(path, ...)`.
///
/// Titles size and align their reads to the answer. Unregistered, the out-parameters were never
/// written: The Orange Box's chooser then re-read the same 64 KB of `APP_CHOOSER.GRP` 241,997
/// times (15.86 GB against a 4 MB file). `PS3_FS_BLOCK_SIZE` overrides the 4096.
fn report_block_size(c: &mut Ctx) {
    static BS: OnceLock<u64> = OnceLock::new();
    let bs = *BS.get_or_init(|| {
        match env("PS3_FS_BLOCK_SIZE")
            .filter(|e| !e.is_empty())
            .map(|e| parse_int(e, true))
        {
            None | Some(0) => 4096,
            Some(v) => v.cast_unsigned(),
        }
    });
    let (sec, blk) = (c.gpr[4] as u32, c.gpr[5] as u32);
    if sec != 0 {
        host::write64(sec, bs);
    }
    if blk != 0 {
        host::write64(blk, bs);
    }
    ret(c, 0);
}

fn f_get_block_size(c: &mut Ctx) {
    if file(fd_arg(c.gpr[3])).is_none() {
        return ret(c, EBADF);
    }
    report_block_size(c);
}

/// The path form: the answer depends on the device, and every mount is the same host file
/// system.
fn get_block_size(c: &mut Ctx) {
    report_block_size(c);
}

fn lseek(c: &mut Ctx) {
    let fd = fd_arg(c.gpr[3]);
    let off = c.gpr[4].cast_signed();
    let whence = c.gpr[5] as u32;
    let pos_ptr = c.gpr[6] as u32;
    let Some(o) = file(fd) else {
        return ret(c, EBADF);
    };
    // An unknown whence, or a seek to before the start of the file, is EINVAL and leaves the
    // offset where it was.
    if whence > SEEK_END {
        return ret(c, EINVAL);
    }
    let mut s = lock(&o.stream);
    let from = match whence {
        0 => Some(0),
        1 => Some(s.pos()),
        _ => s.len().ok(),
    };
    let Some(p) = from
        .and_then(|b| b.checked_add_signed(off))
        .filter(|&p| i64::try_from(p).is_ok())
    else {
        return ret(c, EINVAL);
    };
    s.set_pos(p);
    drop(s);
    SEEK.set((fd, p));
    if pos_ptr != 0 {
        host::write64(pos_ptr, p);
    }
    ret(c, 0);
}

fn stat(c: &mut Ctx) {
    let gpath = match guest_path(c.gpr[3] as u32) {
        Ok(p) => p,
        Err(e) => return ret(c, e),
    };
    let sb = c.gpr[4] as u32;
    let log = env("PS3_FSLOG").is_some();
    let Ok(m) = path::metadata(&host_path(&gpath)) else {
        if log {
            eprintln!("[fs] stat '{gpath}' -> ENOENT");
        }
        return ret(c, ENOENT);
    };
    let t = stream::times(&m);
    if log {
        eprintln!("[fs] stat '{gpath}' -> OK (size={})", t.size);
    }
    let mode = if t.dir {
        S_IFDIR | 0x1FF
    } else {
        S_IFREG | 0x1B6
    };
    // The file's own times: written as 0 (1970) once, so a title listing a folder by date saw
    // them all equal.
    if sb != 0 {
        write_stat(sb, mode, t.size, (t.atime, t.mtime, t.ctime));
    }
    if log && gpath.contains(".toc") {
        eprintln!("[FSDBG] cellFsStat('{gpath}') -> size={:#X}", t.size);
    }
    ret(c, 0);
}

fn fstat(c: &mut Ctx) {
    let fd = fd_arg(c.gpr[3]);
    let sb = c.gpr[4] as u32;
    let Some(o) = file(fd) else {
        return ret(c, EBADF);
    };
    let (mut sz, t) = {
        let s = lock(&o.stream);
        (s.len().unwrap_or(0), s.times().unwrap_or_default())
    };
    // FS_FSTAT_CAP=<bytes> (FS_FSTAT_CAP_PATH=<substr> limits it to one file): a diagnostic
    // that reports a smaller size, to see whether a title's read-or-probe split follows it.
    if let Some(cap) = env("FS_FSTAT_CAP")
        && env("FS_FSTAT_CAP_PATH").is_none_or(|p| p.is_empty() || o.path.contains(p))
    {
        let cap = parse_int(cap, true);
        if cap > 0 && sz.cast_signed() > cap {
            eprintln!("[fs] fstat fd={fd} size {sz} -> capped {cap} (FS_FSTAT_CAP)");
            sz = cap.cast_unsigned();
        }
    }
    if sb != 0 {
        write_stat(sb, S_IFREG | 0x1B6, sz, (t.atime, t.mtime, t.ctime));
    }
    static N: AtomicU32 = AtomicU32::new(0);
    if env("PS3_FSLOG").is_some() && first(&N, 12) {
        eprintln!("[FSDBG] cellFsFstat(fd={fd}) -> size={sz:#X}");
    }
    ret(c, 0);
}

fn opendir(c: &mut Ctx) {
    let gpath = match guest_path(c.gpr[3] as u32) {
        Ok(p) => p,
        Err(e) => return ret(c, e),
    };
    let fd_ptr = c.gpr[4] as u32;
    let hpath = host_path(&gpath);
    let d = std::fs::read_dir(&hpath);
    if env("PS3_FSLOG").is_some() {
        eprintln!(
            "[fs] opendir '{gpath}' -> {}",
            if d.is_ok() { "OK" } else { "ENOENT" }
        );
    }
    let Ok(entries) = d else {
        return ret(c, ENOENT);
    };
    let d = Dir {
        path: hpath,
        dots: 0,
        entries,
    };
    let Some(slot) = Taken::new() else {
        return ret(c, EMFILE);
    };
    let fd = slot.fill(Slot::Dir(Arc::new(Mutex::new(d))));
    if fd_ptr != 0 {
        host::write32(fd_ptr, fd);
    }
    ret(c, 0);
}

/// `CellFsDirent`: `d_type` (1 byte), `d_namlen` (1), `d_name` (256); 0x102 bytes.
fn readdir(c: &mut Ctx) {
    let fd = fd_arg(c.gpr[3]);
    let dirent = c.gpr[4] as u32;
    let nread_ptr = c.gpr[5] as u32;
    let Some(d) = dir(fd) else {
        return ret(c, EBADF);
    };
    let mut d = lock(&d);
    let Some(Ok(name)) = d.next() else {
        if nread_ptr != 0 {
            host::write64(nread_ptr, 0);
        }
        return ret(c, 0);
    };
    // "." and ".." are always folders: a title walking a tree skips the dot entries by type
    // and name, and one typed as a file would go to its file handler.
    let dot = name == "." || name == "..";
    let is_dir = dot || std::fs::metadata(format!("{}/{name}", d.path)).is_ok_and(|m| m.is_dir());
    drop(d);
    if dirent != 0 {
        let nl = name.len().min(255);
        // SAFETY: the guest's dirent buffer.
        let out = unsafe { guest(dirent, 2 + nl + 1) };
        out[0] = if is_dir { TYPE_DIR } else { TYPE_REG };
        out[1] = nl as u8;
        out[2..2 + nl].copy_from_slice(&name.as_bytes()[..nl]);
        out[2 + nl] = 0;
    }
    if nread_ptr != 0 {
        host::write64(nread_ptr, 0x102);
    }
    ret(c, 0);
}

/// `CellFsDirectoryEntry` is a 52-byte stat and a 258-byte dirent, rounded to four bytes: 312.
/// `entries_size` is bytes; `data_count` a big-endian count of whole entries. The stream is
/// the one cellFsReaddir and cellFsClosedir use.
fn get_directory_entries(c: &mut Ctx) {
    let fd = c.gpr[3] as u32;
    let entries = c.gpr[4] as u32;
    let bytes = c.gpr[5] as u32;
    let count_ptr = c.gpr[6] as u32;
    if entries == 0
        || count_ptr == 0
        || u64::from(entries) + u64::from(bytes) > limit()
        || u64::from(count_ptr) + 4 > limit()
    {
        c.gpr[3] = u64::from(EFAULT);
        return;
    }
    let Some(d) = (fd >= 3).then(|| dir(fd.cast_signed())).flatten() else {
        c.gpr[3] = u64::from(EBADF.cast_unsigned());
        return;
    };
    let mut d = lock(&d);
    c.gpr[3] = 0;
    let mut count = 0u32;
    while count < bytes / 312 {
        let name = match d.next() {
            None => break,
            Some(Err(())) => {
                c.gpr[3] = u64::from(EIO.cast_unsigned());
                break;
            }
            Some(Ok(n)) => n,
        };
        let Ok(m) = std::fs::metadata(format!("{}/{name}", d.path)) else {
            // The entry vanished or can't be inspected: the rest are still there.
            continue;
        };
        let t = stream::times(&m);
        let out = entries + count * 312;
        // SAFETY: inside the guest's entries buffer (checked above).
        unsafe { guest(out, 312) }.fill(0);
        write_stat(
            out,
            if t.dir { S_IFDIR } else { S_IFREG } | t.perm,
            t.size,
            (t.atime, t.mtime, t.ctime),
        );
        let nl = name.len().min(255);
        // SAFETY: as above.
        let e = unsafe { guest(out + 52, 2 + nl) };
        e[0] = if t.dir { TYPE_DIR } else { TYPE_REG };
        e[1] = nl as u8;
        e[2..].copy_from_slice(&name.as_bytes()[..nl]);
        count += 1;
    }
    drop(d);
    host::write32(count_ptr, count);
}

fn closedir(c: &mut Ctx) {
    let fd = fd_arg(c.gpr[3]);
    let open = release(fd, |s| matches!(s, Slot::Dir(_))).is_some();
    if !open {
        not_open(c, "closedir");
    }
    ret(c, if open { 0 } else { EBADF });
}

/// `cellFsMkdir(path, mode)`: creates the folder and its parents. A no-op once broke titles
/// that create a folder and wait for it (LBP's boot waits for `/dev_hdd0/game/<title>/USRDIR`).
/// An existing folder is fine.
fn mkdir(c: &mut Ctx) {
    let gpath = match guest_path(c.gpr[3] as u32) {
        Ok(p) => p,
        Err(e) => return ret(c, e),
    };
    let hpath = host_path(&gpath);
    let p = hpath.trim_end_matches(['/', '\\']);
    let p = if p.is_empty() {
        &hpath[..1.min(hpath.len())]
    } else {
        p
    };
    let made = std::fs::create_dir_all(p);
    let ok = made.is_ok() || std::fs::metadata(p).is_ok_and(|m| m.is_dir());
    if env("PS3_FSLOG").is_some() {
        eprintln!(
            "[fs] mkdir '{gpath}' -> '{hpath}' ({})",
            if ok { "OK" } else { "FAIL" }
        );
    }
    // A title told that its save folder is there went on to save into nothing.
    ret(
        c,
        made.map_or_else(|e| if ok { 0 } else { path_error(&e) }, |()| 0),
    );
}

/// Moves a file or folder, replacing a file that is there in one step. What a title wrote to the
/// file is on the disk before the new name is ([`crate::durable::rename`]).
fn move_path(from: &str, to: &str, make_folders: bool) -> Result<(), i32> {
    if path::is_mount(from) || path::is_mount(to) {
        return Err(EBUSY);
    }
    let (here, there) = (own_path(from).ok_or(ENOENT)?, own_path(to).ok_or(ENOENT)?);
    let (here, there) = (std::path::Path::new(&here), std::path::Path::new(&there));
    if make_folders && let Some(folder) = there.parent() {
        // The rename says what is wrong, if anything is.
        let _ = std::fs::create_dir_all(folder);
    }
    crate::durable::rename(here, there).map_err(|e| path_error(&e))
}

/// `cellFsRename(from, to)`: moves a file or folder, making the folders on the way to its new
/// place. A title's install step puts files where they belong with it.
fn rename(c: &mut Ctx) {
    let (from, to) = (c.gpr[3] as u32, c.gpr[4] as u32);
    if from == 0 || to == 0 {
        c.gpr[3] = u64::from(EFAULT);
        return;
    }
    let (from, to) = match (guest_path(from), guest_path(to)) {
        (Ok(from), Ok(to)) => (from, to),
        (Err(e), _) | (_, Err(e)) => return ret(c, e),
    };
    let rc = move_path(&from, &to, true).err().unwrap_or(0);
    println!("[fs] rename '{from}' -> '{to}': {rc:#X}");
    ret(c, rc);
}

fn ok(c: &mut Ctx) {
    ret(c, 0);
}

fn none(c: &mut Ctx) {
    ret(c, ENOENT);
}

/// `(fd)`: what was written is on the disk. Writes go straight to the host, so only a power cut
/// could lose them; a title that asks is about to rely on them.
fn fsync(c: &mut Ctx) {
    let fd = fd_arg(c.gpr[3]);
    let Some(o) = file(fd) else {
        return ret(c, EBADF);
    };
    let r = lock(&o.stream).flush();
    if let Err(e) = &r {
        eprintln!("[fs] fsync '{}': {e}", o.path);
    }
    ret(c, r.map_or_else(|e| transfer_error(&e), |()| 0));
}

/// `(fd, u64 size)`. The libs/filesystem version looked fds up in a table cellFsOpen here never
/// fills, so it always answered EBADF.
fn ftruncate(c: &mut Ctx) {
    let fd = fd_arg(c.gpr[3]);
    let Some(o) = file(fd) else {
        return ret(c, EBADF);
    };
    let r = lock(&o.stream).set_len(c.gpr[4]);
    if env("PS3_FSLOG").is_some() {
        eprintln!(
            "[FSDBG] cellFsFtruncate(fd={fd}, size={:#X}) -> {}",
            c.gpr[4],
            if r.is_ok() { 0 } else { -1 }
        );
    }
    ret(c, r.map_or_else(|e| transfer_error(&e), |()| 0));
}

/// `(path, u32* block_size, u64* free_block_count)`: a 4 KiB block and 32 GiB free, enough for
/// any cache and the same on every host. Unregistered, a title sizing a cache read whatever
/// was in the out-parameters.
fn get_free_size(c: &mut Ctx) {
    let (bs, fb) = (c.gpr[4] as u32, c.gpr[5] as u32);
    if bs != 0 {
        host::write32(bs, 4096);
    }
    if fb != 0 {
        host::write64(fb, (32 << 30) / 4096);
    }
    ret(c, 0);
}

/// The fields of a `CellFsAio` (big-endian, 0x28 bytes): fd at 0, offset at 8, buffer at 0x10,
/// size at 0x18, user data at 0x20.
struct Aio {
    fd: i32,
    offset: u64,
    buf: u32,
    size: u64,
}

fn aio_args(aio: u32) -> Aio {
    Aio {
        fd: guest_be32(aio).cast_signed(),
        offset: guest_be64(aio + 0x08),
        buf: guest_be32(aio + 0x10),
        size: guest_be64(aio + 0x18),
    }
}

/// Scott Pilgrim loads everything through cellFsAioRead; with it unresolved its loader thread
/// waited on requests nothing completed. The read runs now and the completion callback
/// `(CellFsAio* aio, s32 error, s32 id, u64 size)` fires before the submit returns. A title that
/// submits and only then arms what the callback signals would miss it; completion moves to a
/// worker thread if one shows up.
///
/// AIO reads are absolute: they don't move the fd's position, and the guest issues them from
/// several threads at once on the same fd as its plain reads.
fn aio_read(c: &mut Ctx) {
    static ID: AtomicI32 = AtomicI32::new(1);
    let (aio, id_ptr, cb) = (c.gpr[3] as u32, c.gpr[4] as u32, c.gpr[5] as u32);
    let a = aio_args(aio);
    let id = ID.fetch_add(1, Relaxed);
    if id_ptr != 0 {
        host::write32(id_ptr, id.cast_unsigned());
    }
    let (mut n, mut err, mut size) = (0usize, ENOENT, a.size);
    if let Some(o) = file(a.fd) {
        size = size.min(limit().saturating_sub(u64::from(a.buf)));
        prefault(a.buf, size);
        let len = usize::try_from(size).unwrap_or(0);
        // SAFETY: the guest buffer the control block names.
        let dst = unsafe { guest(a.buf, len) };
        let r = host::ww_bracket(dst.as_ptr(), len, || lock(&o.stream).read_at(dst, a.offset));
        (n, err) = outcome(r, "aio read", &o.path);
    }
    if env("PS3_FSLOG").is_some() {
        eprintln!(
            "[fs] aio read id={id} fd={} off={} size={size} -> {n}",
            a.fd, a.offset
        );
    }
    ret(c, 0);
    if cb != 0 {
        let wide = |v: i32| i64::from(v).cast_unsigned();
        host::invoke_guest(
            cb,
            [u64::from(aio), wide(err), wide(id), n as u64, 0, 0, 0, 0],
        );
    }
}

/// MLB The Show 16 copies files into its `/dev_hdd1` cache in 64 KB chunks, each with
/// cellFsAioWrite, and polls a word its callback sets. The same contract and shortcut as
/// [`aio_read`]; the fd's position stays where it was.
fn aio_write(c: &mut Ctx) {
    static ID: AtomicI32 = AtomicI32::new(1);
    let (aio, id_ptr, cb) = (c.gpr[3] as u32, c.gpr[4] as u32, c.gpr[5] as u32);
    let a = aio_args(aio);
    let id = ID.fetch_add(1, Relaxed);
    if id_ptr != 0 {
        host::write32(id_ptr, id.cast_unsigned());
    }
    let (mut n, mut err, mut size) = (0usize, ENOENT, a.size);
    if let Some(o) = file(a.fd) {
        size = size.min(limit().saturating_sub(u64::from(a.buf)));
        prefault(a.buf, size);
        // SAFETY: the guest buffer the control block names.
        let src = unsafe { guest(a.buf, usize::try_from(size).unwrap_or(0)) };
        let r = lock(&o.stream).write_at(src, a.offset);
        (n, err) = outcome(r.map(|(n, _)| n), "aio write", &o.path);
        if err == 0 && (n as u64) < size {
            err = EIO;
        }
    }
    if env("PS3_FSLOG").is_some() {
        eprintln!(
            "[fs] aio write id={id} fd={} off={} size={size} -> {n}",
            a.fd, a.offset
        );
    }
    ret(c, 0);
    if cb != 0 {
        let wide = |v: i32| i64::from(v).cast_unsigned();
        host::invoke_guest(
            cb,
            [u64::from(aio), wide(err), wide(id), n as u64, 0, 0, 0, 0],
        );
    }
}

/// The NID of an exported name (`ps3_compute_nid`).
fn nid(name: &str) -> u32 {
    crate::hle::nid(name.as_bytes())
}

macro_rules! handlers {
    ($($c:ident => $f:path),* $(,)?) => {
        $(
            /// The C-callable form of the handler.
            unsafe extern "C" fn $c(ctx: *mut Ctx) {
                // SAFETY: the HLE dispatcher passes the calling thread's own context.
                if let Some(c) = unsafe { ctx.as_mut() } {
                    $f(c);
                }
            }
        )*
    };
}

handlers! {
    c_open => open, c_sdata_open => sdata_open, c_close => close, c_read => read, c_write => write,
    c_lseek => lseek, c_fget_block_size => f_get_block_size, c_get_block_size => get_block_size,
    c_stat => stat, c_fstat => fstat, c_opendir => opendir, c_readdir => readdir,
    c_get_directory_entries => get_directory_entries, c_closedir => closedir, c_mkdir => mkdir,
    c_rename => rename,
    c_ok => ok, c_none => none, c_fsync => fsync, c_ftruncate => ftruncate, c_get_free_size => get_free_size,
    c_aio_read => aio_read, c_aio_write => aio_write,
}

/// Every handler: by the hash of its name, or by the literal import NID where a title's import
/// doesn't match the friendly name's hash (cellFsSdataOpen, which LBP imports as 0xB1840B53,
/// and the AIO calls).
fn register_all() {
    let by_name: [(&CStr, host::Handler); 23] = [
        (c"cellFsOpen", c_open),
        (c"cellFsSdataOpen", c_sdata_open),
        (c"cellFsClose", c_close),
        (c"cellFsRead", c_read),
        (c"cellFsWrite", c_write),
        (c"cellFsLseek", c_lseek),
        (c"cellFsFGetBlockSize", c_fget_block_size),
        (c"cellFsGetBlockSize", c_get_block_size),
        (c"cellFsStat", c_stat),
        (c"cellFsFstat", c_fstat),
        (c"cellFsOpendir", c_opendir),
        (c"cellFsGetDirectoryEntries", c_get_directory_entries),
        (c"cellFsReaddir", c_readdir),
        (c"cellFsClosedir", c_closedir),
        (c"cellFsMkdir", c_mkdir),
        (c"cellFsRename", c_rename),
        // Rmdir and Unlink are accepted and do nothing; host modes and times aren't modelled.
        (c"cellFsRmdir", c_ok),
        (c"cellFsUnlink", c_ok),
        (c"cellFsFsync", c_fsync),
        (c"cellFsFtruncate", c_ftruncate),
        (c"cellFsGetFreeSize", c_get_free_size),
        (c"cellFsChmod", c_ok),
        (c"cellFsUtime", c_ok),
    ];
    for (name, f) in by_name {
        host::register(nid(name.to_str().unwrap_or("")), name, f);
    }
    // Preallocation (LBP's cache warm-up): host files grow on write, so accepting is right.
    host::register(
        nid("cellFsAllocateFileAreaWithoutZeroFill"),
        c"cellFsAllocateFileAreaWithoutZeroFill",
        c_ok,
    );
    host::register(0xDB86_9F20, c"cellFsAioInit", c_ok);
    host::register(0x9F95_1810, c"cellFsAioFinish", c_ok);
    host::register(0xC1C5_07E7, c"cellFsAioRead", c_aio_read);
    host::register(0x4CEF_342E, c"cellFsAioWrite", c_aio_write);
    // Nothing is ever outstanding, so a cancel has nothing to find; real cellFs answers
    // ENOENT for an unknown id, which callers take as "already done".
    host::register(0x7F13_FC8C, c"cellFsAioCancel", c_none);
}

pub mod ffi {
    //! The C side: `wave/main.cpp` and the ports' `main.cpp` (registration and the VFS root),
    //! and the game's `stubs.cpp` (the DualSense stream level). Nothing here unwinds.
    use std::ffi::c_char;

    /// `const char* ppu_vfs_root`: the host folder the PS3 mount points map into (the one that
    /// holds `PS3_GAME`). The port sets it before guest code runs.
    #[unsafe(no_mangle)]
    #[allow(non_upper_case_globals)]
    pub static mut ppu_vfs_root: *const c_char = c".".as_ptr();

    /// `void cellfs_add_path_mapping(const char* ps3_prefix, const char* host_path)`: does
    /// nothing. The C cellFs had a table of its own beside [`super::host_path`]; Aphelion's
    /// start-up still fills it. Goes when that does.
    #[unsafe(no_mangle)]
    pub const extern "C" fn cellfs_add_path_mapping(
        _prefix: *const std::ffi::c_char,
        _host: *const std::ffi::c_char,
    ) {
    }

    /// `void ppu_fs_register(void)`: registers the cellFs handlers with the HLE table.
    #[unsafe(no_mangle)]
    pub extern "C" fn ppu_fs_register() {
        super::register_all();
    }

    /// `void aph_ds_stream_expect(uint32_t owner, float level, const char* name)`: the
    /// DualSense level for a sound the game starts.
    ///
    /// # Safety
    /// `name` is null or a NUL-terminated string.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn aph_ds_stream_expect(owner: u32, level: f32, name: *const c_char) {
        // SAFETY: the caller's contract.
        let name = unsafe { super::host::text(name) }.unwrap_or_default();
        super::dualsense::stream_expect(owner, level, &name);
    }

    /// `void ppu_fs_on_level_open(void (*hook)(const char* path))`: called with the guest path
    /// each time a level's `level_uncached.psarc` opens (Aphelion's Android companion). Set once;
    /// a second call is ignored.
    #[unsafe(no_mangle)]
    pub extern "C" fn ppu_fs_on_level_open(hook: Option<unsafe extern "C" fn(*const c_char)>) {
        if let Some(h) = hook {
            let _ = super::LEVEL_HOOK.set(h);
        }
    }
}

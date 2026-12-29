//! lv2's file system calls, 801 to 834 (ported from ps3recomp's `runtime/syscalls/sys_fs.c`).
//!
//! On the console cellFs is a thin layer over these, so what they share is one function in the
//! parent module, and a descriptor from one is good in the other. What is here is where the system
//! call says more than the runtime's cellFs does: a folder's parent must exist, a file is really
//! removed, and closing what isn't open is an error.
//!
//! A title's C library turns every error into -1 and `errno`. It never asks about descriptors 0 to
//! 2 here: the console's log has calls of its own.

use super::{
    Ctx, EBADF, EBUSY, EEXIST, EFAULT, EINVAL, EIO, EISDIR, ENOENT, ENOSYS, ENOTDIR, ENOTEMPTY,
    Slot, Stream, dir, fd_arg, file, fstat, fsync, ftruncate, guest_be64, guest_path, lseek,
    move_path, open, opendir, own_path, path, path_error, read, readdir, release, stat, write,
};
use crate::lv2::cell::Table;
use std::fs::{self, File, FileTimes};
use std::time::{Duration, SystemTime};

type Answer = Result<(), i32>;

/// Runs a handler shared with cellFs, which leaves its answer in r3.
fn shared(c: &mut Ctx, f: fn(&mut Ctx)) -> Answer {
    f(c);
    match c.gpr[3] as u32 {
        0 => Ok(()),
        e => Err(e.cast_signed()),
    }
}

/// The path in register argument `n`.
fn text(c: &Ctx, n: usize) -> Result<String, i32> {
    match c.arg32(n) {
        0 => Err(EINVAL),
        at => guest_path(at),
    }
}

/// The path in argument `n` and its host file, for a call that changes it.
fn target(c: &Ctx, n: usize) -> Result<(String, String), i32> {
    let guest = text(c, n)?;
    let host = own_path(&guest).ok_or(ENOENT)?;
    Ok((guest, host))
}

fn is_dir(host: &str) -> bool {
    fs::metadata(host).is_ok_and(|m| m.is_dir())
}

/// 801 (path, flags, s32* fd, mode, arg, size).
fn sys_open(c: &mut Ctx) -> Answer {
    if c.arg32(0) == 0 || c.arg32(2) == 0 {
        return Err(EINVAL);
    }
    shared(c, open)
}

/// 802 (fd, buffer, size, u64* read).
fn sys_read(c: &mut Ctx) -> Answer {
    shared(c, read)
}

/// 803 (fd, buffer, size, u64* written). A write to a descriptor that isn't open was once a
/// success of the whole size, for a title whose C library had lost its descriptors: a save written
/// so was lost with no word to the title.
fn sys_write(c: &mut Ctx) -> Answer {
    shared(c, write)
}

/// 804 (fd).
fn sys_close(c: &mut Ctx) -> Answer {
    release(fd_arg(c.gpr[3]), |s| matches!(s, Slot::File(_)))
        .map(drop)
        .ok_or(EBADF)
}

/// 805 (path, s32* fd).
fn sys_opendir(c: &mut Ctx) -> Answer {
    if c.arg32(0) == 0 || c.arg32(1) == 0 {
        return Err(EINVAL);
    }
    shared(c, opendir)
}

/// 806 (fd, `CellFsDirent`*, u64* read): one entry, or 0 bytes at the end.
fn sys_readdir(c: &mut Ctx) -> Answer {
    shared(c, readdir)
}

/// 807 (fd).
fn sys_closedir(c: &mut Ctx) -> Answer {
    release(fd_arg(c.gpr[3]), |s| matches!(s, Slot::Dir(_)))
        .map(drop)
        .ok_or(EBADF)
}

/// 808 (path, `CellFsStat`*).
fn sys_stat(c: &mut Ctx) -> Answer {
    if c.arg32(0) == 0 || c.arg32(1) == 0 {
        return Err(EINVAL);
    }
    shared(c, stat)
}

/// 809 (fd, `CellFsStat`*).
fn sys_fstat(c: &mut Ctx) -> Answer {
    shared(c, fstat)
}

/// 810 (from, to): a second name for a file. Told it had one, a title that then removed the first
/// name would have lost the file.
fn sys_link(c: &mut Ctx) -> Answer {
    let ((_, from), (_, to)) = (target(c, 0)?, target(c, 1)?);
    fs::hard_link(from, to).map_err(|e| path_error(&e))
}

/// 811 (path, mode).
fn sys_mkdir(c: &mut Ctx) -> Answer {
    let (_, host) = target(c, 0)?;
    fs::create_dir(&host).map_err(|e| {
        // Whatever has the name, a file too.
        if fs::metadata(&host).is_ok() {
            EEXIST
        } else {
            path_error(&e)
        }
    })
}

/// 812 (from, to).
fn sys_rename(c: &mut Ctx) -> Answer {
    move_path(&text(c, 0)?, &text(c, 1)?, false)
}

/// 813 (path).
fn sys_rmdir(c: &mut Ctx) -> Answer {
    let (guest, host) = target(c, 0)?;
    if path::is_mount(&guest) {
        return Err(EBUSY);
    }
    fs::remove_dir(&host).map_err(|e| match (fs::metadata(&host), path_error(&e)) {
        (Err(_), _) => ENOENT,
        (Ok(m), _) if !m.is_dir() => ENOTDIR,
        // A link to a folder.
        (Ok(_), ENOENT) => EIO,
        (Ok(_), EEXIST) => ENOTEMPTY,
        (Ok(_), code) => code,
    })
}

/// 814 (path).
fn sys_unlink(c: &mut Ctx) -> Answer {
    let (guest, host) = target(c, 0)?;
    fs::remove_file(&host).map_err(|e| {
        if is_dir(&host) {
            return EISDIR;
        }
        let code = path_error(&e);
        if code != ENOENT {
            eprintln!("[fs] unlink '{guest}': {e}");
        }
        code
    })
}

/// 815 (path, {s64 accessed, s64 modified}*), in seconds.
fn sys_utime(c: &mut Ctx) -> Answer {
    let (_, host) = target(c, 0)?;
    let at = c.arg32(1);
    if at == 0 {
        return Err(EFAULT.cast_signed());
    }
    let time = |at: u32| {
        let secs = guest_be64(at).cast_signed();
        let by = Duration::from_secs(secs.unsigned_abs());
        if secs < 0 {
            SystemTime::UNIX_EPOCH.checked_sub(by)
        } else {
            SystemTime::UNIX_EPOCH.checked_add(by)
        }
        .ok_or(EINVAL)
    };
    let times = FileTimes::new()
        .set_accessed(time(at)?)
        .set_modified(time(at.wrapping_add(8))?);
    let mut o = File::options();
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        use windows_sys::Win32::Storage::FileSystem::{
            FILE_FLAG_BACKUP_SEMANTICS, FILE_WRITE_ATTRIBUTES,
        };
        // Its attributes only, and folders too.
        o.access_mode(FILE_WRITE_ATTRIBUTES)
            .custom_flags(FILE_FLAG_BACKUP_SEMANTICS);
    }
    #[cfg(not(windows))]
    o.read(true);
    o.open(host)
        .and_then(|f| f.set_times(times))
        .map_err(|e| path_error(&e))
}

/// 817 (fd, request, argument, size): requests of each file system, none of which is here.
fn sys_fcntl(c: &mut Ctx) -> Answer {
    let fd = fd_arg(c.gpr[3]);
    if file(fd).is_none() && dir(fd).is_none() {
        return Err(EBADF);
    }
    eprintln!("[fs] fcntl fd={fd} request {:#010X}: not here", c.arg32(1));
    Err(ENOSYS)
}

/// 818 (fd, s64 offset, whence, u64* position).
fn sys_lseek(c: &mut Ctx) -> Answer {
    shared(c, lseek)
}

/// 820 (fd). It was once taken for 832, and a title that asked for its file to be saved had it cut,
/// or grown, to whatever r4 held.
fn sys_fsync(c: &mut Ctx) -> Answer {
    shared(c, fsync)
}

/// 831 (path, size).
fn sys_truncate(c: &mut Ctx) -> Answer {
    let (_, host) = target(c, 0)?;
    if is_dir(&host) {
        return Err(EISDIR);
    }
    let size = c.arg64(1);
    File::options()
        .write(true)
        .open(host)
        .and_then(|f| Stream::new(f, false).set_len(size))
        .map_err(|e| path_error(&e))
}

/// 832 (fd, size).
fn sys_ftruncate(c: &mut Ctx) -> Answer {
    shared(c, ftruncate)
}

/// 834 (path, mode). The host file keeps its own mode, as with cellFsChmod: a save made read-only
/// here could not be written again, and the player's other programs see these files too.
fn sys_chmod(c: &mut Ctx) -> Answer {
    let (_, host) = target(c, 0)?;
    fs::metadata(host).map(drop).map_err(|e| path_error(&e))
}

macro_rules! calls {
    ($($num:literal $f:ident),* $(,)?) => {
        /// Registers the calls.
        pub fn register(tbl: &mut Table) {
            $({
                unsafe extern "C" fn call(c: *mut Ctx) -> i64 {
                    // SAFETY: the dispatcher passes the calling thread's own context.
                    unsafe { c.as_mut() }.map_or(0, |c| $f(c).err().unwrap_or(0).into())
                }
                tbl.set($num, call);
            })*
        }

        /// The call with number `num`, for the tests.
        #[cfg(test)]
        pub fn call(num: u32, c: &mut Ctx) -> u32 {
            match num {
                $($num => $f(c).err().unwrap_or(0).cast_unsigned(),)*
                _ => panic!("no call {num}"),
            }
        }
    };
}

calls! {
    801 sys_open, 802 sys_read, 803 sys_write, 804 sys_close, 805 sys_opendir, 806 sys_readdir,
    807 sys_closedir, 808 sys_stat, 809 sys_fstat, 810 sys_link, 811 sys_mkdir, 812 sys_rename,
    813 sys_rmdir, 814 sys_unlink, 815 sys_utime, 817 sys_fcntl, 818 sys_lseek, 820 sys_fsync,
    831 sys_truncate, 832 sys_ftruncate, 834 sys_chmod,
}

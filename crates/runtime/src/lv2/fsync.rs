//! `sys_fs_fsync` (820): what a title wrote to a file is on the disk.
//!
//! The other file calls are still C (`runtime/syscalls/sys_fs.c`), so this one looks the file up
//! in their table. The C had 820 down as `ftruncate`, which is 832: a title that asked for its
//! file to be saved had it cut, or grown, to whatever r4 happened to hold.

use std::ffi::{c_int, c_void};
use std::fs::File;
use std::io;
use std::mem::ManuallyDrop;

use super::cell::OK;
use crate::hle::err;

const EBADF: i32 = err(0x8001_002A);
const EIO: i32 = err(0x8001_002B);

/// `sys_fs_fd_info` (`sys_fs.h`).
#[repr(C)]
struct Entry {
    active: c_int,
    stream: *mut c_void,
    path: [u8; 512],
    flags: c_int,
}

/// `SYS_FS_FD_MAX`. Descriptor 3 is the first.
const FILES: usize = 256;

/// The C's table of open files.
type Files = [Entry; FILES];

/// Saves the file behind `fd`. `write` hands everything to the system itself, so nothing waits
/// in the stream's own buffer.
///
/// # Safety
/// `files` is the table of open files, and `fd` stays open for the length of the call.
unsafe fn fsync(files: *const Files, fd: i32) -> i32 {
    let Some(i) = usize::try_from(fd)
        .ok()
        .and_then(|fd| fd.checked_sub(3))
        .filter(|&i| i < FILES)
    else {
        return EBADF;
    };
    // SAFETY: inside the table. The C fills an entry before it marks it active.
    let (active, stream) = unsafe {
        let entry = files.cast::<Entry>().add(i);
        (
            (&raw const (*entry).active).read_volatile(),
            (&raw const (*entry).stream).read_volatile(),
        )
    };
    if active == 0 || stream.is_null() {
        return EBADF;
    }
    // SAFETY: an open stream (the caller's contract).
    match unsafe { flush(stream) } {
        Ok(()) => OK,
        Err(e) => {
            eprintln!("[sys_fs] fsync fd={fd}: {e}");
            EIO
        }
    }
}

unsafe extern "C" {
    #[cfg_attr(windows, link_name = "_fileno")]
    fn fileno(stream: *mut c_void) -> c_int;
    #[cfg(windows)]
    fn _get_osfhandle(fd: c_int) -> isize;
}

/// # Safety
/// `stream` is open.
unsafe fn flush(stream: *mut c_void) -> io::Result<()> {
    // SAFETY: the caller's contract. The file is borrowed: the stream still owns it.
    let file = unsafe {
        let fd = fileno(stream);
        // No file behind the stream, or the title closed it in the meantime: `File` takes no -1.
        if fd < 0 {
            return Err(io::ErrorKind::InvalidInput.into());
        }
        #[cfg(windows)]
        let file = {
            use std::os::windows::io::FromRawHandle;
            File::from_raw_handle(_get_osfhandle(fd) as *mut c_void)
        };
        #[cfg(not(windows))]
        let file = {
            use std::os::fd::FromRawFd;
            File::from_raw_fd(fd)
        };
        ManuallyDrop::new(file)
    };
    crate::durable::flush(&file).or_else(|e| match e.kind() {
        // Windows saves only files open for writing. One open for reading has nothing to save.
        io::ErrorKind::PermissionDenied => Ok(()),
        _ => Err(e),
    })
}

#[cfg(not(test))]
pub mod ffi {
    use super::Files;
    use crate::lv2::cell::ret;
    use crate::ppu::context::PpuContext;

    unsafe extern "C" {
        static g_sys_fs_fds: Files;
    }

    /// Syscall 820: r3 = descriptor.
    ///
    /// # Safety
    /// `ctx` is the calling thread's context.
    pub unsafe extern "C" fn sys_fs_fsync(ctx: *mut PpuContext) -> i64 {
        // SAFETY: the caller's contract, and the C's own table.
        unsafe {
            ret(super::fsync(
                &raw const g_sys_fs_fds,
                (*ctx).arg32(0).cast_signed(),
            ))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(unix)]
    use std::ffi::CString;

    fn table() -> Box<Files> {
        Box::new(
            [const {
                Entry {
                    active: 0,
                    stream: std::ptr::null_mut(),
                    path: [0; 512],
                    flags: 0,
                }
            }; FILES],
        )
    }

    #[cfg(unix)]
    #[test]
    fn a_saved_file_keeps_its_size_and_place() {
        let path = std::env::temp_dir().join(format!("ph-fsync-é-{}", std::process::id()));
        let name = CString::new(path.to_str().unwrap()).unwrap();
        let mut files = table();
        // SAFETY: C strings, and buffers of the lengths given.
        unsafe {
            let f = libc::fopen(name.as_ptr(), c"w+b".as_ptr());
            assert!(!f.is_null(), "{}", io::Error::last_os_error());
            files[4].stream = f.cast();
            files[4].active = 1;
            assert_eq!(libc::fwrite(b"0123456789".as_ptr().cast(), 1, 10, f), 10);
            libc::fflush(f);
            assert_eq!(fsync(&raw const *files, 7), OK);
            assert_eq!(std::fs::read(&path).unwrap(), b"0123456789");
            assert_eq!(libc::ftell(f), 10, "the stream goes on where it was");
            assert_eq!(fsync(&raw const *files, 7), OK, "and is still open");
            files[4].active = 0;
            assert_eq!(fsync(&raw const *files, 7), EBADF, "closed");
            libc::fclose(f);
        }
        std::fs::remove_file(&path).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn a_stream_with_no_file_behind_it_fails() {
        let mut files = table();
        let mut memory = [0u8; 16];
        // SAFETY: a stream over the buffer above, which outlives it.
        unsafe {
            let f = libc::fmemopen(memory.as_mut_ptr().cast(), memory.len(), c"w".as_ptr());
            assert!(!f.is_null(), "{}", io::Error::last_os_error());
            files[0].stream = f.cast();
            files[0].active = 1;
            assert_eq!(fsync(&raw const *files, 3), EIO);
            libc::fclose(f);
        }
    }

    #[test]
    fn descriptors_that_are_not_open_are_refused() {
        let files = table();
        for fd in [i32::MIN, -1, 0, 2, 3, 258, 259, i32::MAX] {
            // SAFETY: the table above, with nothing open.
            assert_eq!(unsafe { fsync(&raw const *files, fd) }, EBADF, "{fd}");
        }
    }
}

//! The Win32 calls C not ported yet makes off Windows, with as much of each as those callers use.
//!
//! | Export | Last callers |
//! |---|---|
//! | `ps3_yield` | `cellGcmSys.c`, `ppu_sysprx.cpp`, the SPU files |
//! | `CreateEventA`, `SetEvent`, `WaitForSingleObject` | `cellGcmSys.c` |
//! | `CreateThread` | `spu_channels.c` (`SPU_PCSAMPLE`), C++ fixtures |
//! | `CloseHandle` | C++ fixtures |
//! | `SetThreadPriority` | `cellAudio.c` (Linux, Android) |
//! | `VirtualQuery`, `VirtualAlloc` | `spu/mfc/host.rs`; Aphelion on macOS |

use crate::platform::event::{Event, Reset};
use crate::platform::memory::{self, Region};
use std::ffi::{c_char, c_int, c_void};
use std::ptr::null_mut;
use std::sync::Arc;
use std::time::Duration;

/// `void ps3_yield(void)`: `Sleep(0)`, `SwitchToThread` and the C spin loops.
#[unsafe(no_mangle)]
pub extern "C" fn ps3_yield() {
    super::yield_now();
}

/// An [`Event`] a C caller holds a count of. A thread's is set once it has returned.
type Handle = *mut c_void;

const WAIT_OBJECT_0: u32 = 0;
const WAIT_TIMEOUT: u32 = 258;
const WAIT_FAILED: u32 = u32::MAX;
const INFINITE: u32 = u32::MAX;

fn handle(e: Arc<Event>) -> Handle {
    Arc::into_raw(e).cast_mut().cast()
}

/// Null and the pseudo handles (-1, -2) name no event.
fn event<'a>(h: Handle) -> Option<&'a Event> {
    // SAFETY: any other handle is from `handle`, and the caller has not closed it.
    names_event(h).then(|| unsafe { &*h.cast::<Event>() })
}

/// Not `h > 0`: Android on arm64 tags heap pointers in their top byte, so an event's can be
/// negative.
fn names_event(h: Handle) -> bool {
    !(-2..=0).contains(&(h as isize))
}

/// `HANDLE CreateEventA(void* sa, BOOL manual_reset, BOOL initial_state, LPCSTR name)`.
/// There are no named events: `name` is ignored.
#[unsafe(no_mangle)]
pub extern "C" fn CreateEventA(
    _sa: *mut c_void,
    manual_reset: c_int,
    initial_state: c_int,
    _name: *const c_char,
) -> Handle {
    let reset = if manual_reset == 0 {
        Reset::Auto
    } else {
        Reset::Never
    };
    handle(Arc::new(Event::new(reset, initial_state != 0)))
}

/// `BOOL SetEvent(HANDLE h)`
#[unsafe(no_mangle)]
pub extern "C" fn SetEvent(h: Handle) -> c_int {
    event(h).map_or(0, |e| {
        e.set();
        1
    })
}

/// `DWORD WaitForSingleObject(HANDLE h, DWORD ms)`
#[unsafe(no_mangle)]
pub extern "C" fn WaitForSingleObject(h: Handle, ms: u32) -> u32 {
    let limit = (ms != INFINITE).then(|| Duration::from_millis(ms.into()));
    match event(h).map(|e| e.wait(limit)) {
        Some(true) => WAIT_OBJECT_0,
        Some(false) => WAIT_TIMEOUT,
        None => WAIT_FAILED,
    }
}

/// `BOOL CloseHandle(HANDLE h)`
///
/// # Safety
///
/// `h` is not used again, by any thread.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn CloseHandle(h: Handle) -> c_int {
    if event(h).is_none() {
        return 0;
    }
    // SAFETY: a handle holds the count `handle` leaked, and this is its last use.
    drop(unsafe { Arc::from_raw(h.cast::<Event>()) });
    1
}

/// `HANDLE CreateThread(void* sa, SIZE_T stack, PS3_THREAD_FN fn, LPVOID arg, DWORD flags,
/// DWORD* out_tid)`. Null for a thread created suspended, which no caller asks for; `out_tid`
/// gets 0.
///
/// # Safety
///
/// `f` may run on another thread with `arg`; `out_tid` is null or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn CreateThread(
    _sa: *mut c_void,
    stack: usize,
    f: Option<unsafe extern "C-unwind" fn(*mut c_void) -> u32>,
    arg: *mut c_void,
    flags: u32,
    out_tid: *mut u32,
) -> Handle {
    const DEFAULT_STACK: usize = 8 << 20;
    // SAFETY: the caller's contract.
    if let Some(tid) = unsafe { out_tid.as_mut() } {
        *tid = 0;
    }
    let (Some(f), 0) = (f, flags) else {
        return null_mut();
    };
    let done = Arc::new(Event::new(Reset::Never, false));
    let (ends, arg) = (Arc::clone(&done), arg as usize);
    std::thread::Builder::new()
        .stack_size(if stack == 0 { DEFAULT_STACK } else { stack })
        .spawn(move || {
            // SAFETY: the caller's contract.
            unsafe { f(arg as *mut c_void) };
            ends.set();
        })
        .map_or(null_mut(), |_| handle(done))
}

/// `BOOL SetThreadPriority(HANDLE h, int priority)` for the calling thread
/// (`GetCurrentThread()`), as a nice value. Without the right to go below 0 the thread stays
/// as it is.
#[cfg(any(target_os = "linux", target_os = "android"))]
#[unsafe(no_mangle)]
pub extern "C" fn SetThreadPriority(h: Handle, priority: c_int) -> c_int {
    const CURRENT_THREAD: isize = -2;
    if h as isize != CURRENT_THREAD {
        return 0;
    }
    let nice = match priority {
        15.. => -20,
        2..=14 => -10,
        1 => -5,
        0 => 0,
        -1 => 5,
        -2 => 10,
        _ => 19,
    };
    // SAFETY: 0 is the calling thread: Linux keeps a nice value per thread.
    unsafe { libc::setpriority(libc::PRIO_PROCESS, 0, nice) };
    1
}

const MEM_COMMIT: u32 = 0x1000;
const MEM_RESERVE: u32 = 0x2000;
const MEM_FREE: u32 = 0x1_0000;
const MEM_PRIVATE: u32 = 0x2_0000;
const PAGE_NOACCESS: u32 = 0x01;
const PAGE_READONLY: u32 = 0x02;
const PAGE_READWRITE: u32 = 0x04;
const PAGE_EXECUTE: u32 = 0x10;
const PAGE_EXECUTE_READ: u32 = 0x20;
const PAGE_EXECUTE_READWRITE: u32 = 0x40;

/// `MEMORY_BASIC_INFORMATION`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct Mbi {
    pub base: *mut c_void,
    pub alloc_base: *mut c_void,
    pub alloc_protect: u32,
    pub region_size: usize,
    pub state: u32,
    pub protect: u32,
    pub kind: u32,
}

/// `SIZE_T VirtualQuery(LPCVOID address, PMEMORY_BASIC_INFORMATION mbi, SIZE_T length)`.
/// Pages without access read as reserved. The allocation is given as the region: no caller
/// looks at it.
///
/// # Safety
///
/// `mbi` is null or has `length` writable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn VirtualQuery(p: *const c_void, mbi: *mut Mbi, length: usize) -> usize {
    if mbi.is_null() || length < size_of::<Mbi>() {
        return 0;
    }
    let page = p as usize & !0xFFF;
    let (start, size, state, protect, kind) = match memory::query(page) {
        Region::Mapped(r, a) => {
            let protect = match (a.read, a.write, a.exec) {
                (_, true, true) => PAGE_EXECUTE_READWRITE,
                (true, false, true) => PAGE_EXECUTE_READ,
                (false, false, true) => PAGE_EXECUTE,
                (_, true, false) => PAGE_READWRITE,
                (true, false, false) => PAGE_READONLY,
                (false, false, false) => PAGE_NOACCESS,
            };
            let state = if a.any() { MEM_COMMIT } else { MEM_RESERVE };
            (r.start, r.len(), state, protect, MEM_PRIVATE)
        }
        Region::Free { until } => {
            let size = until.map_or(0x1000, |u| u - page);
            (page, size, MEM_FREE, PAGE_NOACCESS, 0)
        }
    };
    let start = start as *mut c_void;
    let answer = Mbi {
        base: start,
        alloc_base: start,
        alloc_protect: protect,
        region_size: size,
        state,
        protect,
        kind,
    };
    // SAFETY: the caller's contract, checked for size above.
    unsafe { mbi.write(answer) };
    size_of::<Mbi>()
}

/// `LPVOID VirtualAlloc(LPVOID address, SIZE_T size, DWORD type, DWORD protect)`: commits
/// reserved pages read-write, the one form in use.
///
/// # Safety
///
/// As [`memory::commit`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn VirtualAlloc(
    p: *mut c_void,
    size: usize,
    kind: u32,
    protect: u32,
) -> *mut c_void {
    // SAFETY: the caller's contract.
    if !p.is_null()
        && (kind, protect) == (MEM_COMMIT, PAGE_READWRITE)
        && unsafe { memory::commit(p as usize, size) }
    {
        p
    } else {
        null_mut()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_tagged_pointer_names_an_event() {
        for h in [0isize, -1, -2] {
            assert!(!names_event(h as Handle), "{h}");
        }
        for h in [0x7000_1234_5678_u64, 0xB400_0070_1234_5678] {
            assert!(names_event(h as usize as Handle), "{h:#x}");
        }
    }
}

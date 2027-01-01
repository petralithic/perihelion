//! What the replay needs of the system: a file's bytes, 4 GiB of guest space, CPU time and the
//! environment.

pub use imp::{guest_space, map_file, process_ns, set_var, thread_ns};

#[cfg(unix)]
mod imp {
    use std::ffi::{c_int, c_void};
    use std::io;
    use std::os::fd::AsRawFd;
    use std::path::Path;
    use std::ptr::null_mut;

    #[repr(C)]
    struct Timespec {
        sec: i64,
        nsec: i64,
    }

    unsafe extern "C" {
        fn mmap(
            a: *mut c_void,
            n: usize,
            prot: c_int,
            flags: c_int,
            fd: c_int,
            off: i64,
        ) -> *mut c_void;
        fn clock_gettime(clock: c_int, ts: *mut Timespec) -> c_int;
    }

    const PROT_READ: c_int = 1;
    const PROT_WRITE: c_int = 2;
    const MAP_PRIVATE: c_int = 2;
    const APPLE: bool = cfg!(target_os = "macos");
    const MAP_ANON: c_int = if APPLE { 0x1000 } else { 0x20 };
    const MAP_NORESERVE: c_int = if APPLE { 0x40 } else { 0x4000 };
    const CLOCK_THREAD: c_int = if APPLE { 16 } else { 3 };
    const CLOCK_PROCESS: c_int = if APPLE { 12 } else { 2 };

    fn mapped(a: *mut c_void) -> io::Result<*mut u8> {
        if a as isize == -1 {
            Err(io::Error::last_os_error())
        } else {
            Ok(a.cast())
        }
    }

    /// The file's bytes, mapped for the life of the process.
    pub fn map_file(p: &Path) -> io::Result<&'static [u8]> {
        let f = super::open(p)?;
        let n = f.metadata()?.len() as usize;
        if n == 0 {
            return Ok(&[]);
        }
        // SAFETY: a read-only private mapping of a file this process keeps for its whole life.
        let a = unsafe { mmap(null_mut(), n, PROT_READ, MAP_PRIVATE, f.as_raw_fd(), 0) };
        // SAFETY: `n` mapped bytes, never unmapped.
        Ok(unsafe { std::slice::from_raw_parts(mapped(a)?, n) })
    }

    /// 4 GiB of zeros that take memory only where they are written.
    pub fn guest_space() -> io::Result<*mut u8> {
        let flags = MAP_PRIVATE | MAP_ANON | MAP_NORESERVE;
        // SAFETY: a new anonymous mapping.
        mapped(unsafe { mmap(null_mut(), 1 << 32, PROT_READ | PROT_WRITE, flags, -1, 0) })
    }

    fn cpu_ns(clock: c_int) -> u64 {
        let mut t = Timespec { sec: 0, nsec: 0 };
        // SAFETY: a valid timespec.
        unsafe { clock_gettime(clock, &raw mut t) };
        t.sec as u64 * 1_000_000_000 + t.nsec as u64
    }

    /// The CPU time this thread has used.
    pub fn thread_ns() -> u64 {
        cpu_ns(CLOCK_THREAD)
    }

    /// The CPU time all threads have used.
    pub fn process_ns() -> u64 {
        cpu_ns(CLOCK_PROCESS)
    }

    /// # Safety
    /// No other thread runs.
    pub unsafe fn set_var(k: &str, v: &str) {
        // SAFETY: the caller's contract.
        unsafe { std::env::set_var(k, v) };
    }
}

#[cfg(windows)]
mod imp {
    use std::ffi::{CString, c_char, c_int, c_void};
    use std::io;
    use std::os::windows::io::AsRawHandle;
    use std::path::Path;
    use std::ptr::{null, null_mut};
    use std::sync::OnceLock;
    use std::time::{Duration, Instant};

    unsafe extern "system" {
        fn CreateFileMappingW(
            file: *mut c_void,
            security: *const c_void,
            protect: u32,
            high: u32,
            low: u32,
            name: *const u16,
        ) -> *mut c_void;
        fn MapViewOfFile(
            mapping: *mut c_void,
            access: u32,
            high: u32,
            low: u32,
            n: usize,
        ) -> *mut c_void;
        fn VirtualAlloc(at: *mut c_void, n: usize, kind: u32, protect: u32) -> *mut c_void;
        fn GetCurrentThread() -> *mut c_void;
        fn GetCurrentProcess() -> *mut c_void;
        fn QueryThreadCycleTime(thread: *mut c_void, cycles: *mut u64) -> i32;
        fn QueryProcessCycleTime(process: *mut c_void, cycles: *mut u64) -> i32;
    }

    unsafe extern "C" {
        fn _putenv_s(name: *const c_char, value: *const c_char) -> c_int;
    }

    const PAGE_READONLY: u32 = 2;
    const PAGE_READWRITE: u32 = 4;
    const FILE_MAP_READ: u32 = 4;
    const MEM_COMMIT: u32 = 0x1000;
    const MEM_RESERVE: u32 = 0x2000;
    const MEM_WRITE_WATCH: u32 = 0x20_0000;

    fn mapped(a: *mut c_void) -> io::Result<*mut u8> {
        if a.is_null() {
            Err(io::Error::last_os_error())
        } else {
            Ok(a.cast())
        }
    }

    /// The file's bytes, mapped for the life of the process.
    pub fn map_file(p: &Path) -> io::Result<&'static [u8]> {
        let f = super::open(p)?;
        let n = f.metadata()?.len() as usize;
        if n == 0 {
            return Ok(&[]);
        }
        // SAFETY: a read-only mapping of an open file. Its view keeps it when the file closes.
        let a = unsafe {
            let m = CreateFileMappingW(f.as_raw_handle(), null(), PAGE_READONLY, 0, 0, null());
            MapViewOfFile(mapped(m)?.cast(), FILE_MAP_READ, 0, 0, 0)
        };
        // SAFETY: `n` mapped bytes, never unmapped.
        Ok(unsafe { std::slice::from_raw_parts(mapped(a)?, n) })
    }

    /// 4 GiB of zeros that take memory only where they are touched, with the write watch the
    /// game's have. All of it is committed, which the system has to have room for: the walker may
    /// read where the capture has nothing.
    pub fn guest_space() -> io::Result<*mut u8> {
        let kind = MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH;
        // SAFETY: a new reservation.
        mapped(unsafe { VirtualAlloc(null_mut(), 1 << 32, kind, PAGE_READWRITE) })
    }

    fn thread_cycles() -> u64 {
        let mut n = 0;
        // SAFETY: this thread's own handle.
        unsafe { QueryThreadCycleTime(GetCurrentThread(), &raw mut n) };
        n
    }

    /// Cycles to nanoseconds. The times the system keeps in seconds go in steps of 15.6 ms, so
    /// the rate is measured: the most cycles a busy thread is given in a while, as others may
    /// take the core for part of it.
    fn ns(cycles: u64) -> u64 {
        static A_NS: OnceLock<f64> = OnceLock::new();
        let rate = *A_NS.get_or_init(|| {
            let busy = || {
                let (t, c) = (Instant::now(), thread_cycles());
                while t.elapsed() < Duration::from_millis(5) {
                    std::hint::spin_loop();
                }
                (thread_cycles() - c) as f64 / t.elapsed().as_nanos() as f64
            };
            (0..10).map(|_| busy()).fold(f64::MIN_POSITIVE, f64::max)
        });
        (cycles as f64 / rate) as u64
    }

    /// The CPU time this thread has used.
    pub fn thread_ns() -> u64 {
        ns(thread_cycles())
    }

    /// The CPU time all threads have used.
    pub fn process_ns() -> u64 {
        let mut n = 0;
        // SAFETY: this process's own handle.
        unsafe { QueryProcessCycleTime(GetCurrentProcess(), &raw mut n) };
        ns(n)
    }

    /// For the C library too, which reads the environment once, at the start.
    ///
    /// # Safety
    /// No other thread runs.
    pub unsafe fn set_var(k: &str, v: &str) {
        // SAFETY: the caller's contract.
        unsafe { std::env::set_var(k, v) };
        if let (Ok(k), Ok(v)) = (CString::new(k), CString::new(v)) {
            // SAFETY: two C strings.
            unsafe { _putenv_s(k.as_ptr(), v.as_ptr()) };
        }
    }
}

fn open(p: &std::path::Path) -> std::io::Result<std::fs::File> {
    let named = |e: std::io::Error| std::io::Error::new(e.kind(), format!("{}: {e}", p.display()));
    std::fs::File::open(p).map_err(named)
}

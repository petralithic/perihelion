//! An in-process sampling profile of chosen host threads (ported from ps3recomp's header-only
//! `include/ps3emu/ps3_tprof.h`), for hosts where an external sampler cannot attach.
//!
//! `PS3_TPROF=<path>` samples every thread that called [`ps3_tprof_thread`] once per
//! `PS3_TPROF_INTERVAL_US` (default 1000) for `PS3_TPROF_SECONDS` (default 10), starting when
//! `PS3_TPROF_TRIGGER=<file>` exists (at once when unset), up to `PS3_TPROF_CAP` samples
//! (default 400,000). PPU threads are sampled only with `PS3_TPROF_PPU=1`.
//!
//! A sampler thread does what a debugger would: suspend the thread, read its registers, walk
//! its frame-pointer chain inside its own stack, resume it. Nothing runs on the sampled thread,
//! so no wait it is in gets interrupted, and the sampler neither allocates nor locks while a
//! thread is stopped. `<path>` gets one sample per line, `<kind> <who> <t us> <pc> <lr>
//! <return addresses...>`: main-image addresses image-relative in hex, others as `@symbol`.
//! Times are on the `PS3_FTRACE` clock, relative to its base when it is recording.
//!
//! macOS on arm64 only; elsewhere both entry points do nothing. Unlike the header, the samples
//! live in the sampler thread's own buffer, and the slot table is the only shared state.

use std::ffi::c_char;

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod imp {
    use std::ffi::{CStr, c_char, c_int, c_void};
    use std::fmt::Write as _;
    use std::sync::OnceLock;
    use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU32, AtomicUsize, Ordering};
    use std::time::Duration;

    const THREADS: usize = 64;
    const DEPTH: usize = 40;

    /// A slot's state: free or not yet sampled, ready to sample, being sampled now.
    const FREE: i32 = 0;
    const READY: i32 = 1;
    const SAMPLING: i32 = 2;

    struct Slot {
        port: AtomicU32,
        lo: AtomicUsize,
        hi: AtomicUsize,
        who: AtomicU32,
        kind: AtomicU32,
        state: AtomicI32,
    }

    struct Shared {
        claimed: AtomicUsize,
        slots: [Slot; THREADS],
        done: AtomicBool,
    }

    struct Sample {
        t: u64,
        who: u32,
        kind: u8,
        depth: u8,
        pc: [usize; DEPTH],
    }

    /// `arm_thread_state64_t`.
    #[repr(C)]
    struct ArmState {
        x: [u64; 29],
        fp: u64,
        lr: u64,
        sp: u64,
        pc: u64,
        cpsr: u32,
        flags: u32,
    }
    const ARM_THREAD_STATE64: c_int = 6;
    const ARM_THREAD_STATE64_COUNT: u32 = (size_of::<ArmState>() / 4) as u32;

    unsafe extern "C" {
        fn thread_suspend(port: u32) -> c_int;
        fn thread_resume(port: u32) -> c_int;
        fn thread_get_state(port: u32, flavor: c_int, state: *mut u32, count: *mut u32) -> c_int;
        fn _dyld_get_image_header(index: u32) -> *const MachHeader64;
        fn _dyld_get_image_vmaddr_slide(index: u32) -> isize;
        fn _dyld_get_image_name(index: u32) -> *const c_char;
    }

    /// `mach_header_64`.
    #[repr(C)]
    struct MachHeader64 {
        magic: u32,
        cputype: i32,
        cpusubtype: i32,
        filetype: u32,
        ncmds: u32,
        sizeofcmds: u32,
        flags: u32,
        reserved: u32,
    }

    /// `load_command`.
    #[repr(C)]
    struct LoadCommand {
        cmd: u32,
        cmdsize: u32,
    }

    /// `segment_command_64`, up to `vmsize`.
    #[repr(C)]
    struct Segment64 {
        cmd: u32,
        cmdsize: u32,
        segname: [u8; 16],
        vmaddr: u64,
        vmsize: u64,
    }
    const LC_SEGMENT_64: u32 = 0x19;

    fn var(name: &str) -> Option<String> {
        std::env::var(name).ok().filter(|v| !v.is_empty())
    }

    /// `ps3_ft_now`: CLOCK_MONOTONIC in nanoseconds.
    fn now() -> u64 {
        let mut ts = libc::timespec {
            tv_sec: 0,
            tv_nsec: 0,
        };
        // SAFETY: a valid out-pointer.
        unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, &raw mut ts) };
        ts.tv_sec as u64 * 1_000_000_000 + ts.tv_nsec as u64
    }

    /// The `PS3_FTRACE` base (`g_ps3_ft.base`, a weak C global from `ps3_ftrace.h`), looked up
    /// by name so a binary without the C runtime still links; 0 when it isn't there.
    fn ftrace_base() -> u64 {
        // SAFETY: a symbol lookup in the running image.
        let p = unsafe { libc::dlsym(libc::RTLD_DEFAULT, c"g_ps3_ft".as_ptr()) };
        if p.is_null() {
            return 0;
        }
        // SAFETY: `ps3_ft_state` begins with two ints and three u32s, then `base` at 24.
        unsafe { std::ptr::read_volatile(p.cast::<u8>().add(24).cast::<u64>()) }
    }

    fn shared() -> Option<&'static Shared> {
        static ON: OnceLock<Option<&'static Shared>> = OnceLock::new();
        *ON.get_or_init(|| {
            let out = var("PS3_TPROF")?;
            let cap = var("PS3_TPROF_CAP")
                .and_then(|c| c.parse::<usize>().ok())
                .filter(|&c| c > 0)
                .unwrap_or(400_000);
            let s: &'static Shared = Box::leak(Box::new(Shared {
                claimed: AtomicUsize::new(0),
                slots: std::array::from_fn(|_| Slot {
                    port: AtomicU32::new(0),
                    lo: AtomicUsize::new(0),
                    hi: AtomicUsize::new(0),
                    who: AtomicU32::new(0),
                    kind: AtomicU32::new(0),
                    state: AtomicI32::new(FREE),
                }),
                done: AtomicBool::new(false),
            }));
            match std::thread::Builder::new()
                .name("tprof".into())
                .spawn(move || sampler(s, &out, cap))
            {
                Ok(_) => Some(s),
                Err(_) => {
                    eprintln!("[tprof] could not start; profile disabled");
                    None
                }
            }
        })
    }

    fn take(slot: &Slot) -> Option<Sample> {
        let port = slot.port.load(Ordering::Relaxed);
        let mut r = Sample {
            t: 0,
            who: slot.who.load(Ordering::Relaxed),
            kind: slot.kind.load(Ordering::Relaxed) as u8,
            depth: 0,
            pc: [0; DEPTH],
        };
        // SAFETY: the slot is claimed (SAMPLING), so its thread can't end before the resume.
        if unsafe { thread_suspend(port) } != 0 {
            return None;
        }
        let mut st = std::mem::MaybeUninit::<ArmState>::zeroed();
        let mut count = ARM_THREAD_STATE64_COUNT;
        let mut d = 0;
        // SAFETY: a writable state of the flavour's size.
        if unsafe {
            thread_get_state(
                port,
                ARM_THREAD_STATE64,
                st.as_mut_ptr().cast(),
                &raw mut count,
            )
        } == 0
        {
            // SAFETY: zeroed, then filled by the kernel.
            let st = unsafe { st.assume_init() };
            let strip = |a: u64| (a & 0x0000_FFFF_FFFF_FFFF) as usize;
            r.pc[0] = strip(st.pc);
            r.pc[1] = strip(st.lr);
            d = 2;
            let (lo, hi) = (
                slot.lo.load(Ordering::Relaxed),
                slot.hi.load(Ordering::Relaxed),
            );
            let mut fp = st.fp as usize;
            while d < DEPTH && fp >= lo && fp + 16 <= hi && fp & 7 == 0 {
                // SAFETY: inside the stopped thread's own stack, bounds checked above.
                let (next, ret) = unsafe {
                    let f = fp as *const usize;
                    (f.read(), f.add(1).read() & 0x0000_FFFF_FFFF_FFFF)
                };
                if ret == 0 {
                    break;
                }
                r.pc[d] = ret;
                d += 1;
                if next <= fp {
                    break;
                }
                fp = next;
            }
        }
        // SAFETY: suspended above.
        unsafe { thread_resume(port) };
        r.depth = d as u8;
        r.t = now();
        (d != 0).then_some(r)
    }

    fn sampler(s: &'static Shared, out: &str, cap: usize) {
        let secs = var("PS3_TPROF_SECONDS")
            .and_then(|v| v.parse::<f64>().ok())
            .filter(|&v| v > 0.0)
            .unwrap_or(10.0);
        let iv_us = var("PS3_TPROF_INTERVAL_US")
            .and_then(|v| v.parse::<u64>().ok())
            .filter(|&v| v > 0)
            .unwrap_or(1000);
        if let Some(trig) = var("PS3_TPROF_TRIGGER") {
            while !std::path::Path::new(&trig).exists() {
                std::thread::sleep(Duration::from_millis(100));
            }
        }
        let end = now() + (secs * 1e9) as u64;
        eprintln!(
            "[tprof] sampling {} threads every {iv_us} us for {secs:.1} s",
            s.claimed.load(Ordering::Acquire)
        );
        let mut buf: Vec<Sample> = Vec::with_capacity(cap.min(1 << 20));
        'run: while now() < end {
            let nt = s.claimed.load(Ordering::Acquire).min(THREADS);
            for slot in &s.slots[..nt] {
                if buf.len() >= cap {
                    break 'run;
                }
                // Claim the slot so ps3_tprof_thread_exit waits for this sample.
                if slot
                    .state
                    .compare_exchange(READY, SAMPLING, Ordering::AcqRel, Ordering::Acquire)
                    .is_err()
                {
                    continue;
                }
                if let Some(r) = take(slot) {
                    buf.push(r);
                }
                slot.state.store(READY, Ordering::Release);
            }
            std::thread::sleep(Duration::from_micros(iv_us));
        }
        write(out, &buf);
        s.done.store(true, Ordering::Release);
    }

    /// The main image's text range, from its load commands.
    fn main_text() -> (usize, usize) {
        // SAFETY: dyld's own header of image 0, mapped for the process's life.
        unsafe {
            let mh = _dyld_get_image_header(0);
            if mh.is_null() {
                return (0, 0);
            }
            let mut lc = mh.add(1).cast::<LoadCommand>();
            for _ in 0..(*mh).ncmds {
                if (*lc).cmd == LC_SEGMENT_64 {
                    let seg = lc.cast::<Segment64>();
                    if (*seg).segname.starts_with(b"__TEXT\0") {
                        return (mh as usize, mh as usize + (*seg).vmsize as usize);
                    }
                }
                lc = lc.cast::<u8>().add((*lc).cmdsize as usize).cast();
            }
            (mh as usize, mh as usize)
        }
    }

    fn symbol(pc: usize) -> Option<String> {
        let mut info = std::mem::MaybeUninit::<libc::Dl_info>::zeroed();
        // SAFETY: a lookup of an address; `info` is writable.
        if unsafe { libc::dladdr(pc as *const c_void, info.as_mut_ptr()) } == 0 {
            return None;
        }
        // SAFETY: filled by dladdr.
        let info = unsafe { info.assume_init() };
        // SAFETY: dladdr's name is a NUL-terminated string in a loaded image.
        (!info.dli_sname.is_null()).then(|| {
            unsafe { CStr::from_ptr(info.dli_sname) }
                .to_string_lossy()
                .into_owned()
        })
    }

    fn write(out: &str, buf: &[Sample]) {
        // SAFETY: plain dyld queries about image 0.
        let (slide, name) = unsafe {
            let n = _dyld_get_image_name(0);
            (
                _dyld_get_image_vmaddr_slide(0).cast_unsigned(),
                if n.is_null() {
                    String::new()
                } else {
                    CStr::from_ptr(n).to_string_lossy().into_owned()
                },
            )
        };
        let (self_lo, self_hi) = main_text();
        let base = ftrace_base();
        let mut names: std::collections::HashMap<usize, Option<String>> =
            std::collections::HashMap::new();
        let mut s = format!(
            "# tprof samples {} slide 0x{slide:x} ftrace_base {} image {name}\n",
            buf.len(),
            i32::from(base != 0)
        );
        for r in buf.iter().filter(|r| r.depth != 0) {
            let _ = write!(
                s,
                "{} {} {:.3}",
                r.kind as char,
                r.who,
                r.t.wrapping_sub(base) as f64 / 1e3
            );
            for &pc in &r.pc[..usize::from(r.depth)] {
                let sym = if (self_lo..self_hi).contains(&pc) {
                    None
                } else {
                    names.entry(pc).or_insert_with(|| symbol(pc)).clone()
                };
                match sym {
                    Some(n) => {
                        let _ = write!(s, " @{n}");
                    }
                    None => {
                        let _ = write!(s, " {:x}", pc.wrapping_sub(slide));
                    }
                }
            }
            s.push('\n');
        }
        match std::fs::write(out, s) {
            Ok(()) => eprintln!("[tprof] {} samples -> {out}", buf.len()),
            Err(_) => eprintln!("[tprof] cannot write {out}"),
        }
    }

    pub fn thread(kind: c_char, who: u32) {
        let Some(s) = shared() else { return };
        if s.done.load(Ordering::Acquire) {
            return;
        }
        if kind as u8 == b'P' && var("PS3_TPROF_PPU").as_deref() != Some("1") {
            return;
        }
        let k = s.claimed.fetch_add(1, Ordering::AcqRel);
        let Some(slot) = s.slots.get(k) else { return };
        // SAFETY: queries about the calling thread.
        let (port, hi, size) = unsafe {
            let me = libc::pthread_self();
            (
                libc::pthread_mach_thread_np(me),
                libc::pthread_get_stackaddr_np(me) as usize,
                libc::pthread_get_stacksize_np(me),
            )
        };
        slot.port.store(port, Ordering::Relaxed);
        slot.hi.store(hi, Ordering::Relaxed);
        slot.lo.store(hi - size, Ordering::Relaxed);
        slot.who.store(who, Ordering::Relaxed);
        slot.kind.store(u32::from(kind as u8), Ordering::Relaxed);
        slot.state.store(READY, Ordering::Release);
    }

    pub fn finished() -> bool {
        shared().is_some_and(|s| s.done.load(Ordering::Acquire))
    }

    pub fn thread_exit() {
        let Some(s) = shared() else { return };
        // SAFETY: a query about the calling thread.
        let me = unsafe { libc::pthread_mach_thread_np(libc::pthread_self()) };
        let nt = s.claimed.load(Ordering::Acquire).min(THREADS);
        for slot in s.slots[..nt]
            .iter()
            .filter(|t| t.port.load(Ordering::Relaxed) == me)
        {
            // Wait out a sample in progress, then leave the sampled set.
            while let Err(SAMPLING) =
                slot.state
                    .compare_exchange(READY, FREE, Ordering::AcqRel, Ordering::Acquire)
            {
                std::thread::yield_now();
            }
        }
    }
}

/// `ps3_tprof_thread`: adds the calling thread to the sampled set, kind `'S'` (SPU) or `'P'`
/// (PPU), `who` its id. A registered thread calls [`ps3_tprof_thread_exit`] before it ends.
#[unsafe(no_mangle)]
pub extern "C" fn ps3_tprof_thread(kind: c_char, who: u32) {
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    imp::thread(kind, who);
    #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
    let _ = (kind, who);
}

/// `ps3_tprof_thread_exit`: removes the calling thread, waiting out a sample in progress so it
/// is never suspended or its stack read after it has gone.
#[unsafe(no_mangle)]
pub extern "C" fn ps3_tprof_thread_exit() {
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    imp::thread_exit();
}

#[cfg(all(test, target_os = "macos", target_arch = "aarch64"))]
mod tests {
    /// Off without PS3_TPROF: registering and leaving do nothing and don't block.
    #[test]
    fn off_is_a_no_op() {
        if std::env::var_os("PS3_TPROF").is_some() {
            return;
        }
        super::ps3_tprof_thread(b'S' as std::ffi::c_char, 1);
        super::ps3_tprof_thread_exit();
    }
}

/// Whether a profile was armed and its sampler has written it (for tests and tools).
pub fn finished() -> bool {
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    return imp::finished();
    #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
    false
}

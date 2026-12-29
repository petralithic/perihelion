//! What the page-protection watches share: changing the protection of guest pages in both of
//! their mappings, and the fault handler that tells a watch about the first store into a page.
//!
//! Everything the handler reaches is atomics, `mprotect`, `sigaction` and `sched_yield`: no
//! allocation, no lock, nothing that panics.

use super::SPACE;
use std::ffi::{c_int, c_void};
use std::sync::OnceLock;
use std::sync::atomic::Ordering::{Acquire, Relaxed, Release};
use std::sync::atomic::{AtomicU8, AtomicU64};

/// The PPU fastmem view and its ordinary-memory window; address 0 without one.
pub struct View {
    at: AtomicU64,
    lo: AtomicU64,
    span: AtomicU64,
}

/// The game's (`rsx_ww_set_view`).
pub static VIEW: View = View::none();

impl View {
    pub const fn none() -> Self {
        Self {
            at: AtomicU64::new(0),
            lo: AtomicU64::new(0),
            span: AtomicU64::new(0),
        }
    }

    /// The view at `at`, whose window `[lo, lo + span)` maps the arena's pages again.
    pub fn set(&self, at: *mut u8, lo: u32, span: u64) {
        self.span.store(0, Release);
        self.at.store(at as u64, Release);
        self.lo.store(u64::from(lo), Release);
        self.span.store(span, Release);
    }

    /// Its address and window; the window is empty without one.
    fn get(&self) -> (u64, u64, u64) {
        let span = self.span.load(Acquire);
        (self.at.load(Acquire), self.lo.load(Acquire), span)
    }

    /// Whether the arena is mapped a second time.
    #[cfg(any(target_os = "android", test))]
    pub fn is_some(&self) -> bool {
        self.span.load(Acquire) != 0
    }
}

/// The guest arena at `base`, in host pages.
pub struct Arena {
    pub base: usize,
    pub shift: u32,
    pub view: &'static View,
}

impl Arena {
    pub fn new(base: *mut u8, view: &'static View) -> Self {
        Self {
            base: base as usize,
            shift: crate::vm::host_page_size().trailing_zeros(),
            view,
        }
    }

    /// Makes the `len` bytes of guest memory at `off` (whole pages) read-only or writable, in
    /// the arena and, inside its window, the view. False when the host refused either.
    pub fn protect(&self, off: u64, len: u64, write: bool) -> bool {
        let prot = libc::PROT_READ | if write { libc::PROT_WRITE } else { 0 };
        // SAFETY: whole pages of the guest arena, which stays mapped for the process's life, or
        // the same pages in the view's ordinary-memory window.
        let mp =
            |at: u64, len: u64| unsafe { libc::mprotect(at as *mut c_void, len as usize, prot) };
        let (v, lo, span) = self.view.get();
        let (a, b) = (off.max(lo), (off + len).min(lo + span));
        // The view first, where most stores are.
        let view_ok = a >= b || mp(v + a, b - a) == 0;
        view_ok & (mp(self.base as u64 + off, len) == 0)
    }

    /// The guest address a host address in the arena or the view's window stands for.
    pub fn guest(&self, addr: usize) -> Option<u64> {
        let (addr, base) = (addr as u64, self.base as u64);
        let (v, lo, span) = self.view.get();
        if addr.wrapping_sub(base) < SPACE {
            Some(addr - base)
        } else if addr.wrapping_sub(v + lo) < span {
            Some(addr - v)
        } else {
            None
        }
    }
}

/// How many faults in a row a page the watch thinks is writable may take. A few are ordinary:
/// threads that faulted together, all but the first of which find it already open. A page that
/// goes on faulting was protected by something else, and that fault is a crash to report, not
/// one to retry for good.
pub struct Retries(AtomicU8);

impl Retries {
    /// Whether to run the access again.
    pub fn again(&self) -> bool {
        self.0
            .try_update(Relaxed, Relaxed, |n| n.checked_add(1))
            .is_ok()
    }

    /// The page was just opened.
    pub fn reset(&self) {
        self.0.store(0, Relaxed);
    }
}

/// A watch's side of a fault at a host address: true when the access can run again.
pub type Hook = fn(usize) -> bool;

/// Tests run two watches in one process.
const HOOKS: usize = if cfg!(test) { 2 } else { 1 };
static HOOK: [OnceLock<Hook>; HOOKS] = [const { OnceLock::new() }; HOOKS];
/// What handled SIGSEGV and SIGBUS before.
static PREV: OnceLock<[libc::sigaction; 2]> = OnceLock::new();

/// Whether the fault can be a protected page at all: Linux says so in the signal's code.
fn may_be_protection(sig: c_int, si: &libc::siginfo_t) -> bool {
    /// "Invalid permissions for mapped object".
    const SEGV_ACCERR: c_int = 2;
    !cfg!(any(target_os = "linux", target_os = "android"))
        || sig != libc::SIGSEGV
        || si.si_code == SEGV_ACCERR
}

extern "C" fn on_fault(sig: c_int, si: *mut libc::siginfo_t, uc: *mut c_void) {
    // SAFETY: the kernel's siginfo for this fault, or null.
    if let Some(info) = unsafe { si.as_ref() }
        && may_be_protection(sig, info)
    {
        // SAFETY: SIGSEGV and SIGBUS carry an address.
        let addr = unsafe { info.si_addr() } as usize;
        if HOOK.iter().filter_map(OnceLock::get).any(|f| f(addr)) {
            return;
        }
    }
    // Not ours: whatever handled these before (the fastmem range faults, a crash report).
    if let Some(prev) = PREV.get() {
        let a = &prev[usize::from(sig == libc::SIGBUS)];
        let real = ![0, libc::SIG_DFL, libc::SIG_IGN].contains(&a.sa_sigaction);
        if real && a.sa_flags & libc::SA_SIGINFO != 0 {
            // SAFETY: the previous handler, in the form its flags say.
            let f: extern "C" fn(c_int, *mut libc::siginfo_t, *mut c_void) =
                unsafe { std::mem::transmute(a.sa_sigaction) };
            f(sig, si, uc);
            return;
        }
        if real {
            // SAFETY: as above, the plain form.
            let f: extern "C" fn(c_int) = unsafe { std::mem::transmute(a.sa_sigaction) };
            f(sig);
            return;
        }
    }
    // SAFETY: back to the default action; the access runs again and the process dies as before.
    unsafe { libc::signal(sig, libc::SIG_DFL) };
}

/// Sends faults to `hook` first. False when the host refused the handler (or there is one).
pub fn install(hook: Hook) -> bool {
    if !HOOK.iter().any(|h| h.set(hook).is_ok()) {
        return false;
    }
    static INSTALLED: OnceLock<bool> = OnceLock::new();
    const SIGNALS: [c_int; 2] = [libc::SIGSEGV, libc::SIGBUS];
    *INSTALLED.get_or_init(|| {
        // SAFETY: plain sigaction calls. The previous actions are kept before the new handler
        // can run: range faults of the fastmem view go on arriving on other threads.
        unsafe {
            let prev = SIGNALS.map(|sig| {
                let mut prev: libc::sigaction = std::mem::zeroed();
                libc::sigaction(sig, std::ptr::null(), &raw mut prev);
                prev
            });
            let _ = PREV.set(prev);
            let mut sa: libc::sigaction = std::mem::zeroed();
            sa.sa_sigaction = on_fault as *const () as usize;
            sa.sa_flags = libc::SA_SIGINFO | libc::SA_ONSTACK | libc::SA_RESTART;
            libc::sigemptyset(&raw mut sa.sa_mask);
            SIGNALS
                .iter()
                .all(|&sig| libc::sigaction(sig, &raw const sa, std::ptr::null_mut()) == 0)
        }
    })
}

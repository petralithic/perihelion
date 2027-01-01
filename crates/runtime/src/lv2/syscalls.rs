//! lv2's system call table: which handler answers which number, and the few calls that belong to
//! no other module.
//!
//! The port calls `lv2_init_syscalls` at start, and lifted code `lv2_syscall` for each `sc`. A
//! number without a handler is logged and answered 0.

use std::cell::UnsafeCell;
use std::collections::HashSet;
use std::sync::{Mutex, OnceLock, PoisonError};
use std::time::Duration;

use super::cell::{OK, Table, env_on, first, ret};
use super::tty::write as tty_write;
use crate::hle::guest;
use crate::ppu::context::PpuContext;

/// The table, public so that a port can register calls of its own (`LV2_REGISTER_SYSCALL`).
#[repr(transparent)]
pub struct Shared(UnsafeCell<Table>);

// SAFETY: written while the port starts, on its one thread, and only read once guest code runs.
unsafe impl Sync for Shared {}

/// `lv2_syscall_table g_lv2_syscalls`.
#[unsafe(no_mangle)]
pub static g_lv2_syscalls: Shared = Shared(UnsafeCell::new(Table::new()));

/// 402: r6 = bytes read out. Nothing is ever typed.
fn tty_read(c: &mut PpuContext) -> i32 {
    if c.arg32(3) != 0 {
        guest::w32(c.arg32(3), 0);
    }
    OK
}

/// 1.
fn getpid(_: &mut PpuContext) -> i32 {
    crate::libs::system::sys_prx::ffi::sys_process_getpid()
}

/// 3 (what bare images use) and 22 (every game).
fn exit(c: &mut PpuContext) -> i32 {
    crate::libs::system::sys_prx::sys_process_exit(c.arg32(0).cast_signed());
    OK
}

/// 540, `sys_usbd_receive_event`: waits for a USB event, and there are none. It comes back empty
/// 50 times a second, so a daemon thread that asks again and again costs nothing and nothing hangs
/// on it at the end.
fn usbd_receive_event(c: &mut PpuContext) -> i32 {
    for to in [1, 2, 3].map(|n| c.arg32(n)) {
        if to != 0 {
            guest::w64(to, 0);
        }
    }
    std::thread::sleep(Duration::from_millis(20));
    OK
}

/// 872, `sys_ss_get_open_psid`: the console's own number.
fn open_psid(c: &mut PpuContext) -> i32 {
    if c.arg32(0) != 0 {
        let set = std::env::var("PS3_OPEN_PSID").ok();
        let id = crate::libs::network::np::chosen_id();
        let words = psid(set.as_deref(), id.as_deref());
        guest::write(c.arg32(0), words.map(u32::to_be_bytes).as_flattened());
    }
    OK
}

/// Titles tell players apart by it, so with an online name each player needs their own; offline it
/// is 0, as saves are keyed on it. `PS3_OPEN_PSID` (32 hex digits) goes before both.
fn psid(set: Option<&str>, name: Option<&[u8]>) -> [u32; 4] {
    if let Some(set) = set.filter(|s| s.len() >= 32) {
        return std::array::from_fn(|i| {
            let part = set.get(i * 8..i * 8 + 8).unwrap_or("");
            let digits = part.bytes().take_while(u8::is_ascii_hexdigit).count();
            u32::from_str_radix(&part[..digits], 16).unwrap_or(0)
        });
    }
    let Some(name) = name.filter(|n| !n.is_empty()) else {
        return [0; 4];
    };
    // FNV-1a over the name, going on from word to word.
    let mut h = 2_166_136_261u32;
    std::array::from_fn(|_| {
        for &b in name {
            h = (h ^ u32::from(b)).wrapping_mul(16_777_619);
        }
        let word = h;
        h ^= 0x9E37_79B9;
        word
    })
}

macro_rules! handler {
    ($f:ident) => {{
        unsafe extern "C" fn call(ctx: *mut PpuContext) -> i64 {
            // SAFETY: the dispatcher passes the calling thread's context.
            ret($f(unsafe { &mut *ctx }))
        }
        call
    }};
}

/// Fills the table. Where two modules know one number, the later stands.
fn register(t: &mut Table) {
    t.set(1, handler!(getpid));
    t.set(3, handler!(exit));
    t.set(22, handler!(exit));
    t.set(402, handler!(tty_read));
    t.set(403, handler!(tty_write));
    t.set(540, handler!(usbd_receive_event));
    t.set(872, handler!(open_psid));
    // SAFETY: each takes the table and registers its calls.
    unsafe {
        super::process::ffi::sys_process_init(t);
        super::ppu_thread::ffi::sys_ppu_thread_init(t);
        super::mutex::ffi::sys_mutex_init(t);
        super::cond::ffi::sys_cond_init(t);
        super::semaphore::ffi::sys_semaphore_init(t);
        super::rwlock::ffi::sys_rwlock_init(t);
        super::time::ffi::sys_timer_init(t);
        super::event_queue::ffi::sys_event_init(t);
        #[cfg(not(test))]
        super::memory::ffi::sys_memory_init(t);
    }
    crate::ppu::fs::syscalls::register(t);
    super::spu_calls::register(t);
    super::timer::register(t);
    crate::spu::raw::calls::register(t);
}

/// `LV2_ERRDBG`: logs each call that answers an error, once for each error.
fn note_error(num: usize, args: [u32; 3], answer: u32, lr: u32) {
    static ON: OnceLock<bool> = OnceLock::new();
    static SEEN: Mutex<Option<HashSet<(usize, u32)>>> = Mutex::new(None);
    if answer != 0
        && env_on(&ON, "LV2_ERRDBG")
        && SEEN
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .get_or_insert_default()
            .insert((num, answer))
    {
        let [a, b, c] = args;
        eprintln!(
            "[lv2err] syscall {num}(r3=0x{a:08X} r4=0x{b:08X} r5=0x{c:08X}) -> 0x{answer:08X} lr=0x{lr:08X}"
        );
    }
}

pub mod ffi {
    //! What the port and lifted code call.
    use super::{PpuContext, g_lv2_syscalls};
    use crate::ftrace;
    use std::ffi::c_int;
    use std::sync::atomic::AtomicU32;

    /// `void lv2_init_syscalls(void)`: called once, before guest code runs.
    #[unsafe(no_mangle)]
    pub extern "C" fn lv2_init_syscalls() {
        // SAFETY: the port's start, before another thread reads the table.
        let t = unsafe { &mut *g_lv2_syscalls.0.get() };
        super::register(t);
        #[cfg(not(test))]
        {
            unsafe extern "C" {
                /// `libs/video/sys_rsx.c`: RSX for a guest that goes past libgcm to the kernel.
                fn sys_rsx_init(tbl: *mut super::Table);
            }
            // SAFETY: as `register`.
            unsafe { sys_rsx_init(t) };
            super::super::spu_calls::ffi::install();
        }
        for (name, num) in [(c"sys_spu_image_import", 157), (c"sys_spu_image_open", 156)] {
            image_import_by_name(name, num);
        }
        crate::spu::raw::calls::register_imports();
    }

    /// Some titles call these two through sysPrxForUser's import, not the syscall. An import
    /// nobody handles would leave the image unwritten, and the title walks a table of garbage.
    fn image_import_by_name(name: &'static std::ffi::CStr, num: usize) {
        unsafe extern "C" fn import(ctx: *mut PpuContext) {
            // SAFETY: the dispatcher passes the calling thread's context.
            unsafe { answer(ctx, 157) };
        }
        unsafe extern "C" fn open(ctx: *mut PpuContext) {
            // SAFETY: as `import`.
            unsafe { answer(ctx, 156) };
        }
        crate::ppu::hle::register_c_ctx(
            crate::hle::nid(name.to_bytes()),
            name,
            if num == 157 { import } else { open },
        );
    }

    /// Runs call `num`, its answer in r3; false for no handler.
    ///
    /// # Safety
    /// `ctx` is the calling thread's context.
    unsafe fn answer(ctx: *mut PpuContext, num: usize) -> bool {
        // SAFETY: only read from here on.
        let Some(f) = unsafe { &*g_lv2_syscalls.0.get() }.get(num) else {
            return false;
        };
        // SAFETY: the caller's contract; no borrow of the context is held over the call.
        unsafe {
            let args = [0, 1, 2].map(|n| (*ctx).arg32(n));
            let r = f(ctx);
            (*ctx).gpr[3] = r.cast_unsigned();
            super::note_error(num, args, r as u32, (*ctx).lr as u32);
        }
        true
    }

    /// `int lv2_try_syscall(ppu_context*)`: runs the call r11 names, its answer in r3; 0 when
    /// nothing handles it.
    ///
    /// # Safety
    /// `ctx` is the calling thread's context.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn lv2_try_syscall(ctx: *mut PpuContext) -> c_int {
        // SAFETY: the caller's contract.
        c_int::from(unsafe { answer(ctx, (*ctx).gpr[11] as u32 as usize) })
    }

    /// `void lv2_syscall(ppu_context*)`: the `sc` instruction. r11 is the number, the arguments
    /// are in r3 and up, and the answer goes to r3.
    ///
    /// # Safety
    /// `ctx` is the calling thread's context.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn lv2_syscall(ctx: *mut PpuContext) {
        static UNKNOWN: AtomicU32 = AtomicU32::new(0);
        // SAFETY: the caller's contract, here and below; no borrow is held over a call.
        let (num, lr, tid) = unsafe {
            let c = &*ctx;
            (c.gpr[11] as u32, c.lr as u32, c.thread_id as u32)
        };
        // Vblank, flip and user handlers come at any time on the console. Here they run at the
        // timer's sleeps as well as at the imports, or a thread that polls with usleep alone
        // would never see what it waits for.
        #[cfg(not(test))]
        if matches!(num, 141 | 142) {
            crate::rsx::gcm::pump::pump();
        }
        let since = ftrace::on().then(ftrace::now);
        // SAFETY: as above.
        if !unsafe { answer(ctx, num as usize) } {
            if super::first(&UNKNOWN, 30) {
                eprintln!("[ppu] unsupported syscall {num}");
            }
            // SAFETY: as above.
            unsafe { (*ctx).gpr[3] = 0 };
        }
        match since {
            Some(t0) if num == 141 => ftrace::usleep(tid, lr, t0, ftrace::now()),
            Some(t0) => ftrace::span(ftrace::SYSCALL, tid, num, lr, t0, ftrace::now()),
            None => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn call(num: u64, args: &[u64]) -> Option<u64> {
        let mut c = PpuContext::zeroed();
        c.gpr[11] = num;
        c.gpr[3..3 + args.len()].copy_from_slice(args);
        // SAFETY: a context of this thread.
        (unsafe { ffi::lv2_try_syscall(&raw mut c) } != 0).then_some(c.gpr[3])
    }

    #[test]
    fn the_table_answers_by_number() {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(ffi::lv2_init_syscalls);
        guest::reset();
        assert_eq!(call(1, &[]), Some(1001));
        guest::w32(0x100, 7);
        assert_eq!(call(402, &[0, 0, 0, 0x100]), Some(0));
        assert_eq!(guest::r32(0x100), 0);
        // An error goes to the guest sign-extended, and what nobody handles is the caller's.
        assert_eq!(call(173, &[0xDEAD]), Some(0xFFFF_FFFF_8001_0005));
        assert_eq!((call(999, &[]), call(1024, &[])), (None, None));
        assert_eq!(call(u64::from(u32::MAX), &[]), None);
        // Later registrations stand: 141 is the timer's sleep, 139 the event flag's.
        for num in [90, 100, 105, 120, 128, 139, 141, 801, 14, 25] {
            // SAFETY: only read here.
            let t = unsafe { &*g_lv2_syscalls.0.get() };
            assert!(t.get(num).is_some(), "{num}");
        }
    }

    #[test]
    fn an_unknown_number_answers_nothing() {
        let mut c = PpuContext::zeroed();
        (c.gpr[11], c.gpr[3]) = (999, 5);
        // SAFETY: a context of this thread.
        unsafe { ffi::lv2_syscall(&raw mut c) };
        assert_eq!(c.gpr[3], 0);
    }

    #[test]
    fn a_console_number_for_each_player() {
        let hex = "00112233445566778899AABBCCDDEEFF";
        assert_eq!(
            psid(Some(hex), Some(b"x")),
            [0x0011_2233, 0x4455_6677, 0x8899_AABB, 0xCCDD_EEFF]
        );
        assert_eq!(psid(None, None), [0; 4]);
        assert_eq!(psid(Some("12"), Some(b"")), [0; 4]);
        let (a, b) = (psid(None, Some(b"Ann")), psid(None, Some(b"Bob")));
        assert!(a != b && a.iter().all(|w| *w != 0));
        assert_eq!(psid(None, Some(b"a"))[0], 0xE40C_292C, "FNV-1a of \"a\"");
    }
}

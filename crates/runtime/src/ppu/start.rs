//! Starting guest threads: the main thread as the console's loader hands it to the program,
//! created threads, and the thread-local storage block each one gets.

use std::sync::atomic::{AtomicU32, Ordering};

use super::context::PpuContext;
use super::dispatch::{self, descriptor, enter, lookup};
use super::image::{self, Tls};
use crate::hle::guest;
use crate::vm::MAIN_MEM_BASE;

/// The window for thread-local storage blocks (`VM_PPU_TLS_BASE`, `VM_PPU_TLS_SIZE`), the main
/// thread's first.
const TLS_BASE: u32 = 0x10F0_0000;
const TLS_END: u32 = 0x1100_0000;
/// The 64-bit PowerPC ABI biases the thread pointer (r13): a variable at offset `o` of the
/// block is at `r13 - 0x7000 + o`. A bias, not storage.
const TP_BIAS: u32 = 0x7000;
/// The main thread's thread pointer.
pub const MAIN_TP: u32 = TLS_BASE + TP_BIAS;

/// The main thread's stack size (`VM_PPU_STACK_SIZE`).
const MAIN_STACK_SIZE: u32 = 0x10_0000;
/// The page size lv2 tells the program's start-up code, which it allocates memory in.
const LV2_PAGE_SIZE: u64 = 0x10_0000;

/// Where the program is told it was started from, unless `PS3_BOOT_PATH` says otherwise.
/// Titles compare it with `/dev_bdvd` to see that they run from the disc.
const BOOT_PATH: &str = "/dev_bdvd/PS3_GAME/USRDIR/EBOOT.BIN";

/// Copies the template to `at` and clears the rest of the block.
fn write_tls(at: u32, tls: Tls) {
    let base = crate::vm::base();
    // SAFETY: the callers checked that the block lies in the TLS window, and the template in a
    // loaded segment; the two do not overlap, as no segment is loaded over the window.
    unsafe {
        let to = base.add(at as usize);
        std::ptr::copy(base.add(tls.vaddr as usize), to, tls.filesz as usize);
        to.add(tls.filesz as usize)
            .write_bytes(0, (tls.memsz - tls.filesz) as usize);
    }
}

/// Hands out blocks after the main thread's. Never reused: the window has room for about 250
/// one-page blocks, and titles keep the threads they create.
struct Blocks(AtomicU32);

impl Blocks {
    /// The address of the next block for a template of `memsz` bytes, below `end`.
    fn next(&self, memsz: u32, end: u32) -> Option<u32> {
        let size = memsz.checked_next_multiple_of(0x1000).filter(|&s| s != 0)?;
        let n = self
            .0
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |n| {
                let top = (n + 2).checked_mul(size)?.checked_add(TLS_BASE)?;
                (top <= end).then_some(n + 1)
            })
            .ok()?;
        Some(TLS_BASE + (n + 1) * size)
    }
}

#[cfg_attr(
    test,
    allow(dead_code, reason = "the C runtime starts it, and no test links that")
)]
static BLOCKS: Blocks = Blocks(AtomicU32::new(0));

/// The thread pointer for a new thread: a block of its own, or the main thread's when the
/// program has no thread-local storage or the window is full.
#[cfg_attr(
    test,
    allow(dead_code, reason = "the C runtime starts it, and no test links that")
)]
fn thread_pointer() -> u32 {
    let tls = image::loaded().as_ref().map(|i| i.tls).unwrap_or_default();
    if tls.memsz == 0 {
        return MAIN_TP;
    }
    let end = image::vm_end().min(u64::from(TLS_END)) as u32;
    if let Some(at) = BLOCKS.next(tls.memsz, end) {
        write_tls(at, tls);
        return at + TP_BIAS;
    }
    static FULL: AtomicU32 = AtomicU32::new(0);
    if crate::lv2::cell::first(&FULL, 1) {
        eprintln!(
            "[ppu] no room for more thread-local storage: later threads share the main thread's"
        );
    }
    MAIN_TP
}

/// The program's arguments as lv2 lays them out at the top of the main stack: a fresh frame, a
/// null-terminated list of 64-bit string addresses, an empty environment list, the string.
#[derive(Debug, PartialEq, Eq)]
struct Entry {
    sp: u32,
    argv: u32,
    envp: u32,
    string: u32,
}

/// The frame a program's first function may write its registers and return address into.
const ENTRY_FRAME: u64 = 0x80;

impl Entry {
    /// The layout below `stack_top` for one argument of `len` bytes; `None` when it is over
    /// 64 KB or would leave main memory.
    fn below(stack_top: u32, len: usize, vm_end: u64) -> Option<Self> {
        const LISTS: u64 = 0x20; // one argument, its null, the environment's null, padding
        let string = (len as u64 + 1).next_multiple_of(0x10);
        let size = (ENTRY_FRAME + LISTS + string).next_multiple_of(0x20);
        let top = u64::from(stack_top) & !0x1F;
        if size > 0x1_0000 || top > vm_end || top < u64::from(MAIN_MEM_BASE) + size {
            return None;
        }
        let sp = (top - size) as u32;
        let argv = sp + ENTRY_FRAME as u32;
        Some(Self {
            sp,
            argv,
            envp: argv + 16,
            string: argv + LISTS as u32,
        })
    }

    fn write(&self, arg: &[u8]) {
        guest::zero(self.sp, self.string - self.sp);
        guest::w64(self.argv, u64::from(self.string));
        guest::write(self.string, arg);
        guest::w8(self.string + arg.len() as u32, 0);
    }
}

/// Runs the program at `entry_opd` on this thread with its stack below `stack_top`.
///
/// # Errors
/// When there is nothing to run or no room for its arguments.
///
/// # Safety
/// Guest memory is mapped, an image is loaded and this is the main guest thread.
unsafe fn run(entry_opd: u32, stack_top: u32) -> Result<(), String> {
    host::prepare();
    let (code, toc) = descriptor(entry_opd);
    let f = lookup(code).ok_or_else(|| format!("no function at the entry point {code:#010X}"))?;

    let (tls, priority) = image::loaded()
        .as_ref()
        .map_or((Tls::default(), image::DEFAULT_PRIORITY), |i| {
            (i.tls, i.priority)
        });
    let boot_path = std::env::var("PS3_BOOT_PATH").unwrap_or_default();
    let boot_path = if boot_path.is_empty() {
        BOOT_PATH
    } else {
        &boot_path
    };
    let entry = Entry::below(stack_top, boot_path.len(), image::vm_end())
        .ok_or("no room for the program's arguments at the top of its stack")?;
    if image::loaded()
        .as_ref()
        .is_some_and(|i| i.overlaps(u64::from(entry.sp), u64::from(stack_top)))
    {
        return Err("the main stack overlaps the loaded image".into());
    }
    entry.write(boot_path.as_bytes());

    let mut ctx = PpuContext::zeroed();
    ctx.thread_id = crate::lv2::ppu_thread::register_main(
        priority,
        stack_top - MAIN_STACK_SIZE,
        MAIN_STACK_SIZE,
    );
    ctx.gpr[1] = u64::from(entry.sp);
    ctx.gpr[2] = u64::from(toc);
    ctx.gpr[3] = 1; // argc
    ctx.gpr[4] = u64::from(entry.argv);
    ctx.gpr[5] = u64::from(entry.envp);
    // For sys_initialize_tls: the thread id and the template.
    ctx.gpr[7] = 1;
    ctx.gpr[8] = u64::from(tls.vaddr);
    ctx.gpr[9] = u64::from(tls.filesz);
    ctx.gpr[10] = u64::from(tls.memsz);
    ctx.gpr[12] = LV2_PAGE_SIZE;
    if tls.memsz != 0 && u64::from(TLS_BASE) + u64::from(tls.memsz) <= image::vm_end() {
        write_tls(TLS_BASE, tls);
        ctx.gpr[13] = u64::from(MAIN_TP);
    }
    eprintln!(
        "[ppu] run: code {code:#010X}, toc {toc:#010X}, sp {:#010X}, argv[0] \"{boot_path}\"",
        entry.sp
    );
    dispatch::set_active(&raw mut ctx);
    // SAFETY: this thread's live context, and host set-up is done.
    unsafe {
        host::ready(&raw mut ctx);
        enter(&raw mut ctx, f);
    }
    dispatch::set_active(std::ptr::null_mut());
    Ok(())
}

/// A created thread's first function: `ctx.cia` is its descriptor, the rest is set up.
///
/// # Safety
/// `ctx` is this host thread's live context.
#[cfg_attr(
    test,
    allow(dead_code, reason = "the C runtime starts it, and no test links that")
)]
pub(crate) unsafe extern "C-unwind" fn thread_entry(ctx: *mut PpuContext) {
    // SAFETY: the caller's contract.
    let c = unsafe { &mut *ctx };
    let (code, toc) = descriptor(c.cia as u32);
    if toc != 0 {
        c.gpr[2] = u64::from(toc);
    }
    if c.gpr[13] == 0 {
        c.gpr[13] = u64::from(thread_pointer());
    }
    let Some(f) = lookup(code) else {
        eprintln!(
            "[ppu] no function at the thread entry point {code:#010X} (descriptor {:#010X})",
            c.cia as u32
        );
        return;
    };
    dispatch::set_active(ctx);
    // SAFETY: the caller's contract.
    unsafe { enter(ctx, f) };
}

/// What starting the program needs from the C runtime.
#[cfg(not(test))]
mod host {
    use super::{PpuContext, image};

    unsafe extern "C" {
        fn ppu_resv_register(ctx: *mut PpuContext);
        fn ppu_inl_cfg_refresh();
    }

    pub fn prepare() {
        // Log lines are buffered from here on, and flushed on a timer and in a crash.
        crate::platform::stdio::init();
        let prx_param = image::loaded().as_ref().map_or(0, |i| i.prx_param);
        // Every library and the game have registered their handlers by now.
        crate::hle::ffi::ph_hle_check_elf_imports(prx_param);
    }

    /// The last steps before the first guest instruction.
    pub unsafe fn ready(ctx: *mut PpuContext) {
        // SAFETY: the main thread's context lives as long as the program runs.
        unsafe {
            ppu_resv_register(ctx);
            ppu_inl_cfg_refresh();
        }
    }
}

#[cfg(test)]
mod host {
    pub const fn prepare() {}
    pub const unsafe fn ready(_: *mut super::PpuContext) {}
}

pub mod ffi {
    use super::{image, run};
    use std::ffi::{CStr, c_char, c_int};

    /// `uint32_t ppu_load_elf(const char* path)`: the entry point's descriptor, 0 on failure.
    ///
    /// # Safety
    /// `path` is a C string; guest memory is mapped and no guest thread runs.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn ppu_load_elf(path: *const c_char) -> u32 {
        #[cfg(not(test))]
        {
            unsafe extern "C" {
                fn sys_memory_set_image_query(q: extern "C" fn(u64, u64) -> u64);
            }
            // SAFETY: a plain setter.
            unsafe { sys_memory_set_image_query(crate::ppu::dispatch::ffi::image_past) };
        }
        // SAFETY: the caller's contract.
        let path = unsafe { CStr::from_ptr(path) }.to_string_lossy();
        // SAFETY: as above.
        unsafe { image::load(std::path::Path::new(&*path)) }.unwrap_or_else(|e| {
            eprintln!("[ppu] {e}");
            0
        })
    }

    /// `int ppu_run(uint32_t entry_opd, uint32_t stack_top)`: runs the program; 0 when it
    /// returned, -1 when it could not start.
    ///
    /// # Safety
    /// Guest memory is mapped, and this thread becomes the main guest thread.
    #[unsafe(no_mangle)]
    pub unsafe extern "C-unwind" fn ppu_run(entry_opd: u32, stack_top: u32) -> c_int {
        // SAFETY: the caller's contract.
        match unsafe { run(entry_opd, stack_top) } {
            Ok(()) => 0,
            Err(e) => {
                eprintln!("[ppu] {e}");
                -1
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_thread_gets_a_block_until_the_window_is_full() {
        let b = Blocks(AtomicU32::new(0));
        let got: Vec<u32> = std::iter::from_fn(|| b.next(0x1234, TLS_END)).collect();
        // Two pages each; the window's first block is the main thread's.
        assert_eq!(got.len(), 0x10_0000 / 0x2000 - 1);
        for (i, at) in (1u32..).zip(&got) {
            assert_eq!(*at, TLS_BASE + i * 0x2000);
        }
        assert_eq!(b.next(0x1234, TLS_END), None);
        assert_eq!(Blocks(AtomicU32::new(0)).next(0, TLS_END), None);
        assert_eq!(Blocks(AtomicU32::new(0)).next(0x1000, TLS_BASE), None);
        assert_eq!(Blocks(AtomicU32::new(0)).next(u32::MAX, TLS_END), None);
    }

    #[test]
    fn the_argument_lists() {
        guest::write(0, &[0xFF; 0x1000]);
        let e = Entry::below(0x2_0000, 5, 1 << 32).unwrap();
        assert_eq!(e.sp, 0x2_0000 - 0xC0);
        let low = Entry {
            sp: 0x100,
            argv: 0x180,
            envp: 0x190,
            string: 0x1A0,
        };
        assert_eq!(e.argv - e.sp, low.argv - low.sp);
        assert_eq!(e.envp - e.sp, low.envp - low.sp);
        assert_eq!(e.string - e.sp, low.string - low.sp);
        low.write(b"/boot");
        assert!(guest::read(0x100, 0x80).iter().all(|&b| b == 0));
        assert_eq!(guest::r64(0x180), 0x1A0);
        assert_eq!((guest::r64(0x188), guest::r64(0x190)), (0, 0));
        assert_eq!(guest::read(0x1A0, 7), b"/boot\0\xFF");
    }

    #[test]
    fn no_room_for_the_arguments() {
        assert!(Entry::below(MAIN_MEM_BASE + 0xBF, 5, 1 << 32).is_none());
        assert!(Entry::below(0x2_0000, 5, 0x1_FFFF).is_none());
        assert!(Entry::below(0xD000_0000, 0xFF60, 1 << 32).is_none());
        assert!(Entry::below(0xD000_0000, 0xFF5F, 1 << 32).is_some());
    }
}

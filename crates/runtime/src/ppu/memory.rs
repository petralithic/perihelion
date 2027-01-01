//! Guest loads and stores: what lifted code calls when its inline path won't do, and what host
//! code uses everywhere.
//!
//! An access to ordinary memory is a few instructions. Everything else is on the cold path: the
//! first page (a null pointer), the page of GCM's control registers, raw SPU registers, addresses
//! past the end of the space, misaligned addresses, and stores to a line an SPU has reserved.
//!
//! Such a store takes turns with the SPUs. It could otherwise land inside a `PUTLLC`'s compare
//! and be written straight back over, and the SPU has to learn that it lost its reservation: an
//! idle SPURS service waits for just that. The test is one bit of a bitmap that isn't there until
//! an SPU reserves its first line.
//!
//! Every access is volatile, since other threads and the SPUs share this memory.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, Ordering};

use super::context::PpuContext;

/// The first address a program can use, below which is the null page.
const LOW: u32 = 0x1_0000;
/// Raw SPUs' windows start here, and nothing above is ordinary memory.
const HIGH: u32 = 0xE000_0000;
/// GCM's control registers, from the injected area's start. A read of `ref` there lets the
/// queued fences go on, so a page of them is kept off the fast path.
const GCM_PAGE: u32 = 0x2000;
const PAGE: u32 = 0x1000;
const GCM_REF: u32 = GCM_PAGE + 8;

/// A raw SPU's registers: 32-bit words, in all of its 1 MB window but the local store.
#[derive(Clone, Copy)]
pub struct RawSpus {
    pub read: fn(u32) -> u32,
    pub write: fn(u32, u32),
}

/// Set with the program's first raw SPU.
static RAW_SPUS: OnceLock<RawSpus> = OnceLock::new();

/// Sends loads and stores of raw SPUs' registers to `raw` from now on.
#[cfg_attr(
    test,
    allow(dead_code, reason = "the raw SPUs' tests call them directly")
)]
pub fn install_raw_spus(raw: RawSpus) {
    _ = RAW_SPUS.set(raw);
}

/// The guest space as it is at one access.
#[derive(Clone, Copy)]
struct Space {
    base: *mut u8,
    /// The size of the space, 0 for all 4 GB.
    size: u32,
    /// The page of GCM's control registers.
    gcm: u32,
}

/// An integer in guest byte order.
pub trait Value: Copy {
    const SIZE: u32;
    /// The value at `at`, which is big-endian.
    ///
    /// # Safety
    /// `at` is readable, and aligned if `aligned`.
    unsafe fn load(at: *const u8, aligned: bool) -> Self;
    /// Stores it at `at`, big-endian.
    ///
    /// # Safety
    /// `at` is writable and aligned.
    unsafe fn store(self, at: *mut u8);
    /// Its guest bytes, in the first `SIZE`.
    fn bytes(self) -> [u8; 8];
    fn widen(self) -> u64;
    fn narrow(v: u64) -> Self;
}

macro_rules! value {
    ($($t:ty)*) => {$(
        impl Value for $t {
            const SIZE: u32 = size_of::<Self>() as u32;
            #[inline]
            unsafe fn load(at: *const u8, aligned: bool) -> Self {
                if aligned {
                    // SAFETY: the caller's contract.
                    Self::from_be(unsafe { at.cast::<Self>().read_volatile() })
                } else {
                    // SAFETY: the caller's contract; bytes have no alignment.
                    Self::from_be_bytes(unsafe { at.cast::<[u8; size_of::<Self>()]>().read_volatile() })
                }
            }
            #[inline]
            unsafe fn store(self, at: *mut u8) {
                // SAFETY: the caller's contract.
                unsafe { at.cast::<Self>().write_volatile(self.to_be()) }
            }
            fn bytes(self) -> [u8; 8] {
                let mut b = [0; 8];
                b[..size_of::<Self>()].copy_from_slice(&self.to_be_bytes());
                b
            }
            fn widen(self) -> u64 {
                u64::from(self)
            }
            fn narrow(v: u64) -> Self {
                v as Self
            }
        }
    )*};
}
value!(u8 u16 u32 u64);

/// Whether this is one of the first `limit`.
fn first(count: &AtomicU32, limit: u32) -> bool {
    count.load(Ordering::Relaxed) < limit && count.fetch_add(1, Ordering::Relaxed) < limit
}

/// Whether `ea` is a raw SPU's register.
const fn is_register(ea: u32) -> bool {
    ea.wrapping_sub(HIGH) < 5 << 20 && ea & 0xF_FFFF >= 0x4_0000
}

/// How far up in its register's word the `n` bytes at `ea` are, in bits.
const fn shift(ea: u32, n: u32) -> u32 {
    8 * (4 - n - (ea & (4 - n)))
}

impl Space {
    /// Whether the `n` bytes at `ea` are ordinary memory.
    #[inline]
    const fn plain(&self, ea: u32, n: u32) -> bool {
        ea.wrapping_sub(LOW) < HIGH - LOW
            && ea.wrapping_sub(self.gcm) >= PAGE
            && (self.size == 0 || ea as u64 + n as u64 <= self.size as u64)
    }

    #[inline]
    const fn at(&self, ea: u32) -> *mut u8 {
        self.base.wrapping_add(ea as usize)
    }

    /// Whether the access leaves the space, which is logged.
    fn outside(&self, ea: u32, n: u32) -> bool {
        static LOGGED: AtomicU32 = AtomicU32::new(0);
        if self.size == 0 || u64::from(ea) + u64::from(n) <= u64::from(self.size) {
            return false;
        }
        if first(&LOGGED, 40) {
            eprintln!("[vm] OOB access 0x{ea:08X} (+{n})");
        }
        true
    }

    #[inline]
    fn read<T: Value>(&self, ea: u32) -> T {
        if self.plain(ea, T::SIZE) && ea.is_multiple_of(T::SIZE) {
            // SAFETY: ordinary guest memory is mapped, and the space is aligned.
            unsafe { T::load(self.at(ea), true) }
        } else {
            self.read_slow(ea)
        }
    }

    #[cold]
    #[inline(never)]
    fn read_slow<T: Value>(&self, ea: u32) -> T {
        if is_register(ea)
            && let Some(raw) = RAW_SPUS.get()
        {
            let word = ea & !3;
            return T::narrow(match T::SIZE {
                8 => {
                    let high = (raw.read)(word);
                    u64::from(high) << 32 | u64::from((raw.read)(word + 4))
                }
                n => u64::from((raw.read)(word) >> shift(ea, n)),
            });
        }
        if self.outside(ea, T::SIZE) {
            return T::narrow(0);
        }
        // The console faults on a null pointer. Here it reads what is there, zeros.
        static NULLS: AtomicU32 = AtomicU32::new(0);
        if ea < LOW && first(&NULLS, 16) {
            eprintln!(
                "[null-read] guest read{} from 0x{ea:08X} by lr=0x{:08X}",
                T::SIZE * 8,
                host::caller().1
            );
        }
        if T::SIZE == 4 && ea == self.gcm + (GCM_REF - GCM_PAGE) {
            // Before the load, so that it sees the new value.
            host::ref_poll();
        }
        // SAFETY: inside the space, which is mapped to its end.
        unsafe { T::load(self.at(ea), false) }
    }

    #[inline]
    fn write<T: Value>(&self, ea: u32, v: T) {
        if self.plain(ea, T::SIZE) && ea.is_multiple_of(T::SIZE) && !host::reserved(ea) {
            // SAFETY: as in `read`.
            unsafe { v.store(self.at(ea)) }
        } else {
            self.write_slow(ea, v);
        }
    }

    #[cold]
    #[inline(never)]
    fn write_slow<T: Value>(&self, ea: u32, v: T) {
        if is_register(ea)
            && let Some(raw) = RAW_SPUS.get()
        {
            let (word, v) = (ea & !3, v.widen());
            match T::SIZE {
                8 => {
                    (raw.write)(word, (v >> 32) as u32);
                    (raw.write)(word + 4, v as u32);
                }
                // The rest of the register's word becomes 0.
                n => (raw.write)(word, (v as u32) << shift(ea, n)),
            }
            return;
        }
        if self.outside(ea, T::SIZE) || Self::null_store(ea, v.widen(), T::SIZE) {
            return;
        }
        // SAFETY: inside the space.
        unsafe { self.store_bytes(ea, &v.bytes()[..T::SIZE as usize]) }
    }

    /// Whether the store is to the first page. On the console it faults before it lands, so here
    /// it is dropped, and the first few are logged with the guest's calls.
    fn null_store(ea: u32, v: u64, n: u32) -> bool {
        static LOGGED: AtomicU32 = AtomicU32::new(0);
        if ea >= PAGE {
            return false;
        }
        if first(&LOGGED, 8) {
            eprintln!(
                "[null-write] guest wrote{} 0x{v:X} to 0x{ea:08X} by lr=0x{:08X} -- DROPPED",
                n * 8,
                host::caller().1
            );
            host::dump_stack();
        }
        true
    }

    /// A store of any length and alignment inside one line, in turns with the SPUs if one has
    /// reserved it.
    ///
    /// # Safety
    /// The bytes at `ea` are inside the space.
    unsafe fn store_bytes(&self, ea: u32, bytes: &[u8]) {
        let (at, n) = (self.at(ea), bytes.len() as u32);
        // SAFETY: the caller's contract. Nothing refers to guest memory as Rust memory.
        let copy = || unsafe { at.copy_from_nonoverlapping(bytes.as_ptr(), bytes.len()) };
        if !host::reserved(ea) {
            copy();
        } else if !host::soft_store(ea, at, bytes) {
            let line = host::Line::lock();
            line.enter(ea, n);
            copy();
            line.written(ea);
            line.soften(ea);
        }
    }

    /// The host address of `n` bytes of ordinary memory, if that's what they are. To write to
    /// them, no SPU may have reserved a line there either.
    fn span(&self, ea: u32, n: u32, write: bool) -> Option<*mut u8> {
        (n != 0
            && self.plain(ea, n)
            && u64::from(ea) + u64::from(n) <= 1 << 32
            && !(write && (ea >> 7..=(ea + (n - 1)) >> 7).any(|line| host::reserved(line << 7))))
        .then(|| self.at(ea))
    }
}

/// The part of the space lifted code may touch without asking: `[LOW, LOW + span)`, and the page
/// of GCM's registers, which it tests for itself if that is inside.
///
/// With `clip` the window ends below that page instead, for a lift that makes no such test.
fn window(size: u32, gcm: u32, clip: bool) -> u64 {
    let mut top = if size == 0 { HIGH } else { size.min(HIGH) };
    if clip && gcm.wrapping_add(PAGE) > LOW && gcm < top {
        top = gcm.max(LOW);
    }
    u64::from(top.wrapping_sub(LOW))
}

#[cfg(not(test))]
mod host {
    //! The SPUs' side (`spu::coherency`) and the calling thread.
    use super::PpuContext;
    use crate::spu::coherency;

    pub use crate::ppu::reserve::spu::Line;
    pub use coherency::is_reserved as reserved;

    unsafe extern "C" {
        fn cellGcm_ref_on_poll();
    }

    /// Stores into a soft line without the lock, if that will do.
    pub fn soft_store(ea: u32, at: *mut u8, bytes: &[u8]) -> bool {
        // SAFETY: `at` is the host address of `ea`, and both have `bytes.len()` bytes.
        unsafe {
            coherency::spu_coh_soft_store_impl(
                ea,
                at.cast(),
                bytes.as_ptr().cast(),
                bytes.len() as u32,
            ) != 0
        }
    }

    pub fn ref_poll() {
        // SAFETY: no arguments.
        unsafe { cellGcm_ref_on_poll() }
    }

    pub fn active() -> *mut PpuContext {
        crate::ppu::dispatch::active()
    }

    /// The calling guest thread's number and link register, 0 outside one.
    pub fn caller() -> (u32, u32) {
        // SAFETY: null or this thread's own context.
        unsafe { active().as_ref() }.map_or((0, 0), |c| (c.thread_id as u32, c.lr as u32))
    }

    pub fn dump_stack() {
        let c = active();
        if !c.is_null() {
            // SAFETY: this thread's own context.
            unsafe { crate::ppu::dump::ffi::ppu_dump_guest_stack(c, c"nw".as_ptr()) }
        }
    }
}

#[cfg(not(test))]
pub mod ffi {
    //! The C names, for lifted code, the C runtime and the game.
    #![allow(non_upper_case_globals, reason = "C names")]

    use super::{GCM_PAGE, HIGH, LOW, PAGE, Space, host, window};
    use crate::vm::{self, hle_window::ppu_hle_inject_base};
    use std::ffi::{c_int, c_void};
    use std::sync::atomic::{AtomicI32, AtomicPtr, AtomicU32, AtomicU64, Ordering};

    /// The size of the guest space, set by the port. 0 for all of it, unchecked.
    #[unsafe(no_mangle)]
    pub static ppu_vm_size: AtomicU32 = AtomicU32::new(0);
    /// Set by a port whose lift is built with `PPU_INL_NO_HOLE`, before `ppu_run`: the lifted
    /// code's window ends below GCM's registers.
    #[unsafe(no_mangle)]
    pub static ppu_inl_clip_hole: AtomicI32 = AtomicI32::new(0);
    /// A lift without the inline accessors (`ppu_mm`) reads these before each access. Nothing
    /// sets them.
    #[unsafe(no_mangle)]
    pub static vm_inline_ok: AtomicI32 = AtomicI32::new(1);
    #[unsafe(no_mangle)]
    pub static vm_inline_st_ok: AtomicI32 = AtomicI32::new(1);
    #[unsafe(no_mangle)]
    pub static g_null_sweep_hi: AtomicU32 = AtomicU32::new(0);
    /// The same, and `spu_channels.c` sets it to follow one line.
    #[unsafe(no_mangle)]
    pub static g_barrier_sync_watch: AtomicU32 = AtomicU32::new(0);

    /// `ppu_inl_cfg_t`: what the lifted code's inline accesses test. Span 0 until the program
    /// starts, which sends each of them here.
    #[repr(C)]
    pub struct Inline {
        base: AtomicPtr<u8>,
        span: AtomicU64,
        low: AtomicU32,
        hole: AtomicU32,
    }

    #[unsafe(no_mangle)]
    pub static ppu_inl_cfg: Inline = Inline {
        base: AtomicPtr::new(std::ptr::null_mut()),
        span: AtomicU64::new(0),
        low: AtomicU32::new(LOW),
        hole: AtomicU32::new(0),
    };

    fn gcm() -> u32 {
        ppu_hle_inject_base
            .load(Ordering::Relaxed)
            .wrapping_add(GCM_PAGE)
    }

    #[inline]
    fn space() -> Space {
        Space {
            base: vm::base(),
            size: ppu_vm_size.load(Ordering::Relaxed),
            gcm: gcm(),
        }
    }

    /// `void ppu_inl_cfg_refresh(void)`: before the first guest instruction, once the port has
    /// settled the space.
    #[unsafe(no_mangle)]
    pub extern "C" fn ppu_inl_cfg_refresh() {
        let (base, hole) = (vm::base(), gcm());
        let span = if base.is_null() {
            0
        } else {
            window(
                ppu_vm_size.load(Ordering::Relaxed),
                hole,
                ppu_inl_clip_hole.load(Ordering::Relaxed) != 0,
            )
        };
        ppu_inl_cfg.base.store(base, Ordering::Relaxed);
        ppu_inl_cfg.hole.store(hole, Ordering::Relaxed);
        ppu_inl_cfg.span.store(span, Ordering::Relaxed);
        #[cfg(all(
            target_arch = "aarch64",
            any(target_vendor = "apple", target_os = "linux", target_os = "android")
        ))]
        if let Some(view) = crate::ppu::view::open(base, LOW, span) {
            ppu_inl_cfg.base.store(view, Ordering::Relaxed);
        }
        eprintln!(
            "[ppu] inline guest-memory window 0x{LOW:08X}-0x{:08X}{} (GCM page 0x{hole:08X})",
            u64::from(LOW) + span,
            if span == 0 { " -- off" } else { "" }
        );
        const { assert!(HIGH.is_multiple_of(PAGE)) };
    }

    macro_rules! accessors {
        ($($read:ident $write:ident $t:ty)*) => {$(
            #[doc = concat!("`", stringify!($t), " ", stringify!($read), "(uint64_t)`.")]
            #[unsafe(no_mangle)]
            pub extern "C" fn $read(ea: u64) -> $t {
                space().read(ea as u32)
            }
            #[doc = concat!("`void ", stringify!($write), "(uint64_t, ", stringify!($t), ")`.")]
            #[unsafe(no_mangle)]
            pub extern "C" fn $write(ea: u64, v: $t) {
                space().write(ea as u32, v);
            }
        )*};
    }
    accessors! {
        vm_read8 vm_write8 u8
        vm_read16 vm_write16 u16
        vm_read32 vm_write32 u32
        vm_read64 vm_write64 u64
    }

    /// Any load or store by its size, for the fault handler.
    #[cfg(all(
        target_arch = "aarch64",
        any(target_vendor = "apple", target_os = "linux", target_os = "android")
    ))]
    pub static BY_SIZE: crate::ppu::fastmem::MemOps = {
        use super::Value;
        unsafe extern "C" fn read<T: Value>(ea: u32) -> u64 {
            space().read::<T>(ea).widen()
        }
        unsafe extern "C" fn write<T: Value>(ea: u32, v: u64) {
            space().write(ea, T::narrow(v));
        }
        crate::ppu::fastmem::MemOps {
            read: [read::<u8>, read::<u16>, read::<u32>, read::<u64>],
            write: [write::<u8>, write::<u16>, write::<u32>, write::<u64>],
        }
    };

    /// `void ppu_vst_coh(uint32_t ea, const void* src, uint32_t n)`: a lifted store of `n` bytes,
    /// in guest order, to a line an SPU has reserved.
    ///
    /// # Safety
    /// `src` has `n` bytes, and they are for ordinary memory in one line at `ea`.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn ppu_vst_coh(ea: u32, src: *const c_void, n: u32) {
        // SAFETY: the caller's contract.
        unsafe {
            let bytes = std::slice::from_raw_parts(src.cast::<u8>(), n as usize);
            space().store_bytes(ea, bytes);
        }
        crate::ppu::reserve::spu::note(b'V', host::active(), ea);
    }

    /// `void ppu_so_set_fatal(uint32_t addr)`: the guest instruction at `addr` set `XER[SO]`, in
    /// a lift that takes it for 0.
    #[cold]
    #[unsafe(no_mangle)]
    pub extern "C" fn ppu_so_set_fatal(addr: u32) -> ! {
        eprintln!(
            "[ppu] FATAL: guest 0x{addr:08X} sets XER[SO], which this build (PPU_SO_ALWAYS_ZERO) \
             assumes never happens: rebuild without it"
        );
        std::process::abort()
    }

    /// `uint8_t* vm_plain_span(uint32_t ea, uint32_t n, int write)`: the host address of `n`
    /// bytes of ordinary memory, with no line an SPU has reserved if they are to be written, or
    /// null: then the caller goes element by element.
    #[unsafe(no_mangle)]
    pub extern "C" fn vm_plain_span(ea: u32, n: u32, write: c_int) -> *mut u8 {
        space()
            .span(ea, n, write != 0)
            .unwrap_or(std::ptr::null_mut())
    }

    /// `int vm_plain_copy(uint32_t dst, uint32_t src, uint32_t n)`: copies `n` bytes of guest
    /// memory if both ends are such, or 0: then the caller goes element by element.
    #[unsafe(no_mangle)]
    pub extern "C" fn vm_plain_copy(dst: u32, src: u32, n: u32) -> c_int {
        let s = space();
        let ends = s.span(dst, n, true).zip(s.span(src, n, false));
        if let Some((to, from)) = ends {
            // SAFETY: `n` bytes of mapped memory each.
            unsafe { to.copy_from(from, n as usize) }
        }
        c_int::from(n == 0 || ends.is_some())
    }

    /// The same calls with clang's `preserve_all` convention, for arm64 lifts, which then keep
    /// their registers over a call that is rarely made. A thunk saves what C would not: x9 to
    /// x15 and all of v8 to v31.
    #[cfg(all(target_arch = "aarch64", not(windows)))]
    mod thunks {
        use super::{c_void, ppu_vst_coh};
        use super::{
            vm_read8, vm_read16, vm_read32, vm_read64, vm_write8, vm_write16, vm_write32,
            vm_write64,
        };

        macro_rules! thunks {
            ($($name:ident($($arg:ty),*) $(-> $ret:ty)? = $to:path;)*) => {$(
                /// The accessor of the same name.
                ///
                /// # Safety
                /// As the accessor.
                #[unsafe(no_mangle)]
                #[unsafe(naked)]
                unsafe extern "C" fn $name($(_: $arg),*) $(-> $ret)? {
                    core::arch::naked_asm!(
                        "stp x29, x30, [sp, #-464]!",
                        "mov x29, sp",
                        "stp x9, x10, [sp, #16]",
                        "stp x11, x12, [sp, #32]",
                        "stp x13, x14, [sp, #48]",
                        "str x15, [sp, #64]",
                        "stp q8, q9, [sp, #80]",
                        "stp q10, q11, [sp, #112]",
                        "stp q12, q13, [sp, #144]",
                        "stp q14, q15, [sp, #176]",
                        "stp q16, q17, [sp, #208]",
                        "stp q18, q19, [sp, #240]",
                        "stp q20, q21, [sp, #272]",
                        "stp q22, q23, [sp, #304]",
                        "stp q24, q25, [sp, #336]",
                        "stp q26, q27, [sp, #368]",
                        "stp q28, q29, [sp, #400]",
                        "stp q30, q31, [sp, #432]",
                        "bl {to}",
                        "ldp x9, x10, [sp, #16]",
                        "ldp x11, x12, [sp, #32]",
                        "ldp x13, x14, [sp, #48]",
                        "ldr x15, [sp, #64]",
                        "ldp q8, q9, [sp, #80]",
                        "ldp q10, q11, [sp, #112]",
                        "ldp q12, q13, [sp, #144]",
                        "ldp q14, q15, [sp, #176]",
                        "ldp q16, q17, [sp, #208]",
                        "ldp q18, q19, [sp, #240]",
                        "ldp q20, q21, [sp, #272]",
                        "ldp q22, q23, [sp, #304]",
                        "ldp q24, q25, [sp, #336]",
                        "ldp q26, q27, [sp, #368]",
                        "ldp q28, q29, [sp, #400]",
                        "ldp q30, q31, [sp, #432]",
                        "ldp x29, x30, [sp], #464",
                        "ret",
                        to = sym $to,
                    );
                }
            )*};
        }
        thunks! {
            ppu_slow_read8(u64) -> u8 = vm_read8;
            ppu_slow_read16(u64) -> u16 = vm_read16;
            ppu_slow_read32(u64) -> u32 = vm_read32;
            ppu_slow_read64(u64) -> u64 = vm_read64;
            ppu_slow_write8(u64, u8) = vm_write8;
            ppu_slow_write16(u64, u16) = vm_write16;
            ppu_slow_write32(u64, u32) = vm_write32;
            ppu_slow_write64(u64, u64) = vm_write64;
            ppu_slow_vst_coh(u32, *const c_void, u32) = ppu_vst_coh;
        }
    }
}

#[cfg(test)]
mod host {
    //! Line 0x14000 is an SPU's, 0x14080 a soft one, and what is asked for is kept.
    use super::PpuContext;
    use std::cell::RefCell;

    thread_local!(pub static LOG: RefCell<Vec<(&'static str, u32)>> = const { RefCell::new(Vec::new()) });

    fn log(what: &'static str, ea: u32) {
        LOG.with_borrow_mut(|l| l.push((what, ea)));
    }

    pub fn reserved(ea: u32) -> bool {
        ea & !255 == 0x1_4000
    }
    pub fn soft_store(ea: u32, at: *mut u8, bytes: &[u8]) -> bool {
        let soft = ea & 128 != 0;
        if soft {
            log("soft", ea);
            // SAFETY: the test's own memory.
            unsafe { at.copy_from_nonoverlapping(bytes.as_ptr(), bytes.len()) }
        }
        soft
    }
    pub fn ref_poll() {
        log("ref", 0);
    }
    pub const fn active() -> *mut PpuContext {
        std::ptr::null_mut()
    }
    pub fn caller() -> (u32, u32) {
        (0, active() as u32)
    }
    pub fn dump_stack() {
        log("stack", 0);
    }

    pub struct Line(());
    impl Line {
        pub fn lock() -> Self {
            log("lock", 0);
            Self(())
        }
        pub fn enter(&self, ea: u32, n: u32) {
            let _ = self;
            log("enter", ea + n);
        }
        pub fn written(&self, ea: u32) {
            let _ = self;
            log("written", ea);
        }
        pub fn soften(&self, ea: u32) {
            let _ = self;
            log("soften", ea);
        }
    }
    impl Drop for Line {
        fn drop(&mut self) {
            log("unlock", 0);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SIZE: u32 = 0x2_0000;

    /// 128 KB of guest space with GCM's page at 0x18000, and its bytes.
    fn space() -> (Space, Box<[u64]>) {
        host::LOG.take();
        let mut mem = vec![0u64; SIZE as usize / 8].into_boxed_slice();
        let base = mem.as_mut_ptr().cast();
        (
            Space {
                base,
                size: SIZE,
                gcm: 0x1_8000,
            },
            mem,
        )
    }

    fn bytes(s: &Space, ea: u32, n: usize) -> Vec<u8> {
        // SAFETY: the tests stay inside the space.
        (0..n).map(|i| unsafe { s.at(ea).add(i).read() }).collect()
    }

    #[test]
    fn values_are_big_endian_at_any_alignment() {
        let (s, _mem) = space();
        for ea in [0x1_0000, 0x1_0101, 0x1_0203, 0x1_FFF8] {
            s.write(ea, 0x0102_0304_0506_0708_u64);
            assert_eq!(bytes(&s, ea, 8), [1, 2, 3, 4, 5, 6, 7, 8], "{ea:X}");
            assert_eq!(s.read::<u64>(ea), 0x0102_0304_0506_0708);
            assert_eq!(s.read::<u32>(ea + 4), 0x0506_0708);
            assert_eq!(s.read::<u16>(ea + 1), 0x0203);
            assert_eq!(s.read::<u8>(ea + 7), 8);
            s.write(ea, 0xA1A2_A3A4_u32);
            s.write(ea + 4, 0xB1B2_u16);
            s.write(ea + 6, 0xC1_u8);
            assert_eq!(s.read::<u64>(ea), 0xA1A2_A3A4_B1B2_C108);
        }
        assert!(host::LOG.take().is_empty());
    }

    #[test]
    fn nothing_past_the_end_is_touched() {
        let (s, _mem) = space();
        s.write(SIZE - 4, u64::MAX);
        s.write(SIZE, 1_u8);
        assert_eq!(bytes(&s, SIZE - 8, 8), [0; 8]);
        assert_eq!(s.read::<u64>(SIZE - 4), 0);
        assert_eq!(s.read::<u32>(0xFFFF_FFFE), 0);
        s.write(SIZE - 4, u32::MAX);
        assert_eq!(s.read::<u32>(SIZE - 4), u32::MAX);
    }

    #[test]
    fn a_store_through_a_null_pointer_is_dropped() {
        let (s, _mem) = space();
        s.write(0xFFC, 7_u32);
        assert_eq!(s.read::<u32>(0xFFC), 0);
        // The rest of the first 64 KB is memory the host writes to.
        s.write(0x1000, 7_u32);
        assert_eq!(s.read::<u32>(0x1000), 7);
    }

    #[test]
    fn a_read_of_gcms_reference_polls_first() {
        let (s, _mem) = space();
        s.write(0x1_8008, 5_u32);
        assert_eq!(s.read::<u32>(0x1_8008), 5);
        assert_eq!(s.read::<u32>(0x1_8004), 0);
        assert_eq!(s.read::<u16>(0x1_800A), 5);
        assert_eq!(host::LOG.take(), [("ref", 0)]);
    }

    #[test]
    fn a_store_to_a_reserved_line_takes_turns_with_the_spus() {
        let (s, _mem) = space();
        s.write(0x1_4010, 0x0102_0304_u32);
        assert_eq!(
            host::LOG.take(),
            [
                ("lock", 0),
                ("enter", 0x1_4014),
                ("written", 0x1_4010),
                ("soften", 0x1_4010),
                ("unlock", 0),
            ]
        );
        s.write(0x1_4090, 0x0506_u16);
        assert_eq!(host::LOG.take(), [("soft", 0x1_4090)]);
        s.write(0x1_4100, 9_u8);
        assert!(host::LOG.take().is_empty());
        assert_eq!(s.read::<u32>(0x1_4010), 0x0102_0304);
        assert_eq!(s.read::<u16>(0x1_4090), 0x0506);
        assert_eq!(s.read::<u8>(0x1_4100), 9);
    }

    #[test]
    fn a_raw_spus_registers_are_words() {
        use std::sync::Mutex;
        static WRITTEN: Mutex<Vec<(u32, u32)>> = Mutex::new(Vec::new());
        install_raw_spus(RawSpus {
            read: |ea| 0x1122_3344 + (ea & 4),
            write: |ea, v| WRITTEN.lock().unwrap().push((ea, v)),
        });
        let (s, _mem) = space();
        let ea = 0xE014_4000;
        assert_eq!(s.read::<u32>(ea), 0x1122_3344);
        assert_eq!(s.read::<u64>(ea), 0x1122_3344_1122_3348);
        assert_eq!((s.read::<u16>(ea), s.read::<u16>(ea + 2)), (0x1122, 0x3344));
        assert_eq!(
            [0, 1, 2, 3].map(|i| s.read::<u8>(ea + i)),
            [0x11, 0x22, 0x33, 0x44]
        );
        s.write(ea, 0xAABB_u16);
        s.write(ea + 2, 0xAABB_u16);
        s.write(ea + 1, 0xCC_u8);
        s.write(ea, 0x0102_0304_0506_0708_u64);
        assert_eq!(
            *WRITTEN.lock().unwrap(),
            [
                (ea, 0xAABB_0000),
                (ea, 0xAABB),
                (ea, 0x00CC_0000),
                (ea, 0x0102_0304),
                (ea + 4, 0x0506_0708),
            ]
        );
        // The local store is memory, and so past this space's end; so is a sixth SPU's window.
        assert!(!is_register(0xE013_FFFF) && is_register(0xE014_0000));
        assert!(is_register(0xE04F_FFFF) && !is_register(0xE054_0000));
    }

    #[test]
    fn a_span_is_ordinary_memory_only() {
        let (s, _mem) = space();
        let ok = |ea, n, write| s.span(ea, n, write).is_some();
        assert!(ok(0x1_0000, 0x4000, true) && !ok(0x1_0000, 0x4001, true));
        assert!(ok(0x1_0000, 0x4100, false));
        assert!(!ok(0x1_0000, 0, false) && !ok(0xFFFF, 1, false));
        assert!(!ok(0x1_8FFF, 1, false) && ok(0x1_9000, 0x7000, false));
        assert!(!ok(0x1_9000, 0x7001, false));
    }

    #[test]
    fn the_lifted_codes_window() {
        assert_eq!(window(0, 0x2000_2000, false), 0xDFFF_0000);
        assert_eq!(window(0xF000_0000, 0xE010_2000, true), 0xDFFF_0000);
        assert_eq!(window(0x1000_0000, 0x2000_2000, true), 0x0FFF_0000);
        assert_eq!(window(0, 0x2000_2000, true), 0x1FFF_2000);
        assert_eq!(window(0, 0xF800, true), 0);
    }
}

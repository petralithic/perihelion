//! Big-endian guest memory access for the SPURS HLE functions, by guest address.
//!
//! The HLE entry points take guest addresses in pointer-sized arguments (the C prototypes'
//! pointers carry the guest EA, as `GUEST_PTR` expects); only the low 32 bits are an address.
//!
//! Three kinds of access:
//!
//! - raw reads and writes ([`read`], [`write`], [`r8`] ... [`raw_w32`]): plain copies, for
//!   fields nothing else races and for use inside [`line_locked`];
//! - stores ([`st8`] ... [`st64`], [`store`], [`fill`]): the port's coherent stores, which break
//!   SPU reservations and PPU reservations on the bytes they touch, as the C libraries' inline
//!   `vm_write*` did;
//! - [`line_locked`]: a read-modify-write of a line an SPU updates with GETLLAR/PUTLLC, under the
//!   lock-line lock, raising a lost-reservation on the line at the end.
//!
//! A test build maps 1 MiB of guest memory per test thread instead, and the lock and the
//! notifications do nothing.

/// A guest address from a pointer-sized argument; `None` for null.
pub fn ea(a: u32) -> Option<u32> {
    (a != 0).then_some(a)
}

#[cfg(not(test))]
fn host(ea: u32) -> *mut u8 {
    crate::vm::base().wrapping_add(ea as usize)
}

#[cfg(test)]
pub const TEST_SIZE: u32 = 1 << 20;

#[cfg(test)]
fn host(ea: u32) -> *mut u8 {
    thread_local! {
        static MEM: *mut u8 = Box::leak(vec![0u8; TEST_SIZE as usize].into_boxed_slice()).as_mut_ptr();
    }
    MEM.with(|m| m.wrapping_add((ea & (TEST_SIZE - 1)) as usize))
}

/// Clears this test thread's guest memory.
#[cfg(test)]
pub fn reset() {
    fill_raw(0, 0, TEST_SIZE);
}

/// A host pointer to guest `ea`, for the C calls that take one.
pub fn ptr(ea: u32) -> *mut u8 {
    host(ea)
}

/// Copies `out.len()` bytes from guest `ea`.
pub fn read(ea: u32, out: &mut [u8]) {
    // SAFETY: the guest space is mapped before any HLE call runs and spans every 32-bit
    // address (a test thread's buffer, masked, in tests); the copy is byte-wise, so alignment
    // doesn't matter. The guest may race these bytes, as it would on hardware.
    unsafe { std::ptr::copy_nonoverlapping(host(ea), out.as_mut_ptr(), out.len()) }
}

/// `len` bytes at guest `ea`.
pub fn bytes(ea: u32, len: u32) -> Vec<u8> {
    let mut v = vec![0; len as usize];
    read(ea, &mut v);
    v
}

/// Copies `data` to guest `ea`, raw.
pub fn write(ea: u32, data: &[u8]) {
    // SAFETY: as `read`.
    unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), host(ea), data.len()) }
}

fn fill_raw(ea: u32, v: u8, len: u32) {
    // SAFETY: as `read`.
    unsafe { std::ptr::write_bytes(host(ea), v, len as usize) }
}

fn arr<const N: usize>(ea: u32) -> [u8; N] {
    let mut b = [0; N];
    read(ea, &mut b);
    b
}

pub fn r8(ea: u32) -> u8 {
    arr::<1>(ea)[0]
}
pub fn r16(ea: u32) -> u16 {
    u16::from_be_bytes(arr(ea))
}
pub fn r32(ea: u32) -> u32 {
    u32::from_be_bytes(arr(ea))
}
pub fn r64(ea: u32) -> u64 {
    u64::from_be_bytes(arr(ea))
}
/// Kept for the callers that predate [`r32`].
pub fn read32(ea: u32) -> u32 {
    r32(ea)
}
/// A raw big-endian store (no coherence work).
pub fn write32(ea: u32, v: u32) {
    write(ea, &v.to_be_bytes());
}
pub fn raw_w8(ea: u32, v: u8) {
    write(ea, &[v]);
}
pub fn raw_w16(ea: u32, v: u16) {
    write(ea, &v.to_be_bytes());
}
pub fn raw_w32(ea: u32, v: u32) {
    write(ea, &v.to_be_bytes());
}

/// Atomically decrements the big-endian word at `ea` (4-aligned); the new value.
pub fn dec32(ea: u32) -> u32 {
    // SAFETY: as `read`; `ea` is 4-aligned (callers mask it) and the guest space outlives
    // every HLE call, so the word may be viewed as an atomic shared with the guest.
    let a = unsafe { &*host(ea & !3).cast::<std::sync::atomic::AtomicU32>() };
    let old = a
        .try_update(
            std::sync::atomic::Ordering::SeqCst,
            std::sync::atomic::Ordering::SeqCst,
            |w| Some(u32::from_be(w).wrapping_sub(1).to_be()),
        )
        .unwrap_or_else(|w| w);
    u32::from_be(old).wrapping_sub(1)
}

/// The guest bytes `[ea, ea + len)` as a mutable slice, for writers that fill memory in
/// place (an inflate into its destination).
///
/// # Safety
/// No other Rust reference to those bytes may live while the slice does; the guest may still
/// race them, as hardware would.
pub unsafe fn slice_mut<'a>(ea: u32, len: u32) -> &'a mut [u8] {
    // SAFETY: the caller's; the range is mapped (see `read`).
    unsafe { std::slice::from_raw_parts_mut(host(ea), len as usize) }
}

/// The guest bytes `[ea, ea + len)`.
///
/// # Safety
/// As [`slice_mut`]: no Rust writer to those bytes may live while the slice does.
pub unsafe fn slice<'a>(ea: u32, len: u32) -> &'a [u8] {
    // SAFETY: the caller's; the range is mapped (see `read`).
    unsafe { std::slice::from_raw_parts(host(ea), len as usize) }
}

#[cfg(not(test))]
mod c {
    unsafe extern "C" {
        // ppu_loader.cpp: the guest stores with the coherency, write-watch and reservation work.
        pub fn vm_write8(a: u64, v: u8);
        pub fn vm_write16(a: u64, v: u16);
        pub fn vm_write32(a: u64, v: u32);
        pub fn vm_write64(a: u64, v: u64);
        // spu_coherency.c.
        pub fn spu_lockline_lock();
        pub fn spu_lockline_unlock();
        pub fn spu_coh_soft_enter_impl(ea: u32, n: u32);
        pub fn spu_coh_is_reserved(ea: u32) -> i32;
        pub fn spu_coh_notify_write(ea: u32);
        /// `spu_coh_bitmap.h`: a bit per line an SPU has reserved, null before the first.
        pub static g_spu_coh_bits: *const u8;
    }
}

macro_rules! store {
    ($name:ident, $t:ty, $c:ident) => {
        /// A coherent big-endian store.
        pub fn $name(ea: u32, v: $t) {
            #[cfg(not(test))]
            // SAFETY: the port's out-of-line store; it checks the address.
            unsafe {
                c::$c(u64::from(ea), v)
            }
            #[cfg(test)]
            write(ea, &v.to_be_bytes());
        }
    };
}
store!(st8, u8, vm_write8);
store!(st16, u16, vm_write16);
store!(st32, u32, vm_write32);
store!(st64, u64, vm_write64);

/// The 128-byte lines `[ea, ea + len)` touches.
#[cfg(not(test))]
fn lines(ea: u32, len: u32) -> impl Iterator<Item = u32> {
    let first = ea & !127;
    let last = ea.wrapping_add(len.saturating_sub(1)) & !127;
    (first..=last).step_by(128)
}

#[cfg(not(test))]
fn line_marked(line: u32) -> bool {
    // SAFETY: a pointer the coherence layer publishes once and never moves; the bitmap spans
    // the 32-bit space, a bit per line.
    unsafe {
        let bits = std::ptr::read_volatile(&raw const c::g_spu_coh_bits);
        !bits.is_null() && *bits.add((line >> 10) as usize) >> ((line >> 7) & 7) & 1 != 0
    }
}

/// A block store (`vm_memcpy_to` / `vm_memset`): `f` fills the bytes, under the lock-line lock
/// with every reserved line notified when an SPU has marked any of them.
fn block(ea: u32, len: u32, f: impl FnOnce()) {
    if len == 0 {
        return;
    }
    #[cfg(test)]
    let _ = ea;
    #[cfg(not(test))]
    if lines(ea, len).any(line_marked) {
        // SAFETY: the lock pairs with the unlock below; the soft lines among the bytes are
        // shut out for the copy, and the notifications run under the lock as they expect.
        unsafe {
            c::spu_lockline_lock();
            c::spu_coh_soft_enter_impl(ea, len);
            f();
            for l in lines(ea, len) {
                if c::spu_coh_is_reserved(l) != 0 {
                    c::spu_coh_notify_write(l);
                }
            }
            c::spu_lockline_unlock();
        }
        return;
    }
    f();
}

/// Copies `data` to guest `ea` as one coherent block store.
pub fn store(ea: u32, data: &[u8]) {
    let len = u32::try_from(data.len()).unwrap_or(u32::MAX);
    block(ea, len, || write(ea, data));
}

/// Whether an SPU has ever reserved a line of `[ea, ea + len)`: a store there goes through
/// [`copy`]. Looks at 64 lines at a time.
#[cfg(not(test))]
pub fn marked(ea: u32, len: u32) -> bool {
    // SAFETY: as in `line_marked`.
    let bits = unsafe { std::ptr::read_volatile(&raw const c::g_spu_coh_bits) };
    if bits.is_null() || len == 0 {
        return false;
    }
    let (first, last) = (ea >> 7, ea.saturating_add(len - 1) >> 7);
    (first >> 6..=last >> 6).any(|w| {
        // SAFETY: as in `line_marked`; these eight bytes hold the bits of 64 lines.
        let word = unsafe { bits.cast::<[u8; 8]>().add(w as usize).read_volatile() };
        let mut word = u64::from_le_bytes(word);
        if w == first >> 6 {
            word &= u64::MAX << (first & 63);
        }
        if w == last >> 6 {
            word &= u64::MAX >> (63 - (last & 63));
        }
        word != 0
    })
}

/// `memmove` in guest space, as coherent stores. An SPU's lock-line commands wait while a
/// reserved line is stored to, so a long copy lets them in every 4 KB.
///
/// # Safety
/// `src` and `dst` are `len` bytes each, `dst` guest memory at `ea`.
#[cfg(not(test))]
pub unsafe fn copy(ea: u32, dst: *mut u8, src: *const u8, len: u32) {
    const PIECE: u32 = 4096;
    if !marked(ea, len) {
        // SAFETY: the caller's contract.
        unsafe { std::ptr::copy(src, dst, len as usize) };
        return;
    }
    let from = src.addr().wrapping_sub(crate::vm::base().addr());
    let from = u32::try_from(from).ok();
    let piece = |at: u32| {
        let n = PIECE.min(len - at);
        block(ea + at, n, || {
            // SAFETY: the caller's contract, `at + n` at most `len`; the lock is held when the
            // piece has a reserved line, and the source's soft lines are shut out with it.
            unsafe {
                if let Some(from) = from.filter(|_| marked(ea + at, n)) {
                    c::spu_coh_soft_enter_impl(from.wrapping_add(at), n);
                }
                std::ptr::copy(src.add(at as usize), dst.add(at as usize), n as usize);
            }
        });
    };
    let pieces = (0..len).step_by(PIECE as usize);
    // In the order that never overwrites what a later piece reads.
    if dst.cast_const() <= src {
        pieces.for_each(piece);
    } else {
        pieces.rev().for_each(piece);
    }
}

/// Sets `len` guest bytes at `ea` to `v`, as one coherent block store.
pub fn fill(ea: u32, v: u8, len: u32) {
    block(ea, len, || fill_raw(ea, v, len));
}

/// Runs `f` with the lock-line lock held and every soft line shut out, then raises a
/// lost-reservation on `ea`'s line if an SPU holds one (`ef_line_end`). Inside, use the raw
/// accessors: the coherent stores take the same lock, which is not recursive.
pub fn line_locked<R>(ea: u32, f: impl FnOnce() -> R) -> R {
    #[cfg(not(test))]
    // SAFETY: paired with the unlock below.
    unsafe {
        c::spu_lockline_lock();
        c::spu_coh_soft_enter_impl(0, 0);
    }
    let r = f();
    #[cfg(not(test))]
    // SAFETY: under the lock taken above.
    unsafe {
        if c::spu_coh_is_reserved(ea & !127) != 0 {
            c::spu_coh_notify_write(ea & !127);
        }
        c::spu_lockline_unlock();
    }
    #[cfg(test)]
    let _ = ea;
    r
}

/// Runs `f` under the lock-line lock alone (the coherence watch list's lock).
pub fn lockline<R>(f: impl FnOnce() -> R) -> R {
    #[cfg(not(test))]
    // SAFETY: paired with the unlock below.
    unsafe {
        c::spu_lockline_lock();
    }
    let r = f();
    #[cfg(not(test))]
    // SAFETY: under the lock taken above.
    unsafe {
        c::spu_lockline_unlock();
    }
    r
}

/// Whether `ea..ea + len` lies inside the loader's guest bound (`spurs_guest_range_valid`).
pub fn range_valid(ea: u32, len: u32) -> bool {
    #[cfg(not(test))]
    let size = crate::vm::size();
    #[cfg(test)]
    let size = TEST_SIZE;
    let size = if size == 0 {
        u64::from(u32::MAX) + 1
    } else {
        u64::from(size)
    };
    ea != 0 && u64::from(ea) + u64::from(len) <= size
}

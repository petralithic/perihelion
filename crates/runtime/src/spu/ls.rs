//! An SPU's 256 KiB local store, held in SPU (big-endian) byte order, and the MFC commands
//! a native kernel issues against it.

use std::marker::PhantomData;

use super::Q;

pub const LS_SIZE: usize = 0x4_0000;
const MASK: u32 = (LS_SIZE as u32) - 1;

/// A view of one SPU's local store. Addresses wrap at 256 KiB like the SPU's; quadword
/// accesses ignore the low four bits like lqd/stqd.
///
/// It holds a raw pointer rather than a `&mut`: the runtime's DMA engine writes the same
/// bytes during every [`Mfc`] call a kernel makes, which a unique borrow would rule out.
pub struct Ls<'a> {
    p: *mut u8,
    _b: PhantomData<&'a mut [u8; LS_SIZE]>,
}

impl<'a> Ls<'a> {
    pub fn new(b: &'a mut [u8; LS_SIZE]) -> Self {
        Self {
            p: b.as_mut_ptr(),
            _b: PhantomData,
        }
    }

    /// # Safety
    /// `p` points to a local store of [`LS_SIZE`] bytes that only this thread (this view,
    /// and the DMA it issues) touches while the view lives.
    pub unsafe fn from_ptr(p: *mut u8) -> Self {
        Self { p, _b: PhantomData }
    }

    pub fn as_ptr(&self) -> *const u8 {
        self.p
    }

    /// A copy of the whole local store.
    pub fn snapshot(&self) -> Box<[u8; LS_SIZE]> {
        let mut b: Box<[u8; LS_SIZE]> = vec![0u8; LS_SIZE].into_boxed_slice().try_into().unwrap();
        // SAFETY: LS_SIZE bytes behind `p` (the constructors' contract).
        unsafe { std::ptr::copy_nonoverlapping(self.p, b.as_mut_ptr(), LS_SIZE) };
        b
    }

    /// `n` bytes from `a` (wrapping at the end of the store is cut short).
    pub fn bytes_at(&self, a: u32, n: usize) -> Vec<u8> {
        let a = (a & MASK) as usize;
        let n = n.min(LS_SIZE - a);
        // SAFETY: inside the store.
        unsafe { std::slice::from_raw_parts(self.p.add(a), n) }.to_vec()
    }

    #[inline(always)]
    fn read4(&self, a: usize) -> u32 {
        // SAFETY: callers mask `a` to a 4-aligned offset inside the store.
        u32::from_be_bytes(unsafe { self.p.add(a).cast::<[u8; 4]>().read() })
    }

    #[inline(always)]
    fn write4(&mut self, a: usize, v: u32) {
        // SAFETY: as for read4.
        unsafe { self.p.add(a).cast::<[u8; 4]>().write(v.to_be_bytes()) }
    }

    #[inline(always)]
    pub fn q(&self, a: u32) -> Q {
        let a = (a & MASK & !15) as usize;
        Q([
            self.read4(a),
            self.read4(a + 4),
            self.read4(a + 8),
            self.read4(a + 12),
        ])
    }

    #[inline(always)]
    pub fn set_q(&mut self, a: u32, v: Q) {
        let a = (a & MASK & !15) as usize;
        for (i, w) in v.0.into_iter().enumerate() {
            self.write4(a + 4 * i, w);
        }
    }

    /// The word at a 4-aligned address (the low two bits are ignored).
    #[inline(always)]
    pub fn w(&self, a: u32) -> u32 {
        self.read4((a & MASK & !3) as usize)
    }

    #[inline(always)]
    pub fn set_w(&mut self, a: u32, v: u32) {
        self.write4((a & MASK & !3) as usize, v);
    }

    /// The halfword at a 2-aligned address.
    #[inline(always)]
    pub fn h(&self, a: u32) -> u16 {
        let a = (a & MASK & !1) as usize;
        // SAFETY: inside the store.
        u16::from_be_bytes(unsafe { self.p.add(a).cast::<[u8; 2]>().read() })
    }
}

/// MFC command opcodes.
pub mod cmd {
    pub const PUT: u32 = 0x20;
    pub const GET: u32 = 0x40;
    pub const GETL: u32 = 0x44;
}

/// Main memory that a job reads where it is, in place of a copy in local store. Other threads can
/// write it, so it is a pointer and not a slice: whoever reads it has a reason to know they don't.
#[derive(Clone, Copy, Debug)]
pub struct View {
    p: *const u8,
    len: u32,
}

impl View {
    /// # Safety
    /// `p` is readable for `len` bytes for as long as the view is used.
    #[must_use]
    pub const unsafe fn new(p: *const u8, len: u32) -> Self {
        Self { p, len }
    }
    #[must_use]
    pub const fn as_ptr(self) -> *const u8 {
        self.p
    }
    #[must_use]
    pub const fn len(self) -> u32 {
        self.len
    }
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.len == 0
    }
    /// Asks for up to `most` bytes of it from the start, to have them near when they are read: what
    /// the MFC's transfer did beside the SPU's work. Reads nothing and never faults.
    #[inline]
    pub fn fetch(self, most: u32) {
        /// A cache line: Apple's are twice everyone else's.
        const LINE: usize = if cfg!(target_vendor = "apple") {
            128
        } else {
            64
        };
        for at in (0..self.len.min(most) as usize).step_by(LINE) {
            super::mfc::prefetch(self.p.wrapping_add(at));
        }
    }
    /// The view from `at` on, empty past its end.
    #[must_use]
    pub const fn from(self, at: u32) -> Self {
        let at = if at < self.len { at } else { self.len };
        Self {
            p: self.p.wrapping_add(at as usize),
            len: self.len - at,
        }
    }
}

/// The SPU's MFC as a native kernel drives it: each call is the channel writes compiled SPU
/// code makes (LSA, EAL, size, tag, command; EAH left as it is), so the runtime's DMA engine
/// does exactly what it would for the lifted code. `ls` is the kernel's view of the local
/// store, for a recording or test implementation to read a PUT's bytes from.
pub trait Mfc {
    fn dma(&mut self, ls: &Ls, lsa: u32, eal: u32, size: u32, tag: u32, cmd: u32);
    /// Write the tag mask, request "all" completion and read the tag status.
    fn wait_all(&mut self, mask: u32);
    /// `[ea, ea + size)` of main memory to read in place of a GET, for a job that knows nothing
    /// writes it until the job is done with it. None: make the GET.
    fn view(&mut self, _ls: &Ls, _ea: u32, _size: u32) -> Option<View> {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn big_endian_and_masked() {
        let mut b: Box<[u8; LS_SIZE]> = vec![0u8; LS_SIZE].into_boxed_slice().try_into().unwrap();
        let mut ls = Ls::new(&mut b);
        ls.set_q(0x1235, Q([1, 2, 3, 0xA1B2_C3D4]));
        assert_eq!(ls.q(0x1230), Q([1, 2, 3, 0xA1B2_C3D4]));
        assert_eq!(ls.w(0x123E), 0xA1B2_C3D4);
        assert_eq!(ls.h(0x123C), 0xA1B2);
        ls.set_w(0x4_0004, 7); // wraps to 4
        assert_eq!(ls.w(4), 7);
        assert_eq!(ls.bytes_at(0x123C, 2), [0xA1, 0xB2]);
        assert_eq!(b[0x123C], 0xA1);
    }
}

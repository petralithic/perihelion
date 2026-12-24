//! PPU fastmem: lifted guest loads and stores with no range test.
//!
//! On arm64 hosts the lifted PPU code reads and writes guest memory through a second view of
//! the 4 GiB guest arena at a fixed address (`PPU_FASTMEM_BASE`, an immediate in the lifted
//! code). In that view everything that is not ordinary memory is `PROT_NONE`, so an access
//! there faults. The fault handler (ps3recomp's `runtime/ppu/ppu_loader.cpp`) hands the
//! signal context to [`emulate`], which decodes the faulting load or store, performs it
//! through the runtime's `vm_read*` / `vm_write*` (the inline range test's old slow path),
//! writes back the destination register and steps past the instruction.
//!
//! [`decode`] is plain bit work and is tested on every host. The signal context differs by
//! OS: Darwin's `__darwin_mcontext64` and Linux's `mcontext_t` (Android included), whose
//! vector registers sit in a `fpsimd_context` record in `__reserved`.

/// How a load or store forms its address.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Addr {
    /// Base plus an unsigned offset, already scaled.
    Imm(u64),
    /// Base plus a register, extended (`option`: UXTW 2, LSL/UXTX 3, SXTW 6, SXTX 7) and
    /// shifted left by `shift`.
    Reg { rm: u8, option: u8, shift: u8 },
    /// Base plus a signed 9-bit offset, no writeback (LDUR/STUR).
    Unscaled(i64),
    /// Address is the base, then the base becomes base plus the offset.
    Post(i64),
    /// Address is base plus the offset, and the base becomes that address.
    Pre(i64),
}

/// A single-register load or store the handler can perform.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Access {
    /// Bytes moved: 1, 2, 4 or 8.
    pub n: u8,
    pub load: bool,
    /// A sign-extending load's result width (32 or 64), or 0.
    pub sext: u8,
    /// A SIMD and floating-point register (b, h, s, d) instead of a general one.
    pub simd: bool,
    pub rt: u8,
    pub rn: u8,
    pub addr: Addr,
}

/// Decodes `insn` when it is a single-register load or store (immediate, register-offset or
/// 9-bit forms) of at most 8 bytes, the forms the lifted scalar accessors compile to. Anything
/// else is `None`: pairs, exclusives, atomics, literals, prefetches, unprivileged forms and
/// q-register accesses.
pub fn decode(insn: u32) -> Option<Access> {
    // load/store register: bits 29:27 = 111, bit 25 = 0 for the single-register forms
    if (insn >> 27) & 7 != 7 || (insn >> 25) & 1 != 0 {
        return None;
    }
    let size = (insn >> 30) & 3;
    let simd = (insn >> 26) & 1 != 0;
    let opc = (insn >> 22) & 3;
    let rt = (insn & 31) as u8;
    let rn = ((insn >> 5) & 31) as u8;
    let scale = if simd && opc >= 2 { 4 } else { size };
    let addr = if (insn >> 24) & 3 == 1 {
        Addr::Imm(u64::from((insn >> 10) & 0xFFF) << scale)
    } else if (insn >> 21) & 1 != 0 {
        if (insn >> 10) & 3 != 2 {
            return None;
        }
        let option = ((insn >> 13) & 7) as u8;
        if !matches!(option, 2 | 3 | 6 | 7) {
            return None;
        }
        let shift = if (insn >> 12) & 1 != 0 {
            scale as u8
        } else {
            0
        };
        Addr::Reg {
            rm: ((insn >> 16) & 31) as u8,
            option,
            shift,
        }
    } else {
        let imm9 = i64::from(((insn << 11) as i32) >> 23);
        match (insn >> 10) & 3 {
            0 => Addr::Unscaled(imm9),
            1 => Addr::Post(imm9),
            3 => Addr::Pre(imm9),
            _ => return None, // unprivileged forms
        }
    };
    let (n, load, sext) = if simd {
        if opc >= 2 && size == 0 {
            return None; // q registers: the lifted scalar accessors never use them
        }
        (1u8 << size, opc & 1 != 0, 0)
    } else {
        match opc {
            0 => (1u8 << size, false, 0),
            1 => (1u8 << size, true, 0),
            _ if size == 3 => return None, // prefetch
            _ => (1u8 << size, true, if opc == 2 { 64 } else { 32 }),
        }
    };
    Some(Access {
        n,
        load,
        sext,
        simd,
        rt,
        rn,
        addr,
    })
}

/// Register `option` extension and shift, as the register-offset forms apply them.
fn extend(v: u64, option: u8, shift: u8) -> u64 {
    let v = match option {
        2 => u64::from(v as u32),
        6 => v as u32 as i32 as i64 as u64,
        _ => v, // 3 (LSL/UXTX) and 7 (SXTX)
    };
    v << shift
}

/// The registers of a faulted thread.
pub trait Regs {
    /// General register `r` (0 to 30); 31 reads as the stack pointer when `sp`, else zero.
    fn x(&self, r: u8, sp: bool) -> u64;
    /// Writes general register `r`; 31 writes the stack pointer when `sp`, else nothing.
    fn set_x(&mut self, r: u8, v: u64, sp: bool);
    fn pc(&self) -> u64;
    fn set_pc(&mut self, v: u64);
    /// Vector register `r`, all 16 bytes, or `None` when the context doesn't carry them.
    fn v(&mut self, r: u8) -> Option<&mut [u8; 16]>;
}

/// The guest-memory accessors, under the runtime's byte order: `vm_read*` return the guest's
/// big-endian value, `vm_write*` take one. Index by log2 of the size.
#[repr(C)]
pub struct MemOps {
    pub read: [unsafe extern "C" fn(u32) -> u64; 4],
    pub write: [unsafe extern "C" fn(u32, u64); 4],
}

/// The view's size: 4 GiB of guest space and a 64 KiB guard after it.
pub const VIEW_SIZE: u64 = 0x1_0000_0000 + GUARD;

/// The guard on each side of the view. The lifter addresses `base + displacement` as the
/// zero-extended base plus a constant of at most 16 bits, so a sum that wraps at 32 bits lands
/// in one of them, faults, and is performed at the wrapped address.
pub const GUARD: u64 = 0x1_0000;

/// Performs the faulting access `insn` of a thread stopped with `regs`, when it is a lifted
/// guest access into the view at `view` that explains the fault at `far`. Returns `false`,
/// changing nothing, for any other fault.
///
/// # Safety
///
/// `mem`'s functions must accept any 32-bit guest address.
pub unsafe fn emulate<R: Regs>(regs: &mut R, insn: u32, far: u64, view: u64, mem: &MemOps) -> bool {
    let Some(a) = decode(insn) else { return false };
    let base = regs.x(a.rn, true);
    let (ea, wb) = match a.addr {
        Addr::Imm(off) => (base.wrapping_add(off), None),
        Addr::Reg { rm, option, shift } => (
            base.wrapping_add(extend(regs.x(rm, false), option, shift)),
            None,
        ),
        Addr::Unscaled(i) => (base.wrapping_add(i as u64), None),
        Addr::Post(i) => (base, Some(base.wrapping_add(i as u64))),
        Addr::Pre(i) => {
            let ea = base.wrapping_add(i as u64);
            (ea, Some(ea))
        }
    };
    if ea.wrapping_sub(view).wrapping_add(GUARD) >= GUARD + VIEW_SIZE {
        return false; // not a view access
    }
    if far < ea || far - ea >= 16 {
        return false; // the decode must explain the fault
    }
    if a.simd && regs.v(a.rt).is_none() {
        return false; // no vector registers in the context: leave the fault alone
    }
    let g = ea.wrapping_sub(view) as u32;
    let lg = a.n.trailing_zeros() as usize;
    let n = usize::from(a.n);
    if a.load {
        // SAFETY: the caller's contract for `mem`.
        let v = unsafe { (mem.read[lg])(g) };
        // the bytes as the host load would have seen them
        let raw = match a.n {
            1 => v & 0xFF,
            2 => u64::from((v as u16).swap_bytes()),
            4 => u64::from((v as u32).swap_bytes()),
            _ => v.swap_bytes(),
        };
        if a.simd {
            if let Some(q) = regs.v(a.rt) {
                *q = [0; 16];
                q[..n].copy_from_slice(&raw.to_le_bytes()[..n]);
            }
        } else {
            let raw = match a.sext {
                0 => raw,
                s => {
                    let x = match a.n {
                        1 => raw as u8 as i8 as i64,
                        2 => raw as u16 as i16 as i64,
                        _ => raw as u32 as i32 as i64,
                    };
                    if s == 32 {
                        u64::from(x as u32)
                    } else {
                        x as u64
                    }
                }
            };
            regs.set_x(a.rt, raw, false);
        }
    } else {
        let raw = if a.simd {
            let mut b = [0u8; 8];
            if let Some(q) = regs.v(a.rt) {
                b[..n].copy_from_slice(&q[..n]);
            }
            u64::from_le_bytes(b)
        } else {
            regs.x(a.rt, false)
        };
        let v = match a.n {
            1 => raw & 0xFF,
            2 => u64::from((raw as u16).swap_bytes()),
            4 => u64::from((raw as u32).swap_bytes()),
            _ => raw.swap_bytes(),
        };
        // SAFETY: the caller's contract for `mem`.
        unsafe { (mem.write[lg])(g, v) };
    }
    if let Some(v) = wb {
        regs.set_x(a.rn, v, true);
    }
    regs.set_pc(regs.pc().wrapping_add(4));
    true
}

/// The signal context of a faulted thread, as each OS lays it out.
#[cfg(all(
    target_arch = "aarch64",
    any(target_vendor = "apple", target_os = "linux", target_os = "android")
))]
pub mod context {
    use super::Regs;

    /// A thread's registers inside a `ucontext_t` a signal handler was given.
    pub struct Uc(pub *mut libc::ucontext_t);

    #[cfg(target_vendor = "apple")]
    impl Uc {
        fn ss(&self) -> &libc::__darwin_arm_thread_state64 {
            // SAFETY: `Uc` holds the live context of the faulted thread.
            unsafe { &(*(*self.0).uc_mcontext).__ss }
        }
        fn ss_mut(&mut self) -> &mut libc::__darwin_arm_thread_state64 {
            // SAFETY: as `ss`.
            unsafe { &mut (*(*self.0).uc_mcontext).__ss }
        }
    }

    #[cfg(target_vendor = "apple")]
    impl Regs for Uc {
        fn x(&self, r: u8, sp: bool) -> u64 {
            let ss = self.ss();
            match r {
                31 => {
                    if sp {
                        ss.__sp
                    } else {
                        0
                    }
                }
                30 => ss.__lr,
                29 => ss.__fp,
                r => ss.__x[usize::from(r)],
            }
        }
        fn set_x(&mut self, r: u8, v: u64, sp: bool) {
            let ss = self.ss_mut();
            match r {
                31 => {
                    if sp {
                        ss.__sp = v
                    }
                }
                30 => ss.__lr = v,
                29 => ss.__fp = v,
                r => ss.__x[usize::from(r)] = v,
            }
        }
        fn pc(&self) -> u64 {
            self.ss().__pc
        }
        fn set_pc(&mut self, v: u64) {
            self.ss_mut().__pc = v;
        }
        fn v(&mut self, r: u8) -> Option<&mut [u8; 16]> {
            // SAFETY: as `ss`; a u128 register is 16 bytes, aligned at least as much as u8s.
            Some(unsafe {
                &mut *(&raw mut (*(*self.0).uc_mcontext).__ns.__v[usize::from(r & 31)])
                    .cast::<[u8; 16]>()
            })
        }
    }

    /// The Linux kernel's `fpsimd_context` record tag (`FPSIMD_MAGIC`, asm/sigcontext.h).
    #[cfg(not(target_vendor = "apple"))]
    const FPSIMD_MAGIC: u32 = 0x4650_8001;

    #[cfg(not(target_vendor = "apple"))]
    impl Uc {
        fn mc(&self) -> &libc::mcontext_t {
            // SAFETY: `Uc` holds the live context of the faulted thread.
            unsafe { &(*self.0).uc_mcontext }
        }
        fn mc_mut(&mut self) -> &mut libc::mcontext_t {
            // SAFETY: as `mc`.
            unsafe { &mut (*self.0).uc_mcontext }
        }
        /// The vector registers: `fpsimd_context.vregs`, found by walking the records in
        /// `__reserved` (8-byte header: magic, size), which follows `pstate` 16-aligned.
        fn vregs(&self) -> Option<*mut [u8; 16]> {
            // SAFETY: as `mc`; only read here, the register is returned as a pointer.
            let mc: *mut libc::mcontext_t = unsafe { &raw mut (*self.0).uc_mcontext };
            let start = (std::mem::offset_of!(libc::mcontext_t, pstate) + 8).next_multiple_of(16);
            let end = size_of::<libc::mcontext_t>();
            let mut off = start;
            while off + 8 <= end {
                // SAFETY: inside the mcontext, at a record header the kernel wrote.
                let (magic, size) = unsafe {
                    let p = mc.cast::<u8>().add(off).cast::<u32>();
                    (p.read(), p.add(1).read())
                };
                if magic == FPSIMD_MAGIC {
                    // head (8), fpsr (4), fpcr (4), then 32 registers of 16 bytes
                    // SAFETY: the record is that long; the kernel aligns it to 16.
                    return Some(unsafe { mc.cast::<u8>().add(off + 16).cast::<[u8; 16]>() });
                }
                if magic == 0 || size < 8 {
                    return None;
                }
                off += size as usize;
            }
            None
        }
    }

    #[cfg(not(target_vendor = "apple"))]
    impl Regs for Uc {
        fn x(&self, r: u8, sp: bool) -> u64 {
            let mc = self.mc();
            match r {
                31 => {
                    if sp {
                        mc.sp
                    } else {
                        0
                    }
                }
                r => mc.regs[usize::from(r)],
            }
        }
        fn set_x(&mut self, r: u8, v: u64, sp: bool) {
            let mc = self.mc_mut();
            match r {
                31 => {
                    if sp {
                        mc.sp = v
                    }
                }
                r => mc.regs[usize::from(r)] = v,
            }
        }
        fn pc(&self) -> u64 {
            self.mc().pc
        }
        fn set_pc(&mut self, v: u64) {
            self.mc_mut().pc = v;
        }
        fn v(&mut self, r: u8) -> Option<&mut [u8; 16]> {
            // SAFETY: `vregs` found the record; `r` < 32.
            self.vregs()
                .map(|p| unsafe { &mut *p.add(usize::from(r & 31)) })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decodes_the_forms() {
        // ldr w1, [x2, #8]
        assert_eq!(
            decode(0xB940_0841),
            Some(Access {
                n: 4,
                load: true,
                sext: 0,
                simd: false,
                rt: 1,
                rn: 2,
                addr: Addr::Imm(8)
            })
        );
        // ldrsh x3, [x4]
        assert_eq!(decode(0x7980_0083).map(|a| (a.n, a.sext)), Some((2, 64)));
        // ldrsb w5, [x6, x7]
        assert_eq!(
            decode(0x38E7_68C5).map(|a| (a.n, a.sext, a.addr)),
            Some((
                1,
                32,
                Addr::Reg {
                    rm: 7,
                    option: 3,
                    shift: 0
                }
            ))
        );
        // str x0, [x1, w2, uxtw #3]
        assert_eq!(
            decode(0xF822_5820).map(|a| (a.load, a.addr)),
            Some((
                false,
                Addr::Reg {
                    rm: 2,
                    option: 2,
                    shift: 3
                }
            ))
        );
        // ldr d0, [x1, #-8]! (pre-index) and str s2, [x3], #4 (post-index)
        assert_eq!(
            decode(0xFC5F_8C20).map(|a| (a.simd, a.n, a.addr)),
            Some((true, 8, Addr::Pre(-8)))
        );
        assert_eq!(
            decode(0xBC00_4462).map(|a| (a.simd, a.load, a.addr)),
            Some((true, false, Addr::Post(4)))
        );
        // ldur w0, [x1, #-1]
        assert_eq!(
            decode(0xB85F_F020).map(|a| a.addr),
            Some(Addr::Unscaled(-1))
        );
        // not handled: ldr q0, [x1]; ldp x0, x1, [x2]; prfm; ldxr; ldtr
        for insn in [
            0x3DC0_0020u32,
            0xA940_0440,
            0xF980_0020,
            0xC85F_7C20,
            0xB840_0820,
        ] {
            assert_eq!(decode(insn), None, "{insn:08X}");
        }
    }

    struct Fake {
        x: [u64; 32],
        pc: u64,
        v: [[u8; 16]; 32],
    }

    impl Regs for Fake {
        fn x(&self, r: u8, sp: bool) -> u64 {
            if r == 31 && !sp {
                0
            } else {
                self.x[usize::from(r)]
            }
        }
        fn set_x(&mut self, r: u8, v: u64, sp: bool) {
            if r != 31 || sp {
                self.x[usize::from(r)] = v;
            }
        }
        fn pc(&self) -> u64 {
            self.pc
        }
        fn set_pc(&mut self, v: u64) {
            self.pc = v;
        }
        fn v(&mut self, r: u8) -> Option<&mut [u8; 16]> {
            Some(&mut self.v[usize::from(r)])
        }
    }

    // Guest memory for the fake accessors: 256 bytes at guest address 0x1000.
    static GUEST: std::sync::Mutex<[u8; 256]> = std::sync::Mutex::new([0; 256]);
    fn rd(g: u32, n: usize) -> u64 {
        let m = GUEST.lock().unwrap();
        let o = (g - 0x1000) as usize;
        m[o..o + n].iter().fold(0, |v, &b| v << 8 | u64::from(b)) // big-endian
    }
    fn wr(g: u32, n: usize, v: u64) {
        let mut m = GUEST.lock().unwrap();
        let o = (g - 0x1000) as usize;
        m[o..o + n].copy_from_slice(&v.to_be_bytes()[8 - n..]);
    }
    unsafe extern "C" fn r1(g: u32) -> u64 {
        rd(g, 1)
    }
    unsafe extern "C" fn r2(g: u32) -> u64 {
        rd(g, 2)
    }
    unsafe extern "C" fn r4(g: u32) -> u64 {
        rd(g, 4)
    }
    unsafe extern "C" fn r8(g: u32) -> u64 {
        rd(g, 8)
    }
    unsafe extern "C" fn w1(g: u32, v: u64) {
        wr(g, 1, v)
    }
    unsafe extern "C" fn w2(g: u32, v: u64) {
        wr(g, 2, v)
    }
    unsafe extern "C" fn w4(g: u32, v: u64) {
        wr(g, 4, v)
    }
    unsafe extern "C" fn w8(g: u32, v: u64) {
        wr(g, 8, v)
    }
    const MEM: MemOps = MemOps {
        read: [r1, r2, r4, r8],
        write: [w1, w2, w4, w8],
    };

    #[test]
    fn emulates_against_guest_byte_order() {
        const VIEW: u64 = 0x2000_0000_0000;
        let mut f = Fake {
            x: [0; 32],
            pc: 0x100,
            v: [[0; 16]; 32],
        };
        GUEST.lock().unwrap()[0..8]
            .copy_from_slice(&[0x80, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08]);
        f.x[2] = VIEW + 0x1000;
        // ldr w1, [x2]: the host load sees the bytes in memory order, little-endian
        assert!(unsafe { emulate(&mut f, 0xB940_0041, VIEW + 0x1000, VIEW, &MEM) });
        assert_eq!(f.x[1], 0x0403_0280);
        assert_eq!(f.pc, 0x104);
        // ldrsb x3, [x2]: 0x80 sign-extends
        assert!(unsafe { emulate(&mut f, 0x3980_0043, VIEW + 0x1000, VIEW, &MEM) });
        assert_eq!(f.x[3], 0xFFFF_FFFF_FFFF_FF80);
        // str x1, [x2, #8]! then the base moved and memory holds x1's bytes in order
        f.x[1] = 0x1122_3344_5566_7788;
        assert!(unsafe { emulate(&mut f, 0xF800_8C41, VIEW + 0x1008, VIEW, &MEM) });
        assert_eq!(f.x[2], VIEW + 0x1008);
        assert_eq!(
            GUEST.lock().unwrap()[8..16],
            0x1122_3344_5566_7788u64.to_le_bytes()
        );
        // ldr d0, [x2] fills d0 and clears the rest of q0
        f.v[0] = [0xFF; 16];
        assert!(unsafe { emulate(&mut f, 0xFD40_0040, VIEW + 0x1008, VIEW, &MEM) });
        assert_eq!(f.v[0][..8], 0x1122_3344_5566_7788u64.to_le_bytes());
        assert_eq!(f.v[0][8..], [0; 8]);
        // a fault the decode doesn't explain, or outside the view, is left alone
        assert!(!unsafe { emulate(&mut f, 0xB940_0041, VIEW + 0x2000, VIEW, &MEM) });
        assert!(!unsafe { emulate(&mut f, 0xB940_0041, 0x1000, 0x1000_0000, &MEM) });
        assert_eq!(f.pc, 0x110); // four accesses performed
    }

    /// The lifter leaves the 32-bit wrap of `base + displacement` to the guards.
    #[test]
    fn a_wrapped_sum_is_performed_at_the_wrapped_address() {
        const VIEW: u64 = 0x2000_0000_0000;
        unsafe extern "C" fn addr(g: u32) -> u64 {
            u64::from(g)
        }
        let mem = MemOps {
            read: [addr; 4],
            write: [w1, w2, w4, w8],
        };
        let mut f = Fake {
            x: [0; 32],
            pc: 0x100,
            v: [[0; 16]; 32],
        };
        for (base, insn, d, guest) in [
            (0u64, 0xB85F_0041u32, -16i64, 0xFFFF_FFF0u32), // ldur w1, [x2, #-16]
            (0xFFFF_FFF8, 0xB940_1041, 16, 8),              // ldr w1, [x2, #16]
        ] {
            f.x[2] = VIEW + base;
            let far = f.x[2].wrapping_add_signed(d);
            // SAFETY: `mem` takes any address.
            assert!(unsafe { emulate(&mut f, insn, far, VIEW, &mem) });
            assert_eq!(f.x[1], u64::from(guest.swap_bytes()));
        }
        // past the guard is someone else's fault
        f.x[2] = VIEW - GUARD;
        let far = f.x[2] - 16;
        // SAFETY: as above.
        assert!(!unsafe { emulate(&mut f, 0xB85F_0041, far, VIEW, &mem) });
    }
}

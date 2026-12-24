//! Leaving a guest program from deep inside it.
//!
//! `sys_ppu_thread_exit` never returns, but lifted code runs on the host stack, and its frames
//! carry no unwind tables to unwind by. [`catch`] saves the registers a call must preserve on its own stack and
//! calls a function; [`leave`], from anywhere below on the same thread, puts the stack back to
//! that point, and `catch` returns a second time. (`platform/jump.rs` is C's `setjmp` pair for
//! what is still C; Rust cannot call that soundly.) Nothing in between is run or dropped, so what
//! lies between must not own anything that matters after the thread has ended.

use std::ffi::c_void;

/// What [`catch`] calls.
pub type Body = unsafe extern "C-unwind" fn(*mut c_void);

/// Calls `f(arg)`: false when it returned, true when [`leave`] cut it short. `frame` is set
/// before the call to what `leave` takes, valid until `catch` returns.
///
/// # Safety
/// `frame` is valid for a write, `f(arg)` is sound to call, and it never unwinds out.
#[cfg(target_arch = "aarch64")]
#[unsafe(naked)]
pub unsafe extern "C" fn catch(f: Body, arg: *mut c_void, frame: *mut *mut c_void) -> bool {
    core::arch::naked_asm!(
        "stp x29, x30, [sp, #-160]!",
        "mov x29, sp",
        "stp x19, x20, [sp, #16]",
        "stp x21, x22, [sp, #32]",
        "stp x23, x24, [sp, #48]",
        "stp x25, x26, [sp, #64]",
        "stp x27, x28, [sp, #80]",
        "stp d8, d9, [sp, #96]",
        "stp d10, d11, [sp, #112]",
        "stp d12, d13, [sp, #128]",
        "stp d14, d15, [sp, #144]",
        "mov x8, x0",
        "mov x9, sp",
        "str x9, [x2]",
        "mov x0, x1",
        "blr x8",
        "mov x0, sp",
        "mov w1, #0",
        "b {back}",
        back = sym back,
    );
}

/// The end of [`catch`]: `frame` is its stack pointer, `left` its answer.
#[cfg(target_arch = "aarch64")]
#[unsafe(naked)]
unsafe extern "C" fn back(frame: *mut c_void, left: bool) -> ! {
    core::arch::naked_asm!(
        "mov sp, x0",
        "mov w0, w1",
        "ldp x19, x20, [sp, #16]",
        "ldp x21, x22, [sp, #32]",
        "ldp x23, x24, [sp, #48]",
        "ldp x25, x26, [sp, #64]",
        "ldp x27, x28, [sp, #80]",
        "ldp d8, d9, [sp, #96]",
        "ldp d10, d11, [sp, #112]",
        "ldp d12, d13, [sp, #128]",
        "ldp d14, d15, [sp, #144]",
        "ldp x29, x30, [sp], #160",
        "ret",
    );
}

/// See the aarch64 form.
///
/// # Safety
/// As there.
#[cfg(all(target_arch = "x86_64", not(windows)))]
#[unsafe(naked)]
pub unsafe extern "C" fn catch(f: Body, arg: *mut c_void, frame: *mut *mut c_void) -> bool {
    core::arch::naked_asm!(
        "push rbp",
        "push rbx",
        "push r12",
        "push r13",
        "push r14",
        "push r15",
        "sub rsp, 8", // the call needs a 16-byte aligned stack
        "mov [rdx], rsp",
        "mov rax, rdi",
        "mov rdi, rsi",
        "call rax",
        "mov rdi, rsp",
        "xor esi, esi",
        "jmp {back}",
        back = sym back,
    );
}

/// See the aarch64 form.
#[cfg(all(target_arch = "x86_64", not(windows)))]
#[unsafe(naked)]
unsafe extern "C" fn back(frame: *mut c_void, left: bool) -> ! {
    core::arch::naked_asm!(
        "mov rsp, rdi",
        "mov eax, esi",
        "add rsp, 8",
        "pop r15",
        "pop r14",
        "pop r13",
        "pop r12",
        "pop rbx",
        "pop rbp",
        "ret",
    );
}

/// See the aarch64 form. Windows also preserves rdi, rsi and xmm6 to xmm15, and a caller
/// leaves 32 bytes of the stack to the function it calls.
///
/// # Safety
/// As there.
#[cfg(all(target_arch = "x86_64", windows))]
#[unsafe(naked)]
pub unsafe extern "C" fn catch(f: Body, arg: *mut c_void, frame: *mut *mut c_void) -> bool {
    core::arch::naked_asm!(
        "push rbp",
        "push rbx",
        "push rdi",
        "push rsi",
        "push r12",
        "push r13",
        "push r14",
        "push r15",
        "sub rsp, 200",
        "movaps [rsp + 32], xmm6",
        "movaps [rsp + 48], xmm7",
        "movaps [rsp + 64], xmm8",
        "movaps [rsp + 80], xmm9",
        "movaps [rsp + 96], xmm10",
        "movaps [rsp + 112], xmm11",
        "movaps [rsp + 128], xmm12",
        "movaps [rsp + 144], xmm13",
        "movaps [rsp + 160], xmm14",
        "movaps [rsp + 176], xmm15",
        "mov [r8], rsp",
        "mov rax, rcx",
        "mov rcx, rdx",
        "call rax",
        "mov rcx, rsp",
        "xor edx, edx",
        "jmp {back}",
        back = sym back,
    );
}

/// See the aarch64 form.
#[cfg(all(target_arch = "x86_64", windows))]
#[unsafe(naked)]
unsafe extern "C" fn back(frame: *mut c_void, left: bool) -> ! {
    core::arch::naked_asm!(
        "mov rsp, rcx",
        "mov eax, edx",
        "movaps xmm6, [rsp + 32]",
        "movaps xmm7, [rsp + 48]",
        "movaps xmm8, [rsp + 64]",
        "movaps xmm9, [rsp + 80]",
        "movaps xmm10, [rsp + 96]",
        "movaps xmm11, [rsp + 112]",
        "movaps xmm12, [rsp + 128]",
        "movaps xmm13, [rsp + 144]",
        "movaps xmm14, [rsp + 160]",
        "movaps xmm15, [rsp + 176]",
        "add rsp, 200",
        "pop r15",
        "pop r14",
        "pop r13",
        "pop r12",
        "pop rsi",
        "pop rdi",
        "pop rbx",
        "pop rbp",
        "ret",
    );
}

/// Without a stack to rewind (WebAssembly) a program that leaves early runs on; `frame` stays
/// null, which its caller sees.
///
/// # Safety
/// As the native forms.
#[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
pub unsafe extern "C" fn catch(f: Body, arg: *mut c_void, frame: *mut *mut c_void) -> bool {
    // SAFETY: the caller's contract.
    unsafe {
        frame.write(std::ptr::null_mut());
        f(arg);
    }
    false
}

/// Goes back to the [`catch`] that set `frame`.
///
/// # Safety
/// That `catch` has not returned, and it runs on this thread.
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
pub unsafe fn leave(frame: *mut c_void) -> ! {
    // SAFETY: the caller's contract.
    unsafe { back(frame, true) }
}

/// Never reached: [`catch`] left `frame` null here, and its callers check for that.
///
/// # Safety
/// None: it only aborts.
#[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
pub unsafe fn leave(_frame: *mut c_void) -> ! {
    std::process::abort()
}

#[cfg(all(test, any(target_arch = "aarch64", target_arch = "x86_64")))]
mod tests {
    use super::*;

    struct Run {
        frame: *mut c_void,
        depth: u32,
        leave: bool,
        reached: u32,
    }

    unsafe extern "C-unwind" fn body(arg: *mut c_void) {
        #[inline(never)]
        fn down(r: &mut Run, n: u32) -> f64 {
            // Values that want preserved registers, integer and floating-point.
            let (a, b) = (
                std::hint::black_box(n) + 1,
                std::hint::black_box(f64::from(n)) + 0.5,
            );
            r.reached += 1;
            if n == r.depth {
                if r.leave {
                    // SAFETY: `catch` below set the frame and is still running.
                    unsafe { leave(r.frame) }
                }
                return b;
            }
            down(r, a) + b
        }
        // SAFETY: the test's own struct.
        let r = unsafe { &mut *arg.cast::<Run>() };
        std::hint::black_box(down(r, 0));
    }

    #[test]
    fn returns_once_either_way_with_the_callers_registers() {
        for (leave, depth) in [(false, 0), (false, 50), (true, 0), (true, 50)] {
            let mut r = Run {
                frame: std::ptr::null_mut(),
                depth,
                leave,
                reached: 0,
            };
            let keep: [u64; 12] = std::array::from_fn(|i| std::hint::black_box(i as u64 * 7 + 1));
            let keep_f: [f64; 12] = std::array::from_fn(|i| std::hint::black_box(i as f64 * 1.5));
            let p = &raw mut r;
            // SAFETY: `body` takes this struct.
            let left = unsafe { catch(body, p.cast(), &raw mut (*p).frame) };
            assert_eq!(left, leave);
            assert_eq!(r.reached, depth + 1);
            assert_eq!(keep, std::array::from_fn(|i| i as u64 * 7 + 1));
            assert_eq!(keep_f, std::array::from_fn(|i| i as f64 * 1.5));
        }
    }

    /// Every register the calling convention preserves, set by hand and read back.
    #[cfg(target_arch = "aarch64")]
    #[test]
    fn preserved_registers_survive_a_leave() {
        unsafe extern "C-unwind" fn trash(arg: *mut c_void) {
            // SAFETY: overwrites preserved registers on purpose, then leaves; `catch` restores
            // them.
            unsafe {
                let frame = arg.cast::<*mut c_void>().read();
                core::arch::asm!(
                    "mov x19, #-1", "mov x20, #-1", "mov x21, #-1", "mov x22, #-1",
                    "mov x23, #-1", "mov x24, #-1", "mov x25, #-1", "mov x26, #-1",
                    "mov x27, #-1", "mov x28, #-1",
                    "fmov d8, x19", "fmov d9, x19", "fmov d10, x19", "fmov d11, x19",
                    "fmov d12, x19", "fmov d13, x19", "fmov d14, x19", "fmov d15, x19",
                    "mov w1, #1",
                    "b {back}",
                    back = sym back, in("x0") frame, options(noreturn),
                );
            }
        }
        let mut frame: *mut c_void = std::ptr::null_mut();
        let p = &raw mut frame;
        let (mut x, mut d) = ([0u64; 4], [0u64; 4]);
        // SAFETY: a call to `catch` with its arguments, preserved registers checked around it.
        unsafe {
            core::arch::asm!(
                "mov x20, #20", "mov x23, #23", "mov x26, #26", "mov x28, #28",
                "fmov d8, x20", "fmov d11, x23", "fmov d13, x26", "fmov d15, x28",
                "bl {catch}",
                "stp x20, x23, [x21]", "stp x26, x28, [x21, #16]",
                "stp d8, d11, [x22]", "stp d13, d15, [x22, #16]",
                catch = sym catch,
                in("x21") x.as_mut_ptr(), in("x22") d.as_mut_ptr(),
                in("x0") trash as *const () , in("x1") p, in("x2") p,
                out("x20") _, out("x23") _, out("x26") _, out("x28") _,
                clobber_abi("C"),
                out("d8") _, out("d11") _, out("d13") _, out("d15") _,
            );
        }
        assert_eq!((x, d), ([20, 23, 26, 28], [20, 23, 26, 28]));
    }
}

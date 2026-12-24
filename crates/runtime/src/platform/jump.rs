//! `setjmp` and `longjmp` that restore registers and unwind nothing, for `MinGW` on x86-64
//! (`ps3recomp/runtime/platform/ps3_setjmp.h` says why C and the lifted code need them).
//!
//! The buffer fits `MinGW`'s 256-byte `jmp_buf`:
//!
//! | Offset | Content |
//! |---|---|
//! | 0 to 56 | rbx, rbp, rdi, rsi, r12 to r15 |
//! | 64 | rsp as it is after `setjmp` returns |
//! | 72 | the return address |
//! | 80, 84 | MXCSR, the x87 control word |
//! | 96 to 255 | xmm6 to xmm15 |

use std::arch::naked_asm;
use std::ffi::{c_int, c_void};

/// `int ps3_setjmp(void* buf)`: 0, and once more, with what `ps3_longjmp` was given, for each jump.
///
/// # Safety
///
/// For C, which knows it returns twice. `buf` has 256 writable bytes.
#[unsafe(naked)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ps3_setjmp(buf: *mut c_void) -> c_int {
    naked_asm!(
        "movq %rbx, 0(%rcx)",
        "movq %rbp, 8(%rcx)",
        "movq %rdi, 16(%rcx)",
        "movq %rsi, 24(%rcx)",
        "movq %r12, 32(%rcx)",
        "movq %r13, 40(%rcx)",
        "movq %r14, 48(%rcx)",
        "movq %r15, 56(%rcx)",
        "leaq 8(%rsp), %rdx",
        "movq %rdx, 64(%rcx)",
        "movq (%rsp), %rdx",
        "movq %rdx, 72(%rcx)",
        "stmxcsr 80(%rcx)",
        "fnstcw 84(%rcx)",
        "movdqu %xmm6, 96(%rcx)",
        "movdqu %xmm7, 112(%rcx)",
        "movdqu %xmm8, 128(%rcx)",
        "movdqu %xmm9, 144(%rcx)",
        "movdqu %xmm10, 160(%rcx)",
        "movdqu %xmm11, 176(%rcx)",
        "movdqu %xmm12, 192(%rcx)",
        "movdqu %xmm13, 208(%rcx)",
        "movdqu %xmm14, 224(%rcx)",
        "movdqu %xmm15, 240(%rcx)",
        "xorl %eax, %eax",
        "ret",
        options(att_syntax)
    )
}

/// `void ps3_longjmp(void* buf, int val)`: returns `val` (1 for 0) from the `ps3_setjmp` that filled
/// `buf`.
///
/// # Safety
///
/// The function that called `ps3_setjmp` has not returned, and no frame in between has anything to
/// drop.
#[unsafe(naked)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ps3_longjmp(buf: *mut c_void, val: c_int) -> ! {
    naked_asm!(
        "movl %edx, %eax",
        "testl %eax, %eax",
        "jnz 2f",
        "movl $1, %eax",
        "2:",
        "movq 0(%rcx), %rbx",
        "movq 8(%rcx), %rbp",
        "movq 16(%rcx), %rdi",
        "movq 24(%rcx), %rsi",
        "movq 32(%rcx), %r12",
        "movq 40(%rcx), %r13",
        "movq 48(%rcx), %r14",
        "movq 56(%rcx), %r15",
        "ldmxcsr 80(%rcx)",
        "fldcw 84(%rcx)",
        "movdqu 96(%rcx), %xmm6",
        "movdqu 112(%rcx), %xmm7",
        "movdqu 128(%rcx), %xmm8",
        "movdqu 144(%rcx), %xmm9",
        "movdqu 160(%rcx), %xmm10",
        "movdqu 176(%rcx), %xmm11",
        "movdqu 192(%rcx), %xmm12",
        "movdqu 208(%rcx), %xmm13",
        "movdqu 224(%rcx), %xmm14",
        "movdqu 240(%rcx), %xmm15",
        "movq 64(%rcx), %rsp",
        "jmpq *72(%rcx)",
        options(att_syntax)
    )
}

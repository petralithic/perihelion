//! Leaving lifted code from any depth: [`enter`] calls a function and [`leave`], from anywhere
//! under it, makes that call return at once.
//!
//! An SPU can stop, or drop its whole call chain, deep inside nested lifted calls that never
//! look at a status. The C did that with `setjmp`/`longjmp`, which Rust can't: `setjmp` returns
//! twice. Here the first call returns once like any other, with 0 or the code given to `leave`.
//! Nothing is unwound: the skipped frames just go, and only the callee-saved registers are put
//! back (no signal mask, no per-frame unwinding on Windows). WebAssembly has no registers to put
//! back, so there `leave` does unwind ([`unwinding`]), which is why lifted functions are typed
//! `extern "C-unwind"`.

use std::ffi::c_void;

/// What [`enter`] calls.
pub type Body = unsafe extern "C-unwind" fn(*mut c_void);

/// Where a [`leave`] goes: the callee-saved registers and stack of an [`enter`] call.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug)]
pub struct Point([u64; 32]);

impl Point {
    pub const fn new() -> Self {
        Self([0; 32])
    }
}

impl Default for Point {
    fn default() -> Self {
        Self::new()
    }
}

/// Calls `body(arg)`: 0 when it returns, or the code of the [`leave`] that ended it.
///
/// # Safety
/// `at` is writable and stays put until this returns. `body(arg)` is sound to call.
#[cfg(target_arch = "aarch64")]
#[unsafe(naked)]
pub unsafe extern "C-unwind" fn enter(at: *mut Point, body: Body, arg: *mut c_void) -> usize {
    core::arch::naked_asm!(
        "stp x19, x20, [x0]",
        "stp x21, x22, [x0, #16]",
        "stp x23, x24, [x0, #32]",
        "stp x25, x26, [x0, #48]",
        "stp x27, x28, [x0, #64]",
        "stp x29, x30, [x0, #80]",
        "mov x9, sp",
        "str x9, [x0, #96]",
        "stp d8, d9, [x0, #112]",
        "stp d10, d11, [x0, #128]",
        "stp d12, d13, [x0, #144]",
        "stp d14, d15, [x0, #160]",
        "stp x29, x30, [sp, #-16]!",
        "mov x29, sp",
        "mov x0, x2",
        "blr x1",
        "mov x0, #0",
        "ldp x29, x30, [sp], #16",
        "ret",
    )
}

/// Ends the [`enter`] call that filled `at`, which returns `code`.
///
/// # Safety
/// That call is still running, on this thread, and no frame between it and here owns anything
/// that must be dropped.
#[cfg(target_arch = "aarch64")]
#[unsafe(naked)]
pub unsafe extern "C-unwind" fn leave(at: *const Point, code: usize) -> ! {
    core::arch::naked_asm!(
        "ldp x19, x20, [x0]",
        "ldp x21, x22, [x0, #16]",
        "ldp x23, x24, [x0, #32]",
        "ldp x25, x26, [x0, #48]",
        "ldp x27, x28, [x0, #64]",
        "ldp x29, x30, [x0, #80]",
        "ldr x9, [x0, #96]",
        "mov sp, x9",
        "ldp d8, d9, [x0, #112]",
        "ldp d10, d11, [x0, #128]",
        "ldp d12, d13, [x0, #144]",
        "ldp d14, d15, [x0, #160]",
        "mov x0, x1",
        "ret",
    )
}

/// Calls `body(arg)`: 0 when it returns, or the code of the [`leave`] that ended it.
///
/// # Safety
/// `at` is writable and stays put until this returns. `body(arg)` is sound to call.
#[cfg(all(target_arch = "x86_64", not(windows)))]
#[unsafe(naked)]
pub unsafe extern "C-unwind" fn enter(at: *mut Point, body: Body, arg: *mut c_void) -> usize {
    core::arch::naked_asm!(
        "mov [rdi], rbx",
        "mov [rdi + 8], rbp",
        "mov [rdi + 16], r12",
        "mov [rdi + 24], r13",
        "mov [rdi + 32], r14",
        "mov [rdi + 40], r15",
        "mov [rdi + 48], rsp",
        "push rbp", // aligns the stack too
        "mov rbp, rsp",
        "mov rdi, rdx",
        "call rsi",
        "xor eax, eax",
        "pop rbp",
        "ret",
    )
}

/// Ends the [`enter`] call that filled `at`, which returns `code`.
///
/// # Safety
/// That call is still running, on this thread, and no frame between it and here owns anything
/// that must be dropped.
#[cfg(all(target_arch = "x86_64", not(windows)))]
#[unsafe(naked)]
pub unsafe extern "C-unwind" fn leave(at: *const Point, code: usize) -> ! {
    core::arch::naked_asm!(
        "mov rax, rsi",
        "mov rbx, [rdi]",
        "mov rbp, [rdi + 8]",
        "mov r12, [rdi + 16]",
        "mov r13, [rdi + 24]",
        "mov r14, [rdi + 32]",
        "mov r15, [rdi + 40]",
        "mov rsp, [rdi + 48]", // at enter's return address
        "ret",
    )
}

/// Calls `body(arg)`: 0 when it returns, or the code of the [`leave`] that ended it.
///
/// # Safety
/// `at` is writable and stays put until this returns. `body(arg)` is sound to call.
#[cfg(all(target_arch = "x86_64", windows))]
#[unsafe(naked)]
pub unsafe extern "C-unwind" fn enter(at: *mut Point, body: Body, arg: *mut c_void) -> usize {
    core::arch::naked_asm!(
        "mov [rcx], rbx",
        "mov [rcx + 8], rbp",
        "mov [rcx + 16], r12",
        "mov [rcx + 24], r13",
        "mov [rcx + 32], r14",
        "mov [rcx + 40], r15",
        "mov [rcx + 48], rsp",
        "mov [rcx + 56], rdi",
        "mov [rcx + 64], rsi",
        "movups [rcx + 80], xmm6",
        "movups [rcx + 96], xmm7",
        "movups [rcx + 112], xmm8",
        "movups [rcx + 128], xmm9",
        "movups [rcx + 144], xmm10",
        "movups [rcx + 160], xmm11",
        "movups [rcx + 176], xmm12",
        "movups [rcx + 192], xmm13",
        "movups [rcx + 208], xmm14",
        "movups [rcx + 224], xmm15",
        "push rbp",
        "mov rbp, rsp",
        "sub rsp, 32", // the callee's shadow space
        "mov rcx, r8",
        "call rdx",
        "xor eax, eax",
        "add rsp, 32",
        "pop rbp",
        "ret",
    )
}

/// Ends the [`enter`] call that filled `at`, which returns `code`.
///
/// # Safety
/// That call is still running, on this thread, and no frame between it and here owns anything
/// that must be dropped.
#[cfg(all(target_arch = "x86_64", windows))]
#[unsafe(naked)]
pub unsafe extern "C-unwind" fn leave(at: *const Point, code: usize) -> ! {
    core::arch::naked_asm!(
        "mov rax, rdx",
        "mov rbx, [rcx]",
        "mov rbp, [rcx + 8]",
        "mov r12, [rcx + 16]",
        "mov r13, [rcx + 24]",
        "mov r14, [rcx + 32]",
        "mov r15, [rcx + 40]",
        "mov rsp, [rcx + 48]", // at enter's return address
        "mov rdi, [rcx + 56]",
        "mov rsi, [rcx + 64]",
        "movups xmm6, [rcx + 80]",
        "movups xmm7, [rcx + 96]",
        "movups xmm8, [rcx + 112]",
        "movups xmm9, [rcx + 128]",
        "movups xmm10, [rcx + 144]",
        "movups xmm11, [rcx + 160]",
        "movups xmm12, [rcx + 176]",
        "movups xmm13, [rcx + 192]",
        "movups xmm14, [rcx + 208]",
        "movups xmm15, [rcx + 224]",
        "ret",
    )
}

#[cfg(target_family = "wasm")]
pub use unwinding::{enter, leave};

/// The same two calls by unwinding, for WebAssembly.
#[cfg(any(test, target_family = "wasm"))]
mod unwinding {
    use super::{Body, Point, c_void};
    use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};

    /// On its way to the `enter` call with this point.
    struct Leaving(usize, usize);

    /// Calls `body(arg)`: 0 when it returns, or the code of the [`leave`] that ended it.
    ///
    /// # Safety
    /// `body(arg)` is sound to call.
    pub unsafe extern "C-unwind" fn enter(at: *mut Point, body: Body, arg: *mut c_void) -> usize {
        // SAFETY: the caller's.
        match catch_unwind(AssertUnwindSafe(|| unsafe { body(arg) })) {
            Ok(()) => 0,
            Err(e) => match e.downcast::<Leaving>() {
                Ok(l) if l.0 == at.addr() => l.1,
                Ok(l) => resume_unwind(l),
                Err(e) => resume_unwind(e),
            },
        }
    }

    /// Ends the [`enter`] call given `at`, which returns `code`.
    ///
    /// # Safety
    /// That call is still running, on this thread.
    pub unsafe extern "C-unwind" fn leave(at: *const Point, code: usize) -> ! {
        resume_unwind(Box::new(Leaving(at.addr(), code)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::hint::black_box;

    /// An inner `enter` lets an outer one's `leave` through, by unwinding.
    #[test]
    fn unwinding_leaves_the_call_it_names() {
        unsafe extern "C-unwind" fn inner(arg: *mut c_void) {
            unsafe { unwinding::leave(arg.cast(), 3) }
        }
        unsafe extern "C-unwind" fn outer(arg: *mut c_void) {
            let mut own = Point::new();
            let p = &raw mut own;
            assert_eq!(unsafe { unwinding::enter(p, inner, p.cast()) }, 3);
            unsafe { unwinding::enter(p, inner, arg) };
            unreachable!("the inner leave names the outer call");
        }
        unsafe extern "C-unwind" fn quiet(_: *mut c_void) {}
        let mut at = Point::new();
        let p = &raw mut at;
        assert_eq!(unsafe { unwinding::enter(p, outer, p.cast()) }, 3);
        assert_eq!(unsafe { unwinding::enter(p, quiet, p.cast()) }, 0);
    }

    struct Job {
        at: *mut Point,
        depth: u32,
        code: usize,
    }

    /// Recurses with live integer and floating-point values, then leaves (or returns for 0).
    unsafe extern "C-unwind" fn dig(arg: *mut c_void) {
        let j = unsafe { &mut *arg.cast::<Job>() };
        let x = black_box(f64::from(j.depth) * 1.5);
        let y: [u64; 8] = black_box([u64::from(j.depth); 8]);
        if j.depth == 0 {
            if j.code != 0 {
                unsafe { leave(j.at, j.code) };
            }
            return;
        }
        j.depth -= 1;
        unsafe { dig(arg) };
        black_box((x, y));
    }

    fn run(depth: u32, code: usize) -> usize {
        let mut at = Point::new();
        let at = &raw mut at;
        let mut j = Job { at, depth, code };
        unsafe { enter(at, dig, (&raw mut j).cast()) }
    }

    #[test]
    fn returns_zero_or_the_code_with_the_callers_registers_intact() {
        // Enough live values that some sit in callee-saved registers over the call.
        let f: [f64; 12] = std::array::from_fn(|i| black_box(i as f64 + 0.25));
        let n: [u64; 12] = std::array::from_fn(|i| black_box(i as u64 * 7));
        let (mut fs, mut ns) = (0.0, 0);
        for i in 0..1000u32 {
            let k = i as usize % 12;
            let code = i as usize % 3;
            let (a, b, c) = (f[k] * 2.0, f[11 - k] + 1.0, n[k] ^ 0x55);
            assert_eq!(run(i % 40, code), code);
            fs += a - b;
            ns += c;
        }
        let want_f: f64 = (0..1000)
            .map(|i| f[i % 12] * 2.0 - (f[11 - i % 12] + 1.0))
            .sum();
        assert!((fs - want_f).abs() < 1e-6);
        assert_eq!(ns, (0..1000).map(|i| n[i % 12] ^ 0x55).sum());
    }

    /// An inner run's leave ends only it; the outer one can still be left.
    #[test]
    fn nests() {
        unsafe extern "C-unwind" fn outer(arg: *mut c_void) {
            assert_eq!(run(5, 1), 1);
            assert_eq!(run(5, 0), 0);
            unsafe { leave(arg.cast(), 2) };
        }
        let mut at = Point::new();
        let p = &raw mut at;
        assert_eq!(unsafe { enter(p, outer, p.cast()) }, 2);
    }
}

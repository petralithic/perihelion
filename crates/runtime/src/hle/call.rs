//! Typed calls into handlers.
//!
//! A handler is a plain Rust function of firmware-typed arguments (`u32` guest addresses and
//! handles, `i32`, `u16`, `f32`, ...), and [`invoke`] reads those from the PPU registers under
//! the PPC64 `ELFv1` rules and writes the return value back.
//!
//! `ELFv1`: integer arguments take r3..r10 in order; a floating-point argument takes the next of
//! f1..f13 and also uses up the general register in its position. An `s32` result is returned
//! sign-extended in r3, an unsigned one zero-extended.

use super::Ctx;

/// The argument registers of one call.
pub struct Regs<'a> {
    gpr: &'a [u64],
    fpr: &'a [f64],
    next_gpr: usize,
    next_fpr: usize,
}

impl<'a> Regs<'a> {
    /// Arguments from r3.. and f1..; `gpr[0]` is r3 and `fpr[0]` is f1.
    #[must_use]
    pub const fn new(gpr: &'a [u64], fpr: &'a [f64]) -> Self {
        Self {
            gpr,
            fpr,
            next_gpr: 0,
            next_fpr: 0,
        }
    }

    /// The registers of a context.
    #[must_use]
    pub fn of(ctx: &'a Ctx) -> Self {
        Self::new(&ctx.gpr[3..11], &ctx.fpr[1..14])
    }

    fn gpr(&mut self) -> u64 {
        let v = self.gpr.get(self.next_gpr).copied().unwrap_or(0);
        self.next_gpr += 1;
        v
    }

    fn fpr(&mut self) -> f64 {
        let v = self.fpr.get(self.next_fpr).copied().unwrap_or(0.0);
        self.next_fpr += 1;
        self.next_gpr += 1;
        v
    }
}

/// An argument type a handler can take.
pub trait Arg {
    fn take(r: &mut Regs) -> Self;
}

#[allow(
    clippy::cast_possible_truncation,
    reason = "the firmware's argument width"
)]
impl Arg for u32 {
    fn take(r: &mut Regs) -> Self {
        r.gpr() as Self
    }
}

#[allow(
    clippy::cast_possible_truncation,
    reason = "the firmware's argument width"
)]
impl Arg for i32 {
    fn take(r: &mut Regs) -> Self {
        (r.gpr() as u32).cast_signed()
    }
}

#[allow(
    clippy::cast_possible_truncation,
    reason = "the firmware's argument width"
)]
impl Arg for u16 {
    fn take(r: &mut Regs) -> Self {
        r.gpr() as Self
    }
}

#[allow(
    clippy::cast_possible_truncation,
    reason = "the firmware's argument width"
)]
impl Arg for u8 {
    fn take(r: &mut Regs) -> Self {
        r.gpr() as Self
    }
}

impl Arg for u64 {
    fn take(r: &mut Regs) -> Self {
        r.gpr()
    }
}

#[allow(
    clippy::cast_possible_truncation,
    reason = "a single-precision argument"
)]
impl Arg for f32 {
    fn take(r: &mut Regs) -> Self {
        r.fpr() as Self
    }
}

/// A return type: the new r3, or `None` to leave it.
pub trait Ret {
    fn r3(self) -> Option<u64>;
}

impl Ret for i32 {
    fn r3(self) -> Option<u64> {
        Some(i64::from(self).cast_unsigned())
    }
}

impl Ret for u32 {
    fn r3(self) -> Option<u64> {
        Some(u64::from(self))
    }
}

impl Ret for u64 {
    fn r3(self) -> Option<u64> {
        Some(self)
    }
}

impl Ret for () {
    fn r3(self) -> Option<u64> {
        None
    }
}

/// A handler of some arity; `A` is its argument tuple, there only to tell the impls apart.
pub trait HleFn<A> {
    fn call(&self, r: &mut Regs) -> Option<u64>;
}

macro_rules! arity {
    ($($a:ident),*) => {
        impl<F, R, $($a),*> HleFn<($($a,)*)> for F
        where
            F: Fn($($a),*) -> R,
            R: Ret,
            $($a: Arg,)*
        {
            #[allow(unused_variables, reason = "a handler of no arguments")]
            fn call(&self, r: &mut Regs) -> Option<u64> {
                // Arguments are evaluated left to right, so they take registers in order.
                self($($a::take(r)),*).r3()
            }
        }
    };
}

arity!();
arity!(A1);
arity!(A1, A2);
arity!(A1, A2, A3);
arity!(A1, A2, A3, A4);
arity!(A1, A2, A3, A4, A5);
arity!(A1, A2, A3, A4, A5, A6);
arity!(A1, A2, A3, A4, A5, A6, A7);
arity!(A1, A2, A3, A4, A5, A6, A7, A8);

/// Calls `f` with its arguments from `ctx` and stores its result in r3.
pub fn invoke<A>(ctx: &mut Ctx, f: impl HleFn<A>) {
    if let Some(v) = f.call(&mut Regs::of(ctx)) {
        ctx.gpr[3] = v;
    }
}

/// Calls `f` with integer arguments `gpr` (r3..r10) and no floating-point ones; the result is
/// r3 (0 for a void handler).
#[cfg(test)]
pub fn invoke_gprs<A>(gpr: [u64; 8], f: impl HleFn<A>) -> u64 {
    f.call(&mut Regs::new(&gpr, &[])).unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::{Regs, invoke_gprs};

    #[test]
    fn integers_and_floats_take_their_registers() {
        // f(int, float, int): r3, f1 (r4 skipped), r5.
        let f = |a: u32, b: f32, c: i32| {
            assert_eq!((a, b, c), (7, 1.5, -2));
            -1i32
        };
        let gpr = [7, 0xDEAD, 0xFFFF_FFFE, 0, 0, 0, 0, 0];
        let mut r = Regs::new(&gpr, &[1.5]);
        assert_eq!(super::HleFn::call(&f, &mut r), Some(u64::MAX));
        assert_eq!(invoke_gprs([3, 0, 0, 0, 0, 0, 0, 0], |a: u32| a + 1), 4);
        assert_eq!(invoke_gprs([0; 8], || {}), 0);
        assert_eq!(
            invoke_gprs([0x1_0000_0005, 0, 0, 0, 0, 0, 0, 0], |a: u16| u32::from(a)),
            5
        );
    }
}

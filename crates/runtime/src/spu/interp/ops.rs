//! What the instructions compute, on whole registers. Bit for bit what `spu_helpers.h` gives lifted
//! code.

use crate::spu::Q;
use crate::spu::float::{self, Fpu};

/// A register in halfwords. Which halfword is which depends on the host, so this is for what
/// treats them all alike.
#[inline]
const fn halves(q: Q) -> [u16; 8] {
    // SAFETY: plain integers of the same size.
    unsafe { std::mem::transmute(q.0) }
}
#[inline]
const fn from_halves(h: [u16; 8]) -> Q {
    // SAFETY: as in `halves`.
    Q(unsafe { std::mem::transmute::<[u16; 8], [u32; 4]>(h) })
}

#[inline]
pub fn words(a: Q, b: Q, f: impl Fn(u32, u32) -> u32) -> Q {
    Q(std::array::from_fn(|i| f(a.0[i], b.0[i])))
}
#[inline]
pub fn words3(a: Q, b: Q, c: Q, f: impl Fn(u32, u32, u32) -> u32) -> Q {
    Q(std::array::from_fn(|i| f(a.0[i], b.0[i], c.0[i])))
}
#[inline]
pub fn each(a: Q, f: impl Fn(u32) -> u32) -> Q {
    Q(a.0.map(f))
}
#[inline]
pub fn halfwords(a: Q, b: Q, f: impl Fn(u16, u16) -> u16) -> Q {
    let (a, b) = (halves(a), halves(b));
    from_halves(std::array::from_fn(|i| f(a[i], b[i])))
}
/// On bytes, in no particular order.
#[inline]
pub fn bytes(a: Q, b: Q, f: impl Fn(u8, u8) -> u8) -> Q {
    let split = |q: Q| -> [u8; 16] {
        // SAFETY: plain integers of the same size.
        unsafe { std::mem::transmute(q.0) }
    };
    let (a, b) = (split(a), split(b));
    let r: [u8; 16] = std::array::from_fn(|i| f(a[i], b[i]));
    // SAFETY: as above.
    Q(unsafe { std::mem::transmute::<[u8; 16], [u32; 4]>(r) })
}

/// All ones for true.
#[inline]
pub const fn w(yes: bool) -> u32 {
    (yes as u32).wrapping_neg()
}
#[inline]
pub const fn h(yes: bool) -> u16 {
    (yes as u16).wrapping_neg()
}
#[inline]
pub const fn b(yes: bool) -> u8 {
    (yes as u8).wrapping_neg()
}

/// The low and high halfword of a word, signed.
#[inline]
pub const fn lo(x: u32) -> i32 {
    x as i16 as i32
}
#[inline]
pub const fn hi(x: u32) -> i32 {
    x.cast_signed() >> 16
}
#[inline]
pub const fn product(x: i32, y: i32) -> u32 {
    (x * y).cast_unsigned()
}

/// The carry out of `x + y + c`.
#[inline]
pub const fn carry(x: u32, y: u32, c: u32) -> u32 {
    ((x as u64 + y as u64 + c as u64) >> 32) as u32
}

/// A shift count that is given negated, modulo `m`.
#[inline]
pub const fn negated(n: u32, m: u32) -> u32 {
    n.wrapping_neg() & (m - 1)
}
#[inline]
pub fn shl(x: u32, n: u32) -> u32 {
    x.checked_shl(n & 63).unwrap_or(0)
}
#[inline]
pub fn shr(x: u32, n: u32) -> u32 {
    x.checked_shr(n).unwrap_or(0)
}
#[inline]
pub fn sar(x: u32, n: u32) -> u32 {
    (x.cast_signed() >> n.min(31)).cast_unsigned()
}
#[inline]
pub fn shl16(x: u16, n: u16) -> u16 {
    x.checked_shl(u32::from(n & 31)).unwrap_or(0)
}
#[inline]
pub fn shr16(x: u16, n: u16) -> u16 {
    x.checked_shr(negated(u32::from(n), 32)).unwrap_or(0)
}
#[inline]
pub fn sar16(x: u16, n: u16) -> u16 {
    (x.cast_signed() >> negated(u32::from(n), 32).min(15)).cast_unsigned()
}

/// A register as one number, its first byte the highest.
#[inline]
pub fn number(q: Q) -> u128 {
    let [a, b, c, d] = q.0.map(u128::from);
    a << 96 | b << 64 | c << 32 | d
}
#[inline]
pub const fn from_number(n: u128) -> Q {
    Q([
        (n >> 96) as u32,
        (n >> 64) as u32,
        (n >> 32) as u32,
        n as u32,
    ])
}
#[inline]
pub fn quad_shl(q: Q, bits: u32) -> Q {
    from_number(number(q).checked_shl(bits).unwrap_or(0))
}
#[inline]
pub fn quad_shr(q: Q, bits: u32) -> Q {
    from_number(number(q).checked_shr(bits).unwrap_or(0))
}
#[inline]
pub fn quad_rot(q: Q, bits: u32) -> Q {
    from_number(number(q).rotate_left(bits))
}

/// A word in the preferred slot, and 0 in the rest.
#[inline]
pub const fn preferred(x: u32) -> Q {
    Q([x, 0, 0, 0])
}

/// The `shufb` control that puts the `size` bytes of a scalar at `at` in a quadword and leaves
/// the rest of it.
#[inline]
pub fn insert(at: u32, size: u32) -> Q {
    const KEEP: u128 = 0x1011_1213_1415_1617_1819_1A1B_1C1D_1E1F;
    /// Where a scalar is in a register: a byte or halfword at the end of the first word.
    const FROM: [u64; 4] = [0x03, 0x0203, 0x0001_0203, 0x0001_0203_0405_0607];
    let at = at & 15 & !(size - 1);
    let shift = 8 * (16 - size - at);
    let ones = u128::from(u64::MAX >> (64 - 8 * size));
    let from = u128::from(FROM[size.trailing_zeros() as usize]);
    from_number(KEEP & !(ones << shift) | from << shift)
}

#[inline]
pub fn shufb(a: Q, b: Q, control: Q) -> Q {
    #[cfg(target_arch = "aarch64")]
    {
        use std::arch::aarch64::*;
        // SAFETY: NEON is always there on arm64; the loads and stores are of whole registers.
        unsafe {
            let load = |q: &Q| vreinterpretq_u8_u32(vld1q_u32(q.0.as_ptr()));
            let c = load(&control);
            // The words hold their bytes last first, so byte n is at n ^ 3.
            let at = veorq_u8(vandq_u8(c, vdupq_n_u8(0x1F)), vdupq_n_u8(3));
            let picked = vqtbl2q_u8(uint8x16x2_t(load(&a), load(&b)), at);
            // 0x80 up is a constant: 0, 0xFF from 0xC0, 0x80 from 0xE0.
            let ones = vcgeq_u8(c, vdupq_n_u8(0xC0));
            let top = vcgeq_u8(c, vdupq_n_u8(0xE0));
            let constant = vbslq_u8(top, vdupq_n_u8(0x80), ones);
            let r = vbslq_u8(vcgeq_u8(c, vdupq_n_u8(0x80)), constant, picked);
            let mut out = Q::ZERO;
            vst1q_u32(out.0.as_mut_ptr(), vreinterpretq_u32_u8(r));
            out
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    shufb_plain(a, b, control)
}

#[cfg(any(test, not(target_arch = "aarch64")))]
pub fn shufb_plain(a: Q, b: Q, control: Q) -> Q {
    let mut from = [0; 32];
    for (to, word) in from
        .as_chunks_mut()
        .0
        .iter_mut()
        .zip(a.0.into_iter().chain(b.0))
    {
        *to = word.to_be_bytes();
    }
    each(control, |c| {
        u32::from_be_bytes(c.to_be_bytes().map(|s| match s {
            0..0x80 => from[usize::from(s & 0x1F)],
            0x80..0xC0 => 0,
            0xC0..0xE0 => 0xFF,
            _ => 0x80,
        }))
    })
}

/// The lowest bit of each word, the first word's the highest. Likewise below for the others.
#[inline]
pub const fn gather_words(q: Q) -> Q {
    let [a, b, c, d] = q.0;
    preferred((a & 1) << 3 | (b & 1) << 2 | (c & 1) << 1 | d & 1)
}
#[inline]
pub fn gather_halves(q: Q) -> Q {
    preferred(q.0.iter().fold(0, |r, x| r << 2 | x >> 15 & 2 | x & 1))
}
#[inline]
pub fn gather_bytes(q: Q) -> Q {
    preferred(q.0.iter().fold(0, |r, x| {
        r << 4 | x >> 21 & 8 | x >> 14 & 4 | x >> 7 & 2 | x & 1
    }))
}

/// The reverse: a mask from bits, the highest for the first word.
#[inline]
pub fn spread_words(bits: u32) -> Q {
    Q([3, 2, 1, 0].map(|n| w(bits >> n & 1 != 0)))
}
#[inline]
pub fn spread_halves(bits: u32) -> Q {
    Q([6, 4, 2, 0].map(|n| {
        let bits = bits >> n;
        ((bits >> 1 & 1) * 0xFFFF_0000) | ((bits & 1) * 0xFFFF)
    }))
}
#[inline]
pub fn spread_bytes(bits: u32) -> Q {
    Q([12, 8, 4, 0].map(|n| {
        let bits = bits >> n;
        // Each of the four bits to the bottom of its byte.
        ((bits >> 3 & 1) << 24 | (bits >> 2 & 1) << 16 | (bits >> 1 & 1) << 8 | bits & 1) * 0xFF
    }))
}

/// The sums of the four bytes of each word: `b`'s in the high halfword, `a`'s in the low one.
#[inline]
pub fn sumb(a: Q, b: Q) -> Q {
    let sum = |x: u32| x.to_ne_bytes().into_iter().map(u32::from).sum::<u32>();
    words(a, b, |a, b| sum(b) << 16 | sum(a))
}

/// The magnitude a single is compared by.
#[inline]
pub const fn magnitude(x: u32) -> u32 {
    if float::is_zero(x) {
        0
    } else {
        x & 0x7FFF_FFFF
    }
}

/// A single times `2^(173 - scale)` as an integer, toward zero, and held at the ends of its range.
#[inline]
fn to_integer(x: u32, scale: i32, signed: bool) -> u32 {
    if float::is_zero(x) {
        return 0;
    }
    let negative = x >> 31 != 0;
    if negative && !signed {
        return 0;
    }
    // Moves a 24-bit fraction up, or down if below 0.
    let up = (x >> 23 & 0xFF).cast_signed() - 150 + 173 - scale;
    let fraction = x & 0x7F_FFFF | 0x80_0000;
    if signed && up >= 8 {
        return if negative { 1 << 31 } else { u32::MAX >> 1 };
    }
    let v = match up {
        9.. => u32::MAX,
        0.. => fraction << up,
        _ => shr(fraction, up.unsigned_abs()),
    };
    if negative { v.wrapping_neg() } else { v }
}
#[inline]
pub fn cflts(a: Q, scale: i32) -> Q {
    each(a, |x| to_integer(x, scale, true))
}
#[inline]
pub fn cfltu(a: Q, scale: i32) -> Q {
    each(a, |x| to_integer(x, scale, false))
}
/// An integer divided by `2^(155 - scale)` as a single.
#[inline]
pub fn csflt(a: Q, scale: i32) -> Q {
    each(a, |x| {
        float::from_integer(x & 1 << 31, x.cast_signed().unsigned_abs(), scale - 155)
    })
}
#[inline]
pub fn cuflt(a: Q, scale: i32) -> Q {
    each(a, |x| float::from_integer(0, x, scale - 155))
}

#[inline]
pub fn fms(a: Q, b: Q, c: Q, f: Fpu) -> Q {
    a.fma(b, each(c, |x| x ^ 1 << 31), f)
}

/// Double precision: two to a register, as IEEE 754 has it and rounded to nearest, but a denormal
/// operand counts as zero and every NaN is the same one.
pub mod double {
    use super::{Q, w};
    use crate::spu::float_mode;

    const NAN: u64 = 0x7FF8_0000_0000_0000;
    const EXPONENT: u64 = 0x7FF0_0000_0000_0000;
    const SIGN: u64 = 1 << 63;

    #[inline]
    fn bits(q: Q) -> [u64; 2] {
        let [a, b, c, d] = q.0.map(u64::from);
        [a << 32 | b, c << 32 | d]
    }
    #[inline]
    const fn from_bits(d: [u64; 2]) -> Q {
        Q([
            (d[0] >> 32) as u32,
            d[0] as u32,
            (d[1] >> 32) as u32,
            d[1] as u32,
        ])
    }
    const fn is_nan(x: u64) -> bool {
        x & !SIGN > EXPONENT
    }
    const fn operand(x: u64) -> f64 {
        f64::from_bits(if x & EXPONENT == 0 { x & SIGN } else { x })
    }

    /// `f` on each pair, in the host's ordinary rounding mode. Any NaN gives the one the SPU has.
    #[inline]
    fn each<const N: usize>(q: [Q; N], f: fn([f64; N]) -> f64) -> Q {
        let q = q.map(bits);
        from_bits([0, 1].map(|i| {
            let x = q.map(|q| q[i]);
            if x.into_iter().any(is_nan) {
                return NAN;
            }
            let r = float_mode::ordinary(f, x.map(operand));
            if r.is_nan() { NAN } else { r.to_bits() }
        }))
    }

    pub fn add(a: Q, b: Q) -> Q {
        each([a, b], |[a, b]| a + b)
    }
    pub fn sub(a: Q, b: Q) -> Q {
        each([a, b], |[a, b]| a - b)
    }
    pub fn mul(a: Q, b: Q) -> Q {
        each([a, b], |[a, b]| a * b)
    }
    /// `a * b + c`, rounded once.
    pub fn mul_add(a: Q, b: Q, c: Q) -> Q {
        each([a, b, c], |[a, b, c]| a.mul_add(b, c))
    }
    pub fn mul_sub(a: Q, b: Q, c: Q) -> Q {
        each([a, b, c], |[a, b, c]| a.mul_add(b, -c))
    }
    /// The sign of a result turned round, which for a zero is not the same as computing with the
    /// opposite operands.
    pub fn negated(q: Q) -> Q {
        from_bits(bits(q).map(|x| if is_nan(x) { x } else { x ^ SIGN }))
    }

    /// All ones where `f` holds for the two as integers in the same order, and neither is a NaN.
    /// A comparison takes denormals as they are, which the host's would not in the SPU's mode.
    pub fn compare(a: Q, b: Q, f: impl Fn(i64, i64) -> bool) -> Q {
        let order = |x: u64| {
            let magnitude = (x & !SIGN).cast_signed();
            if x & SIGN == 0 { magnitude } else { -magnitude }
        };
        let (a, b) = (bits(a), bits(b));
        from_bits([0, 1].map(|i| {
            let yes = !is_nan(a[i]) && !is_nan(b[i]) && f(order(a[i]), order(b[i]));
            u64::from(yes).wrapping_neg()
        }))
    }

    /// The singles in words 0 and 2 as doubles. These are IEEE singles, unlike in the
    /// single-precision instructions.
    pub fn extend(q: Q) -> Q {
        from_bits([q.0[0], q.0[2]].map(|x| {
            let sign = u64::from(x >> 31) << 63;
            let fraction = u64::from(x & 0x7F_FFFF);
            match u64::from(x >> 23 & 0xFF) {
                0 if fraction != 0 => 0,
                0 => sign,
                255 if fraction != 0 => NAN,
                255 => sign | EXPONENT,
                e => sign | (e + 1023 - 127) << 52 | fraction << 29,
            }
        }))
    }
    /// The reverse, rounded to nearest, with 0 in words 1 and 3.
    pub fn round(q: Q) -> Q {
        let [a, b] = bits(q).map(|x| {
            if is_nan(x) {
                0x7FC0_0000
            } else {
                float_mode::ordinary(|[x]| (x as f32).to_bits(), [operand(x)])
            }
        });
        Q([a, 0, b, 0])
    }

    /// All ones where a double is of one of the kinds `kinds` has a bit for: NaN, +inf, -inf, +0,
    /// -0, a positive or a negative denormal, from bit 6 down.
    pub fn is_special(q: Q, kinds: u32) -> Q {
        from_bits(bits(q).map(|x| {
            let negative = u32::from(x & SIGN != 0);
            let fraction = x & !SIGN & !EXPONENT;
            let kind = match (x & EXPONENT, fraction) {
                (EXPONENT, 1..) => 0x40,
                (EXPONENT, 0) => 0x20 >> negative,
                (0, 0) => 8 >> negative,
                (0, _) => 2 >> negative,
                _ => 0,
            };
            u64::from(w(kinds & kind != 0)) * 0x1_0000_0001
        }))
    }
}

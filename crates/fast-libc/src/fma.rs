//! `x * y + z` rounded once, for x86-64 CPUs without FMA.
//!
//! There the lifted code's `fma`, which is every PowerPC fmadd, fmsub, fnmadd and fnmsub, is a
//! call, and Zig's `MinGW` one is wrong: NaN when `z` dwarfs the product, garbage when the sum
//! nearly cancels (8% of random single-precision inputs, checked against `vfmadd`).

const FRACTION: u64 = (1 << 52) - 1;
/// A biased exponent of infinity and NaN.
const SPECIAL: i32 = 0x7FF;
/// The exponent of the smallest subnormal.
const LAST: i32 = -1074;

/// A finite value other than 0, as `mantissa * 2^exponent`.
struct Parts {
    mantissa: u128,
    exponent: i32,
    negative: bool,
}

const fn biased(v: f64) -> i32 {
    (v.to_bits() >> 52 & 0x7FF) as i32
}

const fn mantissa(v: f64) -> u128 {
    let f = v.to_bits() & FRACTION;
    (if biased(v) == 0 { f } else { f | 1 << 52 }) as u128
}

/// The exponent [`mantissa`] goes with.
const fn exponent(v: f64) -> i32 {
    let b = biased(v);
    (if b == 0 { 1 } else { b }) - 1075
}

impl Parts {
    /// Moves the top bit to bit 124.
    const fn new(mantissa: u128, exponent: i32, negative: bool) -> Self {
        let up = mantissa.leading_zeros().cast_signed() - 3;
        Self {
            mantissa: mantissa << up,
            exponent: exponent - up,
            negative,
        }
    }
}

/// `v >> by`, with the last bit set if any bit was lost.
const fn shift_sticky(v: u128, by: u32) -> u128 {
    match by {
        0 => v,
        1..128 => v >> by | (v << (128 - by) != 0) as u128,
        _ => (v != 0) as u128,
    }
}

/// `x * y + z` rounded once, to nearest even.
#[must_use]
pub fn fma(x: f64, y: f64, z: f64) -> f64 {
    // The product of two single-precision values, which is nearly every call, is exact.
    let single = |v: f64| f64::from(v as f32) == v;
    if single(x) && single(y) {
        return x * y + z;
    }
    exact(x, y, z)
}

fn exact(x: f64, y: f64, z: f64) -> f64 {
    // Infinities, NaN and zeros: the plain operations are exact, or round once.
    if biased(x) == SPECIAL || biased(y) == SPECIAL || x == 0.0 || y == 0.0 {
        return x * y + z;
    }
    if biased(z) == SPECIAL {
        return z + z;
    }
    if z == 0.0 {
        // Keeps the sign of a product too small to hold.
        return x * y;
    }
    let product = Parts::new(
        mantissa(x) * mantissa(y),
        exponent(x) + exponent(y),
        x.is_sign_negative() != y.is_sign_negative(),
    );
    let addend = Parts::new(mantissa(z), exponent(z), z.is_sign_negative());
    let (big, small) = if (addend.exponent, addend.mantissa) > (product.exponent, product.mantissa)
    {
        (addend, product)
    } else {
        (product, addend)
    };
    let aligned = shift_sticky(
        small.mantissa,
        (big.exponent - small.exponent).cast_unsigned(),
    );
    let sum = if big.negative == small.negative {
        big.mantissa + aligned
    } else {
        big.mantissa - aligned
    };
    if sum == 0 {
        return 0.0;
    }
    round(&Parts {
        mantissa: sum,
        ..big
    })
}

fn round(v: &Parts) -> f64 {
    let top = 127 - v.mantissa.leading_zeros().cast_signed();
    // The exponent of the result's last bit.
    let mut last = (v.exponent + top - 52).max(LAST);
    let drop = last - v.exponent;
    let mut m = match drop {
        ..=0 => (v.mantissa << -drop) as u64,
        1..=126 => {
            let kept = (v.mantissa >> drop) as u64;
            let (rest, half) = (v.mantissa & ((1 << drop) - 1), 1 << (drop - 1));
            kept + u64::from(rest > half || rest == half && kept & 1 == 1)
        }
        // Less than half the smallest subnormal.
        _ => 0,
    };
    if m == 1 << 53 {
        m >>= 1;
        last += 1;
    }
    let bits = if m < 1 << 52 {
        m
    } else if last + 1075 >= SPECIAL {
        f64::INFINITY.to_bits()
    } else {
        ((last + 1075) as u64) << 52 | m & FRACTION
    };
    f64::from_bits(bits | u64::from(v.negative) << 63)
}

#[cfg(all(test, target_arch = "aarch64"))]
mod tests {
    use super::{exact, fma};

    /// Against the CPU's own instruction, where the test machine has one.
    fn hardware(x: f64, y: f64, z: f64) -> f64 {
        x.mul_add(y, z)
    }

    fn check(x: f64, y: f64, z: f64) {
        let want = hardware(x, y, z);
        for got in [fma(x, y, z), exact(x, y, z)] {
            assert!(
                got.to_bits() == want.to_bits() || got.is_nan() && want.is_nan(),
                "{x:e} * {y:e} + {z:e} = {got:e}, not {want:e}"
            );
        }
    }

    #[test]
    fn matches_the_hardware() {
        let edge = [
            0.0,
            -0.0,
            1.0,
            -1.0,
            f64::MIN_POSITIVE,
            f64::from_bits(1),
            f64::from_bits(0x000F_FFFF_FFFF_FFFF),
            f64::MAX,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
            1.0 + f64::EPSILON,
            1.0 - f64::EPSILON / 2.0,
            1e-160,
            -1e155,
        ];
        for x in edge {
            for y in edge {
                for z in edge {
                    check(x, y, z);
                }
            }
        }
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for i in 0..2_000_000u32 {
            let (mut x, mut y, mut z) = (next(), next(), next());
            if i % 4 != 0 {
                // Exponents close together, where sums cancel and round.
                let near = |v: u64, spread: u64| {
                    v & !(0x7FF << 52) | (1023 - spread / 2 + (v >> 52) % spread) << 52
                };
                (x, y, z) = (near(x, 40), near(y, 40), near(z, 160));
            }
            let (x, y, mut z) = (f64::from_bits(x), f64::from_bits(y), f64::from_bits(z));
            if i % 4 == 1 {
                // All but the last bits cancel.
                z = -(x * y);
            }
            check(x, y, z);
        }
        // Results in the subnormal range.
        for i in 0..200_000u32 {
            let small = |v: u64| f64::from_bits(v & !(0x7FF << 52) | (480 + (v >> 52) % 60) << 52);
            let z = f64::from_bits(next() & (u64::MAX >> 9) | u64::from(i & 1) << 63);
            check(small(next()), small(next()), z);
        }
    }
}

//! SPU single precision, bit for bit.
//!
//! The SPU's single-precision unit is not IEEE 754. It truncates (rounds toward zero). A
//! biased exponent of 0 is zero whatever the fraction, and the only zero it produces is +0.
//! There are no infinities or NaNs: exponent 255 is an ordinary "extended range" value, and
//! a result past the largest magnitude saturates to it (`sign | 0x7FFF_FFFF`).
//!
//! The `*_exact` functions compute those rules with integers. [`Fpu`] picks a faster form
//! when the thread runs with the floating-point control register at round toward zero with
//! flush to zero (on ARM64, FPCR = [`FPCR_RZ_FZ`]; on x86-64, MXCSR with [`MXCSR_RZ_FZ`]; the
//! PS3 runtime sets it around SPU code, `spu::float_mode`): the host's
//! own single-precision op then gives the SPU's answer whenever that answer is finite and below
//! the largest single, and every other lane takes the exact form. Both give the same bits; the
//! fast one is a host instruction or a few for the common case.
//!
//! The rsqrt and reciprocal estimates ([`frsqest`], [`frest`], [`fi`]) follow the SPU's tables and
//! interpolation step exactly, so code that refines them with a Newton step gets the SPU's
//! result, not the host's correctly rounded one.

/// ARM64 FPCR with FZ (bit 24) set and RMode = round toward zero (bits 22 and 23).
pub const FPCR_RZ_FZ: u64 = 0x01C0_0000;

/// The MXCSR bits that make x86-64's single-precision ops truncate and flush: round toward zero
/// (bits 13 and 14), results flushed to zero (FTZ, bit 15) and exponent-0 operands read as zeros
/// (DAZ, bit 6). The other bits change no result: exception flags and masks.
pub const MXCSR_RZ_FZ: u32 = 0xE040;

const SIGN: u32 = 0x8000_0000;

/// True when host single-precision ops on this thread truncate and flush like the SPU.
#[inline]
pub fn host_truncates() -> bool {
    #[cfg(target_arch = "aarch64")]
    {
        let v: u64;
        // SAFETY: reading FPCR has no side effects.
        unsafe {
            core::arch::asm!("mrs {}, fpcr", out(reg) v, options(nomem, nostack, preserves_flags))
        };
        v == FPCR_RZ_FZ
    }
    #[cfg(target_arch = "x86_64")]
    {
        let mut v = 0u32;
        // SAFETY: stores MXCSR to a local.
        unsafe {
            core::arch::asm!("stmxcsr [{}]", in(reg) &raw mut v, options(nostack, preserves_flags));
        }
        v & MXCSR_RZ_FZ == MXCSR_RZ_FZ
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        false
    }
}

/// Biased exponent 0: an SPU zero.
#[inline(always)]
pub const fn is_zero(x: u32) -> bool {
    x & 0x7F80_0000 == 0
}

/// A host result the SPU agrees with: finite and below the largest single in magnitude.
#[inline(always)]
fn in_range(s: f32) -> bool {
    s.abs() < f32::MAX
}

#[inline(always)]
fn split(x: u32) -> Option<(u64, i32)> {
    let be = (x >> 23) & 0xFF;
    (be != 0).then(|| (((x & 0x7F_FFFF) | 0x80_0000) as u64, be as i32 - 150))
}

/// The exact value `sign * sig * 2^e2` (sig > 0) as an SPU single: the top 24 bits of sig
/// (truncation), saturated above the largest magnitude and flushed below the smallest.
fn pack(sign: u32, sig: u128, e2: i32) -> u32 {
    let top = 127 - sig.leading_zeros() as i32;
    let biased = top + e2 + 127;
    if biased > 255 {
        return sign | 0x7FFF_FFFF;
    }
    if biased < 1 {
        return 0;
    }
    let m24 = if top >= 23 {
        (sig >> (top - 23)) as u32
    } else {
        (sig << (23 - top)) as u32
    };
    sign | (biased as u32) << 23 | (m24 & 0x7F_FFFF)
}

/// `n * 2^e2` with the sign bit `sign`, truncated.
pub fn from_integer(sign: u32, n: u32, e2: i32) -> u32 {
    if n == 0 { 0 } else { pack(sign, n.into(), e2) }
}

/// The exact sum of two nonzero signed terms `s*m*2^e` (m < 2^48), truncated.
fn sum(s1: u32, m1: u64, e1: i32, s2: u32, m2: u64, e2: i32) -> u32 {
    let (s1, m1, e1, s2, m2, e2) = if e1 < e2 {
        (s2, m2, e2, s1, m1, e1)
    } else {
        (s1, m1, e1, s2, m2, e2)
    };
    let d = e1 - e2;
    if d > 79 {
        // Term 2 is below term 1's last bit: it only matters as a borrow.
        if s1 == s2 {
            return pack(s1, m1 as u128, e1);
        }
        return pack(s1, ((m1 as u128) << 1) - 1, e1 - 1);
    }
    let a = (m1 as u128) << d;
    let b = m2 as u128;
    if s1 == s2 {
        pack(s1, a + b, e2)
    } else if a == b {
        0
    } else if a > b {
        pack(s1, a - b, e2)
    } else {
        pack(s2, b - a, e2)
    }
}

/// `x + y`, the SPU's way.
pub fn fa_exact(x: u32, y: u32) -> u32 {
    match (split(x), split(y)) {
        (None, None) => 0,
        (None, Some(_)) => y,
        (Some(_), None) => x,
        (Some((mx, ex)), Some((my, ey))) => sum(x & SIGN, mx, ex, y & SIGN, my, ey),
    }
}

/// `x * y`, the SPU's way.
pub fn fm_exact(x: u32, y: u32) -> u32 {
    match (split(x), split(y)) {
        (Some((mx, ex)), Some((my, ey))) => pack((x ^ y) & SIGN, (mx * my) as u128, ex + ey),
        _ => 0,
    }
}

/// `(x*y ^ negp) + (z ^ negc)` with one truncation, the SPU's way. `negp` and `negc` are
/// 0 or the sign bit: fma is (0, 0), fms (0, sign), fnms (sign, 0).
pub fn fma_exact(x: u32, y: u32, z: u32, negp: u32, negc: u32) -> u32 {
    let sp = ((x ^ y) & SIGN) ^ negp;
    let sz = (z & SIGN) ^ negc;
    let zc = split(z);
    let (Some((mx, ex)), Some((my, ey))) = (split(x), split(y)) else {
        return if zc.is_some() {
            sz | (z & 0x7FFF_FFFF)
        } else {
            0
        };
    };
    let p = mx * my;
    match zc {
        None => pack(sp, p as u128, ex + ey),
        Some((mz, ez)) => sum(sp, p, ex + ey, sz, mz, ez),
    }
}

/// frsqest: the SPU's reciprocal square root estimate (its 64-entry table, the sign
/// ignored). This table and [`frest`]'s are what the hardware returns, as published by RPCS3
/// (CREDITS.md); the code isn't from there. A zero operand gives the top of the extended range.
pub fn frsqest(x: u32) -> u32 {
    const LUT: [u32; 64] = [
        0x350160, 0x34E954, 0x2F993D, 0x2F993D, 0x2AA523, 0x2AA523, 0x26190D, 0x26190D, 0x21E4F9,
        0x21E4F9, 0x1E00E9, 0x1E00E9, 0x1A5CD9, 0x1A5CD9, 0x16F8CB, 0x16F8CB, 0x13CCC0, 0x13CCC0,
        0x10CCB3, 0x10CCB3, 0x0E00AA, 0x0E00AA, 0x0B58A1, 0x0B58A1, 0x08D498, 0x08D498, 0x067491,
        0x067491, 0x043089, 0x043089, 0x020C83, 0x020C83, 0x7FFDF4, 0x7FD1DE, 0x7859C8, 0x783DBA,
        0x71559C, 0x71559C, 0x6AE57C, 0x6AE57C, 0x64F561, 0x64F561, 0x5F7149, 0x5F7149, 0x5A4D33,
        0x5A4D33, 0x55811F, 0x55811F, 0x51050F, 0x51050F, 0x4CC8FE, 0x4CC8FE, 0x48D0F0, 0x48D0F0,
        0x4510E4, 0x4510E4, 0x4180D7, 0x4180D7, 0x3E24CC, 0x3E24CC, 0x3AF4C3, 0x3AF4C3, 0x37E8BA,
        0x37E8BA,
    ];
    let exp = (x >> 23) & 0xFF;
    let rexp = if exp == 0 {
        0xFF
    } else {
        190 - exp.div_ceil(2)
    };
    rexp << 23 | (LUT[((x >> 18) & 0x3F) as usize] & 0x7F_FFFF)
}

/// frest: the SPU's reciprocal estimate (its 32-entry table, the sign kept), refined by [`fi`].
/// A zero operand (exponent 0) gives exponent 255 with the operand's sign and the table's
/// fraction, as for any other operand; a magnitude of 2^126 or more gives a zero exponent. As
/// ps3recomp's `spu_frest_ref`, and as [`frsqest`] treats exponent 0.
pub fn frest(x: u32) -> u32 {
    const LUT: [u32; 32] = [
        0x7FFBE0, 0x7F87A6, 0x70EF72, 0x708B40, 0x638B12, 0x633AEA, 0x5792C4, 0x574AA0, 0x4CCA7E,
        0x4C9262, 0x430A44, 0x42D62A, 0x3A2E12, 0x39FDFA, 0x3215E4, 0x31F1D2, 0x2AA9BE, 0x2A85AC,
        0x23D59A, 0x23BD8E, 0x1D8576, 0x1D8576, 0x17AD5A, 0x17AD5A, 0x124543, 0x124543, 0x0D392D,
        0x0D392D, 0x08851A, 0x08851A, 0x041D07, 0x041D07,
    ];
    let sign = x & SIGN;
    let exp = (x >> 23) & 0xFF;
    let rexp = if exp == 0 {
        0xFF
    } else {
        253u32.saturating_sub(exp)
    };
    sign | rexp << 23 | (LUT[((x >> 18) & 0x1F) as usize] & 0x7F_FFFF)
}

/// fi: the SPU's interpolation step that turns an estimate `est` of 1/x or 1/sqrt(x) into
/// the refined value, from the estimate's base and step fractions and 19 bits of `x`.
pub fn fi(x: u32, est: u32) -> u32 {
    let sign = est & SIGN;
    let mut exp = ((est >> 23) & 0xFF) as i32;
    let base = ((est >> 10) & 0x1FFF) as u64;
    let step = (est & 0x3FF) as u64;
    let y = (x & 0x7FFFF) as u64;
    if exp == 0 {
        return 0;
    }
    let mut m = ((1u64 << 13 | base) << 19) - step * y;
    if m < 1u64 << 32 {
        m <<= 1;
        exp -= 1;
        if exp == 0 {
            return 0;
        }
    }
    sign | (exp as u32) << 23 | ((m >> 9) as u32 & 0x7F_FFFF)
}

/// The order fcgt and fceq compare in: exponent 0 is zero, otherwise sign and magnitude.
#[inline(always)]
pub fn key(x: u32) -> i64 {
    if is_zero(x) {
        0
    } else if x & SIGN != 0 {
        -((x & 0x7FFF_FFFF) as i64)
    } else {
        (x & 0x7FFF_FFFF) as i64
    }
}

/// fcgt for one lane: all ones when `x > y`.
#[inline(always)]
pub fn fcgt(x: u32, y: u32) -> u32 {
    ((key32(x) > key32(y)) as u32).wrapping_neg()
}

/// [`key`] in 32 bits and without branches (a magnitude below 2^31 and its negation
/// both fit), so a lane-wise fcgt vectorizes.
#[inline(always)]
pub fn key32(x: u32) -> i32 {
    let neg = (x as i32) >> 31;
    (((x & 0x7FFF_FFFF) as i32 ^ neg).wrapping_sub(neg)) & !(zero_mask(x) as i32)
}

/// The SPU's single-precision ops for one thread, with the fast path chosen once.
#[derive(Clone, Copy, Debug)]
pub struct Fpu {
    fast: bool,
}

impl Fpu {
    /// For the calling thread: the fast path when its FPCR or MXCSR truncates and
    /// flushes. Reading MXCSR goes through memory: ask once per kernel, not per op.
    pub fn current() -> Self {
        Self {
            fast: host_truncates(),
        }
    }

    /// The exact integer forms only, whatever the FPCR or MXCSR says.
    pub fn exact() -> Self {
        Self { fast: false }
    }

    #[inline(always)]
    pub fn fa(self, x: u32, y: u32) -> u32 {
        if self.fast {
            let (r, bad) = fa_host(x, y);
            if bad == 0 {
                return r;
            }
        }
        fa_exact(x, y)
    }

    #[inline(always)]
    pub fn fs(self, x: u32, y: u32) -> u32 {
        self.fa(x, y ^ SIGN)
    }

    #[inline(always)]
    pub fn fm(self, x: u32, y: u32) -> u32 {
        if self.fast {
            let (r, bad) = fm_host(x, y);
            if bad == 0 {
                return r;
            }
        }
        fm_exact(x, y)
    }

    #[inline(always)]
    fn fma_gen(self, x: u32, y: u32, z: u32, negp: u32, negc: u32) -> u32 {
        if self.fast {
            let (r, bad) = fma_host(x, y, z, negp, negc);
            if bad == 0 {
                return r;
            }
        }
        fma_exact(x, y, z, negp, negc)
    }

    /// `x*y + z`
    #[inline(always)]
    pub fn fma(self, x: u32, y: u32, z: u32) -> u32 {
        self.fma_gen(x, y, z, 0, 0)
    }

    /// `x*y - z`
    #[inline(always)]
    pub fn fms(self, x: u32, y: u32, z: u32) -> u32 {
        self.fma_gen(x, y, z, 0, SIGN)
    }

    /// `z - x*y`
    #[inline(always)]
    pub fn fnms(self, x: u32, y: u32, z: u32) -> u32 {
        self.fma_gen(x, y, z, SIGN, 0)
    }

    /// [`Fpu::fa`] on four lanes. The fast path is one [`lanes::Block`] op and one branch on
    /// whether every lane is one the SPU agrees with; otherwise each lane goes through
    /// [`Fpu::fa`]. Same bits either way.
    #[inline(always)]
    pub fn fa4(self, x: [u32; 4], y: [u32; 4]) -> [u32; 4] {
        #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
        if self.fast {
            let mut b = lanes::Block::new();
            let r = b.fa(lanes::v(x), lanes::v(y));
            if b.in_range() {
                return lanes::q(r);
            }
        }
        self.fa4_lanes(x, y)
    }

    #[cold]
    #[inline(never)]
    fn fa4_lanes(self, x: [u32; 4], y: [u32; 4]) -> [u32; 4] {
        [0, 1, 2, 3].map(|i| self.fa(x[i], y[i]))
    }

    /// [`Fpu::fs`] on four lanes.
    #[inline(always)]
    pub fn fs4(self, x: [u32; 4], y: [u32; 4]) -> [u32; 4] {
        self.fa4(x, y.map(|w| w ^ SIGN))
    }

    /// [`Fpu::fm`] on four lanes, as [`Fpu::fa4`] does it.
    #[inline(always)]
    pub fn fm4(self, x: [u32; 4], y: [u32; 4]) -> [u32; 4] {
        #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
        if self.fast {
            let mut b = lanes::Block::new();
            let r = b.fm(lanes::v(x), lanes::v(y));
            if b.in_range() {
                return lanes::q(r);
            }
        }
        self.fm4_lanes(x, y)
    }

    #[cold]
    #[inline(never)]
    fn fm4_lanes(self, x: [u32; 4], y: [u32; 4]) -> [u32; 4] {
        [0, 1, 2, 3].map(|i| self.fm(x[i], y[i]))
    }

    /// [`Fpu::fma`] (`negp` 0) or [`Fpu::fnms`] (`negp` the sign bit) on four lanes, as
    /// [`Fpu::fa4`] does it.
    #[inline(always)]
    fn fma4_gen(self, x: [u32; 4], y: [u32; 4], z: [u32; 4], negp: u32) -> [u32; 4] {
        #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
        if self.fast {
            let (vx, vy, vz) = (lanes::v(x), lanes::v(y), lanes::v(z));
            let mut b = lanes::Block::new();
            let r = if negp == 0 {
                b.fma(vx, vy, vz)
            } else {
                b.fnms(vx, vy, vz)
            };
            if b.in_range() {
                return lanes::q(r);
            }
        }
        self.fma4_lanes(x, y, z, negp)
    }

    #[cold]
    #[inline(never)]
    fn fma4_lanes(self, x: [u32; 4], y: [u32; 4], z: [u32; 4], negp: u32) -> [u32; 4] {
        [0, 1, 2, 3].map(|i| self.fma_gen(x[i], y[i], z[i], negp, 0))
    }

    /// [`Fpu::fma`] on four lanes: `x*y + z`.
    #[inline(always)]
    pub fn fma4(self, x: [u32; 4], y: [u32; 4], z: [u32; 4]) -> [u32; 4] {
        self.fma4_gen(x, y, z, 0)
    }

    /// [`Fpu::fnms`] on four lanes: `z - x*y`.
    #[inline(always)]
    pub fn fnms4(self, x: [u32; 4], y: [u32; 4], z: [u32; 4]) -> [u32; 4] {
        self.fma4_gen(x, y, z, SIGN)
    }
}

// The fast path for one lane, without branches: the host op's result made an SPU result
// (an exponent-0 word made +0) and a mask, all ones when the host result can't stand for
// the SPU's (it's past the largest single, infinite or NaN) and the exact form must run.
// They need the mode [`Fpu::current`] checks for.

/// The host's ops as the thread's mode has them.
#[cfg(not(target_arch = "x86_64"))]
mod host {
    #[inline(always)]
    pub fn add(a: f32, b: f32) -> f32 {
        a + b
    }
    #[inline(always)]
    pub fn mul(a: f32, b: f32) -> f32 {
        a * b
    }
    /// `a*b + c`, one rounding.
    #[inline(always)]
    pub fn mul_add(a: f32, b: f32, c: f32) -> f32 {
        a.mul_add(b, c)
    }
}
#[cfg(target_arch = "x86_64")]
use sse::scalar as host;

/// All ones when `x` is an SPU zero (biased exponent 0), else 0.
#[inline(always)]
fn zero_mask(x: u32) -> u32 {
    // The exponent field minus one is negative only when it's 0 (it's below 2^31).
    (((x & 0x7F80_0000) as i32).wrapping_sub(1) >> 31) as u32
}

/// Any word of biased exponent 0 made +0, without a branch.
#[inline(always)]
fn flush_mask(r: u32) -> u32 {
    r & !zero_mask(r)
}

/// All ones when `!in_range(s)`.
#[inline(always)]
fn out_of_range(s: f32) -> u32 {
    (!in_range(s) as u32).wrapping_neg()
}

#[inline(always)]
fn fa_host(x: u32, y: u32) -> (u32, u32) {
    let s = host::add(f32::from_bits(x), f32::from_bits(y));
    (flush_mask(s.to_bits()), out_of_range(s))
}

/// A zero operand gives 0 whatever the other is (the host's 0 * inf would be NaN).
#[inline(always)]
fn fm_host(x: u32, y: u32) -> (u32, u32) {
    let z = zero_mask(x) | zero_mask(y);
    let s = host::mul(f32::from_bits(x), f32::from_bits(y));
    (flush_mask(s.to_bits()) & !z, out_of_range(s) & !z)
}

/// A zero product gives the addend (+0 if it's a zero) whatever the host computes.
#[inline(always)]
fn fma_host(x: u32, y: u32, z: u32, negp: u32, negc: u32) -> (u32, u32) {
    let zi = (z ^ negc) & !zero_mask(z);
    let p0 = zero_mask(x) | zero_mask(y);
    let s = host::mul_add(
        f32::from_bits(x ^ negp),
        f32::from_bits(y),
        f32::from_bits(zi),
    );
    (
        (flush_mask(s.to_bits()) & !p0) | (zi & p0),
        out_of_range(s) & !p0,
    )
}

/// The fast path a quadword at a time, in NEON: the host's four-lane op, its exponent-0
/// lanes made +0, and a note of whether every lane so far was finite and below the largest
/// single, the lanes where the host op gives the SPU's bits (the rule [`Fpu`]'s fast path
/// follows a lane at a time). It needs the FPCR [`Fpu::current`] checks for
/// ([`host_truncates`]).
///
/// A [`neon::Block`] can run one op ([`Fpu::fa4`] and the other four-lane forms do) or a
/// whole chain of them: when [`neon::Block::in_range`] is false at the end, the caller redoes
/// the chain with the exact forms, so it must not have written anything in between. A zero
/// operand of fm or fma is not special-cased: zero times an extended-range value is a NaN on
/// the host, out of range, so that lane takes the exact form like any other.
///
/// [`sse`] is the same for x86-64, and [`lanes`] is the one the build has.
#[cfg(target_arch = "aarch64")]
pub mod neon {
    use core::arch::aarch64::*;

    // SAFETY (every unsafe block in this module): NEON is part of the aarch64 baseline, so
    // these intrinsics are always available, none of them touches memory, and the
    // transmutes are between [u32; 4] and NEON vectors of the same size with no invalid
    // bit patterns.

    /// Four SPU words in one NEON register.
    pub type V = uint32x4_t;

    /// The words of `q` in a NEON register.
    #[inline(always)]
    pub fn v(q: [u32; 4]) -> V {
        unsafe { core::mem::transmute::<[u32; 4], V>(q) }
    }

    /// The words of a NEON register.
    #[inline(always)]
    pub fn q(v: V) -> [u32; 4] {
        unsafe { core::mem::transmute::<V, [u32; 4]>(v) }
    }

    #[inline(always)]
    fn f(v: V) -> float32x4_t {
        unsafe { vreinterpretq_f32_u32(v) }
    }

    /// See the module docs. `ok` has every bit set in each lane where every result so far
    /// was in range.
    #[derive(Clone, Copy, Debug)]
    pub struct Block {
        ok: V,
    }

    impl Default for Block {
        #[inline(always)]
        fn default() -> Self {
            Self::new()
        }
    }

    impl Block {
        #[inline(always)]
        pub fn new() -> Self {
            Self {
                ok: unsafe { vdupq_n_u32(!0) },
            }
        }

        /// True when every result since [`Block::new`] is the SPU's.
        #[inline(always)]
        pub fn in_range(&self) -> bool {
            unsafe { vminvq_u32(self.ok) == !0 }
        }

        /// Notes whether each lane of `s` is in range and returns it with its exponent-0
        /// lanes made +0.
        #[inline(always)]
        fn done(&mut self, s: float32x4_t) -> V {
            unsafe {
                self.ok = vandq_u32(self.ok, vcaltq_f32(s, vdupq_n_f32(f32::MAX)));
                let bits = vreinterpretq_u32_f32(s);
                vandq_u32(bits, vtstq_u32(bits, vdupq_n_u32(0x7F80_0000)))
            }
        }

        /// fa: `a + b`.
        #[inline(always)]
        pub fn fa(&mut self, a: V, b: V) -> V {
            self.done(unsafe { vaddq_f32(f(a), f(b)) })
        }

        /// fs: `a - b`.
        #[inline(always)]
        pub fn fs(&mut self, a: V, b: V) -> V {
            self.done(unsafe { vsubq_f32(f(a), f(b)) })
        }

        /// fm: `a * b`.
        #[inline(always)]
        pub fn fm(&mut self, a: V, b: V) -> V {
            self.done(unsafe { vmulq_f32(f(a), f(b)) })
        }

        /// fma: `a*b + c`, one rounding.
        #[inline(always)]
        pub fn fma(&mut self, a: V, b: V, c: V) -> V {
            self.done(unsafe { vfmaq_f32(f(c), f(a), f(b)) })
        }

        /// fnms: `c - a*b`, one rounding.
        #[inline(always)]
        pub fn fnms(&mut self, a: V, b: V, c: V) -> V {
            self.done(unsafe { vfmsq_f32(f(c), f(a), f(b)) })
        }

        /// Notes whether each lane of `s` is in range and returns it as the host left it.
        #[inline(always)]
        fn noted(&mut self, s: float32x4_t) -> V {
            unsafe {
                self.ok = vandq_u32(self.ok, vcaltq_f32(s, vdupq_n_f32(f32::MAX)));
                vreinterpretq_u32_f32(s)
            }
        }

        /// [`Block::fm`] without making exponent-0 lanes +0, for a value that only feeds
        /// further ops: under the FPCR [`super::host_truncates`] needs, the host already
        /// flushes exponent-0 results, so such a lane is a zero that may be -0 where the SPU
        /// has +0. The ops here treat -0 like +0 except in the sign of a zero result, so the
        /// difference never reaches a nonzero lane. Pass the chain's last values through
        /// [`flush`] before storing or comparing them. Keeping the flush off the chain takes
        /// two instructions a step off its dependency path.
        #[inline(always)]
        pub fn fm_unflushed(&mut self, a: V, b: V) -> V {
            self.noted(unsafe { vmulq_f32(f(a), f(b)) })
        }

        /// [`Block::fma`] without making exponent-0 lanes +0; see [`Block::fm_unflushed`].
        #[inline(always)]
        pub fn fma_unflushed(&mut self, a: V, b: V, c: V) -> V {
            self.noted(unsafe { vfmaq_f32(f(c), f(a), f(b)) })
        }
    }

    /// Makes `v`'s exponent-0 lanes +0: what every flushing [`Block`] op does to its result,
    /// for the end of an unflushed chain ([`Block::fm_unflushed`]).
    #[inline(always)]
    pub fn flush(v: V) -> V {
        unsafe { vandq_u32(v, vtstq_u32(v, vdupq_n_u32(0x7F80_0000))) }
    }
}

/// [`neon`] for x86-64: the same names, rules and bits, in baseline SSE2.
///
/// The arithmetic is inline assembly, not intrinsics. Rust and LLVM assume MXCSR is at its
/// default (round to nearest, denormals kept), and an intrinsic such as `_mm_add_ps` is an
/// ordinary LLVM `fadd`: the compiler may evaluate it at build time with that rounding, rewrite
/// it, or move it across the code that sets the mode. An `asm!` block's instructions run as
/// written. These don't say `pure`, so the compiler must also keep them, in order with the asm
/// that reads or writes MXCSR, wherever they are inlined. They don't say `preserves_flags`
/// either: the exception flags it promises to keep include MXCSR's, which every op here may
/// set. What isn't arithmetic (bit logic, integer compares) doesn't depend on MXCSR and is
/// intrinsics.
///
/// SSE2 has no fused multiply-add, and `f32::mul_add` without FMA calls a library routine that
/// needn't follow the mode. [`sse::Block::fma`] goes through doubles instead, and is exact:
///
/// * A single has 24 significant bits, so a product of two has at most 48 and is exact in a
///   double (53).
/// * The double sum is the exact sum truncated to 53 bits. The conversion truncates that to 24.
///   Every 24-bit value is also a 53-bit value, so the largest one not above the exact
///   magnitude is still not above the truncated one: two truncations toward zero are one.
/// * Nonzero products and sums here lie between 2^-300 and 2^257 in magnitude, inside a
///   double's normal range, so nothing overflows or is flushed before the conversion. The
///   conversion flushes below 2^-126, as the SPU does, and at 2^128 or more it gives the largest
///   single, which is out of range here and goes to the exact form.
/// * DAZ makes an exponent-0 single a zero when it's widened. An extended-range one becomes an
///   infinity or a NaN, and so does every result it reaches, which is out of range.
#[cfg(target_arch = "x86_64")]
pub mod sse {
    use core::arch::asm;
    use core::arch::x86_64::*;

    // SAFETY (every unsafe block in this module): SSE2 is part of the x86-64 baseline, so these
    // instructions are always available. None of them touches memory or the stack; the asm blocks
    // write only their operands and MXCSR's exception flags. The transmutes are between
    // [u32; 4] and a vector of the same size with no invalid bit patterns.

    /// Four SPU words in one SSE register.
    pub type V = __m128i;

    /// The words of `q` in an SSE register.
    #[inline(always)]
    pub fn v(q: [u32; 4]) -> V {
        unsafe { core::mem::transmute::<[u32; 4], V>(q) }
    }

    /// The words of an SSE register.
    #[inline(always)]
    pub fn q(v: V) -> [u32; 4] {
        unsafe { core::mem::transmute::<V, [u32; 4]>(v) }
    }

    /// One host op on a register of either width: `a = a op b`.
    macro_rules! op {
        ($op:literal, $a:expr, $b:expr) => {{
            let mut r = $a;
            unsafe {
                asm!(concat!($op, " {}, {}"), inout(xmm_reg) r, in(xmm_reg) $b, options(nomem, nostack));
            }
            r
        }};
    }

    /// `a*b + c` in four lanes with one truncation, two lanes at a time (see the module docs).
    #[inline(always)]
    fn mul_add(a: V, b: V, c: V) -> V {
        let r;
        unsafe {
            asm!(
                "cvtps2pd {lo}, {a}",
                "cvtps2pd {t}, {b}",
                "mulpd {lo}, {t}",
                "cvtps2pd {t}, {c}",
                "addpd {lo}, {t}",
                "cvtpd2ps {lo}, {lo}",
                "movhlps {a}, {a}",
                "movhlps {b}, {b}",
                "movhlps {c}, {c}",
                "cvtps2pd {a}, {a}",
                "cvtps2pd {b}, {b}",
                "mulpd {a}, {b}",
                "cvtps2pd {c}, {c}",
                "addpd {a}, {c}",
                "cvtpd2ps {a}, {a}",
                "movlhps {lo}, {a}",
                a = inout(xmm_reg) a => _,
                b = inout(xmm_reg) b => _,
                c = inout(xmm_reg) c => _,
                lo = out(xmm_reg) r,
                t = out(xmm_reg) _,
                options(nomem, nostack),
            );
        }
        r
    }

    /// One lane's ops, for [`super::Fpu`]'s scalar forms.
    pub(super) mod scalar {
        use super::asm;

        #[inline(always)]
        pub fn add(a: f32, b: f32) -> f32 {
            op!("addss", a, b)
        }
        #[inline(always)]
        pub fn mul(a: f32, b: f32) -> f32 {
            op!("mulss", a, b)
        }
        /// `a*b + c`, one truncation. Packed converts of whatever the second lane holds: the
        /// scalar ones would wait for their destination's old value.
        #[inline(always)]
        pub fn mul_add(a: f32, b: f32, c: f32) -> f32 {
            let r;
            unsafe {
                asm!(
                    "cvtps2pd {a}, {a}",
                    "cvtps2pd {b}, {b}",
                    "mulsd {a}, {b}",
                    "cvtps2pd {c}, {c}",
                    "addsd {a}, {c}",
                    "cvtpd2ps {a}, {a}",
                    a = inout(xmm_reg) a => r,
                    b = inout(xmm_reg) b => _,
                    c = inout(xmm_reg) c => _,
                    options(nomem, nostack),
                );
            }
            r
        }
    }

    #[inline(always)]
    fn neg(v: V) -> V {
        unsafe { _mm_xor_si128(v, _mm_set1_epi32(i32::MIN)) }
    }

    /// As [`super::neon::Block`]. `ok` has every bit set in each lane where every result so far
    /// was in range.
    #[derive(Clone, Copy, Debug)]
    pub struct Block {
        ok: V,
    }

    impl Default for Block {
        #[inline(always)]
        fn default() -> Self {
            Self::new()
        }
    }

    impl Block {
        #[inline(always)]
        pub fn new() -> Self {
            Self {
                ok: unsafe { _mm_set1_epi32(!0) },
            }
        }

        /// True when every result since [`Block::new`] is the SPU's.
        #[inline(always)]
        pub fn in_range(&self) -> bool {
            unsafe { _mm_movemask_epi8(self.ok) == 0xFFFF }
        }

        /// Notes whether each lane of `s` is in range and returns it as the host left it.
        /// Magnitudes order as integers, infinities and NaNs above the largest single.
        #[inline(always)]
        fn noted(&mut self, s: V) -> V {
            unsafe {
                let magnitude = _mm_and_si128(s, _mm_set1_epi32(i32::MAX));
                let below = _mm_cmpgt_epi32(_mm_set1_epi32(0x7F7F_FFFF), magnitude);
                self.ok = _mm_and_si128(self.ok, below);
            }
            s
        }

        /// [`Block::noted`] with -0 made +0. With FTZ no other exponent-0 word but +0 comes
        /// out of an op, so this is [`flush`] for less.
        #[inline(always)]
        fn done(&mut self, s: V) -> V {
            let s = self.noted(s);
            unsafe { _mm_andnot_si128(_mm_cmpeq_epi32(s, _mm_set1_epi32(i32::MIN)), s) }
        }

        /// fa: `a + b`.
        #[inline(always)]
        pub fn fa(&mut self, a: V, b: V) -> V {
            self.done(op!("addps", a, b))
        }

        /// fs: `a - b`.
        #[inline(always)]
        pub fn fs(&mut self, a: V, b: V) -> V {
            self.done(op!("subps", a, b))
        }

        /// fm: `a * b`.
        #[inline(always)]
        pub fn fm(&mut self, a: V, b: V) -> V {
            self.done(op!("mulps", a, b))
        }

        /// fma: `a*b + c`, one rounding.
        #[inline(always)]
        pub fn fma(&mut self, a: V, b: V, c: V) -> V {
            self.done(mul_add(a, b, c))
        }

        /// fnms: `c - a*b`, one rounding.
        #[inline(always)]
        pub fn fnms(&mut self, a: V, b: V, c: V) -> V {
            self.done(mul_add(neg(a), b, c))
        }

        /// [`Block::fm`] without making -0 lanes +0, for a value that only feeds further ops:
        /// `neon::Block::fm_unflushed` says when that is right.
        #[inline(always)]
        pub fn fm_unflushed(&mut self, a: V, b: V) -> V {
            self.noted(op!("mulps", a, b))
        }

        /// [`Block::fma`] without making -0 lanes +0; see [`Block::fm_unflushed`].
        #[inline(always)]
        pub fn fma_unflushed(&mut self, a: V, b: V, c: V) -> V {
            self.noted(mul_add(a, b, c))
        }
    }

    /// Makes `v`'s exponent-0 lanes +0, for the end of an unflushed chain
    /// ([`Block::fm_unflushed`]).
    #[inline(always)]
    pub fn flush(v: V) -> V {
        unsafe {
            let exponent = _mm_and_si128(v, _mm_set1_epi32(0x7F80_0000));
            _mm_andnot_si128(_mm_cmpeq_epi32(exponent, _mm_setzero_si128()), v)
        }
    }
}

/// The four-lane fast path of the processor this build is for.
#[cfg(target_arch = "aarch64")]
pub use neon as lanes;
#[cfg(target_arch = "x86_64")]
pub use sse as lanes;

#[cfg(test)]
mod tests {
    use super::*;

    fn f(x: f32) -> u32 {
        x.to_bits()
    }

    #[test]
    fn exact_forms_truncate() {
        // 1/3 rounds up to nearest; the SPU truncates.
        let third = fm_exact(f(1.0), f(1.0 / 3.0));
        assert_eq!(third, f(1.0 / 3.0));
        let a = f(1.0);
        let b = f(f32::EPSILON / 2.0 * 1.5); // 0.75 ulp of 1.0: nearest gives 1 + ulp
        assert_eq!(fa_exact(a, b), f(1.0));
        assert_eq!(fa_exact(f(-1.0), f(1.0)), 0);
        assert_eq!(fm_exact(f(-1.0), 0), 0);
    }

    #[test]
    fn exact_forms_saturate_and_flush() {
        let big = 0x7F7F_FFFF; // f32::MAX
        assert_eq!(fa_exact(big, big), 0x7FFF_FFFF);
        assert_eq!(fm_exact(big | SIGN, big), 0xFFFF_FFFF);
        let tiny = 0x0080_0000; // smallest normal
        assert_eq!(fm_exact(tiny, f(0.5)), 0);
        // A denormal pattern is a zero operand.
        assert_eq!(fa_exact(0x0000_0001, f(2.0)), f(2.0));
        // Extended range is ordinary: exponent 255 times one half.
        assert_eq!(fm_exact(0x7F80_0000, f(0.5)), 0x7F00_0000);
    }

    #[test]
    fn fma_forms() {
        assert_eq!(fma_exact(f(2.0), f(3.0), f(1.0), 0, 0), f(7.0));
        assert_eq!(fma_exact(f(2.0), f(3.0), f(1.0), 0, SIGN), f(5.0));
        assert_eq!(fma_exact(f(2.0), f(3.0), f(1.0), SIGN, 0), f(-5.0));
        // A zero product gives the addend, with a zero made +0.
        assert_eq!(fma_exact(0, f(3.0), f(-1.5), 0, 0), f(-1.5));
        assert_eq!(fma_exact(0, f(3.0), f(-0.0), 0, 0), 0);
        assert_eq!(fma_exact(f(2.0), f(-3.0), f(6.0), 0, 0), 0);
    }

    #[test]
    fn rsqrt_estimate_refines() {
        // frsqest, fi and one Newton step, as compiled SPU code computes 1/sqrt(x).
        let fpu = Fpu::exact();
        for x in [1.0f32, 2.0, 4.0, 10.0, 12345.0, 0.03] {
            let xb = f(x);
            let e = fi(xb, frsqest(xb));
            let e2 = fpu.fm(e, e);
            let h = fpu.fm(e, f(0.5));
            let r = fpu.fnms(xb, e2, f(1.0));
            let y = f32::from_bits(fpu.fma(r, h, e));
            let want = 1.0 / x.sqrt();
            assert!((y - want).abs() <= want * 1e-6, "{x}: {y} vs {want}");
        }
        assert_eq!(frsqest(0) >> 23, 0xFF);
    }

    #[test]
    fn reciprocal_estimate_refines() {
        // frest, fi and one Newton step, as compiled SPU code computes 1/x.
        let fpu = Fpu::exact();
        for x in [1.0f32, -2.0, 3.0, 10.0, 12345.0, 0.03, -7.5e-3] {
            let xb = f(x);
            let e = fi(xb, frest(xb));
            let r = fpu.fnms(xb, e, f(1.0));
            let y = f32::from_bits(fpu.fma(r, e, e));
            let want = 1.0 / x;
            assert!((y - want).abs() <= want.abs() * 1e-6, "{x}: {y} vs {want}");
        }
        // Exponent 0: exponent 255 and the table's fraction, as spu_frest_ref (spu_helpers.h).
        assert_eq!(frest(0), 0x7FFF_FBE0);
        assert_eq!(frest(SIGN), 0xFFFF_FBE0);
        assert_eq!(
            frest(0x007C_0000),
            0x7F84_1D07,
            "a denormal takes its table entry"
        );
        assert_eq!(fi(0, frest(0)), 0x7FFF_F800);
        // 2^126 and up: the reciprocal's exponent is 0.
        assert_eq!(frest(f(2f32.powi(126))) >> 23, 0);
        assert_eq!(frest(f(1.0)) >> 23, 126);
    }

    #[test]
    fn compares_follow_the_spu() {
        assert_eq!(fcgt(f(1.0), f(-1.0)), !0);
        assert_eq!(fcgt(0x0000_0001, 0), 0); // a denormal pattern is zero
        assert_eq!(fcgt(f(-0.0), 0), 0);
        assert_eq!(fcgt(0x7F80_0000, 0x7F7F_FFFF), !0); // extended range is larger
        // The 32-bit key orders like the 64-bit one, edges and a sweep of patterns.
        let mut s = 0x2545_F491_4F6C_DD1Du64;
        let edges = [
            0,
            SIGN,
            1,
            SIGN | 1,
            0x0080_0000,
            0x8080_0000,
            0x7FFF_FFFF,
            !0,
        ];
        let words = edges.into_iter().chain((0..100_000).map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s as u32
        }));
        let words: Vec<u32> = words.collect();
        for w in words.windows(2) {
            assert_eq!(key32(w[0]) as i64, key(w[0]), "{:08X}", w[0]);
            let want = if key(w[0]) > key(w[1]) { !0 } else { 0 };
            assert_eq!(fcgt(w[0], w[1]), want, "{:08X} {:08X}", w[0], w[1]);
        }
    }

    /// The calling thread's FPCR or MXCSR.
    #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
    fn mode() -> u64 {
        #[cfg(target_arch = "aarch64")]
        // SAFETY: reading FPCR has no side effects.
        unsafe {
            let v: u64;
            core::arch::asm!("mrs {}, fpcr", out(reg) v);
            v
        }
        #[cfg(target_arch = "x86_64")]
        // SAFETY: stores MXCSR to a local.
        unsafe {
            let mut v = 0u32;
            core::arch::asm!("stmxcsr [{}]", in(reg) &raw mut v);
            v.into()
        }
    }

    #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
    fn set_mode(v: u64) {
        #[cfg(target_arch = "aarch64")]
        // SAFETY: this thread's FPCR; `in_spu_mode` puts the old one back.
        unsafe {
            core::arch::asm!("msr fpcr, {}", in(reg) v);
        }
        #[cfg(target_arch = "x86_64")]
        // SAFETY: this thread's MXCSR, a value with no reserved bits; as above.
        unsafe {
            let v = v as u32;
            core::arch::asm!("ldmxcsr [{}]", in(reg) &raw const v);
        }
    }

    /// Runs `f` on a new thread in the mode the runtime runs SPU code in, and puts the thread's
    /// own mode back, also when `f` panics.
    #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
    fn in_spu_mode(f: impl FnOnce() + Send + 'static) {
        struct Restore(u64);
        impl Drop for Restore {
            fn drop(&mut self) {
                set_mode(self.0);
            }
        }
        std::thread::spawn(move || {
            assert!(!host_truncates());
            let before = mode();
            {
                let _restore = Restore(before);
                #[cfg(target_arch = "aarch64")]
                set_mode(FPCR_RZ_FZ);
                #[cfg(target_arch = "x86_64")]
                set_mode(SPU_MXCSR_RZFZ);
                assert!(host_truncates());
                f();
                assert!(host_truncates());
            }
            assert!(!host_truncates());
        })
        .join()
        .unwrap();
    }

    /// spu_helpers.h's `SPU_MXCSR_RZFZ`, what `spu::float_mode` loads: the bits
    /// [`host_truncates`] asks for, with every exception masked.
    #[cfg(target_arch = "x86_64")]
    const SPU_MXCSR_RZFZ: u64 = 0xFFC0;

    /// All three of round toward zero, FTZ and DAZ are needed. Exception flags, which any op may
    /// set, and the exception masks don't matter.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn mxcsr_mode_needs_every_bit() {
        in_spu_mode(|| {
            for (v, want) in [
                (SPU_MXCSR_RZFZ, true),
                (SPU_MXCSR_RZFZ | 0x3F, true),
                (0x1F80, false), // the default
                (0x9FC0, false), // round to nearest
                (0xBFC0, false), // round down
                (0xDFC0, false), // round up
                (0x7FC0, false), // no FTZ
                (0xFF80, false), // no DAZ
            ] {
                set_mode(v);
                let got = host_truncates();
                set_mode(SPU_MXCSR_RZFZ);
                assert_eq!(got, want, "{v:X}");
            }
        });
    }

    #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
    const EDGES: [u32; 26] = [
        0,
        SIGN,
        1, // exponent 0 with a fraction: flushed on the way in
        SIGN | 1,
        0x007F_FFFF, // the largest exponent-0 pattern
        0x0080_0000, // the smallest normal
        0x8080_0000,
        0x0080_0001,
        0x00FF_FFFF,
        0x3F00_0000, // 0.5
        0x3F80_0000, // 1.0
        0xBF80_0000,
        0x3F80_0001,
        0x3EAA_AAAB, // 1/3, which round to nearest would round up
        0x3400_0000, // 1 ulp of 1.0
        0x33C0_0000, // 0.75 ulp of 1.0: truncated away, kept by round to nearest
        0x4000_0000,
        0x7F00_0000,
        0x7F7F_FFFE,
        0x7F7F_FFFF, // the largest single
        0xFF7F_FFFF,
        0x7F80_0000, // extended range: infinity on the host
        0xFF80_0000,
        0x7FC0_0000, // extended range: NaN on the host
        0x7FFF_FFFF,
        !0,
    ];

    /// Every [`Fpu`] op, one lane and four, against the exact forms.
    #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
    fn fast_is_exact(fast: Fpu, x: [u32; 4], y: [u32; 4], z: [u32; 4]) {
        let exact = Fpu::exact();
        let (x, y, z) = std::hint::black_box((x, y, z));
        let lanes = |g: &dyn Fn(u32, u32, u32) -> u32| [0, 1, 2, 3].map(|i| g(x[i], y[i], z[i]));
        let fa = lanes(&|x, y, _| exact.fa(x, y));
        let fs = lanes(&|x, y, _| exact.fs(x, y));
        let fm = lanes(&|x, y, _| exact.fm(x, y));
        let fma = lanes(&|x, y, z| exact.fma(x, y, z));
        let fms = lanes(&|x, y, z| exact.fms(x, y, z));
        let fnms = lanes(&|x, y, z| exact.fnms(x, y, z));
        for (op, got, want) in [
            ("fa", lanes(&|x, y, _| fast.fa(x, y)), fa),
            ("fs", lanes(&|x, y, _| fast.fs(x, y)), fs),
            ("fm", lanes(&|x, y, _| fast.fm(x, y)), fm),
            ("fma", lanes(&|x, y, z| fast.fma(x, y, z)), fma),
            ("fms", lanes(&|x, y, z| fast.fms(x, y, z)), fms),
            ("fnms", lanes(&|x, y, z| fast.fnms(x, y, z)), fnms),
            ("fa4", fast.fa4(x, y), fa),
            ("fs4", fast.fs4(x, y), fs),
            ("fm4", fast.fm4(x, y), fm),
            ("fma4", fast.fma4(x, y, z), fma),
            ("fnms4", fast.fnms4(x, y, z), fnms),
        ] {
            assert!(
                got == want,
                "{op} {x:08X?} {y:08X?} {z:08X?}: {got:08X?}, not {want:08X?}"
            );
        }
    }

    /// [`lanes::Block`] ops on every combination of edge values (each splatted to all four
    /// lanes, so the block's range note is that combination's): where the block says its
    /// result is in range, it is the exact form's, and the edges the rule must send to the
    /// exact form do go there.
    #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
    #[test]
    fn block_edges_match_exact() {
        in_spu_mode(|| {
            const MAX: u32 = 0x7F7F_FFFF;
            let exact = Fpu::exact();
            fn s(q: [u32; 4]) -> lanes::V {
                lanes::v(q)
            }
            type Op = fn(&mut lanes::Block, lanes::V, lanes::V, lanes::V) -> lanes::V;
            let (mut kept, mut redone) = (0, 0);
            for &x in &EDGES {
                for &y in &EDGES {
                    for &z in &EDGES {
                        let ops: [(&str, Op, u32); 7] = [
                            ("fa", |b, x, y, _| b.fa(x, y), exact.fa(x, y)),
                            ("fs", |b, x, y, _| b.fs(x, y), exact.fs(x, y)),
                            ("fm", |b, x, y, _| b.fm(x, y), exact.fm(x, y)),
                            ("fma", |b, x, y, z| b.fma(x, y, z), exact.fma(x, y, z)),
                            ("fnms", |b, x, y, z| b.fnms(x, y, z), exact.fnms(x, y, z)),
                            (
                                "fm_unflushed",
                                |b, x, y, _| lanes::flush(b.fm_unflushed(x, y)),
                                exact.fm(x, y),
                            ),
                            (
                                "fma_unflushed",
                                |b, x, y, z| lanes::flush(b.fma_unflushed(x, y, z)),
                                exact.fma(x, y, z),
                            ),
                        ];
                        for (name, op, want) in ops {
                            let mut b = lanes::Block::new();
                            let r = op(&mut b, s([x; 4]), s([y; 4]), s([z; 4]));
                            if b.in_range() {
                                assert_eq!(
                                    lanes::q(r),
                                    [want; 4],
                                    "{name} {x:08X} {y:08X} {z:08X}"
                                );
                                kept += 1;
                            } else {
                                redone += 1;
                            }
                        }
                    }
                }
            }
            assert!(
                kept > 10_000 && redone > 10_000,
                "{kept} kept, {redone} redone"
            );

            // The cases the rule turns on, one by one.
            let one = |op: fn(&mut lanes::Block) -> lanes::V| {
                let mut b = lanes::Block::new();
                let r = lanes::q(op(&mut b))[0];
                (r, b.in_range())
            };
            // |result| == f32::MAX goes to the exact form (it may stand for a saturated sum).
            assert!(!one(|b| b.fa(s([MAX; 4]), s([0; 4]))).1);
            assert!(!one(|b| b.fm(s([MAX; 4]), s([0x3F80_0000; 4]))).1);
            // Flush to zero out: half the smallest normal is +0, in range.
            assert_eq!(
                one(|b| b.fm(s([0x0080_0000; 4]), s([0x3F00_0000; 4]))),
                (0, true)
            );
            assert_eq!(
                one(|b| b.fm(s([0x8080_0000; 4]), s([0x3F00_0000; 4]))),
                (0, true)
            );
            // Flush to zero in: an exponent-0 operand is a zero.
            assert_eq!(
                one(|b| b.fa(s([1; 4]), s([0x4000_0000; 4]))),
                (0x4000_0000, true)
            );
            // Round toward zero: 1 + 0.75 ulp is 1.
            assert_eq!(
                one(|b| b.fa(s([0x3F80_0000; 4]), s([0x33C0_0000; 4]))),
                (0x3F80_0000, true)
            );
            // A zero times infinity or NaN patterns goes to the exact form, which gives 0.
            assert!(!one(|b| b.fm(s([0; 4]), s([0x7F80_0000; 4]))).1);
            assert!(!one(|b| b.fma(s([0x7FC0_0000; 4]), s([0; 4]), s([0x3F80_0000; 4]))).1);
            assert_eq!(exact.fm(0, 0x7F80_0000), 0);
            // Infinity and NaN results from in-range operands go to the exact form too.
            assert!(!one(|b| b.fm(s([MAX; 4]), s([0x4000_0000; 4]))).1);
        });
    }

    /// Chains of [`lanes::Block`] ops on random quadwords, flushing and unflushed mixed, as a
    /// kernel runs a block: when the block ends in range, every result in the chain, flushed,
    /// is the exact form's.
    #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
    #[test]
    fn block_chains_match_exact() {
        in_spu_mode(|| {
            let exact = Fpu::exact();
            let mut s = 0x0123_4567_89AB_CDEFu64;
            let mut next = move || {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                s
            };
            let (mut kept, mut redone) = (0, 0);
            for _ in 0..100_000 {
                let mut word = || {
                    let r = next();
                    match r >> 58 {
                        0 => 0,
                        1 => r as u32 & 0x807F_FFFF,
                        2 => r as u32 | 0x7F80_0000,
                        3 => (r as u32 & 0x8000_0000) | 0x7F7F_FFFF,
                        _ => ((r as u32 >> 8) as f32 / 65536.0 - 128.0).to_bits(),
                    }
                };
                let mut regs: [[u32; 4]; 4] =
                    std::array::from_fn(|_| [word(), word(), word(), word()]);
                let mut want = regs;
                let mut b = lanes::Block::new();
                for _ in 0..8 {
                    let k = next();
                    let (d, i, j, l) = (
                        k as usize & 3,
                        (k >> 2) as usize & 3,
                        (k >> 4) as usize & 3,
                        (k >> 6) as usize & 3,
                    );
                    let (x, y, z) = (lanes::v(regs[i]), lanes::v(regs[j]), lanes::v(regs[l]));
                    let (wx, wy, wz) = (want[i], want[j], want[l]);
                    let lanes = |g: &dyn Fn(usize) -> u32| [0, 1, 2, 3].map(g);
                    let (r, w) = match (k >> 8) % 7 {
                        0 => (b.fa(x, y), lanes(&|n| exact.fa(wx[n], wy[n]))),
                        1 => (b.fs(x, y), lanes(&|n| exact.fs(wx[n], wy[n]))),
                        2 => (b.fm(x, y), lanes(&|n| exact.fm(wx[n], wy[n]))),
                        3 => (b.fma(x, y, z), lanes(&|n| exact.fma(wx[n], wy[n], wz[n]))),
                        4 => (b.fnms(x, y, z), lanes(&|n| exact.fnms(wx[n], wy[n], wz[n]))),
                        5 => (b.fm_unflushed(x, y), lanes(&|n| exact.fm(wx[n], wy[n]))),
                        _ => (
                            b.fma_unflushed(x, y, z),
                            lanes(&|n| exact.fma(wx[n], wy[n], wz[n])),
                        ),
                    };
                    regs[d] = lanes::q(r);
                    want[d] = w;
                }
                if b.in_range() {
                    // Unflushed results may hold -0 for the SPU's +0 until flushed. Both sides
                    // flushed: the exact results already are, and a register no op wrote keeps
                    // its starting word, which may be an exponent-0 pattern, on both.
                    let flushed = |q: [[u32; 4]; 4]| q.map(|r| lanes::q(lanes::flush(lanes::v(r))));
                    assert_eq!(flushed(regs), flushed(want));
                    kept += 1;
                } else {
                    redone += 1;
                }
            }
            assert!(
                kept > 10_000 && redone > 10_000,
                "{kept} kept, {redone} redone"
            );
        });
    }

    /// The fast forms against the exact ones: every combination of the edge values, each beside
    /// lanes of ordinary ones, then random quadwords. `SPU_FLOAT_QUADS` sets how many of those
    /// each of eight threads takes.
    #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
    #[test]
    fn fast_forms_match_exact() {
        in_spu_mode(|| {
            let fast = Fpu::current();
            for x in EDGES {
                for y in EDGES {
                    for z in EDGES {
                        let (a, b) = (0x3FC0_0001, 0xC049_0FDB);
                        fast_is_exact(fast, [x, a, y, z], [y, b, z, x], [z, a, x, y]);
                    }
                }
            }
        });
        let quads = std::env::var("SPU_FLOAT_QUADS").map_or(1_000_000, |n| n.parse().unwrap());
        std::thread::scope(|s| {
            for seed in 1..=8u64 {
                s.spawn(move || in_spu_mode(move || random_quads(seed, quads)));
            }
        });
    }

    /// A quarter of the quadwords are raw random bits. The rest are made to meet the rules: near
    /// magnitudes, cancelling sums, and results about the smallest and largest singles.
    #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
    fn random_quads(seed: u64, quads: u64) {
        let fast = Fpu::current();
        let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s.wrapping_mul(0x2545_F491_4F6C_DD1D)
        };
        for n in 0..quads {
            let mut q = [[0u32; 4]; 3];
            for i in 0..4 {
                let (r, t) = (next(), next());
                let (mut x, mut y, mut z) = (r as u32, (r >> 32) as u32, t as u32);
                let k = t >> 32;
                // The word with its exponent replaced.
                let at = |w: u32, e: u64| (w & 0x807F_FFFF) | ((e.min(255) as u32) << 23);
                match n & 3 {
                    0 => {}
                    // Ordinary values, now and then a zero, denormal or extended-range pattern.
                    1 => {
                        for (w, k) in [(&mut x, k), (&mut y, k >> 8), (&mut z, k >> 16)] {
                            *w = match k & 63 {
                                0 => *w & 0x807F_FFFF,
                                1 => *w | 0x7F80_0000,
                                _ => at(*w, 112 + (k & 31)),
                            };
                        }
                    }
                    // z near -x*y, for sums that cancel and for the fused product's low bits.
                    2 => {
                        (x, y) = (at(x, 100 + (k & 31)), at(y, 110 + (k >> 8 & 31)));
                        let p = fm_exact(x, y) ^ SIGN;
                        z = p.wrapping_add((k >> 16 & 7) as u32).wrapping_sub(3);
                    }
                    // Products and sums about 2^-126 and 2^128.
                    _ => {
                        let e = k & 127;
                        let sum = if k >> 8 & 1 == 0 { 127 } else { 381 };
                        x = at(x, if sum == 127 { e + 1 } else { e + 127 });
                        let ex = u64::from(x >> 23 & 0xFF);
                        y = at(y, (sum + (k >> 16 & 3)).saturating_sub(ex + 1));
                        z = at(
                            z,
                            if sum == 127 {
                                k >> 24 & 31
                            } else {
                                230 + (k >> 24 & 31)
                            },
                        );
                    }
                }
                (q[0][i], q[1][i], q[2][i]) = (x, y, z);
            }
            fast_is_exact(fast, q[0], q[1], q[2]);
        }
    }
}

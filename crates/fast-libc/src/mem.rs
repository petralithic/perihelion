//! Block copy, fill and compare. Up to 128 bytes, two loads or stores from each end meet in the
//! middle, so there is no loop and no tail.

use core::arch::x86_64::{
    __m128i, _mm_cmpeq_epi8, _mm_loadu_si128, _mm_movemask_epi8, _mm_set1_epi8,
};

/// 32 bytes: one AVX2 register, or two SSE2 ones.
#[cfg(feature = "avx2")]
mod v32 {
    use core::arch::x86_64::{
        __m256i, _mm256_cmpeq_epi8, _mm256_loadu_si256, _mm256_movemask_epi8, _mm256_set1_epi8,
        _mm256_storeu_si256,
    };
    pub type V = __m256i;

    #[inline]
    #[target_feature(enable = "avx2,bmi1")]
    pub unsafe fn load(p: *const u8) -> V {
        // SAFETY: the caller's: 32 readable bytes.
        unsafe { _mm256_loadu_si256(p.cast()) }
    }
    #[inline]
    #[target_feature(enable = "avx2,bmi1")]
    pub unsafe fn store(p: *mut u8, v: V) {
        // SAFETY: the caller's: 32 writable bytes.
        unsafe { _mm256_storeu_si256(p.cast(), v) };
    }
    #[inline]
    #[target_feature(enable = "avx2,bmi1")]
    pub fn splat(c: u8) -> V {
        _mm256_set1_epi8(c.cast_signed())
    }
    /// A bit for each equal byte.
    #[inline]
    #[target_feature(enable = "avx2,bmi1")]
    pub fn equal(a: V, b: V) -> u32 {
        _mm256_movemask_epi8(_mm256_cmpeq_epi8(a, b)).cast_unsigned()
    }
    /// `vzeroupper`, before returning to SSE code. Not the intrinsic: that counts as clobbering
    /// every vector register, and Windows wants ten of them back, so each call saved them all.
    #[inline]
    #[target_feature(enable = "avx2,bmi1")]
    pub fn done() {
        // SAFETY: clears the upper halves, which hold nothing of a caller's.
        unsafe { core::arch::asm!("vzeroupper", options(nomem, nostack, preserves_flags)) };
    }
}

/// 32 bytes: one AVX2 register, or two SSE2 ones.
#[cfg(not(feature = "avx2"))]
mod v32 {
    use super::{__m128i, load16, mask16, splat16, store16};
    pub type V = (__m128i, __m128i);

    #[inline]
    pub unsafe fn load(p: *const u8) -> V {
        // SAFETY: the caller's: 32 readable bytes.
        unsafe { (load16(p), load16(p.add(16))) }
    }
    #[inline]
    pub unsafe fn store(p: *mut u8, v: V) {
        // SAFETY: the caller's: 32 writable bytes.
        unsafe {
            store16(p, v.0);
            store16(p.add(16), v.1);
        }
    }
    #[inline]
    pub fn splat(c: u8) -> V {
        (splat16(c), splat16(c))
    }
    /// A bit for each equal byte.
    #[inline]
    pub fn equal(a: V, b: V) -> u32 {
        mask16(a.0, b.0) | mask16(a.1, b.1) << 16
    }
    #[inline]
    pub const fn done() {}
}
use v32::{done, equal, load, splat, store};

#[inline]
unsafe fn load16(p: *const u8) -> __m128i {
    // SAFETY: the caller's: 16 readable bytes.
    unsafe { _mm_loadu_si128(p.cast()) }
}
#[cfg(not(feature = "avx2"))]
#[inline]
unsafe fn store16(p: *mut u8, v: __m128i) {
    // SAFETY: the caller's: 16 writable bytes.
    unsafe { core::arch::x86_64::_mm_storeu_si128(p.cast(), v) };
}
#[inline]
fn splat16(c: u8) -> __m128i {
    // SAFETY: SSE2 is part of x86-64.
    unsafe { _mm_set1_epi8(c.cast_signed()) }
}
/// A bit for each equal byte.
#[inline]
fn mask16(a: __m128i, b: __m128i) -> u32 {
    // SAFETY: SSE2 is part of x86-64.
    unsafe { _mm_movemask_epi8(_mm_cmpeq_epi8(a, b)) }.cast_unsigned()
}

/// Copies through one `$t` from each end: for `size_of::<$t>()` to twice that many bytes.
macro_rules! ends {
    ($t:ty, $d:expr, $s:expr, $n:expr) => {{
        let last = $n - size_of::<$t>();
        let (a, b) = (
            $s.cast::<$t>().read_unaligned(),
            $s.add(last).cast::<$t>().read_unaligned(),
        );
        $d.cast::<$t>().write_unaligned(a);
        $d.add(last).cast::<$t>().write_unaligned(b);
    }};
}

/// Copies `n` bytes; the ranges may overlap.
///
/// # Safety
///
/// `s` has `n` readable bytes and `d` as many writable ones. With `avx2`, the CPU has AVX2 and
/// BMI1.
#[cfg_attr(feature = "avx2", target_feature(enable = "avx2,bmi1"))]
pub unsafe fn copy(d: *mut u8, s: *const u8, n: usize) {
    // SAFETY: every access is inside the `n` bytes. Up to 128 bytes everything is loaded before
    // anything is stored; above, see the two loops.
    unsafe {
        // Small sizes first and as branches: they are most calls.
        if n <= 16 {
            if n >= 8 {
                ends!(u64, d, s, n);
            } else if n >= 4 {
                ends!(u32, d, s, n);
            } else if n >= 2 {
                ends!(u16, d, s, n);
            } else if n == 1 {
                d.write(s.read());
            }
            return;
        }
        if n <= 32 {
            return ends!(__m128i, d, s, n);
        }
        let last = (s.add(n - 32), d.add(n - 32));
        if n <= 64 {
            let (a, z) = (load(s), load(last.0));
            store(d, a);
            store(last.1, z);
        } else if n <= 128 {
            let (a, b) = (load(s), load(s.add(32)));
            let (y, z) = (load(s.add(n - 64)), load(last.0));
            store(d, a);
            store(d.add(32), b);
            store(d.add(n - 64), y);
            store(last.1, z);
        } else if (d as usize).wrapping_sub(s as usize) >= n {
            // Forward: the destination starts before the source, or past its end. The last 64
            // bytes are loaded first, since the loop may write over them.
            let (y, z) = (load(s.add(n - 64)), load(last.0));
            let mut i = 0;
            while i < n - 64 {
                let (a, b) = (load(s.add(i)), load(s.add(i + 32)));
                store(d.add(i), a);
                store(d.add(i + 32), b);
                i += 64;
            }
            store(d.add(n - 64), y);
            store(last.1, z);
        } else {
            // Backward: the destination starts inside the source. The first 64 bytes are loaded
            // first.
            let (a, b) = (load(s), load(s.add(32)));
            let mut i = n;
            while i > 64 {
                let (z, y) = (load(s.add(i - 32)), load(s.add(i - 64)));
                store(d.add(i - 32), z);
                store(d.add(i - 64), y);
                i -= 64;
            }
            store(d, a);
            store(d.add(32), b);
        }
        done();
    }
}

/// Sets `n` bytes to `c`.
///
/// # Safety
///
/// `d` has `n` writable bytes. With `avx2`, as [`copy`].
#[cfg_attr(feature = "avx2", target_feature(enable = "avx2,bmi1"))]
pub unsafe fn fill(d: *mut u8, c: u8, n: usize) {
    /// Stores `$v` at both ends.
    macro_rules! both {
        ($t:ty, $v:expr) => {{
            d.cast::<$t>().write_unaligned($v);
            d.add(n - size_of::<$t>()).cast::<$t>().write_unaligned($v);
        }};
    }
    // SAFETY: every store is inside the `n` bytes.
    unsafe {
        if n <= 16 {
            let v = u64::from(c) * 0x0101_0101_0101_0101;
            if n >= 8 {
                both!(u64, v);
            } else if n >= 4 {
                both!(u32, v as u32);
            } else if n >= 2 {
                both!(u16, v as u16);
            } else if n == 1 {
                d.write(c);
            }
            return;
        }
        if n <= 32 {
            return both!(__m128i, splat16(c));
        }
        let v = splat(c);
        let mut i = 0;
        while i + 32 < n {
            store(d.add(i), v);
            i += 32;
        }
        store(d.add(n - 32), v);
        done();
    }
}

/// `memcmp`: the difference of the first two bytes that differ, or 0.
///
/// # Safety
///
/// `a` and `b` have `n` readable bytes. With `avx2`, as [`copy`].
#[cfg_attr(feature = "avx2", target_feature(enable = "avx2,bmi1"))]
pub unsafe fn compare(a: *const u8, b: *const u8, n: usize) -> i32 {
    // SAFETY: every load is at `i` with that many bytes left.
    unsafe {
        let differ = |i: usize| i32::from(*a.add(i)) - i32::from(*b.add(i));
        let mut i = 0;
        if n >= 32 {
            while n - i >= 32 {
                let same = equal(load(a.add(i)), load(b.add(i)));
                if same != u32::MAX {
                    done();
                    return differ(i + same.trailing_ones() as usize);
                }
                i += 32;
            }
            done();
        }
        if n - i >= 16 {
            let same = mask16(load16(a.add(i)), load16(b.add(i)));
            if same != 0xFFFF {
                return differ(i + same.trailing_ones() as usize);
            }
            i += 16;
        }
        if n - i >= 8 {
            let word = |p: *const u8| p.add(i).cast::<u64>().read_unaligned();
            let x = word(a) ^ word(b);
            if x != 0 {
                return differ(i + (x.trailing_zeros() / 8) as usize);
            }
            i += 8;
        }
        while i < n {
            if *a.add(i) != *b.add(i) {
                return differ(i);
            }
            i += 1;
        }
        0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::vec::Vec;

    /// The compiler's own answer, on a copy: what every case is checked against.
    fn bytes(n: usize) -> Vec<u8> {
        (0..n).map(|i| (i * 37 + i / 251 + 1) as u8).collect()
    }

    #[test]
    fn copies_every_length_and_overlap() {
        let from = bytes(700);
        for n in (0..=200).chain([255, 256, 257, 320, 383, 384, 385, 448]) {
            for (s, d) in [
                (0, 230),
                (230, 0),
                (100, 100),
                (100, 101),
                (101, 100),
                (100, 131),
                (131, 100),
                (100, 164),
                (164, 100),
                (100, 199),
                (199, 100),
            ] {
                let (mut got, mut want) = (from.clone(), from.clone());
                want.copy_within(s..s + n, d);
                let p = got.as_mut_ptr();
                // SAFETY: both ranges are inside the 700 bytes.
                unsafe { copy(p.add(d), p.add(s), n) };
                assert!(got == want, "{n} bytes from {s} to {d}");
            }
        }
    }

    #[test]
    fn fills_only_its_bytes() {
        for n in 0..=300 {
            let mut got = bytes(400);
            let mut want = got.clone();
            want[50..50 + n].iter_mut().for_each(|b| *b = 0xA5);
            // SAFETY: inside the 400 bytes.
            unsafe { fill(got.as_mut_ptr().add(50), 0xA5, n) };
            assert!(got == want, "{n}");
        }
    }

    #[test]
    fn compares_by_the_first_difference() {
        for n in 0..=130 {
            let a = bytes(n);
            // SAFETY: both have `n` bytes, here and below.
            assert_eq!(unsafe { compare(a.as_ptr(), a.as_ptr(), n) }, 0);
            for at in 0..n {
                let mut b = a.clone();
                b[at] = b[at].wrapping_add(100);
                if let Some(last) = b[at + 1..].last_mut() {
                    *last ^= 0xFF;
                }
                let want = i32::from(a[at]) - i32::from(b[at]);
                // SAFETY: as above.
                let got = unsafe { compare(a.as_ptr(), b.as_ptr(), n) };
                assert_eq!(got, want, "{n} bytes, byte {at}");
            }
        }
    }
}

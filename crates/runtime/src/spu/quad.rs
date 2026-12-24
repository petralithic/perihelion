//! A 128-bit SPU register as four words, word 0 the preferred slot, with the SPU ops that
//! native kernels need to reproduce SPU code exactly.

use super::float::{self, Fpu};

/// Four 32-bit words; word 0 is the SPU's preferred slot.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Q(pub [u32; 4]);

impl Q {
    pub const ZERO: Q = Q([0; 4]);

    #[inline(always)]
    pub fn splat(x: u32) -> Q {
        Q([x; 4])
    }

    #[inline(always)]
    pub fn splat_f(x: f32) -> Q {
        Q([x.to_bits(); 4])
    }

    /// One lane broadcast to all four (shufb with a word-splat pattern).
    #[inline(always)]
    pub fn lane(self, i: usize) -> Q {
        Q([self.0[i]; 4])
    }

    /// rotqbyi by a multiple of 4: word i becomes word (i + n) mod 4.
    #[inline(always)]
    pub fn rot_words(self, n: usize) -> Q {
        let w = self.0;
        Q([w[n & 3], w[(n + 1) & 3], w[(n + 2) & 3], w[(n + 3) & 3]])
    }

    /// shlqbyi by 4n bytes: word i becomes word i + n, zeros shifted in.
    #[inline(always)]
    pub fn shl_words(self, n: usize) -> Q {
        let w = self.0;
        let g = |i: usize| if i + n < 4 { w[i + n] } else { 0 };
        Q([g(0), g(1), g(2), g(3)])
    }

    /// rotqmbyi by -4n bytes: word i becomes word i - n, zeros shifted in.
    #[inline(always)]
    pub fn shr_words(self, n: usize) -> Q {
        let w = self.0;
        let g = |i: usize| if i >= n { w[i - n] } else { 0 };
        Q([g(0), g(1), g(2), g(3)])
    }

    /// selb: bits of `b` where `m` is set, else bits of `self`.
    #[inline(always)]
    pub fn sel(self, b: Q, m: Q) -> Q {
        let mut r = [0; 4];
        for i in 0..4 {
            r[i] = (self.0[i] & !m.0[i]) | (b.0[i] & m.0[i]);
        }
        Q(r)
    }

    #[inline(always)]
    fn map2(self, b: Q, f: impl Fn(u32, u32) -> u32) -> Q {
        Q([
            f(self.0[0], b.0[0]),
            f(self.0[1], b.0[1]),
            f(self.0[2], b.0[2]),
            f(self.0[3], b.0[3]),
        ])
    }

    #[inline(always)]
    pub fn and(self, b: Q) -> Q {
        self.map2(b, |x, y| x & y)
    }

    #[inline(always)]
    pub fn or(self, b: Q) -> Q {
        self.map2(b, |x, y| x | y)
    }

    /// orx: the OR of the four words, in word 0.
    #[inline(always)]
    pub fn orx(self) -> u32 {
        self.0[0] | self.0[1] | self.0[2] | self.0[3]
    }

    #[inline(always)]
    pub fn fa(self, b: Q, f: Fpu) -> Q {
        Q(f.fa4(self.0, b.0))
    }

    #[inline(always)]
    pub fn fs(self, b: Q, f: Fpu) -> Q {
        Q(f.fs4(self.0, b.0))
    }

    #[inline(always)]
    pub fn fm(self, b: Q, f: Fpu) -> Q {
        Q(f.fm4(self.0, b.0))
    }

    /// `self*b + c`
    #[inline(always)]
    pub fn fma(self, b: Q, c: Q, f: Fpu) -> Q {
        Q(f.fma4(self.0, b.0, c.0))
    }

    /// `c - self*b`
    #[inline(always)]
    pub fn fnms(self, b: Q, c: Q, f: Fpu) -> Q {
        Q(f.fnms4(self.0, b.0, c.0))
    }

    /// fcgt: all ones in each lane where `self > b`.
    #[inline(always)]
    pub fn fcgt(self, b: Q) -> Q {
        self.map2(b, float::fcgt)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn moves() {
        let q = Q([1, 2, 3, 4]);
        assert_eq!(q.rot_words(1), Q([2, 3, 4, 1]));
        assert_eq!(q.rot_words(3), Q([4, 1, 2, 3]));
        assert_eq!(q.shl_words(1), Q([2, 3, 4, 0]));
        assert_eq!(q.shl_words(2), Q([3, 4, 0, 0]));
        assert_eq!(q.shr_words(3), Q([0, 0, 0, 1]));
        assert_eq!(q.lane(2), Q([3; 4]));
        let m = Q([!0, 0, !0, 0]);
        assert_eq!(q.sel(Q([9; 4]), m), Q([9, 2, 9, 4]));
        assert_eq!(Q([1, 2, 4, 8]).orx(), 15);
    }
}

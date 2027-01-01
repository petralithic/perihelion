//! ASTC's sequences of small numbers: each has some plain bits and, over them, a digit of base 3
//! or 5, of which five or three share a byte ("bounded integer sequence encoding").

use std::sync::LazyLock;

/// Bits written from the lowest up.
#[derive(Default)]
pub struct Bits {
    all: u128,
    used: u32,
}

impl Bits {
    pub const fn put(&mut self, v: u32, bits: u32) {
        self.all |= (v as u128) << self.used;
        self.used += bits;
    }

    pub const fn all(&self) -> u128 {
        self.all
    }
}

/// The digit over a number's plain bits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Digit {
    None,
    Three,
    Five,
}

/// How many steps a number has: `digit` times two to the `bits`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Steps {
    digit: Digit,
    bits: u32,
}

const fn steps(digit: Digit, bits: u32) -> Steps {
    Steps { digit, bits }
}

/// Every number of steps an end can have, the finest first.
const ENDS: [Steps; 17] = {
    use Digit::{Five, None, Three};
    [
        steps(None, 8),
        steps(Three, 6),
        steps(Five, 5),
        steps(None, 7),
        steps(Three, 5),
        steps(Five, 4),
        steps(None, 6),
        steps(Three, 4),
        steps(Five, 3),
        steps(None, 5),
        steps(Three, 3),
        steps(Five, 2),
        steps(None, 4),
        steps(Three, 2),
        steps(Five, 1),
        steps(None, 3),
        steps(Three, 1),
    ]
};

/// How the ends of colours are kept: in so many steps, and the nearest of them for each value.
pub struct Ends {
    pub steps: Steps,
    nearest: [u8; 256],
}

static NEAREST: LazyLock<[Ends; 17]> = LazyLock::new(|| {
    ENDS.map(|steps| Ends {
        steps,
        nearest: std::array::from_fn(|v| {
            (0..steps.count())
                .min_by_key(|&n| steps.colour(n).abs_diff(v as u8))
                .unwrap_or_default() as u8
        }),
    })
});

impl Ends {
    /// The finest steps `n` ends can have in `room` bits: the format has no field for it.
    pub fn finest(n: usize, room: u32) -> &'static Self {
        let at = ENDS.iter().position(|s| s.bits(n) <= room);
        &NEAREST[at.unwrap_or(ENDS.len() - 1)]
    }

    /// The number nearest a colour.
    pub fn nearest(&self, v: u8) -> u32 {
        u32::from(self.nearest[usize::from(v)])
    }

    /// What a colour becomes.
    pub fn kept(&self, v: u8) -> u8 {
        self.steps.colour(self.nearest(v))
    }
}

impl Steps {
    pub const THREE: Self = steps(Digit::Three, 0);
    pub const FOUR: Self = steps(Digit::None, 2);
    pub const FIVE: Self = steps(Digit::Five, 0);
    pub const SIX: Self = steps(Digit::Three, 1);

    const fn count(self) -> u32 {
        (match self.digit {
            Digit::None => 1,
            Digit::Three => 3,
            Digit::Five => 5,
        }) << self.bits
    }

    /// What `n` such numbers take.
    pub const fn bits(self, n: usize) -> u32 {
        let n = n as u32;
        n * self.bits
            + match self.digit {
                Digit::None => 0,
                Digit::Three => (8 * n).div_ceil(5),
                Digit::Five => (7 * n).div_ceil(3),
            }
    }

    /// A block's mark for a grid of places with these steps: its lowest bit and its other two.
    pub const fn grid_bits(self) -> [u32; 2] {
        match self.count() {
            3 => [1, 0b01],
            4 => [0, 0b10],
            5 => [1, 0b10],
            _ => [0, 0b11],
        }
    }

    /// What number `n` stands for at the end of a colour, 0 to 255.
    const fn colour(self, n: u32) -> u8 {
        let (low, digit) = (n & ((1 << self.bits) - 1), n >> self.bits);
        if matches!(self.digit, Digit::None) {
            // The bits again and again.
            let mut v = low << (8 - self.bits);
            v |= v >> self.bits | v >> (2 * self.bits);
            return v as u8;
        }
        // The format's own spread: the lowest bit turns the whole over, the others fill gaps.
        let up = low >> 1;
        let (b, c) = match (self.digit, self.bits) {
            (Digit::Three, 1) => (0, 204),
            (Digit::Three, 2) => (up * 0b1_0001_0110, 93),
            (Digit::Three, 3) => (up << 7 | up << 2 | up, 44),
            (Digit::Three, 4) => (up << 6 | up, 22),
            (Digit::Three, 5) => (up << 5 | up >> 2, 11),
            (Digit::Three, _) => (up << 4 | up >> 4, 5),
            (_, 1) => (0, 113),
            (_, 2) => (up * 0b1_0000_1100, 54),
            (_, 3) => (up << 7 | up << 1 | up >> 1, 26),
            (_, 4) => (up << 6 | up >> 1, 13),
            (_, _) => (up << 5 | up >> 3, 6),
        };
        let a = if low & 1 == 1 { 0x1ff } else { 0 };
        let t = (digit * c + b) ^ a;
        (a & 0x80 | t >> 2) as u8
    }

    /// The number nearest a place, in 64ths.
    pub fn nearest_place(self, v: u8) -> u32 {
        const SIX: [u8; 6] = [0, 64, 12, 52, 25, 39];
        let of: &[u8] = match self.count() {
            3 => &[0, 32, 64],
            4 => &[0, 21, 43, 64],
            5 => &[0, 16, 32, 48, 64],
            _ => &SIX,
        };
        (0..of.len() as u32)
            .min_by_key(|&n| of[n as usize].abs_diff(v))
            .unwrap_or_default()
    }

    /// Writes numbers one after another.
    pub fn write(self, out: &mut Bits, numbers: impl Iterator<Item = u32>) {
        let mut all = [0; 32];
        let mut count = 0;
        for (to, n) in all.iter_mut().zip(numbers) {
            *to = n;
            count += 1;
        }
        let numbers = &all[..count];
        // How many share their digits' byte, and which of its bits follow each one's own.
        let shares: &[u32] = match self.digit {
            Digit::None => &[0],
            Digit::Three => &[2, 2, 1, 2, 1],
            Digit::Five => &[3, 2, 2],
        };
        for some in numbers.chunks(shares.len()) {
            let digit = |k: usize| some.get(k).map_or(0, |n| (n >> self.bits) as usize);
            let mut byte = match self.digit {
                Digit::None => 0,
                Digit::Three => {
                    let n = (0..5).rev().fold(0, |all, k| all * 3 + digit(k));
                    u32::from(THREES[n])
                }
                Digit::Five => {
                    let n = (0..3).rev().fold(0, |all, k| all * 5 + digit(k));
                    u32::from(FIVES[n])
                }
            };
            for (n, &bits) in some.iter().zip(shares) {
                out.put(n & ((1 << self.bits) - 1), self.bits);
                out.put(byte & ((1 << bits) - 1), bits);
                byte >>= bits;
            }
        }
    }
}

/// The smallest byte for each five digits of base 3, the first the lowest: what is past the end
/// of a sequence reads as zeros, so digits that aren't there leave the high bits clear.
static THREES: [u8; 243] = {
    let mut out = [0; 243];
    let mut t = 256;
    while t > 0 {
        t -= 1;
        let c = if t >> 2 & 7 == 7 {
            t >> 5 << 2 | t & 3
        } else {
            t & 31
        };
        let (d3, d4) = if t >> 2 & 7 == 7 {
            (2, 2)
        } else if t >> 5 & 3 == 3 {
            (t >> 7, 2)
        } else {
            (t >> 5 & 3, t >> 7)
        };
        let (d0, d1, d2) = if c & 3 == 3 {
            (c >> 3 & 1, c >> 4, 2)
        } else {
            (0, 0, 0)
        };
        let (d0, d1, d2) = if c & 3 == 3 {
            // Two bits, the lower only without the higher.
            (d0 << 1 | (c >> 2 & 1 & (d0 ^ 1)), d1, d2)
        } else if c >> 2 & 3 == 3 {
            (c & 3, 2, 2)
        } else {
            let high = c >> 1 & 1;
            (high << 1 | (c & 1 & (high ^ 1)), c >> 2 & 3, c >> 4)
        };
        out[d0 + 3 * (d1 + 3 * (d2 + 3 * (d3 + 3 * d4)))] = t as u8;
    }
    out
};

/// The same for three digits of base 5, in seven bits.
static FIVES: [u8; 125] = {
    let mut out = [0; 125];
    let mut q = 128;
    while q > 0 {
        q -= 1;
        let (d0, d1, d2) = if q >> 1 & 3 == 3 && q >> 5 == 0 {
            let off = q & 1 ^ 1;
            (4, 4, (q & 1) << 2 | (q >> 4 & off) << 1 | q >> 3 & off)
        } else {
            let (d2, c) = if q >> 1 & 3 == 3 {
                (4, (q >> 3 & 3) << 3 | (q >> 5 ^ 3) << 1 | q & 1)
            } else {
                (q >> 5, q & 31)
            };
            if c & 7 == 5 {
                (c >> 3, 4, d2)
            } else {
                (c & 7, c >> 3, d2)
            }
        };
        out[d0 + 5 * (d1 + 5 * d2)] = q as u8;
    }
    out
};

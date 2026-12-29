//! Hashes of guest bytes. The caches compare them to see a change, at megabytes a frame.
//!
//! They are also names: a game's texture pack finds its images by the hash of a texture's bytes
//! ([`content`] with [`TEXTURE_SEED`]), so what each host computes may not change. From
//! [`LONG`] bytes on that is not one function: hosts with AES instructions in their baseline
//! (Apple's) have one form, the rest another.

const P1: u64 = 0x9E37_79B1_85EB_CA87;
const P2: u64 = 0xC2B2_AE3D_27D4_EB4F;

/// From this length on [`content`] uses the form for long runs.
const LONG: usize = 256;

/// The seed of a texture's hash, as packs know it.
pub const TEXTURE_SEED: u64 = 0x0074_6578;

const SECRET: [u64; 24] = [
    0xBE4B_A423_396C_FEB8,
    0x1CAD_21F7_2C81_017C,
    0xDB97_9083_E96D_D4DE,
    0x1F67_B3B7_A4A4_4072,
    0x78E5_C0CC_4EE6_79CB,
    0x2172_FFCC_7DD0_5A82,
    0x8E24_43F7_7446_08B8,
    0x4C26_3A81_E690_35E0,
    0xCB00_C391_BB52_283C,
    0xA32E_531B_8B65_D088,
    0x4EF9_0DA2_9748_6471,
    0xD8AC_DEA9_46EF_1938,
    0x3F34_9CE3_3F76_FAA8,
    0x1D4F_0BC7_C7BB_DCF9,
    0x3159_B4CD_4BE0_518A,
    0x6473_78D9_C97E_9FC8,
    0xC3EB_D334_83AC_C5EA,
    0xEB63_13FA_FFA0_81C5,
    0x49DA_F0B7_51DD_0D17,
    0x9E68_D429_2655_16D3,
    0xFCA1_477D_58BE_162B,
    0xCE31_D07A_D1B8_F88F,
    0x2804_1695_8F3A_CB45,
    0x7E40_4BBB_CAFB_D7AF,
];

const fn finish(h: u64) -> u64 {
    let h = (h ^ h >> 33).wrapping_mul(P2);
    h ^ h >> 29
}

/// xxh64's four lanes, with a closing of its own. Each word is read in the host's order.
#[inline]
#[must_use]
pub fn short(data: &[u8], seed: u64) -> u64 {
    let mut lanes = [
        seed.wrapping_add(P1).wrapping_add(P2),
        seed.wrapping_add(P2),
        seed,
        seed.wrapping_sub(P1),
    ];
    let mix = |w: u64| w.wrapping_mul(P2).rotate_left(31).wrapping_mul(P1);
    let (blocks, rest) = data.as_chunks::<32>();
    for block in blocks {
        for (lane, w) in lanes.iter_mut().zip(block.as_chunks::<8>().0) {
            *lane = lane
                .wrapping_add(u64::from_ne_bytes(*w).wrapping_mul(P2))
                .rotate_left(31)
                .wrapping_mul(P1);
        }
    }
    let mut h = lanes
        .into_iter()
        .zip([1, 7, 12, 18])
        .fold(rest.len() as u64, |h, (lane, by)| {
            h.wrapping_add(lane.rotate_left(by))
        });
    let (words, bytes) = rest.as_chunks::<8>();
    for w in words {
        h = (h ^ mix(u64::from_ne_bytes(*w)))
            .rotate_left(27)
            .wrapping_mul(P1);
    }
    for &b in bytes {
        h = (h ^ u64::from(b).wrapping_mul(P1))
            .rotate_left(11)
            .wrapping_mul(P2);
    }
    finish(h)
}

/// A run of guest bytes, by the form its length asks for.
#[must_use]
pub fn content(data: &[u8], seed: u64) -> u64 {
    if data.len() < LONG {
        return short(data, seed);
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
    // SAFETY: the whole program is built for hosts with both.
    return unsafe { aes::long(data, seed) };
    #[cfg(not(all(target_arch = "aarch64", target_feature = "aes")))]
    return multiply::long(data, seed);
}

/// The lanes of a long form, and the bytes `rest` after its last step, into one value.
fn fold(lanes: &[u64], rest: &[u8], len: usize, seed: u64) -> u64 {
    let tail = short(rest, seed ^ len as u64);
    finish(lanes.iter().fold(tail, |h, lane| {
        (h ^ lane.wrapping_mul(P2)).rotate_left(27).wrapping_mul(P1)
    }))
}

/// XXH3's accumulator: a stripe of 64 bytes adds to eight lanes the product of the halves of
/// (data ^ secret), and the data with its neighbours swapped; every 16 stripes the lanes are
/// scrambled.
#[cfg(any(test, not(all(target_arch = "aarch64", target_feature = "aes"))))]
mod multiply {
    use super::{P1, SECRET, fold};

    /// Adds up to 16 stripes to the lanes.
    #[cfg(not(target_arch = "aarch64"))]
    fn accumulate(acc: &mut [u64; 8], block: &[[u8; 64]]) {
        for (stripe, key) in block.iter().zip(SECRET.array_windows::<8>()) {
            let words = stripe.as_chunks::<8>().0;
            let d: [u64; 8] = std::array::from_fn(|i| u64::from_ne_bytes(words[i]));
            for i in 0..8 {
                let keyed = d[i] ^ key[i];
                acc[i] = acc[i]
                    .wrapping_add((keyed & 0xFFFF_FFFF) * (keyed >> 32))
                    .wrapping_add(d[i ^ 1]);
            }
        }
    }

    /// The same in NEON: the compiler multiplies the loop above a lane at a time, a third
    /// slower. On x86 it finds the vector form itself.
    #[cfg(target_arch = "aarch64")]
    fn accumulate(acc: &mut [u64; 8], block: &[[u8; 64]]) {
        use std::arch::aarch64::{
            uint64x2_t, vaddq_u64, veorq_u64, vextq_u64, vld1q_u8, vld1q_u64, vmovn_u64, vmull_u32,
            vreinterpretq_u64_u8, vshrn_n_u64, vst1q_u64,
        };
        // SAFETY: every aarch64 host has NEON, and each load and store is of an array of 16
        // bytes.
        unsafe {
            let words = |w: &[u64; 2]| vld1q_u64(w.as_ptr());
            let lanes = acc.as_chunks_mut::<2>().0;
            let mut sums: [uint64x2_t; 4] = std::array::from_fn(|i| words(&lanes[i]));
            for (stripe, key) in block.iter().zip(SECRET.array_windows::<8>()) {
                let (data, key) = (stripe.as_chunks::<16>().0, key.as_chunks::<2>().0);
                for i in 0..4 {
                    let d = vreinterpretq_u64_u8(vld1q_u8(data[i].as_ptr()));
                    let keyed = veorq_u64(d, words(&key[i]));
                    let halves = vmull_u32(vmovn_u64(keyed), vshrn_n_u64::<32>(keyed));
                    sums[i] = vaddq_u64(sums[i], vaddq_u64(halves, vextq_u64::<1>(d, d)));
                }
            }
            for (lane, sum) in lanes.iter_mut().zip(sums) {
                vst1q_u64(lane.as_mut_ptr(), sum);
            }
        }
    }

    pub fn long(data: &[u8], seed: u64) -> u64 {
        let mut acc = [
            seed ^ 0xC2B2_AE3D_27D4_EB4F,
            P1,
            seed.wrapping_add(0x27D4_EB2F_1656_67C5),
            0x1656_67B1_9E37_79F9,
            seed.wrapping_sub(0x85EB_CA77_C2B2_AE63),
            0x85EB_CA77_C2B2_AE63,
            seed ^ 0x9E37_79B9_7F4A_7C15,
            0x27D4_EB2F_1656_67C5,
        ];
        let (stripes, rest) = data.as_chunks::<64>();
        for block in stripes.chunks(16) {
            accumulate(&mut acc, block);
            if block.len() == 16 {
                for (a, key) in acc.iter_mut().zip(&SECRET[16..]) {
                    *a = (*a ^ *a >> 47 ^ key).wrapping_mul(0x9E37_79B1);
                }
            }
        }
        fold(&acc, rest, data.len(), seed)
    }
}

/// Sixteen bytes at a time through one AES round into one of eight states, twice as fast as
/// [`multiply`] on an M1 Pro. Eight, as each is a chain of dependent rounds: four left the unit
/// waiting.
#[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
mod aes {
    use super::{SECRET, fold};
    use std::arch::aarch64::{
        uint8x16_t, vaeseq_u8, vaesmcq_u8, vdupq_n_u64, vgetq_lane_u64, vld1q_u8,
        vreinterpretq_u8_u64, vreinterpretq_u64_u8,
    };

    #[target_feature(enable = "neon,aes")]
    fn round(state: uint8x16_t, with: uint8x16_t) -> uint8x16_t {
        vaesmcq_u8(vaeseq_u8(state, with))
    }

    #[target_feature(enable = "neon,aes")]
    fn load(b: &[u8; 16]) -> uint8x16_t {
        // SAFETY: 16 readable bytes.
        unsafe { vld1q_u8(b.as_ptr()) }
    }

    #[target_feature(enable = "neon,aes")]
    pub fn long(data: &[u8], seed: u64) -> u64 {
        let both = |x: u64| vreinterpretq_u8_u64(vdupq_n_u64(x));
        let mut s: [uint8x16_t; 8] = std::array::from_fn(|i| both(seed ^ SECRET[i]));
        let (blocks, mut rest) = data.as_chunks::<128>();
        for block in blocks {
            let block = block.as_chunks::<16>().0;
            for i in 0..8 {
                s[i] = round(s[i], load(&block[i]));
            }
        }
        if let Some((half, after)) = rest.split_first_chunk::<64>() {
            for (s, b) in s.iter_mut().zip(half.as_chunks::<16>().0) {
                *s = round(*s, load(b));
            }
            rest = after;
        }
        // Pairwise into one state, then two rounds more, so every byte in reaches every byte
        // out.
        let [a, b, c, d, e, f, g, h] = s;
        let [a, c, e, g] = [round(a, b), round(c, d), round(e, f), round(g, h)];
        let key = both(SECRET[20]);
        let last = round(round(round(round(a, c), round(e, g)), key), key);
        let last = vreinterpretq_u64_u8(last);
        let lanes = [vgetq_lane_u64::<0>(last), vgetq_lane_u64::<1>(last)];
        fold(&lanes, rest, data.len(), seed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bytes(n: usize) -> Vec<u8> {
        (0..n as u32)
            .map(|i| (i.wrapping_mul(2_654_435_761) >> 13) as u8)
            .collect()
    }

    type Form = fn(&[u8], u64) -> u64;

    fn forms() -> Vec<Form> {
        vec![
            short,
            multiply::long,
            #[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
            // SAFETY: as in `content`.
            |data, seed| unsafe { aes::long(data, seed) },
        ]
    }

    #[test]
    fn every_byte_the_length_and_the_seed_count() {
        for form in forms() {
            for n in [0, 1, 7, 31, 64, 200, 256, 1024, 1100, 2500] {
                let mut b = bytes(n);
                let h = form(&b, 1);
                assert_ne!(form(&b, 2), h);
                for i in 0..n {
                    b[i] ^= 0x10;
                    assert_ne!(form(&b, 1), h, "{n} bytes, byte {i}");
                    b[i] ^= 0x10;
                }
                b.push(0);
                assert_ne!(form(&b, 1), h, "{n} bytes and a zero");
            }
        }
    }

    /// What the C engine made of these bytes, whose names texture packs hold. The forms: short,
    /// multiply and AES.
    #[test]
    fn the_names_in_texture_packs_hold() {
        const NAMES: [(usize, [u64; 3]); 8] = [
            (
                0,
                [
                    0x82B3_46D7_DE15_3F50,
                    0x2823_9DEA_8800_B133,
                    0x25CD_B451_ECE2_E400,
                ],
            ),
            (
                5,
                [
                    0xB09C_C2B1_AA0C_E442,
                    0xB711_DF43_E30C_C959,
                    0xFE50_01A9_F4ED_3F56,
                ],
            ),
            (
                32,
                [
                    0x5C2B_729B_F3B8_C1D1,
                    0x2D47_8CE6_70E7_A4C6,
                    0xD6F3_378E_59E2_F994,
                ],
            ),
            (
                100,
                [
                    0xE5B6_73AC_4D9F_2E02,
                    0x9947_37FD_B01A_2042,
                    0xBA4C_CA87_425C_276D,
                ],
            ),
            (
                255,
                [
                    0x98EF_8309_8997_69D1,
                    0x32C0_5B52_278D_B213,
                    0x176A_5A56_52C6_1E8B,
                ],
            ),
            (
                256,
                [
                    0xCC70_33AA_89D1_2B11,
                    0x9368_6D38_0B97_F4C5,
                    0xBEC2_8BB3_ED2D_C863,
                ],
            ),
            (
                1024,
                [
                    0x1E1A_5200_BA7D_98EC,
                    0x43F5_1A4D_66B3_9A11,
                    0x97A7_61DE_4C60_1858,
                ],
            ),
            (
                2500,
                [
                    0x7D7B_A110_DAE2_33C6,
                    0x1A44_CFE4_725C_E13C,
                    0xBBF0_08B3_82AC_7018,
                ],
            ),
        ];
        let b = bytes(2500);
        for (n, names) in NAMES {
            for (form, name) in forms().into_iter().zip(names) {
                assert_eq!(form(&b[..n], TEXTURE_SEED), name, "{n} bytes");
            }
            let long =
                names[1 + usize::from(cfg!(all(target_arch = "aarch64", target_feature = "aes")))];
            let name = if n < LONG { names[0] } else { long };
            assert_eq!(content(&b[..n], TEXTURE_SEED), name, "{n} bytes");
        }
    }
}

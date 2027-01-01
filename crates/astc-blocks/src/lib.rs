//! BC1, BC2 and BC3 blocks as ASTC 4x4 blocks, for GPUs that take only the latter: nearly every
//! phone's that has no BC.
//!
//! The two formats hold a 4 by 4 block the same way, as two end colours and each texel's place
//! between them, so nothing is decoded and fitted again: the ends and the places are carried over.
//! A BC1 block without holes keeps its exact end colours, and its places differ by under a half of
//! one percent of the way. Where alpha varies on its own, the ends keep between five and seven bits
//! and BC3's eight steps of alpha become four, or six on a map of normals ([`Maps::Normals`]).
//!
//! An ASTC block takes 16 bytes: as many as BC2 and BC3, twice BC1, and a quarter of plain RGBA8.

mod sequence;

use sequence::{Bits, Ends, Steps};

/// The compressed format a block comes in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum From {
    Bc1,
    Bc2,
    Bc3,
}

impl From {
    #[must_use]
    pub const fn block_bytes(self) -> usize {
        match self {
            Self::Bc1 => 8,
            Self::Bc2 | Self::Bc3 => 16,
        }
    }
}

/// What the texture's channels are.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Maps {
    Colours,
    /// A normal's x in alpha and its y in green, as BC3 keeps them. Red and blue become green.
    Normals,
}

/// Bytes of an ASTC block.
pub const BLOCK: usize = 16;

/// Converts whole blocks, in their order, onto the end of `out`. A last part of one is left out.
pub fn convert(from: From, maps: Maps, blocks: &[u8], out: &mut Vec<u8>) {
    let blocks = blocks.chunks_exact(from.block_bytes());
    out.reserve(blocks.len() * BLOCK);
    for b in blocks {
        out.extend_from_slice(&block(from, maps, b));
    }
}

/// A block's two end colours, eight bits a channel, and each texel's place between them in 64ths;
/// `None` for BC1's transparent texels.
struct Colours {
    ends: [[u8; 3]; 2],
    places: [Option<u8>; 16],
}

const fn five_six_five(c: u16) -> [u8; 3] {
    let (r, g, b) = (c >> 11, c >> 5 & 63, c & 31);
    [
        (r << 3 | r >> 2) as u8,
        (g << 2 | g >> 4) as u8,
        (b << 3 | b >> 2) as u8,
    ]
}

fn colours(from: From, b: &[u8]) -> Colours {
    let ends = [[b[0], b[1]], [b[2], b[3]]].map(u16::from_le_bytes);
    let bits = u32::from_le_bytes([b[4], b[5], b[6], b[7]]);
    // BC2 and BC3 always have two colours in between, whatever the order of the ends.
    let places = if from != From::Bc1 || ends[0] > ends[1] {
        [Some(0), Some(64), Some(21), Some(43)]
    } else {
        [Some(0), Some(64), Some(32), None]
    };
    Colours {
        ends: ends.map(five_six_five),
        places: std::array::from_fn(|i| places[(bits >> (2 * i) & 3) as usize]),
    }
}

/// Each texel's alpha.
fn alphas(from: From, b: &[u8], colours: &Colours) -> [u8; 16] {
    let bits = |b: &[u8]| (b.iter().rev()).fold(0u64, |all, &b| all << 8 | u64::from(b));
    match from {
        From::Bc1 => colours.places.map(|p| if p.is_some() { 255 } else { 0 }),
        From::Bc2 => {
            let all = bits(b);
            std::array::from_fn(|i| (all >> (4 * i) & 15) as u8 * 17)
        }
        From::Bc3 => {
            let [a, z] = [b[0], b[1]].map(u16::from);
            let all = bits(&b[2..8]);
            std::array::from_fn(|i| {
                let k = (all >> (3 * i) & 7) as u16;
                let mix = |k: u16, n: u16| (((n - k) * a + k * z + n / 2) / n) as u8;
                match (k, a > z) {
                    (0, _) => a as u8,
                    (1, _) => z as u8,
                    (k, true) => mix(k - 1, 7),
                    (6, false) => 0,
                    (7, false) => 255,
                    (k, false) => mix(k - 1, 5),
                }
            })
        }
    }
}

/// How two end values and texels between them are held ("colour endpoint mode").
#[derive(Clone, Copy)]
enum Mode {
    GreyAlpha = 4,
    Rgb = 8,
    Rgba = 12,
}

/// Puts a block together: the ends' `values`, and each texel's `places`, in turn if there are two
/// (the second is alpha's).
fn pack(mode: Mode, values: &[u8], steps: Steps, places: &[[u8; 2]; 16], two: bool) -> [u8; 16] {
    let each = if two { 2 } else { 1 };
    let places = places.iter().flat_map(|p| &p[..each]).copied();
    let count = 16 * each;
    let of_places = steps.bits(count);
    let room = 128 - 17 - of_places - if two { 2 } else { 0 };
    let ends = Ends::finest(values.len(), room);
    let mut out = Bits::default();
    // A grid of 4 by 4 places, with so many steps, once or twice.
    let [low, high] = steps.grid_bits();
    out.put(high | low << 4 | 2 << 5 | u32::from(two) << 10, 11);
    out.put(0, 2);
    out.put(mode as u32, 4);
    ends.steps
        .write(&mut out, values.iter().map(|&v| ends.nearest(v)));
    let mut tail = Bits::default();
    steps.write(&mut tail, places.map(|p| steps.nearest_place(p)));
    let mut all = out.all() | tail.all().reverse_bits();
    if two {
        // The channel with places of its own: alpha.
        all |= 3 << (128 - of_places - 2);
    }
    all.to_le_bytes()
}

/// The two ends of some alphas and each one's place between them.
fn spread(alphas: &[u8; 16]) -> ([u8; 2], [u8; 16]) {
    let (low, high) = alphas
        .iter()
        .fold((255, 0), |(l, h), &a| (a.min(l), a.max(h)));
    let wide = u16::from(high - low).max(1);
    (
        [low, high],
        alphas.map(|a| ((u16::from(a - low) * 64 + wide / 2) / wide) as u8),
    )
}

/// The colours' ends in the order ASTC takes as they are: the darker first. The other order would
/// mean something else. What counts is what they become as they are kept.
fn in_order(c: &mut Colours, ends: &Ends) {
    let sum = |e: [u8; 3]| {
        let kept = e.map(|v| u32::from(ends.kept(v)));
        kept.iter().sum::<u32>()
    };
    if sum(c.ends[1]) < sum(c.ends[0]) {
        c.ends.swap(0, 1);
        c.places = c.places.map(|p| p.map(|p| 64 - p));
    }
}

/// A solid block with two colours between its ends, which is most of them: every field is where it
/// always is, so the 16 places go over at once.
fn solid(b: [u8; 8]) -> [u8; 16] {
    let [a, z] = [[b[0], b[1]], [b[2], b[3]]].map(|c| five_six_five(u16::from_le_bytes(c)));
    let sum = |c: [u8; 3]| c.iter().map(|&v| u32::from(v)).sum::<u32>();
    let turned = sum(z) < sum(a);
    let (low, high) = if turned { (z, a) } else { (a, z) };
    let places = u32::from_le_bytes([b[4], b[5], b[6], b[7]]);
    // 0, 1, 2 and 3 are the ends, then what is between them; in ASTC they go up in order.
    let odd = places & 0x5555_5555;
    let up = odd << 1 | (places >> 1 ^ places) & 0x5555_5555;
    let up = if turned { !up } else { up };
    let ends = [low[0], high[0], low[1], high[1], low[2], high[2], 0, 0];
    // The grid with four steps, one part, plain colours.
    let head = 0b10 | 2 << 5 | (Mode::Rgb as u128) << 13;
    let all =
        head | u128::from(u64::from_le_bytes(ends)) << 17 | u128::from(up.reverse_bits()) << 96;
    all.to_le_bytes()
}

/// The colours' half, if the whole block is as [`solid`] takes it.
fn is_solid(from: From, b: &[u8]) -> Option<[u8; 8]> {
    let half = *b.last_chunk::<8>()?;
    let opaque = match from {
        From::Bc1 => [half[1], half[0]] > [half[3], half[2]],
        From::Bc2 => b[..8] == [255; 8],
        // Every place at the first end.
        From::Bc3 => b[0] == 255 && b[2..8] == [0; 6],
    };
    opaque.then_some(half)
}

fn block(from: From, maps: Maps, b: &[u8]) -> [u8; 16] {
    if let Some(half) = is_solid(from, b)
        && (maps == Maps::Colours || from == From::Bc1)
    {
        return solid(half);
    }
    let mut c = colours(from, &b[b.len() - 8..]);
    let alphas = alphas(from, b, &c);
    let ([low, high], alpha_places) = spread(&alphas);
    if maps == Maps::Normals && from != From::Bc1 {
        return normals(&c, [low, high], &alpha_places);
    }
    let halves = c.places.contains(&Some(32)) || c.places.contains(&None);
    let steps = if halves { Steps::THREE } else { Steps::FOUR };
    if low == high {
        in_order(&mut c, Ends::finest(6, 48));
        let [a, z] = c.ends;
        let places = c.places.map(|p| [p.unwrap_or(32), 0]);
        let colours = [a[0], z[0], a[1], z[1], a[2], z[2], low, high];
        return if low == 255 {
            pack(Mode::Rgb, &colours[..6], steps, &places, false)
        } else {
            pack(Mode::Rgba, &colours, steps, &places, false)
        };
    }
    in_order(&mut c, Ends::finest(8, 128 - 17 - 2 - steps.bits(32)));
    let [a, z] = c.ends;
    let places = std::array::from_fn(|i| [c.places[i].unwrap_or(32), alpha_places[i]]);
    let ends = [a[0], z[0], a[1], z[1], a[2], z[2], low, high];
    pack(Mode::Rgba, &ends, steps, &places, true)
}

/// A block whose green and alpha are all that counts.
fn normals(c: &Colours, alpha: [u8; 2], alpha_places: &[u8; 16]) -> [u8; 16] {
    let green = c.ends.map(|e| e[1]);
    let ends = [green[0], green[1], alpha[0], alpha[1]];
    let places = std::array::from_fn(|i| [c.places[i].unwrap_or(32), alpha_places[i]]);
    // Wide slopes need more steps between the ends, gentle ones finer ends.
    let wide = |[a, z]: [u8; 2]| a.abs_diff(z);
    let steps = if wide(green).max(wide(alpha)) > 48 {
        Steps::SIX
    } else {
        Steps::FIVE
    };
    pack(Mode::GreyAlpha, &ends, steps, &places, true)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Numbers that look random, the same every time.
    fn random(seed: &mut u64) -> u64 {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 7;
        *seed ^= *seed << 17;
        *seed
    }

    fn before(from: From, b: &[u8]) -> [u8; 64] {
        let mut out = [0; 64];
        match from {
            From::Bc1 => bcdec_rs::bc1(b, &mut out, 16),
            From::Bc2 => bcdec_rs::bc2(b, &mut out, 16),
            From::Bc3 => bcdec_rs::bc3(b, &mut out, 16),
        }
        out
    }

    fn after(b: &[u8; 16]) -> [u8; 64] {
        let mut image = [0; 16];
        texture2ddecoder::decode_astc_4_4(b, 4, 4, &mut image).unwrap();
        let mut out = [0; 64];
        for (to, from) in out.as_chunks_mut::<4>().0.iter_mut().zip(image) {
            // Blue first, as one number.
            let [b, g, r, a] = from.to_le_bytes();
            *to = [r, g, b, a];
        }
        out
    }

    /// The mean and the largest difference over many random blocks, of the channels in `of`.
    /// Colour isn't compared where it can't be seen.
    fn off(from: From, maps: Maps, of: &[usize], change: impl Fn(&mut [u8], u64)) -> (f64, u8) {
        let mut seed = 0x9e37_79b9_7f4a_7c15;
        let (mut sum, mut most, mut n) = (0, 0, 0);
        for _ in 0..4000 {
            let mut b = [random(&mut seed), random(&mut seed)]
                .map(u64::to_le_bytes)
                .concat();
            b.truncate(from.block_bytes());
            change(&mut b, random(&mut seed));
            let (a, z) = (before(from, &b), after(&block(from, maps, &b)));
            for (a, z) in a.as_chunks::<4>().0.iter().zip(z.as_chunks::<4>().0) {
                for &k in of {
                    if k < 3 && a[3] == 0 {
                        continue;
                    }
                    let d = a[k].abs_diff(z[k]);
                    sum += u32::from(d);
                    n += 1;
                    most = most.max(d);
                }
            }
        }
        (f64::from(sum) / f64::from(n), most)
    }

    #[test]
    fn a_bc1_block_keeps_its_colours() {
        // Four colours: the first end the larger.
        let (mean, most) = off(From::Bc1, Maps::Colours, &[0, 1, 2, 3], |b, _| {
            if b[..2].iter().rev().lt(b[2..4].iter().rev()) {
                b[..4].rotate_left(2);
            }
        });
        assert!(mean < 0.5 && most <= 2, "{mean} {most}");
    }

    #[test]
    fn a_bc1_block_keeps_its_holes() {
        let (mean, most) = off(From::Bc1, Maps::Colours, &[3], |_, _| ());
        assert_eq!((mean, most), (0.0, 0));
        let (mean, most) = off(From::Bc1, Maps::Colours, &[0, 1, 2], |b, _| {
            if b[..2].iter().rev().gt(b[2..4].iter().rev()) {
                b[..4].rotate_left(2);
            }
        });
        assert!(mean < 1.0 && most <= 3, "{mean} {most}");
    }

    #[test]
    fn a_solid_bc3_block_is_as_good_as_bc1() {
        let (mean, most) = off(From::Bc3, Maps::Colours, &[0, 1, 2, 3], |b, _| {
            b[..8].copy_from_slice(&[255, 255, 0, 0, 0, 0, 0, 0]);
        });
        assert!(mean < 0.5 && most <= 2, "{mean} {most}");
    }

    #[test]
    fn varying_alpha_costs_a_little_of_both() {
        for from in [From::Bc2, From::Bc3] {
            let (mean, most) = off(from, Maps::Colours, &[0, 1, 2], |_, _| ());
            assert!(mean < 2.5 && most <= 6, "{from:?} {mean} {most}");
            let (mean, most) = off(from, Maps::Colours, &[3], |_, _| ());
            assert!(mean < 22.0 && most <= 46, "{from:?} {mean} {most}");
        }
    }

    #[test]
    fn normals_keep_their_slopes() {
        // Real slopes are gentle: ends within 32 of each other.
        let gentle = |b: &mut [u8], r: u64| {
            b[0] = b[0].max(40);
            b[1] = b[0] - 1 - (r & 31) as u8;
            let end = u16::from_le_bytes([b[8], b[9]]);
            let green = (end >> 5 & 63).saturating_sub((r >> 5 & 7) as u16);
            b[10..12].copy_from_slice(&(end & !(63 << 5) | green << 5).to_le_bytes());
        };
        let (mean, most) = off(From::Bc3, Maps::Normals, &[1, 3], gentle);
        assert!(mean < 1.2 && most <= 5, "{mean} {most}");
        let (mean, most) = off(From::Bc3, Maps::Normals, &[1, 3], |_, _| ());
        assert!(mean < 5.0 && most <= 30, "{mean} {most}");
    }

    #[test]
    fn the_short_way_gives_the_same_block() {
        let mut seed = 7;
        for _ in 0..4000 {
            let mut half = random(&mut seed).to_le_bytes();
            if [half[1], half[0]] <= [half[3], half[2]] {
                half[..4].rotate_left(2);
            }
            if half[..2] == half[2..4] {
                continue;
            }
            let mut c = colours(From::Bc1, &half);
            in_order(&mut c, Ends::finest(6, 48));
            let [a, z] = c.ends;
            let places = c.places.map(|p| [p.unwrap(), 0]);
            let ends = [a[0], z[0], a[1], z[1], a[2], z[2]];
            let long = pack(Mode::Rgb, &ends, Steps::FOUR, &places, false);
            assert_eq!(solid(half), long);
            let bc3 = [&[255, 0, 0, 0, 0, 0, 0, 0], &half[..]].concat();
            assert_eq!(block(From::Bc3, Maps::Colours, &bc3), long);
        }
    }

    #[test]
    fn only_whole_blocks_are_converted() {
        let mut out = Vec::new();
        convert(From::Bc1, Maps::Colours, &[0; 20], &mut out);
        assert_eq!(out.len(), 2 * BLOCK);
        convert(From::Bc3, Maps::Normals, &[0; 15], &mut out);
        assert_eq!(out.len(), 2 * BLOCK);
    }
}

//! How long a 1024 by 1024 texture takes, by its format: random blocks, the worst there are, then
//! solid ones.

use std::hint::black_box;
use std::time::Instant;

use astc_blocks::{From, Maps, convert};

fn main() {
    let mut seed = 0x9e37_79b9_7f4a_7c15_u64;
    let mut random = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let data: Vec<u8> = (0..1 << 17).flat_map(|_| random().to_le_bytes()).collect();
    for (from, maps, solid) in [
        (From::Bc1, Maps::Colours, true),
        (From::Bc1, Maps::Colours, false),
        (From::Bc2, Maps::Colours, false),
        (From::Bc3, Maps::Colours, false),
        (From::Bc3, Maps::Normals, false),
    ] {
        let mut blocks = data[..from.block_bytes() << 16].to_vec();
        if solid {
            for b in blocks.as_chunks_mut::<8>().0 {
                b[1] |= 0x80;
                b[3] &= 0x7f;
            }
        }
        let mut out = Vec::new();
        let mut times: Vec<_> = (0..15)
            .map(|_| {
                out.clear();
                let start = Instant::now();
                convert(from, maps, black_box(&blocks), &mut out);
                black_box(&out);
                start.elapsed()
            })
            .collect();
        times.sort_unstable();
        println!("{from:?} {maps:?} solid {solid}: {:.2?}", times[7]);
    }
}

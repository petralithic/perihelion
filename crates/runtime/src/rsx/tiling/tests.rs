//! The tiling's addresses, table and range copies (once `libs/video/tests/test_rsx_tiling.c`).
//!
//! The vectors come from envytools' `tile_translate_addr` (`nvhw/tile.c`) itself, built
//! unmodified with the RSX's memory configuration, with the four in-block bits the module
//! names set the RSX's way; one per pitch class the function distinguishes: a power of two
//! (factor 32, 8 and 2) and a prime multiple (5120 = 5 x 4 x 256). The first is a retail
//! title's tile 4 (main 0x30000, 0x580000 bytes, pitch 8192, bank 2).

#![allow(clippy::cast_possible_truncation)] // byte patterns from u32 counters

use std::sync::{Mutex, MutexGuard};

use super::{Guest, LOCATION_MAIN, Tile, find, footprint, read, set, write};

/// The table is one per process; the tests that bind tiles take turns.
pub fn table() -> MutexGuard<'static, ()> {
    static LOCK: Mutex<()> = Mutex::new(());
    LOCK.lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

fn unbind_all() {
    for i in 0..15 {
        set(i, 0, 0, 0, 0, 0);
    }
}

const LOCATION_LOCAL: u32 = 0;
const TILE4: Tile = Tile {
    offset: 0x30000,
    size: 0x58_0000,
    pitch: 8192,
    bank: 2,
};

fn vectors(t: Tile, v: &[(u32, u32)]) {
    for &(lin, want) in v {
        assert_eq!(t.address(lin), Some(want), "pitch {}: 0x{lin:X}", t.pitch);
    }
}

#[test]
fn addresses_match_envytools() {
    vectors(
        TILE4,
        &[
            (0x12_3f52, 0x12_beb2),
            (0x2b_e4de, 0x2c_c67e),
            (0x43_526f, 0x47_c3cf),
            (0x44_8368, 0x43_4d08),
            (0x55_d763, 0x58_d343),
            (0x10_2334, 0xb_af34),
        ],
    );
    vectors(
        Tile {
            offset: 0x10_0000,
            size: 0x10_0000,
            pitch: 2048,
            bank: 0,
        },
        &[
            (0x17_2525, 0x17_6385),
            (0x1d_75ad, 0x1d_2bcd),
            (0x1f_b57d, 0x1f_735d),
            (0x1e_1d73, 0x1f_41f3),
            (0x17_ad8a, 0x17_74aa),
            (0x10_14c3, 0x11_06c3),
        ],
    );
    vectors(
        Tile {
            offset: 0,
            size: 0x88_0000,
            pitch: 5120,
            bank: 1,
        },
        &[
            (0x14_aa4e, 0x16_8e8e),
            (0x1c_593a, 0x1d_2f5a),
            (0x49_8893, 0x47_e8b3),
            (0x19_19e9, 0x1a_05a9),
            (0x73_1c94, 0x75_0434),
            (0x2_f0ee, 0x3_672e),
        ],
    );
    vectors(
        Tile {
            offset: 0x1_0000,
            size: 0x4_0000,
            pitch: 512,
            bank: 3,
        },
        &[
            (0x4_ec1b, 0x4_b2db),
            (0x3_838c, 0x3_862c),
            (0x2_ae8a, 0x2_96ea),
            (0x4_2d80, 0x4_d4c0),
            (0x3_0319, 0x3_4239),
            (0x3_c800, 0x3_2080),
        ],
    );
}

#[test]
fn the_tiling_permutes_32_byte_blocks() {
    let t = TILE4;
    let mut seen = vec![false; (t.size / 32) as usize];
    for b in 0..t.size / 32 {
        let lin = t.offset + b * 32;
        let a = t.address(lin).expect("inside the tile");
        assert!(a - t.offset < t.size);
        assert_eq!(t.address(lin + 31), Some(a + 31), "a block stays together");
        let s = &mut seen[((a - t.offset) / 32) as usize];
        assert!(!*s, "two blocks on one");
        *s = true;
    }
    assert_eq!(
        t.address(t.offset - 1),
        None,
        "a byte before the tile has no tiled address"
    );
}

#[test]
fn pitches_without_a_tiling() {
    for pitch in [0, 256, 768 + 1, 9 * 256, 11 * 512, 0x2_0000] {
        assert!(Tile { pitch, ..TILE4 }.layout().is_none(), "pitch {pitch}");
    }
    for pitch in [512, 768, 1280, 1792, 3328, 0x1_0000] {
        assert!(Tile { pitch, ..TILE4 }.layout().is_some(), "pitch {pitch}");
    }
}

/// Guest main memory for the range copies: `GUEST` bytes, IO page p at host page p ^ scatter,
/// and `hole` (when set) an IO page nothing backs.
const GUEST: u32 = 8 << 20;
const PAGE: u32 = 0x10_0000;

struct Mem {
    buf: Vec<u8>,
    scatter: u32,
    hole: Option<u32>,
}

impl Mem {
    fn new() -> Self {
        Self {
            buf: vec![0; GUEST as usize],
            scatter: 0,
            hole: None,
        }
    }

    fn host(&self, offset: u32) -> usize {
        (((offset / PAGE) ^ self.scatter) * PAGE + offset % PAGE) as usize
    }

    /// The host byte the RSX keeps location offset `lin` at.
    fn rsx_byte(&self, lin: u32) -> u8 {
        let a = find(LOCATION_MAIN, lin, 1).map_or(lin, |t| t.address(lin).expect("tiled"));
        self.buf[self.host(a)]
    }
}

impl Guest for Mem {
    fn ptr(&mut self, location: u32, offset: u32, len: u32) -> Option<*mut u8> {
        if location != LOCATION_MAIN || u64::from(offset) + u64::from(len) > u64::from(GUEST) {
            return None;
        }
        // one page at a time
        assert_eq!(
            offset / PAGE,
            (offset + len - 1) / PAGE,
            "a copy asked for more than a page"
        );
        if self.hole == Some(offset / PAGE) {
            return None;
        }
        let h = self.host(offset);
        Some(self.buf[h..].as_mut_ptr())
    }
}

#[test]
fn range_copies() {
    let _g = table();
    unbind_all();
    let mut m = Mem::new();
    let t4 = TILE4;
    set(4, LOCATION_MAIN, t4.offset, t4.size, t4.pitch, t4.bank);

    // a 480-pixel row, not block aligned, into the tiling and back
    let buf: Vec<u8> = (0..1920u32).map(|i| (i * 7 + 3) as u8).collect();
    let at = t4.offset + 17 * 8192 + 2048 + 4;
    let mut back = vec![0u8; 1920];
    assert!(write(&mut m, LOCATION_MAIN, at, &buf));
    assert!(read(&mut m, LOCATION_MAIN, at, &mut back));
    let ta = t4.address(at).unwrap();
    assert_eq!(buf, back);
    assert_eq!(m.buf[ta as usize], buf[0]);
    assert_ne!(ta, at, "written at its tiled address");

    // a range from before a tile through it and a second tile right after it, to past both;
    // each tile whole 64-row bands (a partial band's tiled addresses run past the tile, and
    // those bytes are skipped)
    let a = Tile {
        offset: 0x60_0000,
        size: 0x1_0000,
        pitch: 512,
        bank: 3,
    };
    let b = Tile {
        offset: 0x61_0000,
        size: 0x5_0000,
        pitch: 5120,
        bank: 1,
    };
    set(0, LOCATION_MAIN, a.offset, a.size, a.pitch, a.bank);
    set(1, LOCATION_MAIN, b.offset, b.size, b.pitch, b.bank);
    let from = a.offset - 100;
    let len = a.size + b.size + 200;
    let buf: Vec<u8> = (0..len).map(|i| (i * 13 + (i >> 8)) as u8).collect();
    assert!(write(&mut m, LOCATION_MAIN, from, &buf));
    let misplaced = (0..len)
        .filter(|&i| m.rsx_byte(from + i) != buf[i as usize])
        .count();
    assert_eq!(
        misplaced, 0,
        "every byte through its tile's tiling, linear outside them"
    );
    let mut back = vec![0u8; len as usize];
    assert!(read(&mut m, LOCATION_MAIN, from, &mut back));
    assert_eq!(buf, back);
    assert_eq!(m.buf[from as usize], buf[0]);
    assert_eq!(m.buf[(from + len - 1) as usize], buf[len as usize - 1]);

    // IO pages scattered in host memory: each tiled byte still lands on its own page
    m.scatter = 1;
    let wide = 0x1F_0000; // rows spanning IO pages 1 and 2
    let buf: Vec<u8> = (0..0x3_0000u32).map(|i| (i * 5 + 1) as u8).collect();
    assert!(write(&mut m, LOCATION_MAIN, wide, &buf));
    let misplaced = (0..0x3_0000u32)
        .filter(|&i| m.rsx_byte(wide + i) != buf[i as usize])
        .count();
    assert_eq!(misplaced, 0, "scattered IO pages reached page by page");
    m.scatter = 0;

    // an IO page nothing backs: the read zero-fills its bytes and says so, the rest arrive
    m.hole = Some(2);
    let mut back = vec![0xEEu8; 0x3_0000];
    assert!(!read(&mut m, LOCATION_MAIN, wide, &mut back));
    let (mut zeros, mut kept) = (0, 0);
    for i in 0..0x3_0000u32 {
        let t = find(LOCATION_MAIN, wide + i, 1).unwrap();
        if t.address(wide + i).unwrap() / PAGE == 2 {
            zeros += u32::from(back[i as usize] == 0);
        } else {
            kept += u32::from(back[i as usize] == m.rsx_byte(wide + i));
        }
    }
    assert_eq!(zeros + kept, 0x3_0000);
    assert!(zeros > 0);
    m.hole = None;

    // a local tile is transparent; unbound, main memory is linear again
    set(2, LOCATION_LOCAL, 0x70_0000, 0x1_0000, 1024, 0);
    assert!(find(LOCATION_MAIN, 0x70_0000, 0x1_0000).is_none());
    assert!(find(LOCATION_LOCAL, 0x70_0000, 0x1_0000).is_none());
    for i in [0, 1, 4] {
        set(i, 0, 0, 0, 0, 0);
    }
    assert!(!super::active());
    assert!(find(LOCATION_MAIN, 0, GUEST).is_none());
    let buf: Vec<u8> = (0..64u8).collect();
    write(&mut m, LOCATION_MAIN, at, &buf);
    assert_eq!(
        &m.buf[at as usize..at as usize + 64],
        &buf[..],
        "with no tile bound a write is linear"
    );
}

/// Every 32-byte block of a range is stored inside its footprint.
fn footprint_case(t: &Tile, offset: u32, len: u32) {
    let (any, lo, span) = footprint(LOCATION_MAIN, offset, len);
    assert!(any);
    assert!(lo <= offset && u64::from(lo) + u64::from(span) >= u64::from(offset) + u64::from(len));
    let mut p = offset & !31;
    while p < offset + len {
        let a = if p.wrapping_sub(t.offset) < t.size {
            t.address(p).unwrap()
        } else {
            p
        };
        assert!(
            a >= lo && a + 31 - lo < span,
            "pitch {}: block 0x{p:X} at 0x{a:X} outside 0x{lo:X}+0x{span:X}",
            t.pitch
        );
        p += 32;
    }
}

#[test]
fn footprints() {
    let _g = table();
    unbind_all();
    let t4 = TILE4;
    set(4, LOCATION_MAIN, t4.offset, t4.size, t4.pitch, t4.bank);
    footprint_case(&t4, t4.offset, 8192 * 351 + 1920); // a retail title's 480x352 texture
    footprint_case(&t4, t4.offset + 8192 * 100 + 64, 8192 * 7);
    footprint_case(&t4, t4.offset - 4096, 8192 * 70); // from before the tile
    footprint_case(&t4, t4.offset + t4.size - 8192 * 3, 8192 * 5); // past its end
    set(4, 0, 0, 0, 0, 0);
    let p5120 = Tile {
        offset: 0x10_0000,
        size: 0x28_0000,
        pitch: 5120,
        bank: 1,
    };
    set(
        3,
        LOCATION_MAIN,
        p5120.offset,
        p5120.size,
        p5120.pitch,
        p5120.bank,
    );
    footprint_case(&p5120, p5120.offset + 5120 * 64 * 3 + 640, 5120 * 90);
    footprint_case(&p5120, p5120.offset + 0x12345, 0x777);
    assert_eq!(
        footprint(LOCATION_MAIN, 0x1_0000, 0x1000),
        (false, 0x1_0000, 0x1000),
        "a range off every tile is its own footprint"
    );
    set(3, 0, 0, 0, 0, 0);
}

#[test]
fn find_takes_the_lowest_overlapping_tile() {
    let _g = table();
    unbind_all();
    set(7, LOCATION_MAIN, 0x20_0000, 0x1_0000, 1024, 5);
    set(2, LOCATION_MAIN, 0x30_0000, 0x1_0000, 1024, 0);
    set(20, LOCATION_MAIN, 0x10_0000, 0x1_0000, 1024, 0); // no such tile
    assert_eq!(
        find(LOCATION_MAIN, 0, u32::MAX),
        Some(Tile {
            offset: 0x20_0000,
            size: 0x1_0000,
            pitch: 1024,
            bank: 1
        })
    );
    assert_eq!(
        find(LOCATION_MAIN, 0x21_0000, 0x10_0000).map(|t| t.offset),
        Some(0x30_0000)
    );
    assert_eq!(find(LOCATION_MAIN, 0x21_0000, 0x1000), None);
    assert_eq!(find(LOCATION_MAIN, 0x20_0000, 0), None);
    unbind_all();
}

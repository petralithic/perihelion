//! The 2D and copy engines over a small guest memory, with a draw engine that writes down what it
//! is told.

use super::transfer::{Area, Engines, Rect, World};
use crate::rsx::tiling::{self, Tile};

const PAGE: u32 = 1 << 20;
/// Local memory: four megabytes from here on.
const LOCAL: u32 = 4 * PAGE;
const MAIN: u32 = 0xFEED_0001;
const VRAM: u32 = 0xFEED_0000;
const SURFACE: u32 = 0x3133_71C3;
const SWIZZLE: u32 = 0x3133_7A73;
const A8R8G8B8: u32 = 3;

struct Test {
    mem: Vec<u8>,
    /// The guest page of each IO page.
    pages: Vec<u32>,
    reserved: Vec<std::ops::Range<u32>>,
    stores: Vec<(u32, u32)>,
    engine: bool,
    on_gpu: bool,
    blits: Vec<(Area, Area)>,
    read: Vec<Rect>,
    written: Vec<Rect>,
    copies: Vec<(u32, u32)>,
    changed: Vec<(u32, u32)>,
    /// The bound tiles are the process's.
    _tiles: std::sync::MutexGuard<'static, ()>,
}

impl World for Test {
    fn ea(&self, location: u32, offset: u32) -> u32 {
        match self.pages.get((offset / PAGE) as usize) {
            Some(p) if location == 1 => p * PAGE + offset % PAGE,
            _ => LOCAL + offset,
        }
    }
    fn host(&self, ea: u32, len: u32) -> Option<*mut u8> {
        (u64::from(ea) + u64::from(len) <= self.mem.len() as u64)
            .then(|| self.mem.as_ptr().cast_mut().wrapping_add(ea as usize))
    }
    fn reserved(&self, dst: *const u8, len: u32) -> bool {
        let ea = (dst.addr() - self.mem.as_ptr().addr()) as u32;
        self.reserved
            .iter()
            .any(|r| r.start < ea + len && ea < r.end)
    }
    unsafe fn store(&mut self, dst: *mut u8, src: *const u8, len: u32) {
        self.stores
            .push(((dst.addr() - self.mem.as_ptr().addr()) as u32, len));
        unsafe { std::ptr::copy(src, dst, len as usize) };
    }
    fn draws(&self) -> bool {
        self.engine
    }
    fn gpu_blit(&mut self, from: &Area, to: &Area) -> bool {
        self.blits.push((*from, *to));
        self.on_gpu
    }
    fn reads(&mut self, r: &Rect) {
        self.read.push(*r);
    }
    fn wrote(&mut self, r: &Rect) {
        self.written.push(*r);
    }
    fn copies(&mut self, _: u32, offset: u32, len: u32) {
        self.copies.push((offset, len));
    }
    fn changed(&mut self, _: u32, offset: u32, len: u32) {
        self.changed.push((offset, len));
    }
}

/// Every 32-bit word of local memory's first megabyte names itself. IO pages 0 and 1 are guest
/// pages 3 and 1, apart in memory and in the other order.
fn world() -> (Engines, Test) {
    let mut t = Test {
        mem: vec![0; 8 * PAGE as usize],
        pages: vec![3, 1],
        reserved: vec![],
        stores: vec![],
        engine: false,
        on_gpu: false,
        blits: vec![],
        read: vec![],
        written: vec![],
        copies: vec![],
        changed: vec![],
        _tiles: tiling::tests::table(),
    };
    for i in 0..PAGE / 4 {
        t.put(LOCAL + i * 4, 0xFF00_0000 | i);
    }
    (Engines::new(), t)
}

impl Test {
    fn put(&mut self, ea: u32, v: u32) {
        self.mem[ea as usize..][..4].copy_from_slice(&v.to_be_bytes());
    }
    fn get(&self, ea: u32) -> u32 {
        u32::from_be_bytes(self.mem[ea as usize..][..4].try_into().unwrap())
    }
}

const FROM: u32 = 0;
const TO: u32 = 2 * PAGE;
const PITCH: u32 = 256;

/// The registers of a copy of `n` by `n` pixels out of a picture `scale` times larger.
fn blit(e: &Engines, t: &mut Test, n: u32, scale: u32, point: u32) {
    for (m, v) in [
        (0x0188, VRAM),
        (0x0300, 0xA),
        (0x0304, PITCH << 16),
        (0x030C, TO),
    ] {
        e.method(t, 3, m, v);
    }
    let side = n * scale;
    for (m, v) in [
        (0x0184, VRAM),
        (0x0300, A8R8G8B8),
        (0x0308, 0),
        (0x030C, 0),
        (0x0310, 0),
        (0x0314, n << 16 | n),
        (0x0318, scale << 20),
        (0x031C, scale << 20),
        (0x0400, side << 16 | side),
        (0x0404, PITCH),
        (0x0408, FROM),
        (0x040C, point),
    ] {
        e.method(t, 6, m, v);
    }
}

fn pixel(x: u32, y: u32) -> u32 {
    0xFF00_0000 | (y * PITCH / 4 + x)
}

/// The path most scaled copies took counted the start 256 times too small, so a 2:1 copy that
/// starts one pixel in began at column 0.
#[test]
fn a_scaled_copy_starts_where_it_is_told() {
    for (scale, point) in [
        (1, 0x0010_0010),
        (2, 0x0010_0010),
        (3, 0x0020_0050),
        (2, 0x0008_0008),
    ] {
        let (e, mut t) = world();
        blit(&e, &mut t, 8, scale, point);
        let (x0, y0) = ((point & 0xFFFF) >> 4, point >> 20);
        for y in 0..8 {
            for x in 0..8 {
                assert_eq!(
                    t.get(LOCAL + TO + y * PITCH + x * 4),
                    pixel(x0 + x * scale, y0 + y * scale),
                    "{x},{y} at 1:{scale}"
                );
            }
        }
    }
}

/// Once a title had used the swizzled surface, every later copy counted as one to it: none
/// between the draw engine's targets ran on the GPU, and one of the picture's size went into it.
#[test]
fn the_surface_a_copy_names_is_the_one_it_writes() {
    let (e, mut t) = world();
    (t.engine, t.on_gpu) = (true, true);
    let swizzled = TO + PAGE;
    e.method(&mut t, 4, 0x0300, 3 << 24 | 3 << 16 | 0xA);
    e.method(&mut t, 4, 0x0304, swizzled);
    e.method(&mut t, 6, 0x0198, SWIZZLE);
    blit(&e, &mut t, 8, 1, 0);
    assert_eq!((t.blits.len(), t.read.len()), (0, 1));
    assert_eq!(t.get(LOCAL + swizzled + 12), pixel(1, 1));
    assert_eq!(t.get(LOCAL + TO), 0);

    e.method(&mut t, 6, 0x0198, SURFACE);
    blit(&e, &mut t, 8, 2, 0);
    let (from, to) = t.blits.pop().unwrap();
    assert_eq!((from.offset, from.w, to.offset, to.w), (FROM, 16, TO, 8));
    t.on_gpu = false;
    blit(&e, &mut t, 8, 1, 0);
    assert_eq!(t.get(LOCAL + TO + PITCH + 4), pixel(1, 1));
}

/// A copy into part of a swizzled picture went to the linear surface set last. One into main
/// memory went to local memory.
#[test]
fn a_swizzled_picture_is_filled_in_parts_wherever_it_lies() {
    let (e, mut t) = world();
    e.method(&mut t, 5, 0x0184, MAIN);
    // 32 by 8, across the two IO pages, which are apart in memory.
    let at = PAGE - 64;
    e.method(&mut t, 5, 0x0300, 3 << 24 | 5 << 16 | 0xA);
    e.method(&mut t, 5, 0x0304, at);
    e.method(&mut t, 6, 0x0198, SWIZZLE);
    for out in 0..4 {
        blit(&e, &mut t, 8, 1, 0);
        e.method(&mut t, 6, 0x0310, out * 8);
        e.method(&mut t, 6, 0x040C, 0);
    }
    for y in 0..8u32 {
        for x in 0..32u32 {
            let mut m = 0;
            for b in 0..3 {
                m |= (x >> b & 1) << (2 * b) | (y >> b & 1) << (2 * b + 1);
            }
            m |= (x >> 3) << 6;
            let ea = t.ea(1, at + m * 4);
            assert_eq!(t.get(ea), pixel(x % 8, y), "{x},{y}");
        }
    }
    assert_eq!(t.get(LOCAL + TO), 0);
}

#[test]
fn the_clip_ends_a_copy() {
    let (e, mut t) = world();
    t.engine = true;
    blit(&e, &mut t, 8, 1, 0);
    t.mem[(LOCAL + TO) as usize..][..4096].fill(0);
    for (m, v) in [(0x0308, 2 << 16 | 1), (0x030C, 3 << 16 | 4), (0x040C, 0)] {
        e.method(&mut t, 6, m, v);
    }
    for y in 0..8 {
        for x in 0..8 {
            let inside = (1..5).contains(&x) && (2..5).contains(&y);
            let want = if inside { pixel(x, y) } else { 0 };
            assert_eq!(t.get(LOCAL + TO + y * PITCH + x * 4), want, "{x},{y}");
        }
    }
    let r = t.written.pop().unwrap();
    assert_eq!((r.offset, r.w, r.h), (TO + 2 * PITCH + 4, 4, 3));
}

/// Neighbouring IO pages were taken for neighbours in memory.
#[test]
fn a_copy_follows_the_io_table_from_page_to_page() {
    let (e, mut t) = world();
    let bytes = 2 * PAGE - 64;
    for (m, v) in [
        (0x0184, VRAM),
        (0x0188, MAIN),
        (0x030C, FROM),
        (0x0310, 32),
        (0x0314, 0),
        (0x0318, 0),
        (0x031C, bytes),
        (0x0320, 1),
        (0x0324, 0x101),
        (0x0328, 0),
    ] {
        assert!(e.copy_method(&mut t, m, v));
    }
    for i in (0..bytes).step_by(4) {
        let want = t.get(LOCAL + i);
        assert_eq!(t.get(t.ea(1, 32 + i)), want, "byte {i}");
    }
    // Page 1's end is not in the copy, nor is what follows page 0 in memory.
    assert_eq!(t.get(3 * PAGE), 0);
    assert_eq!(t.get(2 * PAGE - 32), 0);
}

/// An NV0039 copy wrote over a line an SPU had reserved without a word, so the SPU's next
/// conditional store put its old line back.
#[test]
fn a_copy_and_a_scaled_copy_tell_the_spus() {
    let (e, mut t) = world();
    t.reserved.push(LOCAL + TO..LOCAL + TO + 128);
    for (m, v) in [
        (0x030C, FROM),
        (0x0310, TO),
        (0x031C, 64),
        (0x0320, 1),
        (0x0328, 0),
    ] {
        e.copy_method(&mut t, m, v);
    }
    assert_eq!(t.stores, [(LOCAL + TO, 64)]);
    t.stores.clear();
    blit(&e, &mut t, 8, 2, 0);
    assert_eq!(t.stores, [(LOCAL + TO, 32)]);
    assert_eq!(t.get(LOCAL + TO + 4), pixel(2, 0));
}

/// Of whatever format: the draws that follow sample them.
#[test]
fn the_draw_engine_is_told_what_was_written() {
    let (e, mut t) = world();
    blit(&e, &mut t, 8, 1, 0);
    assert_eq!(t.changed, [], "nothing draws");
    t.engine = true;
    blit(&e, &mut t, 8, 1, 0);
    assert_eq!(t.changed, [(TO, 7 * PITCH + 32)]);
    // A pixel.
    e.method(&mut t, 5, 0x0304, 2 << 16 | 5);
    e.method(&mut t, 5, 0x0400, 7);
    assert_eq!(t.changed[1..], [(TO + 2 * PITCH + 20, 4)]);
    // The whole of a swizzled picture, 8 by 8.
    e.method(&mut t, 4, 0x0300, 3 << 24 | 3 << 16 | 0xA);
    e.method(&mut t, 4, 0x0304, TO + PAGE / 2);
    e.method(&mut t, 6, 0x0198, SWIZZLE);
    e.method(&mut t, 6, 0x040C, 0);
    assert_eq!(t.changed[2..], [(TO + PAGE / 2, 256)]);
}

/// The draw engine was not asked for the pixels of a copy that runs from the last line up.
#[test]
fn a_copy_with_a_negative_pitch_reads_the_targets_too() {
    let (e, mut t) = world();
    t.engine = true;
    for (m, v) in [
        (0x030C, FROM + 3 * PITCH),
        (0x0310, TO),
        (0x0314, PITCH.wrapping_neg()),
        (0x0318, PITCH),
        (0x031C, 16),
        (0x0320, 4),
        (0x0328, 0),
    ] {
        e.copy_method(&mut t, m, v);
    }
    assert_eq!(t.copies, [(FROM, 3 * PITCH + 16)]);
    assert_eq!(t.changed, [(TO, 3 * PITCH + 16)]);
    for y in 0..4 {
        assert_eq!(t.get(LOCAL + TO + y * PITCH), pixel(0, 3 - y));
    }
}

#[test]
fn subchannel_1_is_the_copy_engines_until_the_3d_engine_is_bound() {
    let (e, mut t) = world();
    assert!(e.copy_method(&mut t, 0x030C, 0));
    assert!(!e.copy_method(&mut t, 0x0300, 0));
    e.bind_subch1(0x3133_7000);
    assert!(!e.copy_method(&mut t, 0x030C, 0));
}

/// Pixels in the command stream, as a title's shader constants are patched. NV309E on the other
/// subchannel leaves them alone.
#[test]
fn pixels_in_the_stream_land_at_their_point() {
    let (e, mut t) = world();
    blit(&e, &mut t, 1, 1, 0);
    e.method(&mut t, 4, 0x0300, 0xA);
    e.method(&mut t, 4, 0x0304, 0x1234);
    e.method(&mut t, 5, 0x0304, 2 << 16 | 5);
    e.method(&mut t, 5, 0x0400, 0xAABB_CCDD);
    e.method(&mut t, 5, 0x0404, 0x1122_3344);
    let at = LOCAL + TO + 2 * PITCH + 20;
    assert_eq!((t.get(at), t.get(at + 4)), (0xAABB_CCDD, 0x1122_3344));
}

/// Every engine sees tiled main memory in the RSX's order. NV0039 took its bytes as they lie.
#[test]
fn the_engines_go_through_the_tiles() {
    let tile = Tile {
        offset: 0x1_0000,
        size: 0x8_0000,
        pitch: 2048,
        bank: 2,
    };
    let (e, mut t) = world();
    tiling::set(4, 1, tile.offset, tile.size, tile.pitch, tile.bank);
    let to = tile.offset + 3 * 2048;
    for (m, v) in [
        (0x0188, MAIN),
        (0x030C, FROM),
        (0x0310, to),
        (0x0314, PITCH),
        (0x0318, 2048),
        (0x031C, PITCH),
        (0x0320, 70),
        (0x0328, 0),
    ] {
        e.copy_method(&mut t, m, v);
    }
    let at = |t: &Test, x, y| t.get(t.ea(1, tile.address(to + y * 2048 + x * 4).unwrap()));
    for y in 0..70 {
        for x in 0..PITCH / 4 {
            assert_eq!(at(&t, x, y), pixel(x, y), "{x},{y}");
        }
    }
    // Back out, scaled, and a pixel from the stream.
    blit(&e, &mut t, 8, 2, 0x0010_0010);
    t.mem[(LOCAL + TO) as usize..][..4096].fill(0);
    for (m, v) in [
        (0x0184, MAIN),
        (0x0404, 2048),
        (0x0408, to),
        (0x040C, 0x0010_0010),
    ] {
        e.method(&mut t, 6, m, v);
    }
    assert_eq!(t.get(LOCAL + TO + PITCH + 4), pixel(3, 3));
    for (m, v) in [(0x0188, MAIN), (0x0304, 2048 << 16), (0x030C, to)] {
        e.method(&mut t, 2, m, v);
    }
    e.method(&mut t, 5, 0x0304, 1 << 16 | 9);
    e.method(&mut t, 5, 0x0400, 77);
    assert_eq!(at(&t, 9, 1), 77);
    tiling::set(4, 1, 0, 0, 0, 0);
}

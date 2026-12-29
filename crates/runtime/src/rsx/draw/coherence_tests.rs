use std::cell::RefCell;
use std::ffi::{c_int, c_void};

use super::*;
use crate::rsx::tiling::{LOCATION_MAIN, set};

const LOCAL: u32 = 0;
const PAGE: usize = 4096;
const EPOCH: u32 = 5;

/// Guest memory whose main IO pages lie in the reverse order, as nothing keeps a title from
/// mapping them, with a watch that is told what the game wrote.
struct Mem {
    bytes: Vec<u8>,
    main_pages: usize,
    game_wrote: Vec<std::ops::Range<usize>>,
    /// Bytes of own writes, and those outside any bracket.
    open: Vec<std::ops::Range<usize>>,
    stray: usize,
}

impl Mem {
    fn new(len: usize) -> Self {
        // Page aligned, as guest memory is: the first bytes are skipped.
        Self {
            bytes: vec![0xEE; len + PAGE],
            main_pages: len >> 20,
            game_wrote: vec![],
            open: vec![],
            stray: 0,
        }
    }

    fn base(&self) -> usize {
        self.bytes.as_ptr().align_offset(PAGE)
    }

    fn at(&self, location: u32, offset: u32) -> usize {
        let offset = offset as usize;
        if location == LOCATION_MAIN {
            ((self.main_pages - 1 - (offset >> 20)) << 20) | (offset & 0xF_FFFF)
        } else {
            offset
        }
    }

    fn get(&self, location: u32, offset: u32, n: usize) -> &[u8] {
        &self.bytes[self.base() + self.at(location, offset)..][..n]
    }

    fn put(&mut self, location: u32, offset: u32, bytes: &[u8]) {
        let at = self.base() + self.at(location, offset);
        self.bytes[at..][..bytes.len()].copy_from_slice(bytes);
    }

    fn place(&self, p: *const u8) -> usize {
        p.addr() - self.bytes.as_ptr().addr() - self.base()
    }
}

impl Guest for Mem {
    fn ptr(&mut self, location: u32, offset: u32, len: u32) -> Option<*mut u8> {
        let size = self.bytes.len() - PAGE;
        if offset as usize >= size {
            return None;
        }
        let at = self.at(location, offset);
        if at + len as usize > size {
            return None;
        }
        let base = self.base();
        Some(self.bytes[base + at..].as_mut_ptr())
    }

    unsafe fn store(&mut self, dst: *mut u8, src: *const u8, len: usize) {
        let at = self.place(dst);
        if !self.open.iter().any(|r| r.start <= at && at + len <= r.end) {
            self.stray += len;
        }
        // SAFETY: the caller's contract.
        unsafe { std::ptr::copy_nonoverlapping(src, dst, len) };
    }
}

impl Memory for Mem {
    fn page_size(&self) -> usize {
        PAGE
    }

    fn written_since(&self, p: *const u8, len: u32, epoch: u32) -> bool {
        let at = self.place(p);
        assert!(at.is_multiple_of(PAGE) && len.is_multiple_of(4096) && epoch == EPOCH);
        let end = at + len as usize;
        self.game_wrote.iter().any(|w| w.start < end && at < w.end)
    }

    fn own_write(&mut self, p: *mut u8, len: u32, begin: bool) {
        let at = self.place(p);
        let range = at..at + len as usize;
        if begin {
            self.open.push(range);
        } else {
            let i = self.open.iter().position(|r| *r == range).expect("begun");
            self.open.swap_remove(i);
        }
    }
}

#[derive(Default)]
struct Gpu {
    fails: bool,
    reads: u32,
    written: Option<(u32, [u32; 4], Vec<u8>)>,
}

/// Pixel (x, y) of the target: every byte its own.
fn px(x: u32, y: u32) -> [u8; 4] {
    #[allow(clippy::cast_possible_truncation)]
    [
        x as u8,
        y as u8,
        (x >> 8) as u8 ^ 0x40,
        0x80 | (y >> 8) as u8,
    ]
}

unsafe extern "C" fn readback(
    user: *mut c_void,
    _: u32,
    x: u32,
    y: u32,
    w: u32,
    h: u32,
    out: *mut c_void,
    pitch: u32,
) -> c_int {
    // SAFETY: the test's own.
    let gpu = unsafe { &*user.cast::<RefCell<Gpu>>() };
    gpu.borrow_mut().reads += 1;
    if gpu.borrow().fails {
        return -1;
    }
    // SAFETY: the engine's `h` rows of `pitch` bytes.
    let out = unsafe { std::slice::from_raw_parts_mut(out.cast::<u8>(), (pitch * h) as usize) };
    // A pixel is what fits the row: FP16 pixels are two of them.
    let words = pitch / 4;
    assert!(words == w || words == 2 * w);
    let left = x * words / w;
    for (i, p) in (0..).zip(out.as_chunks_mut::<4>().0) {
        *p = px(left + i % words, y + i / words);
    }
    0
}

unsafe extern "C" fn write(
    user: *mut c_void,
    surface: u32,
    x: u32,
    y: u32,
    w: u32,
    h: u32,
    rows: *const c_void,
    pitch: u32,
) {
    // SAFETY: the test's own, and the engine's `h` rows of `pitch` bytes.
    let (gpu, rows) = unsafe {
        let rows = std::slice::from_raw_parts(rows.cast::<u8>(), (pitch * h) as usize);
        (&*user.cast::<RefCell<Gpu>>(), rows)
    };
    gpu.borrow_mut().written = Some((surface, [x, y, w, h], rows.to_vec()));
}

fn table(gpu: &RefCell<Gpu>) -> Backend {
    Backend {
        user: std::ptr::from_ref(gpu).cast_mut().cast(),
        readback: Some(readback),
        color_target_write: Some(write),
        ..Backend::EMPTY
    }
}

/// 32 x 8 A8R8G8B8, 256 bytes a row, all drawn.
fn image() -> Image {
    Image {
        handle: 7,
        location: LOCAL,
        offset: 0x2000,
        w: 32,
        h: 8,
        pitch: 256,
        format: BE_RGBA8,
        rsx_format: 8,
        raster: 1,
        rows: 8,
        ww_epoch: EPOCH,
    }
}

fn argb(x: u32, y: u32) -> [u8; 4] {
    let [r, g, b, a] = px(x, y);
    [a, r, g, b]
}

fn whole(gpu: &RefCell<Gpu>, mem: &mut Mem, image: &Image) -> bool {
    store(&table(gpu), mem, image, false, &mut Vec::new())
}

fn rect(gpu: &RefCell<Gpu>, mem: &mut Mem, image: &Image, at: u32, w: u32, h: u32) -> Stored {
    store_rect(&table(gpu), mem, image, at, w, h, false, &mut Vec::new())
}

#[test]
fn a_target_goes_to_its_rows_and_nowhere_else() {
    let (gpu, mut mem, image) = (RefCell::default(), Mem::new(0x1_0000), image());
    assert!(whole(&gpu, &mut mem, &image));
    for y in 0..8 {
        let row = mem.get(LOCAL, 0x2000 + y * 256, 256);
        for (x, p) in (0..32).zip(row.as_chunks::<4>().0) {
            assert_eq!(*p, argb(x, y));
        }
        assert!(row[128..].iter().all(|&b| b == 0xEE), "between the rows");
    }
    assert_eq!((mem.stray, mem.open.len()), (0, 0));
}

#[test]
fn a_swizzled_target_goes_in_morton_order() {
    for (w, h) in [(32, 8), (8, 32), (16, 16), (1, 4), (4, 1)] {
        let (gpu, mut mem) = (RefCell::default(), Mem::new(0x1_0000));
        let image = Image {
            w,
            h,
            raster: SWIZZLED,
            rows: h,
            ..image()
        };
        assert!(whole(&gpu, &mut mem, &image));
        for (x, y) in (0..h).flat_map(|y| (0..w).map(move |x| (x, y))) {
            let at = swizzle_offset(x, y, w.ilog2(), h.ilog2()) * 4;
            assert_eq!(
                mem.get(LOCAL, 0x2000 + at, 4),
                argb(x, y),
                "{w}x{h}: {x},{y}"
            );
        }
        assert_eq!(mem.stray, 0);
    }
}

/// The old engine copied its buffer all the same: rows of whatever target it had read last.
#[test]
fn a_failed_readback_writes_nothing() {
    let gpu = RefCell::new(Gpu {
        fails: true,
        ..Gpu::default()
    });
    let mut mem = Mem::new(0x1_0000);
    let mut buffer = vec![0x55; 0x1000];
    let r = store_rect(
        &table(&gpu),
        &mut mem,
        &image(),
        0x2000,
        32,
        8,
        false,
        &mut buffer,
    );
    assert_eq!(r, Stored::Nothing);
    assert!(!store(&table(&gpu), &mut mem, &image(), false, &mut buffer));
    assert_eq!(gpu.borrow().reads, 2);
    assert!(mem.get(LOCAL, 0, 0x1_0000).iter().all(|&b| b == 0xEE));
}

/// The old engine's own write before a 2D transfer passed for the game's. The target then read
/// as overwritten, and all of it was decoded from memory that had only the transfer's rows.
#[test]
fn a_stored_rectangle_is_the_engines_own_write() {
    let (gpu, mut mem) = (RefCell::default(), Mem::new(0x1_0000));
    assert_eq!(
        rect(&gpu, &mut mem, &image(), 0x2000 + 256 + 8, 3, 2),
        Stored::Part
    );
    assert_eq!((mem.stray, mem.open.len()), (0, 0));
    assert_eq!(
        mem.get(LOCAL, 0x2108, 12),
        [argb(2, 1), argb(3, 1), argb(4, 1)].concat()
    );
    assert_eq!(mem.get(LOCAL, 0x2208, 4), argb(2, 2));
    for around in [0x2107, 0x2114, 0x2308] {
        assert_eq!(mem.get(LOCAL, around, 1), [0xEE], "{around:X}");
    }
    // Asked for more than there is: the target's edges. All of it says so.
    assert_eq!(
        rect(&gpu, &mut mem, &image(), 0x2000 + 256 * 7 + 124, 9, 9),
        Stored::Part
    );
    assert_eq!(mem.get(LOCAL, 0x2000 + 256 * 7 + 128, 1), [0xEE]);
    assert_eq!(rect(&gpu, &mut mem, &image(), 0x2000, 64, 99), Stored::All);
}

/// The old engine wrote the GPU's older pixels over what the game had put there since.
#[test]
fn a_rectangle_the_game_has_written_since_is_left_alone() {
    let (gpu, mut mem) = (RefCell::default(), Mem::new(0x1_0000));
    // 16 rows a page.
    let image = Image {
        h: 64,
        rows: 64,
        ..image()
    };
    mem.game_wrote.push(0x3000..0x3004);
    assert_eq!(
        rect(&gpu, &mut mem, &image, 0x3000, 32, 16),
        Stored::Nothing
    );
    assert_eq!(gpu.borrow().reads, 0);
    assert_eq!(rect(&gpu, &mut mem, &image, 0x4000, 32, 16), Stored::Part);
    assert!(image.rows_written(&mut mem, 0, 64));
    assert!(!image.rows_written(&mut mem, 0, 16));
    assert!(
        !Image {
            raster: SWIZZLED,
            ..image
        }
        .rows_written(&mut mem, 0, 64)
    );
    assert!(
        !Image {
            ww_epoch: 0,
            ..image
        }
        .rows_written(&mut mem, 0, 64)
    );
}

/// The old engine stored rows no copy had filled, and those of a target nothing had drawn into.
#[test]
fn only_rows_the_gpu_wrote_are_stored() {
    let (gpu, mut mem) = (RefCell::default(), Mem::new(0x1_0000));
    let copies = Image {
        rsx_format: 0,
        rows: 3,
        ..image()
    };
    assert_eq!(rect(&gpu, &mut mem, &copies, 0x2000, 32, 8), Stored::Part);
    assert_eq!(mem.get(LOCAL, 0x2200, 4), argb(0, 2));
    assert_eq!(mem.get(LOCAL, 0x2300, 4), [0xEE; 4]);
    let undrawn = Image { rows: 0, ..image() };
    assert_eq!(
        rect(&gpu, &mut mem, &undrawn, 0x2300, 32, 1),
        Stored::Nothing
    );
}

/// A 2D transfer reads the bytes of a swizzled target as they lie. The old engine stored them as
/// rows.
#[test]
fn a_rectangle_of_a_swizzled_target_stores_all_of_it() {
    let (gpu, mut mem) = (RefCell::default(), Mem::new(0x1_0000));
    let image = Image {
        w: 16,
        h: 16,
        rows: 16,
        pitch: 64,
        raster: SWIZZLED,
        ..image()
    };
    assert_eq!(rect(&gpu, &mut mem, &image, 0x2000, 4, 1), Stored::All);
    assert_eq!(mem.get(LOCAL, 0x2008, 4), argb(0, 1));
}

/// Two IO pages next to each other for the RSX are anywhere in the game's memory. The old engine
/// went on past the end of the first and wrote over what lay there.
#[test]
fn main_memory_is_written_an_io_page_at_a_time() {
    let (gpu, mut mem) = (RefCell::default(), Mem::new(4 << 20));
    let image = Image {
        location: LOCATION_MAIN,
        offset: 0x10_0000 - 512,
        ..image()
    };
    assert!(whole(&gpu, &mut mem, &image));
    for y in 0..8 {
        assert_eq!(
            mem.get(LOCATION_MAIN, image.offset + y * 256, 4),
            argb(0, y),
            "{y}"
        );
    }
    assert_eq!(mem.stray, 0);
    // What the host has after the first of the two pages.
    assert_eq!(mem.get(LOCAL, 0x30_0000, 1024), [0xEE; 1024]);
    // Not mapped at its end: nothing is written.
    let last = Image {
        offset: 0x40_0000 - 512,
        ..image
    };
    assert!(!whole(&gpu, &mut mem, &last));
    assert_eq!(mem.get(LOCATION_MAIN, last.offset, 4), [0xEE; 4]);
}

/// The old engine stored a retired target, and one a CPU copy asked for, as if no tile were
/// there; everything that reads the memory for the RSX goes through the tile.
#[test]
fn a_target_in_a_tile_is_stored_through_it() {
    let _table = crate::rsx::tiling::tests::table();
    let (gpu, mut mem) = (RefCell::default(), Mem::new(4 << 20));
    set(0, LOCATION_MAIN, 0x20_0000, 0x4_0000, 1024, 2);
    let image = Image {
        location: LOCATION_MAIN,
        offset: 0x20_0000,
        w: 256,
        h: 128,
        rows: 128,
        pitch: 1024,
        ..image()
    };
    assert!(whole(&gpu, &mut mem, &image));
    let mut row = [0; 1024];
    let mut moved = false;
    for y in 0..128 {
        let at = image.offset + y * 1024;
        assert!(tiling::read(&mut mem, LOCATION_MAIN, at, &mut row));
        for (x, p) in (0..256).zip(row.as_chunks::<4>().0) {
            assert_eq!(*p, argb(x, y));
        }
        moved |= mem.get(LOCATION_MAIN, at, 1024) != row;
    }
    set(0, 0, 0, 0, 0, 0);
    assert!(moved);
    assert_eq!(mem.stray, 0);
}

/// Four bytes a pixel over a target of one or two.
#[test]
fn only_targets_of_known_bytes_are_stored() {
    let span = |f: fn(&mut Image)| {
        let mut i = image();
        f(&mut i);
        i.span()
    };
    assert_eq!(span(|_| ()), 256 * 8);
    assert_eq!(span(|i| i.pitch = 0), 128 * 8);
    assert_eq!(span(|i| i.raster = SWIZZLED), 128 * 8);
    // R5G6B5, B8 and G8B8 are drawn at 32 bits a pixel too. With a wide pitch the old engine
    // stored them for a CPU copy as if they were.
    for f in [1, 2, 3, 9, 10] {
        let (gpu, mut mem) = (RefCell::default(), Mem::new(0x1_0000));
        let image = Image {
            rsx_format: f,
            ..image()
        };
        assert_eq!(image.span(), 0, "{f}");
        assert_eq!(rect(&gpu, &mut mem, &image, 0x2000, 32, 1), Stored::Nothing);
    }
    assert_eq!(span(|i| i.rsx_format = 0), 0);
    assert_eq!(span(|i| i.format = BE_FP16), 0);
    assert_eq!(span(|i| i.pitch = 64), 0);
    assert_eq!(span(|i| (i.raster, i.w) = (SWIZZLED, 24)), 0);
    assert_eq!(span(|i| (i.pitch, i.h) = (0xF_FFC0, 4096)), 0);
}

#[test]
fn the_order_of_bytes() {
    let [r, g, b, a] = px(3, 2);
    for (rsx_format, as_rgba, expect) in [
        (8, false, [a, r, g, b]),
        (16, false, [a, b, g, r]),
        (8, true, [r, g, b, a]),
    ] {
        let (gpu, mut mem) = (RefCell::default(), Mem::new(0x1_0000));
        let (be, image, mut buffer) = (
            table(&gpu),
            Image {
                rsx_format,
                ..image()
            },
            vec![],
        );
        let at = 0x2000 + 2 * 256 + 12;
        store_rect(&be, &mut mem, &image, at, 1, 1, as_rgba, &mut buffer);
        assert_eq!(mem.get(LOCAL, at, 4), expect);
        load_rect(&be, &mut mem, &image, at, 1, 1, as_rgba, &mut buffer);
        assert_eq!(
            gpu.borrow().written,
            Some((7, [3, 2, 1, 1], px(3, 2).to_vec()))
        );
    }
}

/// Upstream 45baa479: an FP16 pixel is two of a transfer's, stored as big-endian halves, and
/// only the bytes the transfer names are written.
#[test]
fn a_transfer_reads_part_of_an_fp16_pixel() {
    let (gpu, mut mem) = (RefCell::default(), Mem::new(0x1_0000));
    let image = Image {
        format: BE_FP16,
        rsx_format: 11,
        ..image()
    };
    assert_eq!(
        rect(&gpu, &mut mem, &image, 0x2000 + 5 * 8 + 4, 1, 1),
        Stored::Part
    );
    let [r, g, b, a] = px(11, 0);
    assert_eq!(mem.get(LOCAL, 0x2000 + 43, 6), [0xEE, g, r, a, b, 0xEE]);
    // Not taken from memory: a transfer's 32-bit pixels are no FP16 ones.
    load_rect(
        &table(&gpu),
        &mut mem,
        &image,
        0x2000,
        4,
        1,
        false,
        &mut vec![],
    );
    assert_eq!(gpu.borrow().written, None);
}

#[test]
fn a_transfers_rows_reach_the_target() {
    let (gpu, mut mem) = (RefCell::default(), Mem::new(0x1_0000));
    let at = 0x2000 + 6 * 256 + 30 * 4;
    for (y, x) in [(6, 30), (6, 31), (7, 30), (7, 31)] {
        mem.put(LOCAL, 0x2000 + y * 256 + x * 4, &argb(x, y));
    }
    load_rect(
        &table(&gpu),
        &mut mem,
        &image(),
        at,
        5,
        5,
        false,
        &mut vec![],
    );
    let expect = [px(30, 6), px(31, 6), px(30, 7), px(31, 7)].concat();
    assert_eq!(gpu.borrow().written, Some((7, [30, 6, 2, 2], expect)));
    // Memory that is not there gives it nothing.
    gpu.borrow_mut().written = None;
    let gone = Image {
        offset: 0x2_0000,
        ..image()
    };
    load_rect(
        &table(&gpu),
        &mut mem,
        &gone,
        0x2_0000,
        4,
        1,
        false,
        &mut vec![],
    );
    assert_eq!(gpu.borrow().written, None);
}

/// A page shared with other data does not count, on either end.
#[test]
fn only_whole_pages_tell() {
    let mut mem = Mem::new(0x1_0000);
    mem.game_wrote = vec![0x1000..0x1800, 0x4800..0x5000];
    assert!(!written(&mut mem, LOCAL, 0x1800, 0x3000, EPOCH));
    assert!(written(&mut mem, LOCAL, 0x1000, 0x3800, EPOCH));
    assert!(written(&mut mem, LOCAL, 0x1800, 0x3800, EPOCH));
    assert!(!written(&mut mem, LOCAL, 0x1100, 0x600, EPOCH));
    assert!(!written(&mut mem, LOCAL, 0x1000, 0, EPOCH));
}

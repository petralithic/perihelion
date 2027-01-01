use std::cell::Cell;

use super::super::current::Programs;
use crate::rsx::dispatch::Rsx;
use crate::rsx::draw::geometry::guest::Host;
use crate::rsx::draw::geometry::streams::Range;

const PAGE: usize = 1 << 20;
const FRAGMENT: u32 = 0x08E4;
/// An instruction that does nothing, with a constant after it, or the last one.
const MOVE: u32 = 0x0100_0000;
const LAST: u32 = 1;
const CONSTANT: u32 = 2;

/// Main memory whose IO pages lie where `pages` says.
pub struct Memory {
    pub bytes: Vec<u8>,
    pub pages: Vec<usize>,
    pub arrangement: u32,
    /// The watch's epoch and the last one with a write.
    pub watch: Option<(u32, u32)>,
    pub looked: Cell<u32>,
    /// Nothing is there from this offset on.
    pub end: usize,
}

impl Memory {
    pub fn new() -> Self {
        Self {
            bytes: vec![0; 3 * PAGE],
            pages: vec![2, 0],
            arrangement: 1,
            watch: None,
            looked: Cell::new(0),
            end: usize::MAX,
        }
    }

    pub fn put(&mut self, offset: usize, words: &[u32]) {
        for (i, w) in words.iter().enumerate() {
            for (j, b) in w.rotate_left(16).to_be_bytes().into_iter().enumerate() {
                let at = offset + i * 4 + j;
                self.bytes[self.pages[at / PAGE] * PAGE + at % PAGE] = b;
            }
        }
    }
}

impl Host for Memory {
    fn ptr(&self, r: Range) -> Option<*const u8> {
        self.looked.set(self.looked.get() + 1);
        let (first, end) = (r.offset as usize, (r.offset + r.len) as usize);
        let page = self.pages.get(first / PAGE)?;
        (r.location == 1 && end <= self.end.min(self.pages.len() * PAGE))
            .then(|| self.bytes[page * PAGE + first % PAGE..].as_ptr())
    }
    fn tiled(&self, _: Range) -> bool {
        false
    }
    fn detile(&self, _: Range, _: &mut [u8]) {}
    fn arrangement(&self) -> u32 {
        self.arrangement
    }
    fn epoch(&self) -> Option<u32> {
        self.watch.map(|(now, _)| now)
    }
    fn written_since(&self, _: *const u8, _: u32, epoch: u32) -> bool {
        self.watch.is_none_or(|(_, at)| at > epoch)
    }
}

pub fn set(rsx: &mut Rsx, method: u32, value: u32) {
    rsx.regs[(method >> 2) as usize] = value;
}

/// A dispatcher with a vertex program of one instruction, reading attribute 0, and the
/// fragment program at `offset` of main memory.
pub fn rsx(offset: u32) -> Box<Rsx> {
    let mut rsx = Box::<Rsx>::new_uninit();
    // SAFETY: `init` fills all of it.
    let mut rsx = unsafe {
        Rsx::init(rsx.as_mut_ptr(), None);
        rsx.assume_init()
    };
    rsx.vp[..4].copy_from_slice(&[0x401F_9C6C, 0x0040_000D, 0x8106_C083, 0x6041_FF81]);
    set(&mut rsx, 0x1EA0, 0);
    set(&mut rsx, FRAGMENT, offset | 2);
    rsx
}

/// Moves a constant to the colour, and ends.
pub const fn paint(red: u32) -> [u32; 8] {
    [
        MOVE | 0x1E00 | LAST,
        0x1C9D_C800 | CONSTANT,
        1,
        1,
        red,
        0,
        0,
        0,
    ]
}

fn serial(p: &mut Programs, rsx: &Rsx, m: &Memory) -> u32 {
    p.read(rsx, m);
    p.fragment().map_or(0, |f| f.serial)
}

#[test]
fn the_same_bytes_are_the_same_program() {
    let (mut p, mut m, rsx) = (Programs::default(), Memory::new(), rsx(0x100));
    m.put(0x100, &paint(1));
    let first = serial(&mut p, &rsx, &m);
    assert_eq!(serial(&mut p, &rsx, &m), first);
    let hash = p.pair().unwrap().1.hash;
    assert_ne!(hash, 0);
    // Another constant: read again, but of the same structure.
    m.put(0x100, &paint(2));
    assert_ne!(serial(&mut p, &rsx, &m), first);
    let f = p.fragment().unwrap();
    assert_eq!((f.hash, f.constants[0][0]), (hash, 2));
}

#[test]
fn what_the_watch_saw_no_write_to_is_not_looked_at() {
    let (mut p, mut m, rsx) = (Programs::default(), Memory::new(), rsx(0x100));
    m.watch = Some((5, 5));
    m.put(0x100, &paint(1));
    let first = serial(&mut p, &rsx, &m);
    let looked = m.looked.get();
    m.put(0x100, &paint(2));
    assert_eq!(serial(&mut p, &rsx, &m), first);
    assert_eq!(m.looked.get(), looked);
    m.watch = Some((6, 6));
    let second = serial(&mut p, &rsx, &m);
    assert_ne!(second, first);
    // A write that left the bytes as they were is no other program, and is asked about once.
    m.watch = Some((8, 7));
    assert_eq!(serial(&mut p, &rsx, &m), second);
    m.put(0x100, &paint(3));
    assert_eq!(serial(&mut p, &rsx, &m), second);
}

/// Its address was never looked up again while the watch saw no write.
#[test]
fn another_megabyte_mapped_there_is_another_program() {
    let (mut p, mut m, rsx) = (Programs::default(), Memory::new(), rsx(0x100));
    m.watch = Some((5, 5));
    m.put(0x100, &paint(1));
    let first = serial(&mut p, &rsx, &m);
    m.pages[0] = 1;
    m.put(0x100, &paint(2));
    m.arrangement += 1;
    assert_ne!(serial(&mut p, &rsx, &m), first);
    assert_eq!(p.fragment().unwrap().constants[0][0], 2);
    m.arrangement += 1;
    let kept = serial(&mut p, &rsx, &m);
    m.pages.clear();
    m.arrangement += 1;
    assert_ne!(kept, 0);
    assert_eq!(serial(&mut p, &rsx, &m), 0);
}

/// The C walked straight on from the first page's memory.
#[test]
fn a_program_across_io_pages_is_read_from_both() {
    let at = PAGE - 48;
    let (mut p, mut m, rsx) = (Programs::default(), Memory::new(), rsx(at as u32));
    m.put(at, &[MOVE, 0, 0, 0, MOVE, 0, 0, 0]);
    m.put(at + 32, &paint(7));
    assert_ne!(serial(&mut p, &rsx, &m), 0);
    let f = p.fragment().unwrap();
    assert_eq!((f.code.len(), f.constants[0][0]), (64, 7));
    let first = f.serial;
    // Its last 16 bytes, in the other page.
    m.put(at + 48, &[8]);
    assert_ne!(serial(&mut p, &rsx, &m), first);
}

/// A capture holds a program and no byte after it.
#[test]
fn nothing_need_follow_a_program() {
    let mut memory = Memory::new();
    let rsx = rsx(0x140);
    memory.put(0x140, &paint(1));
    memory.end = 0x140 + 32;
    let mut programs = Programs::default();
    programs.read(&rsx, &memory);
    assert_eq!(programs.fragment().unwrap().code.len(), 32);
    // Its constant is cut off.
    memory.end -= 1;
    let mut programs = Programs::default();
    programs.read(&rsx, &memory);
    assert!(programs.fragment().is_none());
}

#[test]
fn a_program_ends_with_its_constant_or_not_at_all() {
    // The constant lies in the next chunk.
    let (mut p, mut m, regs) = (Programs::default(), Memory::new(), rsx(0x1F0));
    m.put(0x1F0, &paint(9));
    serial(&mut p, &regs, &m);
    assert_eq!(p.fragment().unwrap().code.len(), 32);
    // Past the end of memory.
    let end = (2 * PAGE - 16) as u32;
    m.put(end as usize, &paint(9)[..4]);
    let regs = rsx(end);
    assert_eq!(serial(&mut p, &regs, &m), 0);
    assert!(p.pair().is_none());
    assert_eq!((p.layout().mask, p.sampled()), (0xFFFF, 0xFFFF));
    // Memory without an end anywhere.
    assert_eq!(serial(&mut p, &rsx(0x8000), &m), 0);
}

#[test]
fn programs_a_frame_switches_among_are_kept() {
    let (mut p, mut m, mut rsx) = (Programs::default(), Memory::new(), rsx(0x100));
    let at = |i: u32| 0x100 + i * 0x40;
    for i in 0..8 {
        m.put(at(i) as usize, &paint(i));
    }
    let mut round = || -> Vec<u32> {
        let one = |i| {
            // Bit 31 is not part of the address.
            set(&mut rsx, FRAGMENT, at(i) | 2 | 1 << 31);
            serial(&mut p, &rsx, &m)
        };
        (0..8).map(one).collect()
    };
    let first = round();
    assert!(first.iter().all(|&s| s != 0));
    assert_eq!(round(), first);
}

/// A draw that reuses the state of the last one reads the constants found then, by pointer.
#[test]
fn constants_stay_where_they_are_while_the_serial_does() {
    let (mut p, mut m, mut rsx) = (Programs::default(), Memory::new(), rsx(0x100));
    m.put(0x100, &paint(1));
    m.put(0x140, &paint(2));
    let first = serial(&mut p, &rsx, &m);
    let constants = p.fragment().unwrap().constants.as_ptr();
    // The one between is read and never drawn.
    set(&mut rsx, FRAGMENT, 0x140 | 2);
    assert_ne!(serial(&mut p, &rsx, &m), first);
    set(&mut rsx, FRAGMENT, 0x100 | 2);
    assert_eq!(serial(&mut p, &rsx, &m), first);
    let now = &p.fragment().unwrap().constants;
    assert_eq!((now.as_ptr(), now[0][0]), (constants, 1));
}

#[test]
fn a_vertex_program_is_of_its_upload() {
    let (mut p, mut m, mut rsx) = (Programs::default(), Memory::new(), rsx(0x100));
    m.put(0x100, &paint(1));
    p.read(&rsx, &m);
    let hash = p.pair().unwrap().0.hash;
    assert_eq!(p.layout().mask, 1);
    rsx.vp[0] ^= 1 << 8;
    p.read(&rsx, &m);
    assert_eq!(p.pair().unwrap().0.hash, hash);
    rsx.vp_gen += 1;
    p.read(&rsx, &m);
    assert_ne!(p.pair().unwrap().0.hash, hash);
    // The last of the 544 slots.
    rsx.vp.copy_within(..4, 543 * 4);
    set(&mut rsx, 0x1EA0, 543);
    p.read(&rsx, &m);
    assert_eq!(p.pair().unwrap().0.code(&rsx).len(), 16);
    set(&mut rsx, 0x1EA0, 544);
    p.read(&rsx, &m);
    assert!(p.pair().is_none());
}

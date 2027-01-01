use super::budget::{Use, tight};
use super::parked::{Like, Parked};
use super::pool::{BLOCK, Driver, Piece, Pool};
use super::{Flags, Image, Types};
use ash::vk::{self, Handle};
use std::cell::{Cell, RefCell};

const MB: u64 = 1 << 20;
const S: u64 = 1_000_000;

/// Blocks numbered as they are made; `room` more can be.
struct Card {
    made: Cell<u64>,
    room: Cell<u32>,
    freed: RefCell<Vec<u64>>,
}

impl Card {
    fn new(room: u32) -> Self {
        Self {
            made: Cell::new(0),
            room: Cell::new(room),
            freed: RefCell::default(),
        }
    }
}

impl Driver for Card {
    fn make(&self, _: u32) -> Option<vk::DeviceMemory> {
        self.room.set(self.room.get().checked_sub(1)?);
        self.made.set(self.made.get() + 1);
        Some(vk::DeviceMemory::from_raw(self.made.get()))
    }

    fn free(&self, block: vk::DeviceMemory) {
        self.freed.borrow_mut().push(block.as_raw());
    }
}

/// `n` whole blocks' worth of images.
fn fill(p: &Pool, card: &Card, n: usize, now: u64) -> Vec<Piece> {
    let mut all = Vec::new();
    all.resize_with(n, || p.alloc(card, (0, BLOCK, 1), now).unwrap());
    all
}

#[test]
fn small_images_share_a_block() {
    let (card, p) = (Card::new(1), Pool::new(4 * MB, 2));
    assert!(p.takes(4 * MB) && !p.takes(4 * MB + 1) && !Pool::new(0, 2).takes(1));
    let a = p.alloc(&card, (3, 5000, 1), 0).unwrap();
    let b = p.alloc(&card, (3, 5000, 65_536), 0).unwrap();
    assert_eq!(
        (a.offset, b.offset, a.memory == b.memory),
        (0, 65_536, true)
    );
    assert_eq!(b.number, 65_536 / 4096 + 1);
    let s = p.stats();
    assert_eq!((s.live, s.blocks, s.pieces), (4 * 4096, 1, 2));
    // Another memory type needs a block of its own, and the card has no room for one.
    assert_eq!(p.alloc(&card, (4, 5000, 1), 0), None);
    p.free(&card, a.number, 0);
    p.free(&card, a.number, 0);
    assert_eq!((p.stats().live, p.stats().pieces), (2 * 4096, 1));
    p.close(&card);
    assert_eq!(*card.freed.borrow(), [1]);
    assert_eq!(p.stats().blocks, 0);
}

#[test]
fn a_few_empty_blocks_stay() {
    let (card, p) = (Card::new(99), Pool::new(4 * MB, 2));
    let all = fill(&p, &card, 4, 0);
    all.iter().for_each(|a| p.free(&card, a.number, S));
    assert_eq!((p.stats().blocks, card.freed.borrow().len()), (2, 2));
    // What comes next takes one that is there.
    fill(&p, &card, 2, 2 * S);
    assert_eq!(card.made.get(), 4);
}

#[test]
fn more_stay_while_it_grows() {
    let (card, p) = (Card::new(99), Pool::new(4 * MB, 16));
    let all = fill(&p, &card, 6, 0);
    let last = fill(&p, &card, 1, 0);
    all.iter().for_each(|a| p.free(&card, a.number, S));
    assert_eq!(p.stats().blocks, 7);
    // A minute later they go back, one every two seconds, down to two.
    for s in 60..80 {
        let a = p.alloc(&card, (0, 4096, 1), s * S).unwrap();
        p.free(&card, a.number, s * S);
    }
    assert_eq!((p.stats().blocks, card.freed.borrow().len()), (3, 4));
    p.free(&card, last[0].number, 81 * S);
    assert_eq!(p.stats().blocks, 2);
}

#[test]
fn full_table_gives_the_block_back() {
    let (card, p) = (Card::new(999), Pool::new(4 * MB, 2));
    fill(&p, &card, 255, 0);
    assert_eq!(p.alloc(&card, (0, 1, 1), 0), None);
    assert_eq!(*card.freed.borrow(), [256]);
}

fn image(n: u64) -> Image {
    Image {
        image: vk::Image::from_raw(n),
        ..Image::default()
    }
}

fn like(w: u32) -> Like {
    Like {
        kind: 1,
        format: 130,
        size: [w, 64],
    }
}

#[test]
fn a_target_comes_back_for_one_like_it() {
    let mut p = Parked::new(10 * MB);
    assert_eq!(
        p.park(Image::default(), like(64), MB, 0),
        Err(Image::default())
    );
    assert_eq!(p.park(image(9), like(64), 11 * MB, 0), Err(image(9)));
    for n in 1..=3 {
        assert_eq!(p.park(image(n), like(64), MB, 0), Ok(vec![]));
    }
    assert_eq!(p.take(like(32)), None);
    assert_eq!(p.take(like(64)), Some(image(3)));
    assert_eq!((p.held(), p.taken, p.released), ((2, 2 * MB), 1, 3));
    // Too many bytes: the oldest go.
    assert_eq!(p.park(image(4), like(8), 9 * MB, 0), Ok(vec![image(1)]));
    assert_eq!(p.empty(), [image(2), image(4)]);
    assert_eq!(p.held(), (0, 0));
}

#[test]
fn a_target_nothing_wants_goes() {
    let mut p = Parked::new(10 * MB);
    p.park(image(1), like(64), MB, 0).unwrap();
    for _ in 0..16 {
        assert_eq!(p.age(S), []);
    }
    p.park(image(2), like(64), MB, S).unwrap();
    assert_eq!(p.age(S), [image(1)]);
    // Slow frames: by the clock.
    assert_eq!(p.age(4 * S), [image(2)]);
    assert_eq!(p.held(), (0, 0));
}

/// The flags and heap of each type.
fn types(all: &[(Flags, u32)], heaps: &[u64]) -> Types {
    let mut p = vk::PhysicalDeviceMemoryProperties {
        memory_type_count: all.len() as u32,
        memory_heap_count: heaps.len() as u32,
        ..Default::default()
    };
    for (t, &(property_flags, heap_index)) in p.memory_types.iter_mut().zip(all) {
        *t = vk::MemoryType {
            property_flags,
            heap_index,
        };
    }
    for (h, &size) in p.memory_heaps.iter_mut().zip(heaps) {
        h.size = size;
    }
    Types(p)
}

#[test]
fn memory_types() {
    let (local, visible) = (Flags::DEVICE_LOCAL, Flags::HOST_VISIBLE);
    let coherent = visible | Flags::HOST_COHERENT;
    let cached = Flags::HOST_CACHED;
    let t = types(
        &[
            (local, 0),
            (coherent, 1),
            (coherent | cached, 1),
            (local | coherent, 2),
            (coherent | Flags::DEVICE_COHERENT_AMD, 3),
        ],
        &[8192 * MB, 4096 * MB, 256 * MB, 4096 * MB],
    );
    assert_eq!(
        [t.local(0b11111), t.local(0b00110), t.local(0)],
        [Some(0), Some(1), None]
    );
    let (read, write) = (
        vk::BufferUsageFlags::TRANSFER_DST,
        vk::BufferUsageFlags::TRANSFER_SRC,
    );
    assert_eq!(t.mapped(0b11111, read), Some((2, coherent)));
    assert_eq!(t.mapped(0b11111, read | write), Some((1, coherent)));
    assert_eq!(t.mapped(0b00001, write), None);
    // Type 2 shares the first one's heap, and 4 is AMD's uncached kind.
    assert_eq!(t.in_other_heaps(1, 0b11111, coherent, MB), [1, 3]);
    assert_eq!(t.in_other_heaps(3, 0b11111, coherent, 300 * MB), [1]);

    let slow = types(&[(visible, 0), (visible | cached, 0)], &[MB]);
    assert_eq!(slow.mapped(0b11, read), Some((1, visible)));
    assert_eq!(slow.mapped(0b11, write), Some((0, visible)));
}

#[test]
fn holds_back_before_the_card_is_full() {
    let at = |used, was| tight(Use { used, budget: 1000 }, was);
    assert_eq!([at(880, false), at(881, false)], [false, true]);
    assert_eq!(
        [at(780, true), at(779, true), at(800, false)],
        [true, false, false]
    );
}

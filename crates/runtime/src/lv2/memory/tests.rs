use super::*;
use std::cell::{Cell, RefCell};

/// A pretend guest space: which ranges were committed and zeroed, and what the executable owns.
struct Fake {
    image: Vec<Range<u64>>,
    injected: u32,
    base: u32,
    refuse: Cell<bool>,
    zeroed: RefCell<Vec<(u32, u32)>>,
}

impl Fake {
    const fn new() -> Self {
        Self {
            image: Vec::new(),
            injected: 0x2000_0000,
            base: 0x4000_0000,
            refuse: Cell::new(false),
            zeroed: RefCell::new(Vec::new()),
        }
    }
}

impl Space for Fake {
    fn past_image(&self, addr: u64, end: u64) -> u64 {
        self.image
            .iter()
            .filter(|s| addr < s.end && s.start < end)
            .map(|s| s.end)
            .fold(addr, u64::max)
    }
    fn injected(&self) -> u32 {
        self.injected
    }
    fn mapper_base(&self) -> u32 {
        self.base
    }
    fn commit(&self, _: u32, _: u32) -> bool {
        !self.refuse.get()
    }
    fn zero(&self, addr: u32, size: u32) {
        self.zeroed.borrow_mut().push((addr, size));
    }
}

const M: u64 = 1 << 20;

fn user(m: &mut Memory, s: &Fake, size: u64, flags: u32) -> Result<u32, i32> {
    m.allocate(s, size, flags, DEFAULT_CONTAINER)
}

#[test]
fn user_memory_and_reservations_are_apart_and_freed_blocks_come_back_zeroed() {
    let (s, mut m) = (Fake::new(), Memory::new());
    let a = user(&mut m, &s, 0x1_0000, 0x200).unwrap();
    let b = user(&mut m, &s, M, FLAG_1M).unwrap();
    assert_eq!((a, b), (0x1000_0000, 0x1010_0000));
    assert_eq!(m.reserve(&s, M, M), Ok(0x4000_0000));
    assert_eq!((m.page_size(a), m.page_size(b + 5)), (PAGE_64K, MB));
    assert_eq!(m.page_size(a + 0x1_0000), PAGE_64K);
    assert_eq!(m.free(a + 1), Err(EINVAL));
    assert_eq!(m.free(a), Ok(()));
    assert_eq!(m.free(a), Err(EINVAL));
    assert_eq!(user(&mut m, &s, 1, 0x200), Ok(a));
    assert_eq!(
        *s.zeroed.borrow(),
        [(a, 0x1_0000), (b, MB), (a, 0x1_0000)],
        "every block a title gets is zeroed"
    );
}

#[test]
fn sizes_that_cannot_be_are_refused() {
    let (s, mut m) = (Fake::new(), Memory::new());
    for size in [0, u64::MAX, 1 << 32, 0xFFFF_FFFF] {
        assert_eq!(user(&mut m, &s, size, FLAG_1M), Err(EINVAL), "{size:#X}");
    }
    for (size, align) in [(0, M), (u64::MAX, M), (M, 3), (M, 1 << 32)] {
        assert_eq!(m.reserve(&s, size, align), Err(EINVAL));
    }
    assert_eq!(user(&mut m, &s, 214 * M, FLAG_1M), Err(ENOMEM));
    s.refuse.set(true);
    assert_eq!(user(&mut m, &s, M, FLAG_1M), Err(ENOMEM));
    assert_eq!(m.reserve(&s, M, M), Err(ENOMEM));
    s.refuse.set(false);
    // Nothing that failed left a trace.
    assert_eq!(user(&mut m, &s, M, FLAG_1M), Ok(0x1000_0000));
    assert_eq!(m.reserve(&s, M, M), Ok(0x4000_0000));
}

#[test]
fn everything_a_title_gets_keeps_clear_of_the_runtimes_windows() {
    let (mut s, mut m) = (Fake::new(), Memory::new());
    // All 213 MB in one piece: past the TLS blocks at 0x10F00000.
    assert_eq!(
        user(&mut m, &s, u64::from(USER_TOTAL), 0x200),
        Ok(0x1100_0000)
    );
    assert_eq!(user(&mut m, &s, 1, 0x200), Err(ENOMEM));
    // The injected window, where a port puts it.
    s.injected = 0x1000_0000;
    m = Memory::new();
    assert_eq!(user(&mut m, &s, 1, 0x200), Ok(0x1100_0000));
    // 0x50000000 to 0x59000000 and 0x60000000 to 0x70000000 are the runtime's.
    assert_eq!(m.reserve(&s, 0x5000_0000, 0x1000_0000), Ok(0x7000_0000));
    assert_eq!(m.reserve(&s, 0x1000_0000, 0x1000_0000), Err(ENOMEM));
    m = Memory::new();
    assert_eq!(m.reserve(&s, 0x1000_0000, M), Ok(0x4000_0000));
    assert_eq!(m.reserve(&s, M, M), Ok(0x5900_0000));
    // A port that starts reservations lower.
    s.base = 0x2000_0000;
    m = Memory::new();
    assert_eq!(m.reserve(&s, 0x1000_0000, 0), Ok(0x2000_0000));
}

#[test]
fn everything_a_title_gets_keeps_clear_of_the_executable() {
    let (mut s, mut m) = (Fake::new(), Memory::new());
    s.image = vec![
        0x1000_0000..0x1007_1000,
        0x1008_0000..0x1078_0000,
        0x4000_0000..0x4018_0001,
        0x4020_0000..0x4021_0000,
    ];
    assert_eq!(user(&mut m, &s, 0xA40_0000, FLAG_1M), Ok(0x1100_0000));
    assert_eq!(user(&mut m, &s, 7 * M, FLAG_1M), Ok(0x1080_0000));
    // Aligning after the first segment lands in the second one.
    assert_eq!(m.reserve(&s, 2 * M, M), Ok(0x4030_0000));
}

#[test]
fn blocks_are_mapped_inside_reservations_only() {
    let (s, mut m) = (Fake::new(), Memory::new());
    assert_eq!(m.map(&s, 0, MB), Err(EINVAL));
    let a = m.reserve(&s, M, M).unwrap();
    assert_eq!(m.map(&s, 0x1000_0000, MB), Err(EINVAL));
    assert_eq!(m.map(&s, a, MB), Ok(a));
    assert_eq!(m.map(&s, a, MB), Err(ENOMEM));
    let b = m.reserve(&s, 4 * M, M).unwrap();
    assert_eq!(m.map(&s, b + 2 * MB, MB + 1), Ok(b + 2 * MB));
    assert_eq!(m.map(&s, b, MB), Err(ENOMEM));
}

/// "Anywhere" looked in the first reservation only, so once that was full nothing fitted.
#[test]
fn a_full_reservation_does_not_hide_the_next() {
    let (s, mut m) = (Fake::new(), Memory::new());
    let a = m.reserve(&s, M, M).unwrap();
    let b = m.reserve(&s, M, M).unwrap();
    assert_eq!(m.map(&s, 0, MB), Ok(a));
    assert_eq!(m.map(&s, 0, MB), Ok(b));
    assert_eq!(m.map(&s, 0, MB), Err(ENOMEM));
}

#[test]
fn a_container_charges_the_process_too() {
    let (s, mut m) = (Fake::new(), Memory::new());
    let id = m.create_container(3 * MB).unwrap();
    let a = m.allocate(&s, 2 * M, FLAG_1M, id).unwrap();
    assert_eq!(m.allocate(&s, 2 * M, FLAG_1M, id), Err(ENOMEM));
    assert_eq!(m.container_size(id), Ok((3 * MB, MB)));
    let all = m.container_size(DEFAULT_CONTAINER);
    assert_eq!(all, Ok((USER_TOTAL, USER_TOTAL - 2 * MB)));
    m.free(a).unwrap();
    assert_eq!(m.container_size(id), Ok((3 * MB, 3 * MB)));
    for bad in [0, id + 1, 17, DEFAULT_CONTAINER - 1] {
        assert_eq!(m.allocate(&s, M, FLAG_1M, bad), Err(ESRCH));
        assert_eq!(m.container_size(bad), Err(ESRCH));
        assert_eq!(m.destroy_container(bad), Err(ESRCH));
    }
    for _ in 1..CONTAINERS {
        m.create_container(MB).unwrap();
    }
    assert_eq!(m.create_container(MB), Err(EAGAIN));
}

/// Destroying a container with live memory succeeded. The next container took its id, and
/// freeing the old memory then took its size off the new one, whose use went below zero.
#[test]
fn a_container_in_use_cannot_be_destroyed() {
    let (s, mut m) = (Fake::new(), Memory::new());
    let id = m.create_container(4 * MB).unwrap();
    let a = m.allocate(&s, 2 * M, FLAG_1M, id).unwrap();
    assert_eq!(m.destroy_container(id), Err(EBUSY));
    m.free(a).unwrap();
    assert_eq!(m.destroy_container(id), Ok(()));
    assert_eq!(m.create_container(MB), Ok(id));
    assert_eq!(m.container_size(id), Ok((MB, MB)));
}

/// The table held 1,024 blocks, 64 MB of 64 KB ones.
#[test]
fn small_blocks_can_fill_all_of_user_memory() {
    let (s, mut m) = (Fake::new(), Memory::new());
    let n = USER_TOTAL / PAGE_64K;
    for _ in 0..n {
        user(&mut m, &s, 1, 0x200).unwrap();
    }
    assert_eq!(user(&mut m, &s, 1, 0x200), Err(ENOMEM));
    assert_eq!(m.container_size(DEFAULT_CONTAINER), Ok((USER_TOTAL, 0)));
}

use super::*;
use std::cell::{Cell, RefCell};

/// A pretend guest space: which ranges were committed and zeroed, and what the executable owns.
struct Fake {
    image: Vec<Range<u64>>,
    injected: u32,
    base: u32,
    refuse: Cell<bool>,
    zeroed: RefCell<Vec<(u32, u32)>>,
    /// What each megabyte holds, by its address; zeros if missing.
    held: RefCell<BTreeMap<u32, u8>>,
}

impl Fake {
    const fn new() -> Self {
        Self {
            image: Vec::new(),
            injected: 0x2000_0000,
            base: 0x4000_0000,
            refuse: Cell::new(false),
            zeroed: RefCell::new(Vec::new()),
            held: RefCell::new(BTreeMap::new()),
        }
    }
    fn holds(&self, at: u32) -> u8 {
        self.held.borrow().get(&at).copied().unwrap_or(0)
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
        self.held
            .borrow_mut()
            .retain(|at, _| !(addr..addr + size).contains(at));
    }
    fn read(&self, addr: u32, size: u32) -> Vec<u8> {
        let each = (addr..addr + size).step_by(MB as usize);
        each.map(|at| self.holds(at)).collect()
    }
    fn write(&self, addr: u32, bytes: &[u8]) {
        let each = (addr..).step_by(MB as usize).zip(bytes);
        self.held.borrow_mut().extend(each.map(|(at, v)| (at, *v)));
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
    // Nothing fits above, so what was stepped over is looked at.
    assert_eq!(m.reserve(&s, 0x1000_0000, 0x1000_0000), Ok(0x4000_0000));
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

/// A new memory block of `mb` megabytes.
fn block(m: &mut Memory, mb: u64) -> u32 {
    m.create_shared(mb * M, FLAG_1M, DEFAULT_CONTAINER).unwrap()
}

#[test]
fn blocks_are_mapped_inside_reservations_only() {
    let (s, mut m) = (Fake::new(), Memory::new());
    let ids = [1, 1, 1, 2, 1].map(|mb| block(&mut m, mb));
    assert_eq!(m.search_and_map(&s, 0, ids[0]), Err(EINVAL));
    let a = m.reserve(&s, M, M).unwrap();
    assert_eq!(m.search_and_map(&s, 0x1000_0000, ids[0]), Err(EINVAL));
    assert_eq!(m.search_and_map(&s, a, ids[0]), Ok(a));
    assert_eq!(m.search_and_map(&s, a, ids[1]), Err(ENOMEM));
    let b = m.reserve(&s, 4 * M, M).unwrap();
    assert_eq!(m.search_and_map(&s, b + MB, ids[3]), Ok(b + MB));
    // Around what is mapped, not only after it.
    assert_eq!(m.search_and_map(&s, b, ids[1]), Ok(b));
    assert_eq!(m.search_and_map(&s, b, ids[2]), Ok(b + 3 * MB));
    assert_eq!(m.search_and_map(&s, b, ids[4]), Err(ENOMEM));

    // At an address.
    let c = m.reserve(&s, 2 * M, M).unwrap();
    assert_eq!(m.map(&s, ids[4], c + PAGE_64K), Err(EALIGN));
    assert_eq!(m.map(&s, ids[4], c + 2 * MB), Err(EINVAL));
    assert_eq!(m.map(&s, ids[4], b), Err(EBUSY));
    assert_eq!(m.map(&s, ids[4], c), Ok(()));
    assert_eq!(m.map(&s, ids[4], c + MB), Err(EBUSY), "one place at a time");
    assert_eq!(m.map(&s, 5, c + MB), Err(ESRCH));
}

/// "Anywhere" looked in the first reservation only, so once that was full nothing fitted.
#[test]
fn a_full_reservation_does_not_hide_the_next() {
    let (s, mut m) = (Fake::new(), Memory::new());
    let a = m.reserve(&s, M, M).unwrap();
    let b = m.reserve(&s, M, M).unwrap();
    let ids = [1; 3].map(|mb| block(&mut m, mb));
    assert_eq!(m.search_and_map(&s, 0, ids[0]), Ok(a));
    assert_eq!(m.search_and_map(&s, 0, ids[1]), Ok(b));
    assert_eq!(m.search_and_map(&s, 0, ids[2]), Err(ENOMEM));
}

#[test]
fn a_block_takes_its_contents_along() {
    let (s, mut m) = (Fake::new(), Memory::new());
    let a = m.reserve(&s, 4 * M, M).unwrap();
    let (x, y) = (block(&mut m, 2), block(&mut m, 1));
    m.map(&s, x, a).unwrap();
    s.write(a, &[1, 2]);
    assert_eq!((m.unmap(a + MB), m.unmap(a)), (Err(EINVAL), Ok(x)));
    assert_eq!(m.unmap(a), Err(EINVAL));
    // Back where it was, one further on, then after another block took part of its place.
    m.map(&s, x, a).unwrap();
    assert_eq!((s.holds(a), s.holds(a + MB)), (1, 2));
    m.unmap(a).unwrap();
    m.map(&s, x, a + MB).unwrap();
    assert_eq!((s.holds(a + MB), s.holds(a + 2 * MB)), (1, 2));
    m.unmap(a + MB).unwrap();
    m.map(&s, y, a + 2 * MB).unwrap();
    assert_eq!(s.holds(a + 2 * MB), 0, "a new block is zeros");
    m.map(&s, x, a).unwrap();
    assert_eq!((s.holds(a), s.holds(a + MB)), (1, 2));
}

#[test]
fn blocks_and_reservations_are_given_back() {
    let (s, mut m) = (Fake::new(), Memory::new());
    let all = 0x1000_0000;
    let a = m.reserve(&s, all, M).unwrap();
    let id = m.create_container(2 * MB).unwrap();
    let x = m.create_shared(2 * M, FLAG_1M, id).unwrap();
    assert_eq!(m.create_shared(M, FLAG_1M, id), Err(ENOMEM));
    m.map(&s, x, a).unwrap();
    assert_eq!(
        (m.destroy_shared(x), m.unreserve(a)),
        (Err(EBUSY), Err(EBUSY))
    );
    m.unmap(a).unwrap();
    assert_eq!(m.destroy_container(id), Err(EBUSY));
    assert_eq!(
        (m.destroy_shared(x), m.destroy_shared(x)),
        (Ok(()), Err(ESRCH))
    );
    assert_eq!((m.destroy_container(id), m.used), (Ok(()), 0));
    assert_eq!((m.unreserve(a + MB), m.unreserve(a)), (Err(EINVAL), Ok(())));
    // Upwards first, and only then what was given back.
    assert_eq!(m.reserve(&s, all, M), Ok(0x7000_0000));
    assert_eq!(m.reserve(&s, 0x4000_0000, M), Ok(0x8000_0000));
    assert_eq!(m.reserve(&s, all, M), Ok(a));
}

/// The C kept the sizes of the first 256 blocks only; later ones read as empty.
#[test]
fn memory_blocks_are_whole_pages_and_there_can_be_many() {
    let mut m = Memory::new();
    let mut new = |size, flags| m.create_shared(size, flags, DEFAULT_CONTAINER);
    for (size, flags, want) in [
        (0, 0, EALIGN),
        (0x1_0000, 0, EALIGN),
        (0x1_0001, FLAG_64K, EALIGN),
        (M, 0x600, EINVAL),
        (1 << 32, 0, ENOMEM),
    ] {
        assert_eq!(new(size, flags), Err(want), "{size:#X} {flags:#X}");
    }
    let mut last = 0;
    for _ in 0..300 {
        let id = new(0x1_0000, FLAG_64K).unwrap();
        assert!(id > last);
        last = id;
    }
    assert_eq!(m.shared[&last].size, 0x1_0000);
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

#[test]
fn virtual_memory_has_its_own_window_and_counts_what_backs_it() {
    let (s, mut m) = (Fake::new(), Memory::new());
    let map = |m: &mut Memory, mb: u64| m.vm_map(&s, mb * M, M, DEFAULT_CONTAINER);
    let (a, b) = (map(&mut m, 32).unwrap(), map(&mut m, 64).unwrap());
    assert_eq!((a, b), (0x6000_0000, 0x6200_0000));
    assert_eq!(map(&mut m, 33), Err(EINVAL));
    assert_eq!(map(&mut m, 256), Err(ENOMEM));
    assert!(m.vm_holds(b, 64 << 20) && !m.vm_holds(b, (64 << 20) + 1));
    assert!(!m.vm_holds(0x5FFF_FFFF, 1));

    assert_eq!(m.vm_back(a, M, false), Ok(()));
    assert_eq!(m.used, 3 * MB);
    assert_eq!(m.vm_back(a, 3 * M, true), Err(EINVAL));
    assert_eq!(m.vm_back(a, 300 * M, false), Err(ENOMEM));
    assert_eq!(m.vm_unmap(a), Ok(()));
    assert_eq!((m.vm_unmap(a), m.used), (Err(EINVAL), MB));
    // The first gap that is large enough.
    assert_eq!(map(&mut m, 64), Ok(0x6600_0000));
    assert_eq!(map(&mut m, 32), Ok(a));

    let id = m.create_container(M as u32).unwrap();
    assert_eq!(m.vm_map(&s, 32 * M, 2 * M, id), Err(ENOMEM));
    let c = m.vm_map(&s, 32 * M, M, id).unwrap();
    assert_eq!(m.destroy_container(id), Err(EBUSY));
    assert_eq!(m.vm_unmap(c), Ok(()));
    assert_eq!(m.destroy_container(id), Ok(()));
}

#[test]
fn the_fixed_reservation_is_there_once_and_moves_no_other() {
    let (s, mut m) = (Fake::new(), Memory::new());
    let a = m.reserve(&s, 16 * M, M).unwrap();
    assert_eq!(m.reserve_fixed(&s), Ok(()));
    assert_eq!(m.reserve_fixed(&s), Err(EEXIST));
    assert_eq!(m.reserve(&s, M, M), Ok(a + 16 * MB));
    let id = block(&mut m, 1);
    assert_eq!(m.map(&s, id, FIXED.end - MB), Ok(()));
    assert_eq!(m.unreserve(FIXED.start), Err(EBUSY));
    m.unmap(FIXED.end - MB).unwrap();
    assert_eq!(m.unreserve(FIXED.start), Ok(()));
    // Another reservation in it.
    while m.reserve(&s, 256 * M, M).is_ok() {}
    assert_eq!(m.reserve_fixed(&s), Err(EEXIST));
}

#[test]
fn faults_are_told_of_once_a_reservation() {
    let (s, mut m) = (Fake::new(), Memory::new());
    assert_eq!(m.tell_of_faults(0x4000_0000), Err(EINVAL));
    let a = m.reserve(&s, 16 * M, M).unwrap();
    assert_eq!(m.tell_of_faults(a + MB), Err(EINVAL));
    assert_eq!(m.tell_of_faults(a), Ok(()));
    assert_eq!(m.tell_of_faults(a), Err(EBUSY));
    m.unreserve(a).unwrap();
    assert_eq!(m.tell_of_faults(a), Err(EINVAL));
}

#[test]
fn access_rights_are_of_a_mapped_block() {
    let (s, mut m) = (Fake::new(), Memory::new());
    let a = m.reserve(&s, 4 * M, M).unwrap();
    assert_eq!(m.change_access(a, ACCESS[0]), Err(EINVAL));
    let id = block(&mut m, 2);
    m.map(&s, id, a).unwrap();
    assert_eq!(ACCESS.map(|f| m.change_access(a, f)), [Ok(()); 2]);
    assert_eq!(m.change_access(a, 0), Err(EINVAL));
    assert_eq!(m.change_access(a + MB, ACCESS[0]), Err(EINVAL));
}

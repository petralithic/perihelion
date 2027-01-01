//! The engine against an in-memory host. The repeat, resumed-list and SDCRZ cases are ports of
//! ps3recomp's `test_spu_dma_repeat.c`, `test_mfc_resume_elements.c` and `test_spu_sdcrz.c`.

use std::cell::{Cell, RefCell};
use std::collections::BTreeSet;

use super::ctx::test_ctx::Owned;
use super::*;

const GUEST: usize = 1 << 20;

/// A 1 MiB guest, a reservation set, and a log of what the engine asked of its host.
pub(super) struct Fake {
    _buf: Vec<u8>,
    base: *mut u8,
    null_guest: Cell<bool>,
    reserved: RefCell<BTreeSet<u32>>,
    notified: RefCell<Vec<u32>>,
    locked: Cell<bool>,
    /// Lines notified while the lock was held.
    notified_locked: Cell<u32>,
    soft: RefCell<Vec<(u32, u32)>>,
    clock: Cell<u64>,
    backoffs: RefCell<Vec<Backoff>>,
    /// The sleeps until a line is written: its address, the limit in ms, and whether the data had
    /// moved already.
    sleeps: RefCell<Vec<(u32, u128, bool)>>,
    gets: Cell<u32>,
    puts: Cell<u32>,
    /// A title PUT hook: `Some(drop)`.
    skip: Cell<Option<bool>>,
    stalls: Cell<u32>,
    /// A line to reserve as soon as the engine copies a PUT with no lock held (a peer
    /// reserving mid-copy).
    reserve_during_copy: Cell<Option<u32>>,
}

impl Fake {
    pub(super) fn new() -> Self {
        let mut buf = vec![0u8; GUEST];
        let base = buf.as_mut_ptr();
        Self {
            _buf: buf,
            base,
            null_guest: Cell::new(false),
            reserved: RefCell::default(),
            notified: RefCell::default(),
            locked: Cell::new(false),
            notified_locked: Cell::new(0),
            soft: RefCell::default(),
            clock: Cell::new(1_000),
            backoffs: RefCell::default(),
            sleeps: RefCell::default(),
            gets: Cell::new(0),
            puts: Cell::new(0),
            skip: Cell::new(None),
            stalls: Cell::new(0),
            reserve_during_copy: Cell::new(None),
        }
    }

    pub(super) fn mem(&self, ea: u32, n: usize) -> &[u8] {
        // SAFETY: inside the buffer; nothing writes it during the borrow.
        unsafe { std::slice::from_raw_parts(self.base.add(ea as usize), n) }
    }

    fn fill(&self, ea: u32, n: usize, v: u8) {
        // SAFETY: inside the buffer.
        unsafe { self.base.add(ea as usize).write_bytes(v, n) };
    }

    pub(super) fn write(&self, ea: u32, b: &[u8]) {
        // SAFETY: inside the buffer.
        unsafe { std::ptr::copy_nonoverlapping(b.as_ptr(), self.base.add(ea as usize), b.len()) };
    }
}

/// For [`super::direct`]'s tests.
impl Fake {
    pub(super) fn gets(&self) -> u32 {
        self.gets.get()
    }
    pub(super) fn puts(&self) -> u32 {
        self.puts.get()
    }
    pub(super) fn reserve(&self, line: u32) {
        self.reserved.borrow_mut().insert(line);
    }
    pub(super) fn reserve_in_copy(&self, line: u32) {
        self.reserve_during_copy.set(Some(line));
    }
    pub(super) fn told(&self) -> Vec<u32> {
        self.notified.borrow().clone()
    }
}

// SAFETY: `guest` is the 1 MiB buffer and `committed` accepts only ranges inside it.
unsafe impl Host for Fake {
    fn guest(&self) -> *mut u8 {
        if self.null_guest.get() {
            std::ptr::null_mut()
        } else {
            self.base
        }
    }
    fn committed(&self, ea: u32, size: u32) -> bool {
        !self.null_guest.get() && size != 0 && ea as usize + size as usize <= GUEST
    }
    fn reserved(&self, line: u32) -> bool {
        self.reserved.borrow().contains(&line)
    }
    /// Answers from the set as it is, then lets a pending peer reserve (mid-copy).
    fn any_reserved(&self, ea: u32, size: u32) -> bool {
        let r = super::host::lines(ea, size).any(|l| self.reserved(l));
        if let Some(l) = self.reserve_during_copy.take() {
            self.reserved.borrow_mut().insert(l);
        }
        r
    }
    fn lock(&self) {
        assert!(!self.locked.replace(true), "lock taken twice");
    }
    fn unlock(&self) {
        assert!(self.locked.replace(false), "unlock without the lock");
    }
    fn soft_enter(&self, ea: u32, n: u32) {
        assert!(self.locked.get());
        self.soft.borrow_mut().push((ea, n));
    }
    fn notify_except(&self, line: u32, _spu: Spu) {
        if self.locked.get() {
            self.notified_locked.set(self.notified_locked.get() + 1);
        }
        self.notified.borrow_mut().push(line);
        self.reserved.borrow_mut().remove(&line);
    }
    fn lane_window(&self, _spu: Spu, _ea: u32) -> *mut u8 {
        std::ptr::null_mut()
    }
    fn copy_hook(&self, _: Spu, _: u32, _: u32, _: u32, _: *mut u8, _: *const u8) -> bool {
        false
    }
    fn has_put_skip(&self) -> bool {
        self.skip.get().is_some()
    }
    fn put_skip(&self, _: Spu, _: u32, _: u32, _: u32) -> bool {
        assert!(self.locked.get(), "the PUT hook runs under the lock");
        self.skip.get().unwrap_or(false)
    }
    fn after_get(&self, _: Spu, _: u32, _: u32, _: u32, _: u32) {
        self.gets.set(self.gets.get() + 1);
    }
    fn after_put(&self, _: Spu, _: u32, _: u32, _: u32, _: u32) {
        self.puts.set(self.puts.get() + 1);
    }
    fn stalled(&self, _: Spu) {
        self.stalls.set(self.stalls.get() + 1);
    }
    fn now_ms(&self) -> u64 {
        self.clock.get()
    }
    fn backoff(&self, b: Backoff) {
        self.backoffs.borrow_mut().push(b);
    }
    fn until_written(
        &self,
        _: Spu,
        ea: u32,
        limit: std::time::Duration,
        moved: impl FnOnce() -> bool,
    ) {
        self.sleeps
            .borrow_mut()
            .push((ea, limit.as_millis(), moved()));
    }
}

fn pattern(n: usize, seed: u8) -> Vec<u8> {
    (0..n)
        .map(|i| (i as u8).wrapping_mul(7).wrapping_add(seed))
        .collect()
}

/// Issues `cmd` with the given registers.
#[allow(
    clippy::too_many_arguments,
    reason = "the MFC registers, spelt out at each call"
)]
fn issue(
    h: &Fake,
    m: &mut MfcEngine,
    c: &mut Owned,
    cmd: u32,
    lsa: u32,
    ea: u64,
    size: u32,
    tag: u32,
) -> c_int {
    c.regs(lsa, ea, size, tag);
    m.busy |= 1 << tag;
    m.submit(h, c.spu(), cmd)
}

#[test]
fn a_get_copies_and_completes_its_tag() {
    let (h, mut m, mut c) = (Fake::new(), MfcEngine::new(), Owned::new(1));
    let p = pattern(0x80, 3);
    h.write(0x2_0000, &p);
    assert_eq!(
        issue(&h, &mut m, &mut c, 0x40, 0x1000, 0x2_0000, 0x80, 4),
        0
    );
    assert_eq!(&c.ls()[0x1000..0x1080], &p[..]);
    assert_eq!((h.gets.get(), m.tag_status(1 << 4)), (1, 1 << 4));
    // Small naturally sized transfers keep their offset in the quadword.
    h.write(0x2_0104, &[1, 2, 3, 4]);
    assert_eq!(issue(&h, &mut m, &mut c, 0x41, 0x2004, 0x2_0104, 4, 4), 0);
    assert_eq!(&c.ls()[0x2004..0x2008], &[1, 2, 3, 4]);
}

#[test]
fn a_put_with_no_reservation_takes_no_lock() {
    let (h, mut m, mut c) = (Fake::new(), MfcEngine::new(), Owned::new(1));
    let p = pattern(0x4000, 9);
    c.ls_mut()[0..0x4000].copy_from_slice(&p);
    assert_eq!(issue(&h, &mut m, &mut c, 0x20, 0, 0x4_0000, 0x4000, 1), 0);
    assert_eq!(h.mem(0x4_0000, 0x4000), &p[..]);
    assert!(h.soft.borrow().is_empty() && h.notified.borrow().is_empty());
    assert_eq!(h.puts.get(), 1);
}

#[test]
fn a_put_over_reserved_lines_copies_them_under_the_lock_and_notifies_them() {
    let (h, mut m, mut c) = (Fake::new(), MfcEngine::new(), Owned::new(1));
    let p = pattern(0x400, 1);
    c.ls_mut()[0x800..0xC00].copy_from_slice(&p);
    h.reserved.borrow_mut().extend([0x5_0080, 0x5_0300]);
    assert_eq!(
        issue(&h, &mut m, &mut c, 0x20, 0x800, 0x5_0000, 0x400, 2),
        0
    );
    assert_eq!(h.mem(0x5_0000, 0x400), &p[..]);
    assert_eq!(*h.notified.borrow(), [0x5_0080, 0x5_0300]);
    assert_eq!(h.notified_locked.get(), 2);
    assert_eq!(*h.soft.borrow(), [(0x5_0000, 0x400)]);
}

#[test]
fn a_line_reserved_during_an_unlocked_copy_still_loses_its_reservation() {
    let (h, mut m, mut c) = (Fake::new(), MfcEngine::new(), Owned::new(1));
    h.reserve_during_copy.set(Some(0x6_0100));
    assert_eq!(issue(&h, &mut m, &mut c, 0x20, 0, 0x6_0000, 0x200, 2), 0);
    assert_eq!(*h.notified.borrow(), [0x6_0100]);
    assert_eq!(h.notified_locked.get(), 1);
}

#[test]
fn a_title_put_hook_sees_the_reserved_span_whole_and_may_drop_it() {
    let (h, mut m, mut c) = (Fake::new(), MfcEngine::new(), Owned::new(1));
    c.ls_mut()[0..0x100].fill(0xEE);
    h.reserved.borrow_mut().insert(0x7_0000);
    h.skip.set(Some(true));
    assert_eq!(issue(&h, &mut m, &mut c, 0x20, 0, 0x7_0000, 0x100, 2), 0);
    assert!(h.mem(0x7_0000, 0x100).iter().all(|&b| b == 0), "dropped");
    assert_eq!(*h.notified.borrow(), [0x7_0000]);
    h.reserved.borrow_mut().insert(0x7_0000);
    h.skip.set(Some(false));
    assert_eq!(issue(&h, &mut m, &mut c, 0x20, 0, 0x7_0000, 0x100, 2), 0);
    assert!(h.mem(0x7_0000, 0x100).iter().all(|&b| b == 0xEE), "copied");
}

#[test]
fn malformed_transfers_move_nothing_but_complete() {
    let (h, mut m, mut c) = (Fake::new(), MfcEngine::new(), Owned::new(1));
    h.fill(0x2_0000, 0x100, 0x5A);
    for (lsa, ea, size, cmd) in [
        (0x1000, 0x2_0000, 0, 0x40),      // empty
        (0x1000, 0x2_0000, 0x4010, 0x40), // over 16 KiB
        (0x1000, 0x2_0000, 24, 0x40),     // not a multiple of 16
        (0x1004, 0x2_0000, 16, 0x40),     // alignments differ
        (0x1000, 0x0_8000, 16, 0x20),     // a PUT into the null page
    ] {
        assert_eq!(issue(&h, &mut m, &mut c, cmd, lsa, ea, size, 6), 0);
        assert_eq!(m.tag_status(1 << 6), 1 << 6);
    }
    assert!(c.ls()[0x1000..0x1100].iter().all(|&b| b == 0));
    assert_eq!(h.gets.get() + h.puts.get(), 0);
    assert!(
        !malformed(0x1000, 0x0_8000, 16, Kind::Get),
        "GETs from low memory are allowed"
    );
}

#[test]
fn transfers_outside_local_store_or_committed_memory_are_refused() {
    let (h, mut m, mut c) = (Fake::new(), MfcEngine::new(), Owned::new(1));
    assert_eq!(
        issue(&h, &mut m, &mut c, 0x40, 0x3_FF00, 0x2_0000, 0x200, 6),
        -1
    );
    assert_eq!(
        issue(&h, &mut m, &mut c, 0x40, 0x1000, GUEST as u64, 0x100, 6),
        -1
    );
    // The tag still completes: the command is done, with nothing moved.
    assert_eq!(m.tag_status(1 << 6), 1 << 6);
    assert_eq!(h.gets.get(), 0);
}

#[test]
fn ordering_commands_complete_at_once() {
    let (h, mut m, mut c) = (Fake::new(), MfcEngine::new(), Owned::new(1));
    for cmd in [0xC0, 0xC8, 0xCC] {
        assert_eq!(issue(&h, &mut m, &mut c, cmd, 0, 0, 0, 9), 0);
        assert_eq!(m.tag_status(1 << 9), 1 << 9);
    }
}

#[test]
fn a_gather_list_lands_each_element_on_its_own_quadword() {
    let (h, mut m, mut c) = (Fake::new(), MfcEngine::new(), Owned::new(1));
    let (a, b) = (pattern(0x30, 1), pattern(8, 2));
    h.write(0x3_0000, &a);
    h.write(0x3_1008, &b);
    c.put32(0x200, 0x30);
    c.put32(0x204, 0x3_0000);
    c.put32(0x208, 8);
    c.put32(0x20C, 0x3_1008);
    // GETL: EAL is the list's local store address, LSA the destination.
    assert_eq!(issue(&h, &mut m, &mut c, 0x44, 0x4000, 0x200, 16, 3), 0);
    assert_eq!(&c.ls()[0x4000..0x4030], &a[..]);
    assert_eq!(
        &c.ls()[0x4038..0x4040],
        &b[..],
        "the next quadword, at the EA's offset"
    );
    assert_eq!(m.tag_status(1 << 3), 1 << 3);
}

#[test]
fn a_scatter_list_puts_every_element() {
    let (h, mut m, mut c) = (Fake::new(), MfcEngine::new(), Owned::new(1));
    let p = pattern(0x40, 5);
    c.ls_mut()[0x4000..0x4040].copy_from_slice(&p);
    for (i, ea) in [0x3_2000u32, 0x3_3000].into_iter().enumerate() {
        c.put32(0x300 + i as u32 * 8, 0x20);
        c.put32(0x304 + i as u32 * 8, ea);
    }
    assert_eq!(issue(&h, &mut m, &mut c, 0x24, 0x4000, 0x300, 16, 3), 0);
    assert_eq!(h.mem(0x3_2000, 0x20), &p[..0x20]);
    assert_eq!(h.mem(0x3_3000, 0x20), &p[0x20..]);
}

/// `test_mfc_resume_elements.c`: a list parked at a stall-and-notify element, resumed by the
/// acknowledgement, in three shapes: a bare notification, a notification then a transfer, and
/// two stalls (it parks again).
#[test]
fn a_stalled_list_parks_then_resumes_on_acknowledgement() {
    for mode in 0..3 {
        for iteration in 0..2u8 {
            let (h, mut m, mut c) = (Fake::new(), MfcEngine::new(), Owned::new(1));
            let (tag, other) = (5u32, 1u32 << 31);
            let bit = 1 << tag;
            let ea = 0x1_0000 + u32::from(iteration) * 0x100;
            let p = pattern(32, iteration * 3);
            c.ls_mut()[0x1000..0x1020].copy_from_slice(&p);
            h.fill(ea, 32, 0xA5);
            c.ctx().parked.mask = other;
            m.busy |= bit;
            c.put32(0x100, 0x8000_0000);
            c.put32(0x104, 0);
            let mut count = 1;
            let get = mode == 1 && iteration & 1 != 0;
            if mode == 1 {
                count = 2;
                c.put32(0x108, 16);
                c.put32(0x10C, ea);
                if get {
                    h.write(ea, &p[..16]);
                    c.ls_mut()[0x1000..0x1010].fill(0xCC);
                }
            } else if mode == 2 {
                count = 3;
                c.put32(0x108, 0x8000_0010);
                c.put32(0x10C, ea);
                c.put32(0x110, 16);
                c.put32(0x114, ea + 16);
            }
            let cmd = Command::decode(if get { 0x40 } else { 0x20 });
            let at = Cursor {
                elem_lsa: 0x100,
                left: count,
                dest_lsa: 0x1000,
                ea_base: 0,
            };
            assert_eq!(list::run(&h, Diag::get(), c.spu(), at, cmd, tag), 0);
            assert_eq!(c.ctx().parked.mask, other | bit, "initial stall");
            assert_ne!(
                c.ctx()
                    .event_status
                    .load(std::sync::atomic::Ordering::Relaxed)
                    & 2,
                0
            );
            assert_eq!(h.stalls.get(), 1);
            assert_eq!(m.stall_ack(&h, c.spu(), tag), 0);
            if mode == 2 {
                assert_eq!(c.ctx().parked.mask, other | bit, "parks again");
                assert_eq!(m.tag_status(bit), 0, "a parked list leaves its tag busy");
                assert_eq!(c.ctx().parked.remaining[tag as usize], 1);
                assert_eq!(c.ctx().parked.dest_lsa[tag as usize], 0x1010);
                assert_eq!(h.mem(ea, 16), &p[..16]);
                assert_eq!(h.mem(ea + 16, 1), [0xA5]);
                assert_eq!(m.stall_ack(&h, c.spu(), tag), 0);
            }
            assert_eq!(
                c.ctx().parked.mask,
                other,
                "the acknowledgement clears only its tag"
            );
            assert_eq!(m.tag_status(bit), bit, "a drained list completes its tag");
            match mode {
                0 => {
                    assert_eq!(&c.ls()[0x1000..0x1020], &p[..]);
                    assert!(h.mem(ea, 32).iter().all(|&b| b == 0xA5));
                }
                1 => {
                    assert_eq!(&c.ls()[0x1000..0x1010], &p[..16]);
                    assert_eq!(h.mem(ea, 16), &p[..16]);
                }
                _ => assert_eq!(h.mem(ea, 32), &p[..]),
            }
            // The stall status reads once, then clears.
            let mut s = c.spu();
            assert_ne!(s.take_stall_stat() & bit, 0);
            assert_eq!(s.take_stall_stat(), 0);
        }
    }
}

#[test]
fn an_acknowledgement_with_nothing_parked_does_nothing() {
    let (h, mut m, mut c) = (Fake::new(), MfcEngine::new(), Owned::new(1));
    m.busy = u32::MAX;
    assert_eq!(m.stall_ack(&h, c.spu(), 7), 0);
    assert_eq!(m.busy, u32::MAX);
}

#[test]
fn a_list_command_parked_in_its_tag_leaves_the_tag_busy() {
    let (h, mut m, mut c) = (Fake::new(), MfcEngine::new(), Owned::new(1));
    c.put32(0x100, 0x8000_0010);
    c.put32(0x104, 0x2_0000);
    assert_eq!(issue(&h, &mut m, &mut c, 0x44, 0x2000, 0x100, 8, 4), 0);
    assert_eq!(m.tag_status(1 << 4), 0);
    assert_eq!(m.stall_ack(&h, c.spu(), 4), 0);
    assert_eq!(m.tag_status(1 << 4), 1 << 4);
}

/// `test_spu_sdcrz.c`: SDCRZ zeroes the whole range with no local store operand, notifies every
/// touched line even when it was already zero, leaves neighbours alone, and refuses what it
/// can't do without writing or completing.
#[test]
fn sdcrz_zeroes_notifies_and_refuses_visibly() {
    let ea = 0x2_0000u32;
    let prepare = |h: &Fake, c: &mut Owned, n: u32| {
        h.fill(ea - 128, n as usize + 256, 0x77);
        c.ls_mut().fill(0xA5);
        h.notified.borrow_mut().clear();
    };
    let cleared = |h: &Fake, c: &Owned, n: u32| {
        assert!(h.mem(ea, n as usize).iter().all(|&b| b == 0));
        assert_eq!((h.mem(ea - 1, 1)[0], h.mem(ea + n, 1)[0]), (0x77, 0x77));
        assert!(c.ls().iter().all(|&b| b == 0xA5), "no local store operand");
    };
    let (h, mut m, mut c) = (Fake::new(), MfcEngine::new(), Owned::new(-1));
    for (n, cmd) in [(2048, 0x89), (2048, 0x0102_0089), (16384, 0x89)] {
        prepare(&h, &mut c, n);
        // An LSA with no valid span: SDCRZ ignores it.
        assert_eq!(
            issue(&h, &mut m, &mut c, cmd, 0x3_FFFF, u64::from(ea), n, 11),
            0
        );
        cleared(&h, &c, n);
        assert_eq!(m.tag_status(1 << 11), 1 << 11);
        assert_eq!(
            h.notified.borrow().len(),
            n as usize / 128,
            "every line, zero or not"
        );
    }
    // Zero-to-zero: the reservations on touched lines are lost all the same.
    prepare(&h, &mut c, 2048);
    h.fill(ea, 2048, 0);
    h.reserved.borrow_mut().extend([ea + 1920, ea]);
    assert_eq!(
        issue(&h, &mut m, &mut c, 0x89, 0, u64::from(ea), 2048, 11),
        0
    );
    assert!(h.reserved.borrow().is_empty());
    // A neighbour's reservation survives.
    h.reserved.borrow_mut().insert(ea + 2048);
    assert_eq!(
        issue(&h, &mut m, &mut c, 0x89, 0, u64::from(ea), 2048, 11),
        0
    );
    assert!(h.reserved.borrow().contains(&(ea + 2048)));
    for (bad_ea, size) in [
        (u64::from(ea), 0),
        (u64::from(ea), 16512),
        (u64::from(ea) + 1, 2048),
        (u64::from(ea), 16),
        (0x1_0002_0000, 2048),
        (0xFFFF_FF80, 256),
    ] {
        for cmd in [0x89, 0x0102_0089] {
            prepare(&h, &mut c, 2048);
            assert_eq!(
                issue(&h, &mut m, &mut c, cmd, 0, bad_ea, size, 11),
                -1,
                "{bad_ea:#x} {size}"
            );
            assert!(h.mem(ea, 2048).iter().all(|&b| b == 0x77));
            assert_eq!(m.tag_status(1 << 11), 0);
        }
    }
    prepare(&h, &mut c, 2048);
    h.null_guest.set(true);
    assert_eq!(
        issue(&h, &mut m, &mut c, 0x89, 0, u64::from(ea), 2048, 11),
        -1
    );
    h.null_guest.set(false);
    assert_eq!((h.mem(ea, 1)[0], m.tag_status(1 << 11)), (0x77, 0));
    // A parked list in the same tag hasn't finished: refused. One in another tag: no matter.
    c.ctx().parked.mask = 1 << 11;
    assert_eq!(
        issue(&h, &mut m, &mut c, 0x89, 0, u64::from(ea), 2048, 11),
        -1
    );
    assert_eq!((h.mem(ea, 1)[0], m.tag_status(1 << 11)), (0x77, 0));
    c.ctx().parked.mask = 1 << 12;
    assert_eq!(
        issue(&h, &mut m, &mut c, 0x89, 0, u64::from(ea), 2048, 11),
        0
    );
    cleared(&h, &c, 2048);
}

/// `test_spu_dma_repeat.c`, and the SPURS freeze: a job polling one transfer backs off (yield,
/// then sleep) past the repeat limit, warns once past the time limit and never stops; the
/// value it polls arriving late still reaches it, and a different transfer re-arms the watchdog.
#[test]
fn a_polling_job_backs_off_warns_once_and_is_never_halted() {
    let (h, mut m, mut c) = (Fake::new(), MfcEngine::new(), Owned::new(5));
    h.fill(0x2_0000, 0x200, 0x5A);
    let get = |h: &Fake, m: &mut MfcEngine, c: &mut Owned| {
        assert_eq!(issue(h, m, c, 0x40, 0x1000, 0x2_0000, 16, 3), 0);
        assert_eq!(m.tag_status(1 << 3), 1 << 3, "every poll completes");
    };
    let waits = |h: &Fake| std::mem::take(&mut *h.backoffs.borrow_mut());
    // The first transfer starts the run; 255 repeats stay below the limit of 256.
    for _ in 0..256 {
        get(&h, &mut m, &mut c);
    }
    assert!(waits(&h).is_empty());
    // At the limit, with the clock at the episode start: yields, never sleeps.
    for _ in 0..1000 {
        get(&h, &mut m, &mut c);
    }
    assert!(waits(&h).iter().all(|&b| b == Backoff::Yield));
    let sleeps = |h: &Fake| std::mem::take(&mut *h.sleeps.borrow_mut());
    // Past the 2 ms window: asleep until the line is written.
    h.clock.set(h.clock.get() + 2);
    for _ in 0..20 {
        get(&h, &mut m, &mut c);
    }
    assert_eq!(sleeps(&h), [(0x2_0000, 1, false); 20]);
    // Past 100 ms: with a longer limit.
    h.clock.set(h.clock.get() + 98);
    for _ in 0..20 {
        get(&h, &mut m, &mut c);
    }
    assert_eq!(sleeps(&h), [(0x2_0000, 4, false); 20]);
    // Past 30 s: the warning, once, and the polling goes on backing off; nothing halts.
    h.clock.set(h.clock.get() + 30_000);
    get(&h, &mut m, &mut c);
    assert_eq!(m.repeat.warned, 1);
    h.clock.set(h.clock.get() + 600_000);
    for _ in 0..20 {
        get(&h, &mut m, &mut c);
    }
    assert_eq!(sleeps(&h), [(0x2_0000, 4, false); 21]);
    assert!(waits(&h).is_empty());
    // The producer finally writes the polled value: the next poll sees it.
    h.write(0x2_0000, &[0xD0; 16]);
    get(&h, &mut m, &mut c);
    assert_eq!(&c.ls()[0x1000..0x1010], &[0xD0; 16]);
    assert_eq!(sleeps(&h), [(0x2_0000, 4, true)]);
    // That was the end of the wait. The next one yields once and sleeps again.
    for _ in 0..255 {
        get(&h, &mut m, &mut c);
    }
    assert!(waits(&h).is_empty());
    get(&h, &mut m, &mut c);
    assert_eq!(waits(&h), [Backoff::Yield]);
    get(&h, &mut m, &mut c);
    assert_eq!(sleeps(&h), [(0x2_0000, 1, false)]);
    assert!(waits(&h).is_empty());
    // A different transfer ends the episode and re-arms the watchdog.
    assert_eq!(issue(&h, &mut m, &mut c, 0x40, 0x2000, 0x2_0100, 128, 3), 0);
    assert_eq!(m.repeat, Repeat::new(0x2_0100, 0x2000));
    for _ in 0..255 {
        assert_eq!(issue(&h, &mut m, &mut c, 0x40, 0x2000, 0x2_0100, 128, 3), 0);
    }
    assert!(waits(&h).is_empty());
}

#[test]
fn a_job_that_keeps_moving_new_data_through_one_address_is_not_slowed() {
    for cmd in [0x40, 0x20] {
        let (h, mut m, mut c) = (Fake::new(), MfcEngine::new(), Owned::new(5));
        h.fill(0x2_0000, 0x200, 0);
        for i in 0..5_000u32 {
            h.clock.set(h.clock.get() + 1);
            if cmd == 0x40 {
                h.write(0x2_000C, &i.to_be_bytes());
            } else {
                c.put32(0x100C, i);
            }
            assert_eq!(issue(&h, &mut m, &mut c, cmd, 0x1000, 0x2_0000, 16, 3), 0);
        }
        // Two yields each time the count reaches the limit (the second finds new data), no sleep.
        let waits = h.backoffs.borrow();
        assert!(waits.len() <= 40 && waits.iter().all(|&b| b == Backoff::Yield));
    }
}

/// What the store watch doesn't cover naps instead.
#[test]
fn a_put_or_a_read_across_lines_naps() {
    for (cmd, ea, size) in [
        (0x20, 0x2_0000, 16),
        (0x40, 0x2_0000, 256),
        (0x40, 0x2_0070, 32),
    ] {
        let (h, mut m, mut c) = (Fake::new(), MfcEngine::new(), Owned::new(5));
        h.fill(0x2_0000, 0x200, 0);
        for i in 0..300 {
            if i == 280 {
                h.clock.set(h.clock.get() + 2);
            }
            assert_eq!(issue(&h, &mut m, &mut c, cmd, 0x1000, ea, size, 3), 0);
        }
        assert!(h.sleeps.borrow().is_empty());
        assert_eq!(h.backoffs.borrow().last(), Some(&Backoff::Nap(20)));
    }
}

#[test]
fn the_episode_names_the_repeated_transfer_not_the_one_that_ended_it() {
    let (h, mut m, mut c) = (Fake::new(), MfcEngine::new(), Owned::new(5));
    for _ in 0..300 {
        issue(&h, &mut m, &mut c, 0x40, 0x1000, 0x2_0000, 16, 3);
    }
    assert_eq!(m.episode.size, 16);
    issue(&h, &mut m, &mut c, 0x40, 0x2000, 0x2_0100, 128, 3);
    assert_eq!(m.episode.size, 16);
}

#[test]
fn a_zeroed_engine_is_a_fresh_one() {
    // SAFETY: integers.
    let m: MfcEngine = unsafe { std::mem::zeroed() };
    assert_eq!(m, MfcEngine::new());
    assert_eq!(m.tag_status(u32::MAX), u32::MAX);
}

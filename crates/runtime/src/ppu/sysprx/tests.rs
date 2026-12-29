use super::{PpuContext, answer, block_size, cond, mutex};
use crate::hle::guest;
use crate::lv2::cell::{EBUSY, ETIMEDOUT, OK, ret};

fn ctx(thread: u64, args: &[u64]) -> PpuContext {
    let mut c = PpuContext::zeroed();
    c.thread_id = thread;
    c.gpr[3..3 + args.len()].copy_from_slice(args);
    c
}

fn call(f: fn(&mut PpuContext), thread: u64, args: &[u64]) -> i64 {
    let mut c = ctx(thread, args);
    f(&mut c);
    c.gpr[3].cast_signed()
}

// The lock table is process-wide and guest memory per thread, so each test has its own addresses.

#[test]
fn an_lwmutex_nests_excludes_and_times_out() {
    const AT: u64 = 0x1_0000;
    // They time out by the guest's clock, which another test may stop.
    let _one = crate::world::test_lock();
    guest::reset();
    guest::w32(0x100, 2);
    guest::w32(0x104, 0x10);
    assert_eq!(call(mutex::create, 1, &[AT, 0x100]), 0);
    assert_eq!(guest::r32(0x1_0008), 0x12, "protocol and recursion words");
    assert_eq!(call(mutex::lock, 1, &[AT, 0]), 0);
    assert_eq!(call(mutex::try_lock, 1, &[AT]), 0);
    assert_eq!((guest::r32(0x1_0000), guest::r32(0x1_000C)), (1, 2));
    assert_eq!(call(mutex::try_lock, 2, &[AT]), ret(EBUSY));
    assert_eq!(call(mutex::lock, 2, &[AT, 2000]), ret(ETIMEDOUT));
    assert!(!mutex::lock_fast(&mut ctx(2, &[AT])), "it would wait");
    assert_eq!(call(mutex::unlock, 1, &[AT]), 0);
    assert_eq!(call(mutex::try_lock, 2, &[AT]), ret(EBUSY), "once more");
    assert!(mutex::unlock_fast(&mut ctx(1, &[AT])));
    assert_eq!((guest::r32(0x1_0000), guest::r32(0x1_000C)), (0, 0));
    assert!(mutex::lock_fast(&mut ctx(2, &[AT])));
    // Any thread may unlock.
    assert_eq!(call(mutex::unlock, 1, &[AT]), 0);
    assert_eq!(call(mutex::destroy, 1, &[AT]), 0);
}

#[test]
fn a_recreated_lwmutex_is_free() {
    const AT: u64 = 0x1_0100;
    guest::reset();
    assert_eq!(call(mutex::create, 1, &[AT, 0]), 0);
    assert_eq!(call(mutex::lock, 1, &[AT, 0]), 0);
    assert_eq!(call(mutex::create, 2, &[AT, 0]), 0);
    assert_eq!(call(mutex::try_lock, 2, &[AT]), 0);
    assert_eq!(call(mutex::unlock, 2, &[AT]), 0);
}

#[test]
fn a_thread_without_an_id_is_not_the_main_thread() {
    const AT: u64 = 0x1_0200;
    guest::reset();
    assert_eq!(call(mutex::create, 1, &[AT, 0]), 0);
    assert_eq!(call(mutex::lock, 0, &[AT, 0]), 0);
    assert_eq!(call(mutex::try_lock, 1, &[AT]), ret(EBUSY));
    assert_eq!(call(super::get_thread_id, 0, &[0x300]), 0);
    assert_eq!((guest::r32(0x300), guest::r32(0x304)), (0, 0x7FFF_FFFE));
    assert_eq!(call(super::get_thread_id, 9, &[0x300]), 0);
    assert_eq!(guest::r32(0x304), 9);
}

#[test]
fn an_lwcond_is_two_words_and_its_wait_keeps_the_mutex_depth() {
    const AT: u64 = 0x1_0300;
    const COND: u64 = 0x400;
    // They time out by the guest's clock, which another test may stop.
    let _one = crate::world::test_lock();
    guest::reset();
    guest::w32(0x408, 0xAAAA_AAAA);
    assert_eq!(call(cond::create, 1, &[COND, AT, 0x500]), 0);
    assert_eq!(u64::from(guest::r32(0x400)), AT);
    assert_ne!(guest::r32(0x404), 0);
    assert_eq!(guest::r32(0x408), 0xAAAA_AAAA, "nothing past it");
    assert_eq!(call(mutex::create, 1, &[AT, 0]), 0);
    for _ in 0..3 {
        assert_eq!(call(mutex::lock, 1, &[AT, 0]), 0);
    }
    assert_eq!(call(cond::wait, 1, &[COND, 300]), ret(ETIMEDOUT));
    assert_eq!((guest::r32(0x1_0300), guest::r32(0x1_030C)), (1, 3));
    assert_eq!(call(mutex::try_lock, 2, &[AT]), ret(EBUSY), "taken back");
    // A null condition, whatever is at address 0, leaves a free mutex free.
    guest::w32(0, 0x1_0310);
    assert_eq!(call(cond::wait, 1, &[0, 300]), 0);
    assert_eq!((guest::r32(0x1_0310), guest::r32(0x1_031C)), (0, 0));
    assert_eq!(call(cond::signal, 1, &[COND]), 0);
    assert_eq!(call(cond::signal_all, 1, &[COND]), 0);
    assert_eq!(call(cond::destroy, 1, &[COND]), 0);
}

/// The C kept the sizes of the first 256 blocks only; later ones read as empty.
#[test]
fn every_memory_block_keeps_its_size() {
    guest::reset();
    let mut last = 0;
    for i in 0..300u32 {
        assert_eq!(
            call(
                super::allocate_memory,
                1,
                &[u64::from(0x10_0000 + i), 0, 0x600]
            ),
            0
        );
        let id = guest::r32(0x600);
        assert!(id > last);
        assert_eq!(block_size(id), 0x10_0000 + i);
        last = id;
    }
    assert_eq!((block_size(0), block_size(last + 1000)), (0, 0));
}

#[test]
fn allocations_are_aligned_and_apart() {
    let next = std::sync::Mutex::new(0x0F80_0000);
    assert_eq!(super::bump(&next, 8, 16), 0x0F80_0000);
    assert_eq!(super::bump(&next, 16, 16), 0x0F80_0010);
    assert_eq!(super::bump(&next, 0x10_0000, 0x10_0000), 0x0F90_0000);
    assert_eq!(super::bump(&next, 1, 16), 0x0FA0_0000);
}

#[test]
fn answers_are_sign_extended() {
    let mut c = ctx(1, &[]);
    answer(&mut c, EBUSY);
    assert_eq!(c.gpr[3], 0xFFFF_FFFF_8001_000A);
    answer(&mut c, OK);
    assert_eq!(c.gpr[3], 0);
}

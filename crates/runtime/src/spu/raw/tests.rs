use super::programs::{Program, fingerprint};
use super::*;
use crate::lv2::cell::Table;
use crate::ppu::context::PpuContext;
use crate::spu::lifted_thread::{Segment, SpuFn, engine};

/// The tests share the process's five SPUs.
static ALONE: Mutex<()> = Mutex::new(());

struct Raw(u32);

impl Raw {
    fn new() -> (MutexGuard<'static, ()>, Self) {
        let alone = ALONE.lock().unwrap_or_else(PoisonError::into_inner);
        (alone, Self(create().expect("a free SPU")))
    }
    fn get(&self, at: u32) -> u32 {
        read(BASE + self.0 * STRIDE + at)
    }
    fn set(&self, at: u32, v: u32) {
        write(BASE + self.0 * STRIDE + at, v);
    }
    /// Starts the test program at `entry`, which the interpreter's stand-in finds by address.
    fn go(&self, entry: u32, f: SpuFn) {
        engine::PROGRAMS
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .get_or_insert_default()
            .insert(entry, (0, f));
        self.set(NPC, entry);
        self.set(RUN_CONTROL, 1);
    }
    fn until(&self, what: &str, f: impl Fn(&Self) -> bool) {
        let end = Instant::now() + Duration::from_secs(10);
        while !f(self) {
            assert!(Instant::now() < end, "{what}: never");
            std::thread::sleep(Duration::from_millis(1));
        }
    }
    fn ended(&self) -> u32 {
        self.until("the program stops", |r| r.get(STATUS) != RUNNING);
        self.get(STATUS)
    }
}

impl Drop for Raw {
    fn drop(&mut self) {
        destroy(self.0);
    }
}

/// `stop code`.
unsafe fn stops(ctx: *mut SpuCtx, code: u32) {
    // SAFETY: a program's own context.
    unsafe { ((*ctx).status, (*ctx).stop_code) = (STOPPED_BY_STOP, code) };
}

/// Sends back each word it gets, plus one, until it is stopped or gets 0.
unsafe extern "C-unwind" fn echo(ctx: *mut SpuCtx) {
    // SAFETY: a program's own context.
    unsafe {
        while std::ptr::read_volatile(&raw const (*ctx).stop_request) == 0 {
            match Channel::pop(&raw mut (*ctx).ch_in_mbox) {
                Some(0) => return stops(ctx, 0x12),
                Some(v) => {
                    Channel::push(&raw mut (*ctx).ch_out_mbox, v + 1, 1);
                }
                None => std::thread::yield_now(),
            }
        }
    }
}

/// Raises its interrupting mailbox once, with the word it got, as `spu::io` does.
unsafe extern "C-unwind" fn interrupts_once(ctx: *mut SpuCtx) {
    // SAFETY: as above.
    unsafe {
        let v = Channel::pop(&raw mut (*ctx).ch_in_mbox).unwrap_or(0);
        assert!(owns(ctx));
        Channel::push(&raw mut (*ctx).ch_out_intr_mbox, v, 1);
        crate::lv2::spu_calls::ffi::out_word((*ctx).spu_group_id, (*ctx).spu_id, 1, v);
        stops(ctx, 1);
    }
}

unsafe extern "C-unwind" fn stops_with_seven(ctx: *mut SpuCtx) {
    // SAFETY: as above.
    unsafe { stops(ctx, 7) };
}

fn call(num: usize, args: [u64; 4]) -> (i64, PpuContext) {
    // SAFETY: a table of null handlers.
    let mut t: Box<Table> = unsafe { Box::new_zeroed().assume_init() };
    calls::register(&mut t);
    let mut c = PpuContext::zeroed();
    c.gpr[3..7].copy_from_slice(&args);
    let f = t.get(num).expect("a handler");
    // SAFETY: a context of this thread.
    (unsafe { f(&raw mut c) }, c)
}

#[test]
fn mailboxes_run_control_and_status() {
    let (_alone, r) = Raw::new();
    assert_eq!((r.get(STATUS), r.get(MAILBOX_STATUS)), (STOPPED, 4 << 8));
    // A word sent before the start is there after it.
    r.set(IN_MAILBOX, 41);
    assert_eq!(r.get(MAILBOX_STATUS), 3 << 8);
    r.go(0x3_1000, echo);
    r.until("the answer", |r| r.get(MAILBOX_STATUS) & 0xFF == 1);
    assert_eq!((r.get(STATUS), r.get(OUT_MAILBOX)), (RUNNING, 42));
    assert_eq!(r.get(MAILBOX_STATUS), 4 << 8, "read, so gone");
    // Stopped by the PPU: no code and no interrupt.
    r.set(RUN_CONTROL, 0);
    assert_eq!((r.get(STATUS), r.get(RUN_CONTROL)), (STOPPED, 0));
    assert_eq!(created(r.0).unwrap().state().int_status[2], 0);
    // And again, to its own end.
    r.go(0x3_1000, echo);
    r.set(IN_MAILBOX, 0);
    assert_eq!(r.ended(), 0x12 << 16 | STOPPED_BY_STOP);
    assert_eq!(created(r.0).unwrap().state().int_status[2], INT_STOP);
}

#[test]
fn proxy_commands_move_the_local_store() {
    let (_alone, r) = Raw::new();
    guest::reset();
    let bytes: Vec<u8> = (0..64).collect();
    guest::write(0x1000, &bytes);
    let command = |lsa, ea, size: u32, c| {
        r.set(MFC_LSA, lsa);
        r.set(MFC_EAL, ea);
        r.set(MFC_SIZE_TAG, size << 16 | 3);
        r.set(MFC_COMMAND, c);
    };
    command(0x200, 0x1000, 32, 0x40);
    command(0x220, 0x1020, 32, 0x40);
    let loaded = created(r.0).unwrap().state().loaded.clone();
    assert_eq!((loaded.len(), &loaded[0]), (1, &(0x200..0x240)));
    command(0x200, 0x2000, 64, 0x20);
    assert_eq!(guest::read(0x2000, 64), bytes);
    assert_eq!(
        (r.get(MFC_COMMAND), r.get(MFC_QUEUE_STATUS)),
        (0, QUEUE_EMPTY)
    );
    r.set(PROXY_QUERY_MASK, 8);
    assert_eq!(r.get(PROXY_TAG_STATUS), 8);
}

#[test]
fn a_program_is_known_by_its_bytes_but_for_what_varies() {
    let (_alone, r) = Raw::new();
    let mut bytes = b"raw spu test program, 32 bytes..".to_vec();
    assert!(programs::register(Program {
        name: "test".into(),
        entry: stops_with_seven,
        image_id: 9,
        size: 32,
        varies: 8..16,
        fingerprint: fingerprint(&bytes, 8..16),
    }));
    bytes[9] ^= 0xFF;
    guest::reset();
    guest::write(0x1000, &bytes);
    let image = Image {
        entry: 0x400,
        segments: vec![Segment {
            kind: 1,
            ls: 0x400,
            size: 32,
            src: 0x1000,
        }],
        elf: 0,
    };
    assert!(load(r.0, &image));
    assert_eq!(r.get(NPC), 0x400);
    r.set(RUN_CONTROL, 1);
    assert_eq!(r.ended(), 7 << 16 | STOPPED_BY_STOP);
    bytes[0] ^= 0xFF;
    assert!(programs::find(&bytes).is_none());
    assert!(!load(COUNT, &image));
}

#[test]
fn an_interrupt_waits_for_its_thread_and_ends_when_cleared() {
    let (_alone, r) = Raw::new();
    guest::reset();
    let n = u64::from(r.0);
    let thread = 0x7F00;
    assert_eq!(call(150, [n, 2, 0, 0x100]).0, 0);
    let tag = guest::r32(0x100);
    // Raised before anyone listens.
    r.set(IN_MAILBOX, 0xABC);
    r.go(0x3_2000, interrupts_once);
    r.ended();
    assert_eq!(call(84, [0x110, tag.into(), thread, 77]).0, 0);
    assert_eq!(guest::r32(0x110), tag, "the handle is a u32");
    assert_eq!(call(151, [n, 2, 1, 0]).0, 0);
    let mut bound = false;
    assert_eq!(interrupts::wait(thread, &mut bound), Some(77));
    assert_eq!(call(154, [n, 2, 0x120, 0]).0, 0);
    assert_eq!(guest::r64(0x120), 1, "the stop is masked");
    assert_eq!(call(163, [n, 0x130, 0, 0]).0, 0);
    assert_eq!(guest::r32(0x130), 0xABC);
    assert_eq!(call(153, [n, 2, 1, 0]).0, 0);
    // Served and cleared: the next wait lasts until the binding ends.
    let waiter = std::thread::spawn(move || interrupts::wait(thread, &mut bound));
    std::thread::sleep(Duration::from_millis(20));
    assert!(!waiter.is_finished());
    assert_eq!(call(89, [tag.into(), 0, 0, 0]).0, 0);
    assert_eq!(waiter.join().unwrap(), None);
}

#[test]
fn the_process_has_five() {
    let (_alone, first) = Raw::new();
    let rest: Vec<Raw> = (1..COUNT).map(|_| Raw(create().unwrap())).collect();
    assert_eq!(create(), None);
    drop(rest);
    drop(first);
    assert_eq!(read(BASE + STATUS), 0, "a window of no SPU");
    assert!(!destroy(0));
}

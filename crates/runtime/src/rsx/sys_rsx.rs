//! `sys_rsx_*` (lv2 syscalls 666 to 677): the way to the RSX for a program that links libgcm
//! statically.
//!
//! A game imports `cellGcmSys` and never makes these calls. A PS3 firmware module (the PS1
//! emulator `ps1_netemu.self`) has no import to hook: its own libgcm asks the kernel. This is a
//! bridge, not a second RSX. Every handler goes to the state `cellGcmSys` keeps, so the FIFO
//! walker, the method decoder and the draw engine work the same for both.
//!
//! The contract comes from `ps1_netemu`'s own code:
//!
//! - `cellGcmInit` fails unless the first word of the driver info is [`DRIVER_VERSION`].
//! - put, get and ref are at `lpar_dma_control + 0x40`, so `context_allocate` returns the
//!   control register's address less 0x40, and the driver's flushes land where the walker reads.
//! - libgcm's interrupt thread receives on the event queue whose id is at
//!   [`info::HANDLER_QUEUE`]. With 0 there the thread received on no queue and exited, and the
//!   flip wait only it can end parked the main thread for good.
//! - The handler mask ([`info::HANDLERS`]) says which events it wants. That program asks for the
//!   user command (0x80) and the graphics error (0x04). An event it did not ask for reaches a
//!   handler it never set (0x04 sent as a flip made it dump the RSX state 60 times a second), so
//!   nothing is sent outside the mask, and there is no vblank tick here.
//!
//! `context_attribute` packets other than the FIFO (0x001) and the display buffer (0x104) are
//! accepted and logged once each: a wrong guess would write plausible garbage into the driver's
//! state.

use std::collections::BTreeSet;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Mutex, Once, OnceLock, PoisonError};

use crate::hle::guest;
use crate::lv2::cell::{EINVAL, OK, Syscall, Table, env_on, ret};
use crate::ppu::context::PpuContext;

/// Offsets in the driver info (`RsxDriverInfo`) that libgcm reads.
mod info {
    pub const VERSION: u32 = 0x00;
    pub const GPU_VERSION: u32 = 0x04;
    pub const LOCAL_SIZE: u32 = 0x08;
    pub const CORE_HZ: u32 = 0x10;
    pub const MEMORY_HZ: u32 = 0x14;
    /// The events the program wants, a mask it writes itself.
    pub const HANDLERS: u32 = 0x12C0;
    /// The argument the user command's handler reads.
    pub const USER_COMMAND: u32 = 0x12CC;
    /// The event queue the interrupt thread receives on.
    pub const HANDLER_QUEUE: u32 = 0x12D0;
}

/// Where the pages the kernel gives the driver are, from the start of the HLE window. cellGcmSys
/// has the window's first 0x7000 bytes: labels, control registers, callback, offset tables.
const DEVICE: u32 = 0x3_0000;
const DRIVER_INFO: u32 = 0x3_1000;
const REPORTS: u32 = 0x3_8000;
const REPORTS_END: u32 = 0x4_0000;

const DRIVER_VERSION: u32 = 0x211;
const GPU_VERSION: u32 = 0x5C;
const CONTEXT_ID: u32 = 0x5555_5555;
const MEMORY_HANDLE: u32 = 0x5A5A_0001;
/// The RSX's id for `device_map`. The driver also probes 9 and copes without it.
const DEVICE_RSX: u64 = 8;
/// Local memory when `context_allocate` comes before any `memory_allocate`.
const LOCAL_SIZE: u32 = 0x1000_0000;
/// Put is this far into what the driver takes for the DMA control page.
const DMA_CONTROL_PUT: u32 = 0x40;

const EVENT_USER_COMMAND: u32 = 1 << 7;
/// The interrupt queue's IPC key. The program never looks it up; it reads the id.
const QUEUE_KEY: u64 = 0x8000_0000_0000_5250;
const QUEUE_SIZE: i32 = 0x20;

/// `SYS_RSX_DBG`: log every call.
fn verbose() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_on(&ON, "SYS_RSX_DBG")
}

/// What the kernel side keeps for the one RSX context there is.
struct Device {
    pages: Once,
    /// The interrupt thread's event queue, 0 before the driver came up (and in every game that
    /// uses cellGcmSys).
    queue: AtomicU32,
    user_commands: AtomicU64,
    /// `context_attribute` packets already logged.
    ignored: Mutex<BTreeSet<u32>>,
}

static RSX: Device = Device::new();

impl Device {
    const fn new() -> Self {
        Self {
            pages: Once::new(),
            queue: AtomicU32::new(0),
            user_commands: AtomicU64::new(0),
            ignored: Mutex::new(BTreeSet::new()),
        }
    }

    /// Fills the driver's pages and creates its interrupt queue, the first time only: both
    /// allocate calls come here, and the second must not put its own local size over the first's.
    /// A caller that finds another at it waits for the pages to be complete.
    ///
    /// Only fields the driver is known to read are set. Any other it needs then shows up as that
    /// failure, not as a layout that half works.
    fn bring_up(&self, local_size: u32) {
        self.pages.call_once(|| {
            let base = gcm::window();
            guest::zero(base + DEVICE, REPORTS_END - DEVICE);
            let field = |at, v| guest::w32(base + DRIVER_INFO + at, v);
            field(info::VERSION, DRIVER_VERSION);
            field(info::GPU_VERSION, GPU_VERSION);
            field(info::LOCAL_SIZE, local_size);
            field(info::CORE_HZ, 500_000_000);
            field(info::MEMORY_HZ, 650_000_000);

            let id = gcm::create_queue(QUEUE_KEY, QUEUE_SIZE);
            if id == 0 {
                eprintln!("[sys_rsx] could not create the gcm interrupt event queue");
                return;
            }
            field(info::HANDLER_QUEUE, id);
            self.queue.store(id, Ordering::Release);
            eprintln!("[sys_rsx] gcm interrupt queue id={id} published at driver_info+0x12D0");
        });
    }

    /// The FIFO reached `GCM_SET_USER_COMMAND`: leaves the argument where the handler reads it
    /// and sends the event, if the program asked for it. A lost one parks `ps1_netemu` for good.
    ///
    /// A game with no driver here (one that uses cellGcmSys) has nobody to tell.
    fn user_command(&self, arg: u32) {
        let queue = self.queue.load(Ordering::Acquire);
        if queue == 0 {
            return;
        }
        let driver_info = gcm::window() + DRIVER_INFO;
        let handlers = guest::r32(driver_info + info::HANDLERS);
        // Now and then as well as at first: in a freeze the question is whether they stopped.
        let n = self.user_commands.fetch_add(1, Ordering::Relaxed) + 1;
        if n <= 4 || n.is_multiple_of(256) {
            eprintln!("[usercmd] #{n} arg=0x{arg:08X} handlers=0x{handlers:X} qid={queue}");
        }
        guest::w32(driver_info + info::USER_COMMAND, arg);
        if handlers & EVENT_USER_COMMAND != 0
            && gcm::push(queue, u64::from(EVENT_USER_COMMAND)) != 0
        {
            eprintln!("[sys_rsx] user command #{n} lost: event queue {queue} did not take it");
        }
    }

    /// 668: r3 = handle out (u32), r4 = address out (u64), r5 = size.
    fn memory_allocate(&self, c: &PpuContext) -> i32 {
        let (handle, addr, size) = (c.arg32(0), c.arg32(1), c.arg32(2));
        let local = gcm::bring_up(size);
        self.bring_up(size);
        if handle != 0 {
            guest::w32(handle, MEMORY_HANDLE);
        }
        if addr != 0 {
            guest::w64(addr, u64::from(local));
        }
        if verbose() {
            eprintln!(
                "[sys_rsx] memory_allocate(size=0x{size:X} flags=0x{:X}) -> local=0x{local:08X} handle=0x{MEMORY_HANDLE:08X}",
                c.arg32(3)
            );
        }
        OK
    }

    /// 670: r3 = context id out (u32), r4 = DMA control, r5 = driver info, r6 = reports (u64
    /// out), r7 = memory handle, r8 = system mode.
    fn context_allocate(&self, c: &PpuContext) -> i32 {
        gcm::bring_up(0);
        self.bring_up(LOCAL_SIZE);
        let base = gcm::window();
        let control = gcm::control();
        let dma = control - DMA_CONTROL_PUT;
        if c.arg32(0) != 0 {
            guest::w32(c.arg32(0), CONTEXT_ID);
        }
        for (out, ea) in [(1, dma), (2, base + DRIVER_INFO), (3, base + REPORTS)] {
            if c.arg32(out) != 0 {
                guest::w64(c.arg32(out), u64::from(ea));
            }
        }
        eprintln!(
            "[sys_rsx] context_allocate -> id=0x{CONTEXT_ID:08X} dma_control=0x{dma:08X} (ctrl=0x{control:08X}) driver_info=0x{:08X} reports=0x{:08X} mode=0x{:X}",
            base + DRIVER_INFO,
            base + REPORTS,
            c.arg64(5)
        );
        OK
    }

    /// 674: r4 = packet, r5 to r8 = its arguments.
    fn context_attribute(&self, c: &PpuContext) -> i32 {
        let (packet, a3, a4, a5) = (c.arg32(1), c.arg64(2), c.arg64(3), c.arg64(4));
        match packet {
            // The FIFO: put, get (IO offsets).
            0x001 => {
                let (put, get) = (lo(a3), lo(a4));
                gcm::set_fifo(put, get);
                if verbose() {
                    eprintln!("[sys_rsx] FIFO put=0x{put:08X} get=0x{get:08X}");
                }
            }
            // A display buffer: id, width << 32 | height, pitch << 32 | offset.
            0x104 => gcm::set_display_buffer(lo(a3) & 0xFF, lo(a5), hi(a5), hi(a4), lo(a4)),
            _ => {
                let mut ignored = self.ignored.lock().unwrap_or_else(PoisonError::into_inner);
                // Bounded, against a program that makes packet ids up.
                if ignored.len() < 32 && ignored.insert(packet) {
                    eprintln!(
                        "[sys_rsx] context_attribute packet 0x{packet:03X} accepted (not emulated) a3=0x{a3:X} a4=0x{a4:X} a5=0x{a5:X}"
                    );
                }
            }
        }
        OK
    }
}

/// 672: r4 = IO offset, r5 = guest address, r6 = size. (`cellGcmMapEaIoAddress` takes the
/// address first and swaps them for the call.)
fn context_iomap(c: &PpuContext) -> i32 {
    let (io, ea, size) = (c.arg32(1), c.arg32(2), c.arg32(3));
    gcm::iomap(ea, io, size);
    if verbose() {
        eprintln!("[sys_rsx] iomap io=0x{io:08X} <- ea=0x{ea:08X} size=0x{size:X}");
    }
    OK
}

/// 675: r3 = address out (u64), r4 = second out (u64), r5 = device id.
fn device_map(c: &PpuContext) -> i32 {
    let device = c.arg64(2);
    if device != DEVICE_RSX {
        if verbose() {
            eprintln!("[sys_rsx] device_map(dev={device}) -> not present");
        }
        return EINVAL;
    }
    let at = gcm::window() + DEVICE;
    if c.arg32(0) != 0 {
        guest::w64(c.arg32(0), u64::from(at));
    }
    if c.arg32(1) != 0 {
        guest::w64(c.arg32(1), 0);
    }
    if verbose() {
        eprintln!("[sys_rsx] device_map(dev=8) -> 0x{at:08X}");
    }
    OK
}

#[allow(clippy::cast_possible_truncation, reason = "the low word")]
const fn lo(v: u64) -> u32 {
    v as u32
}

const fn hi(v: u64) -> u32 {
    lo(v >> 32)
}

/// cellGcmSys, whose state this drives, and the event queues.
#[cfg(not(test))]
mod gcm {
    pub use crate::lv2::event_queue::ffi::sys_event_queue_create_direct as create_queue;
    use crate::rsx::gcm::displays::Info;
    pub use crate::rsx::gcm::{
        driver_map as iomap, driver_unmap as iounmap, driver_up as bring_up, window,
    };
    pub use crate::rsx::walker::host::set_fifo;

    /// The control registers. The driver finds them 0x40 into what it is told.
    pub fn control() -> u32 {
        use crate::rsx::gcm::{Game, World};
        Game.control()
    }

    /// The driver has no result for a refused buffer; cellGcmSys logs it.
    pub fn set_display_buffer(id: u32, offset: u32, pitch: u32, width: u32, height: u32) {
        let d = Info {
            offset,
            pitch,
            width,
            height,
        };
        crate::rsx::gcm::set_display_buffer(id, d);
    }

    pub fn push(queue: u32, flags: u64) -> i32 {
        crate::lv2::event_queue::ffi::sys_event_queue_push_by_id(queue, 0, 0, flags, 0)
    }
}

/// `void rsx_raise_user_cmd(uint32_t arg)`: the FIFO walker reached a user command.
#[unsafe(no_mangle)]
pub extern "C" fn rsx_raise_user_cmd(arg: u32) {
    RSX.user_command(arg);
}

/// `void sys_rsx_init(lv2_syscall_table*)`: registers 666 to 677.
///
/// # Safety
/// `tbl` is the dispatch table.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sys_rsx_init(tbl: *mut Table) {
    macro_rules! handler {
        (|$c:ident| $body:expr) => {{
            unsafe extern "C" fn f(ctx: *mut PpuContext) -> i64 {
                // SAFETY: the dispatcher passes the calling thread's context.
                let $c = unsafe { &*ctx };
                ret($body)
            }
            f as Syscall
        }};
    }
    // Open and close, free, unmap and `sys_rsx_attribute` have nothing to do.
    let nothing = handler!(|_c| OK);
    let handlers = [
        nothing,
        nothing,
        handler!(|c| RSX.memory_allocate(c)),
        nothing,
        handler!(|c| RSX.context_allocate(c)),
        nothing,
        handler!(|c| context_iomap(c)),
        handler!(|c| {
            gcm::iounmap(c.arg32(1), c.arg32(2));
            OK
        }),
        handler!(|c| RSX.context_attribute(c)),
        handler!(|c| device_map(c)),
        nothing,
        nothing,
    ];
    // SAFETY: the caller's contract.
    let t = unsafe { &mut *tbl };
    for (n, f) in (666..).zip(handlers) {
        t.set(n, f);
    }
}

#[cfg(test)]
use tests::gcm;

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicBool;

    const WINDOW: u32 = 0x1000;
    const INFO: u32 = WINDOW + DRIVER_INFO;
    const OUT: u32 = 0x100;

    /// cellGcmSys as this file sees it: every call is recorded.
    pub mod gcm {
        use std::cell::{Cell, RefCell};

        #[derive(Debug, PartialEq, Eq, Clone, Copy)]
        pub enum Did {
            BringUp(u32),
            Map(u32, u32, u32),
            Unmap(u32, u32),
            Fifo(u32, u32),
            Display([u32; 5]),
            Push(u32, u64),
        }

        thread_local! {
            pub static DID: RefCell<Vec<Did>> = const { RefCell::new(Vec::new()) };
            pub static QUEUE: Cell<u32> = const { Cell::new(9) };
            pub static FULL: Cell<bool> = const { Cell::new(false) };
        }

        fn did(d: Did) {
            DID.with_borrow_mut(|v| v.push(d));
        }
        pub fn window() -> u32 {
            super::WINDOW
        }
        pub fn control() -> u32 {
            window() + 0x2000
        }
        pub fn bring_up(size: u32) -> u32 {
            did(Did::BringUp(size));
            0xC000_0000
        }
        pub fn iomap(ea: u32, io: u32, size: u32) {
            did(Did::Map(ea, io, size));
        }
        pub fn iounmap(io: u32, size: u32) {
            did(Did::Unmap(io, size));
        }
        pub fn set_fifo(put: u32, get: u32) {
            did(Did::Fifo(put, get));
        }
        pub fn set_display_buffer(id: u32, offset: u32, pitch: u32, w: u32, h: u32) {
            did(Did::Display([id, offset, pitch, w, h]));
        }
        pub fn create_queue(_key: u64, _size: i32) -> u32 {
            QUEUE.get()
        }
        pub fn push(queue: u32, flags: u64) -> i32 {
            did(Did::Push(queue, flags));
            -i32::from(FULL.get())
        }
    }
    use gcm::Did;

    fn args(a: &[u64]) -> PpuContext {
        let mut c = PpuContext::zeroed();
        c.gpr[3..3 + a.len()].copy_from_slice(a);
        c
    }

    fn did() -> Vec<Did> {
        gcm::DID.take()
    }

    #[test]
    fn the_driver_finds_its_version_its_queue_and_its_control_registers() {
        guest::reset();
        let d = Device::new();
        assert_eq!(d.memory_allocate(&args(&[0x100, 0x108, 0x0F90_0000])), OK);
        assert_eq!(guest::r32(0x100), MEMORY_HANDLE);
        assert_eq!(guest::r64(0x108), 0xC000_0000);
        let out = [0x110, 0x118, 0x120, 0x128, u64::from(MEMORY_HANDLE), 0x820];
        assert_eq!(d.context_allocate(&args(&out)), OK);
        assert_eq!(guest::r32(0x110), CONTEXT_ID);
        // The driver adds 0x40 to find put.
        assert_eq!(guest::r64(0x118) + 0x40, u64::from(gcm::control()));
        assert_eq!(guest::r64(0x120), u64::from(INFO));
        assert_eq!(guest::r64(0x128), u64::from(WINDOW + REPORTS));
        assert_eq!(guest::r32(INFO), 529);
        assert_eq!(guest::r32(INFO + info::HANDLER_QUEUE), 9);
        // The placeholder size of the second call did not replace the real one.
        assert_eq!(guest::r32(INFO + info::LOCAL_SIZE), 0x0F90_0000);
        assert_eq!(did(), [Did::BringUp(0x0F90_0000), Did::BringUp(0)]);
    }

    #[test]
    fn null_outs_are_left_alone() {
        guest::reset();
        let d = Device::new();
        assert_eq!(d.memory_allocate(&args(&[0, 0, 0x100])), OK);
        assert_eq!(d.context_allocate(&args(&[0, 0, 0, 0])), OK);
        assert_eq!(device_map(&args(&[0, 0, 8])), OK);
        assert!(guest::read(0, 0x40).iter().all(|&b| b == 0));
        assert_eq!(device_map(&args(&[u64::from(OUT), 0, 8])), OK);
        assert_eq!(guest::r64(OUT), u64::from(WINDOW + DEVICE));
        assert_eq!(device_map(&args(&[u64::from(OUT), 0, 9])), EINVAL);
    }

    #[test]
    fn a_user_command_reaches_the_handler_that_was_asked_for() {
        guest::reset();
        let d = Device::new();
        d.bring_up(0);
        d.user_command(0x11);
        assert_eq!(did(), [], "the program has no handler yet");
        assert_eq!(guest::r32(INFO + info::USER_COMMAND), 0x11);
        guest::w32(INFO + info::HANDLERS, 0x84);
        d.user_command(0x22);
        assert_eq!(guest::r32(INFO + info::USER_COMMAND), 0x22);
        assert_eq!(did(), [Did::Push(9, 0x80)]);
        // A full queue is reported, and the next one still goes out.
        gcm::FULL.set(true);
        d.user_command(0x33);
        gcm::FULL.set(false);
        d.user_command(0x44);
        assert_eq!(did(), [Did::Push(9, 0x80); 2]);
    }

    /// The C wrote the argument into the window, and logged a line, for every user command of
    /// every game that uses cellGcmSys.
    #[test]
    fn a_game_without_the_driver_is_left_alone() {
        guest::reset();
        let d = Device::new();
        guest::w32(INFO + info::HANDLERS, 0x80);
        d.user_command(0x55);
        assert_eq!(guest::r32(INFO + info::USER_COMMAND), 0);
        assert_eq!(
            (did(), d.user_commands.load(Ordering::Relaxed)),
            (vec![], 0)
        );
    }

    #[test]
    fn packets_are_unpacked_and_the_rest_accepted() {
        let d = Device::new();
        let packet = |p: u64, a: [u64; 3]| {
            assert_eq!(d.context_attribute(&args(&[0, p, a[0], a[1], a[2]])), OK);
        };
        packet(0x001, [0x1000, 0x0800, 0]);
        packet(0x104, [0x102, 1280 << 32 | 720, 5120 << 32 | 0x20_0000]);
        for p in 0x200..0x300 {
            packet(p, [1, 2, 3]);
        }
        assert_eq!(
            context_iomap(&args(&[0, 0x10_0000, 0x4000_0000, 0x20_0000])),
            OK
        );
        assert_eq!(
            did(),
            [
                Did::Fifo(0x1000, 0x0800),
                Did::Display([2, 0x20_0000, 5120, 1280, 720]),
                Did::Map(0x4000_0000, 0x10_0000, 0x20_0000),
            ]
        );
        assert_eq!(d.ignored.lock().unwrap().len(), 32);
    }

    /// The C set its flag before it filled the pages, so a second thread could read version 0,
    /// which libgcm takes for a failed init.
    #[test]
    fn a_second_thread_waits_for_the_pages() {
        let d = Device::new();
        let filled = AtomicBool::new(false);
        std::thread::scope(|s| {
            let (entered, wait) = std::sync::mpsc::channel();
            let (d, filled) = (&d, &filled);
            s.spawn(move || {
                d.pages.call_once(|| {
                    entered.send(()).unwrap();
                    std::thread::sleep(std::time::Duration::from_millis(30));
                    filled.store(true, Ordering::SeqCst);
                });
            });
            wait.recv().unwrap();
            d.bring_up(0);
            assert!(filled.load(Ordering::SeqCst));
        });
    }
}

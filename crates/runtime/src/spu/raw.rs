//! Raw SPUs: an SPU that the PPU drives with loads and stores, with no kernel in between.
//!
//! `sys_raw_spu_create` gives the process an SPU and a 1 MB window on it, at
//! [`BASE`]` + n * `[`STRIDE`]: the 256 KB local store first, the problem state registers from
//! 0x40000. The PPU loads a program into the local store, with the MFC's proxy commands or plain
//! stores, writes [`NPC`] and then 1 to [`RUN_CONTROL`], and talks to the program through the
//! mailboxes and signal registers.
//!
//! The local store is guest memory, not a copy: the PPU keeps writing it while the SPU runs, and
//! another SPU's DMA can reach it. The registers live here. Whoever serves the PPU's loads and
//! stores calls [`read`] and [`write`] for the registers, a 32-bit word at a time, and nothing for
//! the rest.
//!
//! A program runs as lifted code when its bytes are registered ([`programs`]), and in the
//! interpreter when they are not.
//!
//! Ported from ps3recomp's `runtime/spu/spu_raw.c` and `spu_intr.inc`, MIT, see CREDITS.md.
//! What differs from the C: the registers are not kept in guest memory, mailboxes outlive a
//! start and a stop as they do on the hardware, an unknown program is interpreted instead of
//! refused, and a plain outbound mailbox word raises no interrupt bit.

pub mod calls;
pub mod interrupts;
pub mod programs;

use std::ops::Range;
use std::sync::atomic::AtomicU32;
use std::sync::{Condvar, Mutex, MutexGuard, OnceLock, PoisonError};
use std::time::{Duration, Instant};

use super::channel::Channel;
use super::lifted_thread::{self, Context, Engine};
use super::ls::LS_SIZE;
use super::mfc::ctx::SpuCtx;
use crate::hle::guest;
use crate::lv2::cell::first;
use crate::lv2::spu_image::Image;

/// The first raw SPU's window.
pub const BASE: u32 = 0xE000_0000;
/// From one raw SPU's window to the next.
pub const STRIDE: u32 = 0x10_0000;
/// The most raw SPUs a process can have.
pub const COUNT: u32 = 5;
/// Where a window's registers start.
#[cfg(not(test))]
const REGISTERS: u32 = 0x4_0000;
const LS_MASK: u32 = LS_SIZE as u32 - 1;

// The problem state registers, from the start of a window.
pub const MFC_LSA: u32 = 0x4_3004;
pub const MFC_EAH: u32 = 0x4_3008;
pub const MFC_EAL: u32 = 0x4_300C;
/// The size in the high half, the tag in the low one.
pub const MFC_SIZE_TAG: u32 = 0x4_3010;
/// Written: the class and the command, which it starts. Read: whether the MFC took it.
pub const MFC_COMMAND: u32 = 0x4_3014;
pub const MFC_QUEUE_STATUS: u32 = 0x4_3104;
pub const PROXY_QUERY_TYPE: u32 = 0x4_3204;
pub const PROXY_QUERY_MASK: u32 = 0x4_321C;
pub const PROXY_TAG_STATUS: u32 = 0x4_322C;
pub const OUT_MAILBOX: u32 = 0x4_4004;
pub const IN_MAILBOX: u32 = 0x4_400C;
pub const MAILBOX_STATUS: u32 = 0x4_4014;
pub const RUN_CONTROL: u32 = 0x4_401C;
pub const STATUS: u32 = 0x4_4024;
pub const NPC: u32 = 0x4_4034;
pub const SIGNAL_1: u32 = 0x5_400C;
pub const SIGNAL_2: u32 = 0x5_C00C;

const STOPPED: u32 = 0;
const RUNNING: u32 = 1;
use super::run::{STOPPED_BY_HALT, STOPPED_BY_STOP};

/// Class 2 interrupts: a word in the interrupting mailbox, a stop-and-signal, a halt.
const INT_MAILBOX: u32 = 1;
const INT_STOP: u32 = 2;
const INT_HALT: u32 = 4;
const CLASSES: usize = 3;

/// The words an inbound mailbox has room for, as the PPU sees it. More are kept: a store can't be
/// refused, and a reader that loses one word of a message never finds its place again.
const IN_DEPTH: usize = 4;
/// The MFC's queue is empty, with its 16 places free.
const QUEUE_EMPTY: u32 = 0x8000_0010;
/// How long a stop waits for a program that reaches no channel.
const PATIENCE: Duration = Duration::from_secs(4);

/// `spu_group_id` of a raw SPU, which is in no thread group. No group gets this id.
pub const GROUP: u32 = 0xFFFF_FFFE;

struct Spu {
    ctx: Context,
    state: Mutex<State>,
    /// The program stopped.
    ended: Condvar,
}

#[derive(Default)]
struct State {
    used: bool,
    running: bool,
    /// The status register, while nothing runs.
    status: u32,
    npc: u32,
    /// The PPU wrote `npc` since the program last stopped.
    npc_written: bool,
    lsa: u32,
    ea_high: u32,
    ea_low: u32,
    size_tag: u32,
    query_type: u32,
    query_mask: u32,
    /// What proxy commands put in the local store since the last start.
    loaded: Vec<Range<u32>>,
    program: Option<programs::Found>,
    int_mask: [u32; CLASSES],
    int_status: [u32; CLASSES],
}

static SPUS: [OnceLock<Spu>; COUNT as usize] = [const { OnceLock::new() }; COUNT as usize];

impl Spu {
    fn state(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    const fn channel(&self, pick: Mailbox) -> *mut Channel {
        let ctx = self.ctx.ptr();
        // SAFETY: a live context; only the field's address is taken.
        unsafe {
            match pick {
                Mailbox::In => &raw mut (*ctx).ch_in_mbox,
                Mailbox::Out => &raw mut (*ctx).ch_out_mbox,
                Mailbox::Interrupt => &raw mut (*ctx).ch_out_intr_mbox,
            }
        }
    }

    fn waiting(&self, pick: Mailbox) -> usize {
        // SAFETY: a channel of a live context.
        unsafe { Channel::len(self.channel(pick)) }
    }

    /// Takes the oldest word and lets a program that waits for room go on; 0 when there is none.
    fn take(&self, pick: Mailbox) -> u32 {
        // SAFETY: a channel of a live context.
        let word = unsafe { Channel::pop(self.channel(pick)) };
        self.ctx.wake();
        word.unwrap_or(0)
    }
}

#[derive(Clone, Copy)]
enum Mailbox {
    In,
    Out,
    Interrupt,
}

/// The raw SPU with this number, if the process has made one.
fn created(n: u32) -> Option<&'static Spu> {
    SPUS.get(n as usize)?.get().filter(|s| s.state().used)
}

/// The SPU and register at `ea`.
const fn split(ea: u32) -> (u32, u32) {
    let at = ea.wrapping_sub(BASE);
    (at / STRIDE, at % STRIDE)
}

/// Sends the PPU's loads and stores of the registers here.
#[cfg(not(test))]
fn install() {
    crate::ppu::memory::install_raw_spus(crate::ppu::memory::RawSpus { read, write });
}

/// The host address of a window's local store.
#[cfg(not(test))]
fn window(n: u32) -> *mut u8 {
    crate::vm::base().wrapping_add((BASE + n * STRIDE) as usize)
}

#[cfg(test)]
fn window(n: u32) -> *mut u8 {
    static WINDOWS: [OnceLock<usize>; COUNT as usize] = [const { OnceLock::new() }; COUNT as usize];
    let at = WINDOWS[n as usize].get_or_init(|| {
        Box::leak(vec![0u128; LS_SIZE / 16].into_boxed_slice()).as_mut_ptr() as usize
    });
    *at as *mut u8
}

/// `sys_raw_spu_create`: the new SPU's number, or `None` when the process has them all.
///
/// The local store keeps what is in it.
pub fn create() -> Option<u32> {
    (0..COUNT).find(|&n| {
        let spu = SPUS[n as usize].get_or_init(|| Spu {
            ctx: Context::new(),
            state: Mutex::default(),
            ended: Condvar::new(),
        });
        let mut s = spu.state();
        // A destroyed SPU whose program did not stop is not free yet.
        if s.used || s.running {
            return false;
        }
        #[cfg(not(test))]
        {
            if crate::vm::vm_commit(BASE + n * STRIDE, REGISTERS) != 0 {
                return false;
            }
            install();
        }
        *s = State {
            used: true,
            ..State::default()
        };
        // SAFETY: nothing runs on the context.
        unsafe { spu.ctx.reset_as(window(n), n, GROUP) };
        drop(s);
        eprintln!(
            "[spu-raw] spu{n} created, window 0x{:08X}",
            BASE + n * STRIDE
        );
        true
    })
}

/// `sys_raw_spu_destroy`: stops the SPU and gives it back; false when there is none.
pub fn destroy(n: u32) -> bool {
    let Some(spu) = created(n) else {
        return false;
    };
    stop(n, spu);
    spu.state().used = false;
    true
}

/// Lays `image` into raw SPU `n`'s local store and sets its program counter to the entry; false
/// when there is no such SPU.
pub fn load(n: u32, image: &Image) -> bool {
    let Some(spu) = created(n) else {
        return false;
    };
    // SAFETY: the local store is 256 KB, and the PPU may write it whatever the SPU does.
    unsafe { spu.ctx.deploy(&image.segments) };
    let mut s = spu.state();
    s.loaded.extend(
        (image.segments.iter())
            .filter(|p| p.kind == 1 && p.size != 0)
            .map(|p| (p.ls & LS_MASK, p.size))
            .map(|(at, size)| at..at + size.min(LS_SIZE as u32 - at)),
    );
    (s.npc, s.npc_written) = (image.entry & LS_MASK & !3, true);
    true
}

/// The PPU loads the register at `ea`. Reading a mailbox takes the word out of it.
pub fn read(ea: u32) -> u32 {
    static UNKNOWN: AtomicU32 = AtomicU32::new(0);
    let (n, at) = split(ea);
    let Some(spu) = created(n) else {
        return 0;
    };
    match at {
        MAILBOX_STATUS => {
            let free = IN_DEPTH.saturating_sub(spu.waiting(Mailbox::In));
            let out = spu.waiting(Mailbox::Out);
            (spu.waiting(Mailbox::Interrupt) << 16 | free << 8 | out) as u32
        }
        OUT_MAILBOX => spu.take(Mailbox::Out),
        // A proxy command is done by the time its store returns.
        MFC_COMMAND => 0,
        MFC_QUEUE_STATUS => QUEUE_EMPTY,
        _ => {
            let s = spu.state();
            match at {
                STATUS if s.running => RUNNING,
                STATUS => s.status,
                RUN_CONTROL => u32::from(s.running),
                NPC => s.npc,
                MFC_LSA => s.lsa,
                MFC_EAH => s.ea_high,
                MFC_EAL => s.ea_low,
                MFC_SIZE_TAG => s.size_tag,
                PROXY_QUERY_TYPE => s.query_type,
                PROXY_QUERY_MASK | PROXY_TAG_STATUS => s.query_mask,
                _ => {
                    if first(&UNKNOWN, 16) {
                        eprintln!(
                            "[spu-raw] spu{n}: load of register 0x{at:05X}, which is not modelled"
                        );
                    }
                    0
                }
            }
        }
    }
}

/// The PPU stores `v` in the register at `ea`.
pub fn write(ea: u32, v: u32) {
    static UNKNOWN: AtomicU32 = AtomicU32::new(0);
    let (n, at) = split(ea);
    let Some(spu) = created(n) else {
        return;
    };
    match at {
        RUN_CONTROL if v == 1 => start(n, spu),
        RUN_CONTROL => stop(n, spu),
        MFC_COMMAND => proxy(n, spu, v),
        IN_MAILBOX => {
            // Under the lock, as a start sets the channels up again.
            let s = spu.state();
            // SAFETY: a channel of a live context.
            let kept = unsafe { Channel::push(spu.channel(Mailbox::In), v, usize::MAX) };
            drop(s);
            spu.ctx.wake();
            if !kept {
                eprintln!("[spu-raw] spu{n}: inbound mailbox word 0x{v:08X} lost, nobody reads it");
            }
        }
        SIGNAL_1 | SIGNAL_2 => {
            let s = spu.state();
            spu.ctx.signal(usize::from(at == SIGNAL_2), v, false);
            drop(s);
        }
        _ => {
            let mut s = spu.state();
            match at {
                NPC => (s.npc, s.npc_written) = (v & LS_MASK & !3, true),
                MFC_LSA => s.lsa = v,
                MFC_EAH => s.ea_high = v,
                MFC_EAL => s.ea_low = v,
                MFC_SIZE_TAG => s.size_tag = v,
                PROXY_QUERY_TYPE => s.query_type = v,
                PROXY_QUERY_MASK => s.query_mask = v,
                _ => {
                    if first(&UNKNOWN, 16) {
                        eprintln!(
                            "[spu-raw] spu{n}: store of 0x{v:08X} to register 0x{at:05X}, which is not modelled"
                        );
                    }
                }
            }
        }
    }
}

/// An MFC proxy command: DMA between guest memory and the local store at the PPU's request. Done
/// at once.
fn proxy(n: u32, spu: &'static Spu, command: u32) {
    let command = command & 0xFFFF;
    let mut s = spu.state();
    let at = s.lsa & LS_MASK;
    let size = (s.size_tag >> 16).min(LS_SIZE as u32 - at);
    let ea = s.ea_low;
    // SAFETY: in the local store's bounds, which its SPU and the PPU share.
    let ls = unsafe { spu.ctx.ls().add(at as usize) };
    match command & !0xF {
        // GET, with its fence, barrier and start forms.
        0x40 => {
            let bytes = guest::read(ea, size);
            // SAFETY: `size` bytes fit.
            unsafe { ls.copy_from_nonoverlapping(bytes.as_ptr(), bytes.len()) };
            let end = at + size;
            match s.loaded.iter_mut().find(|r| r.end == at) {
                Some(r) => r.end = end,
                None => s.loaded.push(at..end),
            }
        }
        // PUT and PUTR.
        0x20 | 0x30 => {
            let mut bytes = vec![0; size as usize];
            // SAFETY: as above.
            unsafe { ls.copy_to_nonoverlapping(bytes.as_mut_ptr(), bytes.len()) };
            guest::write(ea, &bytes);
        }
        // Barriers: every command before this one is done.
        0xC0 => {}
        _ => eprintln!("[spu-raw] spu{n}: MFC proxy command 0x{command:02X} is not modelled"),
    }
    drop(s);
    // GETS and PUTS start the SPU after the transfer.
    if matches!(command & !0xF, 0x20 | 0x40) && command & 8 != 0 {
        start(n, spu);
    }
}

/// Finds the program among what was loaded, the last load first.
fn identify(n: u32, loaded: &[Range<u32>]) -> Option<programs::Found> {
    loaded.iter().rev().find_map(|r| {
        // SAFETY: a range of the window's local store.
        let bytes = unsafe { std::slice::from_raw_parts(window(n).add(r.start as usize), r.len()) };
        let found = programs::find(bytes);
        eprintln!(
            "[spu-raw] spu{n}: LS 0x{:05X}..0x{:05X}, fingerprint 0x{:016X}: {}",
            r.start,
            r.end,
            programs::fingerprint(bytes, 0..0),
            found.as_ref().map_or("not registered", |f| &f.name)
        );
        found
    })
}

/// 1 to the run control register.
///
/// A new program, or one the PPU gave a new program counter, starts there with clear registers.
/// Otherwise the program goes on after the stop it signalled; lifted code doesn't say where that
/// was, so it starts again from its entry.
fn start(n: u32, spu: &'static Spu) {
    let mut s = spu.state();
    if s.running {
        return;
    }
    let loaded = std::mem::take(&mut s.loaded);
    let new = !loaded.is_empty();
    if new {
        s.program = identify(n, &loaded);
        if s.program.is_some() && lifted_thread::needs_own_store() {
            eprintln!(
                "[spu-raw] spu{n}: this build's lifted SPU code has SPU_LS_IN_CONTEXT, so the program is interpreted"
            );
            s.program = None;
        }
    }
    let goes_on = !new && !s.npc_written && s.program.is_none() && s.status != STOPPED;
    // Image -1: the interpreter never leaves for another program's lifted code.
    let (engine, image, name) = s
        .program
        .as_ref()
        .map_or((Engine::Interpret, -1, "interpreted"), |p| {
            (Engine::Entry(p.entry), p.image_id, p.name.as_str())
        });
    // SAFETY: nothing runs on the context, and the lock keeps other starts away.
    unsafe {
        if goes_on {
            spu.ctx.clear_stop();
        } else {
            spu.ctx.restart_as(window(n), n, GROUP);
            // The ABI's stack, at the top of the local store.
            (*spu.ctx.ptr()).gpr[1][0] = LS_SIZE as u32 - 0x10;
        }
        (*spu.ctx.ptr()).pc = s.npc;
        (*spu.ctx.ptr()).image_id = image;
    }
    if !goes_on {
        eprintln!("[spu-raw] spu{n} starts at 0x{:05X}: {name}", s.npc);
    }
    s.running = true;
    s.npc_written = false;
    drop(s);
    lifted_thread::block_on_empty_channels();
    let thread = std::thread::Builder::new()
        .name(format!("raw spu {n}"))
        // Lifted SPU code recurses on the host's stack.
        .stack_size(8 << 20)
        .spawn(move || run(spu, engine));
    if let Err(e) = thread {
        eprintln!("[spu-raw] spu{n}: no host thread: {e}");
        spu.state().running = false;
    }
}

/// The body of the host thread.
fn run(spu: &'static Spu, engine: Engine) {
    // SAFETY: `start` set the context up, and `running` keeps everyone else off it.
    let (status, code, pc) = unsafe {
        spu.ctx.execute(engine);
        let c = spu.ctx.ptr();
        ((*c).status, (*c).stop_code & 0x3FFF, (*c).pc)
    };
    let mut s = spu.state();
    s.running = false;
    if spu.ctx.stopping() {
        // By the PPU: no code, and no interrupt.
        s.status = STOPPED;
    } else {
        let (bit, interrupt) = if status == STOPPED_BY_HALT {
            (STOPPED_BY_HALT, INT_HALT)
        } else {
            (STOPPED_BY_STOP, INT_STOP)
        };
        s.status = code << 16 | bit;
        s.int_status[2] |= interrupt;
    }
    if s.program.is_none() && !s.npc_written {
        s.npc = pc & LS_MASK & !3;
    }
    drop(s);
    spu.ended.notify_all();
    interrupts::changed();
}

/// 0 to the run control register. The host thread has left when this returns: the PPU's next step
/// may be to load another program over this one.
fn stop(n: u32, spu: &Spu) {
    let mut s = spu.state();
    if !s.running {
        return;
    }
    spu.ctx.stop();
    let end = Instant::now() + PATIENCE;
    while s.running && Instant::now() < end {
        (s, _) = spu
            .ended
            .wait_timeout(s, Duration::from_millis(1))
            .unwrap_or_else(PoisonError::into_inner);
        spu.ctx.wake();
    }
    if s.running {
        eprintln!("[spu-raw] spu{n} did not stop: its program reaches no channel");
    }
}

/// Whether `ctx` is a raw SPU's. What it writes to its interrupting mailbox is for the PPU, not a
/// request to lv2.
///
/// # Safety
/// `ctx` is a live context.
#[must_use]
pub unsafe fn owns(ctx: *const SpuCtx) -> bool {
    // SAFETY: the caller's contract.
    unsafe { (*ctx).spu_group_id == GROUP }
}

/// Raw SPU `n` wrote its interrupting mailbox.
pub fn interrupting_word(n: u32) {
    if let Some(spu) = created(n) {
        spu.state().int_status[2] |= INT_MAILBOX;
        interrupts::changed();
    }
}

#[cfg(test)]
mod tests;

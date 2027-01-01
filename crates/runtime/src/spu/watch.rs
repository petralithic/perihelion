//! Following what SPUs do to memory, for finding out who wrote something: all off until an
//! environment variable or a title switches one on.
//!
//! - `APH_LINE_RING=<hex>[,<hex>]`: the last 512 changes to one or two guest lines, whoever made
//!   them (SPU atomics and DMA, coherent PPU stores), with time, author and content. Printed by
//!   [`aph_ring_dump`], which a stall watch calls: it shows the order of events behind a lost
//!   update, which no snapshot can.
//! - `SPU_LINEWATCH=<hex>`: a line for each atomic store to that guest line
//!   (`SPU_LINEWATCH_MAX`, 400).
//! - `SPU_LOCKGUARD=<hex>`: that word is a ticket lock (serving and next halfwords). Reports SPU
//!   stores that move either by anything but 0 or 1.
//! - `SPU_LS_WATCH=<hex>[,...]`: up to four local-store quadwords, read or written by any program.
//! - [`g_aph_watch_ea`]: a title sets the address a PPU thread waits on, and reads which SPU
//!   program wrote it, and when.

#![allow(non_upper_case_globals, reason = "the C names")]

use std::ffi::{c_char, c_int};
use std::sync::atomic::{AtomicI32, AtomicU32, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock, PoisonError};

use super::lockline::LINE;
use super::ls::LS_SIZE;
use super::mfc::{Diag, SpuCtx, guest};

const LS_MASK: u32 = LS_SIZE as u32 - 1;

/// A hex environment variable, `0x` or not.
fn hex(name: &str) -> Option<u32> {
    parse_hex(&std::env::var(name).ok()?)
}

fn parse_hex(v: &str) -> Option<u32> {
    let v = v.trim();
    let v = v
        .strip_prefix("0x")
        .or_else(|| v.strip_prefix("0X"))
        .unwrap_or(v);
    u32::from_str_radix(v, 16).ok()
}

struct Config {
    line: Option<u32>,
    line_max: u32,
    lock: Option<u32>,
}

fn config() -> &'static Config {
    static C: OnceLock<Config> = OnceLock::new();
    C.get_or_init(|| Config {
        line: hex("SPU_LINEWATCH").map(|a| a & !(LINE - 1)),
        line_max: std::env::var("SPU_LINEWATCH_MAX")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(400),
        lock: hex("SPU_LOCKGUARD"),
    })
}

/// Whether anything here follows guest lines just now.
#[inline]
pub fn lines_watched() -> bool {
    g_aph_ring_on.load(Ordering::Relaxed) != 0 || g_aph_watch_ea.load(Ordering::Relaxed) != 0
}

/// Before an SPU stores `[ea, ea + size)` from `src`: the lock guard.
///
/// # Safety
///
/// `src` is readable and the guest range committed, for `size` bytes.
#[cold]
pub unsafe fn before_store(ctx: *const SpuCtx, ea: u32, src: *const u8, size: u32, what: &str) {
    static N: AtomicU32 = AtomicU32::new(0);
    let Some(at) = config().lock else { return };
    if at < ea || u64::from(at) + 4 > u64::from(ea) + u64::from(size) {
        return;
    }
    // SAFETY: the caller's: the word lies in both ranges.
    let (old, new, image, pc) = unsafe {
        (
            ticket(guest().add(at as usize)),
            ticket(src.add((at - ea) as usize)),
            (*ctx).image_id,
            (*ctx).pc & LS_MASK,
        )
    };
    if (sound(old.0, new.0) && sound(old.1, new.1)) || !Diag::first(&N, 32) {
        return;
    }
    eprintln!(
        "[lockguard] {what} img={image} pc=0x{pc:05X} ea=0x{ea:08X} size={size}: {:04X}/{:04X} -> \
         {:04X}/{:04X}",
        old.0, old.1, new.0, new.1
    );
}

/// A ticket lock's halfword may stay or step by one.
const fn sound(old: u16, new: u16) -> bool {
    new.wrapping_sub(old) <= 1
}

/// # Safety
///
/// `p` is readable for four bytes.
unsafe fn ticket(p: *const u8) -> (u16, u16) {
    // SAFETY: the caller's.
    let w = u32::from_be_bytes(unsafe { p.cast::<[u8; 4]>().read_volatile() });
    ((w >> 16) as u16, w as u16)
}

/// After an SPU atomic stored a line.
///
/// # Safety
///
/// `ctx` is live and the line committed.
#[cold]
pub unsafe fn line_stored(ctx: *const SpuCtx, ea: u32, what: &str) {
    static N: AtomicU32 = AtomicU32::new(0);
    // SAFETY: the caller's.
    unsafe { title_watch(ctx, ea, LINE) };
    let c = config();
    if c.line != Some(ea) || !Diag::first(&N, c.line_max) {
        return;
    }
    // SAFETY: the caller's.
    let (words, image, spu, pc) = unsafe {
        let line = guest()
            .add(ea as usize)
            .cast::<[[u8; 4]; 32]>()
            .read_volatile();
        (
            (line.map(u32::from_be_bytes)),
            (*ctx).image_id,
            (*ctx).spu_id & 7,
            (*ctx).pc & LS_MASK,
        )
    };
    eprintln!(
        "[linewatch] {what} img={image} spu={spu} pc=0x{pc:05X} ea=0x{ea:08X} w0-3={:08X?} \
         w12-15={:08X?}",
        &words[..4],
        &words[12..16]
    );
}

/// The guest address a title waits on; 0 for none.
#[unsafe(no_mangle)]
pub static g_aph_watch_ea: AtomicU32 = AtomicU32::new(0);
/// The SPU program that last wrote it.
#[unsafe(no_mangle)]
pub static g_aph_watch_img: AtomicI32 = AtomicI32::new(-1);
/// When, by `ps3_qpc_us`.
#[unsafe(no_mangle)]
pub static g_aph_watch_t: AtomicU64 = AtomicU64::new(0);

/// An SPU wrote `[ea, ea + size)`.
///
/// # Safety
///
/// `ctx` is live.
#[inline]
pub unsafe fn title_watch(ctx: *const SpuCtx, ea: u32, size: u32) {
    let at = g_aph_watch_ea.load(Ordering::Relaxed);
    if at != 0 && at >= ea && at - ea < size {
        // SAFETY: the caller's.
        let image = unsafe { (*ctx).image_id };
        g_aph_watch_img.store(image, Ordering::Release);
        g_aph_watch_t.store(crate::clock::us(), Ordering::Relaxed);
    }
}

/// Whether the environment asks to follow guest lines (the ring, `SPU_LINEWATCH` or
/// `SPU_LOCKGUARD`): 0 or 1, or -1 until the first note reads it. The PPU loader's stores skip
/// their notes while it is 0.
#[unsafe(no_mangle)]
pub static g_aph_ring_on: AtomicI32 = AtomicI32::new(-1);

struct Event {
    at_us: u64,
    ea: u32,
    who: u32,
    pc: u32,
    op: u8,
    line: [u8; 64],
}

/// Every event so far is counted; the last [`Ring::KEPT`] are kept.
struct Ring {
    events: Vec<Event>,
    n: usize,
}

impl Ring {
    const KEPT: usize = 512;

    /// The kept events, newest first.
    fn newest(&self) -> impl Iterator<Item = &Event> {
        (self.n.saturating_sub(Self::KEPT)..self.n)
            .rev()
            .map(|i| &self.events[i % Self::KEPT])
    }

    fn push(&mut self, e: Event) {
        if self.events.len() < Self::KEPT {
            self.events.push(e);
        } else {
            self.events[self.n % Self::KEPT] = e;
        }
        self.n += 1;
    }
}

static RING: Mutex<Ring> = Mutex::new(Ring {
    events: Vec::new(),
    n: 0,
});

fn ring_lines() -> Option<[u32; 2]> {
    static LINES: OnceLock<Option<[u32; 2]>> = OnceLock::new();
    *LINES.get_or_init(|| {
        let lines = std::env::var("APH_LINE_RING").ok().and_then(|v| {
            let mut at = v.split(',').map_while(parse_hex).map(|a| a & !(LINE - 1));
            let a = at.next()?;
            Some([a, at.next().unwrap_or(a)])
        });
        let c = config();
        let on = lines.is_some() || c.line.is_some() || c.lock.is_some();
        g_aph_ring_on.store(c_int::from(on), Ordering::Relaxed);
        lines
    })
}

/// Notes `op` on `ea`'s line by `who`: `g` GETLLAR, `P` and `p` a PUTLLC that stored and one that
/// failed, `U` PUTLLUC, `D` a DMA PUT, `C` a PPU's conditional store, `V` its coherent store.
/// With `if_changed`, only when the line moved since its last entry (a polling GETLLAR).
pub fn ring_note(op: u8, who: u32, pc: u32, ea: u32, if_changed: bool) {
    let ea = ea & !(LINE - 1);
    if !ring_lines().is_some_and(|l| l.contains(&ea)) {
        return;
    }
    // SAFETY: a line some processor just used, so committed; a clock read.
    let (line, at_us) = unsafe {
        (
            guest().add(ea as usize).cast::<[u8; 64]>().read_volatile(),
            crate::clock::us(),
        )
    };
    let mut ring = RING.lock().unwrap_or_else(PoisonError::into_inner);
    if if_changed
        && ring
            .newest()
            .find(|e| e.ea == ea)
            .is_some_and(|e| e.line == line)
    {
        return;
    }
    ring.push(Event {
        at_us,
        ea,
        who,
        pc: pc & LS_MASK,
        op,
        line,
    });
}

/// `void aph_ring_note(char op, uint32_t id, uint32_t pc, uint32_t ea, int only_if_changed)`, for
/// the PPU loader.
#[unsafe(no_mangle)]
pub extern "C" fn aph_ring_note(op: c_char, id: u32, pc: u32, ea: u32, only_if_changed: c_int) {
    ring_note(op.to_ne_bytes()[0], id, pc, ea, only_if_changed != 0);
}

/// `void aph_ring_dump(void)`: prints the ring, oldest first.
#[unsafe(no_mangle)]
pub extern "C" fn aph_ring_dump() {
    let Some([a, b]) = ring_lines() else { return };
    let ring = RING.lock().unwrap_or_else(PoisonError::into_inner);
    let events: Vec<_> = ring.newest().collect();
    eprintln!(
        "[line-ring] {} events on {a:08X} / {b:08X}, the last {}:",
        ring.n,
        events.len()
    );
    for e in events.into_iter().rev() {
        let words: String = e
            .line
            .as_chunks::<4>()
            .0
            .iter()
            .map(|w| format!(" {:08X}", u32::from_be_bytes(*w)))
            .collect();
        eprintln!(
            "[line-ring] {} {} id={} pc=0x{:05X} {:08X}:{words}",
            e.at_us, e.op as char, e.who, e.pc, e.ea
        );
    }
}

/// How many local-store quadwords are watched; -1 until something reads the environment. Lifted
/// code's loads and stores check it inline.
#[unsafe(no_mangle)]
pub static g_spu_ls_watch_n: AtomicI32 = AtomicI32::new(-1);

/// The watched local-store quadwords.
pub fn ls_watched() -> &'static [u32] {
    static AT: OnceLock<Vec<u32>> = OnceLock::new();
    AT.get_or_init(|| {
        let at: Vec<u32> = std::env::var("SPU_LS_WATCH")
            .unwrap_or_default()
            .split([',', ' '])
            .filter_map(parse_hex)
            .map(|a| a & !0xF)
            .take(4)
            .collect();
        g_spu_ls_watch_n.store(at.len() as c_int, Ordering::Relaxed);
        at
    })
}

/// `void spu_ls_watch_slow(...)`: lifted code read or wrote the quadword at `lsa`.
///
/// # Safety
///
/// `p` is readable for 16 bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn spu_ls_watch_slow(
    lsa: u32,
    is_write: c_int,
    p: *const u8,
    pc: u32,
    lr: u32,
) {
    let at = lsa & LS_MASK & !0xF;
    if ls_watched().contains(&at) {
        // SAFETY: the caller's.
        let q = unsafe { p.cast::<[[u8; 4]; 4]>().read_unaligned() }.map(u32::from_be_bytes);
        eprintln!(
            "[spu-watch {} 0x{at:05X} pc=0x{pc:05X} lr=0x{lr:05X}] {:08X} {:08X} {:08X} {:08X}",
            if is_write != 0 { "WR" } else { "rd" },
            q[0],
            q[1],
            q[2],
            q[3]
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_ticket_lock_steps_by_one() {
        assert!(sound(5, 5) && sound(5, 6) && sound(0xFFFF, 0));
        assert!(!sound(6, 5) && !sound(5, 7));
    }

    #[test]
    fn the_ring_keeps_the_newest() {
        let mut r = Ring {
            events: Vec::new(),
            n: 0,
        };
        for i in 0..1000u32 {
            r.push(Event {
                at_us: 0,
                ea: i,
                who: 0,
                pc: 0,
                op: b'g',
                line: [0; 64],
            });
        }
        let ea: Vec<u32> = r.newest().map(|e| e.ea).collect();
        assert_eq!(ea, (488..1000).rev().collect::<Vec<_>>());
    }

    #[test]
    fn addresses_are_hex_with_or_without_a_prefix() {
        assert_eq!(parse_hex("0x1BE80"), Some(0x1_BE80));
        assert_eq!(parse_hex(" 1be80 "), Some(0x1_BE80));
        assert_eq!(parse_hex(""), None);
    }
}

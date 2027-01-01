//! What a polling GETLLAR costs the host.
//!
//! An SPU program with no work reads its queue lines again and again. On a console that uses up
//! an SPU nobody else wants; here every SPU is a host thread, and five or six of them polling
//! flat out starve the PPU. So a thread that keeps reading the same few lines, none of them
//! changed, spins a while, then yields, then sleeps until one of them is written, 160 us at most
//! (a millisecond on Windows), as not every write is announced. It is back at full speed the moment a line it reads has
//! changed. `SPU_IDLE_WAKE=0` sleeps for a time instead, 20 us growing to 160 (on Windows such a
//! sleep lasts half a millisecond), and `SPU_NO_IDLE_BACKOFF=1` turns all of this off.
//!
//! With cores to spare the spin is long (about 240 us), so hand-offs between SPUs, and from PPU
//! to SPU, take less than a microsecond. On a small host, or one with slow and fast cores, it is
//! short (3 us): the thread being waited for needs the core.

use std::cell::Cell;
use std::sync::OnceLock;
use std::time::Duration;

use super::coherency::{self, WATCHED};
use super::lockline::{self, Line};
use super::lost;
use super::ls::LS_SIZE;
use super::mfc::ctx::ls_word;
use super::mfc::{SpuCtx, guest};
use crate::cpu::ffi::{aph_short_spins, aph_spin_count};

/// The unchanged reads in a row after which a thread yields, and then sleeps.
#[derive(Clone, Copy)]
struct Steps {
    spin: u32,
    yields: u32,
}

/// `None`: switched off.
fn steps() -> Option<Steps> {
    static S: OnceLock<Option<Steps>> = OnceLock::new();
    *S.get_or_init(|| {
        if std::env::var("SPU_NO_IDLE_BACKOFF").is_ok_and(|v| !v.is_empty() && !v.starts_with('0'))
        {
            return None;
        }
        let cores = std::thread::available_parallelism().map_or(1, usize::from);
        Some(if cores >= 8 && aph_short_spins() == 0 {
            Steps {
                spin: aph_spin_count(20_000, 240_000),
                yields: 20_000,
            }
        } else {
            Steps {
                spin: aph_spin_count(256, 3_000),
                yields: 768,
            }
        })
    })
}

/// Whether to sleep until a line is written.
fn wakes() -> bool {
    static W: OnceLock<bool> = OnceLock::new();
    *W.get_or_init(|| std::env::var("SPU_IDLE_WAKE").map_or(true, |v| !v.starts_with('0')))
}

/// The last four lines this thread read, and how often in a row it found them unchanged.
struct Seen {
    lines: [Cell<(u32, u64)>; WATCHED],
    /// Which read was the last of each.
    at: [Cell<u32>; WATCHED],
    reads: Cell<u32>,
    next: Cell<u32>,
    idle: Cell<u32>,
}

impl Seen {
    const fn new() -> Self {
        Self {
            lines: [const { Cell::new((0, 0)) }; WATCHED],
            at: [const { Cell::new(0) }; WATCHED],
            reads: Cell::new(0),
            next: Cell::new(0),
            idle: Cell::new(0),
        }
    }

    /// Counts a read of `ea`. Returns the unchanged reads in a row, 0 if this one was not.
    fn read(&self, ea: u32, line: &Line) -> u32 {
        let h = hash(line);
        let now = self.reads.get().wrapping_add(1);
        self.reads.set(now);
        let idle = if let Some(i) = self.lines.iter().position(|l| l.get().0 == ea) {
            self.at[i].set(now);
            if self.lines[i].replace((ea, h)).1 == h {
                self.idle.get().wrapping_add(1)
            } else {
                0
            }
        } else {
            let n = self.next.get();
            self.lines[n as usize % WATCHED].set((ea, h));
            self.at[n as usize % WATCHED].set(now);
            self.next.set(n.wrapping_add(1));
            0
        };
        self.idle.set(idle);
        idle
    }

    /// The lines the loop reads now, with their hashes, and how many: those among its last 16
    /// reads. The others are left from before.
    fn live(&self) -> ([(u32, u64); WATCHED], usize) {
        let mut live = [(0, 0); WATCHED];
        let mut n = 0;
        for (l, at) in self.lines.iter().zip(&self.at) {
            if l.get().0 != 0 && self.reads.get().wrapping_sub(at.get()) < 16 {
                live[n] = l.get();
                n += 1;
            }
        }
        (live, n)
    }
}

thread_local! {
    static SEEN: Seen = const { Seen::new() };
}

/// Sleeps until one of the lines the loop reads is written. The last one read is reserved, and a
/// store there wakes the SPU anyway; several lines need a watch each.
fn sleep_until_written(ctx: *mut SpuCtx, seen: &Seen) {
    // For a write nobody announces: about as long as the timed sleep this replaces.
    const LIMIT: Duration = Duration::from_micros(if cfg!(windows) { 1000 } else { 160 });
    let (live, n) = seen.live();
    if n <= 1 {
        // SAFETY: the calling thread's own context.
        unsafe { lost::sleep_reserved(ctx, LIMIT) };
        return;
    }
    coherency::sleep_until_written(ctx, &live.map(|l| l.0)[..n], LIMIT, || {
        // SAFETY: lines this thread has read before.
        let line = |ea: u32| unsafe { lockline::load(guest().add(ea as usize)) };
        live[..n].iter().any(|&(ea, h)| hash(&line(ea)) != h)
    });
}

/// Four chains side by side, folded together, so that the multiplies overlap.
fn hash(line: &Line) -> u64 {
    const PRIME: u64 = 0x0100_0000_01B3;
    let mut h = [0xCBF2_9CE4_8422_2325u64, 1, 2, 3];
    for two in line.as_chunks::<2>().0 {
        let w = [
            two[0] as u64,
            (two[0] >> 64) as u64,
            two[1] as u64,
            (two[1] >> 64) as u64,
        ];
        for (h, w) in h.iter_mut().zip(w) {
            *h = (*h ^ w).wrapping_mul(PRIME);
            *h ^= *h >> 32;
        }
    }
    h.iter().fold(0, |a, &h| (a ^ h).wrapping_mul(PRIME))
}

/// Called after a GETLLAR of `ea` read `line`, with no lock held: it may sleep.
pub fn after_getllar(ctx: *mut SpuCtx, ea: u32, line: &Line) {
    let idle = SEEN.with(|s| s.read(ea, line));
    if idle == 0 {
        return;
    }
    let Some(s) = steps() else { return };
    // About 5 s, then every 3 minutes: it waits for something that isn't coming.
    if idle == 30_000 || (idle > 30_000 && idle.is_multiple_of(1 << 20)) {
        report(ctx, ea, line, idle);
    }
    match idle.checked_sub(s.spin) {
        None => std::hint::spin_loop(),
        Some(n) if n < s.yields => crate::platform::yield_now(),
        Some(_) if wakes() => SEEN.with(|seen| sleep_until_written(ctx, seen)),
        Some(n) => nap(Duration::from_micros(20 << ((n - s.yields) >> 9).min(3))),
    }
}

#[cfg(not(windows))]
pub(super) fn nap(d: Duration) {
    std::thread::sleep(d);
}

/// Windows' plain sleep is 1 to 2 ms, which every job hand-off would then wait. `std` uses a
/// high-resolution timer (Windows 10 1803); 50 us at most, as those overshoot.
#[cfg(windows)]
pub(super) fn nap(d: Duration) {
    std::thread::sleep(d.min(Duration::from_micros(50)));
}

/// Names a program that has polled unchanged lines for seconds, so that a job that hangs can be
/// told from the log. `SPU_IDLE_DUMP=1` adds its registers and the top of its local store.
#[cold]
fn report(ctx: *const SpuCtx, ea: u32, line: &Line, idle: u32) {
    // SAFETY: the calling thread's own context.
    let (gpr, image, pc, ls) = unsafe {
        (
            &(*ctx).gpr,
            (*ctx).image_id,
            (*ctx).pc,
            &*(*ctx).ls.cast::<[u8; LS_SIZE]>(),
        )
    };
    let mask = LS_SIZE as u32 - 1;
    let words: String = line[..2]
        .iter()
        .flat_map(|q| q.to_ne_bytes().as_chunks::<4>().0.to_vec())
        .map(|w| format!(" {:08X}", u32::from_be_bytes(w)))
        .collect();
    eprintln!(
        "[spu-idle] img={image} pc=0x{:05X} lr=0x{:05X} polling ea=0x{ea:08X} for {idle} polls; \
         line:{words}",
        pc & mask,
        gpr[0][0] & mask
    );
    if std::env::var_os("SPU_IDLE_DUMP").is_none() {
        return;
    }
    let regs: String = (3..12)
        .chain(80..90)
        .map(|r| format!(" r{r}={:08X}", gpr[r][0]))
        .collect();
    eprintln!("[spu-idle]   regs:{regs}");
    for at in (0x3_FE00..0x4_0000).step_by(0x40) {
        let row: String = (0..16)
            .map(|k| format!(" {:08X}", ls_word(ls, at + k * 4)))
            .collect();
        eprintln!("[spu-idle]   LS {at:05X}:{row}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn idle_counts_unchanged_reads_of_a_few_lines() {
        let (a, mut b) = ([7u128; 8], [9u128; 8]);
        let s = Seen::new();
        assert_eq!((s.read(0x1000, &a), s.read(0x2000, &b)), (0, 0));
        // Two lines in turn, neither changing, count as one idle loop.
        assert_eq!((s.read(0x1000, &a), s.read(0x2000, &b)), (1, 2));
        b[7] ^= 1 << 127;
        assert_eq!((s.read(0x1000, &a), s.read(0x2000, &b)), (3, 0));
        // A fifth line pushes the oldest out: a walk over many lines is work, not idling.
        for ea in [0x3000, 0x4000, 0x5000] {
            assert_eq!(s.read(ea, &a), 0);
        }
        assert_eq!(s.read(0x1000, &a), 0);
    }

    #[test]
    fn only_the_lines_of_this_loop_are_watched() {
        let a = [7u128; 8];
        let s = Seen::new();
        let eas = |s: &Seen| {
            let (live, n) = s.live();
            live[..n].iter().map(|l| l.0).collect::<Vec<_>>()
        };
        for _ in 0..20 {
            s.read(0x1000, &a);
        }
        assert_eq!(eas(&s), [0x1000]);
        for _ in 0..20 {
            s.read(0x2000, &a);
            s.read(0x3000, &a);
        }
        assert_eq!(eas(&s), [0x2000, 0x3000]);
    }

    #[test]
    fn every_byte_of_the_line_counts() {
        let zero = hash(&[0; 8]);
        for bit in (0..1024).step_by(8) {
            let mut l = [0u128; 8];
            l[bit / 128] |= 1 << (bit % 128);
            assert_ne!(hash(&l), zero, "byte {}", bit / 8);
        }
    }
}

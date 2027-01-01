//! SPURS queues: the task queue's and the lock-free queue's 128-byte line, the queue size
//! query, and the Edge zlib inflater that a lock-free queue of 32-byte elements feeds.
//!
//! Sony Edge's zlib inflater runs as a SPURS task fed through an ANY2ANY `CellSpursLFQueue`;
//! the ANY2ANY protocol isn't modelled, so the task would never get work and every caller would
//! block on the completion event flag. Instead each element is inflated at push time and
//! completed as the task does: decrement the work counter, and at zero set the flag bits.
//!
//! Ported from ps3recomp's `libs/spurs/cellSpurs.c`, MIT, see CREDITS.md.

use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::atomic::{AtomicI32, AtomicU32, Ordering};
use std::sync::{LazyLock, Mutex, PoisonError};

use flate2::{Decompress, FlushDecompress, Status};

use super::{TASK_ALIGN, TASK_INVAL, TASK_NULL, env_on, event_flag, first, guest};

/// Writes the 128-byte big-endian line both queue kinds share, and clears the buffer.
///
/// W3 at +0x0C is the ring modulus the consumer reduces indices by (the empty test is
/// (W1 - W0) mod 2*W3 and the slot index mod W3); zero would make the queue look empty for
/// good. Direction and init are NOT at +0x24/+0x2C: that 16-byte group is the consumer's ring
/// of blocked task ids, which it shifts wholesale.
fn init_line(q: u32, buf: u32, size: u32, depth: u32, owner: u32) {
    guest::fill(q, 0, 128);
    guest::st32(q + 0x0C, depth);
    guest::st32(q + 0x10, size);
    guest::st32(q + 0x14, depth);
    guest::st64(q + 0x18, u64::from(buf));
    guest::st64(q + 0x70, u64::from(owner));
    guest::fill(buf, 0, size.saturating_mul(depth));
}

static INIT_LOGS: AtomicU32 = AtomicU32::new(0);

#[allow(clippy::too_many_arguments, reason = "the firmware call")]
pub fn _cellSpursQueueInitialize(
    _spurs: u32,
    ts: u32,
    q: u32,
    buf: u32,
    size: u32,
    depth: u32,
    dir: u32,
) -> i32 {
    if q == 0 || buf == 0 {
        return TASK_NULL;
    }
    if size == 0 || depth == 0 {
        return TASK_INVAL;
    }
    init_line(q, buf, size, depth, ts);
    if first(&INIT_LOGS, 8) {
        println!(
            "[cellSpurs] _QueueInitialize(taskset=0x{ts:08X} q=0x{q:08X} buf=0x{buf:08X} size={size} depth={depth} dir={dir})"
        );
    }
    0
}

pub fn cellSpursQueueClear(q: u32) -> i32 {
    static N: AtomicU32 = AtomicU32::new(0);
    if first(&N, 8) {
        println!("[cellSpurs] QueueClear(q=0x{q:08X})");
    }
    0
}

/// The entries in the queue: W0 (+0x00) the pop index, W1 (+0x04) the push index, both
/// normalised (~v marks an operation in progress) and running modulo 2 * W3 (+0x0C, the depth).
pub fn cellSpursQueueSize(q: u32, size: u32) -> i32 {
    if q == 0 || size == 0 {
        return TASK_NULL;
    }
    if q & 0x7F != 0 {
        return TASK_ALIGN;
    }
    let norm = |v: i32| if v < 0 { !v } else { v };
    let pop = norm(guest::r32(q) as i32);
    let push = norm(guest::r32(q + 4) as i32);
    let modulus = guest::r32(q + 0x0C) as i32;
    if modulus <= 0 {
        return TASK_INVAL;
    }
    let n = if pop > push {
        push.wrapping_sub(pop).wrapping_add(2 * modulus)
    } else {
        push.wrapping_sub(pop)
    } as u32;
    guest::st32(size, n);
    static N: AtomicU32 = AtomicU32::new(0);
    let k = N.fetch_add(1, Ordering::Relaxed);
    if k < 8 || (n != 0 && k < 64) {
        println!("[cellSpurs] QueueSize(q=0x{q:08X}) -> {n} (pop={pop} push={push} mod={modulus})");
    }
    0
}

/// No push is modelled for the task queue: which ring slot an element belongs in has never
/// been observed.
pub fn cellSpursQueuePushBody(q: u32, data: u32, blocking: u32) -> i32 {
    static N: AtomicU32 = AtomicU32::new(0);
    if first(&N, 8) {
        println!(
            "[cellSpurs] QueuePushBody(q=0x{q:08X} data=0x{data:08X} blocking={blocking}) -- not modelled"
        );
    }
    0
}

pub fn cellSpursQueueAttachLv2EventQueue(q: u32) -> i32 {
    static N: AtomicU32 = AtomicU32::new(0);
    if first(&N, 8) {
        println!("[cellSpurs] QueueAttachLv2EventQueue(q=0x{q:08X})");
    }
    0
}

/// The direction each lock-free queue was made with, by its address. The queue's line has no
/// known place for it ([`init_line`]).
static LF_DIRECTIONS: LazyLock<Mutex<HashMap<u32, u32>>> = LazyLock::new(Mutex::default);

/// The direction of the lock-free queue at `q`; `None` when none was made there.
pub fn lf_direction(q: u32) -> Option<u32> {
    LF_DIRECTIONS
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .get(&q)
        .copied()
}

#[allow(clippy::too_many_arguments, reason = "the firmware call")]
pub fn _cellSpursLFQueueInitialize(
    owner: u32,
    q: u32,
    buf: u32,
    size: u32,
    depth: u32,
    dir: u32,
) -> i32 {
    if q == 0 || buf == 0 {
        return TASK_NULL;
    }
    if size == 0 || depth == 0 {
        return TASK_INVAL;
    }
    init_line(q, buf, size, depth, owner);
    LF_DIRECTIONS
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .insert(q, dir);
    if first(&INIT_LOGS, 8) {
        println!(
            "[cellSpurs] _LFQueueInitialize(owner=0x{owner:08X} q=0x{q:08X} buf=0x{buf:08X} size={size} depth={depth} dir={dir})"
        );
    }
    0
}

pub fn cellSpursLFQueueAttachLv2EventQueue(q: u32) -> i32 {
    static N: AtomicU32 = AtomicU32::new(0);
    if first(&N, 8) {
        println!("[cellSpurs] LFQueueAttachLv2EventQueue(q=0x{q:08X})");
    }
    0
}

pub fn cellSpursLFQueueDetachLv2EventQueue(_q: u32) -> i32 {
    0
}

// ---- Edge zlib --------------------------------------------------------------------------

/// One Edge zlib element (32 bytes).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Element {
    src: u32,
    dst: u32,
    csz: u32,
    max: u32,
    /// The work counter (the low 2 bits aren't its).
    cnt: u32,
    /// Bit 0 of the counter's word: the bytes are deflated, not stored.
    deflated: bool,
    flag: u32,
    bits: u16,
    /// Bytes of the segment's output to drop before and after the `max` the caller wants: a
    /// window into one segment (head + max + tail = its full size, 64 KB at most). Early titles
    /// (Tools of Destruction, Quest for Booty) never write these, so they can hold anything:
    /// [`process`] tells by the segment's size.
    head: u32,
    tail: u32,
}

impl Element {
    fn read(b: u32) -> Self {
        let w6 = guest::r32(b + 0x18);
        Self {
            src: guest::r32(b),
            dst: guest::r32(b + 4),
            csz: guest::r32(b + 8),
            max: guest::r32(b + 0x0C),
            cnt: guest::r32(b + 0x10) & !3,
            deflated: guest::r32(b + 0x10) & 1 != 0,
            flag: guest::r32(b + 0x14),
            bits: (w6 >> 16) as u16,
            head: w6 & 0xFFFF,
            tail: guest::r32(b + 0x1C) >> 16,
        }
    }
}

const WINDOW: usize = 0x1_0000;

thread_local! {
    /// Per thread: pushes run inline and concurrently.
    static INFLATE: RefCell<(Decompress, Vec<u8>)> = RefCell::new((Decompress::new(false), Vec::new()));
}

/// Raw-inflates `input` into `out`: (bytes written, ok). Ok when the stream ended or `out`
/// filled.
fn inflate(z: &mut Decompress, input: &[u8], out: &mut [u8]) -> (usize, bool) {
    z.reset(false);
    let r = z.decompress(input, out, FlushDecompress::Finish);
    let got = z.total_out() as usize;
    let ok = matches!(r, Ok(Status::StreamEnd)) || (r.is_ok() && got == out.len());
    (got, ok)
}

/// Inflates one element into guest memory: (bytes written, inflated rather than copied).
fn process(e: &Element, input: &[u8]) -> (u32, bool) {
    INFLATE.with(|s| {
        let (z, win) = &mut *s.borrow_mut();
        let max = e.max as usize;
        // Stored bytes can unpack by chance. Without the mark they are tried all the same when
        // the sizes differ: not every title is known to set it.
        if !e.deflated && input.len() == max {
            guest::write(e.dst, input);
            return (e.max, false);
        }
        if e.head != 0 || e.tail != 0 {
            // Each is a guest word: their sum may not fit one.
            let total = [e.head, e.max, e.tail]
                .iter()
                .fold(0usize, |t, &n| t.saturating_add(n as usize));
            win.resize(WINDOW, 0);
            let (got, ok) = inflate(z, input, win);
            // One that unpacks to, or is, just what the caller wants has nothing to drop, so head
            // and tail were left over from something else.
            if got != total && input.len() != total {
                if ok && got == max {
                    guest::write(e.dst, &win[..max]);
                    return (e.max, true);
                }
                if input.len() == max {
                    guest::write(e.dst, input);
                    return (e.max, true);
                }
            }
            if total > WINDOW {
                return (0, false);
            }
            let head = e.head as usize;
            let mut out = 0;
            if got > head {
                let k = (got - head).min(max);
                guest::write(e.dst, &win[head..head + k]);
                out = k as u32;
            }
            // Stored bytes can read as a short stream (03 00 is an empty one): the sizes tell.
            let stored = got < total && input.len() == total;
            if !stored && (ok || out == e.max) {
                return (out, true);
            }
            // A stored (uncompressed) segment does not inflate: its bytes are the data.
            if input.len() >= total {
                guest::write(e.dst, &input[head..head + max]);
                static N: AtomicU32 = AtomicU32::new(0);
                if first(&N, 8) {
                    eprintln!("[edgezlib] stored segment slice: copied {max} bytes at +0x{head:X} to 0x{:08X}", e.dst);
                }
                return (e.max, true);
            }
            (out, false)
        } else {
            // SAFETY: the destination is guest memory the element hands over; `input` is a
            // copy or a disjoint guest range (see push), so the two slices don't alias.
            let dst = unsafe { guest::slice_mut(e.dst, e.max) };
            let (got, ok) = inflate(z, input, dst);
            let stored = got < max && input.len() == max;
            if ok && !stored {
                return (got as u32, true);
            }
            static N: AtomicU32 = AtomicU32::new(0);
            if !stored && first(&N, 8) {
                eprintln!("[edgezlib] inflate failed: in={} out={got}", input.len());
            }
            if input.len() <= max {
                dst[..input.len()].copy_from_slice(input);
                return (e.csz, false);
            }
            (got as u32, false)
        }
    })
}

/// Completes an element as the SPU task does.
fn complete(e: &Element) {
    if e.cnt != 0 {
        if guest::dec32(e.cnt) == 0 && e.flag != 0 {
            event_flag::cellSpursEventFlagSet(e.flag, e.bits);
        }
    } else if e.flag != 0 {
        event_flag::cellSpursEventFlagSet(e.flag, e.bits);
    }
}

static SEQ: AtomicI32 = AtomicI32::new(0);

pub fn _cellSpursLFQueuePushBody(q: u32, b: u32, _blocking: u32) -> i32 {
    let size = guest::r32(q + 0x10);
    let n = SEQ.fetch_add(1, Ordering::Relaxed) + 1;
    if size != 32 {
        if n < 16 {
            println!(
                "[cellSpurs] _LFQueuePushBody q=0x{q:08X} size={size} -- unknown element type, dropped"
            );
        }
        return 0;
    }
    let e = Element::read(b);
    // Inflate straight from the guest input unless it overlaps the output.
    let overlaps = e.src < e.dst.wrapping_add(e.max) && e.dst < e.src.wrapping_add(e.csz);
    let copy;
    let input: &[u8] = if overlaps {
        copy = guest::bytes(e.src, e.csz);
        &copy
    } else {
        // SAFETY: guest memory; disjoint from the output range, and no Rust writer to it lives.
        unsafe { guest::slice(e.src, e.csz) }
    };
    let (out, inflated) = process(&e, input);
    if env_on("APH_LFQ_TRACE") || (!inflated && n < 32) {
        println!(
            "[edgezlib] #{n} csz={} dst=0x{:08X} max={} head=0x{:X} tail=0x{:X} -> {} out={out} cnt@0x{:08X} flag=0x{:08X} bits=0x{:04X}",
            e.csz,
            e.dst,
            e.max,
            e.head,
            e.tail,
            if inflated { "inflate" } else { "STORED/copy" },
            e.cnt,
            e.flag,
            e.bits
        );
    }
    complete(&e);
    0
}

#[cfg(test)]
mod tests {
    use super::*;
    use flate2::{Compress, Compression, FlushCompress};

    fn deflate(data: &[u8]) -> Vec<u8> {
        let mut c = Compress::new(Compression::default(), false);
        let mut out = vec![0; data.len() + 64];
        c.compress(data, &mut out, FlushCompress::Finish)
            .expect("deflate");
        out.truncate(c.total_out() as usize);
        out
    }

    fn element(b: u32, e: &Element) {
        guest::st32(b, e.src);
        guest::st32(b + 4, e.dst);
        guest::st32(b + 8, e.csz);
        guest::st32(b + 0x0C, e.max);
        guest::st32(b + 0x10, e.cnt | u32::from(e.deflated));
        guest::st32(b + 0x14, e.flag);
        guest::st32(b + 0x18, (u32::from(e.bits) << 16) | e.head);
        guest::st32(b + 0x1C, e.tail << 16);
    }

    #[test]
    fn inflates_and_counts_down() {
        guest::reset();
        let data: Vec<u8> = (0..4000u32).map(|i| (i * 7 % 251) as u8).collect();
        let z = deflate(&data);
        guest::write(0x1_0000, &z);
        let (q, b, cnt) = (0x2000, 0x2100, 0x2200);
        assert_eq!(_cellSpursLFQueueInitialize(0, q, 0x3000, 32, 4, 0), 0);
        guest::st32(cnt, 2);
        let e = Element {
            src: 0x1_0000,
            dst: 0x4_0000,
            csz: z.len() as u32,
            max: 4000,
            cnt,
            ..Element::default()
        };
        element(b, &e);
        assert_eq!(_cellSpursLFQueuePushBody(q, b, 1), 0);
        assert_eq!(guest::bytes(0x4_0000, 4000), data);
        assert_eq!(guest::r32(cnt), 1);
    }

    #[test]
    fn windowed_slice_and_stored_fallback() {
        guest::reset();
        let data: Vec<u8> = (0..3000u32).map(|i| (i % 13) as u8).collect();
        let z = deflate(&data);
        guest::write(0x1_0000, &z);
        let e = Element {
            src: 0x1_0000,
            dst: 0x4_0000,
            csz: z.len() as u32,
            max: 1000,
            head: 1000,
            tail: 1000,
            ..Element::default()
        };
        assert_eq!(process(&e, &guest::bytes(e.src, e.csz)), (1000, true));
        assert_eq!(guest::bytes(0x4_0000, 1000), data[1000..2000]);
        // Not deflate at all: the stored bytes are the data.
        let e = Element { csz: 3000, ..e };
        assert_eq!(process(&e, &data), (1000, true));
        // Stored bytes that begin as an empty stream does.
        let mut short = data;
        short[..2].copy_from_slice(&[3, 0]);
        guest::fill(0x4_0000, 0xEE, 1000);
        assert_eq!(process(&e, &short), (1000, true));
        assert_eq!(guest::bytes(0x4_0000, 1000), short[1000..2000]);
        let whole = Element {
            max: 3000,
            head: 0,
            tail: 0,
            ..e
        };
        assert_eq!(process(&whole, &short), (3000, false));
        assert_eq!(guest::bytes(0x4_0000, 3000), short);
        // More than a segment, however its size is split up.
        let huge = Element {
            head: 1,
            max: u32::MAX,
            tail: 0,
            ..e
        };
        assert_eq!(process(&huge, &short), (0, false));
    }

    /// Quest for Booty's elements: whole segments, with leftovers where head and tail are. One it
    /// logged had a tail of 0x40AB, and nothing was written.
    #[test]
    fn leftovers_for_head_and_tail_drop_nothing() {
        guest::reset();
        let data: Vec<u8> = (0..3000u32).map(|i| (i * 7 % 251) as u8).collect();
        let z = deflate(&data);
        for (head, tail) in [(0, 0x40AB), (0xFFFF, 0xFFFF), (5, 0), (2000, 9)] {
            for input in [&z, &data] {
                guest::fill(0x4_0000, 0xEE, 3001);
                let e = Element {
                    src: 0x1_0000,
                    dst: 0x4_0000,
                    csz: input.len() as u32,
                    max: 3000,
                    head,
                    tail,
                    ..Element::default()
                };
                let inflated = input.len() != 3000;
                assert_eq!(process(&e, input), (3000, inflated), "{head:#X} {tail:#X}");
                assert_eq!(guest::bytes(0x4_0000, 3000), data);
                assert_eq!(guest::bytes(0x4_0000 + 3000, 1), [0xEE]);
            }
        }
    }

    /// A deflate stream exactly as long as the bytes it unpacks to.
    #[test]
    fn stored_bytes_that_would_unpack_are_copied() {
        guest::reset();
        let bytes = (1..=40u8)
            .flat_map(|distinct| (3..=6).map(move |more| (distinct, more)))
            .map(|(distinct, more)| {
                let mut data: Vec<u8> = (0..distinct).map(|i| 200 + i).collect();
                data.extend(vec![199 + distinct; more]);
                (data.len(), deflate(&data))
            })
            .find(|(len, z)| z.len() == *len)
            .expect("one is as long as its data")
            .1;
        let len = bytes.len() as u32;
        let mut e = Element {
            src: 0x1_0000,
            dst: 0x4_0000,
            csz: len,
            max: len,
            ..Element::default()
        };
        assert_eq!(process(&e, &bytes), (len, false));
        assert_eq!(guest::bytes(0x4_0000, len), bytes);
        e.deflated = true;
        assert_eq!(process(&e, &bytes), (len, true));
        assert_ne!(guest::bytes(0x4_0000, len), bytes);
    }

    #[test]
    fn queue_size_wraps_the_ring() {
        guest::reset();
        let q = 0x2000;
        guest::st32(q + 0x0C, 4);
        guest::st32(q, 6);
        guest::st32(q + 4, !1u32); // push 1, in progress
        assert_eq!(cellSpursQueueSize(q, 0x2100), 0);
        assert_eq!(guest::r32(0x2100), 3);
        assert_eq!(cellSpursQueueSize(q + 4, 0x2100), TASK_ALIGN);
    }
}

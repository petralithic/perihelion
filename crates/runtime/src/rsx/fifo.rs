//! The RSX walker's FIFO decode for its commonest case: a run of plain method packets.
//!
//! The drain pass ([`super::walker::drain`]) decodes one command header a trip: the jump, call,
//! return and flip forms, semaphores, references and reports, IO-offset lookups for the
//! packet's first and last word, then the draw engine's method handler. Almost every header of a
//! frame is a plain subchannel-0 method packet whose words go straight to the register file.
//! [`plain_run`] walks those packets back to back inside one contiguous span of the ring and
//! stops at the first word that needs the full decode, which then goes on as before.

use super::dispatch::Dispatch;

/// The FIFO's last-headers ring (`s_tr_off`, `s_tr_w`, `s_tr_i`, in `walker::drain::Regs`, read when
/// a bad branch is reported), kept as the drain pass keeps it.
#[repr(C)]
pub struct Trace {
    /// `u32[TRACE_N]`: the IO offset of each header.
    pub off: *mut u32,
    /// `u32[TRACE_N]`: the header word.
    pub word: *mut u32,
    /// The running index (`s_tr_i`).
    pub i: *mut u32,
}

/// `GCM_TRACE_N`.
pub const TRACE_N: u32 = 64;

/// What a run did: the drain pass folds it into its own state.
#[repr(C)]
#[derive(Default, Debug, PartialEq, Eq)]
pub struct Run {
    /// Bytes of the span the run consumed (headers and data).
    pub bytes: u32,
    /// Headers decoded (each costs the drain pass one word of its budget).
    pub headers: u32,
    /// The offset of the last header within the span.
    pub last: u32,
    /// Methods, draws and clears, for `rsx_stats_add`.
    pub methods: u32,
    pub draws: u32,
    pub clears: u32,
}

/// What [`plain_run`] makes of a header word: `Some((method, count, incrementing))` for a
/// plain subchannel-0 method packet the draw engine takes whole (as the drain pass's fast path
/// does), `Some((0, 0, true))` for a NOP, `None` for anything else.
fn plain(w: u32) -> Option<(u32, u32, bool)> {
    if w == 0 {
        return Some((0, 0, true));
    }
    let ty = w >> 29;
    // Type 0 (incrementing) or 2 (non-incrementing); the low two bits clear (not a jump or a
    // call), subchannel 0. RET (0x00020000) has a count of 0, which stops the run below.
    if (ty != 0 && ty != 2) || w & 3 != 0 || (w >> 13) & 7 != 0 {
        return None;
    }
    let count = (w >> 18) & 0x7FF;
    let method = w & 0x1FFC;
    let incrementing = ty == 0;
    // Semaphores (offset, acquire, release), which the drain pass may hold.
    if count == 0 || matches!(method, 0x64 | 0x68 | 0x6C) {
        return None;
    }
    // The C fast path's exclusions (PK_HAS): reference, report DMA, report, the
    // semaphore/flip-wait block at 0x1D6C..=0x1D74, and nothing past the 3D class's methods.
    let last = method + if incrementing { (count - 1) * 4 } else { 0 };
    let has = |lo: u32, hi: u32| method <= hi && last >= lo;
    let hit = has(0x50, 0x50) || has(0x1A8, 0x1A8) || has(0x1800, 0x1800) || has(0x1D6C, 0x1D74);
    (last <= 0x1FFC && !hit).then_some((method, count, incrementing))
}

/// Walks the plain method packets at the start of `span` (the ring from the walker's `get`,
/// one contiguous guest range, big-endian), at most `max_headers` of them, into `dispatch`,
/// recording each header in `trace` at IO offset `io + its offset`. Stops before the first
/// word that is not a plain packet or a NOP, or a packet that runs past the span.
///
/// # Safety
///
/// `trace`'s pointers point to the C ring (`TRACE_N` words each) and its index.
pub unsafe fn plain_run(
    span: &[u8],
    io: u32,
    max_headers: u32,
    dispatch: &mut Dispatch,
    trace: &Trace,
) -> Run {
    let mut r = Run::default();
    let mut at = 0usize;
    // The header through `first_chunk`: one bounds check and one load. Indexing its four
    // bytes apart (after `at + 4 <= len`, which LLVM cannot carry over a possibly wrapping
    // add) compiled to four compares and branches, four byte loads, three ORs and a REV.
    while r.headers < max_headers {
        let Some(hw) = span.get(at..).and_then(<[u8]>::first_chunk::<4>) else {
            break;
        };
        let w = u32::from_be_bytes(*hw);
        let Some((method, count, incrementing)) = plain(w) else {
            break;
        };
        let data = at + 4;
        let end = data + count as usize * 4;
        if end > span.len() {
            break;
        }
        // SAFETY: the caller's ring and index (fn contract).
        // The index read once: the two stores before its update may alias it, so the
        // compiler loaded it twice.
        unsafe {
            let i = *trace.i;
            let k = (i % TRACE_N) as usize;
            *trace.off.add(k) = io.wrapping_add(at as u32);
            *trace.word.add(k) = w;
            *trace.i = i.wrapping_add(1);
        }
        if count != 0 {
            let words = span[data..end].as_chunks::<4>().0;
            dispatch.methods(method, words, incrementing);
            r.methods += count;
            // Each word of a non-incrementing packet writes its one method again.
            let last = method + if incrementing { (count - 1) * 4 } else { 0 };
            let per = if incrementing { 1 } else { count };
            let has = |m| u32::from(method <= m && last >= m) * per;
            r.draws += has(0x1814) + has(0x1824);
            r.clears += has(0x1D94);
        }
        r.last = at as u32;
        r.headers += 1;
        at = end;
    }
    r.bytes = at as u32;
    r
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rsx::dispatch::tests::{dispatch, file};

    #[test]
    fn what_a_run_takes() {
        assert_eq!(plain(0), Some((0, 0, true)));
        assert_eq!(plain((2 << 18) | 0x1A00), Some((0x1A00, 2, true)));
        // Type 2 (0x4000_0000), count 3 (3 << 18).
        assert_eq!(plain(0x400C_1F00), Some((0x1F00, 3, false)));
        assert_eq!(plain(0x0002_0000), None, "RET");
        assert_eq!(plain(0x2000_1000), None, "old-style JUMP");
        assert_eq!(plain(0x0000_1001), None, "JUMP");
        assert_eq!(plain(0x0000_1002), None, "CALL");
        assert_eq!(plain(0xFEAD_0001), None, "flip word");
        assert_eq!(plain((1 << 18) | (1 << 13) | 0x100), None, "subchannel 1");
        assert_eq!(plain((1 << 18) | 0x50), None, "SET_REFERENCE");
        assert_eq!(plain((1 << 18) | 0x68), None, "semaphore acquire");
        assert_eq!(plain((4 << 18) | 0x1A0), None, "runs over the report DMA");
        assert_eq!(plain((1 << 18) | 0x1800), None, "report");
        assert_eq!(plain((2 << 18) | 0x1D70), None, "flip-wait block");
        assert_eq!(plain((2 << 18) | 0x1FFC), None, "past 0x1FFC");
        assert_eq!(plain(0x4008_1814), Some((0x1814, 2, false)));
    }

    #[test]
    fn a_run_stops_where_the_c_loop_must_take_over() {
        let mut f = file();
        let mut d = dispatch(&mut f);
        // Two texture words, a NOP, two draw batches (non-incrementing), then a JUMP: stop.
        let (tex2, draw2, jump) = (0x0008_1A00, 0x4008_1814, 0x0000_1001);
        let words: [u32; 9] = [tex2, 0x11, 0x22, 0, draw2, 1, 2, jump, 0x33];
        let span: Vec<u8> = words.iter().flat_map(|w| w.to_be_bytes()).collect();
        let (mut off, mut tw, mut ti) = ([0u32; 64], [0u32; 64], 0u32);
        let trace = Trace {
            off: off.as_mut_ptr(),
            word: tw.as_mut_ptr(),
            i: &mut ti,
        };
        // SAFETY: the trace arrays above.
        let r = unsafe { plain_run(&span, 0x1000, 100, &mut d, &trace) };
        let got = (r.bytes, r.headers, r.last, r.methods, r.draws, r.clears);
        assert_eq!(got, (28, 3, 16, 4, 2, 0));
        assert_eq!((ti, tw[2]), (3, words[4]));
        assert_eq!(off[..3], [0x1000, 0x100C, 0x1010]);
        assert_eq!(f.head.regs[0x1A00 >> 2..][..2], [0x11, 0x22]);
        // The header budget, and a packet that runs past the span.
        let r = unsafe { plain_run(&span, 0, 1, &mut d, &trace) };
        assert_eq!((r.bytes, r.headers), (12, 1));
        let r = unsafe { plain_run(&span[..8], 0, 9, &mut d, &trace) };
        assert_eq!((r.bytes, r.headers), (0, 0));
    }
}

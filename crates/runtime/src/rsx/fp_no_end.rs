//! Fragment program walks that find no END (`RSX_ENG_STATS=1`).
//!
//! The draw engine sizes a fragment program by walking it for its END bit, up to a fixed
//! window. A walk that reads the whole window and finds none gets the engine's built-in program
//! pair without saying so, which is how a wrongly decoded program address shows up: the draw
//! reads zeroed guest memory. The engine reports each such walk here; the first eight print
//! their register and first words, and the count prints with the draw stats.
//!
//! Ported from RACiT (HighDrexler/RACiT f46d2ef, MIT, Copyright (c) 2026 HighDrexler).

use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

/// How many walks print their register and first words.
const LOGGED: u32 = 8;

static WALKS: AtomicU64 = AtomicU64::new(0);
static LOGGED_SO_FAR: AtomicU32 = AtomicU32::new(0);

/// One program word as the RSX stores it: big-endian with its 16-bit halves swapped
/// (`rsx_fp_read_word` in `rsx_fp_decompiler.c`).
pub const fn word(b: [u8; 4]) -> u32 {
    u32::from_be_bytes(b).rotate_left(16)
}

/// The log line for a walk with no END in `window` bytes.
pub fn line(window: u32, reg: u32, loc: u32, off: u32, words: [u32; 4]) -> String {
    format!(
        "[rsx engine] fragment program with no end in {window} bytes: register {reg:08X} \
         (location {loc} offset {off:08X}), first words {:08X} {:08X} {:08X} {:08X}",
        words[0], words[1], words[2], words[3]
    )
}

/// Counts one walk; `Some(line)` for the first [`LOGGED`].
pub fn note(window: u32, reg: u32, loc: u32, off: u32, first: Option<[u8; 16]>) -> Option<String> {
    WALKS.fetch_add(1, Ordering::Relaxed);
    let first = first?;
    if LOGGED_SO_FAR.fetch_add(1, Ordering::Relaxed) >= LOGGED {
        return None;
    }
    let w = |i: usize| word([first[i], first[i + 1], first[i + 2], first[i + 3]]);
    Some(line(window, reg, loc, off, [w(0), w(4), w(8), w(12)]))
}

/// The walks since the last call, and resets the count.
pub fn take() -> u64 {
    WALKS.swap(0, Ordering::Relaxed)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn word_swaps_halves() {
        assert_eq!(word([0x12, 0x34, 0x56, 0x78]), 0x5678_1234);
    }

    #[test]
    fn counts_and_logs_the_first_eight() {
        let first = [0u8; 16];
        let logged = (0..10)
            .filter(|_| note(0x1_0000, 0x81F0_C102, 1, 0x01F0_C100, Some(first)).is_some())
            .count();
        assert_eq!(logged, LOGGED as usize);
        assert!(take() >= 10);
        assert_eq!(
            line(0x1_0000, 0x81F0_C102, 1, 0x01F0_C100, [0, 1, 2, 3]),
            "[rsx engine] fragment program with no end in 65536 bytes: register 81F0C102 \
             (location 1 offset 01F0C100), first words 00000000 00000001 00000002 00000003"
        );
    }
}

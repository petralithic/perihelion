//! What the walker did last, for the log when it meets a word it cannot take.
//!
//! Kept and printed only then: a title's front end takes some 100,000 JUMPs a minute, and
//! printing them changes what it does.

use super::ring::World;
use crate::rsx::fifo::TRACE_N;
use crate::rsx::walker::drain::Regs;

const LEN: usize = 128;

/// The last times the walker or `put` went somewhere else.
pub struct Trail {
    ring: [(u8, u32, u32, u32); LEN],
    n: usize,
    branches: u32,
    dumps: u32,
}

impl Trail {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            ring: [(0, 0, 0, 0); LEN],
            n: 0,
            branches: 0,
            dumps: 0,
        }
    }

    /// `kind` is J(UMP), C(ALL), N(ested CALL), R(ETURN), P (`put` moved), G (the title wrote
    /// `get`) or S (the driver set both).
    pub const fn push(&mut self, kind: u8, from: u32, to: u32, put: u32) {
        self.ring[self.n % LEN] = (kind, from, to, put);
        self.n = self.n.wrapping_add(1);
    }

    /// A JUMP or CALL to IO space nothing is mapped at. Taking it would lose the walker for good:
    /// it could never reach `put` again, and a title that waits for a reference would wait forever
    /// (Tokyo Jungle).
    #[cold]
    pub fn bad_branch(&mut self, kind: &str, to: u32, word: u32) {
        self.branches += 1;
        if self.branches <= 8 {
            eprintln!(
                "[cellGcmSys] FIFO {kind} to unmapped IO 0x{to:08X} (word 0x{word:08X}) -- not taken, drain stops here"
            );
        }
        if self.branches > 3 {
            return;
        }
        for k in (1..=self.n.min(LEN)).rev() {
            let (kind, from, to, put) = self.ring[(self.n - k) % LEN];
            let what = if kind == b'P' { "get" } else { "put" };
            eprintln!(
                "[FIFOCF] {} {from:08X} -> {to:08X} ({what}={put:08X})",
                kind as char
            );
        }
    }

    /// The headers read last and the words around `get`. Data taken for commands is nearly always
    /// a wrong count a few words back.
    #[cold]
    pub fn dump(&mut self, w: &impl World, r: &Regs, get: u32) {
        self.dumps += 1;
        if self.dumps > 3 {
            return;
        }
        let i = r.tr_i.get();
        for k in (0..TRACE_N).map(|t| (i.wrapping_add(t) % TRACE_N) as usize) {
            let (off, word) = (r.tr_off[k].get(), r.tr_w[k].get());
            if word != 0 {
                eprintln!(
                    "[FIFOSTEP] io={off:08X} w={word:08X}  type={} method=0x{:04X} count={}",
                    word >> 29,
                    word & 0x1FFC,
                    word >> 18 & 0x7FF
                );
            }
        }
        for k in -20..=2 {
            let io = get.wrapping_add_signed(k * 4);
            if let Some(ea) = w.ea(io) {
                let mark = if k == 0 { "   <-- bad word" } else { "" };
                eprintln!("[FIFODUMP] {k:+3} io={io:08X} w={:08X}{mark}", w.r32(ea));
            }
        }
    }
}

impl Default for Trail {
    fn default() -> Self {
        Self::new()
    }
}

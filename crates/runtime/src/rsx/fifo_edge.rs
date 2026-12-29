//! The RSX walker at put's edge: the title's side block at the end of a frame, and finding
//! put's block after a bad JUMP.
//!
//! At the end of a frame the title:
//!
//! 1. finds the RSX idle at F (get == put, the end of a main buffer), builds a small block
//!    whose last word E is a JUMP back to F, writes a JUMP to the block at F, and sets put = E;
//! 2. waits until get == put;
//! 3. sets put past F, restores the word at F, and reuses the block's memory for the next
//!    frame's job records.
//!
//! The RSX follows the JUMP at E within microseconds. A walker held up for longer (a busy
//! computer) finds put in the next frame and a job record at E, decodes data as commands,
//! resyncs, and the title waits seconds, or forever, for labels it never gets (a player's Krell
//! Canyon freeze, 2026-12-02).
//!
//! - [`Side`]: the JUMP back is read when the walker reaches E, before the get that lets the
//!   title go on is published, and that copy is followed on resuming.
//! - [`leads_to`]: at the end of the ring put never goes back to F. The title writes a JUMP to the
//!   ring's start over the JUMP back, builds the next side block there and waits for get to reach
//!   its end. That JUMP is good; the kept one would run the old frame at F again, resync, and
//!   leave the title a few frames a second for the rest of the run.
//! - [`Jumps`]: the targets of the last 64 JUMPs, kept apart from the loop's 128-entry
//!   control-flow ring, which one frame's CALL/RETURN pairs fill many times over in a
//!   draw-heavy level. A resync looks here for the JUMP into put's block.
//!
//! Ported from RACiT (HighDrexler/RACiT 7cb88e1, 334785a and 23039ae, MIT, Copyright (c) 2026
//! HighDrexler).

use std::sync::Mutex;

use super::walker::{Word, decode};

/// How far below put a block may start (`GCM_RESYNC_BLOCK_BYTES`).
pub const BLOCK_BYTES: u32 = 0x10000;
const JUMPS: usize = 64;

/// Whether the commands at `from` run straight on to `put`: the block a JUMP to `from` enters is
/// the one put is in now. `word` reads the word at an IO offset, `None` when it is unmapped.
pub fn leads_to(from: u32, put: u32, mut word: impl FnMut(u32) -> Option<u32>) -> bool {
    if from > put || put - from > BLOCK_BYTES {
        return false;
    }
    let mut at = from;
    while at < put {
        let len = match word(at).map(decode) {
            Some(Word::Methods { count, .. }) => 4 + count * 4,
            // Comes back here.
            Some(Word::Call(_)) => 4,
            _ => return false,
        };
        at = at.saturating_add(len);
    }
    at == put
}

/// The targets of the last JUMPs the walker took.
pub struct Jumps {
    to: [u32; JUMPS],
    n: usize,
}

impl Jumps {
    pub const fn new() -> Self {
        Self {
            to: [0; JUMPS],
            n: 0,
        }
    }

    pub const fn push(&mut self, to: u32) {
        self.to[self.n % JUMPS] = to;
        self.n = self.n.wrapping_add(1);
    }

    /// Where the block `put` sits in starts: the most recent JUMP target at or a little before
    /// `put`, or `None`.
    pub fn block_start_for(&self, put: u32) -> Option<u32> {
        (1..=self.n.min(JUMPS))
            .map(|t| self.to[(self.n - t) % JUMPS])
            .find(|&to| to <= put && put - to <= BLOCK_BYTES)
    }
}

impl Default for Jumps {
    fn default() -> Self {
        Self::new()
    }
}

/// The JUMP history. Only the walker thread touches it (under the FIFO lock), so the lock is
/// never contended.
static JUMPS_TAKEN: Mutex<Jumps> = Mutex::new(Jumps::new());

pub fn jumps() -> std::sync::MutexGuard<'static, Jumps> {
    JUMPS_TAKEN
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// Where the walker last caught up with put, and the side block it is in.
#[derive(Default)]
pub struct Side {
    /// Where the last pass caught up with put.
    caught_up: Option<u32>,
    /// F: the JUMP at that edge led to where the walker is.
    from: Option<u32>,
    /// E, and the JUMP back to F read there.
    end: Option<(u32, u32)>,
    /// This pass has looked at the block's end.
    noted: bool,
    reused: u32,
}

impl Side {
    pub const fn new() -> Self {
        Self {
            caught_up: None,
            from: None,
            end: None,
            noted: false,
            reused: 0,
        }
    }

    /// A pass starts at `get`: whether its first word is the one the last pass caught up at.
    pub fn pass_starts(&mut self, get: u32) -> bool {
        self.noted = false;
        self.caught_up.take() == Some(get)
    }

    /// Whether this pass still has to look at the end of the block it walked.
    pub const fn unnoted(&self) -> bool {
        !self.noted
    }

    /// The walker reached put at `end`, where the word is `word`. Called before a get of `end`
    /// is published: later the title may have reused the block.
    pub fn note(&mut self, end: u32, word: u32) {
        self.noted = true;
        let back = match decode(word) {
            Word::Jump(to) => self.from == Some(to),
            _ => false,
        };
        self.end = back.then_some((end, word));
    }

    /// The pass ended at `put`.
    pub fn caught_up(&mut self, put: u32) {
        self.caught_up = Some(put);
        if self.end.is_some_and(|(e, _)| e != put) {
            self.end = None;
        }
    }

    /// The JUMP back to follow when a pass resumes at `off`, the end of a side block.
    pub fn back(&self, off: u32) -> Option<u32> {
        self.end.filter(|&(e, _)| e == off).map(|(_, w)| w)
    }

    /// The walker took the JUMP at `off`; `at_edge`: it is the word the last pass caught up at.
    pub fn jumped(&mut self, off: u32, at_edge: bool) {
        self.from = at_edge.then_some(off);
    }

    /// The word at `off` was no longer the JUMP back: the log line, for the first 24.
    pub fn log_reused(&mut self, off: u32, now: u32, kept: u32, put: u32) -> Option<String> {
        self.reused = self.reused.saturating_add(1);
        (self.reused <= 24).then(|| {
            format!(
                "[cellGcmSys] side block end 0x{off:08X} reused before the walker was back: \
                 0x{now:08X}, was 0x{kept:08X} (put 0x{put:08X}), JUMP back taken [{}]",
                self.reused
            )
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_puts_block_past_a_frame_of_calls() {
        let mut j = Jumps::new();
        j.push(0x0003_C780);
        for k in 0..63 {
            j.push(0x0100_0000 + k * 0x2_0000);
        }
        assert_eq!(j.block_start_for(0x0003_C7E8), Some(0x0003_C780));
        j.push(0x0200_0000);
        assert_eq!(j.block_start_for(0x0003_C7E8), None, "64 back, no further");
        assert_eq!(j.block_start_for(0x0200_0100), Some(0x0200_0000));
    }

    #[test]
    fn a_block_leads_to_put_only_through_whole_commands() {
        let two = (2 << 18) | 0x280;
        let block = [two, 1, 2, 0x0004_0002, 0, 0x2000_0100, 0x1234_5678];
        let word = |io: u32| block.get((io.checked_sub(0x40)? / 4) as usize).copied();
        assert!(leads_to(0x40, 0x40, word), "an empty block");
        assert!(leads_to(0x40, 0x54, word), "a packet, a CALL and a NOP");
        assert!(!leads_to(0x40, 0x48, word), "put inside a packet");
        assert!(!leads_to(0x40, 0x58, word), "a JUMP on the way");
        assert!(!leads_to(0x44, 0x40, word), "put behind");
        assert!(!leads_to(0x80, 0x90, word), "unmapped");
        assert!(!leads_to(0x40, 0x44 + BLOCK_BYTES, word), "too far");
    }

    #[test]
    fn keeps_only_a_jump_back_to_where_the_block_was_entered() {
        let mut s = Side::new();
        s.caught_up(0x100);
        assert!(s.pass_starts(0x100));
        assert!(!s.pass_starts(0x100), "only the pass's first word");
        s.jumped(0x100, true);
        s.note(0x340, 0x2000_0100);
        assert_eq!(s.back(0x340), Some(0x2000_0100));
        s.note(0x340, 0x2000_0200);
        assert_eq!(s.back(0x340), None, "a JUMP elsewhere");
        s.jumped(0x100, false);
        s.note(0x340, 0x2000_0100);
        assert_eq!(s.back(0x340), None, "not entered from the edge");
    }
}

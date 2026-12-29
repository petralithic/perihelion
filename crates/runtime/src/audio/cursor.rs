//! The play cursor on a port the game fills by SPU PUT: which finished block plays next.
//!
//! The game writes blocks in order and the output clears each one it reads, so a finished block
//! is an unread one. The cursor moves past unfinished blocks only when the game's writer is
//! ahead of it. The first time a port has a finished block, that's just the cursor lining up
//! with where the game started writing, before anything has played. Only later moves are jumps
//! (a gap in the sound), so the two are told apart here.

/// What the cursor does on one port.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Step {
    /// The cursor's block is finished: play it.
    Ready,
    /// No block is finished: the game is late.
    Late,
    /// Move the cursor `n` blocks ahead to the first finished one.
    /// `jump` is false for the first alignment after the port starts.
    Skip { n: u32, jump: bool },
}

/// Bit `i` of `done` is set when block `i` of `blocks` (at most 32) is finished; `cur` is the
/// cursor's block. `synced` says whether this port has played or aligned before, and becomes true
/// once a finished block is found.
pub fn step(done: u32, blocks: u32, cur: u32, synced: &mut bool) -> Step {
    debug_assert!(blocks <= 32 && cur < blocks);
    // The ring from the cursor on.
    let ring = u64::from(done) & ((1 << blocks) - 1);
    let ahead = ring >> cur | ring << (blocks - cur);
    if ahead == 0 {
        return Step::Late;
    }
    let jump = std::mem::replace(synced, true);
    match ahead.trailing_zeros() {
        0 => Step::Ready,
        n => Step::Skip { n, jump },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn first_alignment_is_not_a_jump() {
        let mut synced = false;
        // The game started writing at block 3 of 8.
        assert_eq!(
            step(0b1_1000, 8, 0, &mut synced),
            Step::Skip { n: 3, jump: false }
        );
        assert!(synced);
        // Later, the writer is ahead of the cursor again: a real jump.
        assert_eq!(
            step(0b100_0000, 8, 4, &mut synced),
            Step::Skip { n: 2, jump: true }
        );
    }

    #[test]
    fn ready_and_late() {
        let mut synced = false;
        assert_eq!(step(0, 8, 2, &mut synced), Step::Late);
        assert!(!synced, "nothing finished yet: still not synced");
        assert_eq!(step(0b100, 8, 2, &mut synced), Step::Ready);
        assert!(synced);
    }

    #[test]
    fn every_ring_wraps() {
        for blocks in [8, 16, 32] {
            for cur in 0..blocks {
                for at in 0..blocks {
                    let mut synced = true;
                    let want = match (at + blocks - cur) % blocks {
                        0 => Step::Ready,
                        n => Step::Skip { n, jump: true },
                    };
                    assert_eq!(step(1 << at, blocks, cur, &mut synced), want);
                }
            }
        }
    }
}

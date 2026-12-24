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

/// `done[i]` is nonzero when block `i` is finished; `cur` is the cursor's block. `synced` says
/// whether this port has played or aligned before, and becomes true once a finished block is found.
pub fn step(done: &[u8], cur: usize, synced: &mut bool) -> Step {
    let n = done.len();
    if n == 0 || cur >= n {
        return Step::Ready;
    }
    let Some(d) = (0..n).find(|&d| done[(cur + d) % n] != 0) else {
        return Step::Late;
    };
    let first = !*synced;
    *synced = true;
    if d == 0 {
        Step::Ready
    } else {
        Step::Skip {
            n: d as u32,
            jump: !first,
        }
    }
}

pub mod ffi {
    //! The C side, for `libs/audio/cellAudio.c`'s `audio_game_late`.
    use super::{Step, step};

    /// `int ps3_audio_cursor_step(const volatile uint8_t* done, uint32_t nblock, uint32_t cur,
    /// uint8_t* synced)`: 0 ready, -1 late, otherwise the blocks to skip, negated past -1
    /// (`-(n + 1)`) when that's the first alignment rather than a jump.
    ///
    /// # Safety
    /// `done` points at `nblock` readable bytes and `synced` at one writable byte.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn ps3_audio_cursor_step(
        done: *const u8,
        nblock: u32,
        cur: u32,
        synced: *mut u8,
    ) -> i32 {
        // The game writes `done` from SPU threads while this reads it: read each byte once,
        // volatile, into a local copy (the C array is `volatile u8`).
        let n = nblock.min(32) as usize;
        let mut local = [0u8; 32];
        for (i, b) in local[..n].iter_mut().enumerate() {
            *b = unsafe { done.add(i).read_volatile() };
        }
        let mut s = unsafe { *synced != 0 };
        let r = step(&local[..n], cur as usize, &mut s);
        unsafe { *synced = s as u8 };
        // When the game hands its blocks over: the output's reserve follows how far apart.
        let bits = local[..n]
            .iter()
            .enumerate()
            .fold(0, |bits, (i, &b)| bits | u32::from(b != 0) << i);
        crate::audio::cadence::saw(done as usize, bits);
        match r {
            Step::Ready => 0,
            Step::Late => -1,
            Step::Skip { n, jump: true } => n as i32,
            Step::Skip { n, jump: false } => -(n as i32 + 1),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn first_alignment_is_not_a_jump() {
        let mut synced = false;
        // The game started writing at block 3 of 8.
        let done = [0, 0, 0, 1, 1, 0, 0, 0];
        assert_eq!(
            step(&done, 0, &mut synced),
            Step::Skip { n: 3, jump: false }
        );
        assert!(synced);
        // Later, the writer is ahead of the cursor again: a real jump.
        let done = [0, 0, 0, 0, 0, 0, 1, 0];
        assert_eq!(step(&done, 4, &mut synced), Step::Skip { n: 2, jump: true });
    }

    #[test]
    fn ready_and_late() {
        let mut synced = false;
        assert_eq!(step(&[0; 8], 2, &mut synced), Step::Late);
        assert!(!synced, "nothing finished yet: still not synced");
        let done = [0, 0, 1, 0, 0, 0, 0, 0];
        assert_eq!(step(&done, 2, &mut synced), Step::Ready);
        assert!(synced);
    }

    #[test]
    fn wraps_around_the_ring() {
        let mut synced = true;
        let done = [1, 0, 0, 0, 0, 0, 0, 0];
        assert_eq!(step(&done, 6, &mut synced), Step::Skip { n: 2, jump: true });
    }

    #[test]
    fn ffi_codes() {
        let done = [0u8, 0, 1, 0];
        let mut synced = 0u8;
        let r = unsafe { ffi::ps3_audio_cursor_step(done.as_ptr(), 4, 0, &mut synced) };
        assert_eq!((r, synced), (-3, 1));
        let r = unsafe { ffi::ps3_audio_cursor_step(done.as_ptr(), 4, 0, &mut synced) };
        assert_eq!(r, 2);
        let none = [0u8; 4];
        assert_eq!(
            unsafe { ffi::ps3_audio_cursor_step(none.as_ptr(), 4, 1, &mut synced) },
            -1
        );
        let r = unsafe { ffi::ps3_audio_cursor_step(done.as_ptr(), 4, 2, &mut synced) };
        assert_eq!(r, 0);
    }
}

//! Index lists the backend keeps for a frame.
//!
//! A game that culls on its SPUs writes its index lists anew each frame, but then draws each in
//! several passes: four of five bytes of indices in a heavy frame are of a list that was drawn
//! before in it. So a list goes to the backend with a name the first time, and after that the
//! name is enough, for as long as the write watch sees no write to it.
//!
//! A name is good for one frame, and the backend lets its lists go when it sees a name of the next.
//! A list counts as sent when a draw with it is issued, not when it is named: a draw can still be
//! dropped in between.

use crate::rsx::draw::diag;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU32, Ordering::Relaxed};

/// Bytes named a frame, at most: what the backend keeps of a frame.
const FRAME_BYTES: u32 = 8 << 20;
/// A longer list is not kept.
const LONGEST: u32 = 256 << 10;

/// The last turn of any [`Lists`]: two that name lists for one backend, the render thread's and the
/// geometry thread's, never give two lists one name.
static TURNS: AtomicU32 = AtomicU32::new(0);

/// A list's name: the turn it is good for in the upper half, and the list's number in it, from 1.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Name(u64);

impl Name {
    pub const NONE: Self = Self(0);

    /// As the backend has it, with the turn's lower half: of the few turns it holds, no two share it.
    #[must_use]
    pub const fn get(self) -> u32 {
        (self.0 >> 32 << 16 | self.0 & 0xFFFF) as u32
    }
}

/// The frame's names.
#[derive(Default)]
pub struct Lists {
    /// The number of the frame at hand among all that named lists, 0 before one does.
    turn: u32,
    frame: u32,
    bytes: u32,
    /// By a name's number less one, whether the backend has it.
    sent: Vec<bool>,
    /// `RSX_ENG_VERIFY=4`: what was sent.
    copies: HashMap<u64, Box<[u8]>>,
}

impl Lists {
    /// From here on the names are of `frame`.
    #[inline]
    pub fn turn(&mut self, frame: u32) {
        if self.turn == 0 || self.frame != frame {
            // Only its being another's matters.
            let turn = TURNS.fetch_add(1, Relaxed).wrapping_add(1).max(1);
            (self.turn, self.frame, self.bytes) = (turn, frame, 0);
            self.sent.clear();
            self.copies.clear();
        }
    }

    /// No name is good any more.
    pub const fn forget(&mut self) {
        self.turn = 0;
    }

    /// The name of a list of `len` bytes: `known`, or a new one if that is not of this frame. None when
    /// no more are kept.
    #[inline]
    pub fn name(&mut self, known: &mut Name, len: u32) -> Option<Name> {
        if self.turn == 0 {
            return None;
        }
        if known.0 >> 32 != u64::from(self.turn) {
            let bytes = self.bytes + len;
            if len > LONGEST || bytes > FRAME_BYTES || self.sent.len() >= 0xFFFF {
                return None;
            }
            self.bytes = bytes;
            self.sent.push(false);
            *known = Name(u64::from(self.turn) << 32 | self.sent.len() as u64);
        }
        Some(*known)
    }

    /// Whether the backend has the list, whose bytes are `now`; from here on it does.
    #[inline]
    pub fn send(&mut self, name: Name, now: &[u8]) -> bool {
        let i = (name.0 & 0xFFFF) as usize - 1;
        let sent = std::mem::replace(&mut self.sent[i], true);
        sent & (!diag::on(diag::flag::VERIFY_BLOCK) || self.verify(name, now))
    }

    /// `RSX_ENG_VERIFY=4`: whether `now` is what was sent under the name, the first time by
    /// keeping it. Says so when it is not.
    #[cold]
    fn verify(&mut self, name: Name, now: &[u8]) -> bool {
        let sent = self.copies.entry(name.0).or_insert_with(|| now.into());
        let same = **sent == *now;
        if !same && diag::verify_say(4) {
            let (list, n, at) = (name.get(), now.len(), now.as_ptr());
            eprintln!(
                "[verify] index list {list:08X}: its {n} bytes at {at:p} differ from those sent"
            );
        }
        same
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A new list's name.
    fn new(l: &mut Lists, len: u32) -> Option<Name> {
        l.name(&mut Name::NONE.clone(), len)
    }

    #[test]
    fn a_list_is_sent_once_a_frame() {
        let (mut l, mut a) = (Lists::default(), Name::NONE);
        assert_eq!(l.name(&mut a, 6), None, "no backend keeps them");
        l.turn(0);
        let n = l.name(&mut a, 6).unwrap();
        assert_eq!(l.name(&mut a, 6), Some(n));
        // Named twice by draws that were dropped: still not sent.
        assert!(!l.send(n, &[]) && l.send(n, &[]));
        assert_ne!(new(&mut l, 6), Some(n));
        l.turn(1);
        let next = l.name(&mut a, 6).unwrap();
        assert!(next.get() >> 16 != n.get() >> 16 && !l.send(next, &[]));
        // Frames that count from 0 again are others.
        l.forget();
        l.turn(1);
        assert_ne!(l.name(&mut a, 6), Some(next));
    }

    #[test]
    fn no_two_name_alike() {
        let mut both = [Lists::default(), Lists::default()];
        let mut names = std::collections::HashSet::new();
        for frame in 0..8 {
            for l in &mut both {
                l.turn(frame);
                assert!(names.insert(new(l, 6).unwrap().get()));
            }
        }
    }

    #[test]
    fn a_frame_keeps_only_so_much() {
        let mut l = Lists::default();
        for (len, most) in [(LONGEST + 1, 0), (LONGEST, 32), (2, 0xFFFF)] {
            l.turn(len);
            let all = std::iter::repeat_with(|| new(&mut l, len));
            assert_eq!(all.take_while(Option::is_some).count(), most);
        }
    }

    #[test]
    fn the_check_sees_a_change() {
        let mut l = Lists::default();
        let n = Name::NONE;
        assert!(l.verify(n, &[0, 1]) && l.verify(n, &[0, 1]) && !l.verify(n, &[0, 2]));
    }
}

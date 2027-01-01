//! Released render targets kept for the next one like them. A Crack in Time re-packs its
//! shadow-map pool as casters come and go, and every new address and size is a new depth target:
//! nine minutes of the Great Clock made and dropped 4,250 of them, each an image, a piece of
//! memory, a view and a framebuffer at the moment the pass needs it. A new target of the same
//! format and size takes a parked one back instead, with its view and memory. The caller clears it
//! as it would a new one, after a full barrier, so what the GPU still had queued on it runs first.

use super::Image;
use std::collections::VecDeque;
use std::mem::take;

/// The most parked.
const MOST: usize = 64;
/// How long one stays. The churn this is for takes an image back within frames: 92% of the takes in
/// a replay at 2x came within 16 presents. One that waits longer is a target the game is done with.
const PRESENTS: u32 = 16;
const AGE_US: u64 = 2_000_000;

/// Which targets can stand in for each other.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Like {
    /// Colour or depth, as the caller numbers them.
    pub kind: u32,
    pub format: i32,
    pub size: [u32; 2],
}

struct Entry {
    image: Image,
    like: Like,
    bytes: u64,
    at: u64,
    present: u32,
}

/// Oldest first.
#[derive(Default)]
pub struct Parked {
    entries: VecDeque<Entry>,
    /// The most bytes kept; 0 for none.
    limit: u64,
    bytes: u64,
    present: u32,
    pub taken: u64,
    pub released: u64,
}

impl Parked {
    pub fn new(limit: u64) -> Self {
        Self {
            limit,
            ..Self::default()
        }
    }

    /// The newest one like it.
    pub fn take(&mut self, like: Like) -> Option<Image> {
        let i = self.entries.iter().rposition(|e| e.like == like)?;
        let entry = self.entries.remove(i)?;
        self.bytes -= entry.bytes;
        self.taken += 1;
        Some(entry.image)
    }

    /// Keeps `image`, of `bytes`, and gives back the ones to destroy for it; or `image` itself when
    /// it isn't kept.
    pub fn park(
        &mut self,
        image: Image,
        like: Like,
        bytes: u64,
        now: u64,
    ) -> Result<Vec<Image>, Image> {
        if image.is_empty() || bytes > self.limit || self.limit == 0 {
            return Err(image);
        }
        let mut gone = Vec::new();
        while self.entries.len() == MOST || self.bytes + bytes > self.limit {
            gone.extend(self.oldest());
        }
        self.bytes += bytes;
        self.released += 1;
        self.entries.push_back(Entry {
            image,
            like,
            bytes,
            at: now,
            present: self.present,
        });
        Ok(gone)
    }

    /// At a present: the ones nothing took back in time.
    pub fn age(&mut self, now: u64) -> Vec<Image> {
        self.present = self.present.wrapping_add(1);
        let mut gone = Vec::new();
        while self.entries.front().is_some_and(|e| {
            now.saturating_sub(e.at) > AGE_US || self.present.wrapping_sub(e.present) > PRESENTS
        }) {
            gone.extend(self.oldest());
        }
        gone
    }

    fn oldest(&mut self) -> Option<Image> {
        let entry = self.entries.pop_front()?;
        self.bytes -= entry.bytes;
        Some(entry.image)
    }

    /// All of them.
    pub fn empty(&mut self) -> Vec<Image> {
        self.bytes = 0;
        take(&mut self.entries)
            .into_iter()
            .map(|e| e.image)
            .collect()
    }

    /// How many, and their bytes.
    pub fn held(&self) -> (usize, u64) {
        (self.entries.len(), self.bytes)
    }
}

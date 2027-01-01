//! Which batch is where: the slots take turns, and each batch has a number, counted from 1.

/// The batches at most between recording and done. Metal's work splits a frame's.
pub const SLOTS: usize = if cfg!(target_os = "macos") { 4 } else { 3 };

#[derive(Clone, Copy, Default)]
struct Slot {
    submitted: bool,
    /// Its batch's while that is recorded or on the GPU, else 0.
    number: u64,
}

#[derive(Default)]
pub struct Ring {
    slots: [Slot; SLOTS],
    now: usize,
    open: bool,
    last: u64,
}

impl Ring {
    /// The slot being recorded, or the next one to be.
    pub const fn now(&self) -> usize {
        self.now
    }

    pub const fn is_open(&self) -> bool {
        self.open
    }

    pub const fn is_submitted(&self, slot: usize) -> bool {
        self.slots[slot].submitted
    }

    /// Starts recording. The new batch's number.
    pub const fn open(&mut self) -> u64 {
        self.last += 1;
        self.slots[self.now].number = self.last;
        self.open = true;
        self.last
    }

    /// Recording ended with nothing given to the GPU.
    pub const fn drop_open(&mut self) {
        self.open = false;
        self.slots[self.now].number = 0;
    }

    /// The GPU has it now; the next slot's turn.
    pub const fn submit(&mut self) {
        self.open = false;
        self.slots[self.now].submitted = true;
        self.now = (self.now + 1) % SLOTS;
    }

    /// The GPU is done with it.
    pub fn done(&mut self, slot: usize) {
        self.slots[slot] = Slot::default();
    }

    /// The slot whose batch is the last that may use what exists now: the open one, or else the one
    /// submitted last. None when the GPU has nothing.
    pub fn last_user(&self) -> Option<usize> {
        if self.open {
            return Some(self.now);
        }
        let before = (self.now + SLOTS - 1) % SLOTS;
        self.slots[before].submitted.then_some(before)
    }

    /// The number of the oldest batch not done, or the next one's. What only earlier batches used is
    /// free.
    pub fn oldest(&self) -> u64 {
        let live = self.slots.iter().map(|s| s.number).filter(|&n| n != 0);
        live.min().unwrap_or(self.last + 1)
    }
}

/// Takes `bytes` at a multiple of `align` from an arena of `size` bytes with `used` taken: where they
/// start, and what is taken then. `span` bytes from there must lie in the arena too.
pub fn bump(used: u64, size: u64, bytes: u64, span: u64, align: u64) -> Option<(u64, u64)> {
    let at = used.checked_next_multiple_of(align.max(1))?;
    (at.checked_add(bytes.max(span))? <= size).then_some((at, at + bytes))
}

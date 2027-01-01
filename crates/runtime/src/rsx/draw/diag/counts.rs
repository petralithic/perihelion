//! What the engine counts, on the walker's thread and the geometry's, and only while a report wants
//! it. The counts only grow: each report keeps those of its last line and prints the difference, so the
//! two do not disturb each other.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// How a draw ended ([`Counts::outcome`]).
pub const OUTCOMES: [&str; 11] = [
    "needs-expansion",
    "bad-topology",
    "no-verts",
    "fetch-failed",
    "topology-rebuild",
    "zero-count",
    "no-target",
    "no-pipeline",
    "submitted",
    "alpha-never",
    "empty-scissor",
];
pub const SUBMITTED: usize = 8;

/// The stages of a draw ([`Counts::stage_ticks`]).
pub const STAGES: [&str; 5] = [
    "geometry",
    "state+pipeline",
    "textures",
    "constants+binds",
    "draw call",
];

/// `rsx_diag_counts`. Times are in ticks ([`super::hitch::Rate`]).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Counts {
    pub calls: u64,
    pub outcome: [u64; 11],
    pub stage_ticks: [u64; 5],
    /// Whole draws, submitted ones only.
    pub draw_ticks: u64,

    pub tex_lookups: u64,
    pub tex_hashes: u64,
    pub tex_hash_bytes: u64,
    pub tex_hash_ticks: u64,
    pub tex_uploads: u64,
    pub tex_upload_ticks: u64,
    /// Checks the write watch answered.
    pub tex_unwritten: u64,
    /// Entries a full table gave up.
    pub tex_evicted: u64,
    pub units_kept: u64,
    pub units_resolved: u64,

    pub pipelines: u64,
    pub pipeline_ticks: u64,
    /// The backend's part of them.
    pub pipeline_backend_ticks: u64,
    pub color_targets: u64,
    pub depth_targets: u64,
    pub target_ticks: u64,
    pub depth_snapshots: u64,
    pub snapshot_ticks: u64,
    pub depth_as_color: u64,

    pub geom_hits: u64,
    pub geom_misses: u64,
    pub geom_uncached: u64,
    pub geom_new: u64,
    pub geom_changed: u64,
    pub geom_promoted: u64,
    pub geom_unreadable: u64,
    pub geom_bytes: u64,
    pub geom_swept: u64,
    pub geom_unwritten: u64,

    pub block_hits: u64,
    pub block_builds: u64,
    pub block_grown: u64,
    pub block_rewritten: u64,
    /// Of those, kept: what was written lay near them, or was the same.
    pub block_alike: u64,
    pub block_fallback: u64,
    pub block_bytes: u64,

    /// Draws that saw new vertex constants, and how many slots.
    pub const_draws: u64,
    pub const_slots: u64,
}

const WORDS: usize = size_of::<Counts>() / 8;

/// The live counts, a [`Counts`] by address.
#[unsafe(no_mangle)]
pub static g_rsx_counts: [AtomicU64; WORDS] = [const { AtomicU64::new(0) }; WORDS];

impl Counts {
    const fn of(words: [u64; WORDS]) -> Self {
        // SAFETY: `repr(C)` with nothing but `u64`s, so any words are a value.
        unsafe { std::mem::transmute(words) }
    }

    const fn words(self) -> [u64; WORDS] {
        // SAFETY: as in `of`.
        unsafe { std::mem::transmute(self) }
    }

    #[must_use]
    pub fn now() -> Self {
        Self::of(std::array::from_fn(|i| g_rsx_counts[i].load(Relaxed)))
    }

    /// What was counted since `before`.
    #[must_use]
    pub fn since(self, before: Self) -> Self {
        let (now, before) = (self.words(), before.words());
        Self::of(std::array::from_fn(|i| now[i].wrapping_sub(before[i])))
    }
}

/// Whether a report wants the counts.
#[inline]
#[must_use]
pub fn wanted() -> bool {
    super::on(super::flag::STATS | super::flag::HITCH)
}

/// Adds to the count at word `at` of [`Counts`]; [`count!`] names it.
#[cold]
pub fn add(at: usize, n: u64) {
    g_rsx_counts[at].fetch_add(n, Relaxed);
}

/// A draw ended so.
#[inline]
pub fn ended(outcome: usize) {
    if wanted() {
        add(std::mem::offset_of!(Counts, outcome) / 8 + outcome, 1);
    }
}

/// `count!(field)` or `count!(field, n)`: adds to that count while a report wants it.
macro_rules! count {
    ($field:ident) => {
        $crate::rsx::draw::diag::counts::count!($field, 1)
    };
    ($field:ident, $n:expr) => {
        if $crate::rsx::draw::diag::counts::wanted() {
            const AT: usize =
                std::mem::offset_of!($crate::rsx::draw::diag::counts::Counts, $field) / 8;
            $crate::rsx::draw::diag::counts::add(AT, $n);
        }
    };
}
pub(crate) use count;

//! A SCREAM sound's grain script, run on the player's own clock (240 ticks a second).

use std::sync::Arc;

/// The most grains of a sound that run.
pub const GRAINS: usize = 96;
/// Ticks a second.
pub const TICK_HZ: u32 = 240;

/// One grain: `type << 24 | argument`, and the ticks before the next.
#[derive(Clone, Copy, Debug, Default)]
pub struct Grain {
    pub op: u32,
    pub delay: u32,
}

impl Grain {
    #[must_use]
    pub const fn kind(self) -> u8 {
        (self.op >> 24) as u8
    }
    #[must_use]
    pub const fn arg(self) -> u32 {
        self.op & 0xFF_FFFF
    }
}

/// Grain types with a meaning here (989snd's names).
pub mod kind {
    pub const TONE: u8 = 0x01;
    pub const START_CHILD: u8 = 0x05;
    pub const NULL: u8 = 0x14;
    pub const LOOP_START: u8 = 0x15;
    pub const LOOP_END: u8 = 0x16;
    pub const LOOP_CONTINUE: u8 = 0x17;
    pub const STOP: u8 = 0x18;
    pub const RAND_PLAY: u8 = 0x19;
    pub const RAND_DELAY: u8 = 0x1A;
    pub const RAND_BEND: u8 = 0x1B;
    pub const BEND: u8 = 0x1C;
    pub const ADD_BEND: u8 = 0x1D;
    pub const SET_REGISTER: u8 = 0x1E;
    pub const SET_REGISTER_RAND: u8 = 0x1F;
    pub const INC_REGISTER: u8 = 0x20;
    pub const DEC_REGISTER: u8 = 0x21;
    pub const MARKER: u8 = 0x23;
    pub const WAIT_VOICES: u8 = 0x26;
    pub const PLAY_CYCLE: u8 = 0x27;
    pub const KEY_OFF: u8 = 0x29;
    pub const KILL: u8 = 0x2A;
    /// What follows plays when the game stops the sound.
    pub const ON_STOP: u8 = 0x2B;
    /// `RAND_PLAY` with a 24-byte record in the tone table: groups, grains per group, ?, how many
    /// of the last picks not to repeat.
    pub const RAND_PLAY_RECORD: u8 = 0x30;
}

/// What a script is doing between its grains.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum State {
    /// Counting down to the next grain.
    Counting(u32),
    /// `WAIT_VOICES`: until its voices are over.
    Waiting,
    /// At `ON_STOP`: over with its voices, unless the game stops it first.
    Parked,
}

/// A group picked by `RAND_PLAY` or `PLAY_CYCLE`: its grains left, then how many to pass over.
#[derive(Clone, Copy, Debug)]
pub struct Pick {
    pub left: usize,
    pub skip: usize,
}

#[derive(Clone, Debug)]
pub struct Script {
    pub name: Arc<str>,
    pub bank: u32,
    /// The bank's tone table.
    pub tones: u32,
    pub grains: [Grain; GRAINS],
    pub len: usize,
    pub pc: usize,
    pub state: State,
    pub pick: Option<Pick>,
    pub loop_pc: Option<usize>,
    /// The release part has begun: loops no longer repeat.
    pub stopping: bool,
    /// Ticks since it started.
    pub ticks: u32,
    /// -1 to 1 of each tone's bend range.
    pub bend: f32,
    pub reg: [i32; 4],
    pub volume: f32,
    pub speaker: f32,
    pub felt: f32,
    /// The whole sound brought up.
    pub lift: f32,
    pub owner: u32,
    pub handle: Option<u32>,
    /// The last check found the game's sound gone.
    pub missing: bool,
    /// How many scripts deep it was started by another's `START_CHILD`.
    pub depth: u8,
}

impl Script {
    /// The grains that run.
    #[must_use]
    pub fn grains(&self) -> &[Grain] {
        &self.grains[..self.len]
    }

    /// Where the release part begins.
    #[must_use]
    pub fn release_part(&self) -> Option<usize> {
        let at = self
            .grains()
            .iter()
            .position(|g| g.kind() == kind::ON_STOP)?
            + 1;
        (at < self.len).then_some(at)
    }

    /// The register `i` names in a grain, if there is one.
    pub fn register(&mut self, i: u8) -> Option<&mut i32> {
        self.reg.get_mut(usize::from(i))
    }
}

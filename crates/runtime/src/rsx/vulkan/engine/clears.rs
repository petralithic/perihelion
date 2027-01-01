//! Clears that wait for a render pass.
//!
//! On a tile-based GPU (every Apple GPU) a clear recorded on its own is a pass of its own: it writes the
//! whole target out to memory, and the next pass drawing into the target reads it all back in. So a clear
//! of a colour or depth target waits here (`RSX_RP_CLEAR=0`: it doesn't) and reaches the GPU the cheapest
//! way that keeps its meaning, a clear of the whole image:
//!  - the next pass on the target, if it covers the whole image, clears it as it begins: no memory
//!    traffic for it at all;
//!  - a pass already open on the target and covering it clears it and stays open;
//!  - before anything else that may touch it (a transfer or snapshot, a draw sampling it, a pass covering
//!    only part of it, the end of the batch) it is recorded on its own.
//!
//! A released target's clear goes with it.
//!
//! This decides, `begin` records.

use super::begin::{COLOURS, Next};
use crate::rsx::be_proxy::Fx;
use ash::vk::{self, ImageAspectFlags as Aspects};
use std::collections::HashMap;
use std::hash::BuildHasherDefault;

/// An engine object that is a colour or depth target.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct Target {
    pub image: vk::Image,
    pub object: u32,
    pub size: [u32; 2],
}

/// What a clear leaves: the colour, or the depth and the stencil.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Value {
    pub colour: [f32; 4],
    pub depth: f32,
    pub stencil: u8,
}

/// The aspects of a target that are followed: colour or depth, and stencil.
const FIRST: Aspects = Aspects::from_raw(Aspects::COLOR.as_raw() | Aspects::DEPTH.as_raw());
const FOLLOWED: [Aspects; 2] = [FIRST, Aspects::STENCIL];

impl Value {
    /// Whether the two are one for the aspect `FOLLOWED[k]`.
    fn same(&self, k: usize, other: &Self) -> bool {
        let first = |v: &Self| (v.colour.map(f32::to_bits), v.depth.to_bits());
        if k == 0 {
            first(self) == first(other)
        } else {
            self.stencil == other.stencil
        }
    }

    fn take(&mut self, k: usize, from: &Self) {
        if k == 0 {
            (self.colour, self.depth) = (from.colour, from.depth);
        } else {
            self.stencil = from.stencil;
        }
    }

    pub const fn vulkan(&self, aspects: Aspects) -> vk::ClearValue {
        if aspects.contains(Aspects::COLOR) {
            vk::ClearValue {
                color: vk::ClearColorValue {
                    float32: self.colour,
                },
            }
        } else {
            vk::ClearValue {
                depth_stencil: vk::ClearDepthStencilValue {
                    depth: self.depth,
                    stencil: self.stencil as u32,
                },
            }
        }
    }
}

/// A clear to record.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Clear {
    pub target: Target,
    pub aspects: Aspects,
    pub value: Value,
}

#[derive(Clone, Copy, Default)]
struct State {
    target: Target,
    /// What a clear waits for, empty for none, and the value it sets.
    waiting: Aspects,
    value: Value,
    /// By aspect: where the image has been written since the last whole clear, from its corner. It holds
    /// `held` everywhere else. None when that isn't known.
    ///
    /// It lets a clear ride a pass that covers only part of the image: A Crack in Time draws its 960x704
    /// scene with a 1280x720 depth buffer, and clears that buffer's stencil twice a frame between passes.
    written: [Option<[u32; 2]>; 2],
    held: Value,
    /// Whether the stencil matters. If not, every texel holds `stencil` as far as any reader can tell:
    /// passes neither load nor store it, and the first draw that uses it gets the value back first.
    ///
    /// A Crack in Time tests stencil in about 13 draws a frame on two depth targets and clears it several
    /// times a frame, while every pass on every depth target moved it in and out of memory.
    stencil_used: bool,
    stencil: u8,
}

impl State {
    /// Whether the waiting clear can go with a pass over `size`: outside it the image holds the value
    /// already.
    fn fits(&self, size: [u32; 2]) -> bool {
        if self.target.size == size {
            return true;
        }
        let within = |a: [u32; 2], b: [u32; 2]| a[0] <= b[0] && a[1] <= b[1];
        within(size, self.target.size)
            && (0..2).all(|k| {
                !self.waiting.intersects(FOLLOWED[k])
                    || (self.written[k].is_some_and(|w| within(w, size))
                        && self.held.same(k, &self.value))
            })
    }

    /// The clear, which reaches the GPU over `size`.
    fn done(&mut self, size: [u32; 2]) -> Clear {
        let clear = Clear {
            target: self.target,
            aspects: self.waiting,
            value: self.value,
        };
        // Over a part, the rest held it already.
        if size == self.target.size {
            for (k, aspect) in FOLLOWED.into_iter().enumerate() {
                if self.waiting.intersects(aspect) {
                    self.written[k] = Some([0; 2]);
                    self.held.take(k, &self.value);
                }
            }
        }
        self.waiting = Aspects::empty();
        clear
    }

    fn drawn(&mut self, size: [u32; 2]) {
        for w in self.written.iter_mut().flatten() {
            *w = [w[0].max(size[0]), w[1].max(size[1])];
        }
    }
}

/// What the next pass clears as it begins.
#[derive(Default)]
pub struct Taken {
    /// Bit i for colour i, 4 the depth, 5 the stencil.
    pub mask: u32,
    pub values: [vk::ClearValue; COLOURS + 1],
}

pub struct Clears {
    targets: HashMap<u32, State, BuildHasherDefault<Fx>>,
    /// Those with a clear waiting, oldest first.
    waiting: Vec<u32>,
    /// Whether a stencil nothing uses is left out of passes (`RSX_STENCIL_SKIP=0`: never).
    pub skip_stencil: bool,
}

impl Clears {
    pub fn new(skip_stencil: bool) -> Self {
        Self {
            targets: HashMap::default(),
            waiting: Vec::new(),
            skip_stencil,
        }
    }

    /// Whether any waits, or one of `object`.
    pub fn any(&self, object: Option<u32>) -> bool {
        object.map_or(!self.waiting.is_empty(), |o| self.waiting.contains(&o))
    }

    /// `target` gets a clear of `aspects`, with one it has already.
    pub fn add(&mut self, target: Target, aspects: Aspects, value: &Value) {
        let state = self.targets.entry(target.object).or_default();
        state.target = target;
        for (k, aspect) in FOLLOWED.into_iter().enumerate() {
            if aspects.intersects(aspect) {
                state.value.take(k, value);
            }
        }
        if state.waiting.is_empty() && !aspects.is_empty() {
            self.waiting.push(target.object);
        }
        state.waiting |= aspects;
    }

    /// A clear of the whole stencil of `target` only sets what its texels hold. Whether that's all there
    /// is to do.
    pub fn stencil_is(&mut self, target: Target, stencil: u8) -> bool {
        if !self.skip_stencil {
            return false;
        }
        let state = self.targets.entry(target.object).or_default();
        state.target = target;
        (state.stencil, state.stencil_used) = (stencil, false);
        let waited = !state.waiting.is_empty();
        state.waiting &= !Aspects::STENCIL;
        if waited && state.waiting.is_empty() {
            self.waiting.retain(|&o| o != target.object);
        }
        true
    }

    /// A draw uses the stencil of `target`. If it was left alone, its value comes back with a clear.
    pub fn use_stencil(&mut self, target: Target) {
        if !self.skip_stencil || self.stencil_used(target.object) {
            return;
        }
        let state = self.targets.entry(target.object).or_default();
        state.stencil_used = true;
        let value = Value {
            stencil: state.stencil,
            ..Value::default()
        };
        self.add(target, Aspects::STENCIL, &value);
    }

    pub fn stencil_used(&self, object: u32) -> bool {
        !self.skip_stencil || self.targets.get(&object).is_some_and(|t| t.stencil_used)
    }

    /// The clears that wait, or `only`'s: they are recorded on their own now.
    pub fn alone(&mut self, only: Option<u32>) -> Vec<Clear> {
        let targets = &mut self.targets;
        let go = |o: &mut u32| only.is_none_or(|only| *o == only);
        let gone = self.waiting.extract_if(.., go);
        gone.filter_map(|o| targets.get_mut(&o).map(|t| t.done(t.target.size)))
            .collect()
    }

    /// The clears of the open pass's targets, for it to make; None when it doesn't cover one of them.
    /// With the colour each is of, 0 for the depth.
    pub fn in_pass(&mut self, next: &Next, size: [u32; 2]) -> Option<Vec<(u32, Clear)>> {
        if !next.written().all(|(_, o)| self.goes_with(o, size)) {
            return None;
        }
        let mut clears = Vec::new();
        for (i, o) in next.written() {
            if let Some(clear) = self.done(o, size) {
                self.drawn(o, size);
                let depth = i == next.targets as usize;
                clears.push((if depth { 0 } else { i as u32 }, clear));
            }
        }
        Some(clears)
    }

    /// For a pass over `size` about to begin: what it clears, and what it can't, to be recorded first.
    /// What it clears still waits, until [`Self::took`].
    pub fn for_pass(&mut self, next: &Next, size: [u32; 2]) -> (Taken, Vec<Clear>) {
        let mut taken = Taken::default();
        let mut alone = Vec::new();
        for (i, o) in next.written() {
            if !self.any(Some(o)) {
                continue;
            }
            if !self.goes_with(o, size) {
                alone.extend(self.alone(Some(o)));
                continue;
            }
            let state = &self.targets[&o];
            taken.values[i] = state.value.vulkan(state.waiting);
            let bit = |aspect, bit| {
                if state.waiting.contains(aspect) {
                    bit
                } else {
                    0
                }
            };
            taken.mask |=
                bit(Aspects::COLOR, 1 << i) | bit(Aspects::DEPTH, 16) | bit(Aspects::STENCIL, 32);
        }
        (taken, alone)
    }

    /// The pass clears them. How many.
    pub fn took(&mut self, next: &Next, size: [u32; 2]) -> usize {
        next.written()
            .filter_map(|(_, o)| self.done(o, size))
            .count()
    }

    /// A pass draws over `size` of `object`.
    pub fn drawn(&mut self, object: u32, size: [u32; 2]) {
        if let Some(t) = self.targets.get_mut(&object) {
            t.drawn(size);
        }
    }

    /// Something else wrote to `object`, anywhere.
    pub fn written(&mut self, object: u32) {
        if let Some(t) = self.targets.get_mut(&object) {
            t.written = [None; 2];
        }
    }

    /// `object` is gone, or its image is.
    pub fn forget(&mut self, object: u32) {
        if self
            .targets
            .remove(&object)
            .is_some_and(|t| !t.waiting.is_empty())
        {
            self.waiting.retain(|&o| o != object);
        }
    }

    fn goes_with(&self, object: u32, size: [u32; 2]) -> bool {
        !self.any(Some(object)) || self.targets[&object].fits(size)
    }

    fn done(&mut self, object: u32, size: [u32; 2]) -> Option<Clear> {
        let at = self.waiting.iter().position(|&o| o == object)?;
        self.waiting.remove(at);
        self.targets.get_mut(&object).map(|t| t.done(size))
    }
}

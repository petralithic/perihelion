//! The two buffers that pixel programs store to, bound for every draw: the flash lights
//! ([`frame_fx`]), and how far each pixel's object moved since the last frame ([`velocity`]).

use super::Engine;
use super::open::{First, here, pixels};
use crate::pad::ticks_ms;
use crate::rsx::ffi::frame_fx;
use crate::rsx::frame_fx::{
    self, CONTACTS_AT, CONTACTS_BYTES, EMISSIVE_AT, EMISSIVE_BYTES, FrameFx, LIGHT_BYTES,
    SLOT_HEADER, TILES, take_contacts,
};
use crate::rsx::velocity::{self, History, Read, Write};
use crate::rsx::vulkan::batches::barrier;
use crate::rsx::vulkan::memory::{Buffer, Memory, memory};
use ash::vk::{self, BufferUsageFlags as Usage};

/// The flash lights' header: the frame count and the time, up to where the open frame's tiles start.
const HEADER: u64 = 16;
/// The motion's header: its width, height, frame, and whether that frame's pixels are in it.
const VALID_AT: u64 = 12;
const PIXELS_AT: u64 = 16;
/// What a pixel holds that nothing drew.
const EMPTY: u32 = !0;

/// Without a buffer the null handle, which only an engine without a device has.
#[derive(Default)]
pub struct Stores {
    pub lights: Buffer,
    pub motion: Buffer,
    /// The motion's pixels. None before its first size.
    size: [u32; 2],
}

fn bytes<const N: usize>(words: [u32; N]) -> [[u8; 4]; N] {
    words.map(u32::to_ne_bytes)
}

/// The motion's size in bytes.
fn room(size: [u32; 2]) -> u64 {
    PIXELS_AT + pixels(size) * 4
}

impl Stores {
    pub fn new(m: &Memory) -> Result<Self, vk::Result> {
        let into = Usage::STORAGE_BUFFER | Usage::TRANSFER_DST;
        let lights = m.buffer(u64::from(LIGHT_BYTES), into | Usage::TRANSFER_SRC, false)?;
        // A header and no pixels, with room to spare: a buffer of the header alone has no pixel to name.
        let motion = m
            .buffer(PIXELS_AT * 2, into, false)
            .inspect_err(|_| m.free_buffer(lights))?;
        Ok(Self {
            lights,
            motion,
            size: [0; 2],
        })
    }

    pub fn close(self, m: &Memory) {
        m.destroy_buffer(self.lights);
        m.destroy_buffer(self.motion);
    }
}

impl Engine {
    /// Before a draw that adds to the flash lights or reads them. The first after a present turns the
    /// frame: its tiles go into the ring with the time, and are zeroed for this frame's.
    pub(super) fn turn_lights(&mut self) {
        if !frame_fx(|f| f.lights_pending()) {
            return;
        }
        let Some(now) = self.operation(First::None, here()) else {
            return;
        };
        let Some(turn) = frame_fx(FrameFx::lights_turn) else {
            return;
        };
        let (d, cmd, b) = (&self.device, now.cmd, self.stores.lights.buffer);
        let time = frame_fx::now_ms(ticks_ms() as u32);
        let slot = u64::from(turn.slot);
        let tiles = u64::from(TILES);
        let keep = vk::BufferCopy {
            src_offset: HEADER,
            dst_offset: slot + u64::from(SLOT_HEADER),
            size: tiles,
        };
        let mut stamp = [0; SLOT_HEADER as usize / 4];
        stamp[0] = time;
        // At least their header, so that last frame's go.
        let mut contacts = [0; CONTACTS_BYTES as usize];
        let n = take_contacts(&mut contacts) as usize;
        // SAFETY: a live buffer with room for all of it, in a batch outside a pass.
        unsafe {
            if turn.zero {
                d.cmd_fill_buffer(cmd, b, 0, vk::WHOLE_SIZE, 0);
                barrier(d, cmd);
            }
            d.cmd_copy_buffer(cmd, b, b, &[keep]);
            d.cmd_update_buffer(cmd, b, slot, bytes(stamp).as_flattened());
            barrier(d, cmd);
            d.cmd_fill_buffer(cmd, b, HEADER, tiles, 0);
            d.cmd_fill_buffer(cmd, b, EMISSIVE_AT.into(), EMISSIVE_BYTES.into(), 0);
            d.cmd_update_buffer(cmd, b, 0, bytes([turn.frame, time]).as_flattened());
            d.cmd_update_buffer(cmd, b, CONTACTS_AT.into(), &contacts[..n]);
            barrier(d, cmd);
        }
    }

    /// Before a draw that stores its motion. False when it can't: it is drawn without.
    pub(super) fn motion_written(&mut self) -> bool {
        if pixels(self.stores.size) == 0 {
            return false;
        }
        let ready = match velocity::with(|h| h.write_needs()) {
            Write::First => self.empty_motion(),
            // What read it goes first.
            Write::Barrier => self.operation(First::None, here()).is_some(),
            Write::Nothing => true,
        };
        if ready {
            velocity::with(History::wrote);
        }
        ready
    }

    /// Before a draw that reads the motion.
    pub(super) fn motion_read(&mut self) {
        let needs = velocity::with(|h| h.read_needs());
        if needs != Read::Nothing {
            let Some(now) = self.operation(First::None, here()) else {
                return;
            };
            if needs == Read::Invalidate {
                let (d, b) = (&self.device, self.stores.motion.buffer);
                // SAFETY: a live buffer with a header, in a batch outside a pass.
                unsafe {
                    d.cmd_update_buffer(now.cmd, b, VALID_AT, &[0; 4]);
                    barrier(d, now.cmd);
                }
            }
        }
        velocity::with(History::did_read);
    }

    /// The frame was presented: the motion takes the size of the largest target drawn into with it,
    /// and while it is wanted is emptied for the next frame here, outside a pass, where the frame's first
    /// draw that stores it would end the scene's.
    pub(super) fn motion_presented(&mut self) {
        if let Some((w, h)) = velocity::with(History::presented) {
            self.resize_motion([w, h]);
        }
        if pixels(self.stores.size) != 0 && velocity::wanted() && self.empty_motion() {
            velocity::with(History::cleared_early);
        }
    }

    fn resize_motion(&mut self, size: [u32; 2]) {
        let into = Usage::STORAGE_BUFFER | Usage::TRANSFER_DST;
        let [w, h] = size;
        let made = memory().and_then(|m| {
            let new = m.buffer(room(size), into, false).ok()?;
            m.destroy_buffer(std::mem::replace(&mut self.stores.motion, new));
            Some(())
        });
        if made.is_some() {
            self.stores.size = size;
            // Descriptor sets name the one before.
            self.objects.changed();
            eprintln!("[RSX vulkan] velocity: {w}x{h} buffer for per-object motion");
        } else {
            eprintln!(
                "[RSX vulkan] velocity: no {w}x{h} buffer; per-object motion stays as it was"
            );
        }
        let [w, h] = self.stores.size;
        velocity::with(|v| v.sized((w, h)));
    }

    /// A new frame's header, and no motion yet, after everything before.
    fn empty_motion(&mut self) -> bool {
        let Some(now) = self.operation(First::None, here()) else {
            return false;
        };
        let (d, b, [w, h]) = (&self.device, self.stores.motion.buffer, self.stores.size);
        let header = bytes([w, h, velocity::with(|v| v.frame), velocity::CURVED]);
        // SAFETY: a live buffer of that size, in a batch outside a pass.
        unsafe {
            d.cmd_fill_buffer(now.cmd, b, PIXELS_AT, pixels([w, h]) * 4, EMPTY);
            d.cmd_update_buffer(now.cmd, b, 0, header.as_flattened());
            barrier(d, now.cmd);
        }
        true
    }
}

//! The command processor: what the RSX's 3D methods do outside the draw engine.
//!
//! The FIFO walker hands every method here that is not the draw engine's alone. Two things
//! happen to one:
//!
//! - [`Channel`] carries out the few that act on the title's memory: label (semaphore) releases,
//!   notifies and the reference value. These matter in every configuration, since the title
//!   waits on them.
//! - [`State::apply`] decodes the rest into `rsx_state`, which only a vtable backend reads (the
//!   Vulkan backend's path with the draw engine off). It returns what the backend must do now
//!   ([`Outcome`]), and [`ffi`] does it: the backend keeps a pointer to the state, so no Rust
//!   reference to it may be live during a callback.
//!
//! With the draw engine on, the walker sends only the first kind ([`has_effect`]).

pub mod ffi;
mod stats;

use std::sync::atomic::{AtomicU32, Ordering, fence};

use super::state::{ATTRIBS, CONSTANTS, State, TEXTURES, UCODE_BYTES, VERTEX_TEXTURES};
use crate::hle::guest;
use crate::lv2::cell::first;

/// Method addresses (`rsx_commands.h` lists the rest for C).
pub mod nv {
    pub const SET_REFERENCE: u32 = 0x0050;
    pub const NOTIFY: u32 = 0x0104;
    pub const CONTEXT_DMA_NOTIFIES: u32 = 0x0180;
    pub const CONTEXT_DMA_SEMAPHORE: u32 = 0x01A4;
    pub const PROGRAM: u32 = 0x0B80;
    pub const PROGRAM_END: u32 = PROGRAM + 32 * 4;
    pub const DRAW_ARRAYS: u32 = 0x1814;
    pub const DRAW_INDEX_ARRAY: u32 = 0x1824;
    pub const SEMAPHORE_OFFSET: u32 = 0x1D6C;
    pub const BACK_END_RELEASE: u32 = 0x1D70;
    pub const TEXTURE_READ_RELEASE: u32 = 0x1D74;
    pub const CLEAR_SURFACE: u32 = 0x1D94;
    pub const PROGRAM_LOAD: u32 = 0x1E9C;
    pub const CONSTANT_LOAD: u32 = 0x1EFC;
    /// 32 words, eight vectors. The registers from 0x1F80 on are others: taken as constants they
    /// overwrote `c[load + 8..]`.
    pub const CONSTANT: u32 = 0x1F00;
    pub const CONSTANT_END: u32 = CONSTANT + 32 * 4;
}

/// `CELL_GCM_CONTEXT_DMA_MEMORY_HOST_BUFFER`: the semaphore is in main memory, at an IO offset.
const HOST_BUFFER: u32 = 0xFEED_0001;
/// `CELL_GCM_CONTEXT_DMA_NOTIFY_MAIN_0` to `_7`, less the slot in the low three bits.
const NOTIFY_MAIN: u32 = 0x6660_4208;
/// The IO page of the notify area, and the size of a slot.
const NOTIFY_IO: u32 = 0x0F10_0000;
const NOTIFY_SLOT: u32 = 0x40;

/// A DRAW word: first element, and one less than the count above it.
const fn span(data: u32) -> (u32, u32) {
    (data & 0xFF_FFFF, (data >> 24) + 1)
}

/// What a method asks of the backend.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Outcome {
    /// Nothing more to do.
    Done,
    /// `BEGIN_END` opened: the backend takes the state that changed.
    Begin,
    Clear {
        mask: u32,
    },
    Draw {
        first: u32,
        count: u32,
    },
    DrawIndexed {
        first: u32,
        count: u32,
    },
    /// A flip command. The walker carries it out.
    Flip,
    /// Not a method this knows.
    Unknown,
}

/// The methods that act on the title's memory, and the registers behind them. Only the walker's
/// thread writes them.
pub struct Channel {
    notify: AtomicU32,
    semaphore: AtomicU32,
    semaphore_offset: AtomicU32,
}

impl Channel {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            notify: AtomicU32::new(0),
            semaphore: AtomicU32::new(0),
            semaphore_offset: AtomicU32::new(0),
        }
    }

    /// Carries out `method` if it is one of these. `reference` is `g_rsx_last_reference`.
    pub fn run(&self, method: u32, data: u32, reference: &AtomicU32) -> bool {
        match method {
            // cellGcmSys queues it for the title, one fence at a time.
            nv::SET_REFERENCE => reference.store(data, Ordering::Relaxed),
            nv::CONTEXT_DMA_NOTIFIES => self.notify.store(data, Ordering::Relaxed),
            nv::CONTEXT_DMA_SEMAPHORE => {
                static LOGS: AtomicU32 = AtomicU32::new(0);
                if self.semaphore.swap(data, Ordering::Relaxed) != data && first(&LOGS, 8) {
                    eprintln!("[RSX] semaphore context dma = 0x{data:08X}");
                }
            }
            nv::SEMAPHORE_OFFSET => self.semaphore_offset.store(data, Ordering::Relaxed),
            nv::NOTIFY => self.send_notify(),
            // The back end swaps bytes 0 and 2 of the value; libgcm swaps them beforehand to
            // make up for it. Written as it came, cellGcmUtilFinish waited for 1 and saw 0x10000.
            nv::BACK_END_RELEASE => {
                let v = data & 0xFF00_FF00 | (data >> 16) & 0xFF | (data & 0xFF) << 16;
                self.release(v);
            }
            nv::TEXTURE_READ_RELEASE => self.release(data),
            _ => return false,
        }
        true
    }

    /// Writes the label at the semaphore offset: in main memory if the context says so (SPU
    /// geometry jobs release ring segments that way, and their producer polls that word), else in
    /// the label window.
    fn release(&self, value: u32) {
        let offset = self.semaphore_offset.load(Ordering::Relaxed);
        // The title reads what this pass wrote once it sees the label, so the label comes last.
        fence(Ordering::Release);
        if self.semaphore.load(Ordering::Relaxed) == HOST_BUFFER {
            let ea = gcm::io_to_ea(offset);
            if ea != 0 {
                guest::w32(ea, value);
                // A release into a SPURS request line may wake its coordinator (#729).
                gcm::spurs_release(ea);
            }
            return;
        }
        static LOGS: AtomicU32 = AtomicU32::new(0);
        let ea = gcm::labels().wrapping_add(offset & 0xFF_FFFF);
        guest::w32(ea, value);
        gcm::timeline(b'L', offset, value);
        if first(&LOGS, 8) {
            eprintln!("[RSX] label write @0x{ea:08X} = 0x{value:08X} (sync fence)");
        }
    }

    /// `cellGcmGetNotifyDataAddress`'s slot gets {time in ns, 0}.
    fn send_notify(&self) {
        let context = self.notify.load(Ordering::Relaxed);
        if context & !7 != NOTIFY_MAIN {
            return;
        }
        let slot = (context & 7) ^ 7;
        let ea = gcm::io_to_ea(NOTIFY_IO + slot * NOTIFY_SLOT);
        if ea != 0 {
            guest::w64(ea, gcm::ms_now().wrapping_mul(1_000_000));
            guest::w64(ea + 8, 0);
        }
    }
}

/// Whether [`Channel::run`] carries `method` out. The rest only changes the [`State`].
#[must_use]
pub const fn has_effect(method: u32) -> bool {
    matches!(
        method,
        nv::SET_REFERENCE
            | nv::CONTEXT_DMA_NOTIFIES
            | nv::CONTEXT_DMA_SEMAPHORE
            | nv::SEMAPHORE_OFFSET
            | nv::NOTIFY
            | nv::BACK_END_RELEASE
            | nv::TEXTURE_READ_RELEASE
    )
}

impl Default for Channel {
    fn default() -> Self {
        Self::new()
    }
}

/// A 16-bit pair in one register: the low half, the high half.
const fn pair(v: u32) -> (u32, u32) {
    (v & 0xFFFF, v >> 16)
}

impl State {
    /// `rsx_state_init`: the registers after a reset, as libgcm sets them up.
    pub fn reset(&mut self) {
        // SAFETY: every field is an integer, a float or an array of them, so zeros are valid.
        unsafe { std::ptr::write_bytes(std::ptr::from_mut(self), 0, 1) };
        /// ALWAYS and KEEP, as GL names them.
        const ALWAYS: u32 = 0x0207;
        const KEEP: u32 = 0x1E00;
        // Not zero: w is 1 in the hardware's constant attributes.
        self.vertex_data4f = [[0.0, 0.0, 0.0, 1.0]; ATTRIBS];
        (self.viewport_w, self.viewport_h) = (1280, 720);
        self.clip_max = 1.0;
        (self.scissor_w, self.scissor_h) = (4096, 4096);
        self.depth_func = 1;
        self.depth_mask = 1;
        self.cull_face = 1;
        // Target A. With none, a title that never writes the register draws depth only.
        self.color_target = 1;
        self.color_mask = 0x0101_0101;
        self.stencil_func = ALWAYS;
        self.stencil_mask = 0xFF;
        self.stencil_write_mask = 0xFF;
        self.stencil_op_fail = KEEP;
        self.stencil_op_zfail = KEEP;
        self.stencil_op_zpass = KEEP;
        self.back_stencil_func = ALWAYS;
        self.back_stencil_mask = 0xFF;
        self.back_stencil_write_mask = 0xFF;
        self.back_stencil_op_fail = KEEP;
        self.back_stencil_op_zfail = KEEP;
        self.back_stencil_op_zpass = KEEP;
        self.alpha_func = ALWAYS;
        // 32-bit colour exports.
        self.shader_control = 0x40;
        self.mark(1);
    }

    /// Sets or clears every group's dirty flag.
    pub fn mark(&mut self, dirty: i32) {
        self.surface_dirty = dirty;
        self.viewport_dirty = dirty;
        self.blend_dirty = dirty;
        self.depth_dirty = dirty;
        self.stencil_dirty = dirty;
        self.color_mask_dirty = dirty;
        self.alpha_dirty = dirty;
        self.shader_dirty = dirty;
        self.vertex_dirty = dirty;
        self.texture_dirty = dirty;
    }

    /// Decodes one method into the registers.
    #[allow(clippy::too_many_lines, reason = "one arm a register")]
    pub fn apply(&mut self, m: u32, v: u32) -> Outcome {
        // Constants and microcode are most of a frame's words, so they are tried first.
        match m {
            nv::PROGRAM..nv::PROGRAM_END => {
                self.program_words(std::iter::once(v));
                return Outcome::Done;
            }
            nv::CONSTANT..nv::CONSTANT_END => {
                self.constant_words((m - nv::CONSTANT) / 4, std::iter::once(v));
                return Outcome::Done;
            }
            _ => {}
        }
        let on = i32::from(v != 0);
        match m {
            nv::PROGRAM_LOAD => {
                self.transform_program_load = v;
                // An instruction is 16 bytes. Past the store the words that follow are dropped.
                self.vp_ucode_write = v.saturating_mul(16);
                self.shader_dirty = 1;
            }
            nv::CONSTANT_LOAD => self.transform_constant_load = v,
            0x0200 => {
                (self.surface_clip_x, self.surface_clip_w) = pair(v);
                self.surface_dirty = 1;
            }
            0x0204 => {
                (self.surface_clip_y, self.surface_clip_h) = pair(v);
                self.surface_dirty = 1;
            }
            0x0208 | 0x0210 | 0x0214 | 0x0218 | 0x0220 | 0x0288 | 0x028C => {
                *match m {
                    0x0208 => &mut self.surface_format,
                    0x0210 => &mut self.surface_color_offset[0],
                    0x0214 => &mut self.surface_zeta_offset,
                    0x0218 => &mut self.surface_color_offset[1],
                    0x0220 => &mut self.color_target,
                    0x0288 => &mut self.surface_color_offset[2],
                    _ => &mut self.surface_color_offset[3],
                } = v;
                self.surface_dirty = 1;
            }
            0x020C => self.surface_color_pitch[0] = v,
            0x021C => self.surface_color_pitch[1] = v,
            0x0280 => self.surface_color_pitch[2] = v,
            0x0284 => self.surface_color_pitch[3] = v,
            0x022C => self.surface_zeta_pitch = v,
            0x0304 | 0x0308 | 0x030C => {
                match m {
                    0x0304 => self.alpha_test_enable = on,
                    0x0308 => self.alpha_func = v,
                    _ => self.alpha_ref = v,
                }
                self.alpha_dirty = 1;
            }
            0x0310 | 0x0314 | 0x0318 | 0x0320 => {
                match m {
                    0x0310 => self.blend_enable = on,
                    0x0314 => self.blend_sfactor = v,
                    0x0318 => self.blend_dfactor = v,
                    _ => self.blend_equation = v,
                }
                self.blend_dirty = 1;
            }
            0x0324 => {
                self.color_mask = v;
                self.color_mask_dirty = 1;
            }
            0x0328 | 0x032C | 0x0330..=0x0364 => {
                match m {
                    0x0328 => self.stencil_test_enable = on,
                    0x032C => self.stencil_write_mask = v,
                    0x0330 => self.stencil_func = v,
                    0x0334 => self.stencil_ref = v,
                    0x0338 => self.stencil_mask = v,
                    0x033C => self.stencil_op_fail = v,
                    0x0340 => self.stencil_op_zfail = v,
                    0x0344 => self.stencil_op_zpass = v,
                    0x0348 => self.two_sided_stencil = on,
                    0x034C => self.back_stencil_write_mask = v,
                    0x0350 => self.back_stencil_func = v,
                    0x0354 => self.back_stencil_ref = v,
                    0x0358 => self.back_stencil_mask = v,
                    0x035C => self.back_stencil_op_fail = v,
                    0x0360 => self.back_stencil_op_zfail = v,
                    0x0364 => self.back_stencil_op_zpass = v,
                    _ => return Outcome::Unknown,
                }
                self.stencil_dirty = 1;
            }
            0x08C0 => (self.scissor_x, self.scissor_w) = pair(v),
            0x08C4 => (self.scissor_y, self.scissor_h) = pair(v),
            // The program's offset, with its location (0 local, 1 main) in the low bits.
            0x08E4 => {
                self.shader_program = v;
                self.fragment_program_addr = v & !3;
                self.shader_dirty = 1;
            }
            0x0900..0x0980 => {
                let t = &mut self.vertex_textures[(m - 0x0900) as usize / 0x20];
                // CONTROL3 (the row pitch) where a fragment unit has CONTROL1.
                if m % 0x20 == 0x10 {
                    t.control3 = v;
                    t.dirty = 1;
                } else if !t.set(m % 0x20, v) {
                    return Outcome::Unknown;
                }
                self.texture_dirty = 1;
            }
            0x0A00 => {
                (self.viewport_x, self.viewport_w) = pair(v);
                self.viewport_dirty = 1;
            }
            0x0A04 => {
                (self.viewport_y, self.viewport_h) = pair(v);
                self.viewport_dirty = 1;
            }
            // The transform: window = ndc * scale + offset. Its z lane is what maps a GL depth
            // range to [0, 1].
            0x0A20..0x0A30 => self.viewport_offset[lane(m)] = f32::from_bits(v),
            0x0A30..0x0A40 => self.viewport_scale[lane(m)] = f32::from_bits(v),
            0x0A6C | 0x0A70 | 0x0A74 => {
                match m {
                    0x0A6C => self.depth_func = v,
                    0x0A70 => self.depth_mask = on,
                    _ => self.depth_test_enable = on,
                }
                self.depth_dirty = 1;
            }
            0x1680..0x16C0 => {
                self.vertex_attribs[(m - 0x1680) as usize / 4].offset = v;
                self.vertex_dirty = 1;
            }
            0x1740..0x1780 => {
                let a = &mut self.vertex_attribs[(m - 0x1740) as usize / 4];
                a.format = v;
                a.ty = v & 0xF;
                a.size = v >> 4 & 0xF;
                a.stride = v >> 8 & 0xFF;
                a.frequency = v >> 16;
                // The size turns the array off, not the type: PSGL writes a bare type into the
                // slots it does not use.
                a.enabled = i32::from(a.size != 0);
                self.vertex_dirty = 1;
            }
            0x1808 => {
                self.in_begin_end = on;
                if v != 0 {
                    self.primitive_type = v;
                    self.begin_epoch = self.begin_epoch.wrapping_add(1);
                    return Outcome::Begin;
                }
            }
            nv::DRAW_ARRAYS => {
                let (first, count) = span(v);
                return Outcome::Draw { first, count };
            }
            0x181C => self.index_array_offset = v,
            0x1820 => self.index_array_dma = v,
            nv::DRAW_INDEX_ARRAY => {
                let (first, count) = span(v);
                return Outcome::DrawIndexed { first, count };
            }
            0x1830 => self.cull_face = v,
            0x1834 => self.front_face = v,
            0x183C => self.cull_face_enable = on,
            0x1840..0x1880 => {
                let t = &mut self.textures[(m - 0x1840) as usize / 4];
                t.control3 = v;
                t.dirty = 1;
                self.texture_dirty = 1;
            }
            0x1A00..0x1C00 => {
                if !self.textures[(m - 0x1A00) as usize / 0x20].set(m % 0x20, v) {
                    return Outcome::Unknown;
                }
                self.texture_dirty = 1;
            }
            // VERTEX_DATA4F_M: what a disabled array feeds every vertex. It is not zero.
            0x1C00..0x1D00 => {
                self.vertex_data4f[(m - 0x1C00) as usize / 16][lane(m)] = f32::from_bits(v);
            }
            0x1D60 => {
                self.shader_control = v;
                self.shader_dirty = 1;
            }
            0x1D8C => self.zstencil_clear_value = v,
            0x1D90 => self.color_clear_value = v,
            nv::CLEAR_SURFACE => return Outcome::Clear { mask: v },
            // Which instruction the program starts at. Without it every draw ran program 0.
            0x1EA0 => {
                self.vp_dirty |= i32::from(self.transform_program_start != v);
                self.transform_program_start = v;
                self.shader_dirty = 1;
            }
            0x1FC0 => self.frequency_divider_op = v,
            // INVALIDATE_L2: the host keeps no such cache.
            0x1FD8 => {}
            0x1FF0 => self.vertex_attrib_input_mask = v,
            0x1FF4 => self.vertex_attrib_output_mask = v,
            0x1FF8 => self.transform_branch_bits = v,
            0xE920 | 0xE924 => return Outcome::Flip,
            _ => return Outcome::Unknown,
        }
        Outcome::Done
    }

    /// Microcode words at the write cursor, kept little-endian. Titles upload a draw's program
    /// again before every draw, so only a word that differs marks the program changed. Words past
    /// the store are dropped and do not move the cursor.
    fn program_words(&mut self, words: impl ExactSizeIterator<Item = u32>) {
        let start = self.vp_ucode_write as usize;
        let room = UCODE_BYTES.saturating_sub(start) / 4;
        let n = words.len().min(room);
        if n == 0 {
            return;
        }
        let (store, _) = self.vp_ucode[start..start + n * 4].as_chunks_mut::<4>();
        let mut changed = 0;
        for (d, w) in store.iter_mut().zip(words) {
            changed |= u32::from_le_bytes(*d) ^ w;
            *d = w.to_le_bytes();
        }
        #[allow(clippy::cast_possible_truncation, reason = "inside the 16 KB store")]
        let end = (start + n * 4) as u32;
        self.vp_ucode_write = end;
        if changed != 0 || end > self.vp_ucode_bytes {
            self.vp_dirty = 1;
        }
        self.vp_ucode_bytes = self.vp_ucode_bytes.max(end);
    }

    /// Constants from word `at` of the upload window. The window's place, `CONSTANT_LOAD`, does
    /// not move by itself. Words past the last constant are dropped.
    fn constant_words(&mut self, at: u32, words: impl ExactSizeIterator<Item = u32>) {
        let start = (self.transform_constant_load as usize)
            .saturating_mul(4)
            .saturating_add(at as usize);
        let end = start.saturating_add(words.len()).min(CONSTANTS * 4);
        if start >= end {
            return;
        }
        let store = &mut self.vertex_constants.as_flattened_mut()[start..end];
        for (d, w) in store.iter_mut().zip(words) {
            *d = f32::from_bits(w);
        }
        #[allow(clippy::cast_possible_truncation, reason = "below 512")]
        let (lo, hi) = ((start / 4) as u32, ((end - 1) / 4) as u32);
        if self.vertex_constants_dirty == 0 {
            (self.vertex_constants_lo, self.vertex_constants_hi) = (lo, hi);
            self.vertex_constants_dirty = 1;
        } else {
            self.vertex_constants_lo = self.vertex_constants_lo.min(lo);
            self.vertex_constants_hi = self.vertex_constants_hi.max(hi);
        }
    }

    /// An incrementing run from `method` that stays inside the microcode or the constant window
    /// (it may open with the constants' load slot): a title that sends its programs again for
    /// every draw makes five million such words a second. False, with nothing done, for any other.
    pub fn vp_run(&mut self, method: u32, be: &[[u8; 4]]) -> bool {
        #[allow(
            clippy::cast_possible_truncation,
            reason = "a command holds 2047 words"
        )]
        let end = method.saturating_add(be.len() as u32 * 4);
        let words = |from: usize| be[from..].iter().map(|w| u32::from_be_bytes(*w));
        match method {
            nv::PROGRAM..nv::PROGRAM_END if end <= nv::PROGRAM_END => self.program_words(words(0)),
            nv::CONSTANT_LOAD if end <= nv::CONSTANT_END && !be.is_empty() => {
                self.transform_constant_load = u32::from_be_bytes(be[0]);
                self.constant_words(0, words(1));
            }
            nv::CONSTANT..nv::CONSTANT_END if end <= nv::CONSTANT_END => {
                self.constant_words((method - nv::CONSTANT) / 4, words(0));
            }
            _ => return false,
        }
        true
    }
}

impl super::state::Texture {
    /// Register `at` (a byte offset) of the unit's block of eight.
    fn set(&mut self, at: u32, v: u32) -> bool {
        *match at {
            // Bit 31 is not an address bit: with it a texture missed its IO page.
            0x00 => {
                self.offset = v & 0x7FFF_FFFF;
                self.dirty = 1;
                return true;
            }
            0x04 => &mut self.format,
            0x08 => &mut self.address,
            0x0C => &mut self.control0,
            0x10 => &mut self.control1,
            0x14 => &mut self.filter,
            0x18 => &mut self.image_rect,
            0x1C => &mut self.border_color,
            _ => return false,
        } = v;
        self.dirty = 1;
        true
    }
}

/// The vector lane a register of a four-word group holds.
const fn lane(m: u32) -> usize {
    (m >> 2 & 3) as usize
}

const _: () = assert!(0x0900 + VERTEX_TEXTURES * 0x20 == 0x0980);
const _: () = assert!(0x1A00 + TEXTURES * 0x20 == 0x1C00 && 0x1740 + ATTRIBS * 4 == 0x1780);

/// cellGcmSys's tables and clock, and what else a release touches.
#[cfg(not(test))]
mod gcm {
    pub use crate::spu::spurs_sched::ffi::ph_spurs_rsx_release as spurs_release;
    pub use crate::timeline::event as timeline;

    pub use crate::clock::ms as ms_now;
    pub use crate::rsx::gcm::{io_to_ea, window as labels};
}

#[cfg(test)]
mod gcm {
    use std::cell::RefCell;

    thread_local!(pub static WOKEN: RefCell<Vec<u32>> = const { RefCell::new(Vec::new()) });

    pub fn labels() -> u32 {
        0x1000
    }
    pub fn io_to_ea(io: u32) -> u32 {
        match io {
            0x0F10_0000..0x0F20_0000 => io - 0x0F10_0000 + 0x8000,
            0..0x1000 => io + 0x4000,
            _ => 0,
        }
    }
    pub fn ms_now() -> u64 {
        0x1_0000_0001
    }
    pub fn spurs_release(ea: u32) {
        WOKEN.with_borrow_mut(|v| v.push(ea));
    }
    pub fn timeline(_kind: u8, _a: u32, _b: u32) {}
}

#[cfg(test)]
mod tests;

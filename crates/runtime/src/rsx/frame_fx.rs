//! Frame inputs and flash lights for replacement pixel shaders: the bookkeeping behind the Vulkan
//! backend's `vulkan::engine::inputs` and `vulkan::engine::stores`, documented in
//! `rsx_draw_engine.h` under "Frame inputs" and "Flash lights".
//!
//! A replacement program names what it reads: `rsx_scene_depth` (a copy of its pass's depth),
//! `rsx_scene_color` (a copy of its first colour target), `rsx_fx_lights` (the flash-light
//! buffer), `rsx_history` (its own first colour target as the last frame's draw of it left it:
//! a temporal pass's history, saved right after that draw, so before a HUD drawn over it; a pass
//! that declares `rsx_history_out` stores it there itself, and the backend copies nothing), and
//! `RSX_KEEP_UNIT_<n>` keeps the texture on its unit n for later programs (up to two units). This
//! module decides, per draw, which copies the backend must take and which earlier ones it can
//! bind again; the backend only records the Vulkan commands.
//!
//! The depth copy is the expensive one (a copy outside the pass, so a pass break). Particles
//! draw with depth writes off, so the passes a frame's effects break into see the same depth:
//! a copy stays good until something writes that depth target (a draw with depth writes, a
//! clear, a blit), the target or the copy is released, or the frame is presented. Two targets
//! are remembered (the full-size and the half-size effects pass alternate).

/// The program reads a copy of its pass's depth.
pub const DEPTH: u32 = 1;
/// The program reads a copy of its first colour target.
pub const COLOR: u32 = 2;
/// The program adds to or reads the flash-light buffer.
pub const LIGHTS: u32 = 4;
/// The program reads its target as its own draw left it last frame (`rsx_history`).
pub const PREVIOUS: u32 = 8;
/// The program stores the colour it returns as next frame's history itself
/// (`rsx_history_out`, rgba8), so the backend needn't copy its target after the draw.
pub const HISTORY_OUT: u32 = 16;
/// With HDR output, the program stores its picture from before the HUD and its highlights
/// (`rsx_hdr_gain`, rgba8) for the presentation pass to take past paper white.
pub const HDR_GAIN: u32 = 32;

/// The sub-pixel offset, in pixels of the image drawn, for the scene draws of frame `frame`
/// while a temporal pass reads `rsx_history`: the 2, 3 Halton sequence's first `cycle` points
/// ([`jitter_cycle`]), centred on the pixel (each in -0.5..0.5). Over a cycle they cover the pixel
/// evenly, so the pass's running average converges on a supersampled image.
#[must_use]
pub fn jitter(frame: u32, cycle: u32) -> (f32, f32) {
    let halton = |mut i: u32, base: u32| {
        let (mut f, mut r) = (1.0f32, 0.0f32);
        while i > 0 {
            f /= base as f32;
            r += f * (i % base) as f32;
            i /= base;
        }
        r
    };
    let i = frame % cycle + 1;
    (halton(i, 2) - 0.5, halton(i, 3) - 0.5)
}

/// Frames until the offsets repeat, for a picture `sharper` times the scene's scale each way: 8 for
/// each of its pixels in one of the scene's, so that every one of them is hit as often.
#[must_use]
pub fn jitter_cycle(sharper: f32) -> u32 {
    let pixels = sharper.clamp(1.0, 4.0).powi(2);
    // Less what a scale and its inverse leave over.
    (8.0f32.mul_add(pixels, -1e-3)).ceil() as u32
}

/// What a program's HLSL asks for: the `DEPTH | COLOR | LIGHTS` bits, and the units whose
/// textures it keeps for later programs: the first `RSX_KEEP_UNIT_<n>` as n + 1 in the low byte
/// (later programs read it as `rsx_kept_tex`, t62), a second as m + 1 in the next byte
/// (`rsx_kept_tex2`, t59); 0 for none.
#[must_use]
pub fn program_inputs(hlsl: &str, lights_ok: bool, max_units: u32) -> (u32, u32) {
    let mut need = 0;
    if hlsl.contains("rsx_scene_depth") {
        need |= DEPTH;
    }
    if hlsl.contains("rsx_scene_color") {
        need |= COLOR;
    }
    if lights_ok && hlsl.contains("rsx_fx_lights") {
        need |= LIGHTS;
    }
    if hlsl.contains("rsx_history") {
        need |= PREVIOUS;
    }
    if hlsl.contains("rsx_history_out") {
        need |= HISTORY_OUT;
    }
    if hlsl.contains("rsx_hdr_gain") {
        need |= HDR_GAIN;
    }
    let mut units = hlsl.match_indices("RSX_KEEP_UNIT_").filter_map(|(i, _)| {
        let digits: String = hlsl[i + 14..]
            .chars()
            .take_while(char::is_ascii_digit)
            .collect();
        digits.parse::<u32>().ok().filter(|&u| u < max_units)
    });
    let first = units.next().map_or(0, |u| u + 1);
    let second = units.find(|&u| u + 1 != first).map_or(0, |u| u + 1);
    (need, first | (second << 8))
}

/// What the backend does for a draw that needs frame inputs ([`FrameFx::plan`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct Plan {
    /// The open pass already has every input: nothing to do.
    pub done: u32,
    /// Take a forced copy of the depth target.
    pub copy_depth: u32,
    /// Bind this earlier depth copy instead (0: none).
    pub reuse_depth: u32,
    /// Take a copy of the colour target.
    pub copy_color: u32,
}

/// The backend's frame-input state (one, on the render thread).
#[derive(Debug, Default)]
pub struct FrameFx {
    /// Engine handles bound now: the depth copy, the colour copy, the kept texture.
    pub depth: u32,
    pub color: u32,
    pub kept: u32,
    /// Inputs taken for the open pass, and its framebuffer.
    have: u32,
    fb: u64,
    /// Remembered depth copies: the target, the copy, whether it is still good.
    zsrc: [u32; 2],
    zcopy: [u32; 2],
    zok: [bool; 2],
    zturn: u32,
    /// Flash lights: a present since the last turn, frames turned, buffer zeroed.
    unturned: bool,
    turned: u32,
    zeroed: bool,
    /// Copies taken and depth copies reused, for the log.
    pub copies: u64,
    pub reused: u64,
}

/// A flash-light turn the backend records ([`FrameFx::lights_turn`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Turn {
    /// Zero the whole buffer first (its first turn).
    pub zero: bool,
    /// Byte offset of the history slot the open frame's tiles go to.
    pub slot: u32,
    /// The frame count to write to the header.
    pub frame: u32,
}

/// Bytes of the open frame's tiles, of one history slot's header, and slots in the ring.
pub const TILES: u32 = 256;
pub const SLOT_HEADER: u32 = 32;
pub const HISTORY: u32 = 8;
/// Where the emissive lights start (16 screen tiles of 8 words, summed by the material passes
/// and read the same frame) and their size: after the header, open tiles, the ring and 256
/// bytes for passes to share. Zeroed at every turn.
pub const EMISSIVE_AT: u32 = 16 + TILES + HISTORY * (SLOT_HEADER + TILES) + 256;
pub const EMISSIVE_BYTES: u32 = 512;
/// Bytes from here on are for the passes to keep across frames (never zeroed after the first
/// turn): Aphelion's merged emissive lights take the first 1120 (two sets and a scratch).
pub const KEEP_AT: u32 = 4096;
/// The buffer's size: everything above, then free bytes up to 8 KiB.
pub const LIGHT_BYTES: u32 = 8192;
const _: () = assert!(EMISSIVE_AT + EMISSIVE_BYTES <= KEEP_AT && KEEP_AT < LIGHT_BYTES);
/// Aphelion's merged emissive lights: two sets and a scratch at the start of the kept bytes.
pub const MERGE_AT: u32 = KEEP_AT;
pub const MERGE_BYTES: u32 = 1120;
/// Contacts: things moving through the scene this frame that a game hands the water passes
/// ([`set_contacts`]), uploaded at each turn: a 16-byte header (the count as a u32, then three
/// floats the game chooses) and up to [`CONTACTS_MAX`] records of 8 floats.
pub const CONTACTS_AT: u32 = 6144;
pub const CONTACTS_MAX: usize = 32;
pub const CONTACT_BYTES: u32 = 32;
pub const CONTACTS_BYTES: u32 = 16 + CONTACTS_MAX as u32 * CONTACT_BYTES;
/// Every claimed range of the flash-light buffer, as (name, first byte, bytes): a new user adds
/// its range here, and a test fails if two overlap or one runs past [`LIGHT_BYTES`].
pub const RANGES: [(&str, u32, u32); 9] = [
    ("header", 0, 16),
    ("open tiles", 16, TILES),
    ("history ring", 16 + TILES, HISTORY * (SLOT_HEADER + TILES)),
    (
        "shared (Aphelion: shockwaves, water impacts)",
        16 + TILES + HISTORY * (SLOT_HEADER + TILES),
        256,
    ),
    ("emissive lights", EMISSIVE_AT, EMISSIVE_BYTES),
    (
        "Aphelion's blast lights, fog and second shockwave set",
        EMISSIVE_AT + EMISSIVE_BYTES,
        KEEP_AT - EMISSIVE_AT - EMISSIVE_BYTES,
    ),
    ("merged emissive lights", MERGE_AT, MERGE_BYTES),
    // Aphelion blast_fx.hlsl MUZ_AT..MUZ_END: the hero's last muzzle flash, kept between frames.
    (
        "Aphelion's weapon fire muzzle record",
        MERGE_AT + MERGE_BYTES,
        48,
    ),
    ("contacts", CONTACTS_AT, CONTACTS_BYTES),
];

struct Contacts {
    head: [f32; 3],
    recs: [[f32; 8]; CONTACTS_MAX],
    n: usize,
}
static CONTACTS: std::sync::Mutex<Contacts> = std::sync::Mutex::new(Contacts {
    head: [0.0; 3],
    recs: [[0.0; 8]; CONTACTS_MAX],
    n: 0,
});

/// This frame's contacts (any thread; at most [`CONTACTS_MAX`] kept): the next turn uploads
/// them once, then the buffer holds none until they are set again.
pub fn set_contacts(head: [f32; 3], recs: &[[f32; 8]]) {
    let mut c = CONTACTS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let n = recs.len().min(CONTACTS_MAX);
    c.head = head;
    c.recs[..n].copy_from_slice(&recs[..n]);
    c.n = n;
}

/// The contacts for a turn as the bytes to put at [`CONTACTS_AT`] (little-endian words), and
/// how many of them to put: the header and the records set since the last turn (none if none
/// were). Takes them.
pub fn take_contacts(out: &mut [u8; CONTACTS_BYTES as usize]) -> u32 {
    let mut c = CONTACTS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let n = std::mem::take(&mut c.n);
    #[allow(clippy::cast_possible_truncation)] // at most CONTACTS_MAX
    let words = std::iter::once((n as u32).to_le_bytes())
        .chain(c.head.iter().map(|v| v.to_le_bytes()))
        .chain(c.recs[..n].iter().flatten().map(|v| v.to_le_bytes()));
    let mut len = 0;
    for (d, w) in out.as_chunks_mut::<4>().0.iter_mut().zip(words) {
        *d = w;
        len += 4;
    }
    len
}

impl FrameFx {
    #[must_use]
    pub fn new() -> Self {
        Self {
            unturned: true,
            ..Self::default()
        }
    }

    /// The open render pass ended: the next draw that needs inputs takes or binds them again.
    pub const fn pass_ended(&mut self) {
        self.have = 0;
    }

    /// The frame was presented: depth copies are stale and the flash lights turn.
    pub const fn presented(&mut self) {
        self.zok = [false; 2];
        self.unturned = true;
    }

    /// Something wrote depth target `depth`.
    pub fn depth_written(&mut self, depth: u32) {
        if depth == 0 {
            return;
        }
        for i in 0..2 {
            if self.zsrc[i] == depth {
                self.zok[i] = false;
            }
        }
    }

    /// The backend released engine object `handle`.
    pub fn released(&mut self, handle: u32) {
        if handle == 0 {
            return;
        }
        // A bound input's handle can be given to another object: it is bound again when wanted.
        for b in [&mut self.depth, &mut self.color, &mut self.kept] {
            if *b == handle {
                *b = 0;
            }
        }
        for i in 0..2 {
            if self.zsrc[i] == handle || self.zcopy[i] == handle {
                self.zok[i] = false;
            }
        }
    }

    /// A draw needing `need` (`DEPTH | COLOR`) into framebuffer `fb`, with depth target
    /// `depth` (0: none) whose snapshot image is now `surface`, inside a pass or not.
    #[must_use]
    pub fn plan(&self, need: u32, depth: u32, surface: u32, in_pass: bool, fb: u64) -> Plan {
        let mut p = Plan::default();
        if in_pass && self.fb == fb && self.have & need == need {
            p.done = 1;
            return p;
        }
        if need & DEPTH != 0 && depth != 0 {
            let e = usize::from(depth == self.zsrc[1]);
            if self.zok[e]
                && self.zsrc[e] == depth
                && self.zcopy[e] != 0
                && surface == self.zcopy[e]
            {
                p.reuse_depth = self.zcopy[e];
            } else {
                p.copy_depth = 1;
            }
        }
        p.copy_color = u32::from(need & COLOR != 0);
        p
    }

    /// After [`Self::plan`]: the backend took (or reused) depth copy `d` of `depth` and colour copy
    /// `c` (0 for none) for a draw needing `need` into `fb`. True when the bound inputs changed
    /// (the descriptors must be written again).
    pub fn taken(&mut self, plan: Plan, need: u32, depth: u32, d: u32, c: u32, fb: u64) -> bool {
        if plan.copy_depth != 0 {
            let r = if depth == self.zsrc[0] {
                0
            } else if depth == self.zsrc[1] {
                1
            } else {
                self.zturn = self.zturn.wrapping_add(1);
                (self.zturn & 1) as usize
            };
            self.zsrc[r] = depth;
            self.zcopy[r] = d;
            self.zok[r] = d != 0;
        }
        if plan.reuse_depth != 0 {
            self.reused += 1;
        }
        // A depth-only draw that reused its copy leaves the colour copy as it was.
        let color = if need & COLOR != 0 { c } else { self.color };
        let changed = d != self.depth || color != self.color;
        self.depth = d;
        self.color = color;
        self.have = need;
        self.fb = fb;
        if plan.copy_depth != 0 || plan.copy_color != 0 {
            self.copies += 1;
        }
        changed
    }

    /// A program that keeps a unit drew with texture `tex` there. True when it changed.
    pub const fn keep(&mut self, tex: u32) -> bool {
        if self.kept == tex {
            return false;
        }
        self.kept = tex;
        true
    }

    /// A flash-light turn is due (a present since the last one).
    #[must_use]
    pub const fn lights_pending(&self) -> bool {
        self.unturned
    }

    /// A flash-light draw: the turn to record, the first such draw after a present only.
    pub const fn lights_turn(&mut self) -> Option<Turn> {
        if !self.unturned {
            return None;
        }
        self.unturned = false;
        let t = Turn {
            zero: !self.zeroed,
            slot: 16 + TILES + (self.turned % HISTORY) * (SLOT_HEADER + TILES),
            frame: self.turned.wrapping_add(1),
        };
        self.zeroed = true;
        self.turned = self.turned.wrapping_add(1);
        Some(t)
    }
}

/// The flash lights' clock in ms when a replay drives it (the capture's own), else unset.
static CLOCK_MS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(u64::MAX);

/// Drive the flash lights' clock (a replay, with the capture's time) or hand it back to the
/// live clock (`None`). Their fades then follow the recorded game, not the replay's speed.
pub fn set_clock_ms(ms: Option<u64>) {
    CLOCK_MS.store(ms.unwrap_or(u64::MAX), std::sync::atomic::Ordering::Relaxed);
}

/// The time to stamp a flash-light turn with: the driven clock, else `live` (the backend's).
#[must_use]
pub fn now_ms(live: u32) -> u32 {
    match CLOCK_MS.load(std::sync::atomic::Ordering::Relaxed) {
        u64::MAX => live,
        // The buffer keeps 32-bit ms and reads ages with wrapping subtraction.
        #[allow(clippy::cast_possible_truncation)]
        ms => ms as u32,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn programs_name_their_inputs() {
        let t = "Texture2D rsx_scene_depth : register(t60);\n// RSX_KEEP_UNIT_1: the G-buffer\n";
        assert_eq!(program_inputs(t, true, 16), (DEPTH, 2));
        assert_eq!(
            program_inputs("rsx_scene_color rsx_fx_lights", true, 16),
            (COLOR | LIGHTS, 0)
        );
        assert_eq!(program_inputs("rsx_fx_lights", false, 16), (0, 0));
        assert_eq!(program_inputs("rsx_history", false, 16), (PREVIOUS, 0));
        assert_eq!(
            program_inputs("rsx_history rsx_history_out", false, 16),
            (PREVIOUS | HISTORY_OUT, 0)
        );
        assert_eq!(program_inputs("rsx_hdr_gain", false, 16), (HDR_GAIN, 0));
        assert_eq!(program_inputs("RSX_KEEP_UNIT_16", true, 16), (0, 0));
        assert_eq!(program_inputs("RSX_KEEP_UNIT_x", true, 16), (0, 0));
        // A second unit kept goes in the next byte; the same unit twice is one.
        assert_eq!(
            program_inputs("RSX_KEEP_UNIT_1 RSX_KEEP_UNIT_5", true, 16),
            (0, 2 | (6 << 8))
        );
        assert_eq!(
            program_inputs("RSX_KEEP_UNIT_1 RSX_KEEP_UNIT_1", true, 16),
            (0, 2)
        );
    }

    #[test]
    fn jitter_covers_the_pixel() {
        let pts: Vec<_> = (0..8).map(|i| jitter(i, 8)).collect();
        assert_eq!(pts[0], (0.0, 1.0 / 3.0 - 0.5));
        assert_eq!(jitter(8, 8), pts[0]);
        assert_eq!([1.0, 1.5, 2.0, 9.0].map(jitter_cycle), [8, 18, 32, 128]);
        // A longer cycle starts with the same points and goes on.
        assert_eq!(jitter(5, 32), pts[5]);
        assert_ne!(jitter(8, 32), pts[0]);
        let (mx, my) = pts.iter().fold((0.0, 0.0), |(a, b), p| (a + p.0, b + p.1));
        assert!(
            (mx / 8.0f32).abs() < 0.07 && (my / 8.0f32).abs() < 0.07,
            "{mx} {my}"
        );
        assert!(pts.iter().all(|p| p.0.abs() <= 0.5 && p.1.abs() <= 0.5));
    }

    #[test]
    fn a_depth_copy_is_reused_until_the_depth_changes() {
        let mut f = FrameFx::new();
        let p = f.plan(DEPTH, 7, 0, false, 1);
        assert_eq!(p.copy_depth, 1);
        assert!(f.taken(p, DEPTH, 7, 70, 0, 1));
        // Same pass: nothing to do.
        assert_eq!(f.plan(DEPTH, 7, 70, true, 1).done, 1);
        // Next pass: bind the copy again.
        f.pass_ended();
        let p = f.plan(DEPTH, 7, 70, true, 2);
        assert_eq!((p.copy_depth, p.reuse_depth), (0, 70));
        assert!(!f.taken(p, DEPTH, 7, 70, 0, 2));
        assert_eq!(f.reused, 1);
        // A depth write, a release or a present ends it.
        f.pass_ended();
        f.depth_written(7);
        assert_eq!(f.plan(DEPTH, 7, 70, true, 3).copy_depth, 1);
        let p = f.plan(DEPTH, 7, 70, false, 3);
        f.taken(p, DEPTH, 7, 70, 0, 3);
        f.pass_ended();
        f.presented();
        assert_eq!(f.plan(DEPTH, 7, 70, true, 3).copy_depth, 1);
        // A copy whose image the depth target swapped out is not reused.
        let p = f.plan(DEPTH, 7, 70, false, 3);
        f.taken(p, DEPTH, 7, 70, 0, 3);
        f.pass_ended();
        assert_eq!(f.plan(DEPTH, 7, 71, true, 4).copy_depth, 1);
    }

    #[test]
    fn a_released_kept_texture_is_kept_again_under_its_reused_number() {
        let mut f = FrameFx::new();
        assert!(f.keep(9));
        assert!(!f.keep(9));
        // Texture 9 is freed and its number given to another texture: keeping it binds again.
        f.released(9);
        assert_eq!(f.kept, 0);
        assert!(f.keep(9));
    }

    #[test]
    fn two_depth_targets_keep_their_copies() {
        let mut f = FrameFx::new();
        for (z, c) in [(7, 70), (8, 80)] {
            let p = f.plan(DEPTH, z, 0, false, 1);
            f.taken(p, DEPTH, z, c, 0, 1);
            f.pass_ended();
        }
        assert_eq!(f.plan(DEPTH, 7, 70, false, 1).reuse_depth, 70);
        assert_eq!(f.plan(DEPTH, 8, 80, false, 1).reuse_depth, 80);
    }

    #[test]
    fn colour_is_copied_every_pass() {
        let mut f = FrameFx::new();
        let p = f.plan(COLOR | DEPTH, 7, 0, false, 1);
        f.taken(p, COLOR | DEPTH, 7, 70, 90, 1);
        f.pass_ended();
        let p = f.plan(COLOR | DEPTH, 7, 70, false, 2);
        assert_eq!((p.reuse_depth, p.copy_color), (70, 1));
    }

    #[test]
    fn a_driven_clock_stamps_the_turns_until_handed_back() {
        assert_eq!(now_ms(7), 7);
        set_clock_ms(Some(1234));
        assert_eq!(now_ms(7), 1234);
        set_clock_ms(Some(u64::from(u32::MAX) + 5));
        assert_eq!(now_ms(7), 4);
        set_clock_ms(None);
        assert_eq!(now_ms(7), 7);
    }

    #[test]
    fn the_buffers_claimed_ranges_never_overlap_and_fit() {
        let mut r = RANGES;
        r.sort_by_key(|e| e.1);
        for w in r.windows(2) {
            assert!(w[0].1 + w[0].2 <= w[1].1, "{} runs into {}", w[0].0, w[1].0);
        }
        for (name, at, n) in r {
            assert!(at + n <= LIGHT_BYTES, "{name} runs past the buffer");
            assert_eq!(at % 16, 0, "{name} isn't 16-byte aligned");
        }
        assert_eq!(EMISSIVE_AT, r[4].1);
    }

    #[test]
    fn contacts_go_up_once_after_they_are_set() {
        let mut b = [0u8; CONTACTS_BYTES as usize];
        set_contacts([1.0, 2.0, 3.0], &[[4.0; 8]; CONTACTS_MAX + 3]);
        assert_eq!(take_contacts(&mut b), CONTACTS_BYTES);
        assert_eq!(u32::from_le_bytes(b[0..4].try_into().unwrap()), 32);
        assert_eq!(f32::from_le_bytes(b[4..8].try_into().unwrap()), 1.0);
        assert_eq!(f32::from_le_bytes(b[16..20].try_into().unwrap()), 4.0);
        // Taken: the next turn writes a header with none.
        assert_eq!(take_contacts(&mut b), 16);
        assert_eq!(u32::from_le_bytes(b[0..4].try_into().unwrap()), 0);
        set_contacts([0.0; 3], &[[5.0; 8]]);
        assert_eq!(take_contacts(&mut b), 48);
    }

    #[test]
    fn lights_turn_once_a_frame_through_the_ring() {
        let mut f = FrameFx::new();
        let t = f.lights_turn().unwrap();
        assert_eq!((t.zero, t.slot, t.frame), (true, 272, 1));
        assert!(f.lights_turn().is_none());
        f.presented();
        let t = f.lights_turn().unwrap();
        assert_eq!((t.zero, t.slot, t.frame), (false, 272 + 288, 2));
        for _ in 0..7 {
            f.presented();
            f.lights_turn();
        }
        f.presented();
        assert_eq!(f.lights_turn().unwrap().slot, 272 + 288);
        assert_eq!(
            (EMISSIVE_AT, EMISSIVE_BYTES, KEEP_AT, LIGHT_BYTES),
            (2832, 512, 4096, 8192)
        );
    }
}

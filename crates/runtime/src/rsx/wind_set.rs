//! Which vertex arrays sway with the foliage wind (`rsx_draw_engine_set_wind`), and how.
//!
//! Every pass of a plant (depth, shadow, colour, glow) has to sway alike or they no longer
//! meet, so the wind goes to vertex arrays, not to pipelines: an array (attribute 0's offset
//! register mixed with its format, `a`, never 0) is marked once something says it is foliage,
//! and from then on every draw of it gets the wind, in whatever pass. Two things mark: a
//! pipeline whose vertex program carries `// ph_wind_mark` (the alpha-tested canopies, with
//! the [`CANOPY`] sway), and the mesh hook, for a draw of a surface its pack's `wind.txt` lists
//! ([`rsx_draw_engine_wind_mark`](super::ffi::rsx_draw_engine_wind_mark), for ferns, grass and
//! moss, which share their programs with ground and walls), with the sway it measured on the
//! surface. A mark lands after the draw's constants are set, so it takes effect from the next
//! draw of the array (the next frame at the latest).
//!
//! What a swaying draw gets is one 32-bit word in `vp_posscale.w` ([`code`], read back by
//! `perihelion_mesh::wind`): positions are in each array's own units (16-bit integer formats
//! reach the program as -32767..32767), so the sway carries its height and anchor with it.
//!
//! Open addressing over [`SIZE`] slots, emptied whole when 3/4 full (arrays come back marked
//! within a frame). The draw engine's thread is the only one that reads or writes it, so the
//! atomics are relaxed: they only make the statics `Sync`.

use std::sync::atomic::{AtomicU32, Ordering::Relaxed};

/// Slots (a power of two).
pub const SIZE: usize = 8192;

static KEYS: [AtomicU32; SIZE] = [const { AtomicU32::new(0) }; SIZE];
static VALS: [AtomicU32; SIZE] = [const { AtomicU32::new(0) }; SIZE];
static COUNT: AtomicU32 = AtomicU32::new(0);
/// The array of the draw in progress (0: none, or the wind is off).
static CUR: AtomicU32 = AtomicU32::new(0);
/// The last strength's bits and its field ([`strength_field`]), so the log runs once.
static STRENGTH: AtomicU32 = AtomicU32::new(0);
static STRENGTH_FIELD: AtomicU32 = AtomicU32::new(0);
/// The strength of the engine's latest draw (float bits, 0: off), for [`word`].
static STRENGTH_NOW: AtomicU32 = AtomicU32::new(0);

/// The canopies' sway (pipeline marks): full at 1.5 units above the origin, which is where
/// the canopy programs' float positions keep a tree's base.
pub const CANOPY: u32 = code(1.5, 0.0, false);

const fn slot(a: u32) -> usize {
    (a.wrapping_mul(2_654_435_761) as usize) & (SIZE - 1)
}

/// A sway's word without its strength: bits 0-15 `anchor` (half float; the height the sway
/// starts from, the base or for `hanging` the top), 16-23 `height` (the rise over which it
/// grows to full, `2^(c/8 - 8)` units, so 1/256 to about 2^24), 31 `hanging` (it grows
/// downwards). Bits 24-30 are the strength's ([`with_strength`]).
#[must_use]
pub const fn code(height: f32, anchor: f32, hanging: bool) -> u32 {
    let h = if height > 0.0 { height } else { 1.0 };
    // log2 by the exponent and a first-order mantissa (within 0.09 of a step of 1/8).
    let bits = h.to_bits();
    let e = ((bits >> 23) & 0xff) as i32 - 127;
    let m = (bits & 0x7f_ffff) as f32 / 8_388_608.0;
    let l = e as f32 + m;
    let c = (l + 8.0) * 8.0 + 0.5;
    let c = if c < 0.0 {
        0
    } else if c > 255.0 {
        255
    } else {
        c as u32
    };
    (hanging as u32) << 31 | c << 16 | half(anchor) as u32
}

/// `f` as a half float (rounded toward zero, clamped to ±65504).
const fn half(f: f32) -> u16 {
    let f = if f > 65504.0 {
        65504.0
    } else if f < -65504.0 {
        -65504.0
    } else {
        f
    };
    let b = f.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let e = ((b >> 23) & 0xff) as i32 - 127 + 15;
    if e <= 0 {
        return sign;
    }
    sign | ((e as u16) << 10) | ((b >> 13) & 0x3ff) as u16
}

/// The strength's field: `2^((s - 64) / 8)` scales the sway (64 is 1), kept within 1-126 so
/// the word never reads as a NaN or a denormal float.
fn strength_field(strength: f32) -> u32 {
    let s = (64.0 + 8.0 * strength.log2()).round();
    if s.is_nan() {
        64
    } else {
        s.clamp(1.0, 126.0) as u32
    }
}

/// `v` (a [`code`]) at `strength` (its float bits; 0 is off).
fn with_strength(v: u32, strength: u32) -> u32 {
    if strength == 0 || v == 0 {
        return 0;
    }
    if STRENGTH.load(Relaxed) != strength {
        STRENGTH_FIELD.store(strength_field(f32::from_bits(strength)), Relaxed);
        STRENGTH.store(strength, Relaxed);
    }
    v & !(0x7f << 24) | STRENGTH_FIELD.load(Relaxed) << 24
}

/// Array `a`'s sway (0: not marked). `add`: an unmarked array is marked with it first, a
/// marked one keeps its own unless `replace`.
fn get(a: u32, add: u32, replace: bool) -> u32 {
    let mut i = slot(a);
    loop {
        match KEYS[i].load(Relaxed) {
            x if x == a => {
                if replace && add != 0 {
                    VALS[i].store(add, Relaxed);
                    return add;
                }
                return VALS[i].load(Relaxed);
            }
            0 => break,
            _ => i = (i + 1) & (SIZE - 1),
        }
    }
    if add == 0 {
        return 0;
    }
    if COUNT.load(Relaxed) as usize >= SIZE / 4 * 3 {
        clear();
        i = slot(a);
    }
    KEYS[i].store(a, Relaxed);
    VALS[i].store(add, Relaxed);
    COUNT.fetch_add(1, Relaxed);
    add
}

/// Whether array `a` (not 0) is marked.
#[must_use]
pub fn has(a: u32) -> bool {
    get(a, 0, false) != 0
}

/// Forgets every mark.
pub fn clear() {
    for s in &KEYS {
        s.store(0, Relaxed);
    }
    COUNT.store(0, Relaxed);
}

/// A draw of array `a` (0 when the wind is off) with a pipeline whose wind bits are `bits`
/// (1: its program sways, 2: it marks foliage) at `strength` (float bits): notes `a` for
/// [`mark`] and gives the draw's `vp_posscale.w` word (0: no sway).
pub fn draw(a: u32, bits: u8, strength: u32) -> u32 {
    STRENGTH_NOW.store(strength, Relaxed);
    CUR.store(a, Relaxed);
    if a == 0 || bits & 1 == 0 {
        return 0;
    }
    let v = get(a, if bits & 2 != 0 { CANOPY } else { 0 }, false);
    with_strength(v, strength)
}

/// `v` (a [`code`]) as a draw's `vp_posscale.w` word at the wind's current strength (0: the
/// wind is off): for a draw the mesh hook knows sways, whatever its array.
#[must_use]
pub fn word(v: u32) -> u32 {
    with_strength(v, STRENGTH_NOW.load(Relaxed))
}

/// Marks the array of the draw in progress as foliage with sway `v` (a [`code`]). Nothing when
/// the wind is off.
pub fn mark(v: u32) {
    let a = CUR.load(Relaxed);
    if a != 0 && v != 0 {
        get(a, v, true);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const ONE: u32 = 0x3f80_0000;

    /// One test owns the shared set (tests run in parallel otherwise).
    #[test]
    fn arrays_sway_once_marked_by_a_pipeline_or_a_draw() {
        clear();
        // A plain program on an unmarked array: no sway, nothing marked.
        assert_eq!(draw(0x11, 1, ONE), 0);
        assert!(!has(0x11));
        // The hook marks the draw in progress with its sway: the array's next draw has it.
        let fern = code(3000.0, -120.0, false);
        mark(fern);
        assert_eq!(draw(0x11, 1, ONE), fern | 64 << 24);
        // A program that doesn't sway never gets it, marked array or not.
        assert_eq!(draw(0x11, 0, ONE), 0);
        // A marking pipeline marks its own array with the canopy sway, but keeps a measured one.
        assert_eq!(draw(0x23, 3, ONE), CANOPY | 64 << 24);
        assert_eq!(draw(0x23, 1, ONE), CANOPY | 64 << 24);
        assert_eq!(draw(0x11, 3, ONE), fern | 64 << 24);
        // Strength 30 scales it by 2^(39/8) (close to 30); strength 0 is off.
        assert_eq!(draw(0x23, 1, 30f32.to_bits()) >> 24 & 0x7f, 103);
        assert_eq!(draw(0x23, 1, 0), 0);
        // A hook's word for a draw: the sway at the latest draw's strength (0: off).
        assert_eq!(word(fern), 0);
        draw(0x11, 1, ONE);
        assert_eq!(word(fern), fern | 64 << 24);
        // With the wind off nothing is noted, so a mark goes nowhere.
        assert_eq!(draw(0, 3, ONE), 0);
        mark(fern);
        assert!(!has(0x35));
        // Full: emptied and started over, the new array kept.
        clear();
        for a in 1..=(SIZE / 4 * 3) as u32 {
            get(a * 2 + 1, CANOPY, false);
        }
        assert_ne!(get(0x7fff_ffff, CANOPY, false), 0);
        assert!(!has(3), "emptied before the new mark");
        assert!(has(0x7fff_ffff));
        clear();
    }

    #[test]
    fn the_word_holds_height_anchor_and_direction() {
        // Height: 2^(c/8 - 8), within a step of 1/8 (9%).
        for h in [0.05f32, 1.5, 40.0, 3000.0, 30000.0] {
            let c = code(h, 0.0, false) >> 16 & 0xff;
            let back = (c as f32 / 8.0 - 8.0).exp2();
            assert!((back / h).log2().abs() <= 0.125, "{h} -> {back}");
        }
        // Anchor: a half float.
        assert_eq!(code(1.0, 0.0, false) & 0xffff, 0);
        assert_eq!(code(1.0, 1.0, false) & 0xffff, 0x3c00);
        assert_eq!(code(1.0, -2.0, false) & 0xffff, 0xc000);
        assert_eq!(code(1.0, 32767.0, false) & 0xffff, 0x77ff);
        // Hanging: the top bit.
        assert_eq!(code(1.0, 0.0, true) >> 31, 1);
        // The word with any strength is a normal float, never NaN or denormal.
        for s in [1e-9f32, 0.5, 1.0, 30.0, 1e9] {
            for h in [1e-6f32, 1.5, 1e9] {
                let w = with_strength(code(h, 0.0, true), s.to_bits());
                assert!(f32::from_bits(w).is_normal(), "{s} {h} {w:08x}");
            }
        }
    }
}

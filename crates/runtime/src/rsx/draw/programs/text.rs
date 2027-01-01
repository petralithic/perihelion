//! A pipeline's shader text, from [`Inputs`] and the two programs alone. The text is the key of
//! the pipeline cache on players' disks: what a program is translated to may not change by as
//! much as a space.

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering::Relaxed};

use crate::rsx::fp_decompile::{self as fp, Patched, rsx_fp_cube_array_style};
use crate::rsx::vp_decompile as vp;

/// `RSX_PROG_INPUTS_VERSION`.
pub const VERSION: u32 = 2;

/// Room for one shader, its NUL included. The decompiler writes a body differently when it would
/// not fit, so this is part of what the text depends on.
pub const CAPACITY: usize = 256 * 1024;

/// What a draw runs before a title has loaded programs of its own: position by constants 0 to 3
/// (as it is while they are all zero), colour and first texture coordinate passed on. In the
/// decompilers' own shape, so the backend takes it like any other pair.
pub const FIXED_VS: &str = include_str!("fixed.vs.hlsl");
pub const FIXED_PS: &str = include_str!("fixed.ps.hlsl");

/// A depth buffer's D24S8 bytes as a colour target's. Its vertex shader declares only the input
/// the pass feeds: one without an attribute behind it is an error in Vulkan.
pub const DEPTH_AS_COLOR_VS: &str = include_str!("depth_as_color.vs.hlsl");
pub const DEPTH_AS_COLOR_PS: &str = include_str!("depth_as_color.ps.hlsl");

/// `rsx_prog_inputs`: what the text depends on besides the programs. The backend records it with
/// them on disk, so its layout is a file format ([`VERSION`]).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Inputs {
    pub version: u32,
    pub fixed: u32,
    pub vp_bytes: u32,
    pub fp_bytes: u32,
    pub vtex_mask: u32,
    pub layout_mask: u32,
    pub branch_bits: u32,
    pub fp_ctrl: u32,
    pub cube_mask: u32,
    pub shadow_mask: u32,
    pub biased_mask: u32,
    pub dyn_tex: u32,
    pub t3d: u32,
    pub srgb_out: u32,
    pub gamma_mask: u64,
    pub alpha_test: u32,
    pub alpha_func: u32,
    pub unnorm_mask: u32,
    /// Width, height and depth.
    pub unnorm_dim: [[u32; 3]; 16],
    pub shadow_func: [u8; 16],
    pub vol_mask: u32,
    /// The user clip planes' operations, two bits each.
    pub ucp: u32,
    /// The unit the depth bounds test reads, plus 1.
    pub dbz: u32,
    pub wpos_grid: [u32; 2],
}

const _: () = {
    use std::mem::offset_of;
    assert!(size_of::<Inputs>() == crate::rsx::be_proxy::prog_tls::PROG_INPUTS);
    assert!(offset_of!(Inputs, gamma_mask) == 56);
    assert!(offset_of!(Inputs, unnorm_dim) == 76);
    assert!(offset_of!(Inputs, shadow_func) == 268);
    assert!(offset_of!(Inputs, wpos_grid) == 296);
};

impl Inputs {
    #[must_use]
    pub const fn bytes(&self) -> &[u8] {
        // SAFETY: `repr(C)` and all integers, with no padding (the size and offsets
        // asserted above leave no room for any), so every byte is initialised.
        unsafe { std::slice::from_raw_parts((&raw const *self).cast(), size_of::<Self>()) }
    }
}

/// The units bound to a replacement drawn in its own way: a layered image, or a distance field.
/// Not in [`Inputs`], whose layout is on disk.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Variant {
    pub layered: u32,
    pub msdf: u32,
}

impl Variant {
    #[must_use]
    pub const fn any(self) -> bool {
        self.layered | self.msdf != 0
    }
}

/// A program pair as shader text.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Text {
    pub vs: String,
    pub ps: String,
    /// Instructions translated of each, -1 when that failed.
    pub vi: i32,
    pub fi: i32,
    /// The inline constants the fragment program reads from its buffer.
    pub constants: u32,
    /// The unit of the depth bounds test, which no sampler in the text names.
    pub bounds: u32,
}

impl Text {
    #[must_use]
    pub const fn ok(&self) -> bool {
        self.vi > 0 && self.fi > 0
    }
}

/// `text` when it fits a shader's room.
fn fits(text: String) -> Option<String> {
    (text.len() < CAPACITY).then_some(text)
}

/// Puts a pass's new text in place; false when the pass did not know the text or made too much.
fn patch(ps: &mut String, pass: impl FnOnce(&str) -> Patched) -> bool {
    match pass(ps) {
        Ok(None) => true,
        Ok(Some(new)) => fits(new).is_some_and(|new| {
            *ps = new;
            true
        }),
        Err(_) => false,
    }
}

/// True for the first eight calls with `said`.
fn first(said: &AtomicU32) -> bool {
    said.load(Relaxed) < 8 && said.fetch_add(1, Relaxed) < 8
}

/// The GPU has no `SV_ClipDistance`: the pixel programs cut at the user clip planes. Set as the
/// device is made, before any text.
pub static CLIP_BY_PIXEL: AtomicBool = AtomicBool::new(false);

fn vertex(i: &Inputs, code: &[u8], by_pixel: bool) -> Option<(String, i32)> {
    let options = vp::Options {
        vtex_mask: i.vtex_mask,
        inputs: Some(i.layout_mask),
        branch_base: 0,
        branch_bits: i.branch_bits,
    };
    let (text, n) = vp::decompile(code, &options);
    let text = fits(text)?;
    if n <= 0 || i.ucp == 0 {
        return Some((text, n));
    }
    let clipped = if by_pixel {
        vp::user_clip_as_varyings(&text, i.ucp)
    } else {
        vp::apply_user_clip(&text, i.ucp)
    }
    .and_then(fits);
    if clipped.is_none() {
        static SAID: AtomicU32 = AtomicU32::new(0);
        if first(&SAID) {
            eprintln!(
                "[rsx engine] user clip planes 0x{:06X}: vertex program text not in the \
                 decompiler's form, draw skipped",
                i.ucp
            );
        }
    }
    clipped.map(|text| (text, n))
}

fn fragment(i: &Inputs, code: &[u8], variant: Variant, out: &mut Text) -> Option<()> {
    let dynamic = i.dyn_tex != 0;
    // Modes that are constants of the draw with the dynamic ones, and baked in without.
    let (baked, live) = (
        |m| if dynamic { 0 } else { m },
        |m| if dynamic { m } else { 0 },
    );
    let options = fp::Options {
        ctrl: i.fp_ctrl,
        cube_mask: i.cube_mask,
        vol_mask: i.vol_mask,
        buffered: true,
        tex: fp::TexState {
            cube_array: rsx_fp_cube_array_style.load(Relaxed) != 0,
            shadow_mask: i.shadow_mask,
            shadow_func: i.shadow_func,
            biased_mask: baked(i.biased_mask),
            gamma_mask: if dynamic { 0 } else { i.gamma_mask },
            srgb_out: i.srgb_out != 0,
            dynamic,
            tex3d_mask: live(i.t3d),
            layered_mask: live(variant.layered),
            msdf_mask: live(variant.msdf),
        },
        cap: CAPACITY,
        ..fp::Options::default()
    };
    // A program that trips the decompiler loses its own draws, not the game.
    let shader = match catch_unwind(AssertUnwindSafe(|| fp::decompile(code, &options))) {
        Ok(Ok(shader)) => shader,
        Ok(Err(refused)) => {
            out.constants = refused.constants.unwrap_or(0);
            return None;
        }
        Err(_) => return None,
    };
    out.constants = shader.constants;
    let mut ps = fits(shader.hlsl)?;
    let [gx, gy] = i.wpos_grid;
    let keep = shader.instrs <= 0
        || ((gx <= 1 && gy <= 1)
            || (gx != 0 && gy != 0 && patch(&mut ps, |t| fp::wpos_grid(t, gx, gy))))
            && (i.alpha_test == 0
                || !(0x200..0x207).contains(&i.alpha_func)
                || patch(&mut ps, |t| fp::alpha_test_buffered(t, i.alpha_func)));
    if !keep {
        return None;
    }
    if shader.instrs > 0 {
        if i.dbz != 0 {
            let unit = i.dbz - 1;
            if patch(&mut ps, |t| fp::depth_bounds(t, unit).map(Some)) {
                out.bounds = 1 << unit;
            } else {
                static SAID: AtomicU32 = AtomicU32::new(0);
                if first(&SAID) {
                    eprintln!(
                        "[rsx engine] depth bounds not applied to a fragment program \
                         (unexpected text)"
                    );
                }
            }
        }
        // With the dynamic modes every 2D unit scales its coordinates by a constant, 1 unless
        // the unit is addressed in texels.
        let (mask, dim) = if dynamic {
            (0xFFFF & !i.cube_mask, None)
        } else {
            (i.unnorm_mask, Some(&i.unnorm_dim))
        };
        if mask != 0 {
            let (scaled, n) = fp::unnorm_scale(&ps, mask, dim, i.cube_mask, i.vol_mask);
            if n != 0 {
                ps = fits(scaled)?;
            }
        }
    }
    out.fi = shader.instrs;
    out.ps = ps;
    Some(())
}

/// The text of `vs` and `fs` under `inputs`.
#[must_use]
pub fn generate(inputs: &Inputs, vs: &[u8], fs: &[u8], variant: Variant) -> Text {
    if inputs.fixed != 0 {
        return Text {
            vs: FIXED_VS.to_owned(),
            ps: FIXED_PS.to_owned(),
            vi: 1,
            fi: 1,
            ..Text::default()
        };
    }
    let mut out = Text {
        vi: -1,
        fi: -1,
        ..Text::default()
    };
    let by_pixel = CLIP_BY_PIXEL.load(Relaxed);
    if let Some((text, n)) = vertex(inputs, vs, by_pixel) {
        (out.vs, out.vi) = (text, n);
    }
    // Why it failed is in `out` already: no text and -1.
    let _ = fragment(inputs, fs, variant, &mut out);
    // Only with the distances to read: an input that no vertex program writes is no pipeline.
    if by_pixel && out.fi > 0 && out.vs.contains("rsx_clip0") {
        static SAID: AtomicU32 = AtomicU32::new(0);
        let cut = patch(&mut out.ps, |t| fp::discard_clipped(t, inputs.ucp));
        if first(&SAID) {
            eprintln!(
                "[rsx engine] no clip distances on this GPU: user clip planes {} in the fragment programs",
                if cut {
                    "cut"
                } else {
                    "NOT cut (unexpected text)"
                }
            );
        }
    }
    out
}

/// The units a pixel shader samples: each sampling call names its unit's sampler,
/// `rsx_samp[N]`. The declaration's 16 is no unit.
#[must_use]
pub fn sampled_units(ps: &str) -> u16 {
    ps.split("rsx_samp[")
        .skip(1)
        .filter_map(|after| {
            let digits = after.bytes().take_while(u8::is_ascii_digit).count();
            after[..digits].parse::<u32>().ok().filter(|&u| u < 16)
        })
        .fold(0, |mask, u| mask | 1 << u)
}

//! Half-resolution passes before a replacement pixel shader: two full-screen programs a game
//! gives (a downsample, then a pass over it, such as a blur), run at half the size of the
//! draw's texture 1 just before the draw, the second's result bound for the draw as
//! `Texture2D rsx_fx_half : register(t61)` (the frame inputs' colour binding: a program reads
//! `rsx_fx_half` or `rsx_scene_color`, not both).
//!
//! Each pass is a fragment program over the presentation pass's full-screen triangle (its
//! input `struct VSOut { float4 pos : SV_Position; float2 uv : TEXCOORD0; }`, uv 0..1 down
//! the screen) that binds as the draw's own program does: the draw's textures and samplers
//! (`rsx_tex[16]`, `rsx_samp[16]`) and its constant block (`cbuffer PSConstants : register(b1)`,
//! laid out as the draw's program declares it, `rsx_fx_params` included). The second pass also
//! reads the first's result at `t61`. Both write RGBA16F.
//!
//! The game says once a frame whether the passes are wanted; they run for the first draw that
//! reads `rsx_fx_half` after that, and later draws in the frame reuse the result. The Vulkan
//! backend (`rsx_vulkan_backend.c`, `vk_fh_*`) only records them; what runs when is decided
//! here.

use std::ffi::{CString, c_char};
use std::sync::Mutex;

/// What a draw that reads `rsx_fx_half` does ([`plan`]): nothing (the passes aren't wanted;
/// the program reads the dummy then and mustn't use it).
pub const NONE: u32 = 0;
/// Bind the result of the passes already run this frame.
pub const BIND: u32 = 1;
/// Run the passes, then bind their result.
pub const RUN: u32 = 2;

struct State {
    programs: Option<[CString; 2]>,
    wanted: bool,
    /// Frames set, and the frame the passes last ran in.
    frame: u64,
    ran: u64,
}

static STATE: Mutex<State> = Mutex::new(State {
    programs: None,
    wanted: false,
    frame: 0,
    ran: u64::MAX,
});

fn state() -> std::sync::MutexGuard<'static, State> {
    STATE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// Sets the two programs. The first call wins: the backend builds its pipelines from them on
/// the first draw that reads `rsx_fx_half` and keeps them, and their text stays put.
pub fn set_programs(down: &str, pass: &str) {
    let mut s = state();
    if s.programs.is_none()
        && let (Ok(a), Ok(b)) = (CString::new(down), CString::new(pass))
    {
        s.programs = Some([a, b]);
    }
}

/// Once a frame: whether the passes are wanted this frame.
pub fn set_frame(wanted: bool) {
    let mut s = state();
    s.wanted = wanted;
    s.frame += 1;
}

/// Whether a program reads the passes' result.
#[must_use]
pub fn reads(hlsl: &str) -> bool {
    hlsl.contains("rsx_fx_half")
}

/// For a draw that reads the result: [`NONE`] when the passes aren't wanted, [`RUN`] once a
/// frame, [`BIND`] after.
pub fn plan() -> u32 {
    let mut s = state();
    if !s.wanted || s.programs.is_none() {
        return NONE;
    }
    if s.ran == s.frame {
        return BIND;
    }
    s.ran = s.frame;
    RUN
}

/// The program `which` (0 the downsample, 1 the second pass), NUL-terminated, valid for the
/// program's life once set (the strings are never replaced); null when not set.
#[must_use]
pub fn program(which: u32) -> *const c_char {
    let s = state();
    s.programs
        .as_ref()
        .and_then(|p| p.get(which as usize))
        .map_or(std::ptr::null(), |c| c.as_ptr())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_passes_run_once_a_frame_and_only_when_wanted() {
        assert!(reads("Texture2D rsx_fx_half : register(t61);"));
        assert!(!reads("Texture2D rsx_scene_color : register(t61);"));
        set_frame(true);
        assert_eq!(plan(), NONE, "no programs yet");
        assert!(program(0).is_null());
        set_programs("a", "b");
        set_programs("c", "d");
        // SAFETY: set above, never replaced.
        let a = unsafe { std::ffi::CStr::from_ptr(program(0)) };
        assert_eq!(a.to_str(), Ok("a"));
        assert!(program(2).is_null());
        set_frame(true);
        assert_eq!(plan(), RUN);
        assert_eq!(plan(), BIND);
        set_frame(true);
        assert_eq!(plan(), RUN);
        set_frame(false);
        assert_eq!(plan(), NONE);
    }
}

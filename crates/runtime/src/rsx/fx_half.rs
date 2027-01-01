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
//! backend (`vulkan::engine::half`) only records them; what runs when is decided
//! here.

use std::ffi::{CStr, CString};
use std::sync::{Mutex, OnceLock};

/// What a draw that reads `rsx_fx_half` does ([`plan`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Plan {
    /// Nothing: the passes aren't wanted. The program reads a stand-in then and mustn't use it.
    None,
    /// Binds the result of the passes already run this frame.
    Bind,
    /// Runs the passes, then binds their result.
    Run,
}

static PROGRAMS: OnceLock<[CString; 2]> = OnceLock::new();

struct State {
    wanted: bool,
    /// Frames set, and the frame the passes last ran in.
    frame: u64,
    ran: u64,
}

static STATE: Mutex<State> = Mutex::new(State {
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
    if let (Ok(a), Ok(b)) = (CString::new(down), CString::new(pass)) {
        let _ = PROGRAMS.set([a, b]);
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

/// For a draw that reads the result: [`Plan::Run`] once a frame the passes are wanted in, [`Plan::Bind`]
/// after.
pub fn plan() -> Plan {
    let mut s = state();
    if !s.wanted || PROGRAMS.get().is_none() {
        return Plan::None;
    }
    if s.ran == s.frame {
        return Plan::Bind;
    }
    s.ran = s.frame;
    Plan::Run
}

/// The downsample and the second pass, once they are set.
#[must_use]
pub fn programs() -> Option<[&'static CStr; 2]> {
    PROGRAMS.get().map(|p| p.each_ref().map(CString::as_c_str))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_passes_run_once_a_frame_and_only_when_wanted() {
        assert!(reads("Texture2D rsx_fx_half : register(t61);"));
        assert!(!reads("Texture2D rsx_scene_color : register(t61);"));
        set_frame(true);
        assert_eq!(plan(), Plan::None, "no programs yet");
        assert!(programs().is_none());
        set_programs("a", "b");
        set_programs("c", "d");
        assert_eq!(programs(), Some([c"a", c"b"]));
        set_frame(true);
        assert_eq!(plan(), Plan::Run);
        assert_eq!(plan(), Plan::Bind);
        set_frame(true);
        assert_eq!(plan(), Plan::Run);
        set_frame(false);
        assert_eq!(plan(), Plan::None);
    }
}

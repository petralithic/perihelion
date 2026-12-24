//! Parameters a game gives its replacement pixel shaders once a frame (a light's direction, the
//! camera's turn, a screen effect's strength): [`N`] float4s that the draw engine appends after
//! `fp_texp` in the constant block of a replacement that declares `rsx_fx_params`
//! (`rsx_draw_engine.h`). Set from the game's main thread or the draw observer, read by the RSX
//! thread for each such draw; a reader always gets one whole set (the lock is held for a copy of
//! 768 bytes).

use std::sync::Mutex;

/// The float4s (`RSX_FX_PARAMS` in `rsx_draw_engine.h`).
pub const N: usize = 48;

static PARAMS: Mutex<[[f32; 4]; N]> = Mutex::new([[0.0; 4]; N]);

/// Sets the first `v.len()` float4s (at most [`N`]); the rest keep their values.
pub fn set(v: &[[f32; 4]]) {
    let mut p = PARAMS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    for (d, s) in p.iter_mut().zip(v) {
        *d = *s;
    }
}

/// The current set.
#[must_use]
pub fn get() -> [[f32; 4]; N] {
    *PARAMS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_set_replaces_only_what_it_gives() {
        set(&[[1.0, 2.0, 3.0, 4.0]; N]);
        set(&[[5.0, 6.0, 7.0, 8.0]]);
        let p = get();
        assert_eq!(p[0], [5.0, 6.0, 7.0, 8.0]);
        assert_eq!(p[1], [1.0, 2.0, 3.0, 4.0]);
        set(&[[0.0; 4]; N + 2]);
        assert_eq!(get(), [[0.0; 4]; N]);
    }
}

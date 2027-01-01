//! Host settings whose defaults differ by platform: frame pacing and how long an idle SPU lane
//! spins before it sleeps.
//!
//! `libs/video/rsx_host_ui.c` (the Settings menu) and `rsx/be_proxy` (the present
//! pacing) read these, so both agree on the default and a phone build needs no patch for them.

use std::ffi::c_int;

/// Whether frame pacing is on when `APH_PRESENT_PACE` is unset.
///
/// On for Windows, whose frame times at a steady 60 fps scatter between 16 and 17.5 ms, the
/// judder pacing was made for, at no measurable cost. On for Android, where the launcher's frame
/// pacing setting has always defaulted to on. Off elsewhere: on Macs pacing cost a 1.20 route
/// from 57 to 33 fps.
#[must_use]
pub const fn present_pace() -> bool {
    cfg!(any(windows, target_os = "android"))
}

/// Microseconds an idle SPU lane spins before it sleeps, for the CPU mode (`APH_CPU_MODE`:
/// efficient, or maximum).
///
/// On a phone a lane that spins holds a fast core from the threads with work, which costs more
/// than a sleep's wake-up: in a heavy scene on an 8-core Snapdragon handheld, 39 fps with no
/// spin, 35 at 30 us and 18 at 200 us. So efficient is no spin there and maximum a short one, and
/// with fewer than four fast cores (a Helio G99 has two) neither spins.
#[must_use]
pub const fn spu_spin_us(maximum: bool, fast_cores: usize) -> c_int {
    match (
        cfg!(target_os = "android"),
        maximum && !(cfg!(target_os = "android") && fast_cores < 4),
    ) {
        (true, false) => 0,
        (true, true) => 8,
        (false, false) => 30,
        (false, true) => 200,
    }
}

/// The C interface.
pub mod ffi {
    use std::ffi::c_int;

    /// `int ps3_present_pace_default(void)`: [`super::present_pace`].
    #[unsafe(no_mangle)]
    pub extern "C" fn ps3_present_pace_default() -> c_int {
        c_int::from(super::present_pace())
    }

    /// `int ps3_spu_spin_us(int maximum)`: [`super::spu_spin_us`].
    #[unsafe(no_mangle)]
    pub extern "C" fn ps3_spu_spin_us(maximum: c_int) -> c_int {
        super::spu_spin_us(maximum != 0, crate::cpu::fast_cores())
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn this_platforms_values() {
        let android = cfg!(target_os = "android");
        assert_eq!(super::present_pace(), cfg!(windows) || android);
        assert_eq!(super::spu_spin_us(false, 8), if android { 0 } else { 30 });
        assert_eq!(super::spu_spin_us(true, 8), if android { 8 } else { 200 });
        assert_eq!(super::spu_spin_us(true, 2), if android { 0 } else { 200 });
        assert_eq!(
            super::ffi::ps3_spu_spin_us(7),
            super::spu_spin_us(true, crate::cpu::fast_cores())
        );
    }
}

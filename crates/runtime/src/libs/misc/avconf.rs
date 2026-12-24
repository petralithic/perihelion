//! cellAvconfExt (`cellAvconfExt.c`): the audio output's capabilities, device and state, and
//! the display gamma.
//!
//! Audio reports what a real console on HDMI reports (LPCM 2, 5.1 and 7.1 channels at 48 kHz,
//! Dolby Digital and DTS 5.1), so middleware such as FMOD that checks the answers against each
//! other initialises; availability answers 5.1 for LPCM at 48 kHz. The gamma a title sets
//! (0.8 to 1.2) goes to the presenter through `cellAvconfExt_display_gamma`, which
//! `PS3_DISPLAY_GAMMA` overrides.

#![allow(non_snake_case, reason = "the firmware's names")]

use crate::hle::{CELL_EINVAL, CELL_OK, Ctx, guest};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, Ordering};

const LPCM: u8 = 0;
const AC3: u32 = 4;
const DTS: u32 = 8;
const CH2: u8 = 2;
const CH6: u8 = 6;
const CH8: u8 = 8;
const FS_48K: u8 = 0x04;
/// `CELL_VIDEO_OUT_ERROR_PARAMETER_OUT_OF_RANGE`.
const GAMMA_OUT_OF_RANGE: i32 = crate::hle::err(0x8002_B223);

/// The title's gamma, as `f32` bits; 1.0 until it sets one.
static GAMMA: AtomicU32 = AtomicU32::new(0x3F80_0000);

fn gamma() -> f32 {
    f32::from_bits(GAMMA.load(Ordering::Relaxed))
}

/// The leading number of `s`, as C's `atof` reads it (0 when there is none).
fn atof(s: &str) -> f32 {
    let s = s.trim_start();
    let end = s
        .char_indices()
        .find(|&(i, c)| !(c.is_ascii_digit() || c == '.' || ((c == '-' || c == '+') && i == 0)))
        .map_or(s.len(), |(i, _)| i);
    s[..end].parse().unwrap_or(0.0)
}

/// The maximum channel count for `(type, fs)`.
pub fn cellAudioOutGetSoundAvailability(_audio_out: u32, ty: u32, fs: u32, _option: u32) -> i32 {
    match ty {
        0 if fs & u32::from(FS_48K) != 0 => i32::from(CH6),
        0 => i32::from(CH2),
        AC3 | DTS => i32::from(CH6),
        _ => 0,
    }
}

/// 1 for LPCM at 48 kHz in 2, 6 or 8 channels.
pub fn cellAudioOutGetSoundAvailability2(
    _audio_out: u32,
    ty: u32,
    fs: u32,
    ch: u32,
    _option: u32,
) -> i32 {
    i32::from(
        ty == u32::from(LPCM)
            && fs & u32::from(FS_48K) != 0
            && [CH2, CH6, CH8].contains(&u8::try_from(ch).unwrap_or(0)),
    )
}

/// `CellAudioOutDeviceInfo`: port type, mode count, state, 3 reserved, 16 four-byte modes.
const DEVICE_INFO_SIZE: u32 = 6 + 16 * 4;

pub fn cellAudioOutGetDeviceInfo(audio_out: u32, device_index: u32, info: u32) -> i32 {
    println!("[cellAvconfExt] AudioOutGetDeviceInfo(out={audio_out}, dev={device_index})");
    if info == 0 {
        return CELL_EINVAL;
    }
    guest::zero(info, DEVICE_INFO_SIZE);
    // HDMI, three modes, connected.
    guest::write(info, &[0, 3, 2]);
    for (i, ch) in (0u32..).zip([CH2, CH6, CH8]) {
        guest::write(info + 6 + i * 4, &[LPCM, ch, FS_48K]);
    }
    CELL_OK
}

/// `CellAudioOutConfiguration`: stereo LPCM, the rest zero.
pub fn cellAudioOutGetConfiguration(
    _audio_out: u32,
    config: u32,
    _option: u32,
    _option_size: u32,
) -> i32 {
    println!("[cellAvconfExt] AudioOutGetConfiguration()");
    if config == 0 {
        return CELL_EINVAL;
    }
    guest::zero(config, 16);
    guest::write(config, &[CH2, LPCM]);
    CELL_OK
}

/// `CellAudioOutState`: enabled, LPCM, no down-mixer, stereo 48 kHz.
pub fn cellAudioOutGetState(audio_out: u32, _device_index: u32, state: u32) -> i32 {
    println!("[cellAvconfExt] AudioOutGetState(audioOut={audio_out})");
    if state == 0 {
        return CELL_EINVAL;
    }
    guest::write(state, &[0, LPCM, 0, 0]);
    guest::w32(state + 4, 0);
    guest::write(state + 8, &[LPCM, CH2, FS_48K, 0]);
    guest::w32(state + 12, 0);
    CELL_OK
}

pub fn cellAudioOutSetCopyControl(_audio_out: u32, control: u32) -> i32 {
    println!("[cellAvconfExt] AudioOutSetCopyControl(control={control})");
    CELL_OK
}

/// One device.
pub const fn cellAudioOutGetNumberOfDevice(_audio_out: u32) -> i32 {
    1
}

/// Accepts any configuration (request id 0).
pub fn cellAudioOutConfigure(audio_out: u32, _config: u32, _option: u32, _wait: u32) -> i32 {
    println!("[cellAvconfExt] AudioOutConfigure(audioOut={audio_out}) -> ok");
    CELL_OK
}

pub fn cellVideoOutGetGamma(_video_out: u32, out: u32) -> i32 {
    if out == 0 {
        return CELL_EINVAL;
    }
    guest::wf32(out, gamma());
    CELL_OK
}

/// Keeps `gamma` if it is in 0.8..=1.2. The guest passes it in f1, which the C dispatcher's
/// generic adapter does not read, so it also has a context handler ([`set_gamma_ctx`]).
pub fn cellVideoOutSetGamma(_video_out: u32, g: f32) -> i32 {
    println!("[cellAvconfExt] VideoOutSetGamma({g:.2})");
    if !(0.8..=1.2).contains(&g) {
        return GAMMA_OUT_OF_RANGE;
    }
    GAMMA.store(g.to_bits(), Ordering::Relaxed);
    CELL_OK
}

/// `cellVideoOutSetGamma` with the gamma read from f1.
fn set_gamma_ctx(ctx: &mut Ctx) {
    crate::hle::call::invoke(ctx, cellVideoOutSetGamma);
}

/// `void avconf_register_ctx(void)`: registers [`set_gamma_ctx`] (called with the other
/// context handlers from `ppu_sysprx.cpp`).
#[unsafe(no_mangle)]
pub extern "C" fn avconf_register_ctx() {
    crate::ppu::hle::register(0xC702_0F62, c"cellVideoOutSetGamma", set_gamma_ctx);
}

/// `float cellAvconfExt_display_gamma(void)`: the gamma the presenter applies (out = in^gamma):
/// `PS3_DISPLAY_GAMMA` when set above 0, else the title's.
#[unsafe(no_mangle)]
pub extern "C" fn cellAvconfExt_display_gamma() -> f32 {
    static ENV: OnceLock<f32> = OnceLock::new();
    let env = *ENV.get_or_init(|| std::env::var("PS3_DISPLAY_GAMMA").map_or(0.0, |v| atof(&v)));
    if env > 0.0 { env } else { gamma() }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hle::{guest::r32, guest::read, guest::reset};

    fn set_gamma(g: f64) -> i32 {
        assert!(crate::ppu::hle::has(0xC702_0F62));
        let mut ctx = Ctx::zeroed();
        ctx.gpr[4] = 0xDEAD; // what a plain C prototype would have read
        ctx.fpr[1] = g;
        set_gamma_ctx(&mut ctx);
        ctx.gpr[3] as i32
    }

    /// `libs/misc/tests/test_avconf_gamma.c`.
    #[test]
    fn gamma_through_the_context_handler() {
        reset();
        avconf_register_ctx();
        assert!((cellAvconfExt_display_gamma() - 1.0).abs() < f32::EPSILON);
        assert_eq!(set_gamma(1.1), 0);
        assert!((cellAvconfExt_display_gamma() - 1.1).abs() < f32::EPSILON);
        assert_eq!(cellVideoOutGetGamma(0, 16), CELL_OK);
        assert_eq!(r32(16), 1.1f32.to_bits());
        assert_eq!(set_gamma(1.5), GAMMA_OUT_OF_RANGE);
        assert_eq!(set_gamma(0.5), GAMMA_OUT_OF_RANGE);
        assert!((cellAvconfExt_display_gamma() - 1.1).abs() < f32::EPSILON);
        assert_eq!(set_gamma(0.8), 0);
        assert!((cellAvconfExt_display_gamma() - 0.8).abs() < f32::EPSILON);
        assert_eq!(cellVideoOutGetGamma(0, 0), CELL_EINVAL);
    }

    #[test]
    fn audio_answers() {
        reset();
        assert_eq!(cellAudioOutGetSoundAvailability(0, 0, 4, 0), 6);
        assert_eq!(cellAudioOutGetSoundAvailability(0, 0, 2, 0), 2);
        assert_eq!(cellAudioOutGetSoundAvailability(0, 8, 0, 0), 6);
        assert_eq!(cellAudioOutGetSoundAvailability(0, 1, 4, 0), 0);
        assert_eq!(cellAudioOutGetSoundAvailability2(0, 0, 4, 8, 0), 1);
        assert_eq!(cellAudioOutGetSoundAvailability2(0, 0, 4, 4, 0), 0);
        assert_eq!(cellAudioOutGetSoundAvailability2(0, 4, 4, 2, 0), 0);

        guest::write(0x100, &[0xEE; 80]);
        assert_eq!(cellAudioOutGetDeviceInfo(0, 0, 0x100), CELL_OK);
        let d = read(0x100, 80);
        assert_eq!(&d[..6], [0, 3, 2, 0, 0, 0]);
        assert_eq!(&d[6..18], [0, 2, 4, 0, 0, 6, 4, 0, 0, 8, 4, 0]);
        assert!(d[18..70].iter().all(|&b| b == 0));
        assert_eq!(d[70], 0xEE);

        guest::write(0x200, &[0xEE; 20]);
        assert_eq!(cellAudioOutGetConfiguration(0, 0x200, 0, 0), CELL_OK);
        assert_eq!(
            read(0x200, 17),
            [2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xEE]
        );

        assert_eq!(cellAudioOutGetState(0, 0, 0x300), CELL_OK);
        assert_eq!(
            read(0x300, 16),
            [0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 4, 0, 0, 0, 0, 0]
        );
        assert_eq!(cellAudioOutGetState(0, 0, 0), CELL_EINVAL);
        assert_eq!(cellAudioOutGetNumberOfDevice(0), 1);
    }

    #[test]
    fn atof_reads_the_leading_number() {
        assert!((atof(" 1.25x") - 1.25).abs() < f32::EPSILON);
        assert!(atof("x").abs() < f32::EPSILON);
        assert!((atof("-2") + 2.0).abs() < f32::EPSILON);
    }
}

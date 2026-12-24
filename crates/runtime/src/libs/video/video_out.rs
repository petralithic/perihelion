//! cellVideoOut (`cellVideoOut.c`): the video output's state, resolutions, configuration and
//! device.
//!
//! The primary output reports one connected HDMI device at 720p, 16:9, RGB, whatever
//! the host window is; the backend scales to the window. Configure records the title's mode,
//! colour format, aspect and pitch, and `GetConfiguration` gives them back.

#![allow(non_snake_case, reason = "the firmware's names")]

use crate::hle::{CELL_OK, err, guest};
use std::sync::Mutex;

const PRIMARY: u32 = 0;
const SECONDARY: u32 = 1;

const RES_1080: u8 = 1;
const RES_720: u8 = 2;
const RES_480: u8 = 4;
const RES_576: u8 = 5;
const PROGRESSIVE: u8 = 1;
const ASPECT_16_9: u8 = 2;
const HDMI: u8 = 1;
/// `CELL_VIDEO_OUT_OUTPUT_STATE_DISABLED` (enabled is 0).
const DISABLED: u8 = 1;
/// `CELL_VIDEO_OUT_DEVICE_STATE_AVAILABLE`.
const AVAILABLE: u8 = 1;
const RGB: u8 = 1;
const X8R8G8B8: u8 = 1;

/// `CELL_VIDEO_OUT_ERROR_ILLEGAL_PARAMETER`.
const ILLEGAL_PARAMETER: i32 = err(0x8002_B103);
/// `CELL_VIDEO_OUT_ERROR_UNSUPPORTED_VIDEO_OUT`.
const UNSUPPORTED_VIDEO_OUT: i32 = err(0x8002_B106);

/// `CellVideoOutState`: state, colour space, 6 reserved, then an 8-byte display mode.
const STATE_SIZE: u32 = 16;
/// `CellVideoOutConfiguration`: mode, format, aspect, 9 reserved, the pitch.
const CONFIG_SIZE: u32 = 16;
/// `CellVideoOutDeviceInfo`: 12 bytes, a 20-byte colour info, then 32 eight-byte modes. (What
/// follows them, the HDCP key list, is left alone.)
const DEVICE_MODES: u32 = 12 + 20;
const DEVICE_INFO_SIZE: u32 = DEVICE_MODES + 32 * 8;

/// The modes the device lists, in order.
const MODES: [u8; 4] = [RES_480, RES_576, RES_720, RES_1080];

/// What Configure set.
struct Config {
    resolution: u8,
    format: u8,
    aspect: u8,
    pitch: u32,
}

static CONFIG: Mutex<Config> = Mutex::new(Config {
    resolution: RES_720,
    format: X8R8G8B8,
    aspect: ASPECT_16_9,
    pitch: 1280 * 4,
});

fn config() -> std::sync::MutexGuard<'static, Config> {
    CONFIG
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// A resolution id's size; an unknown id is 720p.
#[must_use]
pub const fn resolution_size(id: u32) -> (u16, u16) {
    match id {
        1 => (1920, 1080),
        4 => (720, 480),
        5 => (720, 576),
        10 => (1600, 1080),
        11 => (1440, 1080),
        12 => (1280, 1080),
        13 => (960, 1080),
        _ => (1280, 720),
    }
}

/// Writes an 8-byte `CellVideoOutDisplayMode` at `ea`.
fn display_mode(ea: u32, resolution: u8, refresh: u16) {
    guest::write(ea, &[resolution, PROGRESSIVE, 0, ASPECT_16_9, 0, 0]);
    guest::w16(ea + 6, refresh);
}

/// The primary output enabled (0, which `PhyreEngine` waits for before it sets up its targets)
/// in the configured mode at 59.94 Hz; the secondary disabled.
pub fn cellVideoOutGetState(video_out: u32, device: u32, state: u32) -> i32 {
    println!("[cellVideoOut] GetState(videoOut={video_out}, deviceIndex={device})");
    if state == 0 {
        return ILLEGAL_PARAMETER;
    }
    if video_out != PRIMARY && video_out != SECONDARY {
        return UNSUPPORTED_VIDEO_OUT;
    }
    guest::zero(state, STATE_SIZE);
    if video_out == PRIMARY {
        guest::w8(state + 1, RGB);
        display_mode(state + 8, config().resolution, 1);
    } else {
        guest::w8(state, DISABLED);
    }
    CELL_OK
}

/// A resolution id's width and height.
pub fn cellVideoOutGetResolution(id: u32, resolution: u32) -> i32 {
    if resolution == 0 {
        return ILLEGAL_PARAMETER;
    }
    let (w, h) = resolution_size(id);
    guest::w16(resolution, w);
    guest::w16(resolution + 2, h);
    println!("[cellVideoOut] GetResolution(id={id}) -> {w}x{h}");
    CELL_OK
}

/// Records the primary output's mode; a zero pitch is the mode's width times four.
pub fn cellVideoOutConfigure(video_out: u32, cfg: u32, _option: u32, _wait: u32) -> i32 {
    println!("[cellVideoOut] Configure(videoOut={video_out})");
    if cfg == 0 {
        return ILLEGAL_PARAMETER;
    }
    if video_out != PRIMARY {
        return UNSUPPORTED_VIDEO_OUT;
    }
    let [resolution, format, aspect] = <[u8; 3]>::try_from(guest::read(cfg, 3)).unwrap_or([0; 3]);
    let pitch = match guest::r32(cfg + 12) {
        0 => u32::from(resolution_size(u32::from(resolution)).0) * 4,
        p => p,
    };
    *config() = Config {
        resolution,
        format,
        aspect,
        pitch,
    };
    println!(
        "[cellVideoOut] Configure: resId={resolution}, format={format}, aspect={aspect}, pitch={pitch}"
    );
    CELL_OK
}

/// What Configure recorded (720p X8R8G8B8 16:9 before it).
pub fn cellVideoOutGetConfiguration(video_out: u32, cfg: u32, _option: u32) -> i32 {
    println!("[cellVideoOut] GetConfiguration(videoOut={video_out})");
    if cfg == 0 {
        return ILLEGAL_PARAMETER;
    }
    if video_out != PRIMARY {
        return UNSUPPORTED_VIDEO_OUT;
    }
    let c = config();
    guest::zero(cfg, CONFIG_SIZE);
    guest::write(cfg, &[c.resolution, c.format, c.aspect]);
    guest::w32(cfg + 12, c.pitch);
    CELL_OK
}

/// One connected HDMI device, RGB full range, offering 480p, 576p, 720p and 1080p at 16:9.
pub fn cellVideoOutGetDeviceInfo(video_out: u32, device: u32, info: u32) -> i32 {
    println!("[cellVideoOut] GetDeviceInfo(videoOut={video_out}, deviceIndex={device})");
    if info == 0 {
        return ILLEGAL_PARAMETER;
    }
    if video_out != PRIMARY {
        return UNSUPPORTED_VIDEO_OUT;
    }
    guest::zero(info, DEVICE_INFO_SIZE);
    // port, colour space, latency (2), mode count, state, RGB full range.
    guest::write(info, &[HDMI, RGB, 0, 0, MODES.len() as u8, AVAILABLE, 1]);
    for (ea, &m) in (info + DEVICE_MODES..).step_by(8).zip(&MODES) {
        display_mode(ea, m, 0);
    }
    CELL_OK
}

/// One device on the primary output.
pub fn cellVideoOutGetNumberOfDevice(video_out: u32) -> i32 {
    println!("[cellVideoOut] GetNumberOfDevice(videoOut={video_out})");
    i32::from(video_out == PRIMARY)
}

/// 1 for every 2D mode on the primary output.
///
/// Stereoscopic and dual-view ids (0x80 up) are
/// not: reporting them tells the title a 3D TV is attached, and MLB The Show 16 then renders
/// every frame twice, stacked. A 0 for a 2D mode makes a title skip its display-buffer setup.
pub fn cellVideoOutGetResolutionAvailability(
    video_out: u32,
    id: u32,
    _aspect: u32,
    _option: u32,
) -> i32 {
    let avail = i32::from(video_out == PRIMARY && id < 0x80);
    println!("[cellVideoOut] GetResolutionAvailability(out={video_out}, res={id}) -> {avail}");
    avail
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hle::guest::reset;

    /// One test: `Configure` changes what `GetState` reports.
    #[test]
    fn state_and_configuration() {
        reset();
        assert_eq!(cellVideoOutGetState(0, 0, 0), ILLEGAL_PARAMETER);
        assert_eq!(cellVideoOutGetState(2, 0, 0x100), UNSUPPORTED_VIDEO_OUT);
        guest::write(0x100, &[0xEE; 16]);
        assert_eq!(cellVideoOutGetState(0, 0, 0x100), CELL_OK);
        assert_eq!(
            guest::read(0x100, 16),
            [
                0,
                RGB,
                0,
                0,
                0,
                0,
                0,
                0,
                RES_720,
                PROGRESSIVE,
                0,
                ASPECT_16_9,
                0,
                0,
                0,
                1
            ]
        );
        guest::write(0x100, &[0xEE; 16]);
        assert_eq!(cellVideoOutGetState(1, 0, 0x100), CELL_OK);
        assert_eq!(guest::r64(0x100), u64::from(DISABLED) << 56);
        assert_eq!(guest::r64(0x108), 0);

        assert_eq!(cellVideoOutGetResolution(4, 0x200), CELL_OK);
        assert_eq!((guest::r16(0x200), guest::r16(0x202)), (720, 480));
        guest::write(0x300, &[RES_1080, 2, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
        guest::w32(0x30C, 0);
        assert_eq!(cellVideoOutConfigure(1, 0x300, 0, 0), UNSUPPORTED_VIDEO_OUT);
        assert_eq!(cellVideoOutConfigure(0, 0x300, 0, 0), CELL_OK);
        assert_eq!(cellVideoOutGetConfiguration(0, 0x400, 0), CELL_OK);
        assert_eq!(guest::read(0x400, 3), [RES_1080, 2, 1]);
        assert_eq!(guest::r32(0x40C), 1920 * 4);
        guest::w32(0x30C, 8192);
        guest::w8(0x300, RES_720);
        assert_eq!(cellVideoOutConfigure(0, 0x300, 0, 0), CELL_OK);
        assert_eq!(cellVideoOutGetConfiguration(0, 0x400, 0), CELL_OK);
        assert_eq!(guest::r32(0x40C), 8192);
        guest::w8(0x300, RES_1080);
        assert_eq!(cellVideoOutConfigure(0, 0x300, 0, 0), CELL_OK);
        assert_eq!(cellVideoOutGetState(0, 0, 0x100), CELL_OK);
        assert_eq!(guest::read(0x108, 1), [RES_1080]);
    }

    #[test]
    fn device_and_availability() {
        reset();
        assert_eq!(cellVideoOutGetDeviceInfo(0, 0, 0x500), CELL_OK);
        assert_eq!(guest::read(0x500, 7), [1, RGB, 0, 0, 4, 1, 1]);
        assert_eq!(
            guest::read(0x500 + 32 + 16, 4),
            [RES_720, PROGRESSIVE, 0, ASPECT_16_9]
        );
        assert_eq!(cellVideoOutGetNumberOfDevice(0), 1);
        assert_eq!(cellVideoOutGetNumberOfDevice(1), 0);
        assert_eq!(cellVideoOutGetResolutionAvailability(0, 2, 0, 0), 1);
        assert_eq!(cellVideoOutGetResolutionAvailability(0, 0x81, 0, 0), 0);
        assert_eq!(cellVideoOutGetResolutionAvailability(1, 2, 0, 0), 0);
    }
}

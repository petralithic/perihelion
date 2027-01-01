//! cellGem, the PlayStation Move, with no controller paired.
//!
//! The error codes were written from memory of the console's header: PSL1GHT has none of them.

#![allow(non_snake_case, reason = "the firmware's names")]

use std::sync::atomic::{AtomicU32, Ordering::Relaxed};

use crate::hle::{CELL_OK, err, guest};
use crate::libs::{Lifecycle, rc};

const ALREADY_INITIALIZED: i32 = err(0x8012_1802);
const UNINITIALIZED: i32 = err(0x8012_1803);
const INVALID_PARAMETER: i32 = err(0x8012_1804);
/// `CELL_GEM_NOT_CONNECTED`, an answer and no error.
const NOT_CONNECTED: i32 = 1;
const MOST: u32 = 4;

static ON: Lifecycle = Lifecycle::new();
/// How many controllers the title asked for.
static MAX: AtomicU32 = AtomicU32::new(0);

/// `CellGemAttribute`: version, how many controllers, its memory and SPURS.
pub fn cellGemInit(attribute: u32) -> i32 {
    if ON.on() {
        return ALREADY_INITIALIZED;
    }
    if attribute == 0 {
        return INVALID_PARAMETER;
    }
    let max = guest::r32(attribute + 4);
    if !(1..=MOST).contains(&max) {
        return INVALID_PARAMETER;
    }
    MAX.store(max, Relaxed);
    ON.init(ALREADY_INITIALIZED)
}

pub fn cellGemEnd() -> i32 {
    if ON.end() { CELL_OK } else { UNINITIALIZED }
}

/// `then` once initialised.
fn on(then: i32) -> i32 {
    ON.check(UNINITIALIZED).err().unwrap_or(then)
}

/// What a call about one controller answers.
fn one(num: u32) -> i32 {
    on(if num < MAX.load(Relaxed) {
        NOT_CONNECTED
    } else {
        INVALID_PARAMETER
    })
}

/// `CellGemInfo`: how many there may be and are, then four states and four ports, 0 for
/// disconnected.
pub fn cellGemGetInfo(out: u32) -> i32 {
    rc(ON.check(UNINITIALIZED).and_then(|()| {
        if out == 0 {
            return Err(INVALID_PARAMETER);
        }
        guest::zero(out, 40);
        guest::w32(out, MAX.load(Relaxed));
        Ok(())
    }))
}

/// Bytes of work memory, as the C had them.
pub fn cellGemGetMemorySize(max: i32) -> i32 {
    match max {
        1 | 2 => 0x12_0000,
        3 | 4 => 0x14_0000,
        _ => INVALID_PARAMETER,
    }
}

pub fn cellGemGetState(num: u32, _flag: u32, _time: u64, _out: u32) -> i32 {
    one(num)
}

pub fn cellGemGetInertialState(num: u32, _flag: u32, _time: u64, _out: u32) -> i32 {
    one(num)
}

pub fn cellGemGetImageState(num: u32, _out: u32) -> i32 {
    one(num)
}

pub fn cellGemGetStatusFlags(num: u32, _out: u32) -> i32 {
    one(num)
}

pub fn cellGemClearStatusFlags(num: u32, _mask: u64) -> i32 {
    one(num)
}

pub fn cellGemGetTrackerHue(num: u32, _out: u32) -> i32 {
    one(num)
}

pub fn cellGemGetRGB(num: u32, _r: u32, _g: u32, _b: u32) -> i32 {
    one(num)
}

pub fn cellGemForceRGB(num: u32, _r: f32, _g: f32, _b: f32) -> i32 {
    one(num)
}

pub fn cellGemGetRumble(num: u32, _out: u32) -> i32 {
    one(num)
}

pub fn cellGemSetRumble(num: u32, _strength: u32) -> i32 {
    one(num)
}

pub fn cellGemCalibrate(num: u32) -> i32 {
    one(num)
}

pub fn cellGemInvalidateCalibration(num: u32) -> i32 {
    one(num)
}

pub fn cellGemReset(num: u32) -> i32 {
    one(num)
}

/// The direction is a vector, in a register of its own.
pub fn cellGemSetYaw(num: u32) -> i32 {
    one(num)
}

pub fn cellGemFilterState(num: u32, _on: u32) -> i32 {
    one(num)
}

pub fn cellGemEnableMagnetometer(num: u32, _on: u32) -> i32 {
    one(num)
}

pub fn cellGemEnableCameraPitchAngleCorrection(_on: i32) -> i32 {
    on(CELL_OK)
}

pub fn cellGemWriteExternalPort(num: u32, _data: u32) -> i32 {
    one(num)
}

pub fn cellGemGetAccelerometerPositionInDevice(num: u32, _out: u32) -> i32 {
    one(num)
}

/// `len` zero bytes to `out`.
fn dark(out: u32, len: u32) -> i32 {
    rc(ON.check(UNINITIALIZED).and_then(|()| {
        if out == 0 {
            return Err(INVALID_PARAMETER);
        }
        guest::zero(out, len);
        Ok(())
    }))
}

/// Black: no picture has been seen.
pub fn cellGemGetEnvironmentLightingColor(r: u32, g: u32, b: u32) -> i32 {
    [r, g, b]
        .into_iter()
        .map(|out| dark(out, 4))
        .find(|&e| e != CELL_OK)
        .unwrap_or(CELL_OK)
}

/// `CellGemCameraState`: exposure and its time, gain, pitch and the pitch guessed.
pub fn cellGemGetCameraState(out: u32) -> i32 {
    dark(out, 20)
}

/// The pixels of one hue in a 640 by 480 picture, a byte each: none.
pub fn cellGemGetHuePixels(_frame: u32, hue: u32, out: u32) -> i32 {
    if hue < 360 {
        dark(out, 640 * 480)
    } else {
        on(INVALID_PARAMETER)
    }
}

/// A byte for each of the 360 hues, 1 where it can be tracked: with no picture, all can.
pub fn cellGemGetAllTrackableHues(out: u32) -> i32 {
    let r = dark(out, 360);
    if r == CELL_OK {
        guest::write(out, &[1; 360]);
    }
    r
}

pub fn cellGemTrackHues(asked: u32, _given: u32) -> i32 {
    on(if asked == 0 {
        INVALID_PARAMETER
    } else {
        CELL_OK
    })
}

/// Hues are in degrees.
pub fn cellGemIsTrackableHue(hue: u32) -> i32 {
    on(i32::from(hue < 360))
}

/// `h` in degrees, the others 0 to 1, as are the three written.
pub fn cellGemHSVtoRGB(h: f32, s: f32, v: f32, r: u32, g: u32, b: u32) -> i32 {
    let within = |x: f32, most: f32| (0.0..=most).contains(&x);
    if !within(h, 360.0) || !within(s, 1.0) || !within(v, 1.0) || [r, g, b].contains(&0) {
        return INVALID_PARAMETER;
    }
    for (out, n) in [(r, 5.0), (g, 3.0), (b, 1.0)] {
        let k = (n + h / 60.0) % 6.0;
        let part = k.min(4.0 - k).clamp(0.0, 1.0);
        guest::wf32(out, (v * s).mul_add(-part, v));
    }
    CELL_OK
}

/// The pictures of a camera there is not: what starts also finishes, and writes nothing.
pub fn cellGemPrepareCamera(_exposure: i32, _quality: f32) -> i32 {
    on(CELL_OK)
}

pub fn cellGemPrepareVideoConvert(attribute: u32) -> i32 {
    on(if attribute == 0 {
        INVALID_PARAMETER
    } else {
        CELL_OK
    })
}

pub fn cellGemUpdateStart(_frame: u32, _time: u64) -> i32 {
    on(CELL_OK)
}

pub fn cellGemUpdateFinish() -> i32 {
    on(CELL_OK)
}

pub fn cellGemConvertVideoStart(_frame: u32) -> i32 {
    on(CELL_OK)
}

pub fn cellGemConvertVideoFinish() -> i32 {
    on(CELL_OK)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn no_controller_is_paired() {
        guest::reset();
        assert_eq!(cellGemGetInfo(0x200), UNINITIALIZED);
        assert_eq!(cellGemInit(0), INVALID_PARAMETER);
        guest::w32(0x104, 5);
        assert_eq!(cellGemInit(0x100), INVALID_PARAMETER);
        guest::w32(0x104, 2);
        assert_eq!(
            [cellGemInit(0x100), cellGemInit(0x100)],
            [CELL_OK, ALREADY_INITIALIZED]
        );
        guest::write(0x200, &[0xFF; 44]);
        assert_eq!(cellGemGetInfo(0x200), CELL_OK);
        assert_eq!(guest::r32(0x200), 2);
        assert_eq!(guest::read(0x204, 36), [0; 36]);
        assert_eq!(guest::r32(0x228), u32::MAX, "and no further");
        assert_eq!(cellGemGetAllTrackableHues(0x400), CELL_OK);
        assert_eq!(guest::read(0x400, 361)[358..], [1, 1, 0]);
        assert_eq!(
            cellGemGetEnvironmentLightingColor(0x200, 0, 0x208),
            INVALID_PARAMETER
        );
        assert_eq!(cellGemGetState(1, 0, 0, 0x300), NOT_CONNECTED);
        assert_eq!(cellGemGetState(2, 0, 0, 0x300), INVALID_PARAMETER);
        assert_eq!([cellGemEnd(), cellGemEnd()], [CELL_OK, UNINITIALIZED]);
    }

    #[test]
    fn colours_come_from_hues() {
        guest::reset();
        let rgb = |h, s, v| {
            assert_eq!(cellGemHSVtoRGB(h, s, v, 0x10, 0x14, 0x18), CELL_OK);
            [0x10, 0x14, 0x18].map(|a| f32::from_bits(guest::r32(a)))
        };
        for (h, want) in [
            (0.0, [1.0, 0.0, 0.0]),
            (60.0, [1.0, 1.0, 0.0]),
            (120.0, [0.0, 1.0, 0.0]),
            (180.0, [0.0, 1.0, 1.0]),
            (240.0, [0.0, 0.0, 1.0]),
            (300.0, [1.0, 0.0, 1.0]),
            (360.0, [1.0, 0.0, 0.0]),
        ] {
            assert_eq!(rgb(h, 1.0, 1.0), want, "{h}");
        }
        assert_eq!(rgb(30.0, 1.0, 0.5), [0.5, 0.25, 0.0]);
        assert_eq!(rgb(77.0, 0.0, 0.5), [0.5; 3]);
        assert_eq!(
            cellGemHSVtoRGB(361.0, 1.0, 1.0, 0x10, 0x14, 0x18),
            INVALID_PARAMETER
        );
    }
}

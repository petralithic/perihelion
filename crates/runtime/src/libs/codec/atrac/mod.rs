//! cellAtrac: all-data-on-memory decoding of ATRAC3plus RIFF files, with looping. The title
//! hands over the whole `.at3` file (SetDataAndGetMemSize), creates a decoder, and pulls one
//! frame of float PCM per cellAtracDecode. Handles are the title's own guest addresses.
//!
//! The decoder is FFmpeg's ATRAC3plus as extracted by PPSSPP, vendored in
//! `third_party/at3_standalone` (LGPL-2.1) behind `at3_bridge.h`; a build without it links the
//! stub that fails every open. The positions and loop are [`player`].
//!
//! Not here: streaming (GetStreamDataInfo, AddStreamData, the second buffer) and plain ATRAC3.
//! A title that streams gets a log line from SetDataAndGetMemSize, and its frames past what was
//! read decode as silence.

#![allow(non_snake_case, reason = "the firmware's names")]

pub mod player;

use std::sync::{Mutex, MutexGuard, PoisonError};

use player::{Frames, Player, SAMPLES};

use crate::hle::{CELL_OK, err, guest};

const API_FAIL: i32 = err(0x8061_0301);
const NO_DECODER: i32 = err(0x8061_0321);
const UNSET_DATA: i32 = err(0x8061_0322);
const DECODER_WAS_CREATED: i32 = err(0x8061_0323);
const ALLDATA_WAS_DECODED: i32 = err(0x8061_0331);
const UNSET_LOOP_NUM: i32 = err(0x8061_0361);
const ILLEGAL_SAMPLE: i32 = err(0x8061_0371);
/// `CELL_ATRAC_ALLDATA_IS_ON_MEMORY`.
const ALL_ON_MEMORY: u32 = u32::MAX;
const SLOTS: usize = 16;

/// The vendored decoder.
#[cfg(not(test))]
mod at3p {
    use super::{Frames, SAMPLES};
    use std::ffi::{c_int, c_void};

    unsafe extern "C" {
        fn at3p_open(channels: c_int, block_align: *mut c_int) -> *mut c_void;
        fn at3p_close(dec: *mut c_void);
        fn at3p_flush(dec: *mut c_void);
        fn at3p_decode(
            dec: *mut c_void,
            left: *mut f32,
            right: *mut f32,
            samples: *mut c_int,
            frame: *const u8,
            frame_bytes: c_int,
        ) -> c_int;
    }

    pub struct Dec(*mut c_void);

    // SAFETY: the decoder has no thread affinity; it is only used under the slots' lock.
    unsafe impl Send for Dec {}

    impl Dec {
        pub fn open(channels: u32, block_align: u32) -> Option<Self> {
            let mut ba = block_align as c_int;
            // SAFETY: plain values and a pointer to `ba`.
            let d = unsafe { at3p_open(channels as c_int, &raw mut ba) };
            (!d.is_null()).then_some(Self(d))
        }
    }

    impl Drop for Dec {
        fn drop(&mut self) {
            // SAFETY: an open decoder, closed once.
            unsafe { at3p_close(self.0) };
        }
    }

    impl Frames for Dec {
        fn flush(&mut self) {
            // SAFETY: an open decoder.
            unsafe { at3p_flush(self.0) };
        }
        fn decode(&mut self, frame: &[u8], l: &mut [f32; SAMPLES], r: &mut [f32; SAMPLES]) -> bool {
            let mut n: c_int = 0;
            // SAFETY: an open decoder, two 2048-float outputs (the most a frame gives) and the
            // frame's bytes.
            let rc = unsafe {
                at3p_decode(
                    self.0,
                    l.as_mut_ptr(),
                    r.as_mut_ptr(),
                    &raw mut n,
                    frame.as_ptr(),
                    frame.len() as c_int,
                )
            };
            rc >= 0 && n as usize == SAMPLES
        }
    }
}

#[cfg(test)]
mod at3p {
    use super::{Frames, SAMPLES};

    /// Each frame decodes to its first byte.
    pub struct Dec;

    impl Dec {
        pub fn open(_: u32, _: u32) -> Option<Self> {
            Some(Self)
        }
    }

    impl Frames for Dec {
        fn flush(&mut self) {}
        fn decode(&mut self, f: &[u8], l: &mut [f32; SAMPLES], r: &mut [f32; SAMPLES]) -> bool {
            l.fill(f32::from(f[0]));
            r.fill(-f32::from(f[0]));
            true
        }
    }
}

struct Slot {
    handle: u32,
    p: Player,
    dec: Option<at3p::Dec>,
}

static SLOTS_: Mutex<[Option<Slot>; SLOTS]> = Mutex::new([const { None }; SLOTS]);

fn slots() -> MutexGuard<'static, [Option<Slot>; SLOTS]> {
    SLOTS_.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Runs `f` on `handle`'s track, or UNSET_DATA.
fn with(handle: u32, f: impl FnOnce(&mut Slot) -> i32) -> i32 {
    slots()
        .iter_mut()
        .flatten()
        .find(|s| s.handle == handle)
        .map_or(UNSET_DATA, f)
}

pub fn cellAtracSetDataAndGetMemSize(
    handle: u32,
    buf: u32,
    read: u32,
    _buf_bytes: u32,
    work_bytes: u32,
) -> i32 {
    if handle == 0 || buf == 0 {
        return API_FAIL;
    }
    let file = guest::read(buf, read);
    let t = match player::parse_riff(&file) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("[cellAtrac] SetData: not an ATRAC3plus file (0x{e:08X})");
            return e.cast_signed();
        }
    };
    let mut s = slots();
    let Some(i) = s
        .iter()
        .position(|x| x.as_ref().is_some_and(|x| x.handle == handle))
        .or_else(|| s.iter().position(Option::is_none))
    else {
        return API_FAIL;
    };
    if read < t.data_off + t.data_bytes {
        eprintln!(
            "[cellAtrac] SetData: {read} of {} bytes on memory; streaming is not implemented, the rest decodes as silence",
            t.data_off + t.data_bytes
        );
    }
    eprintln!(
        "[cellAtrac] SetData handle=0x{handle:08X} ch={} frames={} first={} end={} loop={:?}",
        t.channels,
        t.data_bytes / t.block_align,
        t.first,
        t.end,
        t.r#loop
    );
    s[i] = Some(Slot {
        handle,
        p: Player::new(t, &file),
        dec: None,
    });
    if work_bytes != 0 {
        guest::w32(work_bytes, 0x1000);
    }
    CELL_OK
}

pub fn cellAtracCreateDecoder(handle: u32, _work: u32, _ppu_prio: u32, _spu_prio: u32) -> i32 {
    with(handle, |s| {
        if s.dec.is_some() {
            return DECODER_WAS_CREATED;
        }
        s.dec = at3p::Dec::open(s.p.t.channels, s.p.t.block_align);
        if s.dec.is_some() { CELL_OK } else { API_FAIL }
    })
}

pub fn cellAtracCreateDecoderExt(handle: u32, work: u32, ppu_prio: u32, _ext: u32) -> i32 {
    cellAtracCreateDecoder(handle, work, ppu_prio, 0)
}

pub fn cellAtracDeleteDecoder(handle: u32) -> i32 {
    let mut s = slots();
    let Some(x) = s
        .iter_mut()
        .find(|x| x.as_ref().is_some_and(|x| x.handle == handle))
    else {
        return UNSET_DATA;
    };
    *x = None;
    CELL_OK
}

/// At most one frame per channel, interleaved big-endian floats.
pub fn cellAtracDecode(handle: u32, out: u32, samples: u32, finish: u32, remain: u32) -> i32 {
    with(handle, |s| {
        let Some(dec) = s.dec.as_mut() else {
            return NO_DECODER;
        };
        if samples != 0 {
            guest::w32(samples, 0);
        }
        let mut pcm = Vec::with_capacity(SAMPLES * 2);
        let Some(o) = s.p.decode(dec, &mut pcm) else {
            if finish != 0 {
                guest::w32(finish, 1);
            }
            return ALLDATA_WAS_DECODED;
        };
        let bytes: Vec<u8> = pcm.iter().flat_map(|v| v.to_bits().to_be_bytes()).collect();
        guest::write(out, &bytes);
        if samples != 0 {
            guest::w32(samples, o.samples);
        }
        if finish != 0 {
            guest::w32(finish, u32::from(o.finished));
        }
        if remain != 0 {
            guest::w32(remain, ALL_ON_MEMORY);
        }
        CELL_OK
    })
}

pub fn cellAtracGetRemainFrame(handle: u32, remain: u32) -> i32 {
    with(handle, |_| {
        guest::w32(remain, ALL_ON_MEMORY);
        CELL_OK
    })
}

pub fn cellAtracGetChannel(handle: u32, out: u32) -> i32 {
    with(handle, |s| {
        guest::w32(out, s.p.t.channels);
        CELL_OK
    })
}

pub fn cellAtracGetMaxSample(handle: u32, out: u32) -> i32 {
    with(handle, |_| {
        guest::w32(out, SAMPLES as u32);
        CELL_OK
    })
}

/// What the next decode gives: the rest of the current frame.
pub fn cellAtracGetNextSample(handle: u32, out: u32) -> i32 {
    with(handle, |s| {
        guest::w32(
            out,
            (SAMPLES as i32 - s.p.pos.rem_euclid(SAMPLES as i32)) as u32,
        );
        CELL_OK
    })
}

/// Counted from the first audible sample; -1 for no loop.
pub fn cellAtracGetSoundInfo(handle: u32, end: u32, loop_start: u32, loop_end: u32) -> i32 {
    with(handle, |s| {
        let t = s.p.t;
        guest::wi32(end, t.end - t.first - 1);
        guest::wi32(loop_start, t.r#loop.map_or(-1, |(a, _)| a - t.first));
        guest::wi32(loop_end, t.r#loop.map_or(-1, |(_, b)| b - t.first - 1));
        CELL_OK
    })
}

pub fn cellAtracGetNextDecodePosition(handle: u32, out: u32) -> i32 {
    with(handle, |s| {
        if s.p.pos >= s.p.t.end {
            return ALLDATA_WAS_DECODED;
        }
        guest::wi32(out, s.p.pos - s.p.t.first);
        CELL_OK
    })
}

/// kbps: `block_align` bytes per 2048 samples at 48 kHz.
pub fn cellAtracGetBitrate(handle: u32, out: u32) -> i32 {
    with(handle, |s| {
        guest::w32(out, s.p.t.block_align * 8 * 48_000 / SAMPLES as u32 / 1000);
        CELL_OK
    })
}

pub fn cellAtracGetLoopInfo(handle: u32, num: u32, status: u32) -> i32 {
    with(handle, |s| {
        guest::wi32(num, s.p.loop_num);
        guest::w32(status, u32::from(s.p.t.r#loop.is_some()));
        CELL_OK
    })
}

pub fn cellAtracSetLoopNum(handle: u32, n: i32) -> i32 {
    with(handle, |s| {
        if s.p.t.r#loop.is_none() && n != 0 {
            return UNSET_LOOP_NUM;
        }
        s.p.loop_num = n;
        CELL_OK
    })
}

pub fn cellAtracResetPlayPosition(handle: u32, sample: u32, _write_bytes: u32) -> i32 {
    with(handle, |s| {
        let Some(p) = i32::try_from(sample)
            .ok()
            .and_then(|n| s.p.t.first.checked_add(n))
            .filter(|&p| p < s.p.t.end)
        else {
            return ILLEGAL_SAMPLE;
        };
        s.p.pos = p;
        CELL_OK
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_title_plays_a_track() {
        guest::reset();
        let f = player::tests::riff(4, [6000, 0, 0], Some((0, 5999)));
        guest::write(0x10000, &f);
        let h = 0x100;
        assert_eq!(cellAtracCreateDecoder(h, 0, 0, 0), UNSET_DATA);
        assert_eq!(
            cellAtracSetDataAndGetMemSize(h, 0x10000, f.len() as u32, 0, 0x200),
            CELL_OK
        );
        assert_eq!(cellAtracDecode(h, 0x20000, 0x300, 0x304, 0x308), NO_DECODER);
        assert_eq!(cellAtracCreateDecoder(h, 0, 0, 0), CELL_OK);
        assert_eq!(cellAtracCreateDecoder(h, 0, 0, 0), DECODER_WAS_CREATED);
        assert_eq!(cellAtracGetSoundInfo(h, 0x400, 0x404, 0x408), CELL_OK);
        assert_eq!([0x400, 0x404, 0x408].map(guest::r32), [5999, 0, 5999]);
        assert_eq!(cellAtracGetNextSample(h, 0x40C), CELL_OK);
        assert_eq!(guest::r32(0x40C), (SAMPLES - 0x170) as u32);
        let mut total = 0;
        loop {
            let rc = cellAtracDecode(h, 0x20000, 0x300, 0x304, 0x308);
            if rc == ALLDATA_WAS_DECODED {
                break;
            }
            assert_eq!(rc, CELL_OK);
            total += guest::r32(0x300);
        }
        assert_eq!(total, 6000);
        assert_eq!(guest::r32(0x304), 1);
        // Frame 2, left then right, big-endian floats.
        assert_eq!(
            cellAtracResetPlayPosition(h, 2 * SAMPLES as u32 - 0x170, 0),
            CELL_OK
        );
        assert_eq!(cellAtracDecode(h, 0x20000, 0x300, 0x304, 0x308), CELL_OK);
        assert_eq!(guest::r32(0x20000), 2.0f32.to_bits());
        assert_eq!(guest::r32(0x20004), (-2.0f32).to_bits());
        assert_eq!(cellAtracSetLoopNum(h, 2), CELL_OK);
        assert_eq!(cellAtracResetPlayPosition(h, 6000, 0), ILLEGAL_SAMPLE);
        assert_eq!(cellAtracDeleteDecoder(h), CELL_OK);
        assert_eq!(cellAtracGetChannel(h, 0x410), UNSET_DATA);
    }
}

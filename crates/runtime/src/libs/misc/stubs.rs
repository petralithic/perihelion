//! The utility libraries a recompiled title has no host for.
//!
//! Printing, overlays, the license
//! area, photo, music and video import and export, remote play, background downloads, game
//! recording and the sub-display. Each keeps its init/end lifecycle and answers "nothing there"
//! or "not supported", as `cellPrint.c`, `cellOvis.c`, `cellLicenseArea.c`, `cellPhotoImport.c`,
//! `cellPhotoExport.c`, `cellRemotePlay.c`, `cellMusicExport.c`, `cellVideoUpload.c`,
//! `cellVideoExport.c`, `cellMusicDecode.c`, `cellMusicDecode2.c`, `cellBGDL.c`,
//! `cellGameRecording.c` and `cellSubdisplay.c` did.
//!
//! One change from the C: a completion callback is a guest function and is called through the
//! guest-call bridge; the C called its address as a host function.

#![allow(non_snake_case, reason = "the firmware's names")]

use super::super::{Lifecycle, rc, rv};
use crate::hle::{CELL_OK, err, guest};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

/// A guest `s32` as the 64-bit register value a guest call takes.
const fn reg(v: i32) -> u64 {
    (v as i64).cast_unsigned()
}

// ---------------------------------------------------------------------------------------------
// cellPrint

const PRINT_NOT_INIT: i32 = err(0x8061_0A01);
const PRINT_ALREADY: i32 = err(0x8061_0A02);
const PRINT_INVALID: i32 = err(0x8061_0A03);
static PRINT: Lifecycle = Lifecycle::new();

pub fn cellPrintInit() -> i32 {
    println!("[cellPrint] Init()");
    PRINT.init(PRINT_ALREADY)
}

pub fn cellPrintEnd() -> i32 {
    println!("[cellPrint] End()");
    PRINT.end();
    CELL_OK
}

/// No printers.
pub fn cellPrintGetPrinterCount(count: u32) -> i32 {
    rc((|| {
        PRINT.check(PRINT_NOT_INIT)?;
        if count == 0 {
            return Err(PRINT_INVALID);
        }
        guest::w32(count, 0);
        Ok(())
    })())
}

// ---------------------------------------------------------------------------------------------
// cellOvis

const OVIS_NOT_INIT: i32 = err(0x8041_0701);
const OVIS_ALREADY: i32 = err(0x8041_0702);
const OVIS_INVALID: i32 = err(0x8041_0703);
static OVIS: Lifecycle = Lifecycle::new();
static OVIS_NEXT: AtomicU32 = AtomicU32::new(1);

pub fn cellOvisInit() -> i32 {
    println!("[cellOvis] Init()");
    let r = OVIS.init(OVIS_ALREADY);
    if r == CELL_OK {
        OVIS_NEXT.store(1, Ordering::Relaxed);
    }
    r
}

pub fn cellOvisTerm() -> i32 {
    println!("[cellOvis] Term()");
    OVIS.end();
    CELL_OK
}

/// An empty overlay table.
pub fn cellOvisGetOverlayTableSize(_file_path: u32, table_size: u32) -> i32 {
    rc((|| {
        OVIS.check(OVIS_NOT_INIT)?;
        if table_size == 0 {
            return Err(OVIS_INVALID);
        }
        guest::w32(table_size, 0);
        Ok(())
    })())
}

/// A new handle each time; nothing is loaded.
pub fn cellOvisCreateOverlay(_table: u32, _table_size: u32, handle: u32) -> i32 {
    rc((|| {
        OVIS.check(OVIS_NOT_INIT)?;
        if handle == 0 {
            return Err(OVIS_INVALID);
        }
        guest::w32(handle, OVIS_NEXT.fetch_add(1, Ordering::Relaxed));
        Ok(())
    })())
}

pub fn cellOvisDestroyOverlay(_handle: u32) -> i32 {
    rc(OVIS.check(OVIS_NOT_INIT))
}

pub fn cellOvisInvalidateOverlay(_handle: u32) -> i32 {
    rc(OVIS.check(OVIS_NOT_INIT))
}

// ---------------------------------------------------------------------------------------------
// cellLicenseArea: the Americas, every area valid.

const LICENSE_INVALID: i32 = err(0x8041_0B01);
const LICENSE_AREA_A: u32 = 2;

fn license_area(out: u32) -> i32 {
    if out == 0 {
        return LICENSE_INVALID;
    }
    guest::w32(out, LICENSE_AREA_A);
    CELL_OK
}

pub fn cellLicenseAreaCheck(area_code: u32) -> i32 {
    println!("[cellLicenseArea] Check()");
    license_area(area_code)
}

pub fn cellLicenseAreaGetAreaCode(area_code: u32) -> i32 {
    license_area(area_code)
}

pub fn cellLicenseAreaIsValid(_area_code: i32, is_valid: u32) -> i32 {
    if is_valid == 0 {
        return LICENSE_INVALID;
    }
    guest::w32(is_valid, 1);
    CELL_OK
}

// ---------------------------------------------------------------------------------------------
// cellPhotoImport, cellPhotoExport, cellMusicExport, cellVideoExport, cellVideoUpload: start
// answers "not supported", through the callback too where there is one.

const PHOTO_IMPORT_NOT_INIT: i32 = err(0x8061_0901);
const PHOTO_IMPORT_ALREADY: i32 = err(0x8061_0902);
const PHOTO_IMPORT_UNSUPPORTED: i32 = err(0x8061_0905);
static PHOTO_IMPORT: Lifecycle = Lifecycle::new();

pub fn cellPhotoImportInit() -> i32 {
    println!("[cellPhotoImport] Init()");
    PHOTO_IMPORT.init(PHOTO_IMPORT_ALREADY)
}

pub fn cellPhotoImportEnd() -> i32 {
    println!("[cellPhotoImport] End()");
    PHOTO_IMPORT.end();
    CELL_OK
}

/// `callback(result, fileData = NULL, userdata)`.
pub fn cellPhotoImportStart(callback: u32, userdata: u32) -> i32 {
    println!("[cellPhotoImport] Start() - not supported");
    if let Err(e) = PHOTO_IMPORT.check(PHOTO_IMPORT_NOT_INIT) {
        return e;
    }
    if callback != 0 {
        guest::call(
            callback,
            &[reg(PHOTO_IMPORT_UNSUPPORTED), 0, u64::from(userdata)],
        );
    }
    PHOTO_IMPORT_UNSUPPORTED
}

/// The shared shape of the export libraries' init, end and start.
struct Export {
    tag: &'static str,
    end_name: &'static str,
    life: Lifecycle,
    not_init: i32,
    already: i32,
    unsupported: i32,
}

impl Export {
    fn init(&self) -> i32 {
        println!("[{}] Init()", self.tag);
        self.life.init(self.already)
    }
    fn end(&self) -> i32 {
        println!("[{}] {}()", self.tag, self.end_name);
        self.life.end();
        CELL_OK
    }
    /// `callback(result, userdata)` when there is a callback.
    fn start(&self, callback: Option<(u32, u32)>) -> i32 {
        println!("[{}] Start() - not supported", self.tag);
        if let Err(e) = self.life.check(self.not_init) {
            return e;
        }
        if let Some((cb, userdata)) = callback
            && cb != 0
        {
            guest::call(cb, &[reg(self.unsupported), u64::from(userdata)]);
        }
        self.unsupported
    }
    /// Writes a 0.0 progress (or duration).
    fn zero_f32(&self, out: u32, invalid: i32) -> i32 {
        rc((|| {
            self.life.check(self.not_init)?;
            if out == 0 {
                return Err(invalid);
            }
            guest::wf32(out, 0.0);
            Ok(())
        })())
    }
}

static PHOTO_EXPORT: Export = Export {
    tag: "cellPhotoExport",
    end_name: "End",
    life: Lifecycle::new(),
    not_init: err(0x8061_0801),
    already: err(0x8061_0802),
    unsupported: err(0x8061_0805),
};

pub fn cellPhotoExportInit() -> i32 {
    PHOTO_EXPORT.init()
}

pub fn cellPhotoExportEnd() -> i32 {
    PHOTO_EXPORT.end()
}

pub fn cellPhotoExportStart(_param: u32, callback: u32, userdata: u32) -> i32 {
    PHOTO_EXPORT.start(Some((callback, userdata)))
}

static MUSIC_EXPORT: Export = Export {
    tag: "cellMusicExport",
    end_name: "End",
    life: Lifecycle::new(),
    not_init: err(0x8061_0601),
    already: err(0x8061_0602),
    unsupported: err(0x8061_0605),
};
const MUSIC_EXPORT_INVALID: i32 = err(0x8061_0603);

pub fn cellMusicExportInit() -> i32 {
    MUSIC_EXPORT.init()
}

pub fn cellMusicExportEnd() -> i32 {
    MUSIC_EXPORT.end()
}

pub fn cellMusicExportStart(_param: u32, callback: u32, userdata: u32) -> i32 {
    MUSIC_EXPORT.start(Some((callback, userdata)))
}

pub fn cellMusicExportGetProgress(progress: u32) -> i32 {
    MUSIC_EXPORT.zero_f32(progress, MUSIC_EXPORT_INVALID)
}

static VIDEO_EXPORT: Export = Export {
    tag: "cellVideoExport",
    end_name: "End",
    life: Lifecycle::new(),
    not_init: err(0x8061_0501),
    already: err(0x8061_0502),
    unsupported: err(0x8061_0505),
};
const VIDEO_EXPORT_INVALID: i32 = err(0x8061_0503);

pub fn cellVideoExportInit() -> i32 {
    VIDEO_EXPORT.init()
}

pub fn cellVideoExportEnd() -> i32 {
    VIDEO_EXPORT.end()
}

pub fn cellVideoExportStart(_param: u32, callback: u32, userdata: u32) -> i32 {
    VIDEO_EXPORT.start(Some((callback, userdata)))
}

pub fn cellVideoExportAbort() -> i32 {
    rc(VIDEO_EXPORT.life.check(VIDEO_EXPORT.not_init))
}

pub fn cellVideoExportGetProgress(progress: u32) -> i32 {
    VIDEO_EXPORT.zero_f32(progress, VIDEO_EXPORT_INVALID)
}

static VIDEO_UPLOAD: Export = Export {
    tag: "cellVideoUpload",
    end_name: "Term",
    life: Lifecycle::new(),
    not_init: err(0x8002_C101),
    already: err(0x8002_C102),
    unsupported: err(0x8002_C104),
};
const VIDEO_UPLOAD_INVALID: i32 = err(0x8002_C103);

pub fn cellVideoUploadInit() -> i32 {
    VIDEO_UPLOAD.init()
}

pub fn cellVideoUploadTerm() -> i32 {
    VIDEO_UPLOAD.end()
}

/// Not supported; the callback is not called.
pub fn cellVideoUploadStart(_param: u32, _callback: u32, _arg: u32) -> i32 {
    VIDEO_UPLOAD.start(None)
}

pub fn cellVideoUploadCancel() -> i32 {
    rc(VIDEO_UPLOAD.life.check(VIDEO_UPLOAD.not_init))
}

/// Idle.
pub fn cellVideoUploadGetStatus(status: u32) -> i32 {
    rc((|| {
        VIDEO_UPLOAD.life.check(VIDEO_UPLOAD.not_init)?;
        if status == 0 {
            return Err(VIDEO_UPLOAD_INVALID);
        }
        guest::w32(status, 0);
        Ok(())
    })())
}

// ---------------------------------------------------------------------------------------------
// cellRemotePlay: never available.

const REMOTE_NOT_INIT: i32 = err(0x8002_9601);
const REMOTE_ALREADY: i32 = err(0x8002_9602);
const REMOTE_INVALID: i32 = err(0x8002_9603);
static REMOTE: Lifecycle = Lifecycle::new();

pub fn cellRemotePlayInit() -> i32 {
    println!("[cellRemotePlay] Init()");
    REMOTE.init(REMOTE_ALREADY)
}

pub fn cellRemotePlayEnd() -> i32 {
    println!("[cellRemotePlay] End()");
    REMOTE.end();
    CELL_OK
}

pub fn cellRemotePlayIsAvailable() -> i32 {
    rc(REMOTE.check(REMOTE_NOT_INIT))
}

/// Disconnected.
pub fn cellRemotePlayGetStatus(status: u32) -> i32 {
    rc((|| {
        REMOTE.check(REMOTE_NOT_INIT)?;
        if status == 0 {
            return Err(REMOTE_INVALID);
        }
        guest::w32(status, 0);
        Ok(())
    })())
}

// ---------------------------------------------------------------------------------------------
// cellMusicDecode and cellMusicDecode2: dormant, decoding not supported.

struct MusicDecode {
    tag: &'static str,
    end_name: &'static str,
    life: Lifecycle,
    not_init: i32,
    already: i32,
    invalid: i32,
    unsupported: i32,
}

impl MusicDecode {
    fn init(&self) -> i32 {
        println!("[{}] Init()", self.tag);
        self.life.init(self.already)
    }
    fn end(&self) -> i32 {
        println!("[{}] {}()", self.tag, self.end_name);
        self.life.end();
        CELL_OK
    }
    fn unsupported(&self) -> i32 {
        rv(self.life.check(self.not_init).map(|()| self.unsupported))
    }
    /// Status 0 (dormant).
    fn status(&self, out: u32) -> i32 {
        rc((|| {
            self.life.check(self.not_init)?;
            if out == 0 {
                return Err(self.invalid);
            }
            guest::w32(out, 0);
            Ok(())
        })())
    }
    /// Nothing read: `*size = 0` and "not supported".
    fn read(&self, size: u32) -> i32 {
        if let Err(e) = self.life.check(self.not_init) {
            return e;
        }
        if size != 0 {
            guest::w32(size, 0);
        }
        self.unsupported
    }
}

static MUSIC_DECODE: MusicDecode = MusicDecode {
    tag: "cellMusicDecode",
    end_name: "Finish",
    life: Lifecycle::new(),
    not_init: err(0x8031_0D01),
    already: err(0x8031_0D02),
    invalid: err(0x8031_0D03),
    unsupported: err(0x8031_0D04),
};

pub fn cellMusicDecodeInit(_callback: u32, _arg: u32) -> i32 {
    MUSIC_DECODE.init()
}

pub fn cellMusicDecodeFinish() -> i32 {
    MUSIC_DECODE.end()
}

pub fn cellMusicDecodeSetDecodeCommand(_command: i32) -> i32 {
    MUSIC_DECODE.unsupported()
}

pub fn cellMusicDecodeGetDecodeStatus(status: u32) -> i32 {
    MUSIC_DECODE.status(status)
}

pub fn cellMusicDecodeRead(_buf: u32, size: u32) -> i32 {
    MUSIC_DECODE.read(size)
}

pub fn cellMusicDecodeGetSelectionContext(_ctx: u32) -> i32 {
    MUSIC_DECODE.unsupported()
}

pub fn cellMusicDecodeSetSelectionContext(_ctx: u32) -> i32 {
    MUSIC_DECODE.unsupported()
}

static MUSIC_DECODE2: MusicDecode = MusicDecode {
    tag: "cellMusicDecode2",
    end_name: "Finalize",
    life: Lifecycle::new(),
    not_init: err(0x8031_0D11),
    already: err(0x8031_0D12),
    invalid: err(0x8031_0D13),
    unsupported: err(0x8031_0D14),
};

pub fn cellMusicDecode2Init(_callback: u32, _arg: u32) -> i32 {
    MUSIC_DECODE2.init()
}

pub fn cellMusicDecode2Finalize() -> i32 {
    MUSIC_DECODE2.end()
}

pub fn cellMusicDecode2SetDecodeCommand(_command: i32) -> i32 {
    MUSIC_DECODE2.unsupported()
}

pub fn cellMusicDecode2GetDecodeStatus(status: u32) -> i32 {
    MUSIC_DECODE2.status(status)
}

pub fn cellMusicDecode2Read(_buf: u32, size: u32) -> i32 {
    MUSIC_DECODE2.read(size)
}

pub fn cellMusicDecode2GetInfo(info: u32) -> i32 {
    rv((|| {
        MUSIC_DECODE2.life.check(MUSIC_DECODE2.not_init)?;
        if info == 0 {
            return Err(MUSIC_DECODE2.invalid);
        }
        Ok(MUSIC_DECODE2.unsupported)
    })())
}

pub fn cellMusicDecode2GetSelectionContext(_ctx: u32) -> i32 {
    MUSIC_DECODE2.unsupported()
}

pub fn cellMusicDecode2SetSelectionContext(_ctx: u32) -> i32 {
    MUSIC_DECODE2.unsupported()
}

// ---------------------------------------------------------------------------------------------
// cellBGDL: no downloads.

const BGDL_NOT_INIT: i32 = err(0x8041_0901);
const BGDL_ALREADY: i32 = err(0x8041_0902);
const BGDL_INVALID: i32 = err(0x8041_0903);
const BGDL_NOT_FOUND: i32 = err(0x8041_0904);
const BGDL_BUSY: i32 = err(0x8041_0905);
static BGDL: Lifecycle = Lifecycle::new();

fn bgdl_not_found() -> i32 {
    rv(BGDL.check(BGDL_NOT_INIT).map(|()| BGDL_NOT_FOUND))
}

pub fn cellBgdlInit() -> i32 {
    println!("[cellBGDL] Init()");
    BGDL.init(BGDL_ALREADY)
}

pub fn cellBgdlTerm() -> i32 {
    println!("[cellBGDL] Term()");
    BGDL.end();
    CELL_OK
}

pub fn cellBgdlGetInfo(_id: u32, _info: u32) -> i32 {
    bgdl_not_found()
}

pub fn cellBgdlGetList(_list: u32, _max_entries: u32, num_entries: u32) -> i32 {
    rc((|| {
        BGDL.check(BGDL_NOT_INIT)?;
        if num_entries == 0 {
            return Err(BGDL_INVALID);
        }
        guest::w32(num_entries, 0);
        Ok(())
    })())
}

pub fn cellBgdlStartDownload(_url: u32, _content_id: u32, _id: u32) -> i32 {
    println!("[cellBGDL] StartDownload() - stub");
    rv(BGDL.check(BGDL_NOT_INIT).map(|()| BGDL_BUSY))
}

pub fn cellBgdlPauseDownload(_id: u32) -> i32 {
    bgdl_not_found()
}

pub fn cellBgdlResumeDownload(_id: u32) -> i32 {
    bgdl_not_found()
}

pub fn cellBgdlCancelDownload(_id: u32) -> i32 {
    bgdl_not_found()
}

// ---------------------------------------------------------------------------------------------
// cellGameRecording: the lifecycle and the recording flag, nothing recorded.

const REC_NOT_INIT: i32 = err(0x8061_0701);
const REC_ALREADY: i32 = err(0x8061_0702);
const REC_INVALID: i32 = err(0x8061_0703);
static REC: Lifecycle = Lifecycle::new();
static RECORDING: AtomicBool = AtomicBool::new(false);

fn rec_set(tag: Option<&str>, on: bool) -> i32 {
    if let Some(t) = tag {
        println!("[cellGameRecording] {t}()");
    }
    rc(REC.check(REC_NOT_INIT).map(|()| {
        RECORDING.store(on, Ordering::Relaxed);
    }))
}

pub fn cellGameRecordingInit(_param: u32) -> i32 {
    println!("[cellGameRecording] Init()");
    let r = REC.init(REC_ALREADY);
    if r == CELL_OK {
        RECORDING.store(false, Ordering::Relaxed);
    }
    r
}

pub fn cellGameRecordingEnd() -> i32 {
    println!("[cellGameRecording] End()");
    REC.end();
    RECORDING.store(false, Ordering::Relaxed);
    CELL_OK
}

pub fn cellGameRecordingStart() -> i32 {
    rec_set(Some("Start"), true)
}

pub fn cellGameRecordingStop() -> i32 {
    rec_set(Some("Stop"), false)
}

pub fn cellGameRecordingPause() -> i32 {
    rec_set(None, false)
}

pub fn cellGameRecordingResume() -> i32 {
    rec_set(None, true)
}

pub fn cellGameRecordingIsRecording() -> i32 {
    rv(REC
        .check(REC_NOT_INIT)
        .map(|()| i32::from(RECORDING.load(Ordering::Relaxed))))
}

pub fn cellGameRecordingGetDuration(duration: u32) -> i32 {
    rc((|| {
        REC.check(REC_NOT_INIT)?;
        if duration == 0 {
            return Err(REC_INVALID);
        }
        guest::wf32(duration, 0.0);
        Ok(())
    })())
}

// ---------------------------------------------------------------------------------------------
// cellSubdisplay: never connected.

const SUB_NOT_INIT: i32 = err(0x8002_9501);
const SUB_ALREADY: i32 = err(0x8002_9502);
const SUB_INVALID: i32 = err(0x8002_9503);
/// `sizeof(CellSubdisplayTouchData)`: a count and four points of four `u16`s.
const SUB_TOUCH_SIZE: u32 = 4 + 4 * 8;
static SUB: Lifecycle = Lifecycle::new();

pub fn cellSubdisplayInit(_config: u32) -> i32 {
    println!("[cellSubdisplay] Init()");
    SUB.init(SUB_ALREADY)
}

pub fn cellSubdisplayEnd() -> i32 {
    println!("[cellSubdisplay] End()");
    SUB.end();
    CELL_OK
}

pub fn cellSubdisplayStart() -> i32 {
    println!("[cellSubdisplay] Start()");
    rc(SUB.check(SUB_NOT_INIT))
}

pub fn cellSubdisplayStop() -> i32 {
    println!("[cellSubdisplay] Stop()");
    rc(SUB.check(SUB_NOT_INIT))
}

/// 1 MB.
pub fn cellSubdisplayGetRequiredMemory(size: u32) -> i32 {
    if size == 0 {
        return SUB_INVALID;
    }
    guest::w32(size, 1024 * 1024);
    CELL_OK
}

/// No touches.
pub fn cellSubdisplayGetTouchData(data: u32) -> i32 {
    rc((|| {
        SUB.check(SUB_NOT_INIT)?;
        if data == 0 {
            return Err(SUB_INVALID);
        }
        guest::zero(data, SUB_TOUCH_SIZE);
        Ok(())
    })())
}

pub fn cellSubdisplayIsConnected() -> i32 {
    rc(SUB.check(SUB_NOT_INIT))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hle::guest::{CALLS, r32, reset};

    // The libraries keep process-wide state, so each is checked in one test, start to end.

    #[test]
    fn print_ovis_license() {
        reset();
        assert_eq!(cellPrintGetPrinterCount(0x100), PRINT_NOT_INIT);
        assert_eq!(cellPrintInit(), CELL_OK);
        assert_eq!(cellPrintInit(), PRINT_ALREADY);
        guest::w32(0x100, 7);
        assert_eq!(cellPrintGetPrinterCount(0x100), CELL_OK);
        assert_eq!(r32(0x100), 0);
        assert_eq!(cellPrintGetPrinterCount(0), PRINT_INVALID);
        assert_eq!(cellPrintEnd(), CELL_OK);

        assert_eq!(cellOvisCreateOverlay(0, 0, 0x200), OVIS_NOT_INIT);
        assert_eq!(cellOvisInit(), CELL_OK);
        assert_eq!(cellOvisCreateOverlay(0, 0, 0x200), CELL_OK);
        assert_eq!(cellOvisCreateOverlay(0, 0, 0x204), CELL_OK);
        assert_eq!((r32(0x200), r32(0x204)), (1, 2));
        assert_eq!(cellOvisGetOverlayTableSize(0, 0), OVIS_INVALID);
        assert_eq!(cellOvisDestroyOverlay(1), CELL_OK);
        cellOvisTerm();
        assert_eq!(cellOvisInvalidateOverlay(1), OVIS_NOT_INIT);

        assert_eq!(cellLicenseAreaCheck(0x300), CELL_OK);
        assert_eq!(r32(0x300), 2);
        assert_eq!(cellLicenseAreaIsValid(9, 0x304), CELL_OK);
        assert_eq!(r32(0x304), 1);
        assert_eq!(cellLicenseAreaGetAreaCode(0), LICENSE_INVALID);
    }

    #[test]
    fn exports_call_back_with_not_supported() {
        reset();
        assert_eq!(cellPhotoExportStart(0, 0x4000, 9), err(0x8061_0801));
        assert_eq!(cellPhotoExportInit(), CELL_OK);
        assert_eq!(cellPhotoExportStart(0, 0x4000, 9), err(0x8061_0805));
        assert_eq!(cellPhotoImportInit(), CELL_OK);
        assert_eq!(cellPhotoImportStart(0x5000, 3), PHOTO_IMPORT_UNSUPPORTED);
        assert_eq!(cellVideoUploadInit(), CELL_OK);
        assert_eq!(cellVideoUploadStart(0, 0x6000, 1), err(0x8002_C104));
        CALLS.with_borrow(|c| {
            assert_eq!(c.len(), 2, "upload calls nothing back");
            assert_eq!(c[0].0, 0x4000);
            assert_eq!(c[0].1[0] as u32, 0x8061_0805);
            assert_eq!(c[0].1[0] >> 32, 0xFFFF_FFFF, "sign-extended");
            assert_eq!(c[0].1[1], 9);
            assert_eq!((c[1].0, c[1].1[1], c[1].1[2]), (0x5000, 0, 3));
        });
        guest::w32(0x700, 0x3F80_0000);
        assert_eq!(cellVideoExportGetProgress(0x700), err(0x8061_0501));
        assert_eq!(cellVideoExportInit(), CELL_OK);
        assert_eq!(cellVideoExportGetProgress(0x700), CELL_OK);
        assert_eq!(r32(0x700), 0);
        assert_eq!(cellVideoExportGetProgress(0), VIDEO_EXPORT_INVALID);
        assert_eq!(cellMusicExportInit(), CELL_OK);
        assert_eq!(cellMusicExportInit(), err(0x8061_0602));
        assert_eq!(cellMusicExportEnd(), CELL_OK);
        assert_eq!(cellVideoUploadGetStatus(0x710), CELL_OK);
    }

    #[test]
    fn music_decode_is_dormant() {
        reset();
        guest::w32(0x800, 5);
        assert_eq!(cellMusicDecodeRead(0, 0x800), err(0x8031_0D01));
        assert_eq!(r32(0x800), 5);
        assert_eq!(cellMusicDecodeInit(0, 0), CELL_OK);
        assert_eq!(cellMusicDecodeRead(0, 0x800), err(0x8031_0D04));
        assert_eq!(r32(0x800), 0);
        assert_eq!(cellMusicDecodeGetDecodeStatus(0), err(0x8031_0D03));
        assert_eq!(cellMusicDecodeFinish(), CELL_OK);
        assert_eq!(cellMusicDecode2Init(0, 0), CELL_OK);
        assert_eq!(cellMusicDecode2GetInfo(0), err(0x8031_0D13));
        assert_eq!(cellMusicDecode2GetInfo(4), err(0x8031_0D14));
        assert_eq!(cellMusicDecode2SetDecodeCommand(1), err(0x8031_0D14));
    }

    #[test]
    fn bgdl_recording_subdisplay() {
        reset();
        assert_eq!(cellBgdlGetInfo(0, 0), BGDL_NOT_INIT);
        assert_eq!(cellBgdlInit(), CELL_OK);
        assert_eq!(cellBgdlGetInfo(0, 0), BGDL_NOT_FOUND);
        assert_eq!(cellBgdlStartDownload(0, 0, 0), BGDL_BUSY);
        assert_eq!(cellBgdlGetList(0, 0, 0), BGDL_INVALID);

        assert_eq!(cellGameRecordingIsRecording(), REC_NOT_INIT);
        assert_eq!(cellGameRecordingInit(0), CELL_OK);
        assert_eq!(cellGameRecordingIsRecording(), 0);
        assert_eq!(cellGameRecordingStart(), CELL_OK);
        assert_eq!(cellGameRecordingIsRecording(), 1);
        assert_eq!(cellGameRecordingPause(), CELL_OK);
        assert_eq!(cellGameRecordingIsRecording(), 0);
        assert_eq!(cellGameRecordingGetDuration(0), REC_INVALID);
        assert_eq!(cellGameRecordingEnd(), CELL_OK);

        guest::write(0x900, &[0xAA; 40]);
        assert_eq!(cellSubdisplayInit(0), CELL_OK);
        assert_eq!(cellSubdisplayGetTouchData(0x900), CELL_OK);
        assert!(guest::read(0x900, 36).iter().all(|&b| b == 0));
        assert_eq!(guest::read(0x900 + 36, 1), [0xAA]);
        assert_eq!(cellSubdisplayIsConnected(), 0);
        assert_eq!(cellSubdisplayGetRequiredMemory(0x990), CELL_OK);
        assert_eq!(r32(0x990), 1 << 20);
        assert_eq!(cellRemotePlayIsAvailable(), REMOTE_NOT_INIT);
        assert_eq!(cellRemotePlayInit(), CELL_OK);
        assert_eq!(cellRemotePlayIsAvailable(), 0);
    }
}

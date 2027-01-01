//! cellGame: which title is running, and the check of its data on the hard disk.
//!
//! A title asks about a folder of its own under `/dev_hdd0/game`, and the firmware answers
//! through the title's callback, which is handed three structures to read and fill in.

#![allow(non_snake_case, reason = "the firmware's names")]

use super::psf::{GameData, Psf};
use crate::hle::{CELL_OK, err, guest};
use crate::ppu::image::structures;
use std::path::Path;
use std::sync::{Mutex, PoisonError};

pub mod content;
use content::host;

const GAME_ERROR_PARAM: i32 = err(0x8002_CB07);
/// Both calls' errors: `CELL_GAMEDATA_ERROR_*` and `CELL_HDDGAME_ERROR_*`, numbered alike.
#[derive(Clone, Copy)]
struct Errors(u32);

impl Errors {
    const GAME_DATA: Self = Self(0x8002_B600);
    const HDD_GAME: Self = Self(0x8002_BA00);

    const fn cb_result(self) -> i32 {
        err(self.0 + 1)
    }
    const fn access(self) -> i32 {
        err(self.0 + 2)
    }
    const fn param(self) -> i32 {
        err(self.0 + 4)
    }
}

/// What the title's PARAM.SFO says about it.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Title {
    id: Vec<u8>,
    name: Vec<u8>,
    app_version: Vec<u8>,
    /// Installed on the hard disk (category HG), so `/dev_hdd0/game/<id>` is the game itself.
    on_hdd: bool,
}

impl Title {
    /// What is known without a PARAM.SFO.
    const NONE: Self = Self {
        id: Vec::new(),
        name: Vec::new(),
        app_version: Vec::new(),
        on_hdd: false,
    };

    fn read(psf: &Psf) -> Self {
        let text = |key| psf.text(key).unwrap_or_default().to_vec();
        Self {
            id: text("TITLE_ID"),
            name: text("TITLE"),
            app_version: text("APP_VER"),
            on_hdd: psf.text("CATEGORY") == Some(b"HG"),
        }
    }
}

static TITLE: Mutex<Title> = Mutex::new(Title::NONE);

fn title() -> Title {
    TITLE.lock().unwrap_or_else(PoisonError::into_inner).clone()
}

/// The running title's id (`BCUS98124`); empty when its PARAM.SFO couldn't be read.
#[must_use]
pub fn title_id() -> Vec<u8> {
    title().id
}

/// Reads the title's PARAM.SFO. Call it before guest code runs.
pub fn read_param_sfo(path: &Path) {
    let file = std::fs::read(path).unwrap_or_default();
    let Some(psf) = Psf::parse(&file) else {
        println!("[cellGame] no PARAM.SFO at {}", path.display());
        return;
    };
    let t = Title::read(&psf);
    println!(
        "[cellGame] {} \"{}\" ({})",
        String::from_utf8_lossy(&t.id),
        String::from_utf8_lossy(&t.name),
        path.display()
    );
    *TITLE.lock().unwrap_or_else(PoisonError::into_inner) = t;
    content::keep(file);
}

// ---- Free space ----

/// Free space on the disk that has, or would have, `folder`; none when the host won't say.
fn free_bytes(folder: &Path) -> Option<u64> {
    // Nothing need exist yet: the nearest folder that does is on the same disk.
    let there = folder.ancestors().find(|p| p.exists())?;
    #[cfg(windows)]
    {
        use std::os::windows::ffi::OsStrExt;
        use windows_sys::Win32::Storage::FileSystem::GetDiskFreeSpaceExW;
        let wide: Vec<u16> = there.as_os_str().encode_wide().chain([0]).collect();
        let mut free = 0;
        // SAFETY: a NUL-terminated path and one place to write; the others may be null.
        let ok = unsafe {
            GetDiskFreeSpaceExW(
                wide.as_ptr(),
                &raw mut free,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
            )
        };
        (ok != 0).then_some(free)
    }
    #[cfg(all(unix, not(target_family = "wasm")))]
    {
        use std::os::unix::ffi::OsStrExt;
        let path = std::ffi::CString::new(there.as_os_str().as_bytes()).ok()?;
        // SAFETY: a NUL-terminated path; the call fills `s` or fails.
        let s = unsafe {
            let mut s: libc::statvfs = std::mem::zeroed();
            if libc::statvfs(path.as_ptr(), &raw mut s) != 0 {
                return None;
            }
            s
        };
        #[allow(
            clippy::unnecessary_cast,
            clippy::cast_lossless,
            reason = "the fields' sizes differ between hosts"
        )]
        Some((s.f_bavail as u64).saturating_mul(s.f_frsize as u64))
    }
    #[cfg(not(any(windows, all(unix, not(target_family = "wasm")))))]
    {
        let _ = there;
        None
    }
}

/// `hddFreeSizeKB` for that many bytes. Titles multiply it by 1,024 in 32 bits, so a disk with
/// 4 GiB free or more would read as whatever is left over: inFAMOUS 2 found "not enough space"
/// on one with 41.7 GB. From there up it is 40 GiB less 256 KiB, still nearly 4 GiB once
/// wrapped. A nearly full disk still reads as one.
const fn free_kb(bytes: Option<u64>) -> u32 {
    const REPORTED: u32 = 40 * 1024 * 1024 - 256;
    // A host that can't say isn't one with a full disk.
    match bytes {
        Some(b) if b >> 32 == 0 => (b >> 10) as u32,
        _ => REPORTED,
    }
}

// ---- The data check ----

/// Guest memory for the callback's structures, moved by [`structures`]. One check runs at a time.
const RESULT: u32 = 0x0252_0000;
static CHECK: Mutex<()> = Mutex::new(());

/// `CellGameDataStatGet` (`CellHddGameStatGet` is the same): the offsets of its fields.
mod get {
    pub const AT: u32 = super::RESULT + 0x20;
    pub const FREE_KB: u32 = AT;
    pub const IS_NEW: u32 = AT + 0x004;
    /// Paths of 1,055 bytes.
    pub const CONTENT_PATH: u32 = AT + 0x008;
    pub const DATA_PATH: u32 = AT + 0x427;
    /// `CellGameDataSystemFileParam`: the title in 128 bytes, then in 20 languages.
    pub const PARAM: u32 = AT + 0x860;
    pub const TITLE: u32 = PARAM;
    pub const TITLE_ID: u32 = PARAM + 0xA80;
    pub const DATA_VERSION: u32 = PARAM + 0xA8C;
    /// Then the attribute, the resolutions and the sound formats.
    pub const PARENTAL_LEVEL: u32 = PARAM + 0xA94;
    pub const SIZE_KB: u32 = PARAM + 0xBA4;
    pub const SIZE: u32 = 0x860 + 0xBA4 + 4 + 4 + 68;
}
/// `CellGameDataStatSet`: a pointer to the parameters to write, null for none.
const SET: u32 = get::AT + get::SIZE;
const END: u32 = SET + 0x20;

/// `sizeKB`: not worked out.
const SIZE_NOT_CALCULATED: u32 = u32::MAX;

/// Writes `text`, cut to fit `room` bytes with its NUL.
fn write_text(at: u32, text: &[u8], room: usize) {
    guest::write(at, &text[..text.len().min(room - 1)]);
}

/// The parameters at `at`, a `CellGameDataSystemFileParam`.
fn read_param(at: u32) -> GameData {
    let text = |field: u32, room| guest::cstr(at + (field - get::PARAM), room);
    let int = |n: u32| guest::r32(at + (get::PARENTAL_LEVEL - get::PARAM) + 4 * n);
    GameData {
        title: text(get::TITLE, 128),
        titles: (1..=20).map(|n| text(get::TITLE + 128 * n, 128)).collect(),
        id: text(get::TITLE_ID, 10),
        version: text(get::DATA_VERSION, 6),
        parental_level: int(0),
        attribute: int(1),
        resolution: int(2),
        sound_format: int(3),
    }
}

/// `CELL_GAMEDATA_CBRESULT_OK`: the title wants its folder. 1 is all right too, but leaves things
/// as they are.
const WANTED: i32 = 0;

/// Runs the title's callback on data folder `directory`, and creates the folder when there is
/// none and the title wants it. The parameters a callback asks to have written to a folder that
/// is there already are not kept: that one may be the game's update.
fn check(directory: u32, callback: u32, errors: Errors) -> i32 {
    if directory == 0 || callback == 0 {
        return errors.param();
    }
    let Some(name) = content::plain(&guest::cstr(directory, 32)) else {
        return errors.param();
    };
    let _one = CHECK.lock().unwrap_or_else(PoisonError::into_inner);
    let t = title();
    let path = format!("/dev_hdd0/game/{name}");
    let folder = host::folder(&path);
    let there = folder.is_dir();
    let free = free_bytes(&host::folder("/dev_hdd0/game"));

    // A folder made here says what it is. An update's file, which has the program's version too,
    // was the title's own to begin with.
    let file = std::fs::read(folder.join("PARAM.SFO")).unwrap_or_default();
    let own = Psf::parse(&file).filter(|p| p.text("APP_VER").is_none());
    let own = |key| own.as_ref().and_then(|p| p.text(key));

    let moved = structures(RESULT) - RESULT;
    guest::zero(moved + RESULT, END - RESULT);
    guest::w32(moved + get::FREE_KB, free_kb(free));
    guest::w32(moved + get::IS_NEW, u32::from(!there));
    write_text(moved + get::CONTENT_PATH, path.as_bytes(), 1055);
    let data = format!("{path}/USRDIR");
    write_text(moved + get::DATA_PATH, data.as_bytes(), 1055);
    write_text(moved + get::TITLE, own("TITLE").unwrap_or(&t.name), 128);
    write_text(moved + get::TITLE_ID, name.as_bytes(), 10);
    let version = own("VERSION").unwrap_or(&t.app_version);
    write_text(moved + get::DATA_VERSION, version, 6);
    guest::w32(moved + get::SIZE_KB, SIZE_NOT_CALCULATED);
    let structures = [RESULT, get::AT, SET].map(|at| u64::from(moved + at));
    guest::call(callback, &structures);
    let result = guest::r32(moved + RESULT).cast_signed();
    println!(
        "[cellGame] {path}{}: the title's data callback answered {result}",
        if there { "" } else { ", which isn't there yet" }
    );
    if result < 0 {
        return errors.cb_result();
    }
    if !there && result == WANTED {
        let param = match guest::r32(moved + SET) {
            0 => moved + get::PARAM,
            at => at,
        };
        if let Err(e) = create(&folder, &read_param(param)) {
            println!("[cellGame] {path} can't be created: {e}");
            return errors.access();
        }
        println!("[cellGame] created {path}");
    }
    CELL_OK
}

fn create(folder: &Path, param: &GameData) -> std::io::Result<()> {
    std::fs::create_dir_all(folder.join("USRDIR"))?;
    std::fs::write(folder.join("PARAM.SFO"), param.to_psf())
}

pub fn cellGameDataCheckCreate2(version: u32, directory: u32, _dialog: u32, callback: u32) -> i32 {
    if version != 0 {
        return Errors::GAME_DATA.param();
    }
    check(directory, callback, Errors::GAME_DATA)
}

/// The same call under its first name (Tools of Destruction): its arguments are the same.
pub fn cellGameDataCheckCreate(version: u32, directory: u32, dialog: u32, callback: u32) -> i32 {
    cellGameDataCheckCreate2(version, directory, dialog, callback)
}

/// Early titles pass a version of their own, which this call never looked at.
pub fn cellHddGameCheck(_version: u32, directory: u32, _dialog: u32, callback: u32) -> i32 {
    check(directory, callback, Errors::HDD_GAME)
}

/// The title's id when it runs from the hard disk. The file layer asks once guest code runs, when
/// it no longer changes.
#[cfg(not(test))]
pub fn hdd_title() -> Option<&'static str> {
    static ID: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
    ID.get_or_init(|| {
        let t = title();
        (t.on_hdd && !t.id.is_empty()).then(|| String::from_utf8_lossy(&t.id).into_owned())
    })
    .as_deref()
}

pub mod ffi {
    //! For the game's `main`. Nothing here panics.
    use std::ffi::{CStr, c_char};
    use std::path::Path;

    /// `void cellGame_init_from_paramsfo(const char* sfo_path)`: [`super::read_param_sfo`].
    ///
    /// # Safety
    /// `path` is null or a NUL-terminated string.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn cellGame_init_from_paramsfo(path: *const c_char) {
        if !path.is_null() {
            // SAFETY: the caller's contract.
            let path = unsafe { CStr::from_ptr(path) }.to_string_lossy();
            super::read_param_sfo(Path::new(&*path));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn free_space_never_wraps_in_32_bits() {
        const GIB: u64 = 1 << 30;
        assert_eq!(free_kb(Some(0)), 0);
        assert_eq!(free_kb(None), 40 * 1024 * 1024 - 256);
        assert_eq!(free_kb(Some(4 * GIB - 4096)), 4 * 1024 * 1024 - 4);
        for much in [4 * GIB, 12 * GIB, u64::MAX] {
            assert_eq!(free_kb(Some(much)), 40 * 1024 * 1024 - 256);
            assert_eq!(free_kb(Some(much)).wrapping_mul(1024), 0xFFFC_0000);
        }
    }

    /// The C measured `./gamedata`, wherever the program was started, until another call had
    /// worked out where the data is.
    #[test]
    fn free_space_is_that_of_the_disk_the_data_goes_to() {
        let there = std::env::temp_dir();
        let a = free_bytes(&there.join("not/there/yet")).unwrap();
        let b = free_bytes(&there).unwrap();
        assert!(a > 0 && a.abs_diff(b) < 1 << 30, "{a} {b}");
        assert!(host::folder("/dev_hdd0/game").is_absolute());
    }

    #[test]
    fn the_callback_gets_the_title_and_its_folder() {
        guest_memory(|| {
            *TITLE.lock().unwrap() = Title {
                id: b"BCUS98124".to_vec(),
                name: vec![b'n'; 200],
                app_version: b"01.20".to_vec(),
                on_hdd: false,
            };
            guest::write(0x100, b"BCUS98124\0");
            assert_eq!(cellGameDataCheckCreate2(0, 0x100, 0, 0x200), CELL_OK);
            let call = guest::CALLS.with_borrow(|c| c[0]);
            assert_eq!(call.0, 0x200);
            assert_eq!(call.1[..3], [RESULT, get::AT, SET].map(u64::from));
            let text = |at| String::from_utf8(guest::cstr(at, 1055)).unwrap();
            assert_eq!(text(get::CONTENT_PATH), "/dev_hdd0/game/BCUS98124");
            assert_eq!(text(get::DATA_PATH), "/dev_hdd0/game/BCUS98124/USRDIR");
            assert_eq!(text(get::TITLE), "n".repeat(127));
            assert_eq!(text(get::TITLE_ID), "BCUS98124");
            assert_eq!(text(get::DATA_VERSION), "01.20");
            assert_eq!(guest::r32(get::SIZE_KB), SIZE_NOT_CALCULATED);
            assert_eq!(guest::r32(SET), 0);
            assert_eq!(guest::r32(get::IS_NEW), 1);
            // Where A Crack in Time's own callback ends the title: the last byte of its room.
            assert_eq!(get::TITLE + 127, get::AT + 0x8DF);
        });
    }

    #[test]
    fn bad_arguments_never_reach_the_title() {
        guest_memory(|| {
            for (v, d, c) in [(1, 0x100, 0x200), (0, 0, 0x200), (0, 0x100, 0)] {
                let r = cellGameDataCheckCreate2(v, d, 0, c);
                assert_eq!(r, err(0x8002_B604));
            }
            assert_eq!(cellHddGameCheck(9, 0, 0, 0x200), err(0x8002_BA04));
            guest::write(0x100, b"../../x\0");
            assert_eq!(cellHddGameCheck(9, 0x100, 0, 0x200), err(0x8002_BA04));
            guest::write(0x100, b"TEST00002\0");
            assert!(guest::CALLS.with_borrow(Vec::is_empty));
            assert_eq!(cellHddGameCheck(9, 0x100, 0, 0x200), CELL_OK);
        });
    }

    /// Every folder was said to be there. Quest for Booty then never installed its data, and
    /// called it corrupted. A callback in these tests answers 0.
    #[test]
    fn a_missing_folder_is_new_and_is_created_when_wanted() {
        guest_memory(|| {
            let folder = host::folder("/dev_hdd0/game/TEST00003");
            guest::write(0x100, b"TEST00003\0");
            assert_eq!(cellGameDataCheckCreate(0, 0x100, 0, 0x200), CELL_OK);
            assert_eq!(guest::r32(get::IS_NEW), 1);
            assert!(folder.join("USRDIR").is_dir());

            // The second time it is there, and says itself what it is.
            let own = GameData {
                title: b"Data".to_vec(),
                version: b"02.00".to_vec(),
                ..GameData::default()
            };
            std::fs::write(folder.join("PARAM.SFO"), own.to_psf()).unwrap();
            assert_eq!(cellGameDataCheckCreate(0, 0x100, 0, 0x200), CELL_OK);
            assert_eq!(guest::r32(get::IS_NEW), 0);
            assert_eq!(guest::cstr(get::TITLE, 128), b"Data");
            let param = read_param(get::PARAM);
            assert_eq!(param.version, b"02.00");
            assert_eq!(param.id, b"TEST00003");
            // Nothing is written to a folder that was there.
            let kept = std::fs::read(folder.join("PARAM.SFO")).unwrap();
            assert_eq!(kept, own.to_psf());
        });
    }

    /// The test's guest memory ends below the structures; this gives them room.
    fn guest_memory(f: impl FnOnce()) {
        guest::reset();
        guest::grow(END as usize);
        let clean = || drop(std::fs::remove_dir_all(host::folder("/")));
        clean();
        f();
        clean();
        guest::reset();
    }
}

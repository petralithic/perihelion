//! The rest of cellGame: which content the title started from, its data folder on the hard
//! disk, and what its PARAM.SFO says.
//!
//! A title opens a check on one content (`BootCheck` for what it started from, `DataCheck` for
//! a folder it names), creates the folder if there is none, and gets the content's paths from
//! `ContentPermit`. A check here never answers BUSY: a new one takes the place of the last,
//! since a title that leaves one open would find every later check refused.
//!
//! Constants, structures and signatures are PSL1GHT's `sysutil/game.h`; the error codes and
//! the disc's paths are the ones of this repository's earlier C cellGame.

use super::{GAME_ERROR_PARAM, SIZE_NOT_CALCULATED, free_bytes, free_kb, title};
use crate::hle::{CELL_OK, err, guest};
use crate::libs::system::psf::Psf;
use std::sync::{Mutex, MutexGuard, PoisonError};

const ERROR_NOTFOUND: i32 = err(0x8002_CB04);
const ERROR_ACCESS: i32 = err(0x8002_CB09);
const ERROR_EXIST: i32 = err(0x8002_CB26);
/// `DataCheck`: nothing wrong, and no such folder yet. The title may create it.
const RET_NONE: i32 = 2;

const TYPE_DISC: u32 = 1;
const TYPE_HDD: u32 = 2;
const TYPE_DATA: u32 = 3;

const DIRECTORY_SIZE: usize = 32;
const PATH_SIZE: usize = 128;

/// Where the disc's content is.
const DISC: &str = "/dev_bdvd/PS3_GAME";

/// The content of the last check, by its path.
static CHECKED: Mutex<Option<String>> = Mutex::new(None);
/// The title's whole PARAM.SFO.
static SFO: Mutex<Vec<u8>> = Mutex::new(Vec::new());

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Keeps the title's PARAM.SFO for the calls that read a parameter of it.
pub(super) fn keep(file: Vec<u8>) {
    *lock(&SFO) = file;
}

/// A folder name that stays inside `/dev_hdd0/game`.
pub(super) fn plain(name: &[u8]) -> Option<String> {
    let ok = !name.is_empty()
        && name.len() < DIRECTORY_SIZE
        && name
            .iter()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_'));
    ok.then(|| String::from_utf8_lossy(name).into_owned())
}

/// `CellGameContentSize`: free space, the content's size and that of its system files, in KB.
fn put_size(at: u32, size_kb: u32) {
    if at != 0 {
        guest::w32(at, free_kb(free_bytes(&host::folder("/dev_hdd0/game"))));
        guest::w32(at + 4, size_kb);
        guest::w32(at + 8, 0);
    }
}

fn put_path(at: u32, path: &str) {
    if at != 0 {
        guest::zero(at, PATH_SIZE as u32);
        guest::write(at, &path.as_bytes()[..path.len().min(PATH_SIZE - 1)]);
    }
}

/// What the title started from: its disc, or its folder on the hard disk. The attributes are
/// 0: no patch, no debug mode, not started by another program. Only a title on the hard disk
/// has a folder to name; one on a disc may pass a string it can't have written over.
pub fn cellGameBootCheck(kind: u32, attributes: u32, size: u32, directory: u32) -> i32 {
    if kind == 0 || attributes == 0 || size == 0 {
        return GAME_ERROR_PARAM;
    }
    let t = title();
    let id = plain(&t.id).unwrap_or_default();
    let (what, path) = if t.on_hdd {
        (TYPE_HDD, format!("/dev_hdd0/game/{id}"))
    } else {
        (TYPE_DISC, DISC.to_owned())
    };
    guest::w32(kind, what);
    guest::w32(attributes, 0);
    put_size(size, SIZE_NOT_CALCULATED);
    if directory != 0 && t.on_hdd {
        guest::zero(directory, DIRECTORY_SIZE as u32);
        guest::write(directory, id.as_bytes());
    }
    println!("[cellGame] BootCheck: type {what}, {path}");
    *lock(&CHECKED) = Some(path);
    CELL_OK
}

/// Whether content is there: `CELL_OK`, or [`RET_NONE`].
pub fn cellGameDataCheck(kind: u32, directory: u32, size: u32) -> i32 {
    let path = match kind {
        TYPE_DISC => DISC.to_owned(),
        TYPE_HDD | TYPE_DATA => {
            // No name asks for the title's own folder, which only a title on the hard disk has.
            let name = match directory {
                0 if kind == TYPE_HDD => title().id,
                0 => return GAME_ERROR_PARAM,
                at => guest::cstr(at, DIRECTORY_SIZE as u32),
            };
            let Some(name) = plain(&name) else {
                return GAME_ERROR_PARAM;
            };
            format!("/dev_hdd0/game/{name}")
        }
        _ => return GAME_ERROR_PARAM,
    };
    // The title is running, so its disc is in.
    let there = kind == TYPE_DISC || host::folder(&path).is_dir();
    put_size(size, if there { SIZE_NOT_CALCULATED } else { 0 });
    println!(
        "[cellGame] DataCheck: {path} is {}",
        if there { "there" } else { "not there yet" }
    );
    *lock(&CHECKED) = Some(path);
    if there { CELL_OK } else { RET_NONE }
}

/// Creates the folder that the last check found missing. The console fills a temporary folder
/// that `ContentPermit` moves into place; here the paths are already the final ones. The
/// title's parameters for its PARAM.SFO (`init`) are only logged.
pub fn cellGameCreateGameData(init: u32, content: u32, usrdir: u32) -> i32 {
    if init == 0 {
        return GAME_ERROR_PARAM;
    }
    let Some(path) = lock(&CHECKED)
        .clone()
        .filter(|p| p.starts_with("/dev_hdd0/"))
    else {
        println!("[cellGame] CreateGameData without a check of a data folder");
        return ERROR_NOTFOUND;
    };
    if host::folder(&path).exists() {
        return ERROR_EXIST;
    }
    let data = format!("{path}/USRDIR");
    if let Err(e) = std::fs::create_dir_all(host::folder(&data)) {
        println!("[cellGame] {data} can't be created: {e}");
        return ERROR_ACCESS;
    }
    // CellGameSetInitParams: the title in 128 bytes, its id in 10.
    println!(
        "[cellGame] created {path} for \"{}\" ({})",
        String::from_utf8_lossy(&guest::cstr(init, 128)),
        String::from_utf8_lossy(&guest::cstr(init + 128, 10)),
    );
    put_path(content, &path);
    put_path(usrdir, &data);
    CELL_OK
}

/// The paths of the content last checked, which ends the check.
pub fn cellGameContentPermit(content: u32, usrdir: u32) -> i32 {
    if content == 0 || usrdir == 0 {
        return GAME_ERROR_PARAM;
    }
    let Some(path) = lock(&CHECKED).take() else {
        println!("[cellGame] ContentPermit without a check");
        return ERROR_NOTFOUND;
    };
    println!("[cellGame] ContentPermit: {path}");
    put_path(content, &path);
    put_path(usrdir, &format!("{path}/USRDIR"));
    CELL_OK
}

/// The PARAM.SFO key of a number.
const fn int_key(id: i32) -> Option<&'static str> {
    Some(match id {
        102 => "PARENTAL_LEVEL",
        103 => "RESOLUTION",
        104 => "SOUND_FORMAT",
        _ => return None,
    })
}

/// The PARAM.SFO key of a text. The title's languages are in the order of the system
/// language numbers, from Japanese, `TITLE_00`.
fn text_key(id: i32) -> Option<String> {
    Some(match id {
        0 | 1 => "TITLE".to_owned(),
        2..=21 => format!("TITLE_{:02}", id - 2),
        100 => "TITLE_ID".to_owned(),
        101 => "VERSION".to_owned(),
        105 => "PS3_SYSTEM_VER".to_owned(),
        106 => "APP_VER".to_owned(),
        _ => return None,
    })
}

/// Reads the title's own parameters, also during a check of its data folder, whose PARAM.SFO
/// isn't kept.
pub fn cellGameGetParamInt(id: i32, value: u32) -> i32 {
    if value == 0 {
        return GAME_ERROR_PARAM;
    }
    let Some(key) = int_key(id) else {
        return GAME_ERROR_PARAM;
    };
    let file = lock(&SFO);
    let Some(v) = Psf::parse(&file).and_then(|p| p.int(key)) else {
        println!("[cellGame] no {key} in the PARAM.SFO");
        return ERROR_NOTFOUND;
    };
    guest::w32(value, v);
    CELL_OK
}

/// A language the title has no name in answers its default name.
pub fn cellGameGetParamString(id: i32, buf: u32, size: u32) -> i32 {
    if buf == 0 || size == 0 {
        return GAME_ERROR_PARAM;
    }
    let Some(key) = text_key(id) else {
        return GAME_ERROR_PARAM;
    };
    let file = lock(&SFO);
    let text = Psf::parse(&file).and_then(|p| {
        p.text(&key).or_else(|| {
            p.text("TITLE")
                .filter(|_| key.starts_with("TITLE_") && id < 100)
        })
    });
    let Some(text) = text else {
        println!("[cellGame] no {key} in the PARAM.SFO");
        return ERROR_NOTFOUND;
    };
    let text = &text[..text.len().min(size as usize - 1)];
    guest::write(buf, text);
    guest::w8(buf + text.len() as u32, 0);
    CELL_OK
}

/// A parameter for the new data folder's PARAM.SFO, which isn't written.
pub fn cellGameSetParamString(id: i32, text: u32) -> i32 {
    let Some(key) = text_key(id).filter(|_| text != 0) else {
        return GAME_ERROR_PARAM;
    };
    println!(
        "[cellGame] {key} of the data folder: \"{}\" (not kept)",
        String::from_utf8_lossy(&guest::cstr(text, 128))
    );
    CELL_OK
}

/// What the console says about broken or missing content; from 100 on, the title ends after.
const fn message(kind: i32) -> Option<&'static str> {
    Some(match kind {
        0 | 100 => "The game data is corrupted.",
        1 | 101 => "The game is corrupted.",
        2 | 102 => "There is not enough free space on the hard disk.",
        _ => return None,
    })
}

/// Shows the message and returns at once, as on the console.
pub fn cellGameContentErrorDialog(kind: i32, need_kb: i32, directory: u32) -> i32 {
    let Some(text) = message(kind) else {
        return GAME_ERROR_PARAM;
    };
    let name = if directory == 0 {
        Vec::new()
    } else {
        guest::cstr(directory, DIRECTORY_SIZE as u32)
    };
    println!(
        "[cellGame] ContentErrorDialog({kind}): {text} Folder '{}', {need_kb} KB more needed",
        String::from_utf8_lossy(&name)
    );
    host::show(text);
    CELL_OK
}

#[cfg(not(test))]
pub(super) mod host {
    use std::path::PathBuf;

    /// The host folder of a PS3 path, as cellFs has it.
    pub fn folder(path: &str) -> PathBuf {
        crate::ppu::fs::host_path(path).into()
    }

    /// An error message with an OK button.
    pub fn show(text: &str) {
        crate::libs::system::msg_dialog::test_open(0x20, text);
    }
}

#[cfg(test)]
pub(super) mod host {
    use std::path::PathBuf;

    /// A folder for each test's thread.
    pub fn folder(path: &str) -> PathBuf {
        let id = format!("{:?}", std::thread::current().id());
        let id: String = id.chars().filter(char::is_ascii_digit).collect();
        std::env::temp_dir()
            .join(format!("perihelion-cellgame-{}-{id}", std::process::id()))
            .join(path.trim_start_matches('/'))
    }

    pub const fn show(_: &str) {}
}

#[cfg(test)]
mod tests {
    use super::*;

    const DIR: u32 = 0x100;
    const SIZE: u32 = 0x200;
    const PATH: u32 = 0x300;
    const DATA: u32 = 0x400;
    const INIT: u32 = 0x500;

    /// The check and the title are the process's: one test at a time.
    static ONE: Mutex<()> = Mutex::new(());

    fn text(at: u32) -> String {
        String::from_utf8(guest::cstr(at, PATH_SIZE as u32)).unwrap()
    }

    /// The order a title without a data folder goes through, then the same title started again.
    #[test]
    fn a_data_folder_is_missed_created_and_found() {
        let _one = lock(&ONE);
        guest::reset();
        let _ = std::fs::remove_dir_all(host::folder("/"));
        guest::write(DIR, b"TEST00001\0");
        assert_eq!(cellGameDataCheck(TYPE_DATA, DIR, SIZE), RET_NONE);
        assert_eq!(guest::r32(SIZE + 4), 0);
        assert!(guest::r32(SIZE) > 0);

        guest::write(INIT, b"A test\0");
        assert_eq!(cellGameCreateGameData(INIT, PATH, DATA), CELL_OK);
        assert_eq!(text(DATA), "/dev_hdd0/game/TEST00001/USRDIR");
        assert!(host::folder("/dev_hdd0/game/TEST00001/USRDIR").is_dir());
        assert_eq!(cellGameCreateGameData(INIT, PATH, DATA), ERROR_EXIST);
        guest::zero(PATH, 0x200);
        assert_eq!(cellGameContentPermit(PATH, DATA), CELL_OK);
        assert_eq!(text(PATH), "/dev_hdd0/game/TEST00001");
        assert_eq!(text(DATA), "/dev_hdd0/game/TEST00001/USRDIR");
        // The check is over.
        assert_eq!(cellGameContentPermit(PATH, DATA), ERROR_NOTFOUND);
        assert_eq!(cellGameCreateGameData(INIT, PATH, DATA), ERROR_NOTFOUND);

        assert_eq!(cellGameDataCheck(TYPE_DATA, DIR, SIZE), CELL_OK);
        assert_eq!(guest::r32(SIZE + 4), SIZE_NOT_CALCULATED);
        let _ = std::fs::remove_dir_all(host::folder("/"));
    }

    #[test]
    fn a_disc_title_starts_from_its_disc() {
        let _one = lock(&ONE);
        guest::reset();
        guest::w32(0x10, 9);
        guest::w32(0x14, 9);
        guest::write(DIR, b"kept\0");
        assert_eq!(cellGameBootCheck(0x10, 0x14, SIZE, DIR), CELL_OK);
        assert_eq!((guest::r32(0x10), guest::r32(0x14)), (TYPE_DISC, 0));
        assert_eq!(guest::cstr(DIR, 32), b"kept");
        assert_eq!(cellGameContentPermit(PATH, DATA), CELL_OK);
        assert_eq!(text(PATH), "/dev_bdvd/PS3_GAME");
        assert_eq!(text(DATA), "/dev_bdvd/PS3_GAME/USRDIR");
        assert_eq!(cellGameBootCheck(0, 0x14, SIZE, DIR), GAME_ERROR_PARAM);
        assert_eq!(cellGameDataCheck(TYPE_DISC, 0, SIZE), CELL_OK);
        // A disc isn't something to create.
        assert_eq!(cellGameCreateGameData(INIT, PATH, DATA), ERROR_NOTFOUND);
    }

    #[test]
    fn a_folder_name_cant_leave_the_games_folder() {
        guest::reset();
        for bad in [&b"../../x\0"[..], b"\0", b"a/b\0", b"a\\b\0", b"C:\0"] {
            guest::write(DIR, bad);
            assert_eq!(cellGameDataCheck(TYPE_DATA, DIR, SIZE), GAME_ERROR_PARAM);
        }
        assert_eq!(cellGameDataCheck(TYPE_DATA, 0, SIZE), GAME_ERROR_PARAM);
        assert_eq!(cellGameDataCheck(9, DIR, SIZE), GAME_ERROR_PARAM);
        assert_eq!(guest::read(SIZE, 12), [0; 12]);
    }

    /// A PARAM.SFO of these entries, already in the order of their keys.
    fn psf(entries: &[(&str, &[u8])]) -> Vec<u8> {
        let (mut index, mut keys, mut values) = (Vec::new(), Vec::new(), Vec::new());
        for (key, value) in entries {
            let int = value.len() == 4 && !value.ends_with(b"\0");
            index.extend((keys.len() as u16).to_le_bytes());
            index.extend(if int { 0x0404_u16 } else { 0x0204 }.to_le_bytes());
            for n in [value.len(), value.len(), values.len()] {
                index.extend((n as u32).to_le_bytes());
            }
            keys.extend(key.bytes().chain([0]));
            values.extend_from_slice(value);
        }
        let mut file = b"\0PSF\x01\x01\0\0".to_vec();
        for n in [
            20 + index.len(),
            20 + index.len() + keys.len(),
            entries.len(),
        ] {
            file.extend((n as u32).to_le_bytes());
        }
        [file, index, keys, values].concat()
    }

    #[test]
    fn parameters_come_from_the_titles_own_file() {
        let _one = lock(&ONE);
        guest::reset();
        keep(psf(&[
            ("APP_VER", b"01.05\0"),
            ("PARENTAL_LEVEL", &[5, 0, 0, 1]),
            ("TITLE", b"Default\0"),
            ("TITLE_03", b"Spanish\0"),
        ]));
        let get = |id, size| {
            let r = cellGameGetParamString(id, PATH, size);
            (r, text(PATH))
        };
        assert_eq!(get(106, 6), (CELL_OK, "01.05".into()));
        assert_eq!(get(5, 128), (CELL_OK, "Spanish".into()));
        assert_eq!(get(3, 128), (CELL_OK, "Default".into()), "no English name");
        assert_eq!(get(0, 4), (CELL_OK, "Def".into()), "cut to fit");
        assert_eq!(get(100, 10).0, ERROR_NOTFOUND);
        assert_eq!(get(99, 10).0, GAME_ERROR_PARAM);
        assert_eq!(cellGameGetParamInt(102, SIZE), CELL_OK);
        assert_eq!(guest::r32(SIZE), 0x0100_0005);
        assert_eq!(cellGameGetParamInt(103, SIZE), ERROR_NOTFOUND);
        assert_eq!(cellGameGetParamInt(0, SIZE), GAME_ERROR_PARAM);
        keep(Vec::new());
        assert_eq!(cellGameGetParamInt(102, SIZE), ERROR_NOTFOUND);
    }

    #[test]
    fn error_dialogs_and_parameters_to_write_are_checked() {
        guest::reset();
        assert_eq!(cellGameContentErrorDialog(101, 0, 0), CELL_OK);
        assert_eq!(cellGameContentErrorDialog(3, 0, 0), GAME_ERROR_PARAM);
        assert_eq!(cellGameSetParamString(1, 0), GAME_ERROR_PARAM);
        guest::write(PATH, b"Name\0");
        assert_eq!(cellGameSetParamString(1, PATH), CELL_OK);
    }
}

//! cellGameExec (`cellGameExec.c`) and cellScreenshot (`cellScreenshot.c`): the exit
//! parameter a title leaves for the next boot, the boot type, and the screenshot settings.
//!
//! The title is always a disc boot. Exiting to the shelf ends the process. Screenshots are
//! never taken, so their settings are accepted and logged but not kept (the C kept them in
//! tables nothing read).

#![allow(non_snake_case, reason = "the firmware's names")]

use crate::hle::{CELL_EINVAL, CELL_ENOENT, CELL_OK, guest};
use std::sync::{Mutex, PoisonError};

/// `CellGameExecBootParam`: `u32 type; char titleId[16]; char dirName[32];`, kept as the
/// guest's bytes.
const BOOT_PARAM_SIZE: u32 = 4 + 16 + 32;
const GAMETYPE_DISC: u32 = 1;

static EXIT_PARAM: Mutex<Option<Vec<u8>>> = Mutex::new(None);

/// The type and title id of a boot parameter's bytes.
fn describe(p: &[u8]) -> (u32, String) {
    let ty = u32::from_be_bytes([p[0], p[1], p[2], p[3]]);
    let id = &p[4..20];
    let end = id.iter().position(|&b| b == 0).unwrap_or(id.len());
    (ty, String::from_utf8_lossy(&id[..end]).into_owned())
}

pub fn cellGameSetExitParam(param: u32) -> i32 {
    if param == 0 {
        println!("[cellGameExec] SetExitParam(type=0, titleId=(null))");
        return CELL_EINVAL;
    }
    let p = guest::read(param, BOOT_PARAM_SIZE);
    let (ty, id) = describe(&p);
    println!("[cellGameExec] SetExitParam(type={ty}, titleId={id})");
    *EXIT_PARAM.lock().unwrap_or_else(PoisonError::into_inner) = Some(p);
    CELL_OK
}

pub fn cellGameGetExitParam(param: u32) -> i32 {
    println!("[cellGameExec] GetExitParam()");
    if param == 0 {
        return CELL_EINVAL;
    }
    EXIT_PARAM
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .as_deref()
        .map_or(CELL_ENOENT, |p| {
            guest::write(param, p);
            CELL_OK
        })
}

/// Ends the process, as leaving to the XMB ends the title.
pub fn cellGameExitToShelf() {
    println!("[cellGameExec] ExitToShelf() -- terminating process");
    if let Some(p) = &*EXIT_PARAM.lock().unwrap_or_else(PoisonError::into_inner) {
        let (ty, id) = describe(p);
        println!("[cellGameExec]   Next title: {id} (type={ty})");
    }
    std::process::exit(0);
}

/// A disc boot: `*type = DISC`, the directory name (meaningful for HDD boots only) zeroed,
/// `*execData = 0`.
pub fn cellGameGetBootGameInfo(ty: u32, dir_name: u32, exec_data: u32) -> i32 {
    println!("[cellGameExec] GetBootGameInfo() -> DISC");
    if ty != 0 {
        guest::w32(ty, GAMETYPE_DISC);
    }
    if dir_name != 0 {
        guest::zero(dir_name, 32);
    }
    if exec_data != 0 {
        guest::w32(exec_data, 0);
    }
    CELL_OK
}

// ---------------------------------------------------------------------------------------------
// cellScreenshot

const SCREENSHOT_MAX_PATH: u32 = 1024;
static SCREENSHOT_ON: Mutex<bool> = Mutex::new(false);

pub fn cellScreenShotEnable() -> i32 {
    println!("[cellScreenshot] Enable()");
    *SCREENSHOT_ON.lock().unwrap_or_else(PoisonError::into_inner) = true;
    CELL_OK
}

pub fn cellScreenShotDisable() -> i32 {
    println!("[cellScreenshot] Disable()");
    *SCREENSHOT_ON.lock().unwrap_or_else(PoisonError::into_inner) = false;
    CELL_OK
}

pub fn cellScreenShotSetParameter(param: u32) -> i32 {
    println!("[cellScreenshot] SetParameter()");
    if param == 0 { CELL_EINVAL } else { CELL_OK }
}

pub fn cellScreenShotSetOverlayImage(
    src_dir: u32,
    src_file: u32,
    offset_x: i32,
    offset_y: i32,
) -> i32 {
    let text = |ea: u32| {
        if ea == 0 {
            String::from("(null)")
        } else {
            String::from_utf8_lossy(&guest::cstr(ea, SCREENSHOT_MAX_PATH - 1)).into_owned()
        }
    };
    println!(
        "[cellScreenshot] SetOverlayImage(dir={}, file={}, x={offset_x}, y={offset_y})",
        text(src_dir),
        text(src_file)
    );
    if src_dir == 0 || src_file == 0 {
        CELL_EINVAL
    } else {
        CELL_OK
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hle::guest::{r32, read, reset, w32, write};

    #[test]
    fn exit_param_round_trips_and_boot_is_disc() {
        reset();
        assert_eq!(cellGameGetExitParam(0x200), CELL_ENOENT);
        assert_eq!(cellGameSetExitParam(0), CELL_EINVAL);
        w32(0x100, 2);
        write(0x104, b"NPUA80966\0");
        write(0x114, b"GAME\0");
        assert_eq!(cellGameSetExitParam(0x100), CELL_OK);
        assert_eq!(cellGameGetExitParam(0x200), CELL_OK);
        assert_eq!(read(0x200, 52), read(0x100, 52));
        assert_eq!(describe(&read(0x100, 52)), (2, String::from("NPUA80966")));

        write(0x300, &[0xFF; 40]);
        w32(0x400, 9);
        assert_eq!(cellGameGetBootGameInfo(0x3F0, 0x300, 0x400), CELL_OK);
        assert_eq!(r32(0x3F0), GAMETYPE_DISC);
        assert_eq!(read(0x300, 33), [vec![0; 32], vec![0xFF]].concat());
        assert_eq!(r32(0x400), 0);
        assert_eq!(cellGameGetBootGameInfo(0, 0, 0), CELL_OK);
    }

    #[test]
    fn screenshot_settings() {
        reset();
        assert_eq!(cellScreenShotEnable(), CELL_OK);
        assert_eq!(cellScreenShotSetParameter(0), CELL_EINVAL);
        assert_eq!(cellScreenShotSetParameter(0x10), CELL_OK);
        write(0x100, b"/dev_hdd0\0");
        write(0x200, b"a.png\0");
        assert_eq!(cellScreenShotSetOverlayImage(0x100, 0x200, 4, -4), CELL_OK);
        assert_eq!(cellScreenShotSetOverlayImage(0x100, 0, 0, 0), CELL_EINVAL);
        assert_eq!(cellScreenShotDisable(), CELL_OK);
    }
}

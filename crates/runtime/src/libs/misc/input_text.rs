//! Text input: key codes to characters (`cellKey2char.c`), the on-screen keyboard
//! (`cellOskDialog.c`) and the Japanese input method (`cellImeJp.c`).
//!
//! The keyboard map is US-101 for every arrangement. The on-screen keyboard shows nothing: it
//! answers at once with the default response the host set ([`set_default_response`]), else
//! the title's initial text. The
//! input method passes its input through unconverted.
//!
//! Changes from the C: `cellKey2CharKeyCodeToChar` writes the character big-endian to the guest
//! (the C stored it through the raw guest address as a host pointer); the C's
//! `cellOskDialogSetDefaultResponse`, which nothing called, is the Rust `set_default_response`.

#![allow(non_snake_case, reason = "the firmware's names")]

use super::super::rc;
use crate::hle::{CELL_OK, err, guest};
use std::sync::{Mutex, PoisonError};

// ---------------------------------------------------------------------------------------------
// cellKey2char

const K2C_FATAL: i32 = err(0x8012_1601);
const K2C_INVALID_HANDLE: i32 = err(0x8012_1602);
const K2C_INVALID_PARAMETER: i32 = err(0x8012_1603);
const K2C_HANDLES: usize = 4;

#[derive(Clone, Copy)]
struct K2c {
    mode: i32,
}

static K2C: Mutex<[Option<K2c>; K2C_HANDLES]> = Mutex::new([None; K2C_HANDLES]);

fn k2c<R>(handle: u32, f: impl FnOnce(&mut K2c) -> R) -> Result<R, i32> {
    let mut t = K2C.lock().unwrap_or_else(PoisonError::into_inner);
    t.get_mut(handle as usize)
        .and_then(Option::as_mut)
        .map(f)
        .ok_or(K2C_INVALID_HANDLE)
}

/// The character of HID usage `raw` on a US-101 keyboard, if it has one.
fn us101(raw: u16, shift: bool, caps: bool) -> Option<u16> {
    const UNSHIFTED: &[u8; 12] = b"-=[]\\#;'`,./";
    const SHIFTED: &[u8; 12] = b"_+{}|~:\"~<>?";
    const SHIFTED_DIGITS: &[u8; 10] = b"!@#$%^&*()";
    let c = match raw {
        0x04..=0x1D => {
            let c = b'a' + (raw - 0x04) as u8;
            if shift ^ caps { c - 32 } else { c }
        }
        0x1E..=0x27 => {
            let i = usize::from(raw - 0x1E);
            if shift {
                SHIFTED_DIGITS[i]
            } else if i < 9 {
                b'1' + i as u8
            } else {
                b'0'
            }
        }
        0x28 => b'\n',
        0x29 => 0x1B,
        0x2A => 0x08,
        0x2B => b'\t',
        0x2C => b' ',
        0x2D..=0x38 => {
            let i = usize::from(raw - 0x2D);
            if shift { SHIFTED[i] } else { UNSHIFTED[i] }
        }
        _ => return None,
    };
    Some(u16::from(c))
}

pub fn cellKey2CharOpen(arrangement: u32, handle: u32) -> i32 {
    println!("[cellKey2char] Open(arrangement={arrangement})");
    if handle == 0 {
        return K2C_INVALID_PARAMETER;
    }
    let mut t = K2C.lock().unwrap_or_else(PoisonError::into_inner);
    let Some(i) = t.iter().position(Option::is_none) else {
        return K2C_FATAL;
    };
    t[i] = Some(K2c { mode: 0 });
    guest::w32(handle, i as u32);
    CELL_OK
}

pub fn cellKey2CharClose(handle: u32) -> i32 {
    println!("[cellKey2char] Close(handle={handle})");
    let mut t = K2C.lock().unwrap_or_else(PoisonError::into_inner);
    match t.get_mut(handle as usize) {
        Some(s @ Some(_)) => {
            *s = None;
            CELL_OK
        }
        _ => K2C_INVALID_HANDLE,
    }
}

/// One character for a key with one (`*charNum = 1`), none for one without.
pub fn cellKey2CharKeyCodeToChar(
    handle: u32,
    mkey: u32,
    led: u32,
    rawcode: u16,
    char_code: u32,
    char_num: u32,
) -> i32 {
    rc((|| {
        k2c(handle, |_| ())?;
        if char_code == 0 || char_num == 0 {
            return Err(K2C_INVALID_PARAMETER);
        }
        let shift = mkey & 0x22 != 0;
        let caps = led & 0x02 != 0;
        match us101(rawcode, shift, caps) {
            Some(c) => {
                guest::w16(char_code, c);
                guest::w32(char_num, 1);
            }
            None => guest::w32(char_num, 0),
        }
        Ok(())
    })())
}

pub fn cellKey2CharSetMode(handle: u32, mode: i32) -> i32 {
    rc(k2c(handle, |s| s.mode = mode))
}

pub fn cellKey2CharGetMode(handle: u32, mode: u32) -> i32 {
    rc((|| {
        let m = k2c(handle, |s| s.mode)?;
        if mode == 0 {
            return Err(K2C_INVALID_PARAMETER);
        }
        guest::wi32(mode, m);
        Ok(())
    })())
}

// ---------------------------------------------------------------------------------------------
// cellOskDialog

const OSK_NOT_INIT: i32 = err(0x8002_B301);
const OSK_ALREADY: i32 = err(0x8002_B302);
const OSK_INVALID: i32 = err(0x8002_B303);
const OSK_NOT_LOADED: i32 = err(0x8002_B304);
const OSK_ALREADY_LOADED: i32 = err(0x8002_B305);
const OSK_MAX: u32 = 512;
const FIELD_OK: u32 = 0;
const FIELD_NO_TEXT: u32 = 3;

struct Osk {
    on: bool,
    loaded: bool,
    /// What the host answers every dialog with, if anything.
    default: Vec<u8>,
    /// The answer to the open dialog.
    result: Vec<u16>,
}

static OSK: Mutex<Osk> = Mutex::new(Osk {
    on: false,
    loaded: false,
    default: Vec::new(),
    result: Vec::new(),
});

fn osk() -> std::sync::MutexGuard<'static, Osk> {
    OSK.lock().unwrap_or_else(PoisonError::into_inner)
}

/// UTF-16 for the log: ASCII, `?` for the rest.
fn ascii(s: &[u16]) -> String {
    s.iter()
        .take(255)
        .map(|&c| {
            u8::try_from(c)
                .ok()
                .filter(u8::is_ascii)
                .map_or('?', char::from)
        })
        .collect()
}

/// Sets what every dialog answers (at most 512 bytes kept); empty answers with the title's
/// initial text. The host's hook for scripted runs.
pub fn set_default_response(text: &[u8]) {
    let text = String::from_utf8_lossy(text);
    osk().default = text[..text.floor_char_boundary(OSK_MAX as usize)].into();
}

pub fn cellOskDialogInit(_container: u32) -> i32 {
    println!("[cellOskDialog] Init()");
    let mut o = osk();
    if o.on {
        return OSK_ALREADY;
    }
    o.on = true;
    o.loaded = false;
    o.result.clear();
    CELL_OK
}

pub fn cellOskDialogEnd() -> i32 {
    println!("[cellOskDialog] End()");
    let mut o = osk();
    if !o.on {
        return OSK_NOT_INIT;
    }
    o.on = false;
    o.loaded = false;
    CELL_OK
}

/// Opens the dialog and settles its answer. `CellOskDialogInputFieldInfo` is
/// `{ u16* message; u16* init_text; u32 limit_length; }` with 4-byte guest pointers. The answer
/// is never longer than `limit_length` characters, which is what the title has room for.
pub fn cellOskDialogLoadAsync(_container: u32, _param: u32, field_info: u32) -> i32 {
    let mut o = osk();
    if !o.on {
        return OSK_NOT_INIT;
    }
    if o.loaded {
        return OSK_ALREADY_LOADED;
    }
    o.loaded = true;
    let (message, init, limit) = if field_info == 0 {
        (0, 0, OSK_MAX)
    } else {
        let [message, init, limit] = [0, 4, 8].map(|o| guest::r32(field_info + o));
        // 0: none given.
        (
            message,
            init,
            if limit == 0 {
                OSK_MAX
            } else {
                limit.min(OSK_MAX)
            },
        )
    };
    let init_text = if init == 0 {
        Vec::new()
    } else {
        guest::utf16(init, OSK_MAX)
    };
    if message == 0 {
        println!("[cellOskDialog] LoadAsync - (no prompt)");
    } else {
        let m = ascii(&guest::utf16(message, OSK_MAX));
        println!("[cellOskDialog] LoadAsync - Prompt: \"{m}\"");
    }
    if init != 0 {
        println!("[cellOskDialog] Initial text: \"{}\"", ascii(&init_text));
    }
    o.result = if o.default.is_empty() {
        init_text
    } else {
        let d = o.default.clone();
        println!(
            "[cellOskDialog] Returning default response: \"{}\"",
            String::from_utf8_lossy(&d)
        );
        String::from_utf8_lossy(&d).encode_utf16().collect()
    };
    o.result.truncate(limit as usize);
    // Not half a character.
    if o.result
        .last()
        .is_some_and(|c| (0xD800..0xDC00).contains(c))
    {
        o.result.pop();
    }
    CELL_OK
}

/// Writes the answer to `CellOskDialogCallbackReturnParam`
/// (`{ s32 result; u32 numChars; u16* pResultString; }`), the string with its NUL when there is
/// a buffer for it.
fn write_result(o: &Osk, ret: u32, result: u32) {
    let n = o.result.len() as u32;
    guest::w32(ret, result);
    guest::w32(ret + 4, n);
    let s = guest::r32(ret + 8);
    if s != 0 {
        for (i, &c) in (0u32..).zip(o.result.iter().chain([&0])) {
            guest::w16(s + i * 2, c);
        }
    }
}

pub fn cellOskDialogUnloadAsync(result: u32) -> i32 {
    let mut o = osk();
    if !o.on {
        return OSK_NOT_INIT;
    }
    if !o.loaded {
        return OSK_NOT_LOADED;
    }
    println!("[cellOskDialog] UnloadAsync()");
    if result != 0 {
        write_result(&o, result, FIELD_OK);
    }
    o.loaded = false;
    CELL_OK
}

/// 640 x 240.
pub fn cellOskDialogGetSize(width: u32, height: u32) -> i32 {
    if width == 0 || height == 0 {
        return OSK_INVALID;
    }
    guest::w32(width, 640);
    guest::w32(height, 240);
    CELL_OK
}

pub fn cellOskDialogAbort() -> i32 {
    println!("[cellOskDialog] Abort()");
    let mut o = osk();
    if !o.loaded {
        return OSK_NOT_LOADED;
    }
    o.loaded = false;
    CELL_OK
}

pub const fn cellOskDialogSetInitialInputDevice(_device: u32) -> i32 {
    CELL_OK
}

pub fn cellOskDialogSetInitialKeyLayout(layout: u32) -> i32 {
    println!("[cellOskDialog] SetInitialKeyLayout({layout})");
    CELL_OK
}

pub fn cellOskDialogSetLayoutMode(mode: u32) -> i32 {
    println!("[cellOskDialog] SetLayoutMode({mode})");
    CELL_OK
}

/// Which panels the player may switch between: 1 the ten-key one, 2 the full keyboard, 3 both
/// (PSL1GHT's `osk.h`). The host's own keyboard is used, so it changes nothing.
pub const fn cellOskDialogSetKeyLayoutOption(option: u32) -> i32 {
    if option == 0 || option > 3 {
        return OSK_INVALID;
    }
    CELL_OK
}

pub const fn cellOskDialogSetSeparateWindowOption(_option: u32) -> i32 {
    CELL_OK
}

pub fn cellOskDialogGetInputText(result: u32) -> i32 {
    let o = osk();
    if !o.on {
        return OSK_NOT_INIT;
    }
    if result == 0 {
        return OSK_INVALID;
    }
    let r = if o.result.is_empty() {
        FIELD_NO_TEXT
    } else {
        FIELD_OK
    };
    write_result(&o, result, r);
    CELL_OK
}

// ---------------------------------------------------------------------------------------------
// cellImeJp

const IME_INVALID: i32 = err(0x8004_0603);
const IME_NO_MEMORY: i32 = err(0x8004_0604);
const IME_HANDLES: usize = 4;
const IME_MAX_INPUT: usize = 256;

#[derive(Default)]
struct Ime {
    mode: u32,
    input: Vec<u16>,
}

static IME: Mutex<[Option<Ime>; IME_HANDLES]> = Mutex::new([const { None }; IME_HANDLES]);

fn ime<R>(handle: u32, f: impl FnOnce(&mut Ime) -> R) -> Result<R, i32> {
    let mut t = IME.lock().unwrap_or_else(PoisonError::into_inner);
    t.get_mut(handle as usize)
        .and_then(Option::as_mut)
        .map(f)
        .ok_or(IME_INVALID)
}

/// `CellImeJpConfig` starts with the input mode; without one it is hiragana (0).
pub fn cellImeJpOpen(config: u32, handle: u32) -> i32 {
    println!("[cellImeJp] Open()");
    if handle == 0 {
        return IME_INVALID;
    }
    let mut t = IME.lock().unwrap_or_else(PoisonError::into_inner);
    let Some(i) = t.iter().position(Option::is_none) else {
        return IME_NO_MEMORY;
    };
    let mode = if config == 0 { 0 } else { guest::r32(config) };
    t[i] = Some(Ime {
        mode,
        input: Vec::new(),
    });
    guest::w32(handle, i as u32);
    CELL_OK
}

pub fn cellImeJpClose(handle: u32) -> i32 {
    println!("[cellImeJp] Close({handle})");
    let mut t = IME.lock().unwrap_or_else(PoisonError::into_inner);
    match t.get_mut(handle as usize) {
        Some(s @ Some(_)) => {
            *s = None;
            CELL_OK
        }
        _ => IME_INVALID,
    }
}

pub fn cellImeJpReset(handle: u32) -> i32 {
    rc(ime(handle, |s| s.input.clear()))
}

pub fn cellImeJpSetInputMode(handle: u32, mode: u32) -> i32 {
    rc(ime(handle, |s| s.mode = mode))
}

pub fn cellImeJpGetInputMode(handle: u32, mode: u32) -> i32 {
    rc((|| {
        let m = ime(handle, |s| s.mode)?;
        if mode == 0 {
            return Err(IME_INVALID);
        }
        guest::w32(mode, m);
        Ok(())
    })())
}

/// Up to 255 characters.
pub fn cellImeJpAddChar(handle: u32, ch: u16) -> i32 {
    rc(ime(handle, |s| {
        if s.input.len() >= IME_MAX_INPUT - 1 {
            return Err(IME_NO_MEMORY);
        }
        s.input.push(ch);
        Ok(())
    })
    .and_then(|r| r))
}

pub fn cellImeJpBackspace(handle: u32) -> i32 {
    rc(ime(handle, |s| {
        s.input.pop();
    }))
}

/// Nothing to convert.
pub fn cellImeJpConfirm(handle: u32) -> i32 {
    rc(ime(handle, |_| ()))
}

/// Copies the input, up to `*len` units (no NUL), and writes the count back to `*len`.
pub fn cellImeJpGetInputString(handle: u32, out: u32, len: u32) -> i32 {
    rc((|| {
        let input = ime(handle, |s| s.input.clone())?;
        if out == 0 || len == 0 {
            return Err(IME_INVALID);
        }
        let cap = guest::r32(len) as usize;
        let n = input.len().min(cap);
        for (i, &c) in (0u32..).zip(&input[..n]) {
            guest::w16(out + i * 2, c);
        }
        guest::w32(len, n as u32);
        Ok(())
    })())
}

/// The input unconverted.
pub fn cellImeJpGetConvertedString(handle: u32, out: u32, len: u32) -> i32 {
    cellImeJpGetInputString(handle, out, len)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hle::guest::{r16, r32, reset, w32};

    #[test]
    fn key2char_maps_us101() {
        reset();
        assert_eq!(
            cellKey2CharKeyCodeToChar(0, 0, 0, 4, 0x100, 0x104),
            K2C_INVALID_HANDLE
        );
        assert_eq!(cellKey2CharOpen(0, 0x10), CELL_OK);
        let h = r32(0x10);
        let key = |mkey, led, raw| {
            assert_eq!(
                cellKey2CharKeyCodeToChar(h, mkey, led, raw, 0x100, 0x104),
                CELL_OK
            );
            (r32(0x104) == 1).then(|| r16(0x100))
        };
        assert_eq!(key(0, 0, 0x04), Some(u16::from(b'a')));
        assert_eq!(key(0x02, 0, 0x04), Some(u16::from(b'A')));
        assert_eq!(
            key(0x20, 0x02, 0x1D),
            Some(u16::from(b'z')),
            "shift and caps cancel"
        );
        assert_eq!(key(0, 0x02, 0x1D), Some(u16::from(b'Z')));
        assert_eq!(key(0, 0, 0x1E), Some(u16::from(b'1')));
        assert_eq!(key(0, 0, 0x27), Some(u16::from(b'0')));
        assert_eq!(key(0x02, 0, 0x27), Some(u16::from(b')')));
        assert_eq!(key(0, 0, 0x28), Some(u16::from(b'\n')));
        assert_eq!(key(0, 0, 0x2A), Some(8));
        assert_eq!(key(0, 0, 0x31), Some(u16::from(b'\\')));
        assert_eq!(key(0x02, 0, 0x34), Some(u16::from(b'"')));
        assert_eq!(key(0, 0, 0x38), Some(u16::from(b'/')));
        assert_eq!(key(0, 0, 0x39), None);
        assert_eq!(key(0, 0, 0x01), None);
        assert_eq!(
            cellKey2CharKeyCodeToChar(h, 0, 0, 4, 0, 0x104),
            K2C_INVALID_PARAMETER
        );
        assert_eq!(cellKey2CharSetMode(h, 1), CELL_OK);
        assert_eq!(cellKey2CharGetMode(h, 0x20), CELL_OK);
        assert_eq!(r32(0x20), 1);
        assert_eq!(cellKey2CharClose(h), CELL_OK);
        assert_eq!(cellKey2CharClose(h), K2C_INVALID_HANDLE);
        assert_eq!(cellKey2CharClose(9), K2C_INVALID_HANDLE);
    }

    fn put_utf16(ea: u32, s: &str) {
        for (i, c) in (0u32..).zip(s.encode_utf16().chain([0])) {
            guest::w16(ea + i * 2, c);
        }
    }

    #[test]
    fn osk_answers_default_then_initial_text() {
        reset();
        assert_eq!(cellOskDialogLoadAsync(0, 0, 0), OSK_NOT_INIT);
        assert_eq!(cellOskDialogInit(0), CELL_OK);
        assert_eq!(cellOskDialogInit(0), OSK_ALREADY);
        // Field info at 0x100: message 0x200, initial text 0x300.
        w32(0x100, 0x200);
        w32(0x104, 0x300);
        put_utf16(0x200, "Name?");
        put_utf16(0x300, "Ratchet");
        assert_eq!(cellOskDialogLoadAsync(0, 0, 0x100), CELL_OK);
        assert_eq!(cellOskDialogLoadAsync(0, 0, 0x100), OSK_ALREADY_LOADED);
        // Return param at 0x400, string buffer 0x500.
        w32(0x408, 0x500);
        assert_eq!(cellOskDialogUnloadAsync(0x400), CELL_OK);
        assert_eq!((r32(0x400), r32(0x404)), (FIELD_OK, 7));
        assert_eq!(
            guest::utf16(0x500, 64),
            "Ratchet".encode_utf16().collect::<Vec<_>>()
        );
        assert_eq!(cellOskDialogUnloadAsync(0x400), OSK_NOT_LOADED);

        set_default_response(b"Clank");
        assert_eq!(cellOskDialogLoadAsync(0, 0, 0), CELL_OK);
        assert_eq!(cellOskDialogGetInputText(0x400), CELL_OK);
        assert_eq!((r32(0x400), r32(0x404)), (FIELD_OK, 5));
        assert_eq!(
            guest::utf16(0x500, 64),
            "Clank".encode_utf16().collect::<Vec<_>>()
        );
        assert_eq!(cellOskDialogAbort(), CELL_OK);
        assert_eq!(cellOskDialogAbort(), OSK_NOT_LOADED);
        assert_eq!(cellOskDialogGetSize(0x10, 0x14), CELL_OK);
        assert_eq!((r32(0x10), r32(0x14)), (640, 240));
        assert_eq!(cellOskDialogEnd(), CELL_OK);
        assert_eq!(cellOskDialogEnd(), OSK_NOT_INIT);

        // The next session hasn't the last one's answer.
        assert_eq!(cellOskDialogInit(0), CELL_OK);
        assert_eq!(cellOskDialogGetInputText(0x400), CELL_OK);
        assert_eq!((r32(0x400), r32(0x404)), (FIELD_NO_TEXT, 0));
        // No more characters than the title has room for, and none of them in half.
        for (text, limit, want) in [
            ("Sauv\u{e9}", 5, "Sauv\u{e9}"),
            ("Ratchet", 3, "Rat"),
            ("ab\u{1F600}", 3, "ab"),
        ] {
            set_default_response(text.as_bytes());
            w32(0x108, limit);
            put_utf16(0x500, "################");
            assert_eq!(cellOskDialogLoadAsync(0, 0, 0x100), CELL_OK);
            assert_eq!(cellOskDialogUnloadAsync(0x400), CELL_OK);
            let want: Vec<u16> = want.encode_utf16().collect();
            assert_eq!(r32(0x404), want.len() as u32);
            assert_eq!(guest::utf16(0x500, 64), want);
            assert_eq!(guest::r16(0x500 + 2 * limit + 2), u16::from(b'#'));
        }
        // An empty answer is an empty string, not what was there.
        set_default_response(b"");
        w32(0x104, 0);
        assert_eq!(cellOskDialogLoadAsync(0, 0, 0x100), CELL_OK);
        assert_eq!(cellOskDialogUnloadAsync(0x400), CELL_OK);
        assert!(guest::utf16(0x500, 64).is_empty());
        assert_eq!(cellOskDialogEnd(), CELL_OK);
    }

    #[test]
    fn ime_passes_input_through() {
        reset();
        w32(0x10, 1); // katakana
        assert_eq!(cellImeJpOpen(0x10, 0x20), CELL_OK);
        let h = r32(0x20);
        assert_eq!(cellImeJpGetInputMode(h, 0x24), CELL_OK);
        assert_eq!(r32(0x24), 1);
        for c in [0x30A2, 0x30A4, 0x30A6] {
            assert_eq!(cellImeJpAddChar(h, c), CELL_OK);
        }
        assert_eq!(cellImeJpBackspace(h), CELL_OK);
        w32(0x30, 8);
        assert_eq!(cellImeJpGetConvertedString(h, 0x100, 0x30), CELL_OK);
        assert_eq!(r32(0x30), 2);
        assert_eq!((r16(0x100), r16(0x102)), (0x30A2, 0x30A4));
        w32(0x30, 1);
        assert_eq!(cellImeJpGetInputString(h, 0x100, 0x30), CELL_OK);
        assert_eq!(r32(0x30), 1);
        for _ in 0..253 {
            assert_eq!(cellImeJpAddChar(h, 1), CELL_OK);
        }
        assert_eq!(cellImeJpAddChar(h, 1), IME_NO_MEMORY, "255 is the most");
        assert_eq!(cellImeJpReset(h), CELL_OK);
        assert_eq!(cellImeJpClose(h), CELL_OK);
        assert_eq!(cellImeJpConfirm(h), IME_INVALID);
    }
}

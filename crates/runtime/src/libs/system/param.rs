//! cellSysutilGetSystemParamInt: the console's settings, as this host has them.

#![allow(non_snake_case, reason = "the firmware's names")]

use crate::hle::{CELL_OK, err, guest};
use std::sync::OnceLock;

const ERROR_VALUE: i32 = err(0x8002_B002);

/// `CELL_SYSUTIL_LANG_ENGLISH_US`.
const ENGLISH_US: i32 = 1;
/// `CELL_SYSUTIL_LANG_*` by number.
const LANGUAGES: [&str; 20] = [
    "ja", "en", "fr", "es", "de", "it", "nl", "pt", "ru", "ko", "zh-t", "zh-s", "fi", "sv", "da",
    "no", "pl", "pt-br", "en-gb", "tr",
];

/// The number of a language code.
fn number(code: &str) -> Option<i32> {
    let code = match code {
        "en-us" => "en",
        "pt-pt" => "pt",
        c => c,
    };
    let i = LANGUAGES.iter().position(|l| *l == code)?;
    i32::try_from(i).ok()
}

/// The language `PS3_LANG` names: a `CELL_SYSUTIL_LANG_*` number or a code, any case.
fn chosen(v: &str) -> Option<i32> {
    match v.parse::<i32>() {
        Ok(n) => usize::try_from(n)
            .is_ok_and(|n| n < LANGUAGES.len())
            .then_some(n),
        Err(_) => number(&v.to_ascii_lowercase()),
    }
}

/// The console language for a host locale (`pt_BR.UTF-8`, `zh-Hant-TW`); English for one the
/// console never had, none for a locale that names no language (`C`, `POSIX`).
fn of_locale(locale: &str) -> Option<i32> {
    let lower = locale.to_ascii_lowercase();
    let tag = lower.split(['.', '@']).next().unwrap_or("");
    let mut parts = tag.split(['_', '-']);
    let language = parts.next().unwrap_or("");
    if matches!(language, "" | "c" | "posix") {
        return None;
    }
    let has = |names: &[&str]| parts.clone().any(|p| names.contains(&p));
    let code = match language {
        "zh" if has(&["hans"]) => "zh-s",
        "zh" if has(&["hant", "tw", "hk", "mo"]) => "zh-t",
        "zh" => "zh-s",
        "nb" | "nn" => "no",
        "pt" if has(&["br"]) => "pt-br",
        // The regions that got the UK English release.
        "en" if has(&["gb", "au", "nz", "ie", "za", "in"]) => "en-gb",
        l => l,
    };
    Some(number(code).unwrap_or(ENGLISH_US))
}

/// The user's language on this host, as a locale.
fn host_locale() -> Option<String> {
    #[cfg(windows)]
    {
        let mut name = [0u16; 85]; // LOCALE_NAME_MAX_LENGTH
        // SAFETY: a buffer of the length given; the call writes a NUL-terminated name.
        let n = unsafe {
            use windows_sys::Win32::Globalization::{GetUserDefaultUILanguage, LCIDToLocaleName};
            let id = u32::from(GetUserDefaultUILanguage());
            LCIDToLocaleName(id, name.as_mut_ptr(), name.len() as i32, 0)
        };
        usize::try_from(n - 1)
            .ok()
            .and_then(|n| String::from_utf16(&name[..n]).ok())
    }
    #[cfg(not(windows))]
    {
        let set = ["LC_ALL", "LC_MESSAGES", "LANG"]
            .into_iter()
            .filter_map(|k| std::env::var(k).ok())
            .find(|v| of_locale(v).is_some());
        // An app started from the Finder has none of them.
        #[cfg(target_vendor = "apple")]
        let set = set.or_else(apple::preferred);
        set
    }
}

#[cfg(target_vendor = "apple")]
mod apple {
    use std::ffi::{CStr, c_char, c_void};

    const UTF8: u32 = 0x0800_0100;

    #[link(name = "CoreFoundation", kind = "framework")]
    unsafe extern "C" {
        fn CFLocaleCopyPreferredLanguages() -> *const c_void;
        fn CFArrayGetCount(a: *const c_void) -> isize;
        fn CFArrayGetValueAtIndex(a: *const c_void, i: isize) -> *const c_void;
        fn CFStringGetCString(s: *const c_void, out: *mut c_char, n: isize, enc: u32) -> u8;
        fn CFRelease(o: *const c_void);
    }

    /// The first of the user's preferred languages.
    pub fn preferred() -> Option<String> {
        let mut buf = [0u8; 64];
        // SAFETY: the array is ours to release, its strings live as long as it does, and the
        // string is copied out, with its NUL, into a buffer of the length given.
        let copied = unsafe {
            let list = CFLocaleCopyPreferredLanguages();
            if list.is_null() {
                return None;
            }
            let copied = CFArrayGetCount(list) > 0
                && CFStringGetCString(
                    CFArrayGetValueAtIndex(list, 0),
                    buf.as_mut_ptr().cast(),
                    buf.len().cast_signed(),
                    UTF8,
                ) != 0;
            CFRelease(list);
            copied
        };
        copied
            .then(|| CStr::from_bytes_until_nul(&buf).ok()?.to_str().ok())
            .flatten()
            .map(str::to_owned)
    }
}

/// `PS3_LANG`, else the host's language, else English. A title only switches when its data has
/// the language.
pub fn language() -> i32 {
    static LANG: OnceLock<i32> = OnceLock::new();
    *LANG.get_or_init(|| {
        let set = std::env::var("PS3_LANG").ok().filter(|v| !v.is_empty());
        let (lang, from) = if let Some(v) = set {
            let n = chosen(&v);
            if n.is_none() {
                println!("[cellSysutil] PS3_LANG={v} not recognised, using English");
            }
            (n, "PS3_LANG")
        } else {
            (host_locale().as_deref().and_then(of_locale), "host")
        };
        let lang = lang.unwrap_or(ENGLISH_US);
        println!("[cellSysutil] system language {lang} ({from})");
        lang
    })
}

/// The licence area (`CELL_SYSUTIL_LICENSE_AREA_*`), by which a title picks a region's assets:
/// `PS3_LICENSE_AREA`, else North America.
fn license_area() -> i32 {
    std::env::var("PS3_LICENSE_AREA")
        .ok()
        .and_then(|v| v.trim().parse().ok())
        .unwrap_or(1)
}

pub fn cellSysutilGetSystemParamInt(id: i32, value: u32) -> i32 {
    if value == 0 {
        return ERROR_VALUE;
    }
    let v = match id {
        0x0111 => language(),
        0x0122 => license_area(),
        0x0112 // ENTER_BUTTON_ASSIGN: cross
        | 0x0141 // CURRENT_USER_HAS_NP_ACCOUNT
        | 0x0152 // PAD_RUMBLE
        => 1,
        // DATE_FORMAT (YYYYMMDD), TIME_FORMAT (24-hour), TIMEZONE, SUMMERTIME,
        // GAME_PARENTAL_LEVEL, its LEVEL0_RESTRICT, CAMERA_PLFREQ, KEYBOARD_TYPE, PAD_AUTOOFF
        0x0114..=0x0117 | 0x0121 | 0x0123 | 0x0151 | 0x0153 | 0x0156 => 0,
        _ => {
            println!("[cellSysutil] GetSystemParamInt: unknown id 0x{id:04X}");
            0
        }
    };
    guest::wi32(value, v);
    CELL_OK
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn locales_become_console_languages() {
        for (locale, code) in [
            ("en_US.UTF-8", "en"),
            ("en-GB", "en-gb"),
            ("en_AU", "en-gb"),
            ("fr_FR", "fr"),
            ("FR", "fr"),
            ("pt_BR.UTF-8", "pt-br"),
            ("pt-PT", "pt"),
            ("nb_NO", "no"),
            ("zh_TW", "zh-t"),
            ("zh-Hant", "zh-t"),
            ("zh-Hant-HK", "zh-t"),
            ("zh-Hans-HK", "zh-s"),
            ("zh_CN.UTF-8", "zh-s"),
            ("de_DE@euro", "de"),
            ("uk_UA", "en"),
        ] {
            assert_eq!(of_locale(locale), number(code), "{locale}");
        }
        for none in ["", "C", "POSIX", "C.UTF-8"] {
            assert_eq!(of_locale(none), None, "{none}");
        }
    }

    #[test]
    fn a_language_can_be_chosen_by_number_or_code() {
        assert_eq!(chosen("0"), Some(0));
        assert_eq!(chosen("19"), Some(19));
        assert_eq!(chosen("DE"), Some(4));
        assert_eq!(chosen("en-us"), Some(1));
        for bad in ["20", "-1", "xx", "99999999999"] {
            assert_eq!(chosen(bad), None, "{bad}");
        }
    }

    #[test]
    fn parameters_are_written_big_endian() {
        guest::reset();
        for (id, v) in [
            (0x0112, 1),
            (0x0114, 0),
            (0x0122, 1),
            (0x0141, 1),
            (0x0156, 0),
            (0x0999, 0),
        ] {
            guest::w32(0x100, 0xAAAA_AAAA);
            assert_eq!(cellSysutilGetSystemParamInt(id, 0x100), CELL_OK);
            assert_eq!(guest::r32(0x100), v, "{id:#x}");
        }
        assert_eq!(cellSysutilGetSystemParamInt(0x0112, 0), ERROR_VALUE);
    }
}

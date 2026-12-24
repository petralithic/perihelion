//! sceNp: the player's identity, the NP manager's sign-in state, Score's init flag and the
//! NPDRM licence check.
//!
//! The identity is `PS3_NP_ONLINE_ID`, else "PS3Player". There is no PSN behind it, so the
//! manager is always OFFLINE, and tickets, the account region and the network time answer
//! OFFLINE, while the identity getters still answer, as on a signed-in but disconnected console.
//!
//! [`ffi`] holds the C names the C libraries still to be ported call.

#![allow(non_snake_case, reason = "the firmware's names")]

use std::sync::atomic::{AtomicBool, Ordering};

use crate::hle::{CELL_OK, err, guest};

const NOT_INITIALIZED: i32 = err(0x8002_AA01);
const ALREADY_INITIALIZED: i32 = err(0x8002_AA02);
const INVALID_ARGUMENT: i32 = err(0x8002_AA03);
const INVALID_STATE: i32 = err(0x8002_AA0A);
const OFFLINE: i32 = err(0x8002_AA0C);
const AUTH_INVALID_ARGUMENT: i32 = err(0x8002_A015);
const COMMUNITY_ALREADY_INITIALIZED: i32 = err(0x8002_A101);
const COMMUNITY_NOT_INITIALIZED: i32 = err(0x8002_A102);
const LICENSE_NOT_FOUND: i32 = err(0x8002_9521);

const STATUS_OFFLINE: i32 = -1;
const COOKIE_MAX: u32 = 1024;
/// `SCE_NP_TICKET_PARAM_SERIAL_ID` to `..._SUBJECT_DOB`.
const TICKET_PARAMS: std::ops::RangeInclusive<i32> = 0..=11;
const LANG_ENGLISH: u32 = 1;
const AGE: u32 = 25;

static ON: AtomicBool = AtomicBool::new(false);
static SCORE: AtomicBool = AtomicBool::new(false);
/// The manager callback and its argument (guest addresses).
/// The letters, digits, hyphens and underscores of `s`, at most 16; an online id has at least
/// 3 and starts with a letter.
fn valid_id(s: &str) -> Option<Vec<u8>> {
    let id: Vec<u8> = s
        .bytes()
        .filter(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_'))
        .take(16)
        .collect();
    (id.len() >= 3 && id[0].is_ascii_alphabetic()).then_some(id)
}

/// `PS3_NP_ONLINE_ID`, when it is a valid online id.
pub(super) fn chosen_id() -> Option<Vec<u8>> {
    valid_id(&std::env::var("PS3_NP_ONLINE_ID").ok()?)
}

fn online_id() -> Vec<u8> {
    chosen_id().unwrap_or_else(|| b"PS3Player".to_vec())
}

fn on() -> Result<(), i32> {
    if ON.load(Ordering::Acquire) {
        Ok(())
    } else {
        Err(NOT_INITIALIZED)
    }
}

/// `Ok` when initialised and `p` is not null.
fn ready(p: u32) -> Result<(), i32> {
    on()?;
    if p == 0 {
        Err(INVALID_ARGUMENT)
    } else {
        Ok(())
    }
}

fn rc(r: Result<(), i32>) -> i32 {
    crate::libs::rc(r)
}

/// Whether a title could read the file at `path` as it is: it is there, and not in Sony's
/// encrypted container (`NPD`), which needs a licence.
fn is_plain_file(path: &std::path::Path) -> bool {
    use std::io::Read;
    let mut magic = Vec::new();
    std::fs::File::open(path)
        .is_ok_and(|f| f.take(4).read_to_end(&mut magic).is_ok() && magic != *b"NPD\0")
}

#[cfg(not(test))]
mod host {
    pub fn readable(guest: &str) -> bool {
        super::super::trophy::translate(guest).is_some_and(|p| super::is_plain_file(&p))
    }
}

#[cfg(test)]
mod host {
    pub fn readable(guest: &str) -> bool {
        guest == "/dev_bdvd/PS3_GAME/USRDIR/free.edat"
    }
}

/// `s` into a `cap`-byte field, NUL-padded, at most `max` bytes of it.
fn put(ea: u32, s: &[u8], cap: u32, max: usize) {
    guest::zero(ea, cap);
    guest::write(ea, &s[..s.len().min(max)]);
}

/// `SceNpId`: the online id (16 bytes, NUL, 3 padding), then 16 zero bytes.
fn put_np_id(ea: u32) {
    put(ea, &online_id(), 36, 16);
}

pub fn sceNpInit(_pool_size: u32, _pool: u32) -> i32 {
    if ON.swap(true, Ordering::AcqRel) {
        return ALREADY_INITIALIZED;
    }
    eprintln!(
        "[sceNp] Init(username=\"{}\")",
        String::from_utf8_lossy(&online_id())
    );
    CELL_OK
}

pub fn sceNpTerm() -> i32 {
    if ON.swap(false, Ordering::AcqRel) {
        CELL_OK
    } else {
        NOT_INITIALIZED
    }
}

pub fn sceNpGetNpId(_user: i32, np_id: u32) -> i32 {
    rc(ready(np_id).map(|()| put_np_id(np_id)))
}

pub fn sceNpGetOnlineId(_user: i32, out: u32) -> i32 {
    rc(ready(out).map(|()| put(out, &online_id(), 20, 16)))
}

pub fn sceNpGetOnlineName(_user: i32, name: u32) -> i32 {
    rc(ready(name).map(|()| put(name, &online_id(), 48, 47)))
}

/// `SceNpUserInfo`: the NP id, the name, an empty avatar URL.
pub fn sceNpGetUserProfile(_user: i32, info: u32) -> i32 {
    rc(ready(info).map(|()| {
        guest::zero(info, 36 + 48 + 128);
        put_np_id(info);
        put(info + 36, &online_id(), 48, 47);
    }))
}

/// "US" as a big-endian word.
pub fn sceNpGetAccountRegion(_user: i32, region: u32) -> i32 {
    rc(ready(region).map(|()| guest::w32(region, 0x5553)))
}

pub fn sceNpGetAccountAge(_user: i32, age: u32) -> i32 {
    rc(ready(age).map(|()| guest::w32(age, AGE)))
}

pub fn sceNpGetMyLanguages(langs: u32) -> i32 {
    rc(ready(langs).map(|()| {
        guest::w32(langs, LANG_ENGLISH);
        guest::zero(langs + 4, 8);
    }))
}

/// No purchased content: the count, 0, and nothing written.
pub fn sceNpManagerGetEntitlementIdList(_list: u32, _n: u32) -> i32 {
    rc(on())
}

pub fn sceNpManagerGetStatus(status: u32) -> i32 {
    rc(ready(status).map(|()| guest::wi32(status, STATUS_OFFLINE)))
}

/// The status never changes, so there is never anything to call back.
pub fn sceNpManagerRegisterCallback(_callback: u32, _arg: u32) -> i32 {
    rc(on())
}

pub fn sceNpManagerUnregisterCallback() -> i32 {
    CELL_OK
}

pub fn sceNpManagerGetNpId(np_id: u32) -> i32 {
    sceNpGetNpId(0, np_id)
}

pub fn sceNpManagerGetOnlineId(id: u32) -> i32 {
    sceNpGetOnlineId(0, id)
}

pub fn sceNpManagerGetOnlineName(name: u32) -> i32 {
    sceNpGetOnlineName(0, name)
}

pub fn sceNpManagerGetAccountAge(age: u32) -> i32 {
    sceNpGetAccountAge(0, age)
}

/// An unrestricted adult account.
pub fn sceNpManagerGetContentRatingFlag(restricted: u32, age: u32) -> i32 {
    rc(on().map(|()| {
        if restricted != 0 {
            guest::w32(restricted, 0);
        }
        if age != 0 {
            guest::w32(age, AGE);
        }
    }))
}

pub fn sceNpManagerGetChatRestrictionFlag(restricted: u32) -> i32 {
    rc(on().map(|()| {
        if restricted != 0 {
            guest::w32(restricted, 0);
        }
    }))
}

/// The older form, without a ticket version. Titles import both; unregistered, this one answered
/// OK and the GOT_TICKET event a title waits for never came.
pub fn sceNpManagerRequestTicket(
    np_id: u32,
    service_id: u32,
    cookie: u32,
    cookie_size: u32,
    entitlement: u32,
    consumed: u32,
) -> i32 {
    sceNpManagerRequestTicket2(
        np_id,
        0,
        service_id,
        cookie,
        cookie_size,
        entitlement,
        consumed,
    )
}

/// `SceNpAvatarUrl`: 127 characters and a NUL. The account has no avatar, so it is empty.
pub fn sceNpManagerGetAvatarUrl(url: u32) -> i32 {
    rc(ready(url).map(|()| guest::zero(url, 128)))
}

pub fn sceNpManagerRequestTicket2(
    np_id: u32,
    _version: u32,
    service_id: u32,
    _cookie: u32,
    cookie_size: u32,
    _entitlement: u32,
    _consumed: u32,
) -> i32 {
    if let Err(e) = on() {
        return e;
    }
    if np_id == 0 || service_id == 0 || cookie_size > COOKIE_MAX {
        return AUTH_INVALID_ARGUMENT;
    }
    OFFLINE
}

/// No ticket: nothing to copy.
pub fn sceNpManagerGetTicket(_buffer: u32, size: u32) -> i32 {
    rc(ready(size).map(|()| guest::w32(size, 0)))
}

pub fn sceNpManagerGetTicketParam(id: i32, param: u32) -> i32 {
    if let Err(e) = on() {
        return e;
    }
    if param == 0 || !TICKET_PARAMS.contains(&id) {
        return INVALID_ARGUMENT;
    }
    INVALID_STATE
}

pub fn sceNpManagerGetAccountRegion(country: u32, language: u32) -> i32 {
    rc(ready(country)
        .and_then(|()| ready(language))
        .and(Err(OFFLINE)))
}

pub fn sceNpManagerGetNetworkTime(tick: u32) -> i32 {
    rc(ready(tick).and(Err(OFFLINE)))
}

/// Local even while the manager is offline: titles set it up before deciding on PSN.
pub fn sceNpScoreInit() -> i32 {
    if SCORE.load(Ordering::Acquire) {
        return COMMUNITY_ALREADY_INITIALIZED;
    }
    if let Err(e) = on() {
        return e;
    }
    SCORE.store(true, Ordering::Release);
    CELL_OK
}

pub fn sceNpScoreTerm() -> i32 {
    if !SCORE.load(Ordering::Acquire) {
        return COMMUNITY_NOT_INITIALIZED;
    }
    if let Err(e) = on() {
        return e;
    }
    SCORE.store(false, Ordering::Release);
    CELL_OK
}

/// Whether the title may use the content at `path`. There are no licences here, so only a plain
/// file will do: one that is missing or encrypted has none
/// (`SCE_NP_DRM_ERROR_LICENSE_NOT_FOUND`), and the title goes on without it.
pub fn sceNpDrmIsAvailable(_klicensee: u32, path: u32) -> i32 {
    if path == 0 {
        return CELL_OK;
    }
    let p = String::from_utf8_lossy(&guest::cstr(path, 1024)).into_owned();
    if host::readable(&p) {
        return CELL_OK;
    }
    eprintln!("[sceNp] DRM availability check: {p} -> LICENSE_NOT_FOUND");
    LICENSE_NOT_FOUND
}

/// As [`sceNpDrmIsAvailable`]: the differences are licence checks that do not apply here.
pub fn sceNpDrmIsAvailable2(klicensee: u32, path: u32) -> i32 {
    sceNpDrmIsAvailable(klicensee, path)
}

pub mod ffi {
    //! For C not ported yet. Each goes with its caller.
    use std::ffi::{CString, c_char, c_void};
    use std::sync::OnceLock;

    /// The chosen online id, null without one: `lv2_register.c` derives the console id from it.
    #[unsafe(no_mangle)]
    pub extern "C" fn np_psnr_identity() -> *const c_char {
        static ID: OnceLock<Option<CString>> = OnceLock::new();
        ID.get_or_init(|| CString::new(super::chosen_id()?).ok())
            .as_ref()
            .map_or(std::ptr::null(), |s| s.as_ptr())
    }

    /// No host sockets behind `sys_net` (`ppu_sysprx.cpp`, with `PS3_NET_ONLINE`).
    #[unsafe(no_mangle)]
    pub extern "C" fn ps3_net_host_register(_guest_alloc: *const c_void) {}

    /// No sceNpScore rankings (`ppu_sysprx.cpp`).
    #[unsafe(no_mangle)]
    pub extern "C" fn np_score_register_ctx() {}
}

/// sceNpBasic's check, without going through the C symbol.
pub fn initialized() -> bool {
    ON.load(Ordering::Acquire)
}

#[cfg(test)]
mod tests {
    use super::*;

    static SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());

    #[test]
    fn identity_and_lifecycle() {
        let _g = SERIAL
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guest::reset();
        let _ = sceNpTerm();
        // From test_np_entitlements.c: the list needs init, answers 0 and writes nothing.
        assert_eq!(sceNpManagerGetEntitlementIdList(0, 0), NOT_INITIALIZED);
        assert_eq!(sceNpGetNpId(0, 0x100), NOT_INITIALIZED);
        assert_eq!(sceNpInit(0, 0), CELL_OK);
        assert_eq!(sceNpInit(0, 0), ALREADY_INITIALIZED);
        guest::write(0x800, &[0xA5; 32]);
        assert_eq!(sceNpManagerGetEntitlementIdList(0x800, 1), 0);
        assert_eq!(guest::read(0x800, 32), [0xA5; 32]);
        guest::write(0x100, &[0xFF; 40]);
        assert_eq!(sceNpGetNpId(0, 0x100), CELL_OK);
        assert_eq!(guest::cstr(0x100, 36), b"PS3Player");
        assert_eq!(guest::read(0x110, 20), [0; 20]);
        assert_eq!(sceNpGetNpId(0, 0), INVALID_ARGUMENT);
        assert_eq!(sceNpManagerGetStatus(0x200), CELL_OK);
        assert_eq!(guest::r32(0x200).cast_signed(), STATUS_OFFLINE);
        assert_eq!(sceNpManagerGetAccountRegion(0x210, 0x214), OFFLINE);
        assert_eq!(sceNpManagerRequestTicket2(1, 0, 1, 0, 0, 0, 0), OFFLINE);
        assert_eq!(sceNpManagerGetTicketParam(12, 0x220), INVALID_ARGUMENT);
        assert_eq!(sceNpManagerGetTicketParam(0, 0x220), INVALID_STATE);
        assert!(initialized());
        assert_eq!(sceNpTerm(), CELL_OK);
        assert!(!initialized());
        assert_eq!(sceNpManagerGetEntitlementIdList(0, 0), NOT_INITIALIZED);
    }

    #[test]
    fn score_starts_once() {
        let _g = SERIAL
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guest::reset();
        let _ = sceNpTerm();
        assert_eq!(sceNpScoreInit(), NOT_INITIALIZED);
        assert_eq!(sceNpInit(0, 0), CELL_OK);
        assert_eq!(sceNpManagerRegisterCallback(0x5000, 0x77), CELL_OK);
        assert_eq!(sceNpScoreInit(), CELL_OK);
        assert_eq!(sceNpScoreInit(), COMMUNITY_ALREADY_INITIALIZED);
        assert_eq!(sceNpScoreTerm(), CELL_OK);
        assert_eq!(sceNpTerm(), CELL_OK);
    }

    #[test]
    fn online_ids() {
        assert_eq!(valid_id("Player_1-x"), Some(b"Player_1-x".to_vec()));
        assert_eq!(
            valid_id("a long name of mine"),
            Some(b"alongnameofmine".to_vec())
        );
        assert_eq!((valid_id("ab"), valid_id("1player")), (None, None));
    }

    /// Unregistered, both answered OK: no event ever came, and the URL was whatever was in the
    /// buffer.
    #[test]
    fn the_older_ticket_request_and_the_avatar_url() {
        let _g = SERIAL
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guest::reset();
        let _ = sceNpTerm();
        assert_eq!(sceNpInit(0, 0), CELL_OK);
        assert_eq!(sceNpManagerRequestTicket(1, 1, 0, 0, 0, 0), OFFLINE);
        assert_eq!(
            sceNpManagerRequestTicket(1, 0, 0, 0, 0, 0),
            AUTH_INVALID_ARGUMENT
        );
        guest::write(0x100, &[0xFF; 129]);
        assert_eq!(sceNpManagerGetAvatarUrl(0x100), CELL_OK);
        assert_eq!(guest::read(0x100, 129), [&[0; 128][..], &[0xFF]].concat());
        assert_eq!(sceNpTerm(), CELL_OK);
    }

    #[test]
    fn an_encrypted_file_has_no_licence_either() {
        let path = std::env::temp_dir().join(format!("ph-npd-{}", std::process::id()));
        for (data, plain) in [
            (&b"NPD\0\0\0\0\x03rest"[..], false),
            (b"NP", true),
            (b"", true),
        ] {
            std::fs::write(&path, data).unwrap();
            assert_eq!(is_plain_file(&path), plain, "{data:?}");
        }
        std::fs::remove_file(&path).unwrap();
        assert!(!is_plain_file(&path));
    }

    /// The old code answered OK for any path, so a title went on to load DLC it does not have.
    #[test]
    fn a_missing_file_has_no_licence() {
        guest::reset();
        guest::write(0x400, b"/dev_bdvd/PS3_GAME/USRDIR/free.edat\0");
        guest::write(0x500, b"/dev_hdd0/game/NPUB00000/USRDIR/dlc1.edat\0");
        assert_eq!(sceNpDrmIsAvailable2(0, 0x400), CELL_OK);
        assert_eq!(sceNpDrmIsAvailable2(0, 0x500), LICENSE_NOT_FOUND);
        assert_eq!(sceNpDrmIsAvailable(0, 0x500), LICENSE_NOT_FOUND);
        assert_eq!(sceNpDrmIsAvailable(0, 0), CELL_OK);
    }
}

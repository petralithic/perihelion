//! sceNpUtil: the NP environment (production), online-id and NP-id checks, parental controls
//! that restrict nothing, and a bandwidth test that reports a fast connection at once.

#![allow(non_snake_case, reason = "the firmware's names")]

use std::cmp::Ordering;
use std::sync::atomic::{AtomicI32, Ordering as Mem};

use crate::hle::{CELL_OK, err, guest};

const INVALID_ARGUMENT: i32 = err(0x8002_2502);
const INVALID_ONLINE_ID: i32 = err(0x8002_2505);

/// `SceNpId`'s size: the online id, its options and reserved bytes.
const NP_ID_SIZE: u32 = 36;

/// The NP environment a title set; `SCE_NP_ENV_PRODUCTION` (0) until then.
static ENV: AtomicI32 = AtomicI32::new(0);

pub fn sceNpUtilBandwidthTestInitStart(_flags: u32) -> i32 {
    CELL_OK
}

/// Done at once: 100 Mbit/s each way (`SceNpBandwidthTestResult`: upload and download
/// `double`s, then the result).
pub fn sceNpUtilBandwidthTestGetStatus(result: u32) -> i32 {
    if result == 0 {
        return INVALID_ARGUMENT;
    }
    let bps = 100_000_000.0f64.to_bits().to_be_bytes();
    guest::write(result, &bps);
    guest::write(result + 8, &bps);
    guest::w32(result + 16, 0);
    CELL_OK
}

pub fn sceNpUtilBandwidthTestShutdown() -> i32 {
    CELL_OK
}

pub fn sceNpUtilBandwidthTestAbort() -> i32 {
    CELL_OK
}

pub fn sceNpUtilGetNpEnv(env: u32) -> i32 {
    if env == 0 {
        return INVALID_ARGUMENT;
    }
    guest::wi32(env, ENV.load(Mem::Relaxed));
    CELL_OK
}

pub fn sceNpUtilSetNpEnv(env: i32) -> i32 {
    ENV.store(env, Mem::Relaxed);
    CELL_OK
}

/// A PSN online id: 3 to 16 letters, digits, `-` and `_`, starting with a letter.
fn valid_online_id(id: &[u8]) -> bool {
    (3..=16).contains(&id.len())
        && id[0].is_ascii_alphabetic()
        && id
            .iter()
            .all(|&c| c.is_ascii_alphanumeric() || c == b'-' || c == b'_')
}

pub fn sceNpUtilCheckOnlineId(id: u32) -> i32 {
    if id == 0 {
        return INVALID_ARGUMENT;
    }
    if valid_online_id(&guest::cstr(id, 17)) {
        CELL_OK
    } else {
        INVALID_ONLINE_ID
    }
}

/// Adult, chat allowed.
pub fn sceNpUtilGetParentalControlInfo(age: u32, chat_restriction: u32) -> i32 {
    if age != 0 {
        guest::w32(age, 18);
    }
    if chat_restriction != 0 {
        guest::w32(chat_restriction, 0);
    }
    CELL_OK
}

fn np_id_order(a: u32, b: u32) -> Ordering {
    guest::read(a, NP_ID_SIZE).cmp(&guest::read(b, NP_ID_SIZE))
}

/// 0 when the two ids are the same, 1 when not.
pub fn sceNpUtilCmpNpId(a: u32, b: u32) -> i32 {
    if a == 0 || b == 0 {
        return INVALID_ARGUMENT;
    }
    i32::from(np_id_order(a, b).is_ne())
}

/// `order`: negative, 0 or positive as `a` sorts before, with or after `b`.
pub fn sceNpUtilCmpNpIdInOrder(a: u32, b: u32, order: u32) -> i32 {
    if a == 0 || b == 0 || order == 0 {
        return INVALID_ARGUMENT;
    }
    guest::wi32(order, np_id_order(a, b) as i32);
    CELL_OK
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn online_ids() {
        assert!(valid_online_id(b"Ab_c-9"));
        assert!(!valid_online_id(b"ab"));
        assert!(!valid_online_id(b"1abc"));
        assert!(!valid_online_id(b"abc def"));
        assert!(!valid_online_id(b"abcdefghijklmnopq"));
        guest::reset();
        guest::write(0x10, b"Player1\0");
        assert_eq!(sceNpUtilCheckOnlineId(0x10), CELL_OK);
        guest::write(0x10, b"a\0");
        assert_eq!(sceNpUtilCheckOnlineId(0x10), INVALID_ONLINE_ID);
    }

    #[test]
    fn np_ids_compare_in_guest_memory() {
        guest::reset();
        guest::write(0x100, b"alice");
        guest::write(0x200, b"bob");
        guest::write(0x300, b"alice");
        assert_eq!(sceNpUtilCmpNpId(0x100, 0x300), 0);
        assert_eq!(sceNpUtilCmpNpId(0x100, 0x200), 1);
        assert_eq!(sceNpUtilCmpNpIdInOrder(0x100, 0x200, 0x10), CELL_OK);
        assert_eq!(guest::r32(0x10).cast_signed(), -1);
        assert_eq!(sceNpUtilCmpNpIdInOrder(0x200, 0x100, 0x10), CELL_OK);
        assert_eq!(guest::r32(0x10), 1);
    }

    #[test]
    fn bandwidth_and_env() {
        guest::reset();
        assert_eq!(sceNpUtilBandwidthTestGetStatus(0x40), CELL_OK);
        let up = f64::from_bits(u64::from_be_bytes(guest::read(0x40, 8).try_into().unwrap()));
        assert!((up - 1e8).abs() < 1.0);
        assert_eq!(sceNpUtilGetNpEnv(0x10), CELL_OK);
        assert_eq!(guest::r32(0x10), 0);
    }
}

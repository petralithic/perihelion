//! sceNpLookup: player profiles and avatars, answered locally.
//!
//! A player's profile is their online id: that is all psnr knows about anyone, so the lookup
//! needs no server. The name is the NP id's handle, with an empty "about me", English, country
//! "us" and no avatar (an image of size 0). Transactions complete at the call.
//!
//! Simpsons Arcade retries title-context creation every frame until it succeeds and holds its
//! online session until then, so a context must be a real id, never a faked 0.
//!
//! Layouts: `SceNpUserInfo { SceNpId userId (36); SceNpOnlineName name (48); SceNpAvatarUrl
//! icon (128) }`, `SceNpAvatarImage { u8 data[200 KiB]; u32 size; u8 reserved[12] }`.

#![allow(non_snake_case, reason = "the firmware's names")]

use std::sync::{Mutex, PoisonError};

use crate::hle::{CELL_OK, err, guest};

const INVALID_ID: i32 = err(0x8002_A106);
const INVALID_ARGUMENT: i32 = err(0x8002_AA03);
const OUT_OF_MEMORY: i32 = err(0x8002_AA04);
const AVATAR_DATA: u32 = 200 * 1024;
const LANG_ENGLISH: u32 = 1;

/// Title contexts (ids 1..=8) and transactions (ids 1..=32, each holding its title's id).
struct Lookup {
    titles: [bool; 8],
    trans: [i32; 32],
}

static S: Mutex<Lookup> = Mutex::new(Lookup {
    titles: [false; 8],
    trans: [0; 32],
});

fn with<R>(f: impl FnOnce(&mut Lookup) -> R) -> R {
    f(&mut S.lock().unwrap_or_else(PoisonError::into_inner))
}

/// The slot of 1-based `id` in `v` if it is in use.
fn slot<T: Default + PartialEq>(v: &[T], id: i32) -> Option<usize> {
    let i = usize::try_from(id).ok()?.checked_sub(1)?;
    v.get(i).filter(|x| **x != T::default()).map(|_| i)
}

fn trans_ok(id: i32) -> bool {
    with(|s| slot(&s.trans, id).is_some())
}

pub fn sceNpLookupInit() -> i32 {
    CELL_OK
}

pub fn sceNpLookupTerm() -> i32 {
    CELL_OK
}

pub fn sceNpLookupCreateTitleCtx(_comm_id: u32, _self_np_id: u32) -> i32 {
    with(|s| {
        let Some(i) = s.titles.iter().position(|&t| !t) else {
            return OUT_OF_MEMORY;
        };
        s.titles[i] = true;
        i as i32 + 1
    })
}

/// Its transactions go with it (the C left them pointing at a freed title).
pub fn sceNpLookupDestroyTitleCtx(title: i32) -> i32 {
    with(|s| {
        let Some(i) = slot(&s.titles, title) else {
            return INVALID_ID;
        };
        s.titles[i] = false;
        s.trans
            .iter_mut()
            .filter(|t| **t == title)
            .for_each(|t| *t = 0);
        CELL_OK
    })
}

pub fn sceNpLookupCreateTransactionCtx(title: i32) -> i32 {
    with(|s| {
        if slot(&s.titles, title).is_none() {
            return INVALID_ID;
        }
        let Some(i) = s.trans.iter().position(|&t| t == 0) else {
            return OUT_OF_MEMORY;
        };
        s.trans[i] = title;
        i as i32 + 1
    })
}

pub fn sceNpLookupDestroyTransactionCtx(trans: i32) -> i32 {
    with(|s| {
        let Some(i) = slot(&s.trans, trans) else {
            return INVALID_ID;
        };
        s.trans[i] = 0;
        CELL_OK
    })
}

pub fn sceNpLookupAbortTransaction(trans: i32) -> i32 {
    if trans_ok(trans) { CELL_OK } else { INVALID_ID }
}

/// Done, with result 0.
pub fn sceNpLookupPollAsync(trans: i32, result: u32) -> i32 {
    if !trans_ok(trans) {
        return INVALID_ID;
    }
    if result != 0 {
        guest::w32(result, 0);
    }
    0
}

pub fn sceNpLookupWaitAsync(trans: i32, result: u32) -> i32 {
    sceNpLookupPollAsync(trans, result)
}

fn empty_avatar(image: u32) {
    if image != 0 {
        guest::w32(image + AVATAR_DATA, 0);
    }
}

#[allow(clippy::too_many_arguments, reason = "the firmware's signature")]
pub fn sceNpLookupUserProfileAsync(
    trans: i32,
    np_id: u32,
    user_info: u32,
    about_me: u32,
    languages: u32,
    country: u32,
    avatar: u32,
    _prio: i32,
) -> i32 {
    if !trans_ok(trans) {
        return INVALID_ID;
    }
    if np_id == 0 {
        return INVALID_ARGUMENT;
    }
    if user_info != 0 {
        guest::zero(user_info, 36 + 48 + 128);
        guest::write(user_info, &guest::read(np_id, 36));
        guest::write(user_info + 36, &guest::read(np_id, 16));
    }
    if about_me != 0 {
        guest::zero(about_me, 64);
    }
    if languages != 0 {
        guest::w32(languages, LANG_ENGLISH);
        guest::zero(languages + 4, 8);
    }
    if country != 0 {
        guest::write(country, b"us\0\0");
    }
    empty_avatar(avatar);
    CELL_OK
}

pub fn sceNpLookupUserProfile(
    trans: i32,
    np_id: u32,
    user_info: u32,
    about_me: u32,
    languages: u32,
    country: u32,
    avatar: u32,
) -> i32 {
    sceNpLookupUserProfileAsync(
        trans, np_id, user_info, about_me, languages, country, avatar, 0,
    )
}

pub fn sceNpLookupAvatarImageAsync(
    trans: i32,
    _url: u32,
    avatar: u32,
    _prio: i32,
    _option: u32,
) -> i32 {
    if !trans_ok(trans) {
        return INVALID_ID;
    }
    empty_avatar(avatar);
    CELL_OK
}

pub fn sceNpLookupAvatarImage(trans: i32, url: u32, avatar: u32, option: u32) -> i32 {
    sceNpLookupAvatarImageAsync(trans, url, avatar, 0, option)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn contexts_profiles_and_a_destroyed_title() {
        guest::reset();
        let t = sceNpLookupCreateTitleCtx(0, 0);
        assert!(t >= 1);
        let x = sceNpLookupCreateTransactionCtx(t);
        assert!(x >= 1);
        guest::write(0x100, b"player_one\0");
        assert_eq!(
            sceNpLookupUserProfile(x, 0x100, 0x1000, 0, 0x2000, 0x2010, 0x10000),
            CELL_OK
        );
        assert_eq!(guest::cstr(0x1000 + 36, 48), b"player_one");
        assert_eq!(guest::r32(0x2000), LANG_ENGLISH);
        assert_eq!(guest::read(0x2010, 3), b"us\0");
        assert_eq!(sceNpLookupPollAsync(x, 0x3000), 0);
        assert_eq!(
            sceNpLookupUserProfile(x, 0, 0, 0, 0, 0, 0),
            INVALID_ARGUMENT
        );
        assert_eq!(sceNpLookupDestroyTitleCtx(t), CELL_OK);
        assert_eq!(
            sceNpLookupPollAsync(x, 0),
            INVALID_ID,
            "the title's transactions went with it"
        );
        assert_eq!(sceNpLookupDestroyTitleCtx(t), INVALID_ID);
        assert_eq!(sceNpLookupDestroyTitleCtx(0), INVALID_ID);
    }
}

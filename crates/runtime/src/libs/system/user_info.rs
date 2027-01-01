//! cellUserInfo: the one user, id 1, named "User".

#![allow(non_snake_case, reason = "the firmware's names")]

use crate::hle::{CELL_OK, err, guest};

pub mod select;

const ERROR_PARAM: i32 = err(0x8002_B203);
const ERROR_NOUSER: i32 = err(0x8002_B204);

/// The signed-in user's id, as in `/dev_hdd0/home/00000001`.
pub const USER_ID: u32 = 1;
/// `CELL_SYSUTIL_USERID_CURRENT`: whoever is signed in.
const CURRENT: u32 = 0;
/// `CellUserInfoUserStat`: `u32 id; char name[64];`. Titles keep it on their stack, so nothing
/// may be written past it.
const STAT_SIZE: u32 = 4 + 64;

pub fn cellUserInfoGetStat(id: u32, stat: u32) -> i32 {
    if stat == 0 {
        return ERROR_PARAM;
    }
    if id != USER_ID && id != CURRENT {
        return ERROR_NOUSER;
    }
    guest::zero(stat, STAT_SIZE);
    guest::w32(stat, USER_ID);
    guest::write(stat + 4, b"User");
    CELL_OK
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_stat_is_the_user_and_nothing_past_it() {
        guest::reset();
        for i in 0..STAT_SIZE + 8 {
            guest::w8(0x100 + i, 0xAA);
        }
        assert_eq!(cellUserInfoGetStat(CURRENT, 0x100), CELL_OK);
        assert_eq!(guest::r32(0x100), USER_ID);
        assert_eq!(cellUserInfoGetStat(USER_ID, 0x100), CELL_OK);
        let mut want = vec![0, 0, 0, 1];
        want.extend(b"User");
        want.resize(STAT_SIZE as usize, 0);
        want.extend([0xAA; 8]);
        assert_eq!(guest::read(0x100, STAT_SIZE + 8), want);
    }

    #[test]
    fn other_users_and_a_null_stat_are_errors() {
        guest::reset();
        assert_eq!(cellUserInfoGetStat(2, 0x100), ERROR_NOUSER);
        assert_eq!(cellUserInfoGetStat(USER_ID, 0), ERROR_PARAM);
        assert_eq!(guest::read(0x100, 8), [0; 8]);
    }
}

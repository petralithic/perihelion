//! Choosing a user: the list has the one there is, who is picked at once.
//!
//! The arguments and structures are read off the one title so far that imports these: its
//! finish callback reads the user's id and 64-byte name through its second argument.

use crate::ppu::image::structures;

use super::{CELL_OK, CURRENT, ERROR_PARAM, USER_ID, cellUserInfoGetStat, guest};

/// `CellUserInfoUserList`: room for 16 ids.
const USERS_MAX: u32 = 16;
/// The callback's result when nobody was chosen.
const CANCELLED: u64 = 1;
/// The chosen user's stat, for the callback to read: past cellGame's structures, and moved with
/// them by [`structures`].
const CHOSEN: u32 = 0x0252_2000;

/// How many users there are, their ids, and whose session it is. Any of the three may be null.
pub fn cellUserInfoGetList(count: u32, list: u32, current: u32) -> i32 {
    if count != 0 {
        guest::w32(count, 1);
    }
    if list != 0 {
        guest::zero(list, USERS_MAX * 4);
        guest::w32(list, USER_ID);
    }
    if current != 0 {
        guest::w32(current, USER_ID);
    }
    CELL_OK
}

/// `(listSet, callback, container, userdata)`, with `listSet { title, focus, count, users }`.
/// `callback(result, stat, userdata)` comes on the title's next poll. Choosing among users
/// that leave out the only one there is counts as cancelled.
pub fn cellUserInfoSelectUser_SetList(
    set: u32,
    callback: u32,
    _container: u32,
    userdata: u32,
) -> i32 {
    if set == 0 || callback == 0 {
        return ERROR_PARAM;
    }
    let (count, users) = (guest::r32(set + 8).min(USERS_MAX), guest::r32(set + 12));
    let offered =
        users != 0 && (0..count).any(|i| matches!(guest::r32(users + 4 * i), USER_ID | CURRENT));
    let chosen = structures(CHOSEN);
    let result = if offered {
        cellUserInfoGetStat(USER_ID, chosen);
        CELL_OK as u64
    } else {
        guest::zero(chosen, super::STAT_SIZE);
        CANCELLED
    };
    println!(
        "[cellUserInfo] choose one of {count} users: {}",
        if offered { "user 1" } else { "none is here" }
    );
    guest::queue(callback, &[result, u64::from(chosen), u64::from(userdata)]);
    CELL_OK
}

/// Whether the choice is drawn over the game; it is never drawn.
pub const fn cellUserInfoEnableOverlay(_enable: i32) {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_list_is_the_one_user() {
        guest::reset();
        guest::w32(0x140, 7);
        assert_eq!(cellUserInfoGetList(0x200, 0x100, 0x204), CELL_OK);
        assert_eq!((guest::r32(0x200), guest::r32(0x204)), (1, USER_ID));
        assert_eq!((guest::r32(0x100), guest::r32(0x104)), (USER_ID, 0));
        assert_eq!(guest::r32(0x140), 7, "nothing past the list");
        assert_eq!(cellUserInfoGetList(0, 0, 0), CELL_OK);
    }

    #[test]
    fn the_callback_gets_the_users_stat_once() {
        guest::reset();
        guest::grow(CHOSEN as usize + 0x100);
        guest::w32(0x108, 1);
        guest::w32(0x10C, 0x180);
        guest::w32(0x180, USER_ID);
        assert_eq!(
            cellUserInfoSelectUser_SetList(0x100, 0x40, u32::MAX, 5),
            CELL_OK
        );
        assert!(
            guest::CALLS.with_borrow(Vec::is_empty),
            "not inside the call"
        );
        let queued = guest::QUEUED.with_borrow(Clone::clone);
        assert_eq!(queued, [(0x40, [0, u64::from(CHOSEN), 5, 0, 0, 0, 0, 0])]);
        assert_eq!(guest::r32(CHOSEN), USER_ID);
        assert_eq!(guest::cstr(CHOSEN + 4, 64), b"User");

        // Only a user who isn't here.
        guest::w32(0x180, 2);
        assert_eq!(
            cellUserInfoSelectUser_SetList(0x100, 0x40, u32::MAX, 5),
            CELL_OK
        );
        assert_eq!(guest::QUEUED.with_borrow(|q| q[1].1[0]), CANCELLED);
        assert_eq!(cellUserInfoSelectUser_SetList(0, 0x40, 0, 0), ERROR_PARAM);
        guest::reset();
    }
}

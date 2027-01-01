//! The save lists for a chosen user: [`super`]'s calls with the user's id after the version.
//! There is one user, whose saves they are; another's are refused.

use super::{Ctx, ERROR_PARAM, automatic, from_list, guest, rc, take_console_time};
use crate::libs::system::user_info::USER_ID;

/// The first eight arguments, then the ones on the stack, 112 bytes above its pointer.
fn arguments<const N: usize>(ctx: &Ctx) -> [u32; N] {
    let stack = (ctx.gpr[1] as u32).wrapping_add(112);
    std::array::from_fn(|i| {
        ctx.gpr[3..11].get(i).map_or_else(
            || guest::r64(stack.wrapping_add(8 * (i as u32 - 8))) as u32,
            |&v| v as u32,
        )
    })
}

/// `r` for the user there is, or whoever is signed in (0).
fn for_user(user: u32, r: impl FnOnce() -> Result<(), i32>) -> i32 {
    if user != 0 && user != USER_ID {
        println!("[cellSaveData] there is no user {user}");
        return ERROR_PARAM;
    }
    rc(r())
}

fn auto(ctx: &mut Ctx, saving: bool) {
    let [version, user, rest @ ..] = arguments::<10>(ctx);
    let [a, b, c, d, e, f, g, h] = rest;
    let r = for_user(user, || {
        automatic(saving, [version, a, b, c, d, e, f, g, h])
    });
    ctx.gpr[3] = i64::from(r).cast_unsigned();
}

fn list(ctx: &mut Ctx, saving: bool) {
    let [version, user, a, b, c, d, e, f, g] = arguments::<9>(ctx);
    let r = for_user(user, || {
        let r = from_list(saving, [version, a, b, c, d, e, f, g]);
        if saving && r != Err(super::CLOSED) {
            take_console_time();
        }
        r
    });
    ctx.gpr[3] = i64::from(r).cast_unsigned();
}

pub(super) fn list_save(ctx: &mut Ctx) {
    list(ctx, true);
}

pub(super) fn list_load(ctx: &mut Ctx) {
    list(ctx, false);
}

pub(super) fn list_auto_save(ctx: &mut Ctx) {
    auto(ctx, true);
}

pub(super) fn list_auto_load(ctx: &mut Ctx) {
    auto(ctx, false);
}

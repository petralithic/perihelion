//! The PSN services a recompiled title can only find offline: social networks (sceNpSns),
//! clans (sceNpClans) and the PlayStation Store (sceNpCommerce2). Each starts and stops, and
//! every request answers "not connected" or "server error", which titles handle as a console
//! that cannot reach PSN.

#![allow(non_snake_case, reason = "the firmware's names")]

use std::sync::{Mutex, PoisonError};

use crate::hle::{CELL_OK, err, guest};
use crate::libs::Lifecycle;

const SNS_NOT_INITIALIZED: i32 = err(0x8002_4501);
const SNS_ALREADY_INITIALIZED: i32 = err(0x8002_4502);
const SNS_NOT_CONNECTED: i32 = err(0x8002_4504);

const CLANS_NOT_INITIALIZED: i32 = err(0x8002_2301);
const CLANS_ALREADY_INITIALIZED: i32 = err(0x8002_2302);
const CLANS_NOT_CONNECTED: i32 = err(0x8002_2304);

/// `SCE_NP_COMMERCE2_ERROR_*`. The store calls a title makes before a session answers "not
/// connected"; the session and its requests answer "server error".
const COMMERCE_NOT_CONNECTED: i32 = err(0x8002_4304);
const COMMERCE_INVALID_ARGUMENT: i32 = err(0x8002_4402);
const COMMERCE_SERVER_ERROR: i32 = err(0x8002_4410);

static SNS: Lifecycle = Lifecycle::new();
static CLANS: Lifecycle = Lifecycle::new();
static COMMERCE: Lifecycle = Lifecycle::new();
const STORE_CONTEXTS: usize = 4;
static STORE_CTX: Mutex<[bool; STORE_CONTEXTS]> = Mutex::new([false; STORE_CONTEXTS]);

fn store_ctx() -> std::sync::MutexGuard<'static, [bool; STORE_CONTEXTS]> {
    STORE_CTX.lock().unwrap_or_else(PoisonError::into_inner)
}

// ---- sceNpSns ----

pub fn sceNpSnsInit(_pool: u32) -> i32 {
    SNS.init(SNS_ALREADY_INITIALIZED)
}

pub fn sceNpSnsTerm() -> i32 {
    SNS.end();
    CELL_OK
}

pub fn sceNpSnsFbCheckThisUserAccount(_account: u32) -> i32 {
    SNS_NOT_CONNECTED
}

pub fn sceNpSnsFbGetLongAccessToken(_token: u32, _size: u32) -> i32 {
    SNS_NOT_CONNECTED
}

pub fn sceNpSnsFbPostFeedMessage(_message: u32) -> i32 {
    SNS_NOT_CONNECTED
}

pub fn sceNpSnsCheckCallback() -> i32 {
    if SNS.on() {
        CELL_OK
    } else {
        SNS_NOT_INITIALIZED
    }
}

// ---- sceNpClans ----

pub fn sceNpClansInit(_comm_id: u32, _pass_phrase: u32, _pool: u32) -> i32 {
    CLANS.init(CLANS_ALREADY_INITIALIZED)
}

pub fn sceNpClansTerm() -> i32 {
    CLANS.end();
    CELL_OK
}

pub fn sceNpClansCreateClan(_name: u32, _tag: u32, _req: u32) -> i32 {
    CLANS_NOT_CONNECTED
}

pub fn sceNpClansLeaveClan(_clan: u32, _req: u32) -> i32 {
    CLANS_NOT_CONNECTED
}

pub fn sceNpClansJoinClan(_clan: u32, _req: u32) -> i32 {
    CLANS_NOT_CONNECTED
}

pub fn sceNpClansGetClanInfo(_clan: u32, _info: u32, _req: u32) -> i32 {
    CLANS_NOT_CONNECTED
}

pub fn sceNpClansSearchByName(_name: u32, _req: u32) -> i32 {
    CLANS_NOT_CONNECTED
}

pub fn sceNpClansGetMemberList(_clan: u32, _req: u32) -> i32 {
    CLANS_NOT_CONNECTED
}

pub fn sceNpClansAbortRequest(_req: u32) -> i32 {
    CELL_OK
}

pub fn sceNpClansCheckCallback() -> i32 {
    if CLANS.on() {
        CELL_OK
    } else {
        CLANS_NOT_INITIALIZED
    }
}

// ---- sceNpCommerce2 ----

pub fn sceNpCommerce2Init() -> i32 {
    COMMERCE.init(CELL_OK);
    *store_ctx() = [false; STORE_CONTEXTS];
    CELL_OK
}

pub fn sceNpCommerce2Term() -> i32 {
    COMMERCE.end();
    CELL_OK
}

/// `(version, npId, handler, arg, ctx_id)`: the id goes to the fifth argument.
pub fn sceNpCommerce2CreateCtx(
    _version: u32,
    _np_id: u32,
    _handler: u32,
    _arg: u32,
    ctx: u32,
) -> i32 {
    if ctx == 0 {
        return COMMERCE_INVALID_ARGUMENT;
    }
    let mut c = store_ctx();
    let Some(i) = c.iter().position(|&u| !u) else {
        return COMMERCE_SERVER_ERROR;
    };
    c[i] = true;
    guest::w32(ctx, i as u32);
    CELL_OK
}

pub fn sceNpCommerce2DestroyCtx(ctx: u32) -> i32 {
    if let Some(u) = store_ctx().get_mut(ctx as usize) {
        *u = false;
    }
    CELL_OK
}

pub fn sceNpCommerce2CreateSessionStart(_ctx: u32) -> i32 {
    COMMERCE_SERVER_ERROR
}

pub fn sceNpCommerce2CreateSessionFinish(_ctx: u32) -> i32 {
    CELL_OK
}

/// An empty session (64 bytes cleared).
pub fn sceNpCommerce2GetSessionInfo(_ctx: u32, info: u32) -> i32 {
    if info != 0 {
        guest::zero(info, 64);
    }
    CELL_OK
}

pub fn sceNpCommerce2GetCategoryContentsStart(
    _ctx: u32,
    _category: u32,
    _start: u32,
    _max: u32,
) -> i32 {
    COMMERCE_SERVER_ERROR
}

pub fn sceNpCommerce2GetCategoryContentsFinish(_ctx: u32) -> i32 {
    CELL_OK
}

pub fn sceNpCommerce2GetCategoryContentsGetResult(_ctx: u32, result: u32) -> i32 {
    if result != 0 {
        guest::zero(result, 64);
    }
    COMMERCE_SERVER_ERROR
}

pub fn sceNpCommerce2GetProductInfoStart(_ctx: u32, _product: u32) -> i32 {
    COMMERCE_SERVER_ERROR
}

pub fn sceNpCommerce2GetProductInfoFinish(_ctx: u32) -> i32 {
    CELL_OK
}

pub fn sceNpCommerce2GetProductInfoGetResult(_ctx: u32, result: u32) -> i32 {
    if result != 0 {
        guest::zero(result, 64);
    }
    COMMERCE_SERVER_ERROR
}

pub fn sceNpCommerce2AbortReq(_ctx: u32) -> i32 {
    CELL_OK
}

pub fn sceNpCommerce2DestroyReq(_ctx: u32) -> i32 {
    CELL_OK
}

pub fn sceNpCommerce2DoCheckoutFinishAsync(_ctx: u32) -> i32 {
    COMMERCE_SERVER_ERROR
}

pub fn sceNpCommerce2GetCategoryInfo(_ctx: u32, _info: u32) -> i32 {
    COMMERCE_NOT_CONNECTED
}

pub fn sceNpCommerce2GetProductInfo(_ctx: u32, _index: u32, _info: u32) -> i32 {
    COMMERCE_NOT_CONNECTED
}

pub fn sceNpCommerce2InitStoreRequest(_ctx: u32) -> i32 {
    CELL_OK
}

pub fn sceNpCommerce2DoCheckoutStartAsync(_ctx: u32, _product: u32) -> i32 {
    COMMERCE_NOT_CONNECTED
}

/// The request's result: not connected.
pub fn sceNpCommerce2GetResult(_ctx: u32, result: u32) -> i32 {
    if result != 0 {
        guest::wi32(result, COMMERCE_NOT_CONNECTED);
    }
    CELL_OK
}

pub fn sceNpCommerce2DoEntitlementListStartAsync(_ctx: u32) -> i32 {
    COMMERCE_NOT_CONNECTED
}

pub fn sceNpCommerce2DoEntitlementListFinishAsync(_ctx: u32) -> i32 {
    CELL_OK
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sns_and_clans_start_and_never_connect() {
        SNS.end();
        assert_eq!(sceNpSnsCheckCallback(), SNS_NOT_INITIALIZED);
        assert_eq!(sceNpSnsInit(0), CELL_OK);
        assert_eq!(sceNpSnsInit(0), SNS_ALREADY_INITIALIZED);
        assert_eq!(sceNpSnsCheckCallback(), CELL_OK);
        assert_eq!(sceNpSnsFbPostFeedMessage(0), SNS_NOT_CONNECTED);
        assert_eq!(sceNpSnsTerm(), CELL_OK);
        CLANS.end();
        assert_eq!(sceNpClansInit(0, 0, 0), CELL_OK);
        assert_eq!(sceNpClansInit(0, 0, 0), CLANS_ALREADY_INITIALIZED);
        assert_eq!(sceNpClansJoinClan(1, 0), CLANS_NOT_CONNECTED);
        assert_eq!(sceNpClansTerm(), CELL_OK);
        assert_eq!(sceNpClansCheckCallback(), CLANS_NOT_INITIALIZED);
    }

    #[test]
    fn store_contexts_and_failed_requests() {
        guest::reset();
        assert_eq!(sceNpCommerce2Init(), CELL_OK);
        for i in 0..4 {
            assert_eq!(sceNpCommerce2CreateCtx(1, 0, 0x300, 0, 0x10), CELL_OK);
            assert_eq!(guest::r32(0x10), i);
        }
        assert_eq!(
            sceNpCommerce2CreateCtx(1, 0, 0x300, 0, 0x10),
            COMMERCE_SERVER_ERROR
        );
        assert_eq!(
            sceNpCommerce2CreateCtx(1, 0, 0x300, 0, 0),
            COMMERCE_INVALID_ARGUMENT
        );
        assert_eq!(sceNpCommerce2DestroyCtx(2), CELL_OK);
        assert_eq!(sceNpCommerce2CreateCtx(1, 0, 0x300, 0, 0x10), CELL_OK);
        assert_eq!(guest::r32(0x10), 2);
        assert_eq!(sceNpCommerce2CreateSessionStart(0), COMMERCE_SERVER_ERROR);
        guest::write(0x100, &[0xAA; 68]);
        assert_eq!(
            sceNpCommerce2GetProductInfoGetResult(0, 0x100),
            COMMERCE_SERVER_ERROR
        );
        assert_eq!(guest::read(0x100, 68)[..64], [0; 64]);
        assert_eq!(guest::r32(0x140), 0xAAAA_AAAA);
        assert_eq!(sceNpCommerce2GetResult(0, 0x10), CELL_OK);
        assert_eq!(guest::r32(0x10), 0x8002_4304);
        assert_eq!(sceNpCommerce2Term(), CELL_OK);
    }
}

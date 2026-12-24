//! sceNpTus (title user storage): the player's variables and data slots, kept in memory for
//! the run. No server is asked; every request finishes at the call.
//!
//! `SceNpTusVariable { s64 variable; u64 lastChangedDate; char ownerNpId[20]; u8 hasData;
//! u8 reserved[3] }` (40 bytes), `SceNpTusDataInfo { u32 infoSize; u8 data[384] }`.

#![allow(non_snake_case, reason = "the firmware's names")]

use std::sync::{Mutex, MutexGuard, PoisonError};

use crate::hle::{CELL_OK, err, guest};

const NOT_INITIALIZED: i32 = err(0x8002_2E01);
const ALREADY_INITIALIZED: i32 = err(0x8002_2E02);
const INVALID_ARGUMENT: i32 = err(0x8002_2E03);
const OUT_OF_MEMORY: i32 = err(0x8002_2E04);
const DATA_NOT_FOUND: i32 = err(0x8002_2E06);

const SLOTS: usize = 64;
const CTX: usize = 8;
const INFO: usize = 384;

#[derive(Clone, Copy)]
struct Var {
    value: i64,
    /// Bumped by each write.
    changed: u64,
}

#[derive(Clone)]
struct Data {
    bytes: Vec<u8>,
    info_size: u32,
    info: Box<[u8; INFO]>,
}

struct Tus {
    on: bool,
    ctx: [bool; CTX],
    var: [Option<Var>; SLOTS],
    /// Survives a delete so the next write keeps counting.
    changed: [u64; SLOTS],
    data: [Option<Data>; SLOTS],
}

static S: Mutex<Tus> = Mutex::new(Tus {
    on: false,
    ctx: [false; CTX],
    var: [None; SLOTS],
    changed: [0; SLOTS],
    data: [const { None }; SLOTS],
});

fn lock() -> MutexGuard<'static, Tus> {
    S.lock().unwrap_or_else(PoisonError::into_inner)
}

fn slot(id: u32) -> Result<usize, i32> {
    usize::try_from(id)
        .ok()
        .filter(|&i| i < SLOTS)
        .ok_or(INVALID_ARGUMENT)
}

fn on(s: &Tus) -> Result<(), i32> {
    if s.on { Ok(()) } else { Err(NOT_INITIALIZED) }
}

pub fn sceNpTusInit(_prio: i32, _stack: i32, _option: u32) -> i32 {
    let mut s = lock();
    if s.on {
        return ALREADY_INITIALIZED;
    }
    s.on = true;
    s.ctx = [false; CTX];
    s.var = [None; SLOTS];
    s.changed = [0; SLOTS];
    s.data = [const { None }; SLOTS];
    CELL_OK
}

pub fn sceNpTusTerm() -> i32 {
    let mut s = lock();
    if !s.on {
        return NOT_INITIALIZED;
    }
    s.on = false;
    s.data = [const { None }; SLOTS];
    CELL_OK
}

/// Context ids from 0, as the C gave them.
pub fn sceNpTusCreateCtx(ctx: u32) -> i32 {
    let mut s = lock();
    if let Err(e) = on(&s) {
        return e;
    }
    if ctx == 0 {
        return INVALID_ARGUMENT;
    }
    let Some(i) = s.ctx.iter().position(|&u| !u) else {
        return OUT_OF_MEMORY;
    };
    s.ctx[i] = true;
    guest::w32(ctx, i as u32);
    CELL_OK
}

pub fn sceNpTusDestroyCtx(ctx: u32) -> i32 {
    let mut s = lock();
    match s.ctx.get_mut(ctx as usize) {
        Some(u) if *u => {
            *u = false;
            CELL_OK
        }
        _ => INVALID_ARGUMENT,
    }
}

fn set(s: &mut Tus, i: usize, value: i64) {
    s.changed[i] += 1;
    s.var[i] = Some(Var {
        value,
        changed: s.changed[i],
    });
}

pub fn sceNpTusSetVariable(_ctx: u32, slot_id: u32, variable: u64, _option: u32) -> i32 {
    let mut s = lock();
    let r = on(&s).and_then(|()| slot(slot_id));
    crate::libs::rc(r.map(|i| set(&mut s, i, variable.cast_signed())))
}

fn store(ea: u32, v: Var) {
    guest::write(ea, &v.value.to_be_bytes());
    guest::write(ea + 8, &v.changed.to_be_bytes());
    guest::zero(ea + 16, 24);
    guest::write(ea + 16, b"ps3recomp_user");
    guest::w8(ea + 36, 1);
}

pub fn sceNpTusGetVariable(_ctx: u32, _np_id: u32, slot_id: u32, out: u32, _option: u32) -> i32 {
    let s = lock();
    if let Err(e) = on(&s) {
        return e;
    }
    let Ok(i) = slot(slot_id) else {
        return INVALID_ARGUMENT;
    };
    if out == 0 {
        return INVALID_ARGUMENT;
    }
    let Some(v) = s.var[i] else {
        return DATA_NOT_FOUND;
    };
    store(out, v);
    CELL_OK
}

/// Sets the slot (the comparison `op` is not applied: offline nobody else writes it).
pub fn sceNpTusTryAndSetVariable(
    _ctx: u32,
    slot_id: u32,
    _op: i32,
    variable: u64,
    out: u32,
    _option: u32,
) -> i32 {
    set_and_get(slot_id, |_| variable.cast_signed(), out)
}

/// Adds to the slot (0 when unset).
pub fn sceNpTusAddAndGetVariable(_ctx: u32, slot_id: u32, add: u64, out: u32, _option: u32) -> i32 {
    set_and_get(slot_id, |old| old.wrapping_add(add.cast_signed()), out)
}

fn set_and_get(slot_id: u32, f: impl FnOnce(i64) -> i64, out: u32) -> i32 {
    let mut s = lock();
    let i = match on(&s).and_then(|()| slot(slot_id)) {
        Ok(i) => i,
        Err(e) => return e,
    };
    let v = f(s.var[i].map_or(0, |v| v.value));
    set(&mut s, i, v);
    if out != 0
        && let Some(v) = s.var[i]
    {
        store(out, v);
    }
    CELL_OK
}

/// The slot ids are a guest array of `n` words (the C read them through a host pointer).
fn each_slot(ids: u32, n: u32, mut f: impl FnMut(usize)) -> i32 {
    if ids == 0 {
        return INVALID_ARGUMENT;
    }
    for k in 0..n.min(SLOTS as u32 * 4) {
        if let Ok(i) = slot(guest::r32(ids + 4 * k)) {
            f(i);
        }
    }
    CELL_OK
}

pub fn sceNpTusDeleteMultiSlotVariable(_ctx: u32, ids: u32, n: u32, _option: u32) -> i32 {
    let mut s = lock();
    each_slot(ids, n, |i| s.var[i] = None)
}

pub fn sceNpTusSetData(
    _ctx: u32,
    slot_id: u32,
    data: u32,
    size: u32,
    info: u32,
    _option: u32,
) -> i32 {
    let mut s = lock();
    if let Err(e) = on(&s) {
        return e;
    }
    let Ok(i) = slot(slot_id) else {
        return INVALID_ARGUMENT;
    };
    if data == 0 {
        return INVALID_ARGUMENT;
    }
    let mut d = Data {
        bytes: guest::read(data, size),
        info_size: 0,
        info: Box::new([0; INFO]),
    };
    if info != 0 {
        d.info_size = guest::r32(info);
        d.info.copy_from_slice(&guest::read(info + 4, INFO as u32));
    }
    s.data[i] = Some(d);
    CELL_OK
}

/// Up to `size` bytes into `data`, the whole size into `out_size`.
#[allow(clippy::too_many_arguments, reason = "the firmware's signature")]
pub fn sceNpTusGetData(
    _ctx: u32,
    _np_id: u32,
    slot_id: u32,
    data: u32,
    size: u32,
    out_size: u32,
    out_info: u32,
    _option: u32,
) -> i32 {
    let s = lock();
    if let Err(e) = on(&s) {
        return e;
    }
    let Ok(i) = slot(slot_id) else {
        return INVALID_ARGUMENT;
    };
    let Some(d) = &s.data[i] else {
        return DATA_NOT_FOUND;
    };
    let n = d.bytes.len().min(size as usize);
    if data != 0 && n > 0 {
        guest::write(data, &d.bytes[..n]);
    }
    if out_size != 0 {
        guest::w32(out_size, d.bytes.len() as u32);
    }
    if out_info != 0 {
        guest::w32(out_info, d.info_size);
        guest::write(out_info + 4, &d.info[..]);
    }
    CELL_OK
}

pub fn sceNpTusDeleteMultiSlotData(_ctx: u32, ids: u32, n: u32, _option: u32) -> i32 {
    let mut s = lock();
    each_slot(ids, n, |i| s.data[i] = None)
}

/// Done, result 0.
pub fn sceNpTusPollAsync(_req: u32, result: u32) -> i32 {
    if result != 0 {
        guest::w32(result, 0);
    }
    CELL_OK
}

pub fn sceNpTusWaitAsync(req: u32, result: u32) -> i32 {
    sceNpTusPollAsync(req, result)
}

pub fn sceNpTusAbortRequest(_req: u32) -> i32 {
    CELL_OK
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn variables_data_and_guest_slot_lists() {
        guest::reset();
        let _ = sceNpTusTerm();
        assert_eq!(sceNpTusSetVariable(0, 1, 5, 0), NOT_INITIALIZED);
        assert_eq!(sceNpTusInit(0, 0, 0), CELL_OK);
        assert_eq!(sceNpTusCreateCtx(0x10), CELL_OK);
        assert_eq!(guest::r32(0x10), 0);
        assert_eq!(
            sceNpTusSetVariable(0, 3, (-7i64).cast_unsigned(), 0),
            CELL_OK
        );
        assert_eq!(sceNpTusAddAndGetVariable(0, 3, 10, 0x100, 0), CELL_OK);
        assert_eq!(guest::read(0x100, 8), 3i64.to_be_bytes());
        assert_eq!(guest::read(0x108, 8), 2u64.to_be_bytes());
        assert_eq!(guest::cstr(0x110, 20), b"ps3recomp_user");
        assert_eq!(guest::read(0x124, 1), [1]);
        assert_eq!(sceNpTusGetVariable(0, 0, 64, 0x100, 0), INVALID_ARGUMENT);
        guest::write(0x200, b"hello");
        assert_eq!(sceNpTusSetData(0, 2, 0x200, 5, 0, 0), CELL_OK);
        assert_eq!(sceNpTusGetData(0, 0, 2, 0x300, 3, 0x310, 0, 0), CELL_OK);
        assert_eq!(guest::read(0x300, 3), b"hel");
        assert_eq!(guest::r32(0x310), 5);
        // The slot lists are guest memory.
        guest::w32(0x400, 3);
        guest::w32(0x404, 2);
        assert_eq!(sceNpTusDeleteMultiSlotVariable(0, 0x400, 1, 0), CELL_OK);
        assert_eq!(sceNpTusDeleteMultiSlotData(0, 0x404, 1, 0), CELL_OK);
        assert_eq!(sceNpTusGetVariable(0, 0, 3, 0x100, 0), DATA_NOT_FOUND);
        assert_eq!(sceNpTusGetData(0, 0, 2, 0, 0, 0, 0, 0), DATA_NOT_FOUND);
        assert_eq!(sceNpTusDestroyCtx(0), CELL_OK);
        assert_eq!(sceNpTusDestroyCtx(0), INVALID_ARGUMENT);
        assert_eq!(sceNpTusTerm(), CELL_OK);
    }
}

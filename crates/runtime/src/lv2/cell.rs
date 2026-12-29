//! What the lv2 syscall handlers share: the cell error codes, the result encoding and the
//! dispatch table (`runtime/syscalls/lv2_syscall_table.h`).

use std::io::IsTerminal;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::Duration;

use crate::clock::Deadline;
use crate::hle::err;
use crate::ppu::context::PpuContext;

pub const OK: i32 = 0;
pub const EAGAIN: i32 = err(0x8001_0001);
pub const EINVAL: i32 = err(0x8001_0002);
pub const ENOMEM: i32 = err(0x8001_0004);
pub const ESRCH: i32 = err(0x8001_0005);
pub const EDEADLK: i32 = err(0x8001_0008);
pub const ESTAT: i32 = err(0x8001_000F);
pub const EPERM: i32 = err(0x8001_0009);
pub const EBUSY: i32 = err(0x8001_000A);
pub const ETIMEDOUT: i32 = err(0x8001_000B);
pub const EFAULT: i32 = err(0x8001_000D);
pub const ECANCELED: i32 = err(0x8001_0013);
pub const EISCONN: i32 = err(0x8001_0015);
pub const ENOTCONN: i32 = err(0x8001_0016);

/// A syscall's result as the handler returns it: the `s32`, sign-extended.
#[must_use]
pub const fn ret(code: i32) -> i64 {
    code as i64
}

/// `lv2_syscall_fn`.
pub type Syscall = unsafe extern "C" fn(*mut PpuContext) -> i64;

/// `lv2_syscall_table`: a handler per syscall number, null where there is none.
#[repr(C)]
pub struct Table {
    handlers: [Option<Syscall>; 1024],
}

impl Default for Table {
    fn default() -> Self {
        Self::new()
    }
}

impl Table {
    /// No calls.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            handlers: [None; 1024],
        }
    }

    /// The handler of call `num`.
    #[must_use]
    pub fn get(&self, num: usize) -> Option<Syscall> {
        self.handlers.get(num).copied().flatten()
    }

    /// `lv2_syscall_register`.
    pub fn set(&mut self, num: usize, f: Syscall) {
        if let Some(h) = self.handlers.get_mut(num) {
            *h = Some(f);
        }
    }
}

/// When a guest timeout of `us` microseconds ends, on the guest's clock; `None` (wait forever) for 0, and past
/// 2^40 us (12.7 days), where clock arithmetic could overflow.
#[must_use]
pub fn deadline(us: u64) -> Option<Deadline> {
    (us != 0 && us <= 1 << 40)
        .then(|| Deadline::after(Duration::from_micros(us)))
        .flatten()
}

/// `ps3_log_verbose`: high-volume lines print when `PS3_VERBOSE` says so, or without it when
/// stderr is captured rather than a live console.
#[must_use]
pub fn verbose() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("PS3_VERBOSE").map_or_else(
            |_| !std::io::stderr().is_terminal(),
            |v| !v.is_empty() && !v.starts_with('0'),
        )
    })
}

/// True for the first `limit` calls on `n`, a counter that stops there and so never wraps.
pub fn first(n: &AtomicU32, limit: u32) -> bool {
    n.load(Ordering::Relaxed) < limit && n.fetch_add(1, Ordering::Relaxed) < limit
}

/// An environment switch, read once by its `cell`.
pub fn env_on(cell: &OnceLock<bool>, name: &str) -> bool {
    *cell.get_or_init(|| std::env::var_os(name).is_some())
}

/// An environment number, read once by its `cell`; 0 when unset or not a number.
pub fn env_num(cell: &OnceLock<u32>, name: &str) -> u32 {
    *cell.get_or_init(|| {
        std::env::var(name)
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(0)
    })
}

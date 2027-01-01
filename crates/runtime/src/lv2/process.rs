//! Process syscalls, asked by the lifted libsre while it sets SPURS up:
//!
//! - `sys_process_is_spu_lock_line_reservation_address` (14): whether an SPU may hold a lock-line
//!   reservation (`GETLLAR`) on an address.
//! - `sys_process_get_sdk_version` (25): libsre and libgcm pick feature sets by it, and libgcm
//!   the size of video memory. Unanswered it read as SDK 0, which cellGcmInit refuses.

use super::cell::{EINVAL, EPERM, OK};
use ffi::g_ps3_sdk_version;
use std::sync::atomic::Ordering::Relaxed;

/// `PS3_SDK_VERSION` when set (decimal, 0x hex or 0 octal; not a number reads as 0), else the
/// title's.
fn sdk_version(over: Option<&str>) -> u32 {
    match over {
        None | Some("") => g_ps3_sdk_version.load(Relaxed),
        Some(v) => parse(v.trim()),
    }
}

fn parse(v: &str) -> u32 {
    let (radix, digits) = if let Some(hex) = v.strip_prefix("0x").or_else(|| v.strip_prefix("0X")) {
        (16, hex)
    } else if v.starts_with('0') {
        (8, v)
    } else {
        (10, v)
    };
    let end = digits
        .find(|c: char| !c.is_digit(radix))
        .unwrap_or(digits.len());
    u32::from_str_radix(&digits[..end], radix).unwrap_or(0)
}

/// The kinds of SPU a caller asks about, as the flag bits name them.
const RAW_SPU: u64 = 1;
const SPU_THREAD: u64 = 2;
const ANY_SPU: u64 = RAW_SPU | SPU_THREAD;

/// Per 256 MB segment of the guest space: which SPUs may reserve lines in it, `None` where
/// this runtime maps nothing a game could ask about.
///
/// The segments are this runtime's memory map (`runtime/memory/vm.h`) and the game's own heap,
/// which it places at `0x2000_0000`. The answers are the ones the C runtime gave, recorded
/// from it for every segment and flag value (the tests below), but for the reservations of
/// `sys_mmapper`, which it turned away.
const RESERVABLE: [Option<u64>; 16] = {
    let mut t = [None; 16];
    t[0x0] = Some(ANY_SPU); // main memory
    t[0x1] = Some(ANY_SPU); // the image's upper data and its thread-local storage
    t[0x2] = Some(ANY_SPU); // the game's heap
    // What `sys_mmapper` hands out, but for the runtime's own windows and `sys_vm`'s.
    t[0x4] = Some(ANY_SPU);
    let mut i = 0x7;
    while i < 0xC {
        t[i] = Some(ANY_SPU);
        i += 1;
    }
    t[0xC] = Some(ANY_SPU); // video memory
    t[0xD] = Some(0); // PPU thread stacks: private to the PPU
    t[0xE] = Some(ANY_SPU); // raw SPU windows
    t[0xF] = Some(SPU_THREAD); // SPU threads' own windows
    t
};

/// `OK` when every SPU kind in `flags` may reserve `addr`'s line, `EPERM` when one may not,
/// `EINVAL` for flags that name none (or something else) and for an unmapped segment.
#[must_use]
pub const fn lock_line_reservable(addr: u32, flags: u64) -> i32 {
    if flags == 0 || flags & !ANY_SPU != 0 {
        return EINVAL;
    }
    match RESERVABLE[(addr >> 28) as usize] {
        None => EINVAL,
        Some(allowed) if flags & !allowed != 0 => EPERM,
        Some(_) => OK,
    }
}

pub mod ffi {
    //! The syscall handlers as `lv2_syscall_register` takes them.
    use super::super::cell::{EFAULT, OK, Table, ret};
    use crate::hle::guest;
    use crate::ppu::context::PpuContext;
    use std::ffi::CStr;
    use std::sync::atomic::AtomicU32;

    /// `uint32_t g_ps3_sdk_version`: the title's SDK version, for a loader that reads it from the
    /// ELF's `PROC_PARAM` segment to assign before guest code runs. Until then a real version
    /// (3.50), not 0. A port that used to define this variable assigns it instead: a second
    /// definition doesn't link.
    #[unsafe(no_mangle)]
    #[allow(non_upper_case_globals, reason = "its C name")]
    pub static g_ps3_sdk_version: AtomicU32 = AtomicU32::new(0x0035_0001);

    /// Syscall 25: r3 = process (there is one), r4 = where the version goes.
    ///
    /// # Safety
    /// `ctx` is the calling thread's context.
    unsafe extern "C" fn get_sdk_version(ctx: *mut PpuContext) -> i64 {
        // SAFETY: the caller's contract.
        let out = unsafe { &*ctx }.arg32(1);
        if out == 0 {
            return ret(EFAULT);
        }
        let over = crate::env::get(b"PS3_SDK_VERSION");
        // SAFETY: the environment table's values are C strings and never freed.
        let over = (!over.is_null()).then(|| unsafe { CStr::from_ptr(over) }.to_string_lossy());
        guest::w32(out, super::sdk_version(over.as_deref()));
        ret(OK)
    }

    /// Syscall 14: r3 = address, r4 = flags.
    ///
    /// # Safety
    /// `ctx` is the calling thread's context.
    unsafe extern "C" fn lock_line_reservable(ctx: *mut PpuContext) -> i64 {
        // SAFETY: the caller's contract.
        let c = unsafe { &*ctx };
        ret(super::lock_line_reservable(c.arg32(0), c.arg64(1)))
    }

    /// `void sys_process_init(lv2_syscall_table*)`: registers 14 and 25.
    ///
    /// # Safety
    /// `tbl` is the dispatch table.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn sys_process_init(tbl: *mut Table) {
        // SAFETY: the caller's contract.
        let tbl = unsafe { &mut *tbl };
        tbl.set(14, lock_line_reservable);
        tbl.set(25, get_sdk_version);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What the C answered, a row per segment, for flags 1, 2 and 3: `.` OK, `P` `EPERM`,
    /// `I` `EINVAL`. Every address of a segment got the same answer (both ends of each 64 KB
    /// were asked). The C had `III` for 4 and 7 to B, where reservations are.
    const RECORDED: [&str; 16] = [
        "...", "...", "...", "III", "...", "III", "III", "...", // 0-7
        "...", "...", "...", "...", "...", "PPP", "...", "P.P", // 8-F
    ];

    #[test]
    fn the_sdk_version_is_the_titles_unless_the_environment_says() {
        assert_eq!(sdk_version(None), 0x0035_0001);
        assert_eq!(sdk_version(Some("")), 0x0035_0001);
        for (over, want) in [
            ("0x00420001", 0x0042_0001),
            ("3473409", 3_473_409),
            ("017", 15),
            ("0", 0),
            ("0x12zz", 0x12),
            ("none", 0),
        ] {
            assert_eq!(sdk_version(Some(over)), want, "{over}");
        }
    }

    #[test]
    fn answers_match_the_recorded_table() {
        for (segment, row) in (0u32..).zip(RECORDED) {
            for (flags, want) in (1u64..).zip(row.chars()) {
                let want = match want {
                    '.' => OK,
                    'P' => EPERM,
                    _ => EINVAL,
                };
                for low in [0x1_0000, 0x0800_0080, 0x0FFF_FFFF] {
                    let addr = segment << 28 | low;
                    assert_eq!(
                        lock_line_reservable(addr, flags),
                        want,
                        "{addr:#010X} flags {flags}"
                    );
                }
            }
        }
    }

    #[test]
    fn flags_must_name_an_spu_kind_and_nothing_else() {
        // The other flag values recorded from the C: EINVAL in every segment.
        let bad = [
            0,
            4,
            5,
            6,
            7,
            8,
            0x1_0000_0001,
            0x8000_0000_0000_0002,
            u64::MAX,
        ];
        for segment in 0..16u32 {
            for flags in bad {
                assert_eq!(lock_line_reservable(segment << 28, flags), EINVAL);
            }
        }
    }
}

//! What the HLE libraries ported from `ps3recomp/libs` share: guest memory access, guest calls,
//! the cell error-code helpers and the table of ported handlers.
//!
//! # Registration
//!
//! Each ported library lists its handlers in an [`Export`] table (`hle_exports!`), and
//! `ppu_hle_init` ([`crate::ppu::hle`]) registers every table under the NID of each name (the
//! firmware's SHA-1 rule) straight into the dispatcher's registry, after the generated C unit.
//! `tools/gen_hle_nids.py` only scans the C libraries that are left.

#[allow(
    clippy::needless_pass_by_value,
    reason = "handlers are function items, which are zero-sized"
)]
pub mod call;
pub mod guest;

use std::ffi::CStr;

/// `CELL_OK`.
pub const CELL_OK: i32 = 0;
/// `CELL_EINVAL`.
pub const CELL_EINVAL: i32 = err(0x8001_0002);
/// `CELL_ENOENT`.
pub const CELL_ENOENT: i32 = err(0x8001_0006);

/// A cell error code (written unsigned in the headers) as the `s32` the functions return.
#[must_use]
pub const fn err(code: u32) -> i32 {
    code.cast_signed()
}

/// The PPU register file a handler reads its arguments from and writes its result to.
pub type Ctx = crate::ppu::context::PpuContext;

/// `void (*)(ppu_context*)`: a handler still written against the C calling form.
pub type CtxHandler = crate::ppu::hle::CtxFn;

/// A handler as the dispatcher calls it: arguments from the context, result into r3.
pub type Handler = crate::ppu::hle::Handler;

/// One ported handler: its firmware name and its function.
pub struct Export {
    pub name: &'static CStr,
    pub handler: Handler,
}

/// Builds a library's export table from plain Rust functions of firmware-typed arguments
/// (see [`call`]), each registered under its own name: `hle_exports![cellPrintInit, ...]`.
#[macro_export]
macro_rules! hle_exports {
    ($($f:ident),* $(,)?) => {
        &[$({
            fn handler(ctx: &mut $crate::hle::Ctx) {
                $crate::hle::call::invoke(ctx, $f);
            }
            $crate::hle::Export {
                name: match ::std::ffi::CStr::from_bytes_with_nul(concat!(stringify!($f), "\0").as_bytes()) {
                    Ok(n) => n,
                    Err(_) => panic!("a name with a NUL"),
                },
                handler,
            }
        }),*]
    };
}

/// Every ported library's table.
fn tables() -> [&'static [Export]; 18] {
    [
        crate::libs::audio::EXPORTS,
        crate::libs::codec::EXPORTS,
        crate::libs::fiber::EXPORTS,
        crate::libs::font::EXPORTS,
        crate::libs::hardware::EXPORTS,
        crate::libs::input::EXPORTS,
        crate::libs::misc::EXPORTS,
        crate::libs::network::EXPORTS,
        crate::libs::network::offline_calls::EXPORTS,
        crate::libs::sync::EXPORTS,
        crate::libs::system::EXPORTS,
        crate::libs::system::savedata::STACK_ARG_EXPORTS,
        crate::libs::system::sys_prx::VARIADIC_EXPORTS,
        crate::libs::video::EXPORTS,
        crate::rsx::gcm::exports::EXPORTS,
        crate::rsx::gcm::exports::STACK_ARG_EXPORTS,
        crate::spurs::EXPORTS,
        crate::spurs::STACK_ARG_EXPORTS,
    ]
}

/// The NID of an exported name: the first four bytes of SHA-1(name + suffix), little-endian
/// (`compute_nid` in `tools/nid_database.py`).
#[must_use]
pub fn nid(name: &[u8]) -> u32 {
    const SUFFIX: [u8; 16] = [
        0x67, 0x59, 0x65, 0x99, 0x04, 0x25, 0x04, 0x90, 0x56, 0x64, 0x27, 0x49, 0x94, 0x89, 0x74,
        0x1A,
    ];
    let mut h = sha1_smol::Sha1::new();
    h.update(name);
    h.update(&SUFFIX);
    let d = h.digest().bytes();
    u32::from_le_bytes([d[0], d[1], d[2], d[3]])
}

/// Calls `register` with every ported handler and its NID.
pub fn register_all(mut register: impl FnMut(u32, &'static Export)) {
    for e in tables().into_iter().flatten() {
        register(nid(e.name.to_bytes()), e);
    }
}

/// The imports in `imports` (library, NID) that `has` says have no handler.
///
/// Each once, in order. An unregistered import answers `CELL_OK` without doing anything, so a library that
/// dropped out of the table shows up here rather than as a title misbehaving later.
pub fn unregistered<'a>(
    imports: impl IntoIterator<Item = (&'a str, u32)>,
    has: impl Fn(u32) -> bool,
) -> Vec<(&'a str, u32)> {
    let mut seen = std::collections::HashSet::new();
    imports
        .into_iter()
        .filter(|&(_, nid)| seen.insert(nid) && !has(nid))
        .collect()
}

/// The firmware imports of a loaded ELF, (library, NID), read from its `proc_prx_param`
/// libstub table at guest address `prx_param` through `r8`/`r32`.
///
/// `proc_prx_param`: size, magic `0x1B434CEC`, version, unused, libent start/end, libstub
/// start/end. Each libstub entry: size (u8), version, attributes, function count (u16 at 6),
/// module name pointer at 0x10 and its NID table at 0x14. A library with a zero count (the
/// PSL1GHT toolchain writes those) is skipped. The table comes from the ELF, so a damaged one
/// ends the walk at the first entry that makes no sense: too short for its own fields, past the
/// table's end or the 32-bit space, or more of them than any title imports.
pub fn elf_imports(
    prx_param: u32,
    r8: impl Fn(u32) -> u8,
    r32: impl Fn(u32) -> u32,
) -> Vec<(String, u32)> {
    /// The fields read here end at 0x18; real entries are 0x2C bytes.
    const ENTRY_MIN: u32 = 0x18;
    const LIBRARIES_MAX: usize = 1024;
    let mut out = Vec::new();
    if prx_param == 0 || prx_param.checked_add(0x20).is_none() || r32(prx_param + 4) != 0x1B43_4CEC
    {
        return out;
    }
    let (start, end) = (r32(prx_param + 0x18), r32(prx_param + 0x1C));
    let mut va = start;
    for _ in 0..LIBRARIES_MAX {
        // `end - va` can't wrap, and an entry inside the table keeps `va + size` within `end`.
        if va >= end || end - va < ENTRY_MIN {
            break;
        }
        let size = u32::from(r8(va));
        if size < ENTRY_MIN || size > end - va {
            break;
        }
        let nfunc = (u32::from(r8(va + 6)) << 8) | u32::from(r8(va + 7));
        let (name_at, nids) = (r32(va + 0x10), r32(va + 0x14));
        let name: Vec<u8> = (0..64)
            .map_while(|i| name_at.checked_add(i).filter(|_| name_at != 0))
            .map(&r8)
            .take_while(|&b| b != 0)
            .collect();
        let name = String::from_utf8_lossy(&name).into_owned();
        if nids != 0 {
            for i in 0..nfunc.min(4096) {
                let Some(at) = nids.checked_add(i * 4) else {
                    break;
                };
                out.push((name.clone(), r32(at)));
            }
        }
        va += size;
    }
    out
}

pub mod ffi {
    //! The C side. Nothing here panics.

    /// `void ph_hle_check_elf_imports(uint32_t prx_param)`.
    ///
    /// Resolves the game's HLE overrides, then logs once, at the start of guest execution
    /// (`ppu_run`, after every registration), each
    /// firmware import of the loaded ELF that has no handler, by NID and library: such an import
    /// answers `CELL_OK` and does nothing, so a library that dropped out of the table shows up
    /// here rather than as a title misbehaving later. `prx_param` is the guest address of the
    /// ELF's `PT_PROC_PRX_PARAM` segment (0: nothing to check).
    #[unsafe(no_mangle)]
    pub extern "C" fn ph_hle_check_elf_imports(prx_param: u32) {
        let imports = super::elf_imports(
            prx_param,
            |ea| super::guest::read(ea, 1).first().copied().unwrap_or(0),
            super::guest::r32,
        );
        // Every library has registered by now: the game's overrides go over them.
        let nids: Vec<u32> = imports.iter().map(|&(_, n)| n).collect();
        crate::ppu::hle::overrides::resolve(&nids);
        let missing = super::unregistered(
            imports.iter().map(|(l, n)| (l.as_str(), *n)),
            crate::ppu::hle::has,
        );
        for (lib, nid) in &missing {
            eprintln!(
                "[hle] import 0x{nid:08X} of {lib} has no handler: it will answer CELL_OK and do nothing"
            );
        }
        if !missing.is_empty() {
            eprintln!(
                "[hle] {} of {} imports have no handler",
                missing.len(),
                imports.len()
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{nid, register_all};
    use std::collections::HashSet;

    #[test]
    fn nids_match_the_script() {
        // tools/nid_from_protos.json and the firmware import tables.
        assert_eq!(nid(b"cellFontInitializeWithRevision"), 0xF03D_CC29);
        assert_eq!(nid(b"cellVideoOutSetGamma"), 0xC702_0F62);
        assert_eq!(nid(b"cellAudioOutConfigure"), 0x4692_AB35);
    }

    #[test]
    fn every_name_registers_once() {
        let mut seen = HashSet::new();
        register_all(|n, e| {
            assert!(seen.insert(n), "{:?} collides", e.name);
        });
        assert!(seen.len() > 100);
    }
}

#[cfg(test)]
mod elf_import_tests {
    use super::elf_imports;
    use std::collections::HashMap;

    #[test]
    fn reads_the_libstub_table() {
        let mut m: HashMap<u32, u8> = HashMap::new();
        let put32 = |m: &mut HashMap<u32, u8>, a: u32, v: u32| {
            for (i, b) in v.to_be_bytes().into_iter().enumerate() {
                m.insert(a + i as u32, b);
            }
        };
        // proc_prx_param at 0x1000: libstubs 0x2000..0x2058 (two entries of 0x2C).
        put32(&mut m, 0x1004, 0x1B43_4CEC);
        put32(&mut m, 0x1018, 0x2000);
        put32(&mut m, 0x101C, 0x2058);
        for (e, name, nids, n) in [(0x2000, 0x3000, 0x4000, 2u8), (0x202C, 0x3010, 0x4100, 1)] {
            m.insert(e, 0x2C);
            m.insert(e + 7, n);
            put32(&mut m, e + 0x10, name);
            put32(&mut m, e + 0x14, nids);
        }
        for (a, s) in [(0x3000u32, b"cellSysutil"), (0x3010, b"cellPad\0\0\0\0")] {
            for (i, b) in s.iter().enumerate() {
                m.insert(a + i as u32, *b);
            }
        }
        put32(&mut m, 0x4000, 0x189A_74DA);
        put32(&mut m, 0x4004, 0x1111_1111);
        put32(&mut m, 0x4100, 0x8B72_CDA1);
        let r8 = |a: u32| m.get(&a).copied().unwrap_or(0);
        let r32 = |a: u32| u32::from_be_bytes([r8(a), r8(a + 1), r8(a + 2), r8(a + 3)]);
        let got = elf_imports(0x1000, r8, r32);
        assert_eq!(
            got,
            [
                ("cellSysutil".to_owned(), 0x189A_74DA),
                ("cellSysutil".to_owned(), 0x1111_1111),
                ("cellPad".to_owned(), 0x8B72_CDA1)
            ]
        );
        assert!(elf_imports(0, r8, r32).is_empty());
    }

    #[test]
    fn a_damaged_table_ends_the_walk() {
        // Every byte of the table is `fill`, and the table reaches the end of the space.
        let read = |fill: u8, start: u32| {
            elf_imports(
                0x1000,
                move |_| fill,
                move |a| match a {
                    0x1004 => 0x1B43_4CEC,
                    0x1018 => start,
                    0x101C => u32::MAX,
                    _ => u32::from_be_bytes([fill; 4]),
                },
            )
        };
        assert!(read(1, 0x2000).is_empty(), "entries of one byte");
        // Entries of 0xFF bytes whose name and NID pointers are 0xFFFF_FFFF.
        assert_eq!(read(0xFF, 0xFFFF_FF00).len(), 1);
        assert_eq!(read(0xFF, 0x2000).len(), 1024);
        assert!(elf_imports(u32::MAX, |_| 0, |_| 0x1B43_4CEC).is_empty());
    }
}

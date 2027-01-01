//! Which lifted program the bytes in a raw SPU's local store are.
//!
//! Nothing names a raw SPU's program: the PPU copies it in and starts it. So it is found by its
//! bytes, and since a loader may fill in a block of parameters before each copy (pointers, values
//! of the level), a program can be registered with the part that varies left out.

use std::ffi::{CStr, c_char, c_int};
use std::ops::Range;
use std::sync::{Mutex, PoisonError};

use crate::spu::images;
use crate::spu::lifted_thread::SpuFn;

/// A lifted program and how to know it.
#[derive(Clone, Debug)]
pub struct Program {
    pub name: String,
    pub entry: SpuFn,
    /// The number its functions are registered under.
    pub image_id: c_int,
    pub size: u32,
    /// The bytes that vary; empty when none do.
    pub varies: Range<u32>,
    /// [`fingerprint`] of the program.
    pub fingerprint: u64,
}

/// What [`find`] found.
#[derive(Clone, Debug)]
pub struct Found {
    pub name: String,
    pub entry: SpuFn,
    pub image_id: c_int,
}

/// [`images::fingerprint`] of `bytes`, with those in `varies` taken as 0.
#[must_use]
pub fn fingerprint(bytes: &[u8], varies: Range<u32>) -> u64 {
    let varies = varies.start as usize..varies.end as usize;
    images::fingerprint(bytes.iter().enumerate().map(
        |(i, &b)| {
            if varies.contains(&i) { 0 } else { b }
        },
    ))
}

/// The program of `programs` that `bytes` are, whatever the part that varies holds.
#[must_use]
pub fn find_masked<'a>(bytes: &[u8], programs: &'a [Program]) -> Option<&'a Program> {
    programs.iter().find(|p| {
        p.size as usize == bytes.len() && fingerprint(bytes, p.varies.clone()) == p.fingerprint
    })
}

static PROGRAMS: Mutex<Vec<Program>> = Mutex::new(Vec::new());

/// Adds a program, in place of one with the same fingerprint. False, and nothing added, when the
/// part that varies is not inside it.
pub fn register(p: Program) -> bool {
    if p.size == 0 || p.varies.start > p.varies.end || p.varies.end > p.size {
        return false;
    }
    let mut all = PROGRAMS.lock().unwrap_or_else(PoisonError::into_inner);
    all.retain(|q| q.fingerprint != p.fingerprint);
    all.push(p);
    true
}

/// The program `bytes` are: one registered here, or a workload the port registered by the
/// fingerprint of all its bytes.
#[must_use]
pub fn find(bytes: &[u8]) -> Option<Found> {
    let all = PROGRAMS.lock().unwrap_or_else(PoisonError::into_inner);
    if let Some(p) = find_masked(bytes, &all) {
        return Some(Found {
            name: p.name.clone(),
            entry: p.entry,
            image_id: p.image_id,
        });
    }
    drop(all);
    let image = images::find(bytes).1?;
    Some(Found {
        name: format!("workload image {}", image.id),
        entry: image.entry,
        image_id: image.id,
    })
}

/// `void spu_raw_register_program(uint64_t fingerprint, void (*entry)(spu_context*), int image_id,
/// const char* name, uint32_t size, uint32_t varies_at, uint32_t varies_size)`: [`register`] for a
/// port's generated C.
///
/// # Safety
/// `entry` is a lifted function and `name` a string or null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn spu_raw_register_program(
    fingerprint: u64,
    entry: Option<SpuFn>,
    image_id: c_int,
    name: *const c_char,
    size: u32,
    varies_at: u32,
    varies_size: u32,
) {
    let name = if name.is_null() {
        "?".into()
    } else {
        // SAFETY: the caller's contract.
        unsafe { CStr::from_ptr(name) }
            .to_string_lossy()
            .into_owned()
    };
    let added = entry.is_some_and(|entry| {
        register(Program {
            name: name.clone(),
            entry,
            image_id,
            size,
            varies: varies_at..varies_at.saturating_add(varies_size),
            fingerprint,
        })
    });
    if !added {
        eprintln!(
            "[spu-raw] program '{name}' not registered: 0x{size:X} bytes, varying at 0x{varies_at:X}+0x{varies_size:X}"
        );
    }
}

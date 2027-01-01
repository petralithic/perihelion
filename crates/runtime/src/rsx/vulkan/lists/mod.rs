//! The lists the backend keeps of what it built, so a later run can build it before it's drawn:
//! `pipelinelist.bin`, every pipeline variant ([`variants`]), and `programlist.bin`, what each
//! program's shader text was generated from ([`programs`]).
//!
//! A variant names its programs by their SPIR-V, which follows the text the decompilers make of
//! them. A change to that text, or to a setting it depends on, leaves a list recorded before it
//! with programs nothing draws any more. [`regen`] generates every recorded program again and
//! gives the variants the new names.

pub mod ffi;
pub mod programs;
pub mod regen;
pub mod variants;

#[cfg(test)]
mod tests;

use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::{io, path::Path, process};

/// The seed of the 64-bit hashes in both files.
const SEED: u64 = 1_469_598_103_934_665_603;

/// FNV-1a, 32-bit: the check at the end of a record.
fn check(parts: &[&[u8]]) -> u32 {
    let bytes = parts.iter().copied().flatten();
    bytes.fold(2_166_136_261, |h, &b| {
        (h ^ u32::from(b)).wrapping_mul(16_777_619)
    })
}

/// A record's key; never 0.
fn key(parts: &[&[u8]]) -> u64 {
    parts
        .iter()
        .fold(SEED, |h, p| crate::rsx::shader_keys::fnv1a64(p, h))
        .max(1)
}

/// Puts a whole new file at `path`. One that can't be written leaves the old one usable.
pub(super) fn replace(path: &Path, bytes: &[u8]) -> io::Result<()> {
    // Relaxed: only a number no other writer in this process has.
    static SERIAL: AtomicU32 = AtomicU32::new(0);
    let serial = SERIAL.fetch_add(1, Ordering::Relaxed);
    let mut new = path.as_os_str().to_owned();
    new.push(format!(".tmp-{}-{serial}", process::id()));
    crate::durable::replace(path, Path::new(&new), bytes)
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Where `what` starts in `text`.
fn all(text: &[u8], what: &[u8]) -> impl Iterator<Item = usize> {
    text.windows(what.len())
        .enumerate()
        .filter_map(move |(i, w)| (w == what).then_some(i))
}

/// The vertex constant block: 512 constants, then the viewport transform's two.
const BLOCK: u32 = (512 + 2) * 16;

/// Puts the viewport transform first in a vertex program's constant block, so the constants it
/// reads are a prefix and a draw uploads only that much. The bytes it reads, or `None` when the
/// text doesn't declare the block the decompiler's way, which leaves it as it was. The text keeps
/// its length.
///
/// A program that indexes constants with an address register may read any, and takes the block.
pub fn transform_first(vs: &mut [u8]) -> Option<u32> {
    const LAST: &[u8] =
        b"    float4 vp_c[512];\n    float4 vp_posscale;\n    float4 vp_posoffset;\n";
    const FIRST: &[u8] =
        b"    float4 vp_posscale;\n    float4 vp_posoffset;\n    float4 vp_c[512];\n";
    const READ: &[u8] = b"vp_c[";
    let mut found = all(vs, LAST);
    let (at, again) = (found.next()?, found.next());
    drop(found);
    if again.is_some() {
        return None;
    }
    vs[at..at + FIRST.len()].copy_from_slice(FIRST);
    let declared = at + FIRST.len() - b"vp_c[512];\n".len();
    let mut read = 0;
    for i in all(vs, READ) {
        if i == declared {
            continue;
        }
        let digits = vs[i + READ.len()..]
            .iter()
            .take_while(|b| b.is_ascii_digit());
        let index = digits.fold(None, |n: Option<u32>, b| {
            Some(
                n.unwrap_or(0)
                    .saturating_mul(10)
                    .saturating_add(u32::from(b - b'0')),
            )
        });
        match index {
            Some(i @ 0..512) => read = read.max(i + 1),
            _ => return Some(BLOCK),
        }
    }
    Some((2 + read) * 16)
}

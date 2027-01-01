//! A draw's indices as elements of the vertex arrays: which ones, and from where to where.

use super::build::Indices;
use super::group::Group;
use super::guest::{Host, Memory};
use super::lists::{Lists, Name};
use super::runs::{Run, Runs};
use crate::rsx::index;

/// More indices than this are a broken draw.
const MOST: u64 = 1 << 26;

/// The elements a draw names, `lo..=hi`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Elements {
    pub n: u32,
    pub lo: u32,
    pub hi: u32,
    /// The guest's own big-endian 16-bit indices, still without the base index; null when the
    /// elements are in [`Reader::list`].
    pub be16: *const u8,
    /// Their name, when the backend keeps them.
    pub name: Option<Name>,
}

/// Reads indices. Its lists keep their room from draw to draw.
#[derive(Default)]
pub struct Reader {
    list: Vec<u32>,
    cuts: Vec<u32>,
    runs: Runs,
    pub(super) lists: Lists,
}

impl Reader {
    #[must_use]
    pub fn list(&self, n: u32) -> &[u32] {
        &self.list[..n as usize]
    }

    /// Where restart indices cut the elements.
    #[must_use]
    pub fn cuts(&self) -> &[u32] {
        &self.cuts
    }

    /// The group's elements; None when there are none or they cannot be read as runs. `as_is`:
    /// 16-bit indices may stay as the guest wrote them, for a list of triangles.
    ///
    /// # Safety
    ///
    /// The pointers `mem`'s host gives are readable.
    pub unsafe fn read<H: Host>(
        &mut self,
        ix: &Indices,
        group: &Group,
        as_is: bool,
        mem: &Memory<'_, H>,
    ) -> Option<Elements> {
        self.cuts.clear();
        // SAFETY (both): the caller's contract.
        if as_is && let Some(e) = unsafe { self.guests_own(ix, group, mem) } {
            return Some(e);
        }
        unsafe { self.convert(ix, group, mem) }
    }

    /// One run of 16-bit indices the GPU can draw as they lie, the base index in the draw's base
    /// vertex: no restart index, and no base index that carries out of the RSX's 20 bits. Only
    /// their bounds are read, and not even those while the write watch sees no write.
    unsafe fn guests_own<H: Host>(
        &mut self,
        ix: &Indices,
        group: &Group,
        mem: &Memory<'_, H>,
    ) -> Option<Elements> {
        if ix.wide {
            return None;
        }
        let mut runs = group.indexed.iter().filter(|b| b.count != 0);
        let (&b, None) = (runs.next()?, runs.next()) else {
            return None;
        };
        let r = ix.run(b).filter(|_| u64::from(b.count) <= MOST)?;
        let host = mem.host();
        // Both before the bytes are found and read: a change from here on is seen by the next draw.
        let watch = host.epoch().map(|now| (now, host.arrangement()));
        let restart = ix.restart.map_or(u64::MAX, u64::from);
        let known = watch.and_then(|(now, arranged)| {
            let run = self.runs.find(r, restart).filter(|run| {
                run.arranged == arranged
                    && (run.clean_at == now || !host.written_since(run.at, r.len, run.epoch))
            })?;
            run.clean_at = now;
            Some(run)
        });
        let (at, lo, hi, known) = if let Some(run) = known {
            (run.at, run.lo, run.hi, Some(&mut run.name))
        } else {
            let at = mem.fetch(r)?;
            // SAFETY: `fetch` gave `r.len` readable bytes.
            let bytes = unsafe { std::slice::from_raw_parts(at, r.len as usize) };
            let (lo, hi) = index::bounds16(bytes, ix.restart)?;
            // Without a watch nothing is kept: an answer from then would read as unwritten once
            // the watch starts. A copy is no guest memory at all.
            let kept = watch.filter(|_| !mem.copied()).map(|(now, arranged)| {
                let run = Run {
                    range: r,
                    restart,
                    at,
                    arranged,
                    epoch: now,
                    clean_at: now,
                    lo,
                    hi,
                    name: Name::NONE,
                };
                &mut self.runs.keep(run).name
            });
            (at, lo, hi, kept)
        };
        // Metal restarts at 0xFFFF whatever the pipeline says.
        if hi == u16::MAX {
            return None;
        }
        let carried = ix.base.checked_add(u32::from(hi));
        let hi = carried.filter(|&e| e <= index::INDEX_MASK)?;
        Some(Elements {
            n: b.count,
            lo: ix.base + u32::from(lo),
            hi,
            be16: at,
            name: known.and_then(|known| self.lists.name(known, r.len)),
        })
    }

    unsafe fn convert<H: Host>(
        &mut self,
        ix: &Indices,
        group: &Group,
        mem: &Memory<'_, H>,
    ) -> Option<Elements> {
        let total: u64 = group.indexed.iter().map(|b| u64::from(b.count)).sum();
        if total > MOST {
            return None;
        }
        // Never shorter again, so a draw does not clear it.
        if self.list.len() < total as usize {
            self.list.resize(total as usize, 0);
        }
        let (mut n, mut lo, mut hi) = (0, u32::MAX, 0);
        for &b in group.indexed.iter().filter(|b| b.count != 0) {
            let r = ix.run(b)?;
            let p = mem.fetch(r)?;
            // SAFETY: `fetch` gave `r.len` readable bytes.
            let mut run = unsafe { std::slice::from_raw_parts(p, r.len as usize) };
            loop {
                let out = &mut self.list[n..];
                let took = if ix.wide {
                    index::scan::<4>(run, ix.base, ix.restart, out, &mut lo, &mut hi)
                } else {
                    index::scan::<2>(run, ix.base, ix.restart, out, &mut lo, &mut hi)
                };
                n += took;
                // At the end of the run, or at a restart index.
                run = &run[took * ix.size() as usize..];
                let Some((_, rest)) = run.split_at_checked(ix.size() as usize) else {
                    break;
                };
                self.cuts.push(n as u32);
                run = rest;
            }
        }
        (n > 0).then_some(Elements {
            n: n as u32,
            lo,
            hi,
            be16: std::ptr::null(),
            name: None,
        })
    }
}

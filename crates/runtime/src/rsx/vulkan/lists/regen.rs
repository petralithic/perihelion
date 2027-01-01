//! The recorded programs generated and translated again by this build, and the listed variants
//! given their new names.

use super::programs::Records;
use super::transform_first;
use super::variants::{MAX_WORDS, Variant};
use crate::rsx::draw::programs::text::{Inputs, Variant as Plain, generate};
use crate::rsx::hlsl_memo;
use crate::rsx::shader_cache::{Id, cached, translated};
use std::collections::{HashMap, HashSet};
use std::ffi::CString;

/// Room for the longest program.
pub fn room() -> Vec<u32> {
    vec![0; MAX_WORDS as usize]
}

/// The two texts of a pair as the backend translates them. `None` when they can't be
/// generated. The draw engine's own text, from before the transform is put first, goes to the memo.
pub fn texts(inputs: &Inputs, vertex: &[u8], fragment: &[u8]) -> Option<[CString; 2]> {
    let text = generate(inputs, vertex, fragment, Plain::default());
    if text.vi <= 0 || text.fi <= 0 {
        return None;
    }
    let parts = [inputs.bytes(), vertex, fragment];
    let mut vs = text.vs.clone().into_bytes();
    let ps = text.ps.clone();
    hlsl_memo::put(hlsl_memo::key(parts), text);
    transform_first(&mut vs);
    Some([CString::new(vs).ok()?, CString::new(ps).ok()?])
}

fn recorded(record: &super::programs::Record) -> Option<[CString; 2]> {
    let (vertex, fragment) = record.programs();
    texts(&record.inputs, vertex, fragment)
}

/// A text the SPIR-V cache lacked.
struct Todo {
    was: Id,
    stage: i32,
    text: CString,
}

/// The programs whose SPIR-V this build changed.
#[derive(Default)]
pub struct Regen {
    names: HashMap<Id, Id>,
    todo: Vec<Todo>,
    /// Recorded pairs generated again.
    pub programs: usize,
    /// Shader stages whose SPIR-V is another now.
    pub changed: usize,
    /// Variants added for this build's programs.
    pub added: usize,
}

impl Regen {
    pub(super) fn rename(&mut self, was: Id, now: Id) {
        if was != now {
            self.names.entry(was).or_insert(now);
            self.changed += 1;
        }
    }

    /// Generates every program of the list `file` again. What the cache has a translation of is
    /// renamed at once; the rest waits for [`Self::translate`].
    #[must_use]
    pub fn scan(file: &[u8]) -> Self {
        let mut regen = Self::default();
        let mut words = room();
        for record in Records::new(file).into_iter().flatten() {
            let Some(texts) = Some(&record).filter(|r| r.is_current()).and_then(recorded) else {
                continue;
            };
            regen.programs += 1;
            for ((stage, text), was) in (0..).zip(texts).zip(record.spirv) {
                match cached(text.to_bytes(), stage, &mut words) {
                    Some(Ok(n)) if n > 0 => regen.rename(was, Id::of(&words[..n])),
                    _ => regen.todo.push(Todo { was, stage, text }),
                }
            }
        }
        regen
    }

    /// How many texts are to be translated.
    #[must_use]
    pub fn waiting(&self) -> usize {
        self.todo.len()
    }

    /// Translates them, which also puts them in the cache for the draws. How many it could, until
    /// `stopped`.
    pub fn translate(&mut self, stopped: impl Fn() -> bool) -> usize {
        let mut words = room();
        let mut done = 0;
        for t in std::mem::take(&mut self.todo) {
            if stopped() {
                break;
            }
            if let Ok(n @ 1..) = translated(&t.text, t.stage, &mut words) {
                self.rename(t.was, Id::of(&words[..n]));
                done += 1;
            }
        }
        done
    }

    /// `v` with the new names of its programs, `None` when neither has one.
    fn renamed(&self, v: &Variant) -> Option<Variant> {
        let was = v.programs();
        let now = was.map(|id| self.names.get(&id).copied().unwrap_or(id));
        (now != was).then(|| v.with_programs(now))
    }

    /// Adds, after `records`, each one that has renamed programs again with the new names.
    pub fn extend(&mut self, records: &mut Vec<Variant>) {
        if self.names.is_empty() {
            return;
        }
        let mut seen: HashSet<u64> = records.iter().map(Variant::key).collect();
        let renamed = records.iter().filter_map(|v| self.renamed(v));
        let new: Vec<_> = renamed.filter(|v| seen.insert(v.key())).collect();
        self.added += new.len();
        records.extend(new);
    }

    /// Renames the programs of `records` themselves; two that then mean the same are one. How many
    /// it renamed.
    pub(super) fn replace(&self, records: &mut Vec<Variant>) -> usize {
        let mut seen = HashSet::new();
        let mut renamed = 0;
        records.retain_mut(|v| {
            if let Some(new) = self.renamed(v) {
                *v = new;
                renamed += 1;
            }
            seen.insert(v.key())
        });
        renamed
    }
}

/// What [`prepare`] did.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Prepared {
    pub programs: usize,
    pub changed: usize,
    pub renamed: usize,
    pub failed: usize,
    /// Recorded by a build with other inputs.
    pub skipped: usize,
}

/// The shader prepare's first step: every program of the list `file` generated and translated, and
/// `records` renamed in place. `progress` gets how many are done, of how many. The new list, when a
/// name changed.
pub fn prepare(
    file: &[u8],
    records: &mut Vec<Variant>,
    mut progress: impl FnMut(usize, usize),
) -> (Prepared, Option<Vec<super::programs::Record>>) {
    let mut all: Vec<_> = Records::new(file).into_iter().flatten().collect();
    let (mut did, mut regen, mut words) = (Prepared::default(), Regen::default(), room());
    progress(0, all.len());
    for record in &all {
        did.programs += 1;
        progress(did.programs, all.len());
        if !record.is_current() {
            did.skipped += 1;
            continue;
        }
        let new = recorded(record).and_then(|texts| {
            let mut translate = |stage: i32| {
                let n = translated(&texts[stage as usize], stage, &mut words).ok()?;
                (n > 0).then(|| Id::of(&words[..n]))
            };
            Some([translate(0)?, translate(1)?])
        });
        if let Some(new) = new {
            record
                .spirv
                .into_iter()
                .zip(new)
                .for_each(|(was, now)| regen.rename(was, now));
        } else {
            did.failed += 1;
        }
    }
    did.changed = regen.changed;
    if regen.names.is_empty() {
        return (did, None);
    }
    did.renamed = regen.replace(records);
    for id in all.iter_mut().flat_map(|r| &mut r.spirv) {
        *id = regen.names.get(id).copied().unwrap_or(*id);
    }
    (did, Some(all))
}

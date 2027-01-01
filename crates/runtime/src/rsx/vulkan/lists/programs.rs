//! `programlist.bin` (`RSX_PROGRAM_LIST`): what each program pair's shader text was generated from,
//! once each, with the SPIR-V it was translated to then. The file is its magic and records: a
//! length, a header (the key, both SPIR-V hashes and word counts, the inputs), the two programs'
//! bytes and a check. The length counts what follows it.

use super::{check, key, replace};
use crate::rsx::draw::programs::text::{Inputs, VERSION};
use crate::rsx::shader_cache::Id;
use crate::rsx::shader_keys::PROGRAM_LIST_MAGIC as MAGIC;
use std::collections::HashSet;
use std::fs::File;
use std::io::{self, Seek, Write};
use std::path::Path;

/// The file stops growing here.
const MAX_BYTES: u64 = 64 << 20;
/// The most bytes a pair's programs have.
const MAX_PROGRAMS: usize = 256 * 1024;
/// The header: key, two hashes, two word counts, then the inputs.
const NAMES: usize = 32;
const HEADER: usize = NAMES + size_of::<Inputs>();

/// A program pair and what it was translated to.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Record {
    pub key: u64,
    /// Vertex and fragment.
    pub spirv: [Id; 2],
    pub inputs: Inputs,
    /// The vertex program's bytes, then the fragment program's.
    programs: Vec<u8>,
}

impl Record {
    /// A pair not translated yet. `None` when the programs aren't as long as the inputs say.
    #[must_use]
    pub fn new(inputs: Inputs, vertex: &[u8], fragment: &[u8]) -> Option<Self> {
        let sizes = [vertex.len(), fragment.len()].map(|n| n as u32);
        (sizes == [inputs.vp_bytes, inputs.fp_bytes]).then(|| Self {
            key: key(&[inputs.bytes(), vertex, fragment]),
            spirv: [Id::new(0, 0); 2],
            inputs,
            programs: [vertex, fragment].concat(),
        })
    }

    /// The vertex and the fragment program.
    #[must_use]
    pub fn programs(&self) -> (&[u8], &[u8]) {
        self.programs.split_at(self.inputs.vp_bytes as usize)
    }

    /// Whether this build can generate its text.
    #[must_use]
    pub const fn is_current(&self) -> bool {
        self.inputs.version == VERSION
    }

    const fn len(&self) -> usize {
        4 + HEADER + self.programs.len() + 4
    }

    fn write(&self, out: &mut Vec<u8>) {
        out.extend((self.len() as u32 - 4).to_le_bytes());
        let from = out.len();
        let [vs, fs] = self.spirv.map(Id::parts);
        out.extend(self.key.to_le_bytes());
        out.extend([vs.0, fs.0].iter().flat_map(|h| h.to_le_bytes()));
        out.extend([vs.1, fs.1].iter().flat_map(|w| w.to_le_bytes()));
        out.extend(self.inputs.bytes());
        out.extend(&self.programs);
        out.extend(check(&[&out[from..]]).to_le_bytes());
    }

    /// The record `bytes` start with, and what follows it. `None` at the end, or at one that is
    /// cut off or damaged.
    fn read(bytes: &[u8]) -> Option<(Self, &[u8])> {
        let (len, rest) = bytes.split_first_chunk::<4>()?;
        let len = u32::from_le_bytes(*len) as usize;
        let programs = len.checked_sub(HEADER + 4)?;
        if programs > MAX_PROGRAMS {
            return None;
        }
        let (record, rest) = rest.split_at_checked(len)?;
        let (body, sum) = record.split_last_chunk::<4>()?;
        if check(&[body]) != u32::from_le_bytes(*sum) {
            return None;
        }
        let (names, body) = body.split_first_chunk::<NAMES>()?;
        let long = |at: usize| u64::from_le_bytes(std::array::from_fn(|i| names[at + i]));
        let word = |at: usize| u32::from_le_bytes(std::array::from_fn(|i| names[at + i]));
        let (inputs, body) = body.split_at(size_of::<Inputs>());
        // SAFETY: as long as the struct, which is integers and takes any bytes; read unaligned.
        let inputs = unsafe { inputs.as_ptr().cast::<Inputs>().read_unaligned() };
        if inputs.vp_bytes.checked_add(inputs.fp_bytes)? as usize != programs {
            return None;
        }
        let record = Self {
            key: long(0),
            spirv: [Id::new(long(8), word(24)), Id::new(long(16), word(28))],
            inputs,
            programs: body.to_vec(),
        };
        Some((record, rest))
    }
}

/// The records of a list file, up to the first damaged one.
pub struct Records<'a>(&'a [u8]);

impl<'a> Records<'a> {
    /// `None` when `file` is no program list.
    #[must_use]
    pub fn new(file: &'a [u8]) -> Option<Self> {
        file.strip_prefix(MAGIC).map(Self)
    }
}

impl Iterator for Records<'_> {
    type Item = Record;
    fn next(&mut self) -> Option<Record> {
        let (record, rest) = Record::read(self.0)?;
        self.0 = rest;
        Some(record)
    }
}

/// The list's file, open to append to.
#[derive(Default)]
pub struct Programs {
    /// `None` when there's no list, or it can't be written.
    file: Option<File>,
    seen: HashSet<u64>,
    bytes: u64,
}

impl Programs {
    /// Opens the list at `path` to append after its last whole record, or begins it.
    pub fn open(path: &Path) -> Self {
        let old = std::fs::read(path).unwrap_or_default();
        let mut seen = HashSet::new();
        let kept = Records::new(&old).map(|mut records| {
            seen.extend(records.by_ref().map(|r| r.key));
            (old.len() - records.0.len()) as u64
        });
        let file = if let Some(kept) = kept {
            append_from(path, kept)
        } else {
            File::create(path).and_then(|mut f| f.write_all(MAGIC).map(|()| f))
        };
        Self {
            file: file.ok(),
            seen,
            bytes: kept.unwrap_or(MAGIC.len() as u64),
        }
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.seen.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.seen.is_empty()
    }

    #[must_use]
    pub const fn is_writable(&self) -> bool {
        self.file.is_some()
    }

    /// `record`, when it is to be written once it's translated ([`Self::add`]): the list lacks it
    /// and has room. Its bytes count from now on.
    pub fn claim(&mut self, record: Record) -> Option<Record> {
        if self.file.is_none() || !record.is_current() || !self.seen.insert(record.key) {
            return None;
        }
        let bytes = self.bytes + record.len() as u64;
        if bytes > MAX_BYTES {
            return None;
        }
        self.bytes = bytes;
        Some(record)
    }

    pub fn add(&mut self, record: &Record) {
        let Some(file) = &mut self.file else { return };
        let mut bytes = Vec::with_capacity(record.len());
        record.write(&mut bytes);
        if file.write_all(&bytes).is_err() {
            eprintln!(
                "[RSX vulkan] program list: write failed; no more programs recorded this run"
            );
            self.file = None;
        }
    }

    /// Writes the file anew with `records` alone. Nothing is added to it afterwards.
    pub fn rewrite(
        &mut self,
        path: &Path,
        records: impl Iterator<Item = Record>,
    ) -> io::Result<()> {
        *self = Self::default();
        let mut out = MAGIC.to_vec();
        records.for_each(|r| r.write(&mut out));
        replace(path, &out)
    }
}

/// `path`, cut off after `kept` bytes, to write from there.
fn append_from(path: &Path, kept: u64) -> io::Result<File> {
    let mut f = File::options().write(true).open(path)?;
    f.set_len(kept)?;
    f.seek(io::SeekFrom::End(0))?;
    Ok(f)
}

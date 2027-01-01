//! lv2's SPU images: an SPU program (an ELF) as threads are made from it.
//!
//! A program is in guest memory already (`sys_spu_image_import`) or in a file
//! (`sys_spu_image_open`, which puts it there first). Either way the guest gets a
//! `sys_spu_image`: type @0, entry @4, segments @8, their count @0xC. A `sys_spu_segment` is
//! 0x18 bytes: type @0 (1 copy, 2 fill), local store address @4, size @8, source u64 @0x10. The
//! import is after sagemono's syscall handler (ps3recomp #57, see CREDITS.md).
//!
//! The segment tables and the opened files live below the TLS block, in a region of their own.

use std::collections::HashMap;
use std::sync::{Mutex, MutexGuard, PoisonError};

use super::cell::EFAULT;
use crate::hle::{err, guest};
use crate::spu::lifted_thread::Segment;

const ENOEXEC: i32 = err(0x8001_0007);

/// `sizeof(sys_spu_segment)`.
const SEGMENT: u32 = 0x18;
/// The most segments an image may have.
const MOST: usize = 32;
const COPY: u32 = 1;
const FILL: u32 = 2;
/// Segment tables go round in here.
const TABLES: std::ops::Range<u32> = 0x0D00_0000..0x0D80_0000;
/// Opened files go round in here.
const FILES: std::ops::Range<u32> = 0x0D80_0000..0x0E00_0000;
/// An SPU program is at most 256 KB and its headers.
const LARGEST: u64 = 1 << 20;

struct Images {
    next_table: u32,
    next_file: u32,
    /// The files in [`FILES`]: address and size.
    files: Vec<(u32, u32)>,
    /// The ELF each image was made from: a thread knows only the image, and a lifted SPU program
    /// is found by its ELF.
    sources: Option<HashMap<u32, u32>>,
}

static IMAGES: Mutex<Images> = Mutex::new(Images {
    next_table: TABLES.start,
    next_file: FILES.start,
    files: Vec::new(),
    sources: None,
});

fn images() -> MutexGuard<'static, Images> {
    IMAGES.lock().unwrap_or_else(PoisonError::into_inner)
}

/// An image as a thread takes it: a copy, so the guest may reuse its `sys_spu_image`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Image {
    pub entry: u32,
    pub segments: Vec<Segment>,
    /// The ELF it came from, or 0.
    pub elf: u32,
}

impl Image {
    /// Reads the `sys_spu_image` at `image`; nothing for a null pointer.
    #[must_use]
    pub fn read(image: u32) -> Self {
        if image == 0 {
            return Self::default();
        }
        let word = |at: u32| guest::r32(image.wrapping_add(at));
        let table = word(8);
        // A count is an s32; what is not one is no image.
        let count = match word(0xC) {
            n if table == 0 || n > 0x7FFF_FFFF => 0,
            n => n.min(0x100),
        };
        Self {
            entry: word(4),
            segments: (0..count)
                .map(|i| {
                    let word = |at| guest::r32(table.wrapping_add(i * SEGMENT + at));
                    Segment {
                        kind: word(0),
                        ls: word(4),
                        size: word(8),
                        // The address is the low word of a u64, but some titles make a table with
                        // it in the high one.
                        src: match word(0x10) {
                            0 => word(0x14),
                            v => v,
                        },
                    }
                })
                .collect(),
            elf: source(image),
        }
    }
}

/// The ELF that the image at `image` was imported from, or 0.
#[must_use]
pub fn source(image: u32) -> u32 {
    images()
        .sources
        .as_ref()
        .and_then(|s| s.get(&image).copied())
        .unwrap_or(0)
}

/// The segments of the ELF at `elf`: each loaded part, and a fill for the zeroes after it.
fn segments(elf: u32) -> Vec<Segment> {
    const LOAD: u32 = 1;
    let table = elf.wrapping_add(guest::r32(elf.wrapping_add(0x1C)));
    let size = match u32::from(guest::r16(elf.wrapping_add(0x2A))) {
        0 => 0x20,
        n => n,
    };
    let mut out = Vec::new();
    for i in 0..u32::from(guest::r16(elf.wrapping_add(0x2C))) {
        let header = table.wrapping_add(i * size);
        if guest::r32(header) != LOAD {
            continue;
        }
        let [offset, ls, file, memory] =
            [0x04, 0x08, 0x10, 0x14].map(|o| guest::r32(header.wrapping_add(o)));
        out.push(Segment {
            kind: COPY,
            ls,
            size: file,
            src: elf.wrapping_add(offset),
        });
        if memory > file {
            out.push(Segment {
                kind: FILL,
                ls: ls.wrapping_add(file),
                size: memory - file,
                src: 0,
            });
        }
    }
    out.truncate(MOST);
    out
}

/// `sys_spu_image_import`: makes the image at `image` from the ELF at `elf`.
///
/// # Errors
/// `EFAULT` for a null pointer and `ENOEXEC` for what is not an ELF; the image is then empty.
pub fn import(image: u32, elf: u32) -> Result<(), i32> {
    if image == 0 {
        return Err(EFAULT);
    }
    let known = elf != 0 && guest::read(elf, 4) == b"\x7FELF";
    if !known {
        guest::zero(image, 16);
        if let Some(s) = &mut images().sources {
            s.remove(&image);
        }
        eprintln!("[SPU] image_import img=0x{image:08X} src=0x{elf:08X} -- not an ELF");
        return Err(if elf == 0 { EFAULT } else { ENOEXEC });
    }
    let entry = guest::r32(elf.wrapping_add(0x18));
    let segs = segments(elf);
    #[allow(clippy::cast_possible_truncation, reason = "at most MOST")]
    let n = segs.len() as u32;
    let table = {
        let mut g = images();
        if g.next_table + n * SEGMENT > TABLES.end {
            g.next_table = TABLES.start;
        }
        let at = g.next_table;
        g.next_table += n * SEGMENT;
        g.sources.get_or_insert_default().insert(image, elf);
        at
    };
    for (at, s) in (table..).step_by(SEGMENT as usize).zip(&segs) {
        // The source is a u64 whose low word most readers take, but some SPU code reads the word
        // at 0x10.
        let words = [s.kind, s.ls, s.size, 0, s.src, s.src];
        guest::write(at, words.map(u32::to_be_bytes).as_flattened());
    }
    let words = [0, entry, if n == 0 { 0 } else { table }, n];
    guest::write(image, words.map(u32::to_be_bytes).as_flattened());
    eprintln!(
        "[SPU] image_import img=0x{image:08X} src=0x{elf:08X} -> entry=0x{entry:05X} nsegs={n}"
    );
    dump::imported(elf, &segs);
    Ok(())
}

/// Where the bytes of an opened file are in guest memory. A program opened again is there
/// already, and threads may be running from it.
fn place(bytes: &[u8]) -> u32 {
    let size = bytes.len() as u32;
    let at = {
        let mut g = images();
        let same = g
            .files
            .iter()
            .find(|&&(at, len)| len == size && guest::read(at, len) == bytes);
        if let Some(&(at, _)) = same {
            return at;
        }
        if g.next_file + size > FILES.end {
            g.next_file = FILES.start;
        }
        let at = g.next_file;
        let end = at + size.next_multiple_of(0x80);
        g.next_file = end;
        g.files
            .retain(|&(other, len)| other + len <= at || end <= other);
        g.files.push((at, size));
        at
    };
    guest::write(at, bytes);
    at
}

/// The program file at `host`.
fn program(host: &str) -> std::io::Result<Vec<u8>> {
    let size = std::fs::metadata(host)?.len();
    if (1..=LARGEST).contains(&size) {
        std::fs::read(host)
    } else {
        Err(std::io::Error::other(format!("{size} bytes")))
    }
}

/// The image of the program file at guest path `path`, without a `sys_spu_image` for it; `None`
/// for no file or none that is an ELF.
#[must_use]
pub fn from_file(path: &str) -> Option<Image> {
    let bytes = program(&crate::ppu::fs::host_path(path)).ok()?;
    if !bytes.starts_with(b"\x7FELF") {
        return None;
    }
    let elf = place(&bytes);
    Some(Image {
        entry: guest::r32(elf.wrapping_add(0x18)),
        segments: segments(elf),
        elf,
    })
}

/// `sys_spu_image_open`: makes the image at `image` from the program file `path`. A file that is
/// not there leaves an empty image and is no error: titles look for one first.
///
/// # Errors
/// As [`import`].
pub fn open(image: u32, path: &str) -> Result<(), i32> {
    if image != 0 {
        guest::write(image, [1, 0, 0, 0].map(u32::to_be_bytes).as_flattened());
    }
    let host = crate::ppu::fs::host_path(path);
    match program(&host) {
        Ok(bytes) => {
            let at = place(&bytes);
            eprintln!(
                "[SPU] image_open img=0x{image:08X} path='{path}': {} bytes at 0x{at:08X}",
                bytes.len()
            );
            import(image, at)
        }
        Err(e) => {
            eprintln!("[SPU] image_open img=0x{image:08X} path='{path}' (host: {host}): {e}");
            Ok(())
        }
    }
}

mod dump {
    //! `SPU_DUMP_IMPORT=<folder>`: saves each imported ELF, so that a program a title makes at
    //! run time can be lifted.
    use super::{LARGEST, Mutex, PoisonError, Segment, guest};
    use std::collections::HashSet;

    pub fn imported(elf: u32, segs: &[Segment]) {
        static SEEN: Mutex<Option<HashSet<u32>>> = Mutex::new(None);
        let Some(folder) = std::env::var_os("SPU_DUMP_IMPORT").filter(|f| !f.is_empty()) else {
            return;
        };
        let new = SEEN
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .get_or_insert_default()
            .insert(elf);
        if !new {
            return;
        }
        // To the end of the last loaded part, or of the section headers when they are near.
        let loaded = segs
            .iter()
            .filter(|s| s.src != 0)
            .map(|s| s.src.wrapping_sub(elf).saturating_add(s.size));
        let sections = guest::r32(elf.wrapping_add(0x20)).saturating_add(
            u32::from(guest::r16(elf.wrapping_add(0x2E)))
                * u32::from(guest::r16(elf.wrapping_add(0x30))),
        );
        let size = loaded
            .chain((sections < 0x40_0000).then_some(sections))
            .fold(0x40, u32::max)
            // Bytes that are no ELF name any size.
            .min(u32::try_from(LARGEST).unwrap_or(u32::MAX))
            .min(elf.wrapping_neg());
        let file = std::path::Path::new(&folder).join(format!("import_{elf:08X}.elf"));
        match std::fs::write(&file, guest::read(elf, size)) {
            Ok(()) => eprintln!("[SPU] import dumped: {} ({size} bytes)", file.display()),
            Err(e) => eprintln!("[SPU] import not dumped: {}: {e}", file.display()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An ELF with one loaded part of `file` bytes and `memory` in local store at 0x80.
    fn elf(at: u32, tag: u8, file: u32, memory: u32) -> Vec<u8> {
        let mut e = vec![0u8; 0x80 + file as usize];
        let mut put = |o: usize, v: &[u8]| e[o..o + v.len()].copy_from_slice(v);
        put(0, b"\x7FELF");
        put(0x18, &0xD0u32.to_be_bytes());
        put(0x1C, &0x40u32.to_be_bytes());
        put(0x2A, &0x20u16.to_be_bytes());
        put(0x2C, &1u16.to_be_bytes());
        put(0x40, &1u32.to_be_bytes());
        put(0x44, &0x80u32.to_be_bytes());
        put(0x48, &0x80u32.to_be_bytes());
        put(0x50, &file.to_be_bytes());
        put(0x54, &memory.to_be_bytes());
        e[0x80..].fill(tag);
        if at != 0 {
            guest::write(at, &e);
        }
        e
    }

    fn new_guest() {
        guest::reset();
        guest::grow(FILES.end as usize);
    }

    #[test]
    fn an_import_lists_the_parts_and_remembers_the_program() {
        new_guest();
        elf(0x8000, 7, 0x20, 0x30);
        assert_eq!(import(0x7000, 0x8000), Ok(()));
        let i = Image::read(0x7000);
        assert_eq!((i.entry, i.elf), (0xD0, 0x8000));
        let [copy, fill] = i.segments[..] else {
            panic!("{i:?}")
        };
        assert_eq!(
            (copy.kind, copy.ls, copy.size, copy.src),
            (1, 0x80, 0x20, 0x8080)
        );
        assert_eq!(
            (fill.kind, fill.ls, fill.size, fill.src),
            (2, 0xA0, 0x10, 0)
        );
    }

    #[test]
    fn what_is_no_program_leaves_an_empty_image() {
        new_guest();
        guest::write(0x7100, &[0xEE; 16]);
        assert_eq!(import(0x7100, 0), Err(EFAULT));
        assert_eq!(guest::read(0x7100, 16), [0; 16]);
        guest::write(0x7100, &[0xEE; 16]);
        assert_eq!(import(0x7100, 0x9000), Err(ENOEXEC));
        assert_eq!(guest::read(0x7100, 16), [0; 16]);
        assert_eq!(import(0, 0x9000), Err(EFAULT));
        // A program that is not there: titles look for one first.
        assert_eq!(open(0x7100, "/app_home/none/such.self"), Ok(()));
        assert_eq!(guest::read(0x7100, 16)[..4], [0, 0, 0, 1]);
        assert_eq!(Image::read(0), Image::default());
        assert_eq!(Image::read(0x7100), Image::default());
    }

    /// The syscall and the library import each went round the same region from its start, so one's
    /// segment table was written over the other's.
    #[test]
    fn every_import_has_a_segment_table_of_its_own() {
        new_guest();
        elf(0x8000, 7, 0x20, 0x20);
        let table = |image| {
            import(image, 0x8000).expect("an ELF");
            guest::r32(image + 8)
        };
        assert_ne!(table(0x7000), table(0x7010));
    }

    /// Every open took new space, and after 8 MB the next one was written over a program that
    /// threads ran from.
    #[test]
    fn a_file_opened_again_is_where_it_was() {
        new_guest();
        let big = |tag| elf(0, tag, 0x3_0000, 0x3_0000);
        let first = place(&big(1));
        for _ in 0..100 {
            assert_eq!(place(&big(1)), first);
        }
        let second = place(&big(2));
        assert_ne!(first, second);
        assert_eq!(guest::read(first, 0x3_0080), big(1));
    }
}

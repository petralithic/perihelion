//! The game's executable: a big-endian 64-bit ELF, parsed here and copied into guest memory.
//!
//! [`Image::parse`] is a pure function of the file's bytes. The parsed image stays for as long
//! as the game runs: threads take their thread-local storage from it, and the memory
//! allocators keep out of its ranges.

use std::ops::Range;
use std::sync::{Mutex, MutexGuard, PoisonError};

/// The main thread's priority when the executable names none.
pub const DEFAULT_PRIORITY: i32 = 1001;

const PT_LOAD: u32 = 1;
const PT_TLS: u32 = 7;
const PT_PROC_PARAM: u32 = 0x6000_0001;
const PT_PROC_PRX_PARAM: u32 = 0x6000_0002;
/// The process parameter block's magic number.
const PROC_PARAM_MAGIC: u32 = 0x13BC_C5F6;
/// Its size: length, magic, version, SDK version, priority, stack size, malloc page size, PPC
/// segment.
const PROC_PARAM_SIZE: usize = 0x20;

/// A loaded segment: `file` bytes at guest address `at`, then zeros up to `size`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Segment {
    pub at: u32,
    pub size: u64,
    pub file: Range<usize>,
}

impl Segment {
    const fn end(&self) -> u64 {
        self.at as u64 + self.size
    }
}

/// The thread-local storage template (`PT_TLS`): `filesz` bytes at `vaddr`, zeros to `memsz`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Tls {
    pub vaddr: u32,
    pub filesz: u32,
    pub memsz: u32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Image {
    /// The entry point's function descriptor.
    pub entry: u32,
    pub segments: Vec<Segment>,
    /// Segments left out, with the reason.
    pub skipped: Vec<String>,
    pub tls: Tls,
    /// The import stubs' parameter block (`PT_PROC_PRX_PARAM`), 0 without one.
    pub prx_param: u32,
    /// The main thread's priority.
    pub priority: i32,
}

/// `N` bytes at `at`, `None` past the end (or for an offset that overflows).
fn bytes<const N: usize>(b: &[u8], at: u64) -> Option<[u8; N]> {
    let at = usize::try_from(at).ok()?;
    b.get(at..at.checked_add(N)?)?.try_into().ok()
}
fn be16(b: &[u8], at: u64) -> Option<u16> {
    bytes(b, at).map(u16::from_be_bytes)
}
fn be32(b: &[u8], at: u64) -> Option<u32> {
    bytes(b, at).map(u32::from_be_bytes)
}
fn be64(b: &[u8], at: u64) -> Option<u64> {
    bytes(b, at).map(u64::from_be_bytes)
}

/// `[offset, offset + size)` as a range of `file`, when it lies inside.
fn file_range(file: &[u8], offset: u64, size: u64) -> Option<Range<usize>> {
    let start = usize::try_from(offset).ok()?;
    let end = start.checked_add(usize::try_from(size).ok()?)?;
    (end <= file.len()).then_some(start..end)
}

/// The priority in a process parameter block, if the block is sound.
fn priority(param: &[u8]) -> Option<i32> {
    let declared = usize::try_from(be32(param, 0)?).ok()?;
    let priority = be32(param, 0x10)?.cast_signed();
    let sound = (PROC_PARAM_SIZE..=param.len()).contains(&declared)
        && be32(param, 4)? == PROC_PARAM_MAGIC
        && (0..=3071).contains(&priority);
    sound.then_some(priority)
}

impl Image {
    /// Parses `file` for a guest space of `vm_size` bytes. A segment that does not fit the file
    /// or the guest space is left out and named in `skipped`.
    ///
    /// # Errors
    /// When `file` is not a big-endian 64-bit ELF.
    pub fn parse(file: &[u8], vm_size: u64) -> Result<Self, &'static str> {
        const NOT_ELF: &str = "not a 64-bit big-endian ELF";
        if file.len() < 64 || !file.starts_with(b"\x7FELF\x02\x02") {
            return Err(NOT_ELF);
        }
        let mut image = Self {
            entry: be64(file, 24).ok_or(NOT_ELF)? as u32,
            segments: Vec::new(),
            skipped: Vec::new(),
            tls: Tls::default(),
            prx_param: 0,
            priority: DEFAULT_PRIORITY,
        };
        let headers = be64(file, 32).ok_or(NOT_ELF)?;
        let stride = u64::from(be16(file, 54).ok_or(NOT_ELF)?);
        for i in 0..be16(file, 56).ok_or(NOT_ELF)? {
            let Some(ph) = headers
                .checked_add(u64::from(i) * stride)
                .and_then(|at| bytes::<56>(file, at))
            else {
                break;
            };
            image.program_header(file, i, &ph, vm_size);
        }
        Ok(image)
    }

    fn program_header(&mut self, file: &[u8], i: u16, ph: &[u8; 56], vm_size: u64) {
        let word = |at| be64(ph, at).unwrap_or(0);
        let (offset, vaddr, filesz, memsz) = (word(8), word(16), word(32), word(40));
        match be32(ph, 0) {
            Some(PT_PROC_PARAM) => {
                if let Some(p) = file_range(file, offset, filesz).and_then(|r| priority(&file[r])) {
                    self.priority = p;
                }
            }
            Some(PT_PROC_PRX_PARAM) => self.prx_param = vaddr as u32,
            Some(PT_TLS) => {
                self.tls = Tls {
                    vaddr: vaddr as u32,
                    filesz: filesz.min(memsz) as u32,
                    memsz: memsz as u32,
                }
            }
            Some(PT_LOAD) if memsz != 0 => {
                let size = memsz.max(filesz);
                match (file_range(file, offset, filesz), vaddr.checked_add(size)) {
                    (Some(file), Some(end)) if end <= vm_size => self.segments.push(Segment {
                        at: vaddr as u32,
                        size,
                        file,
                    }),
                    (None, _) => self.skipped.push(format!(
                        "segment {i}: file range {offset:#X}+{filesz:#X} is outside the ELF ({:#X})",
                        file.len()
                    )),
                    _ => self.skipped.push(format!(
                        "segment {i}: {vaddr:#X}+{size:#X} is outside guest memory ({vm_size:#X})"
                    )),
                }
            }
            _ => {}
        }
    }

    /// Whether `[start, end)` touches a loaded segment.
    #[must_use]
    pub fn overlaps(&self, start: u64, end: u64) -> bool {
        self.segments
            .iter()
            .any(|s| start < s.end() && end > u64::from(s.at))
    }

    /// The end of the last segment `[addr, end)` touches, or `addr` when it touches none: where
    /// an allocator goes on looking.
    #[must_use]
    pub fn past(&self, addr: u64, end: u64) -> u64 {
        self.segments
            .iter()
            .filter(|s| addr < s.end() && u64::from(s.at) < end)
            .map(Segment::end)
            .fold(addr, u64::max)
    }

    /// How far the runtime's structures ([`structures`]) move up to be clear of the segments.
    fn structures_shift(&self) -> u32 {
        let size = STRUCTURES.end - STRUCTURES.start;
        let mut at = STRUCTURES.start;
        loop {
            let past = self.past(at, at + size);
            if past == at {
                return (at - STRUCTURES.start) as u32;
            }
            at = past.next_multiple_of(0x1_0000);
        }
    }
}

/// Where the libraries put what a title's callback reads: past the executables seen so far, and
/// below what lv2 hands out.
const STRUCTURES: std::ops::Range<u64> = 0x024E_0000..0x0253_0000;

static LOADED: Mutex<Option<Image>> = Mutex::new(None);

/// The loaded image, if there is one.
pub fn loaded() -> MutexGuard<'static, Option<Image>> {
    LOADED.lock().unwrap_or_else(PoisonError::into_inner)
}

/// The guest address of the library structure meant for `at`, which is in [`STRUCTURES`]: that
/// address, or as far above it as a larger executable needs.
#[must_use]
pub fn structures(at: u32) -> u32 {
    debug_assert!(STRUCTURES.contains(&u64::from(at)));
    at + loaded().as_ref().map_or(0, Image::structures_shift)
}

/// The end of the guest space the accessors allow.
#[must_use]
pub fn vm_end() -> u64 {
    match crate::vm::size() {
        0 => 1 << 32,
        n => u64::from(n),
    }
}

/// Loads the executable at `path` into guest memory; the entry point's descriptor.
///
/// # Errors
/// When the file cannot be read or is not a PS3 executable.
///
/// # Safety
/// Guest memory is mapped at [`crate::vm::base`] and no guest thread runs.
pub unsafe fn load(path: &std::path::Path) -> Result<u32, String> {
    let file = std::fs::read(path).map_err(|e| format!("cannot open {}: {e}", path.display()))?;
    let image = Image::parse(&file, vm_end())?;
    for why in &image.skipped {
        eprintln!("[ppu] {why}, skipped");
    }
    for s in &image.segments {
        // SAFETY: `parse` kept the segment inside guest memory, which the caller has mapped.
        let to = unsafe {
            std::slice::from_raw_parts_mut(
                crate::vm::base().add(s.at as usize),
                usize::try_from(s.size).map_err(|_| "segment too large")?,
            )
        };
        let (data, bss) = to.split_at_mut(s.file.len());
        data.copy_from_slice(&file[s.file.clone()]);
        bss.fill(0);
    }
    eprintln!(
        "[ppu] loaded {} PT_LOAD segments, entry OPD {:#010X}, main thread priority {}, TLS {:X?}",
        image.segments.len(),
        image.entry,
        image.priority,
        image.tls
    );
    let entry = image.entry;
    *loaded() = Some(image);
    Ok(entry)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An ELF of `(type, offset, vaddr, filesz, memsz)` headers followed by `data` at 0x400.
    fn elf(headers: &[(u32, u64, u64, u64, u64)], data: &[u8]) -> Vec<u8> {
        let mut f = b"\x7FELF\x02\x02\x01".to_vec();
        f.resize(0x400, 0);
        f[24..32].copy_from_slice(&0x1_2340u64.to_be_bytes());
        f[32..40].copy_from_slice(&64u64.to_be_bytes());
        f[54..56].copy_from_slice(&56u16.to_be_bytes());
        f[56..58].copy_from_slice(&(headers.len() as u16).to_be_bytes());
        for (i, &(kind, offset, vaddr, filesz, memsz)) in headers.iter().enumerate() {
            let ph = &mut f[64 + i * 56..][..56];
            ph[..4].copy_from_slice(&kind.to_be_bytes());
            for (at, v) in [(8, offset), (16, vaddr), (32, filesz), (40, memsz)] {
                ph[at..at + 8].copy_from_slice(&v.to_be_bytes());
            }
        }
        f.extend_from_slice(data);
        f
    }

    #[test]
    fn segments_tls_and_imports() {
        let f = elf(
            &[
                (PT_LOAD, 0x400, 0x1_0000, 4, 0x100),
                (PT_LOAD, 0, 0x2_0000, 0, 0),
                (PT_TLS, 0x400, 0x1_0000, 4, 0x20),
                (PT_PROC_PRX_PARAM, 0, 0x1_0040, 0, 0),
            ],
            b"data",
        );
        let i = Image::parse(&f, 1 << 32).unwrap();
        assert_eq!((i.entry, i.prx_param), (0x1_2340, 0x1_0040));
        assert_eq!(
            i.segments,
            [Segment {
                at: 0x1_0000,
                size: 0x100,
                file: 0x400..0x404
            }]
        );
        assert_eq!(
            i.tls,
            Tls {
                vaddr: 0x1_0000,
                filesz: 4,
                memsz: 0x20
            }
        );
        assert_eq!(i.priority, DEFAULT_PRIORITY);
    }

    #[test]
    fn the_main_threads_priority() {
        let sound = |priority: i32| -> Vec<u8> {
            [
                0x20,
                PROC_PARAM_MAGIC,
                1,
                0,
                priority.cast_unsigned(),
                0,
                0,
                0,
            ]
            .iter()
            .flat_map(|w: &u32| w.to_be_bytes())
            .collect()
        };
        let with = |param: &[u8], offset: u64, size: u64| {
            let f = elf(&[(PT_PROC_PARAM, offset, 0, size, size)], param);
            Image::parse(&f, 1 << 32).unwrap().priority
        };
        let of = |param: &[u8]| with(param, 0x400, param.len() as u64);
        for p in [0, 700, 1001, 3071] {
            assert_eq!(of(&sound(p)), p);
        }
        let mut longer = sound(700);
        longer[..4].copy_from_slice(&0x24u32.to_be_bytes());
        assert_eq!(
            of(&longer),
            DEFAULT_PRIORITY,
            "it claims more than there is"
        );
        longer.extend([0; 4]);
        assert_eq!(of(&longer), 700);
        assert_eq!(of(&sound(-1)), DEFAULT_PRIORITY);
        assert_eq!(of(&sound(3072)), DEFAULT_PRIORITY);
        let mut magic = sound(700);
        magic[4] = 0;
        assert_eq!(of(&magic), DEFAULT_PRIORITY);
        assert_eq!(of(&sound(700)[..16]), DEFAULT_PRIORITY);
        assert_eq!(
            with(&sound(700), 0x401, 0x20),
            DEFAULT_PRIORITY,
            "past the file"
        );
        assert_eq!(with(&sound(700), u64::MAX - 15, 0x20), DEFAULT_PRIORITY);
    }

    #[test]
    fn segments_that_do_not_fit_are_left_out() {
        let f = elf(
            &[
                (PT_LOAD, 0x401, 0x1_0000, 4, 4),      // one byte past the file
                (PT_LOAD, u64::MAX, 0x1_0000, 4, 4),   // an offset that overflows
                (PT_LOAD, 0x400, 0xFFF, 4, 2),         // memsz fits, the file's bytes do not
                (PT_LOAD, 0x400, u64::MAX - 1, 4, 4),  // an address that overflows
                (PT_LOAD, 0x400, 0x1_0000_0000, 4, 4), // above 32 bits
                (PT_LOAD, 0x400, 0xFFC, 4, 4),         // the last that fits
            ],
            b"data",
        );
        let i = Image::parse(&f, 0x1000).unwrap();
        assert_eq!(i.skipped.len(), 5, "{:?}", i.skipped);
        assert_eq!(i.segments.len(), 1);
        assert_eq!(i.segments[0].at, 0xFFC);
    }

    #[test]
    fn truncated_and_foreign_files_are_refused() {
        let f = elf(&[], b"");
        assert!(Image::parse(&f[..63], 1 << 32).is_err());
        let mut little = f.clone();
        little[5] = 1;
        assert!(Image::parse(&little, 1 << 32).is_err());
        // Headers that run off the end stop the walk.
        let mut far = f;
        far[56..58].copy_from_slice(&u16::MAX.to_be_bytes());
        assert!(Image::parse(&far, 1 << 32).unwrap().segments.is_empty());
    }

    #[test]
    fn allocators_step_over_the_image() {
        let load = |at, size| (PT_LOAD, 0x400, at, 0, size);
        let f = elf(&[load(0x1000, 0x1000), load(0x1800, 0x1000)], b"");
        let i = Image::parse(&f, 1 << 32).unwrap();
        assert_eq!(i.past(0, 0x1000), 0);
        assert_eq!(i.past(0, 0x1001), 0x2000);
        assert_eq!(i.past(0x1900, 0x1901), 0x2800);
        assert_eq!(i.past(0x2800, 0x9000), 0x2800);
        assert_eq!(i.structures_shift(), 0);
        assert!(i.overlaps(0x27FF, 0x2800) && !i.overlaps(0x2800, 0x2801));
    }

    #[test]
    fn structures_move_past_a_large_image() {
        let load = |at, size| (PT_LOAD, 0x400, at, 0, size);
        for (segments, shift) in [
            (vec![load(0x1_0000, 0x24D_0000)], 0),
            (vec![load(0x1_0000, 0x24D_0001)], 0x1_0000),
            // The move past one segment runs into the next.
            (
                vec![load(0x240_0000, 0x20_0000), load(0x262_0000, 4)],
                0x15_0000,
            ),
        ] {
            let i = Image::parse(&elf(&segments, b""), 1 << 32).unwrap();
            assert_eq!(i.structures_shift(), shift);
        }
    }
}

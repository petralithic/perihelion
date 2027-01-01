//! The lifted SPU programs, found by what their bytes are.
//!
//! Nothing interprets an SPU program that was lifted ahead of time: the port's generated code
//! registers each one under the [`fingerprint`] of its bytes, and whoever is handed a program in
//! guest memory (a task's ELF, a policy module, a job's binary) looks it up here. The SPU ELF
//! format is here too, since a task's program comes as one.
//!
//! Ported from ps3recomp's `runtime/spu/spu_workload.c`, MIT, see CREDITS.md.

use std::collections::BTreeMap;
use std::ffi::{CStr, c_char, c_int};
use std::sync::{Mutex, PoisonError, RwLock};

use super::lifted_thread::SpuFn;
use super::ls::LS_SIZE;

/// A lifted program.
#[derive(Clone, Copy, Debug)]
pub struct Image {
    pub entry: SpuFn,
    /// The number its functions are registered under.
    pub id: c_int,
}

static IMAGES: RwLock<BTreeMap<u64, Image>> = RwLock::new(BTreeMap::new());

/// Registers a program, in place of one with the same fingerprint.
pub fn register(fingerprint: u64, image: Image) {
    IMAGES
        .write()
        .unwrap_or_else(PoisonError::into_inner)
        .insert(fingerprint, image);
}

/// `void spu_workload_register_img(uint64_t fingerprint, void (*entry)(spu_context*), int image_id,
/// const char* name)`: [`register`] for a port's generated C.
///
/// # Safety
/// `entry` is a lifted function and `name` a string or null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn spu_workload_register_img(
    fingerprint: u64,
    entry: Option<SpuFn>,
    image_id: c_int,
    name: *const c_char,
) {
    if let Some(entry) = entry {
        register(
            fingerprint,
            Image {
                entry,
                id: image_id,
            },
        );
    } else {
        let name = if name.is_null() {
            "?".into()
        } else {
            // SAFETY: the caller's contract.
            unsafe { CStr::from_ptr(name) }.to_string_lossy()
        };
        eprintln!("[spu-image] '{name}' (fp=0x{fingerprint:016X}) has no entry: not registered");
    }
}

/// FNV-1a-64 with a start value of its own: what the lifter registers a program under.
#[must_use]
pub fn fingerprint(bytes: impl IntoIterator<Item = u8>) -> u64 {
    bytes.into_iter().fold(1_469_598_103_934_665_603, |h, b| {
        (h ^ u64::from(b)).wrapping_mul(0x100_0000_01B3)
    })
}

/// A hash several times faster than [`fingerprint`], which goes a byte at a time.
fn quick(bytes: &[u8]) -> u64 {
    const PRIME: u64 = 0x100_0000_01B3;
    let mut h: [u64; 4] = [
        0x9E37_79B9_7F4A_7C15,
        0xC2B2_AE3D_27D4_EB4F,
        0x1656_67B1_9E37_79F9,
        0x27D4_EB2F_1656_67C5,
    ];
    let (blocks, rest) = bytes.as_chunks::<32>();
    for b in blocks {
        for (h, w) in h.iter_mut().zip(b.as_chunks::<8>().0) {
            *h = (*h ^ u64::from_le_bytes(*w)).wrapping_mul(PRIME);
            *h ^= *h >> 29;
        }
    }
    let all = h[0] ^ h[1].wrapping_mul(3) ^ h[2].wrapping_mul(5) ^ h[3].wrapping_mul(7);
    rest.iter()
        .fold(all, |r, &b| (r ^ u64::from(b)).wrapping_mul(PRIME))
}

/// [`fingerprint`] of a program, remembered: a title starts the same few many times a frame, and
/// a large one takes a millisecond.
fn remembered(bytes: &[u8]) -> u64 {
    static KNOWN: Mutex<BTreeMap<(usize, u64), u64>> = Mutex::new(BTreeMap::new());
    /// More than any title has programs: past it, something changes in one between its runs.
    const MOST: usize = 1024;
    let known = || KNOWN.lock().unwrap_or_else(PoisonError::into_inner);
    let key = (bytes.len(), quick(bytes));
    if let Some(&fp) = known().get(&key) {
        return fp;
    }
    let fp = fingerprint(bytes.iter().copied());
    let mut known = known();
    if known.len() >= MOST {
        known.clear();
    }
    known.insert(key, fp);
    fp
}

/// The fingerprint of `bytes`, and the program registered under it.
#[must_use]
pub fn find(bytes: &[u8]) -> (u64, Option<Image>) {
    let fp = remembered(bytes);
    let all = IMAGES.read().unwrap_or_else(PoisonError::into_inner);
    (fp, all.get(&fp).copied())
}

/// Reports a program nothing was lifted for, once each. It never runs, and whatever waits for it
/// waits for ever. `SPU_DUMP_MISS=<dir>` writes it out to be lifted; `SPU_MISS_FATAL=1` stops the
/// process, for runs that must not go on without it.
pub fn missing(what: &str, fingerprint: u64, bytes: &[u8], owner: u32) {
    static SEEN: Mutex<Vec<u64>> = Mutex::new(Vec::new());
    {
        let mut seen = SEEN.lock().unwrap_or_else(PoisonError::into_inner);
        if seen.contains(&fingerprint) {
            return;
        }
        seen.push(fingerprint);
    }
    let size = bytes.len();
    eprintln!(
        "[spu-image] ERROR: no lifted program for the {what} at 0x{owner:08X} \
         (fp=0x{fingerprint:016X} size={size}): it will not run, and anything waiting for it \
         stalls. Lift and register it (build-spu-workloads --input). Said once a program."
    );
    if let Some(dir) = std::env::var_os("SPU_DUMP_MISS").filter(|d| !d.is_empty()) {
        let path = std::path::Path::new(&dir).join(format!("spujob_{fingerprint:016X}_{size}.bin"));
        match std::fs::write(&path, bytes) {
            Ok(()) => eprintln!("[spu-image] wrote {}", path.display()),
            Err(e) => eprintln!("[spu-image] {}: {e}", path.display()),
        }
    }
    if std::env::var_os("SPU_MISS_FATAL").is_some_and(|v| v.as_encoded_bytes().starts_with(b"1")) {
        std::process::abort();
    }
}

/// A 32-bit big-endian SPU ELF at the start of some bytes.
#[derive(Clone, Copy, Debug)]
pub struct Elf<'a>(&'a [u8]);

impl<'a> Elf<'a> {
    const HEADER: usize = 0x34;

    #[must_use]
    pub fn new(bytes: &'a [u8]) -> Option<Self> {
        // ELFCLASS32, ELFDATA2MSB.
        (bytes.len() >= Self::HEADER && bytes.starts_with(b"\x7FELF\x01\x02"))
            .then_some(Self(bytes))
    }

    fn u16(self, at: usize) -> usize {
        self.0[at..]
            .first_chunk()
            .map_or(0, |b| usize::from(u16::from_be_bytes(*b)))
    }

    fn table(self, at: usize, each: usize, n: usize) -> impl Iterator<Item = [u32; 8]> {
        let start = u32::from_be_bytes(self.0[at..].first_chunk().copied().unwrap_or_default());
        (0..n).map_while(move |i| {
            let at = (start as usize).checked_add(i * each)?;
            let entry = self.0.get(at..)?.first_chunk::<32>()?;
            let (words, _) = entry.as_chunks::<4>();
            Some(std::array::from_fn(|k| u32::from_be_bytes(words[k])))
        })
    }

    fn segments(self) -> impl Iterator<Item = [u32; 8]> {
        self.table(0x1C, self.u16(0x2A).max(0x20), self.u16(0x2C))
    }

    fn sections(self) -> impl Iterator<Item = [u32; 8]> {
        self.table(0x20, self.u16(0x2E), self.u16(0x30))
    }

    /// The file's size: the end of its section table or of the last thing a header names,
    /// whichever is further. What the lifter takes as the program, so fingerprints agree.
    #[must_use]
    pub fn size(self) -> usize {
        const NOBITS: u32 = 8;
        let start = u32::from_be_bytes(self.0[0x20..].first_chunk().copied().unwrap_or_default());
        let table = u64::from(start) + (self.u16(0x2E) * self.u16(0x30)) as u64;
        let end = |at: u32, size: u32| u64::from(at) + u64::from(size);
        self.segments()
            .map(|s| end(s[1], s[4]))
            .chain(
                self.sections()
                    .filter(|s| s[1] != NOBITS)
                    .map(|s| end(s[4], s[5])),
            )
            .fold(table, u64::max)
            .min(self.0.len() as u64) as usize
    }

    /// Lays the program's segments in local store. False, when one lies outside the store or the
    /// file.
    #[must_use]
    pub fn load(self, ls: &mut [u8; LS_SIZE]) -> bool {
        const LOAD: u32 = 1;
        self.segments().filter(|s| s[0] == LOAD).all(|s| {
            let [_, offset, at, _, file, memory, ..] = s.map(|w| w as usize);
            let from = offset.checked_add(file).and_then(|e| self.0.get(offset..e));
            let to = at
                .checked_add(memory.max(file))
                .and_then(|e| ls.get_mut(at..e));
            let (Some(from), Some(to)) = (from, to) else {
                return false;
            };
            let (data, zero) = to.split_at_mut(file);
            data.copy_from_slice(from);
            zero.fill(0);
            true
        })
    }
}

#[cfg(test)]
pub mod tests {
    use super::*;

    /// An ELF with one segment: `data` at `at`, `memory` bytes long there.
    pub fn elf(at: u32, data: &[u8], memory: u32) -> Vec<u8> {
        let mut f = vec![0; 0x54];
        f[..7].copy_from_slice(b"\x7FELF\x01\x02\x01");
        let mut w32 = |o: usize, v: u32| f[o..o + 4].copy_from_slice(&v.to_be_bytes());
        w32(0x18, at);
        w32(0x1C, 0x34);
        w32(0x28, 0x0034_0020); // header size, segment entry size
        w32(0x2C, 0x0001_0000); // one segment, section entry size
        for (o, v) in [
            (0, 1),
            (4, 0x54),
            (8, at),
            (16, data.len() as u32),
            (20, memory),
        ] {
            w32(0x34 + o, v);
        }
        f.extend_from_slice(data);
        f
    }

    unsafe extern "C-unwind" fn nothing(_: *mut crate::spu::mfc::ctx::SpuCtx) {}

    #[test]
    fn a_program_is_found_by_its_bytes() {
        let a = b"images: a program of more than thirty-two bytes, odd in length";
        let fp = fingerprint(a.iter().copied());
        assert!(find(a).1.is_none());
        register(
            fp,
            Image {
                entry: nothing,
                id: 7,
            },
        );
        assert_eq!((find(a).0, find(a).1.map(|i| i.id)), (fp, Some(7)));
        // A second registration replaces the first, also for a program looked up before.
        register(
            fp,
            Image {
                entry: nothing,
                id: 8,
            },
        );
        assert_eq!(find(a).1.map(|i| i.id), Some(8));
        let mut b = *a;
        b[40] ^= 1;
        assert!(find(&b).1.is_none());
        assert_ne!(find(&b).0, fp);
    }

    #[test]
    fn an_elf_is_sized_and_loaded() {
        let f = elf(0x3000, &[0x5A; 16], 32);
        let mut padded = f.clone();
        padded.resize(4096, 0xEE);
        let e = Elf::new(&padded).expect("an ELF");
        assert_eq!(e.size(), f.len());
        let mut ls = Box::new([0xFF; LS_SIZE]);
        assert!(e.load(&mut ls));
        assert_eq!(ls[0x3000..0x3010], [0x5A; 16]);
        assert_eq!(ls[0x3010..0x3020], [0; 16]);
        assert_eq!((ls[0x2FFF], ls[0x3020]), (0xFF, 0xFF));
        assert!(Elf::new(&f[1..]).is_none());
        assert!(Elf::new(&f[..0x33]).is_none());
    }

    /// More bytes in the file than in memory went past the end of local store.
    #[test]
    fn a_segment_outside_local_store_or_file_is_refused() {
        let mut ls = Box::new([0; LS_SIZE]);
        let end = LS_SIZE as u32;
        for (at, memory) in [(end - 8, 16), (end - 8, 8), (u32::MAX, 16)] {
            let f = elf(at, &[1; 16], memory);
            assert!(!Elf::new(&f).expect("an ELF").load(&mut ls), "{at:#x}");
        }
        let f = elf(0, &[1; 16], 16);
        assert!(!Elf::new(&f[..f.len() - 1]).expect("an ELF").load(&mut ls));
    }
}

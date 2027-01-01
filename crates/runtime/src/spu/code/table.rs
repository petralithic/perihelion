//! Everything registered about lifted code, and which function answers for an address.
//!
//! A [`Builder`] takes the registrations; [`Builder::table`] makes a [`Table`] of them, which
//! never changes, so lookups read it without a lock.

use std::ffi::c_int;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

use super::source::{Source, Sources};
use crate::spu::ls::LS_SIZE;
use crate::spu::run::SpuFn;

/// The local store, as lookups compare it.
pub type Store = [u8; LS_SIZE];

/// A program loaded over a place others use too, told by its contents.
///
/// 16 bytes identify it: its header, or (`anchor`) bytes further in for a module whose header is
/// overwritten once it is loaded.
pub struct Overlay {
    pub image: c_int,
    base: u32,
    anchor: u32,
    bytes: &'static [u8],
    /// Its code runs at any base (`spu_lifter.py --reloc`).
    relocatable: AtomicBool,
    /// Times its loading was logged.
    said: AtomicU32,
}

impl Overlay {
    fn guid(&self) -> &'static [u8; 16] {
        self.bytes[self.anchor as usize..]
            .first_chunk()
            .expect("checked when it was registered")
    }
}

/// When a registered function may answer.
#[derive(Clone, Copy)]
enum Guard {
    /// Always.
    None,
    /// For a policy module: while its first two instructions are these (a job may be loaded over
    /// it).
    Words([u8; 8]),
    /// While the overlay and this function's own code, `len` bytes of it, are in local store.
    Overlay(&'static Overlay, u32),
}

#[derive(Clone, Copy)]
struct Entry {
    addr: u32,
    image: c_int,
    f: SpuFn,
    guard: Guard,
}

/// What must be in local store for an answer to hold.
#[derive(Clone, Copy)]
pub struct Check {
    guid: Option<(u32, &'static [u8; 16])>,
    at: u32,
    code: Code,
}

#[derive(Clone, Copy)]
enum Code {
    Words([u8; 8]),
    Bytes(&'static [u8]),
}

/// Whether two equally long slices are the same. Lookups compare whole function bodies, and the
/// `memcmp` some toolchains link takes a byte at a time.
fn same(a: &[u8], b: &[u8]) -> bool {
    let (a, ar) = a.as_chunks::<32>();
    let (b, br) = b.as_chunks::<32>();
    a.iter().zip(b).all(|(a, b)| a == b) && ar == br
}

impl Check {
    fn guid_there(&self, ls: &Store) -> bool {
        self.guid
            .is_none_or(|(at, guid)| ls[at as usize..].first_chunk() == Some(guid))
    }

    /// Checked where the entry was made to fit the local store.
    fn code_there(&self, ls: &Store) -> bool {
        let q = &ls[self.at as usize..];
        match &self.code {
            Code::Words(w) => q.first_chunk() == Some(w),
            Code::Bytes(b) => q.len() >= b.len() && same(&q[..b.len()], b),
        }
    }

    #[must_use]
    pub fn holds(&self, ls: &Store) -> bool {
        self.guid_there(ls) && self.code_there(ls)
    }
}

/// How long an answer stays right while nothing else is registered.
#[derive(Clone, Copy)]
pub enum Hold {
    Always,
    /// While this is in local store.
    While(Check),
    /// Not at all: something else in local store decided it too.
    Once,
}

/// A function to run, and how far from its lifted address its code is.
#[derive(Clone, Copy)]
pub struct Found {
    pub f: SpuFn,
    pub delta: u32,
    pub hold: Hold,
}

/// What turned entries at an address away for the local store's contents.
#[derive(Clone, Copy, Default)]
struct Turned {
    /// Something other than a missing overlay did.
    other: bool,
    /// Overlays did whose identity would be here,
    guid_at: Option<u32>,
    /// and in more places than one.
    many: bool,
}

impl Turned {
    const fn none(&self) -> bool {
        !self.other && self.guid_at.is_none()
    }

    fn guid(&mut self, at: u32) {
        self.many |= self.guid_at.is_some_and(|g| g != at);
        self.guid_at = Some(at);
    }

    /// Whether the answer behind `check` stands as long as `check` does. While one overlay's
    /// identity is somewhere, no other's can be.
    fn hold(&self, check: Check) -> Hold {
        let only_its_place = match (self.guid_at, check.guid) {
            (None, _) => true,
            (Some(g), Some((at, _))) => !self.many && g == at,
            (Some(_), None) => false,
        };
        if !self.other && only_its_place {
            Hold::While(check)
        } else {
            Hold::Once
        }
    }
}

/// The registrations, in the order they came.
pub(super) struct Builder {
    entries: Vec<Entry>,
    overlays: Vec<&'static Overlay>,
    pub sources: Vec<Source>,
    pub tasks: Tasks,
    /// Entries that switch the guest's stack, with the image each is of.
    pub stack_resets: Vec<(u32, c_int)>,
}

impl Builder {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            entries: Vec::new(),
            overlays: Vec::new(),
            sources: Vec::new(),
            tasks: Tasks {
                entries: Vec::new(),
                elves: Vec::new(),
            },
            stack_resets: Vec::new(),
        }
    }

    pub fn function(&mut self, addr: u32, image: c_int, f: SpuFn) {
        if (addr as usize) < LS_SIZE {
            self.entries.push(Entry {
                addr,
                image,
                f,
                guard: Guard::None,
            });
        }
    }

    /// The functions registered for `image` are an overlay's: `bytes`, loaded at `base`, told by
    /// the 16 bytes at `anchor` in it.
    pub fn overlay(&mut self, image: c_int, base: u32, bytes: Vec<u8>, anchor: u32) {
        let (from, size) = (base as usize, bytes.len());
        if size < anchor as usize + 16 || from + size > LS_SIZE {
            return;
        }
        let bytes = bytes.leak();
        let o: &'static Overlay = Box::leak(Box::new(Overlay {
            image,
            base,
            anchor,
            bytes,
            relocatable: AtomicBool::new(false),
            said: AtomicU32::new(0),
        }));
        self.overlays.push(o);
        let inside =
            |e: &Entry| e.image == image && e.addr >= base && e.addr as usize + 8 <= from + size;
        let mut starts: Vec<u32> = self
            .entries
            .iter()
            .filter(|e| inside(e))
            .map(|e| e.addr)
            .collect();
        starts.sort_unstable();
        for e in self.entries.iter_mut().filter(|e| inside(e)) {
            // Each function runs to the next one, or to the image's end.
            let next = starts.partition_point(|&a| a <= e.addr);
            let end = starts.get(next).map_or(from + size, |&a| a as usize);
            let len = (end - e.addr as usize).clamp(8, 1024);
            e.guard = Guard::Overlay(o, len as u32);
        }
    }

    pub fn relocatable(&self, image: c_int) {
        for o in self.overlays.iter().filter(|o| o.image == image) {
            o.relocatable.store(true, Ordering::Relaxed);
        }
    }

    /// The functions of `image` inside `range` answer for a policy module only while the code in
    /// `ls`, where the module was just loaded, is still there. False when that was known.
    pub fn seal(&mut self, image: c_int, ls: &Store, range: std::ops::Range<u32>) -> bool {
        let mut new = false;
        for e in &mut self.entries {
            if e.image == image
                && e.addr >= range.start
                && e.addr + 8 <= range.end
                && !matches!(e.guard, Guard::Overlay(..))
                && let Some(w) = ls[e.addr as usize..].first_chunk()
            {
                new |= !matches!(e.guard, Guard::Words(old) if old == *w);
                e.guard = Guard::Words(*w);
            }
        }
        new
    }

    #[must_use]
    pub fn table(&self) -> Table {
        // By address, keeping the order of registration: the first match answers.
        let mut entries = self.entries.clone();
        entries.sort_by_key(|e| e.addr);
        let mut starts = vec![0_u32; LS_SIZE / 4 + 1];
        for e in &entries {
            starts[(e.addr >> 2) as usize + 1] += 1;
        }
        let mut n = 0;
        for s in &mut starts {
            n += *s;
            *s = n;
        }
        let mut moving: Vec<([u8; 8], u32)> = self
            .entries
            .iter()
            .rev() // The last registered answers first.
            .filter_map(|e| match e.guard {
                Guard::Overlay(o, _) if o.relocatable.load(Ordering::Relaxed) => {
                    let at = (e.addr - o.base) as usize;
                    Some((*o.bytes[at..].first_chunk()?, e))
                }
                _ => None,
            })
            .map(|(words, e)| {
                let same = |x: &Entry| std::ptr::eq(x.owner(), e.owner()) && x.addr == e.addr;
                let from = starts[(e.addr >> 2) as usize] as usize;
                let i = entries[from..].iter().position(same).expect("sorted from");
                (words, (from + i) as u32)
            })
            .collect();
        moving.sort_by_key(|m| m.0);
        Table {
            entries: entries.into(),
            starts: starts.into(),
            moving: moving.into(),
            sources: Sources::new(&self.sources),
            tasks: self.tasks.clone(),
            stack_resets: self.stack_resets.clone().into(),
        }
    }
}

impl Entry {
    const fn owner(&self) -> *const Overlay {
        match self.guard {
            Guard::Overlay(o, _) => o,
            _ => std::ptr::null(),
        }
    }

    /// The check for this entry with its code at `at`, `None` when it needs none.
    fn check(&self, at: u32) -> Option<Check> {
        match self.guard {
            Guard::None => None,
            Guard::Words(w) => Some(Check {
                guid: None,
                at,
                code: Code::Words(w),
            }),
            Guard::Overlay(o, len) => {
                let from = (self.addr - o.base) as usize;
                Some(Check {
                    guid: Some((
                        o.base.wrapping_add(at.wrapping_sub(self.addr)) + o.anchor,
                        o.guid(),
                    )),
                    at,
                    code: Code::Bytes(&o.bytes[from..from + len as usize]),
                })
            }
        }
    }
}

/// The registrations at one moment.
pub struct Table {
    /// By address, then in the order registered.
    entries: Box<[Entry]>,
    /// The first entry of each word of local store, and the end.
    starts: Box<[u32]>,
    /// The functions of relocatable overlays by their first two instructions.
    moving: Box<[([u8; 8], u32)]>,
    pub sources: Sources,
    pub tasks: Tasks,
    pub stack_resets: Box<[(u32, c_int)]>,
}

/// Whether a function of image `have` answers a context running `want`: 0 is any, for programs of
/// a single image.
const fn answers(want: c_int, have: c_int) -> bool {
    want == 0 || have == 0 || want == have
}

impl Table {
    fn at(&self, addr: u32) -> impl Iterator<Item = &Entry> {
        let i = (addr >> 2) as usize;
        let range = if i < LS_SIZE / 4 {
            self.starts[i] as usize..self.starts[i + 1] as usize
        } else {
            0..0
        };
        self.entries[range].iter().filter(move |e| e.addr == addr)
    }

    /// The function `image` runs at `addr`, whatever is in local store there. An overlay's
    /// functions never answer this.
    #[must_use]
    pub fn lookup(&self, addr: u32, image: c_int) -> Option<SpuFn> {
        let e = self
            .at(addr)
            .find(|e| !matches!(e.guard, Guard::Overlay(..)) && answers(image, e.image))?;
        note_other_image(addr, image, e.image);
        Some(e.f)
    }

    /// The image that registered a function at `addr`, first come.
    #[must_use]
    pub fn image_at(&self, addr: u32) -> Option<c_int> {
        self.at(addr).next().map(|e| e.image)
    }

    /// The function a context of `image` runs at `addr` with this local store.
    #[must_use]
    pub fn checked(&self, ls: &Store, policy: bool, addr: u32, image: c_int) -> Option<Found> {
        let whole = addr as usize + 8 <= LS_SIZE;
        let mut turned = Turned::default();
        for e in self.at(addr) {
            let check = match e.guard {
                Guard::Overlay(..) if !whole => continue,
                Guard::Overlay(..) => e.check(addr),
                _ if !answers(image, e.image) => continue,
                Guard::Words(_) if policy && whole => e.check(addr),
                _ => None,
            };
            let hold = match check {
                // An overlay or a job turned away here may be loaded later.
                None if turned.none() => Hold::Always,
                None => Hold::Once,
                Some(c) if !c.guid_there(ls) => {
                    turned.guid(c.guid.map_or(0, |g| g.0));
                    continue;
                }
                // Not only its start: a job may patch a module after loading it, and a patched
                // body has to be interpreted.
                Some(c) if !c.code_there(ls) => {
                    turned.other = true;
                    continue;
                }
                Some(c) => turned.hold(c),
            };
            if let Guard::Overlay(o, _) = e.guard {
                if o.said.load(Ordering::Relaxed) == 0 && o.said.swap(1, Ordering::Relaxed) == 0 {
                    eprintln!(
                        "[spu-ovl] lifted overlay image {} resident (first hit LS 0x{addr:05X}, ctx img {image})",
                        o.image
                    );
                }
            } else {
                note_other_image(addr, image, e.image);
            }
            return Some(Found {
                f: e.f,
                delta: 0,
                hold,
            });
        }
        if whole && !self.moving.is_empty() {
            return self.moved(ls, addr, turned);
        }
        None
    }

    /// The function of a relocatable overlay loaded somewhere else than it was lifted at.
    fn moved(&self, ls: &Store, addr: u32, mut turned: Turned) -> Option<Found> {
        let words: &[u8; 8] = ls[addr as usize..].first_chunk()?;
        let from = self.moving.partition_point(|m| m.0 < *words);
        for (_, i) in self.moving[from..].iter().take_while(|m| m.0 == *words) {
            let e = &self.entries[*i as usize];
            let Guard::Overlay(o, _) = e.guard else {
                continue;
            };
            let Some(base) = addr.checked_sub(e.addr - o.base) else {
                continue;
            };
            if base as usize + o.bytes.len() > LS_SIZE {
                continue;
            }
            let check = e.check(addr)?;
            let anchor = &o.bytes[o.anchor as usize..];
            let anchor = &anchor[..anchor.len().min(256)];
            if !check.holds(ls) || !same(&ls[(base + o.anchor) as usize..][..anchor.len()], anchor)
            {
                turned.other = true;
                continue;
            }
            if o.said.load(Ordering::Relaxed) < 4 && o.said.fetch_add(1, Ordering::Relaxed) < 4 {
                eprintln!(
                    "[spu-ovl] relocatable image {} at LS 0x{base:05X} (lifted at 0x{:05X}), entry 0x{addr:05X}",
                    o.image, o.base
                );
            }
            return Some(Found {
                f: e.f,
                delta: base.wrapping_sub(o.base),
                hold: if turned.none() {
                    Hold::While(check)
                } else {
                    Hold::Once
                },
            });
        }
        None
    }

    /// Why nothing answered at `addr`: every function registered there, and what of it isn't in
    /// local store.
    #[must_use]
    pub fn explain(&self, ls: &Store, addr: u32) -> String {
        use std::fmt::Write;
        let mut s = String::new();
        for e in self.at(addr) {
            let _ = write!(s, " [img {} ", e.image);
            let _ = match e.check(addr) {
                None => write!(s, "another image's]"),
                Some(c) if !c.guid_there(ls) => write!(s, "not loaded]"),
                Some(c) if !c.code_there(ls) => match c.first_difference(ls) {
                    Some((at, have, want)) => {
                        write!(
                            s,
                            "code differs at +0x{at:X}: {have:08X}, lifted {want:08X}]"
                        )
                    }
                    None => write!(s, "past the local store]"),
                },
                Some(_) => write!(s, "there]"),
            };
        }
        if s.is_empty() {
            s.push_str(" no entry");
        }
        s
    }

    /// The function whose host code holds `at`: the nearest start at or below it.
    #[must_use]
    pub fn function_of(&self, at: usize) -> Option<(c_int, u32, usize)> {
        self.entries
            .iter()
            .map(|e| (e.f as usize, e))
            .filter(|(f, _)| *f <= at)
            .max_by_key(|(f, _)| *f)
            .map(|(f, e)| (e.image, e.addr, at - f))
    }
}

impl Check {
    /// The first word of code that isn't the lifted one: its offset, what is there and what was.
    fn first_difference(&self, ls: &Store) -> Option<(usize, u32, u32)> {
        let want: &[u8] = match &self.code {
            Code::Words(w) => w,
            Code::Bytes(b) => b,
        };
        let have = ls[self.at as usize..].get(..want.len())?;
        let word = |s: &[u8; 4]| u32::from_be_bytes(*s);
        have.as_chunks::<4>()
            .0
            .iter()
            .zip(want.as_chunks::<4>().0)
            .enumerate()
            .find(|(_, (h, w))| h != w)
            .map(|(i, (h, w))| (4 * i, word(h), word(w)))
    }
}

/// Once per address and pair of images: a function of an image registered for any context
/// answered, or answered for a context without an image.
///
/// A job loaded at a base chosen while running, which then misses its own image, can get another
/// program's function at that address this way, and nothing else would say so. It is reported and
/// not refused, since a program of one image runs like this throughout.
fn note_other_image(addr: u32, want: c_int, have: c_int) {
    use std::sync::Mutex;
    static SEEN: Mutex<Vec<(u32, c_int, c_int)>> = Mutex::new(Vec::new());
    if want == have {
        return;
    }
    let mut seen = crate::spurs::lock(&SEEN);
    if seen.len() < 64 && !seen.contains(&(addr, want, have)) {
        seen.push((addr, want, have));
        eprintln!(
            "[spu] CROSS-IMAGE dispatch: LS 0x{addr:05X} requested by image {want}, served by image {have}'s function (0 answers for any image). If this job was loaded at a base chosen while running, it may be the wrong program."
        );
    }
}

/// The tasks of tasksets, which are lifted at the same addresses: which image each is.
#[derive(Clone, Default)]
pub struct Tasks {
    /// By entry point.
    pub entries: Vec<(u32, c_int)>,
    /// By the ELF the taskset's policy module says it loaded, for the policy module of an image.
    pub elves: Vec<(u32, c_int, c_int)>,
}

impl Tasks {
    /// The image of the task the resident policy module (`SpursTasksetContext.taskInfo.elf`) has
    /// loaded.
    #[must_use]
    pub fn loaded(&self, ls: &Store, policy_image: c_int) -> Option<c_int> {
        if self.elves.is_empty() {
            return None;
        }
        let elf = u32::from_be_bytes(*ls[0x2794..].first_chunk()?) & !7;
        self.elves
            .iter()
            .find(|e| e.0 == elf && e.2 == policy_image)
            .map(|e| e.1)
    }

    #[must_use]
    pub fn entered(&self, pc: u32) -> Option<c_int> {
        self.entries.iter().find(|e| e.0 == pc).map(|e| e.1)
    }
}

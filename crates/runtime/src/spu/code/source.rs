//! Code a program streams into local store: what was lifted for it, and what of it a context
//! holds now ([`Region`], `spu_context.resident_code`).
//!
//! A GET from a registered address, or of contents that start with a registered signature, makes
//! that code resident. It either marks the context's one resident overlay, or, when the code's
//! size was given, a region of local store that is its own.

use std::ffi::c_int;

use super::table::Store;
use crate::spu::ls::LS_SIZE;

/// Streamed code in local store (`spu_context.resident_code[]`).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Region {
    pub lsa: u32,
    pub size: u32,
    source_ea: u32,
    /// 0: a free slot.
    pub image: c_int,
    verified: c_int,
    source: c_int,
    /// Where its code was lifted, when that can run anywhere; 0: where it is.
    pub lifted_at: u32,
}

/// [`Region::verified`], as `spu_context.h` has it.
const UNCHECKED: c_int = 0;
const PENDING: c_int = 1;
const VERIFIED: c_int = 2;
const REJECTED: c_int = 3;

/// How a source is recognized.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Key {
    /// The guest address it is read from.
    Address(u32),
    /// Its first 16 bytes, for code copied around in memory first. Only transfers of 512 bytes
    /// or more are looked at.
    Signature([u8; 16]),
}

/// The code a source was lifted from: where it goes, and its bytes there.
#[derive(Clone)]
pub struct Exact {
    pub lsa: u32,
    pub parts: Vec<(u32, Box<[u8]>)>,
}

#[derive(Clone)]
pub struct Source {
    pub key: Key,
    pub image: c_int,
    /// Its size, when it is to be a region.
    pub span: u32,
    pub exact: Option<Exact>,
    pub lifted_at: u32,
}

impl Source {
    #[must_use]
    pub const fn new(key: Key, image: c_int, span: u32) -> Self {
        Self {
            key,
            image,
            span,
            exact: None,
            lifted_at: 0,
        }
    }
}

const SIGNED_SIZE: u32 = 512;

/// The registered sources, found by address or signature.
pub struct Sources {
    all: Box<[Source]>,
    /// Sorted, with where each is in `all`.
    addresses: Box<[(u32, u32)]>,
    signatures: Box<[u32]>,
}

impl Sources {
    pub(super) fn new(all: &[Source]) -> Self {
        let mut addresses = Vec::new();
        let mut signatures = Vec::new();
        for (i, s) in (0..).zip(all) {
            match s.key {
                Key::Address(ea) => addresses.push((ea, i)),
                Key::Signature(_) => signatures.push(i),
            }
        }
        addresses.sort_unstable();
        Self {
            all: all.into(),
            addresses: addresses.into(),
            signatures: signatures.into(),
        }
    }

    pub const fn is_empty(&self) -> bool {
        self.all.is_empty()
    }

    /// The sources a transfer from `ea` that starts with `head` may be, first registered first.
    fn matching(&self, ea: u32, head: Option<[u8; 16]>) -> impl Iterator<Item = (usize, &Source)> {
        let from = self.addresses.partition_point(|a| a.0 < ea);
        let mut by_address = self.addresses[from..]
            .iter()
            .take_while(move |a| a.0 == ea)
            .map(|a| a.1)
            .peekable();
        let signed = if head.is_some() {
            &*self.signatures
        } else {
            &[]
        };
        let mut by_signature = signed
            .iter()
            .copied()
            .filter(move |&i| head.is_some_and(|h| self.all[i as usize].key == Key::Signature(h)))
            .peekable();
        std::iter::from_fn(move || {
            let i = match (by_address.peek(), by_signature.peek()) {
                (Some(a), Some(s)) if a > s => by_signature.next(),
                (Some(_), _) => by_address.next(),
                (None, _) => by_signature.next(),
            }? as usize;
            Some((i, &self.all[i]))
        })
    }

    /// The image whose signature `head` is.
    #[must_use]
    pub fn signed(&self, head: [u8; 16]) -> Option<c_int> {
        self.signatures
            .iter()
            .map(|&i| &self.all[i as usize])
            .find(|s| s.key == Key::Signature(head))
            .map(|s| s.image)
    }

    fn exact(&self, r: &Region) -> Option<&Exact> {
        self.all
            .get(usize::try_from(r.source).ok()?)?
            .exact
            .as_ref()
    }
}

impl Region {
    #[must_use]
    pub const fn holds(&self, lsa: u32) -> bool {
        self.image != 0 && lsa.wrapping_sub(self.lsa) < self.size
    }

    /// Whether what is there is the code that was lifted: compared once per load, at the first
    /// branch into it. True for a region registered without its code.
    pub fn verify(&mut self, sources: &Sources, ls: &Store) -> bool {
        if self.verified == PENDING {
            let there = sources.exact(self).is_some_and(|x| {
                x.parts
                    .iter()
                    .all(|(at, b)| ls[*at as usize..][..b.len()] == **b)
            });
            self.verified = if there { VERIFIED } else { REJECTED };
        }
        self.verified != REJECTED
    }
}

/// What a context holds of the streamed code.
pub(super) struct Held<'a> {
    pub ls: &'a Store,
    pub regions: &'a mut [Region; 4],
    /// The resident overlay's image, 0 without one.
    pub overlay: &'a mut c_int,
}

/// After a GET of `size` bytes from `ea` to `lsa`: updates what `c` holds. Whether a region
/// changed.
pub(super) fn loaded(sources: &Sources, c: &mut Held<'_>, ea: u32, lsa: u32, size: u32) -> bool {
    let mut changed = false;
    for r in c.regions.iter_mut().filter(|r| r.image != 0) {
        if lsa >= r.lsa + r.size || lsa + size <= r.lsa {
            continue;
        }
        if lsa < r.lsa || ea != r.source_ea.wrapping_add(lsa - r.lsa) {
            r.image = 0;
            changed = true;
        } else if r.verified != UNCHECKED {
            // More of the same code.
            r.verified = PENDING;
            changed = true;
        }
    }
    let head = if size >= SIGNED_SIZE && !sources.signatures.is_empty() {
        c.ls[lsa as usize..].first_chunk().copied()
    } else {
        None
    };
    for (i, s) in sources.matching(ea, head) {
        if s.span == 0 {
            if *c.overlay != s.image {
                *c.overlay = s.image;
                note_overlay(s, ea, lsa, size);
            }
            break;
        }
        if lsa as usize + s.span as usize > LS_SIZE {
            break;
        }
        if s.exact.as_ref().is_some_and(|x| x.lsa != lsa) {
            continue;
        }
        // Code that can run anywhere takes the place of its last copy: each load is somewhere
        // new, and the old ones would fill the slots.
        let slot = c
            .regions
            .iter_mut()
            .find(|r| r.image == 0 || r.lsa == lsa || (s.lifted_at != 0 && r.image == s.image));
        let Some(r) = slot else {
            eprintln!("[spu-ovl] no free resident code span for image {}", s.image);
            break;
        };
        *r = Region {
            lsa,
            size: s.span,
            source_ea: ea,
            image: s.image,
            verified: if s.exact.is_some() {
                PENDING
            } else {
                UNCHECKED
            },
            source: i as c_int,
            lifted_at: s.lifted_at,
        };
        changed = true;
        break;
    }
    changed
}

#[cold]
fn note_overlay(s: &Source, ea: u32, lsa: u32, size: u32) {
    static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    if crate::spurs::first(&N, 32) {
        eprintln!(
            "[spu-ovl] streamed overlay src=0x{ea:08X} -> LS 0x{lsa:05X} size={size} -> resident ovl image {}{}",
            s.image,
            if matches!(s.key, Key::Signature(_)) {
                " (sig match)"
            } else {
                ""
            }
        );
    }
}

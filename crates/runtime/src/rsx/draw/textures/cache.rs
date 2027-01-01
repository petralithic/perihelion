//! The textures there are images of.
//!
//! A texture is looked at once a frame, at its first lookup. With a write watch that is a question
//! to the watch; without one a hash of a sample of its bytes, and of all of them every few frames.
//! When they changed its image takes the new bytes.

use std::collections::{HashMap, VecDeque};
use std::hash::{BuildHasherDefault, Hasher};

use super::ask::{Ask, Id};
use super::config::Config;
use super::pack::{self, Answer, NoPack, Pack, Wanted};
use super::source::{self, Place};
use super::upload::{self, Quality, Staging};
use crate::rsx::be_proxy::backend::Backend;
use crate::rsx::draw::diag::{self, counts::count, hitch::ticks};
use crate::rsx::draw::geometry::guest::Host;
use crate::rsx::draw::geometry::streams::{Range, mix};
use crate::rsx::draw::hash;
use crate::rsx::draw::texels::Extent;
use crate::rsx::rt;
use crate::rsx::texture::sparse_hash;
use crate::rsx::writewatch::rsx_ww_poll;

/// Without a watch: up to this many bytes are all hashed in every frame, and more of them every
/// [`HASH_EVERY`] frames.
const SMALL: u32 = 16 << 10;
const HASH_EVERY: u32 = 8;
/// One in this many textures the watch saw no write to is hashed anyway, at most [`SPOTS`] a frame.
const SPOT_EVERY: u32 = 512;
const SPOTS: u32 = 32;
/// An image that could not be made is tried again after this many frames, and twice as long after
/// each further failure, up to [`MOST_FAILS`]. At most [`RETRIES`] are tried a frame: a failed
/// allocation waits for the GPU.
const RETRY_AFTER: u32 = 30;
const MOST_FAILS: u32 = 7;
const RETRIES: u32 = 4;
/// An image that has lived this many frames was made: the backend tells of a failure within a few.
const LIVED: u32 = 60;

#[derive(Default)]
struct Mixed(u64);

impl Hasher for Mixed {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.write_u64(b.into());
        }
    }
    fn write_u64(&mut self, word: u64) {
        self.0 = mix(self.0, word, 0);
    }
}

type Map<K, V> = HashMap<K, V, BuildHasherDefault<Mixed>>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Origin {
    Guest(Quality),
    Pack,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Image {
    handle: u32,
    origin: Origin,
}

struct Entry {
    id: Id,
    /// The level count as the registers had it.
    levels: u32,
    /// Its bytes as the RSX sees them, which is what the budget counts.
    len: u32,
    place: Place,
    /// `Host::arrangement` when `place` was worked out.
    arrangement: u32,

    image: Option<Image>,
    /// What the image shows: the hash of the bytes, and how they were read ([`Place::reading`]).
    hash: u64,
    reading: u64,
    /// The hash of the sample when it was last looked at.
    sparse: u64,
    /// The watch's epoch then.
    epoch: Option<u32>,
    /// It lies elsewhere than when it was last looked at, so only a hash of all bytes will do.
    moved: bool,
    /// The bytes changed, but the image could not be made anew.
    stale: bool,

    /// The pack's image of these bytes could not be made.
    refused: bool,
    /// The key the C had, if that was another.
    old_key: Option<u64>,
    /// Its place in the queue for the pack's image.
    waits: Option<u64>,

    /// Images in a row that could not be made.
    fails: u32,
    /// The frame an image was last made or tried in. Frames wrap, so only distances mean anything.
    tried: u32,
    /// The frame it was last looked at in.
    checked: Option<u32>,
    /// The frame all its bytes were last hashed in.
    hashed: u32,
    /// The frame of its last lookup.
    used: u32,
    /// The number of its last lookup.
    serial: u64,
}

impl Entry {
    const fn failed(&mut self, frame: u32) {
        if self.fails < MOST_FAILS {
            self.fails += 1;
        }
        self.tried = frame;
    }

    const fn waited(&self, frame: u32) -> bool {
        frame.wrapping_sub(self.tried) >= RETRY_AFTER << self.fails.saturating_sub(1)
    }

    fn locate<H: Host>(&mut self, host: &H) {
        let arrangement = host.arrangement();
        if arrangement != self.arrangement {
            let place = Place::of(host, self.id.range());
            self.moved |= place != self.place;
            self.place = place;
            self.arrangement = arrangement;
        }
    }
}

/// What images are made with, and what is known of them by handle.
struct Maker<P> {
    pack: P,
    staging: Staging,
    /// For bytes that cannot be read in place.
    room: Vec<u8>,
    /// The hash of the bytes of each image, for an observer of draws.
    names: Map<u32, u64>,
    /// The textures the pack is still loading, and the ticket each has. An entry with another
    /// ticket, or none, has left the queue.
    waiting: VecDeque<(Id, u64)>,
    tickets: u64,
}

impl<P: Pack> Maker<P> {
    /// The hash of the texture's bytes, None when they are not mapped. Unless it must be `sure`,
    /// it is the image's when a sample says so.
    fn hash<H: Host>(
        &mut self,
        host: &H,
        e: &mut Entry,
        frame: u32,
        watched: bool,
        sure: bool,
    ) -> Option<u64> {
        let bytes = source::stored(host, e.place.stored, &mut self.room)?;
        if !watched {
            let sparse = sparse_hash(bytes);
            let same = sparse == std::mem::replace(&mut e.sparse, sparse);
            let due = frame.wrapping_sub(e.hashed) >= HASH_EVERY;
            // As the RSX sees it: a tile stores a small texture in more bytes.
            if same && !sure && !due && e.len > SMALL {
                return Some(e.hash);
            }
        }
        e.hashed = frame;
        Some(hashed(bytes))
    }

    /// An image of the texture as it is now, whose bytes' hash is `hash`: the pack's, else its own,
    /// for which `into` can be used again.
    fn make<H: Host>(
        &mut self,
        be: &Backend,
        host: &H,
        e: &mut Entry,
        hash: u64,
        quality: Quality,
        into: Option<u32>,
    ) -> Option<Image> {
        let mut later = false;
        let flat = e.id.extent == Extent::Flat;
        let wanted = Wanted {
            key: hash,
            id: &e.id,
            levels: e.levels,
        };
        if flat
            && self.pack.dumps()
            && let Some(bytes) = source::ordered(host, e.id.range(), &mut self.room)
        {
            self.pack.dump(&wanted, bytes);
        }
        if flat && !e.refused && self.pack.asks() {
            e.old_key = source::old_key(host, &e.place);
            match pack::find(&mut self.pack, be, wanted, e.old_key) {
                Answer::Nothing => {}
                Answer::Later => later = true,
                Answer::Image(handle) => {
                    e.waits = None;
                    self.names.insert(handle, hash);
                    return Some(Image {
                        handle,
                        origin: Origin::Pack,
                    });
                }
            }
        }
        if !later {
            e.waits = None;
        } else if e.waits.is_none() {
            self.tickets += 1;
            e.waits = Some(self.tickets);
            self.waiting.push_back((e.id, self.tickets));
        }
        let src = source::ordered(host, e.id.range(), &mut self.room)?;
        let handle = upload::image(be, &e.id, src, quality, into, &mut self.staging)?;
        self.names.insert(handle, hash);
        if flat && rt::enabled() {
            self.note(handle, &e.id, hash);
        }
        Some(Image {
            handle,
            origin: Origin::Guest(quality),
        })
    }

    /// Tells the ray tracing's material table of a 2D image just uploaded.
    fn note(&self, handle: u32, id: &Id, hash: u64) {
        let Some(last) = self.staging.last() else {
            return;
        };
        // SAFETY: `last.bytes` holds the rows.
        unsafe {
            rt::material::ph_rt_tex_note(
                handle,
                hash,
                id.format,
                id.w,
                id.h,
                last.format as u32,
                last.bytes.as_ptr(),
                last.w,
                last.row_bytes,
                last.rows,
            );
        }
    }

    /// Lets an image go, and all that is known by its handle.
    fn release(&mut self, be: &Backend, image: Image) {
        if image.origin == Origin::Pack {
            self.pack.released(be, image.handle);
        }
        self.names.remove(&image.handle);
        rt::material::forget(image.handle);
        if let Some(release) = be.texture_release {
            // SAFETY: the live backend's function with its own `user`, and a handle it gave.
            unsafe { release(be.user, image.handle) };
        }
    }
}

/// [`source::key`] of bytes at hand, counted.
fn hashed(bytes: &[u8]) -> u64 {
    let from = ticks();
    let hash = hash::content(bytes, hash::TEXTURE_SEED);
    count!(tex_hash_ticks, ticks().wrapping_sub(from));
    count!(tex_hash_bytes, bytes.len() as u64);
    count!(tex_hashes);
    hash
}

fn failed(be: &Backend, image: Image) -> bool {
    be.texture_failed
        // SAFETY: the live backend's function with its own `user`, and a handle it gave.
        .is_some_and(|failed| unsafe { failed(be.user, image.handle) } != 0)
}

/// Something done a few times a frame.
#[derive(Default)]
struct Ration {
    frame: u32,
    taken: u32,
}

impl Ration {
    const fn take(&mut self, frame: u32, most: u32) -> bool {
        if self.frame != frame {
            *self = Self { frame, taken: 0 };
        }
        let left = self.taken < most;
        if left {
            self.taken += 1;
        }
        left
    }
}

/// Textures that were let go, by a hash of what they are, to tell how many come back.
struct Gone(Box<[u32]>);

impl Default for Gone {
    fn default() -> Self {
        Self(vec![0; 8192].into())
    }
}

impl Gone {
    fn at(&mut self, id: &Id) -> (&mut u32, u32) {
        let mut h = Mixed::default();
        std::hash::Hash::hash(id, &mut h);
        let name = h.finish() as u32 | 1;
        let at = (h.finish() >> 32) as usize % self.0.len();
        (&mut self.0[at], name)
    }

    fn note(&mut self, id: &Id) {
        let (place, name) = self.at(id);
        *place = name;
    }

    /// Whether it was let go before; forgets it.
    fn back(&mut self, id: &Id) -> bool {
        let (place, name) = self.at(id);
        let there = *place == name;
        if there {
            *place = 0;
        }
        there
    }
}

/// The 4 KB pages of both locations that a texture was ever in, 256 MB of each: whether a copy can
/// have changed one. A shader's constants are such copies, thousands a frame, and are in none.
struct Pages(Box<[u64]>);

impl Default for Pages {
    fn default() -> Self {
        Self(vec![0; (2 << 16) / 64].into())
    }
}

impl Pages {
    fn of(r: Range) -> impl Iterator<Item = (usize, u64)> {
        let (first, last) = (r.offset >> 12, r.offset.saturating_add(r.len - 1) >> 12);
        (first..=last).map(move |p| {
            let bit = ((r.location & 1) << 16 | p & 0xFFFF) as usize;
            (bit / 64, 1 << (bit % 64))
        })
    }

    fn mark(&mut self, r: Range) {
        Self::of(r).for_each(|(word, bit)| self.0[word] |= bit);
    }

    fn any(&self, r: Range) -> bool {
        Self::of(r).any(|(word, bit)| self.0[word] & bit != 0)
    }
}

/// One past its last byte.
fn end(r: Range) -> u64 {
    u64::from(r.offset) + u64::from(r.len)
}

/// Makes `last` both, when they touch.
fn joined(last: &mut Range, r: Range) -> bool {
    let touch = last.location == r.location
        && u64::from(r.offset) <= end(*last)
        && u64::from(last.offset) <= end(r);
    if touch {
        let to = end(r).max(end(*last));
        last.offset = last.offset.min(r.offset);
        last.len = (to - u64::from(last.offset)) as u32;
    }
    touch
}

/// What a unit binds.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Bound {
    /// The backend's image, 0 for none.
    pub handle: u32,
    /// An image bound earlier may be gone or another now, so units resolve anew. A texture that is
    /// only new changes nothing for the others.
    pub rebind: bool,
}

/// Since the start.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Totals {
    /// Textures decoded, or taken from the pack, and their guest bytes.
    pub uploads: u64,
    pub upload_bytes: u64,
    pub evicted: u64,
    /// Those that were evicted and then asked for again.
    pub remade: u64,
}

/// All textures. They are images of one backend, so [`Self::clear`] comes before the end of either.
///
/// `frame` in every call is the frame being drawn, and may wrap.
pub struct Textures<P = NoPack> {
    pub config: Config,
    maker: Maker<P>,
    entries: Vec<Entry>,
    index: Map<Id, usize>,
    /// The guest bytes of those with an image.
    held: u64,
    serial: u64,
    /// The frame in which all entries were found to be in use.
    full: Option<u32>,
    retries: Ration,
    skips: u32,
    spots: Ration,
    gone: Gone,
    pages: Pages,
    /// What the 2D and copy engines wrote over textures since the last lookup.
    copied: Vec<Range>,
    totals: Totals,
}

impl<P: Pack> Textures<P> {
    #[must_use]
    pub fn new(config: Config, pack: P) -> Self {
        Self {
            config,
            maker: Maker {
                pack,
                staging: Staging::default(),
                room: Vec::new(),
                names: Map::default(),
                waiting: VecDeque::new(),
                tickets: 0,
            },
            entries: Vec::new(),
            index: Map::default(),
            held: 0,
            serial: 0,
            full: None,
            retries: Ration::default(),
            skips: 0,
            spots: Ration::default(),
            gone: Gone::default(),
            pages: Pages::default(),
            copied: Vec::new(),
            totals: Totals::default(),
        }
    }

    pub const fn pack(&mut self) -> &mut P {
        &mut self.maker.pack
    }

    /// How many there are, and the guest bytes of those with an image.
    #[must_use]
    pub const fn held(&self) -> (usize, u64) {
        (self.entries.len(), self.held)
    }

    #[must_use]
    pub const fn totals(&self) -> Totals {
        self.totals
    }

    /// The hash of the bytes the image `handle` shows, 0 when it is none of these.
    #[must_use]
    pub fn name(&self, handle: u32) -> u64 {
        self.maker.names.get(&handle).copied().unwrap_or(0)
    }

    /// The image of a texture, as its bytes are in this frame.
    pub fn get<H: Host>(&mut self, ask: &Ask, frame: u32, host: &H, be: &Backend) -> Bound {
        count!(tex_lookups);
        if !self.copied.is_empty() {
            self.look_again();
        }
        let (slot, rebind) = if let Some(&slot) = self.index.get(&ask.id) {
            (slot, self.renew(slot, false, frame, host, be))
        } else {
            let Some(got) = self.add(ask, frame, host, be) else {
                return Bound::default();
            };
            got
        };
        self.serial += 1;
        let e = &mut self.entries[slot];
        (e.serial, e.used) = (self.serial, frame);
        Bound {
            handle: e.image.map_or(0, |i| i.handle),
            rebind,
        }
    }

    /// The 2D or the copy engine wrote `r`, in order with the draws: those after it see it, also
    /// where one before it in the frame used what was there. Whether a texture may be in it, so
    /// that units have to ask again.
    ///
    /// What the title writes itself is looked at once a frame: it has to wait for the draws before.
    pub fn copied(&mut self, r: Range) -> bool {
        let any = r.sound() && self.pages.any(r);
        if any && !self.copied.last_mut().is_some_and(|last| joined(last, r)) {
            self.copied.push(r);
        }
        any
    }

    /// The textures that copies wrote over are looked at anew, all their bytes.
    fn look_again(&mut self) {
        let mut ranges = std::mem::take(&mut self.copied);
        ranges.sort_unstable_by_key(|r| (r.location, r.offset));
        ranges.dedup_by(|r, last| joined(last, *r));
        for e in &mut self.entries {
            let (location, start) = (e.id.location, u64::from(e.id.offset));
            let i = ranges.partition_point(|r| (r.location, end(*r)) <= (location, start));
            let over = |r: &Range| {
                r.location == location && u64::from(r.offset) < start + u64::from(e.len)
            };
            if ranges.get(i).is_some_and(over) {
                (e.checked, e.moved) = (None, true);
            }
        }
        ranges.clear();
        self.copied = ranges;
    }

    /// A texture not seen before: its slot, and whether another had to go. None when it is of no
    /// size, or all others are in use.
    fn add<H: Host>(
        &mut self,
        ask: &Ask,
        frame: u32,
        host: &H,
        be: &Backend,
    ) -> Option<(usize, bool)> {
        let range = ask.id.range();
        if !range.sound() || self.full == Some(frame) {
            return None;
        }
        let evict = self.entries.len() >= self.config.limits.entries;
        if evict {
            // One this frame used may be in the draw that is being put together.
            let free = self.entries.iter().filter(|e| e.used != frame);
            let Some(oldest) = free.min_by_key(|e| e.serial).map(|e| e.id) else {
                self.full = Some(frame);
                return None;
            };
            self.remove(&oldest, be);
        }
        if self.gone.back(&ask.id) {
            self.totals.remade += 1;
        }
        self.pages.mark(range);
        let slot = self.entries.len();
        self.entries.push(Entry {
            id: ask.id,
            levels: ask.levels,
            len: range.len,
            place: Place::of(host, range),
            arrangement: host.arrangement(),
            image: None,
            hash: 0,
            reading: 0,
            sparse: 0,
            epoch: None,
            moved: false,
            stale: false,
            refused: false,
            old_key: None,
            waits: None,
            fails: 0,
            tried: frame,
            checked: None,
            hashed: frame,
            used: frame,
            serial: 0,
        });
        self.index.insert(ask.id, slot);
        self.renew(slot, true, frame, host, be);
        // A scene's textures come in one frame; their full hashes are spread over the next ones.
        self.entries[slot].hashed = frame.wrapping_sub(slot as u32 % HASH_EVERY);
        Some((slot, evict))
    }

    /// Looks at a texture, once a frame. Whether its image is gone or another.
    fn renew<H: Host>(
        &mut self,
        slot: usize,
        new: bool,
        frame: u32,
        host: &H,
        be: &Backend,
    ) -> bool {
        let Self {
            config,
            maker,
            entries,
            held,
            retries,
            totals,
            ..
        } = self;
        let e = &mut entries[slot];
        let mut rebind = false;
        let mut now = new;
        if let Some(image) = e.image.filter(|&i| failed(be, i)) {
            maker.release(be, image);
            e.image = None;
            rebind = true;
            *held -= u64::from(e.len);
            say_failed(&e.id, image.origin);
            if image.origin == Origin::Pack {
                // The guest's own instead, at once.
                e.refused = true;
                now = true;
            } else {
                e.failed(frame);
            }
        }
        if e.image.is_some() {
            if e.checked == Some(frame) {
                return false;
            }
            if !e.stale && e.fails > 0 && frame.wrapping_sub(e.tried) >= LIVED {
                e.fails = 0;
            }
        }
        e.locate(host);
        // There is nothing to compare, only an image to make.
        let make = e.image.is_none() || e.stale;
        if make && !now && !e.moved && !(e.waited(frame) && retries.take(frame, RETRIES)) {
            return rebind;
        }
        e.checked = Some(frame);
        // Before the bytes are read: a write from here on is seen by the next look.
        let epoch = host.epoch();
        let since = epoch.and(e.epoch).filter(|_| !make && !e.moved);
        if since.is_some_and(|since| source::unwritten(host, &e.place, since)) {
            count!(tex_unwritten);
            self.skips = self.skips.wrapping_add(1);
            let spot = self.skips.is_multiple_of(SPOT_EVERY) && self.spots.take(frame, SPOTS);
            if !(spot || diag::on(diag::flag::VERIFY_TEX)) {
                return false;
            }
            let hash = source::key(host, &e.place, &mut maker.room);
            if hash.is_none_or(|h| h == e.hash) {
                return false;
            }
            if diag::verify_say(1) {
                // A write since the last poll is no miss: the next one would have told.
                rsx_ww_poll();
                let late = since.is_some_and(|since| !source::unwritten(host, &e.place, since));
                let seen = if late {
                    "after the last poll"
                } else {
                    "with no write seen"
                };
                let Id {
                    location,
                    offset,
                    w,
                    h,
                    format,
                    ..
                } = e.id;
                eprintln!(
                    "[verify] texture {location}:0x{offset:08X} {w}x{h} fmt 0x{format:02X} \
                     changed {seen} (frame {frame}, epoch {since:?})"
                );
            }
        }
        let sure = make || e.moved || config.hash_all;
        let Some(hash) = maker.hash(host, e, frame, epoch.is_some(), sure) else {
            // Not mapped: what was last seen stays.
            e.tried = frame;
            e.moved &= e.image.is_some();
            return rebind;
        };
        (e.epoch, e.moved) = (epoch, false);
        if !make && hash == e.hash && e.place.reading() == e.reading {
            return false;
        }
        if hash != e.hash {
            e.refused = false;
        }
        let quality = config.quality;
        // Draws of this frame that sample it may still wait to be sent.
        let into = e
            .image
            .filter(|i| i.origin == Origin::Guest(quality) && (new || e.used != frame));
        let from = ticks();
        let made = maker.make(be, host, e, hash, quality, into.map(|i| i.handle));
        count!(tex_upload_ticks, ticks().wrapping_sub(from));
        count!(tex_uploads);
        let Some(image) = made else {
            e.stale = e.image.is_some();
            e.failed(frame);
            return rebind;
        };
        totals.uploads += 1;
        totals.upload_bytes += u64::from(e.len);
        match e.image {
            None => *held += u64::from(e.len),
            Some(old) if old.handle != image.handle => maker.release(be, old),
            Some(_) => {}
        }
        if e.image != Some(image) {
            // Of a new texture no unit has the 0 it had before.
            (e.tried, rebind) = (frame, !new);
        }
        if !new && diag::on(diag::flag::VERIFY_TEX) {
            let Id {
                location,
                offset,
                w,
                h,
                format,
                ..
            } = e.id;
            eprintln!(
                "[verify] texture {location}:0x{offset:08X} {w}x{h} fmt 0x{format:02X} made again: \
                 {:016X} -> {hash:016X} (frame {frame}, epoch {since:?} -> {epoch:?})",
                e.hash
            );
        }
        // Written while it was read, the image is of other bytes than the hash, and stays so when
        // the game puts back those it was of.
        let torn = source::key(host, &e.place, &mut maker.room) != Some(hash);
        if torn && diag::on(diag::flag::VERIFY_TEX) {
            eprintln!("[verify] it was written while it was made: once more in the next frame");
        }
        e.image = Some(image);
        (e.hash, e.moved) = if torn { (!hash, true) } else { (hash, false) };
        (e.reading, e.stale) = (e.place.reading(), false);
        rebind
    }

    /// Asks the pack again for what it was still loading, at most `most` textures in turn. Whether
    /// an image is another now.
    pub fn poll(&mut self, frame: u32, most: usize, be: &Backend) -> bool {
        let Self {
            maker,
            entries,
            index,
            ..
        } = self;
        let live = |entries: &[Entry], &(id, ticket): &(Id, u64)| {
            let slot = *index.get(&id)?;
            (entries[slot].waits == Some(ticket)).then_some(slot)
        };
        if maker.waiting.len() > 2 * entries.len() {
            maker.waiting.retain(|w| live(entries, w).is_some());
        }
        let (mut asked, mut rebind) = (0, false);
        for _ in 0..maker.waiting.len() {
            if asked == most || !maker.pack.asks() {
                break;
            }
            let Some(first) = maker.waiting.pop_front() else {
                break;
            };
            let Some(slot) = live(entries, &first) else {
                continue;
            };
            let e = &mut entries[slot];
            let Some(old) = e.image else {
                // The next try to make one asks the pack first.
                e.waits = None;
                continue;
            };
            asked += 1;
            let wanted = Wanted {
                key: e.hash,
                id: &e.id,
                levels: e.levels,
            };
            match pack::find(&mut maker.pack, be, wanted, e.old_key) {
                Answer::Later => maker.waiting.push_back(first),
                Answer::Nothing => e.waits = None,
                Answer::Image(handle) => {
                    maker.release(be, old);
                    maker.names.insert(handle, e.hash);
                    e.image = Some(Image {
                        handle,
                        origin: Origin::Pack,
                    });
                    (e.waits, e.tried) = (None, frame);
                    rebind = true;
                }
            }
        }
        rebind
    }

    /// At the end of `frame`: over the budget or the count, lets those go that were not used for
    /// longest, but none this frame used. After running `out_of_memory` it keeps three quarters of
    /// what it has or may have. Whether any went.
    pub fn trim(&mut self, frame: u32, out_of_memory: bool, be: &Backend) -> bool {
        let limits = self.config.limits;
        if self.held <= limits.bytes && self.entries.len() <= limits.most && !out_of_memory {
            return false;
        }
        let bytes = if out_of_memory {
            self.held.min(limits.bytes) / 4 * 3
        } else {
            limits.bytes / 10 * 9
        };
        self.shrink(bytes, limits.most * 9 / 10, |e| e.used != frame, be)
    }

    /// Before the units of a draw are looked up: above the ceiling lets go what this frame did not
    /// use, down to where [`Self::trim`] stops, and if that is not enough also what it did, those
    /// not looked up for longest first. Whether any went.
    ///
    /// What the draw binds is looked up after this and stays, so one draw's textures can lie above
    /// the ceiling. The backend frees an image when the GPU is done with the draws before.
    pub fn make_room(&mut self, frame: u32, be: &Backend) -> bool {
        let limits = self.config.limits;
        if self.held <= limits.ceiling {
            return false;
        }
        let any = usize::MAX;
        let unused = self.shrink(limits.bytes / 10 * 9, any, |e| e.used != frame, be);
        // Not down to the budget: all of these are likely decoded again in the next frame.
        let used =
            self.held > limits.ceiling && self.shrink(limits.ceiling / 10 * 9, any, |_| true, be);
        if used {
            say_over(frame, limits.ceiling);
        }
        unused || used
    }

    /// Lets go of those that may, the one not looked up for longest first, until at most `bytes`
    /// are held by at most `most`. Whether any went.
    fn shrink(
        &mut self,
        bytes: u64,
        most: usize,
        may: impl Fn(&Entry) -> bool,
        be: &Backend,
    ) -> bool {
        let mut free: Vec<_> = self
            .entries
            .iter()
            .filter(|e| may(e))
            .map(|e| (e.serial, e.id))
            .collect();
        free.sort_unstable_by_key(|&(serial, _)| serial);
        let before = self.entries.len();
        for (_, id) in free {
            if self.held <= bytes && self.entries.len() <= most {
                break;
            }
            self.remove(&id, be);
        }
        self.entries.len() != before
    }

    fn remove(&mut self, id: &Id, be: &Backend) {
        let Some(slot) = self.index.remove(id) else {
            return;
        };
        let e = self.entries.swap_remove(slot);
        if let Some(moved) = self.entries.get(slot) {
            self.index.insert(moved.id, slot);
        }
        if let Some(image) = e.image {
            self.held -= u64::from(e.len);
            self.maker.release(be, image);
        }
        self.gone.note(id);
        self.full = None;
        self.totals.evicted += 1;
        count!(tex_evicted);
    }

    /// Lets everything go: for the end of the backend, or a capture, which starts from nothing.
    /// The GPU is done with all of it, and no unit may keep what it bound.
    pub fn clear(&mut self, be: &Backend) {
        for image in self.entries.drain(..).filter_map(|e| e.image) {
            self.maker.release(be, image);
        }
        self.index.clear();
        self.maker.waiting.clear();
        (self.held, self.serial, self.full, self.skips) = (0, 0, None, 0);
        (self.retries, self.spots) = (Ration::default(), Ration::default());
        (self.gone, self.pages) = (Gone::default(), Pages::default());
        self.copied.clear();
    }
}

/// The first few times a frame needs more than there may be.
fn say_over(frame: u32, ceiling: u64) {
    use std::sync::atomic::{AtomicU32, Ordering::Relaxed};
    static SAID: AtomicU32 = AtomicU32::new(0);
    if SAID.fetch_add(1, Relaxed) < 16 {
        eprintln!(
            "[rsx mem] frame {frame}: its textures take more than {} MB: decoding some again",
            ceiling >> 20
        );
    }
}

/// The first few images the backend could not make.
fn say_failed(id: &Id, origin: Origin) {
    use std::sync::atomic::{AtomicU32, Ordering::Relaxed};
    static SAID: AtomicU32 = AtomicU32::new(0);
    if SAID.fetch_add(1, Relaxed) >= 32 {
        return;
    }
    let what = match origin {
        Origin::Guest(_) => "has no image (out of video memory?): made again",
        Origin::Pack => "has no image of the pack's: drawn as the game has it",
    };
    eprintln!(
        "[rsx engine] texture {}:0x{:08X} {}x{} fmt 0x{:02X} {what}",
        id.location, id.offset, id.w, id.h, id.format
    );
}

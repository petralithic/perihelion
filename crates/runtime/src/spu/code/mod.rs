//! Lifted code: what is registered, which function a branch runs, and what happens when there is
//! none.
//!
//! An SPU address alone doesn't name a function. Programs are loaded over each other: a policy
//! module runs jobs in the memory it was loaded in, a job loads modules above itself, a mixer
//! swaps its effects through one buffer. So the functions of each lifted image are registered
//! under an image number, and [`resolve`] picks the one whose code is in the context's local
//! store now:
//!
//! 1. streamed code that owns the place ([`source::Region`]);
//! 2. the taskset's task, then the overlay the context holds;
//! 3. the image the context runs, which includes overlays told by their contents
//!    ([`table::Overlay`]).
//!
//! Registration builds an immutable [`Table`]. Each thread keeps the last one it saw and the
//! answers it gave, so a branch it took before costs one comparison, and a lock is only taken
//! after something new was registered.
//!
//! [`branch`] is what an indirect branch does with the answer, and [`stub`] runs the small code
//! a program writes itself.
//!
//! Ported from ps3recomp's `runtime/spu/spu_channels.c`, MIT, see CREDITS.md.

pub mod branch;
pub mod dump;
mod exports;
pub mod source;
mod stub;
pub mod table;
#[cfg(test)]
mod tests;

use std::cell::RefCell;
use std::ffi::c_int;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, LazyLock, Mutex, MutexGuard};

use super::ls::LS_SIZE;
use super::mfc::ctx::SpuCtx;
use super::run::SpuFn;
use source::Region;
use table::{Builder, Check, Found, Hold, Store, Table};

const LS_MASK: u32 = LS_SIZE as u32 - 1;

/// Everything registered, and the last table made of it.
struct Registry {
    builder: Builder,
    /// The image functions are being registered for.
    image: c_int,
    /// `None` after a change.
    table: Option<Arc<Table>>,
}

static REGISTRY: Mutex<Registry> = Mutex::new(Registry {
    builder: Builder::new(),
    image: 0,
    table: None,
});

/// Counts the changes to [`REGISTRY`], under its lock.
static CHANGES: AtomicU32 = AtomicU32::new(1);

fn registry() -> MutexGuard<'static, Registry> {
    crate::spurs::lock(&REGISTRY)
}

/// Registers something: every thread sees it at its next lookup.
fn register(f: impl FnOnce(&mut Builder)) {
    registry().change(|b| {
        f(b);
        true
    });
}

impl Registry {
    /// `f` says whether it changed anything.
    fn change(&mut self, f: impl FnOnce(&mut Builder) -> bool) {
        if f(&mut self.builder) {
            self.table = None;
            CHANGES.fetch_add(1, Ordering::Release);
        }
    }
}

/// The functions of the policy module `image` in `range` answer only while the code in `ls`,
/// where the module was just loaded, is still there: its jobs are loaded over it.
pub fn seal(image: c_int, ls: &Store, range: std::ops::Range<u32>) {
    registry().change(|b| b.seal(image, ls, range));
}

/// What of a context decides the answer.
///
/// Taken field by field, because the local store is part of the context.
struct View<'a> {
    ls: &'a Store,
    regions: &'a mut [Region; 4],
    residency: u32,
    context: u32,
    image: c_int,
    overlay: c_int,
    task: c_int,
    policy: bool,
}

impl View<'_> {
    /// # Safety
    /// `c` is a live context of this thread, and nothing else uses its regions while the view
    /// lives. Another SPU may write to its mapped local store meanwhile, which is the guest's
    /// race.
    unsafe fn new(c: *mut SpuCtx) -> Self {
        // SAFETY: the caller's; `ls` is the context's 256 KB from set-up on.
        unsafe {
            Self {
                ls: store(c),
                regions: &mut (*c).resident_code,
                residency: (*c).dcache_residency,
                context: lifetime(&mut (*c).dcache_id),
                image: (*c).image_id,
                overlay: (*c).resident_ovl,
                task: (*c).resident_task,
                policy: (*c).policy_mode != 0,
            }
        }
    }
}

/// What an answer was given for. Anything else about the context doesn't decide it.
#[derive(Clone, Copy, PartialEq, Eq)]
struct Key {
    lsa: u32,
    /// The context, for as long as it lives (`dcache_id`).
    context: u32,
    residency: u32,
    image: c_int,
    overlay: c_int,
    task: c_int,
    policy: bool,
}

/// What [`resolve`] sets in the context beside the answer.
#[derive(Clone, Copy)]
struct Place {
    /// `ls_delta`: how far a relocatable overlay is from where it was lifted.
    overlay: u32,
    /// `reloc_delta`: the same for a relocatable region, if the answer is in one.
    region: Option<u32>,
}

#[derive(Clone, Copy)]
struct Answer {
    f: SpuFn,
    place: Place,
    hold: Hold,
}

/// An answer kept for the next branch to the same place. Small, so that many fit the cache: what
/// must be in local store for it is beside it, in [`Answers::checks`].
#[derive(Clone, Copy)]
struct Kept {
    key: Key,
    f: SpuFn,
    place: Place,
    checked: bool,
}

const ANSWERS: usize = 512;

struct Answers {
    kept: [Option<Kept>; ANSWERS],
    checks: [Option<Check>; ANSWERS],
}

/// One thread's table and the answers it gave from it.
struct Local {
    changes: u32,
    table: Arc<Table>,
    answers: Box<Answers>,
}

thread_local! {
    static LOCAL: RefCell<Local> = RefCell::new(Local::new());
}

impl Local {
    fn new() -> Self {
        Self {
            changes: 0,
            table: Arc::new(Builder::new().table()),
            answers: Box::new(Answers {
                kept: [None; ANSWERS],
                checks: [None; ANSWERS],
            }),
        }
    }

    /// Takes the newest table when something was registered.
    #[inline]
    fn refresh(&mut self) {
        // Acquire pairs with `register`: what it counted is in the table made below.
        if CHANGES.load(Ordering::Acquire) != self.changes {
            self.take_table();
        }
    }

    #[cold]
    fn take_table(&mut self) {
        let mut guard = registry();
        let r = &mut *guard;
        self.table = Arc::clone(r.table.get_or_insert_with(|| Arc::new(r.builder.table())));
        self.changes = CHANGES.load(Ordering::Relaxed); // changed only under the lock
        drop(guard);
        self.answers.kept.fill(None);
    }

    #[inline]
    fn resolve(&mut self, v: &mut View<'_>, lsa: u32) -> Option<(SpuFn, Place)> {
        self.refresh();
        let key = Key {
            lsa,
            context: v.context,
            residency: v.residency,
            image: v.image,
            overlay: v.overlay,
            task: v.task,
            policy: v.policy,
        };
        let slot = ((lsa >> 2) ^ v.context.wrapping_mul(0x9E37_79B1)) as usize % ANSWERS;
        if let Some(k) = &self.answers.kept[slot]
            && k.key == key
            && (!k.checked
                || self.answers.checks[slot]
                    .as_ref()
                    .is_some_and(|c| c.holds(v.ls)))
        {
            return Some((k.f, k.place));
        }
        self.look_up(v, key, slot)
    }

    #[inline(never)]
    fn look_up(&mut self, v: &mut View<'_>, key: Key, slot: usize) -> Option<(SpuFn, Place)> {
        let Answer { f, place, hold } = whole(&self.table, v, key.lsa)?;
        let check = match hold {
            Hold::Always => None,
            Hold::While(c) => Some(c),
            Hold::Once => return Some((f, place)),
        };
        if caching() {
            self.answers.kept[slot] = Some(Kept {
                key,
                f,
                place,
                checked: check.is_some(),
            });
            self.answers.checks[slot] = check;
        }
        Some((f, place))
    }
}

impl Answer {
    const fn always(f: SpuFn) -> Self {
        Self {
            f,
            place: Place {
                overlay: 0,
                region: None,
            },
            hold: Hold::Always,
        }
    }
}

impl From<Found> for Answer {
    fn from(f: Found) -> Self {
        Self {
            place: Place {
                overlay: f.delta,
                region: None,
            },
            hold: f.hold,
            ..Self::always(f.f)
        }
    }
}

/// The number of a context's life: one set up again at the same address gets another, so no
/// answer outlives it.
fn lifetime(id: &mut u32) -> u32 {
    static NEXT: AtomicU32 = AtomicU32::new(0);
    while *id == 0 {
        *id = NEXT.fetch_add(1, Ordering::Relaxed).wrapping_add(1);
    }
    *id
}

/// `SPU_DISPATCH_CACHE=0` looks everything up again, to tell a stale answer from another fault.
fn caching() -> bool {
    static ON: LazyLock<bool> =
        LazyLock::new(|| std::env::var("SPU_DISPATCH_CACHE").as_deref() != Ok("0"));
    *ON
}

/// The function the context runs at `lsa`, without the cache.
fn whole(t: &Table, v: &mut View<'_>, lsa: u32) -> Option<Answer> {
    let checked = |v: &View<'_>| t.checked(v.ls, v.policy, lsa, v.image).map(Answer::from);
    if let Some(r) = v.regions.iter_mut().find(|r| r.holds(lsa)) {
        // Whatever other images have here is overwritten, so nothing else answers when the
        // region isn't what was lifted or has no function here.
        if !r.verify(&t.sources, v.ls) {
            return None;
        }
        let r = *r;
        if r.lifted_at != 0 {
            let f = t.lookup(lsa - r.lsa + r.lifted_at, r.image)?;
            return Some(Answer {
                place: Place {
                    overlay: 0,
                    region: Some(r.lsa.wrapping_sub(r.lifted_at)),
                },
                ..Answer::always(f)
            });
        }
        return t
            .lookup(lsa, r.image)
            .map(Answer::always)
            // A module the task loaded into its own region.
            .or_else(|| checked(v));
    }
    [v.task, v.overlay]
        .into_iter()
        .filter(|&i| i != 0)
        .find_map(|i| t.lookup(lsa, i))
        .map(Answer::always)
        .or_else(|| checked(v))
}

/// The function `ctx` runs at `lsa`, or `None` when that has to be interpreted. Sets the deltas
/// relocatable code runs with, so the caller runs the function next.
///
/// # Safety
/// `ctx` is a live context of this thread.
pub unsafe fn resolve(ctx: *mut SpuCtx, lsa: u32) -> Option<SpuFn> {
    // SAFETY: the caller's; the view ends before the context is written.
    unsafe {
        let mut v = View::new(ctx);
        let Some((f, place)) = LOCAL.with_borrow_mut(|l| l.resolve(&mut v, lsa)) else {
            if v.policy {
                dump::unknown_job(v.ls, v.image, lsa);
            }
            return None;
        };
        (*ctx).ls_delta = place.overlay;
        if let Some(d) = place.region {
            (*ctx).reloc_delta = d.cast_signed();
        }
        Some(f)
    }
}

/// Whether any streamed code is registered, so that a GET in a program without it costs nothing.
static STREAMED: AtomicBool = AtomicBool::new(false);

/// After `size` bytes were read from `ea` into `lsa` of `ctx`'s local store.
///
/// # Safety
/// `ctx` is a live context of this thread, and the bytes are inside its local store.
pub unsafe fn loaded(ctx: *mut SpuCtx, ea: u32, lsa: u32, size: u32) {
    // SAFETY: the caller's; fields beside the local store, each borrowed once.
    unsafe {
        let ls = store(ctx);
        dump::streamed(ls, ea, lsa, size);
        let regions = &mut (*ctx).resident_code;
        if !STREAMED.load(Ordering::Acquire) && regions.iter().all(|r| r.image == 0) {
            return;
        }
        let mut held = source::Held {
            ls,
            regions,
            overlay: &mut (*ctx).resident_ovl,
        };
        if with_table(|t| source::loaded(&t.sources, &mut held, ea, lsa, size)) {
            // Answers given for this context before no longer stand.
            (*ctx).dcache_residency = (*ctx).dcache_residency.wrapping_add(1);
        }
    }
}

/// Runs `f` with the newest table.
fn with_table<R>(f: impl FnOnce(&Table) -> R) -> R {
    LOCAL.with_borrow_mut(|l| {
        l.refresh();
        f(&l.table)
    })
}

/// Says why nothing lifted answers at `addr`, where the interpreter starts.
///
/// # Safety
/// `ctx` is a live context of this thread.
pub unsafe fn explain(ctx: *const SpuCtx, addr: u32) {
    // SAFETY: the caller's.
    unsafe { dump::explain(store(ctx), (*ctx).image_id, addr) }
}

/// The image whose code is at `addr`, and where that was lifted: a streamed module's own, or the
/// running one.
///
/// # Safety
/// `ctx` is a live context of this thread.
#[must_use]
pub unsafe fn owner(ctx: *const SpuCtx, addr: u32) -> (c_int, u32) {
    // SAFETY: the caller's; the regions are this thread's to write.
    let (image, regions) = unsafe { ((*ctx).image_id, &(*ctx).resident_code) };
    regions
        .iter()
        .find(|r| r.image != 0 && addr.checked_sub(r.lsa).is_some_and(|at| at < r.size))
        .map_or((image, addr), |r| {
            let from = if r.lifted_at == 0 { r.lsa } else { r.lifted_at };
            (r.image, addr - r.lsa + from)
        })
}

/// The function `image` has at `addr`, whatever is in local store.
#[must_use]
pub fn lookup(addr: u32, image: c_int) -> Option<SpuFn> {
    with_table(|t| t.lookup(addr, image))
}

/// The first image that has a function at `addr`.
#[must_use]
pub fn image_at(addr: u32) -> Option<c_int> {
    with_table(|t| t.image_at(addr))
}

/// Whether `ctx` has lifted code of its own image or its overlay at `addr`.
///
/// # Safety
/// `ctx` is a live context of this thread.
#[must_use]
pub unsafe fn lifted(ctx: *mut SpuCtx, addr: u32) -> bool {
    // SAFETY: the caller's.
    let v = unsafe { View::new(ctx) };
    with_table(|t| {
        (v.overlay != 0 && t.lookup(addr, v.overlay).is_some())
            || t.checked(v.ls, v.policy, addr, v.image).is_some()
    })
}

/// # Safety
/// `ctx` is a live context. Another SPU may write to its mapped local store meanwhile, which is the
/// guest's race.
unsafe fn store<'a>(ctx: *const SpuCtx) -> &'a Store {
    // SAFETY: the caller's; `ls` is the context's 256 KB from set-up on.
    unsafe { &*(*ctx).ls.cast::<Store>() }
}

/// Whether the lifted code in this build addresses a context's own local store directly.
#[must_use]
pub fn needs_own_store() -> bool {
    exports::g_spu_ls_in_context.load(Ordering::Relaxed) != 0
}

/// Registers a test's program as `image`.
#[cfg(test)]
pub fn register_all(image: c_int, code: &[(u32, SpuFn)]) {
    register(|b| code.iter().for_each(|&(at, f)| b.function(at, image, f)));
}

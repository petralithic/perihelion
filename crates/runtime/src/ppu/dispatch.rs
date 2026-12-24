//! Calling lifted functions by guest address: the registry, the indirect calls lifted code
//! makes (`bctrl`), and calls from host code into the guest.
//!
//! Lifted functions take their context and return when the guest function does. One that ends
//! in a jump into another function leaves that function in `ctx.tramp`, and whoever called it
//! runs it ([`drain`]), so a chain of tail calls does not grow the host stack.
//!
//! Everything here that a host thread owns sits in one thread-local block: on macOS each
//! thread-local access is a call, and an indirect call needs three of these.

use std::cell::Cell;
use std::ffi::{c_int, c_void};
use std::ptr::null_mut;
use std::sync::Mutex;
use std::sync::atomic::{AtomicPtr, AtomicU32, AtomicU64, Ordering};

use super::context::PpuContext;
use super::{dump, image};
use crate::hle::guest;
use crate::lv2::cell::first;
use crate::vm::{CB_STACK_BASE, CB_STACK_REGION};

/// A lifted function (`void (*)(ppu_context*)`). Unwinding passes through, as it did in C++.
pub type Lifted = unsafe extern "C-unwind" fn(*mut PpuContext);

// ---- the registry ----------------------------------------------------------------------

/// Slots; more than any title's functions (the largest seen has 104,415).
const SLOTS: usize = 1 << 18;
/// Functions further than 2 GB from this library's code (a mod's own library).
const FAR: usize = 256;

/// Guest address to lifted function, open addressing with linear probing. A slot is one word,
/// so a lookup touches one cache line and registering while guest threads run is safe: the
/// address in the low half (0 is empty: guest address 0 is never a function), and in the high
/// half the function's distance from [`anchor`], or an index into `far`.
struct Registry {
    slots: [AtomicU64; SLOTS],
    far: [AtomicPtr<c_void>; FAR],
    /// Raised by every registration, which retires the threads' remembered lookups.
    generation: AtomicU32,
    /// Held to register; the value is how much of `far` is used.
    writer: Mutex<usize>,
}

static REGISTRY: Registry = Registry {
    slots: [const { AtomicU64::new(0) }; SLOTS],
    far: [const { AtomicPtr::new(null_mut()) }; FAR],
    generation: AtomicU32::new(0),
    writer: Mutex::new(0),
};

/// Where function distances are measured from.
fn anchor() -> isize {
    anchor as *const () as isize
}

/// The first high half that is a distance; those below are `far` indices.
const NEAR_MIN: i32 = i32::MIN + FAR as i32;

const fn first_slot(addr: u32) -> usize {
    (addr.wrapping_mul(2_654_435_761) as usize) & (SLOTS - 1)
}

impl Registry {
    fn probe(&self, addr: u32) -> impl Iterator<Item = (&AtomicU64, u64)> {
        (0..SLOTS).map(move |i| {
            let slot = &self.slots[(first_slot(addr) + i) & (SLOTS - 1)];
            (slot, slot.load(Ordering::Acquire))
        })
    }

    /// Registers `f` at `addr`, replacing what was there; false when there is no room.
    fn set(&self, addr: u32, f: Lifted) -> bool {
        let mut far = self
            .writer
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let distance = (f as *const () as isize).wrapping_sub(anchor());
        let high = match i32::try_from(distance) {
            Ok(d) if d >= NEAR_MIN => d,
            _ if *far < FAR => {
                self.far[*far].store(f as *mut c_void, Ordering::Release);
                *far += 1;
                i32::MIN + (*far - 1) as i32
            }
            _ => return false,
        };
        let word = u64::from(high.cast_unsigned()) << 32 | u64::from(addr);
        let Some((slot, _)) = self.probe(addr).find(|&(_, w)| w == 0 || w as u32 == addr) else {
            return false;
        };
        slot.store(word, Ordering::Release);
        self.generation.fetch_add(1, Ordering::Release);
        true
    }

    fn get(&self, addr: u32) -> Option<Lifted> {
        let (_, word) = self
            .probe(addr)
            .find(|&(_, w)| w == 0 || w as u32 == addr)?;
        if word == 0 {
            return None;
        }
        let high = ((word >> 32) as u32).cast_signed();
        let f = if high >= NEAR_MIN {
            (anchor() + high as isize) as *mut c_void
        } else {
            self.far[(high - i32::MIN) as usize].load(Ordering::Acquire)
        };
        // SAFETY: `set` made the word from a `Lifted`.
        Some(unsafe { std::mem::transmute::<*mut c_void, Lifted>(f) })
    }

    /// The greatest registered address at or below `code` (diagnostics; reads every slot).
    fn at_or_below(&self, code: u32) -> Option<u32> {
        self.slots
            .iter()
            .map(|s| s.load(Ordering::Relaxed) as u32)
            .filter(|&a| a != 0 && a <= code)
            .max()
    }
}

/// Registers the lifted function for guest address `addr`; a later one replaces it.
pub fn register(addr: u32, f: Lifted) {
    if addr == 0 || !REGISTRY.set(addr, f) {
        static N: AtomicU32 = AtomicU32::new(0);
        if first(&N, 4) {
            eprintln!("[ppu] no room for the function at {addr:#010X}: it is not callable");
        }
    }
}

/// The lifted function at guest address `addr`.
#[must_use]
pub fn lookup(addr: u32) -> Option<Lifted> {
    REGISTRY.get(addr)
}

/// The registered function a guest code address is in (the nearest one below it).
#[must_use]
pub fn containing(code: u32) -> Option<u32> {
    REGISTRY.at_or_below(code)
}

// ---- what a host thread owns -----------------------------------------------------------

#[derive(Clone, Copy)]
struct Remembered {
    addr: u32,
    generation: u32,
    f: Option<Lifted>,
}

/// Lookups each thread remembers. Targets repeat (vtables, callbacks), and the registry is
/// 2 MB, so its probe often missed the cache.
const REMEMBERED: usize = 512;

struct Local {
    /// The guest context this thread runs, null for a host-only thread.
    active: Cell<*mut PpuContext>,
    /// Indirect calls now on this thread's stack.
    depth: Cell<u32>,
    /// The id guest calls from a host-only thread run under, 0 until one is made.
    host_id: Cell<u32>,
    calls: [Cell<Remembered>; REMEMBERED],
}

thread_local! {
    static LOCAL: Local = const {
        Local {
            active: Cell::new(null_mut()),
            depth: Cell::new(0),
            host_id: Cell::new(0),
            calls: [const { Cell::new(Remembered { addr: 0, generation: 0, f: None }) }; REMEMBERED],
        }
    };
}

/// This thread's block. It has nothing to drop, so it lasts as long as the thread; the
/// reference is for the calling function only. Taken once per call: a closure around the whole
/// call would keep its arguments on the stack.
#[inline]
fn local<'a>() -> &'a Local {
    let l = LOCAL.with(std::ptr::from_ref);
    // SAFETY: see above.
    unsafe { &*l }
}

impl Local {
    #[inline]
    fn lookup(&self, addr: u32) -> Option<Lifted> {
        let cell = &self.calls[(addr >> 2) as usize & (REMEMBERED - 1)];
        let r = cell.get();
        let generation = REGISTRY.generation.load(Ordering::Acquire);
        if r.addr == addr && r.generation == generation && r.f.is_some() {
            return r.f;
        }
        let f = lookup(addr);
        if f.is_some() {
            cell.set(Remembered {
                addr,
                generation,
                f,
            });
        }
        f
    }

    /// Ids for host-only threads, far above the thread table's: every owner-tracking lock
    /// needs them distinct.
    fn host_id(&self) -> u32 {
        static NEXT: AtomicU32 = AtomicU32::new(0);
        if self.host_id.get() == 0 {
            let n = NEXT.fetch_add(1, Ordering::Relaxed) & 0xFFFF;
            self.host_id.set(0x7FFF_0000 | n);
        }
        self.host_id.get()
    }
}

/// The guest context this host thread runs, null when it runs none.
#[must_use]
pub fn active() -> *mut PpuContext {
    local().active.get()
}

/// Makes `ctx` this thread's context for good (a guest thread's start).
pub fn set_active(ctx: *mut PpuContext) {
    local().active.set(ctx);
}

// ---- calls ---------------------------------------------------------------------------------

/// Runs the jumps a lifted function left in `ctx.tramp`.
///
/// # Safety
/// `ctx` is a live context and this thread runs it.
#[inline]
pub unsafe fn drain(ctx: *mut PpuContext) {
    // SAFETY: the caller's context; `tramp` is null or a lifted function.
    unsafe {
        loop {
            let next = (*ctx).tramp;
            if next.is_null() {
                return;
            }
            (*ctx).tramp = null_mut();
            std::mem::transmute::<*mut c_void, Lifted>(next)(ctx);
        }
    }
}

/// Runs the lifted function `f` and its tail calls on `ctx`.
///
/// # Safety
/// As [`drain`].
#[inline]
pub unsafe fn enter(ctx: *mut PpuContext, f: Lifted) {
    // SAFETY: the caller's contract.
    unsafe {
        f(ctx);
        drain(ctx);
    }
}

/// Indirect calls deep before one more is refused: a cyclic jump table would otherwise run the
/// host stack out.
const MAX_DEPTH: u32 = 4000;

/// An indirect call to guest address `addr`.
///
/// # Safety
/// As [`drain`].
#[inline]
unsafe fn indirect(ctx: *mut PpuContext, addr: u32) {
    let l = local();
    l.active.set(ctx);
    let Some(f) = l.lookup(addr) else {
        // SAFETY: the caller's context.
        return unresolved(unsafe { &mut *ctx }, addr);
    };
    let depth = l.depth.get();
    if depth > MAX_DEPTH {
        return too_deep(addr);
    }
    l.depth.set(depth + 1);
    // SAFETY: the caller's contract.
    unsafe { enter(ctx, f) };
    l.depth.set(depth);
}

#[cold]
#[inline(never)]
fn too_deep(addr: u32) {
    static N: AtomicU32 = AtomicU32::new(0);
    if first(&N, 8) {
        eprintln!("[ppu] recursion cap at {addr:#010X} -- skipping the call");
    }
}

/// A call through a null function pointer: a table slot the guest never filled in. It returns
/// with r3 as it was. Counted per thread, so one noisy thread does not hide another's.
fn null_call(ctx: &mut PpuContext) {
    static N: [AtomicU32; 64] = [const { AtomicU32::new(0) }; 64];
    let n = &N[usize::try_from(ctx.thread_id).unwrap_or(0) & 63];
    let shown = n.load(Ordering::Relaxed);
    if !first(n, 4) {
        return;
    }
    let r = |i: usize| ctx.gpr[i] as u32;
    eprintln!(
        "[null-call] guest called a NULL function pointer (near lr={:#010X}, tid={}) \
         r3={:08X} r9={:08X} r10={:08X} r11={:08X} r12={:08X}",
        ctx.lr as u32,
        ctx.thread_id,
        r(3),
        r(9),
        r(10),
        r(11),
        r(12)
    );
    if shown == 0 {
        dump::guest_stack(ctx, "null call");
    }
}

/// What a target no lifted function has means for the caller.
#[derive(Debug, PartialEq, Eq)]
enum Unresolved {
    /// Mapped data, never code: the `this` object was stale and its vtable slot held data. A
    /// method on an absent object answers null, so the caller's loop makes progress.
    Data,
    /// The first call to this target in a row.
    New,
    /// The same target again.
    Again,
    /// [`STUCK_CALLS`] in a row inside [`STUCK_MS`]: the guest spins on it for good.
    Stuck,
}

const STUCK_CALLS: u32 = 2000;
const STUCK_MS: u64 = 2000;

/// The last unresolved target and how often it was called in a row.
struct Streak {
    addr: u32,
    calls: u32,
    since_ms: u64,
}

impl Streak {
    fn note(&mut self, addr: u32, now_ms: u64) -> Unresolved {
        if (0x1000_0000..0x3000_0000).contains(&addr) {
            return Unresolved::Data;
        }
        if addr != self.addr {
            *self = Self {
                addr,
                calls: 0,
                since_ms: now_ms,
            };
            return Unresolved::New;
        }
        self.calls += 1;
        if self.calls < STUCK_CALLS {
            return Unresolved::Again;
        }
        if now_ms - self.since_ms > STUCK_MS {
            // A call site the game reaches once a frame, not a tight loop.
            self.calls = 0;
            self.since_ms = now_ms;
            return Unresolved::Again;
        }
        Unresolved::Stuck
    }
}

fn now_ms() -> u64 {
    static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    START
        .get_or_init(std::time::Instant::now)
        .elapsed()
        .as_millis() as u64
}

#[cold]
#[inline(never)]
fn unresolved(ctx: &mut PpuContext, addr: u32) {
    static STREAK: Mutex<Streak> = Mutex::new(Streak {
        addr: 0,
        calls: 0,
        since_ms: 0,
    });
    static SEEN: AtomicU32 = AtomicU32::new(0);
    static GARBAGE: AtomicU32 = AtomicU32::new(0);
    if addr == 0 {
        return null_call(ctx);
    }
    let what = STREAK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .note(addr, now_ms());
    match what {
        Unresolved::Data => {
            if first(&GARBAGE, 12) {
                eprintln!(
                    "[ppu] garbage vcall -> {addr:#010X} this={:#010X} (stale object): answers 0",
                    ctx.gpr[3] as u32
                );
            }
            ctx.gpr[3] = 0;
        }
        Unresolved::New => {
            eprintln!(
                "[ppu] unresolved indirect call -> {addr:#010X} (tid={} lr={:#010X})",
                ctx.thread_id, ctx.lr as u32
            );
            if first(&SEEN, 3) {
                dump::guest_stack(ctx, "unresolved call");
            }
        }
        Unresolved::Again => {}
        Unresolved::Stuck => {
            eprintln!("[ppu] FATAL: stuck calling {addr:#010X} -- stopping");
            dump::guest_stack(ctx, "stuck caller");
            std::process::exit(3);
        }
    }
}

/// The stacks host-to-guest calls run on: 64 of 256 KB, one per host thread that makes any.
/// lv2 runs such callbacks on a PPU thread with a stack of its own, and two on one stack build
/// their frames over each other.
mod callback_stack {
    use super::{CB_STACK_BASE, CB_STACK_REGION, Ordering};
    use std::sync::atomic::AtomicU64;

    pub const SIZE: u32 = 0x4_0000;
    const COUNT: u32 = CB_STACK_REGION / SIZE;
    const _: () = assert!(COUNT == 64, "one bit per stack");

    static USED: AtomicU64 = AtomicU64::new(0);

    /// A thread's stack; given back when the thread ends, so threads that come and go (a
    /// movie player's) never use them up.
    struct Stack {
        index: u32,
        owned: bool,
    }

    impl Stack {
        fn take() -> Self {
            let took = USED.try_update(Ordering::AcqRel, Ordering::Acquire, |used| {
                (used != u64::MAX).then(|| used | (used + 1))
            });
            took.map_or_else(
                |_| {
                    eprintln!(
                        "[ppu] more than {COUNT} host threads call the guest at once: stack {} \
                         is shared",
                        COUNT - 1
                    );
                    Self {
                        index: COUNT - 1,
                        owned: false,
                    }
                },
                |used| Self {
                    index: used.trailing_ones(),
                    owned: true,
                },
            )
        }
    }

    impl Drop for Stack {
        fn drop(&mut self) {
            if self.owned {
                USED.fetch_and(!(1 << self.index), Ordering::AcqRel);
            }
        }
    }

    thread_local! {
        static STACK: Stack = Stack::take();
    }

    /// The first stack pointer for a call from a thread whose guest stack pointer is `sp` (0 for
    /// none): the top of the thread's stack, or below the call this one is nested in.
    pub fn pointer(sp: u32) -> u32 {
        // A thread that is ending has given its stack back; the last one is shared then too.
        let index = STACK.try_with(|s| s.index).unwrap_or(COUNT - 1);
        let low = CB_STACK_BASE + index * SIZE;
        if sp > low + 0x1000 && sp <= low + SIZE {
            // Below the outer frame and its 288 protected bytes.
            (sp - 0x400) & !0xF
        } else {
            // Room above the first frame for the callee's saved LR and CR.
            low + SIZE - 0x100
        }
    }
}

/// Restores the caller's context when a guest call ends, also by unwinding.
struct Calling<'a> {
    local: &'a Local,
    previous: *mut PpuContext,
}

impl Drop for Calling<'_> {
    fn drop(&mut self) {
        self.local.active.set(self.previous);
    }
}

/// Calls the guest function at `code` with table of contents `toc`; its r3, or `None` when no
/// lifted function is there. Runs on this thread under the guest thread's id it runs, if any.
pub fn call(code: u32, toc: u32, args: [u64; 8]) -> Option<u64> {
    if code == 0 {
        return None;
    }
    let l = local();
    let Some(f) = l.lookup(code) else {
        eprintln!("[ppu] guest call: no function at {code:#010X}");
        return None;
    };
    let previous = l.active.get();
    // SAFETY: a thread's active context is live while it is active.
    let caller = unsafe { previous.as_ref() };
    let mut ctx = PpuContext::zeroed();
    ctx.gpr[1] = u64::from(callback_stack::pointer(
        caller.map_or(0, |c| c.gpr[1] as u32),
    ));
    ctx.gpr[2] = u64::from(toc);
    ctx.gpr[3..11].copy_from_slice(&args);
    ctx.gpr[13] = u64::from(super::start::MAIN_TP);
    ctx.cia = u64::from(code);
    ctx.thread_id = caller.map_or_else(|| u64::from(l.host_id()), |c| c.thread_id);
    let restore = Calling { local: l, previous };
    l.active.set(&raw mut ctx);
    // SAFETY: a live context on this thread.
    unsafe { enter(&raw mut ctx, f) };
    drop(restore);
    Some(ctx.gpr[3])
}

/// Reads a function descriptor: the code address and the table of contents.
#[must_use]
pub fn descriptor(opd: u32) -> (u32, u32) {
    (guest::r32(opd), guest::r32(opd.wrapping_add(4)))
}

pub mod ffi {
    //! The C names lifted code, the C runtime and the game's host call.
    use super::{
        AtomicPtr, Lifted, Ordering, PpuContext, c_int, c_void, call, descriptor, drain, image,
        indirect, null_mut, register,
    };

    /// `void (*g_ps3_icall_observer)(ppu_context*, uint32_t target, int phase)`: the game's
    /// hook on every indirect call, before (0) and after (1) it; null for none.
    #[unsafe(no_mangle)]
    #[allow(non_upper_case_globals)]
    pub static g_ps3_icall_observer: AtomicPtr<c_void> = AtomicPtr::new(null_mut());

    type Observer = unsafe extern "C-unwind" fn(*mut PpuContext, u32, c_int);

    /// `void ps3_indirect_call(ppu_context*)`: `bctrl`, through CTR.
    ///
    /// # Safety
    /// `ctx` is the calling thread's context.
    #[unsafe(no_mangle)]
    pub unsafe extern "C-unwind" fn ps3_indirect_call(ctx: *mut PpuContext) {
        // SAFETY: the caller's contract.
        unsafe { ps3_indirect_call_to(ctx, (*ctx).ctr as u32) }
    }

    /// `void ps3_indirect_call_to(ppu_context*, uint32_t target)`: `blrl`; CTR stays as it is.
    ///
    /// # Safety
    /// `ctx` is the calling thread's context.
    #[unsafe(no_mangle)]
    pub unsafe extern "C-unwind" fn ps3_indirect_call_to(ctx: *mut PpuContext, target: u32) {
        let observer = g_ps3_icall_observer.load(Ordering::Acquire);
        // SAFETY: the caller's contract.
        unsafe {
            if observer.is_null() {
                indirect(ctx, target);
            } else {
                observed(ctx, target, observer);
            }
        }
    }

    #[cold]
    unsafe fn observed(ctx: *mut PpuContext, target: u32, observer: *mut c_void) {
        // SAFETY: the game stores an `Observer` there; the rest is the caller's contract.
        unsafe {
            let f = std::mem::transmute::<*mut c_void, Observer>(observer);
            f(ctx, target, 0);
            indirect(ctx, target);
            f(ctx, target, 1);
        }
    }

    /// `void ppu_tramp_drain(ppu_context*)`: runs the jumps a lifted call left.
    ///
    /// # Safety
    /// `ctx` is the calling thread's context.
    #[unsafe(no_mangle)]
    pub unsafe extern "C-unwind" fn ppu_tramp_drain(ctx: *mut PpuContext) {
        // SAFETY: the caller's contract.
        unsafe { drain(ctx) }
    }

    /// `void ppu_register_function(uint64_t addr, void (*fn)(ppu_context*))`.
    #[unsafe(no_mangle)]
    pub extern "C" fn ppu_register_function(addr: u64, f: Option<Lifted>) {
        if let Some(f) = f {
            register(addr as u32, f);
        }
    }

    /// `ppu_context* ppu_active_ctx(void)`: the context this host thread runs, or null.
    #[unsafe(no_mangle)]
    pub extern "C" fn ppu_active_ctx() -> *mut PpuContext {
        super::active()
    }

    /// `int ppu_guest_call_ct_checked(code, toc, a0..a7, uint64_t* result)`: 1 and the
    /// function's r3, or 0 when there is no function.
    ///
    /// # Safety
    /// `result` is null or valid for a write.
    #[unsafe(no_mangle)]
    #[allow(clippy::too_many_arguments, reason = "eight guest registers")]
    pub unsafe extern "C-unwind" fn ppu_guest_call_ct_checked(
        code: u32,
        toc: u32,
        a0: u64,
        a1: u64,
        a2: u64,
        a3: u64,
        a4: u64,
        a5: u64,
        a6: u64,
        a7: u64,
        result: *mut u64,
    ) -> c_int {
        if result.is_null() {
            return 0;
        }
        // SAFETY: non-null, so writable (the contract). Written first: a call that unwinds
        // leaves 0.
        unsafe { result.write(0) };
        let Some(r3) = call(code, toc, [a0, a1, a2, a3, a4, a5, a6, a7]) else {
            return 0;
        };
        // SAFETY: as above.
        unsafe { result.write(r3) };
        1
    }

    /// `uint64_t ppu_guest_call_ct(code, toc, a0..a7)`: the function's r3, or 0.
    #[unsafe(no_mangle)]
    #[allow(clippy::too_many_arguments, reason = "eight guest registers")]
    pub extern "C-unwind" fn ppu_guest_call_ct(
        code: u32,
        toc: u32,
        a0: u64,
        a1: u64,
        a2: u64,
        a3: u64,
        a4: u64,
        a5: u64,
        a6: u64,
        a7: u64,
    ) -> u64 {
        call(code, toc, [a0, a1, a2, a3, a4, a5, a6, a7]).unwrap_or(0)
    }

    /// `uint64_t ppu_guest_call(uint32_t opd, a0..a7)`: calls a guest function by its
    /// descriptor; its r3, or 0.
    #[unsafe(no_mangle)]
    #[allow(clippy::too_many_arguments, reason = "eight guest registers")]
    pub extern "C-unwind" fn ppu_guest_call(
        opd: u32,
        a0: u64,
        a1: u64,
        a2: u64,
        a3: u64,
        a4: u64,
        a5: u64,
        a6: u64,
        a7: u64,
    ) -> u64 {
        if opd == 0 {
            return 0;
        }
        let (code, toc) = descriptor(opd);
        if code == 0 {
            eprintln!("[ppu] guest call: the descriptor at {opd:#010X} is empty");
        }
        call(code, toc, [a0, a1, a2, a3, a4, a5, a6, a7]).unwrap_or(0)
    }

    /// `uint64_t (*)(uint64_t addr, uint64_t end)` for `sys_memory_set_image_query`: where an
    /// allocation of `[addr, end)` has to move past the loaded executable.
    #[cfg_attr(
        test,
        allow(dead_code, reason = "the C runtime starts it, and no test links that")
    )]
    pub(in crate::ppu) extern "C" fn image_past(addr: u64, end: u64) -> u64 {
        image::loaded().as_ref().map_or(addr, |i| i.past(addr, end))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    unsafe extern "C-unwind" fn add_one(ctx: *mut PpuContext) {
        // SAFETY: tests pass a live context.
        unsafe { (*ctx).gpr[3] += 1 };
    }
    unsafe extern "C-unwind" fn add_ten(ctx: *mut PpuContext) {
        // SAFETY: as `add_one`.
        unsafe { (*ctx).gpr[3] += 10 };
    }
    /// Jumps to `add_one` once r4 runs out, to itself before that.
    unsafe extern "C-unwind" fn tail(ctx: *mut PpuContext) {
        // SAFETY: as `add_one`.
        unsafe {
            let next: Lifted = if (*ctx).gpr[4] == 0 { add_one } else { tail };
            (*ctx).gpr[4] = (*ctx).gpr[4].wrapping_sub(1);
            (*ctx).tramp = next as *mut c_void;
        }
    }

    fn run(ctx: &mut PpuContext, target: u32) {
        // SAFETY: a live context on this thread.
        unsafe { ffi::ps3_indirect_call_to(ctx, target) };
    }

    #[test]
    fn a_later_registration_is_seen_by_a_thread_that_remembers_the_old_one() {
        let mut c = PpuContext::zeroed();
        register(0x0100_0000, add_one);
        run(&mut c, 0x0100_0000);
        run(&mut c, 0x0100_0000);
        assert_eq!(c.gpr[3], 2);
        register(0x0100_0000, add_ten);
        run(&mut c, 0x0100_0000);
        assert_eq!(c.gpr[3], 12);
    }

    #[test]
    fn addresses_that_share_a_first_slot_are_told_apart() {
        let base = 0x0200_0000u32;
        let other = (1..u32::MAX / 4)
            .map(|i| base + i * 4)
            .find(|&a| first_slot(a) == first_slot(base))
            .unwrap();
        register(base, add_one);
        assert!(lookup(other).is_none());
        register(other, add_ten);
        let mut c = PpuContext::zeroed();
        run(&mut c, base);
        run(&mut c, other);
        assert_eq!(c.gpr[3], 11);
    }

    #[test]
    fn functions_far_from_this_library_are_callable() {
        // SAFETY: never called, only looked up.
        let f = unsafe {
            std::mem::transmute::<usize, Lifted>((anchor() as usize).wrapping_add(1 << 40))
        };
        register(0x0300_0000, f);
        assert_eq!(
            lookup(0x0300_0000).map(|g| g as *const () as usize),
            Some(f as *const () as usize)
        );
    }

    #[test]
    fn a_long_chain_of_tail_calls_keeps_the_stack_flat() {
        register(0x0400_0000, tail);
        let mut c = PpuContext::zeroed();
        c.gpr[4] = 2_000_000;
        run(&mut c, 0x0400_0000);
        assert_eq!(c.gpr[3], 1);
        assert!(c.tramp.is_null());
    }

    #[test]
    fn a_cyclic_call_stops_at_the_cap() {
        unsafe extern "C-unwind" fn again(ctx: *mut PpuContext) {
            // SAFETY: as `add_one`.
            unsafe {
                (*ctx).gpr[3] += 1;
                ffi::ps3_indirect_call_to(ctx, 0x0500_0000);
            }
        }
        register(0x0500_0000, again);
        let mut c = PpuContext::zeroed();
        run(&mut c, 0x0500_0000);
        assert_eq!(c.gpr[3], u64::from(MAX_DEPTH) + 1);
        // And the count is back to 0: the next call goes as deep.
        run(&mut c, 0x0500_0000);
        assert_eq!(c.gpr[3], 2 * (u64::from(MAX_DEPTH) + 1));
    }

    #[test]
    fn unresolved_calls() {
        let mut c = PpuContext::zeroed();
        c.gpr[3] = 7;
        run(&mut c, 0);
        assert_eq!(c.gpr[3], 7, "a null call leaves r3");
        run(&mut c, 0x2000_0000);
        assert_eq!(c.gpr[3], 0, "a call into data answers 0");

        let mut s = Streak {
            addr: 0,
            calls: 0,
            since_ms: 0,
        };
        assert_eq!(s.note(0x100, 5), Unresolved::New);
        for _ in 1..STUCK_CALLS {
            assert_eq!(s.note(0x100, 6), Unresolved::Again);
        }
        assert_eq!(s.note(0x100, 7), Unresolved::Stuck);
        // The same number of calls over a longer time is a call site reached once a frame.
        assert_eq!(s.note(0x200, 10), Unresolved::New);
        for i in 1..=STUCK_CALLS {
            assert_eq!(s.note(0x200, 10 + u64::from(i) * 2), Unresolved::Again);
        }
    }

    #[test]
    fn calls_from_the_host() {
        /// r3 = this thread's id, r4 = the stack pointer; nests once when r3 is 1.
        unsafe extern "C-unwind" fn probe(ctx: *mut PpuContext) {
            // SAFETY: as `add_one`.
            let c = unsafe { &mut *ctx };
            assert_eq!(active(), ctx);
            if c.gpr[3] == 1 {
                let inner = call(0x0600_0000, 9, [0; 8]).unwrap();
                assert_eq!(active(), ctx, "restored after the nested call");
                let inner_sp = inner as u32;
                assert!(inner_sp < c.gpr[1] as u32 - 288, "below the outer frame");
                assert_eq!(inner >> 32, c.thread_id, "the caller's id");
            }
            c.gpr[3] = c.thread_id << 32 | c.gpr[1];
        }
        register(0x0600_0000, probe);
        assert_eq!(call(0x0600_0004, 0, [0; 8]), None);
        let mine = call(0x0600_0000, 9, [1, 0, 0, 0, 0, 0, 0, 0]).unwrap();
        assert!(active().is_null());
        let theirs = std::thread::spawn(|| call(0x0600_0000, 9, [0; 8]).unwrap())
            .join()
            .unwrap();
        assert_ne!(
            mine >> 32,
            theirs >> 32,
            "host threads have ids of their own"
        );
        assert_ne!(mine as u32, theirs as u32, "and stacks of their own");
    }
}

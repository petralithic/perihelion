//! The CRT's side of `sysPrxForUser`, ported from `runtime/ppu/ppu_sysprx.cpp`: the first
//! firmware calls a program makes, and the ones that need the whole context (thread pointer,
//! thread id) rather than arguments alone.
//!
//! Only what the game and the lifted libsre import is here (docs/ARCHITECTURE.md, "Removed
//! libraries").

use std::ffi::{CStr, c_int, c_void};
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::Duration;

use super::context::PpuContext;
use super::{hle, hle_fast};
use crate::hle::guest;
use crate::lv2::cell::{EBUSY, ETIMEDOUT, OK, first};
use crate::lv2::{lwcond, lwmutex};

/// What a context with no thread id is known as: it matches no real thread. (An id of 0 read as
/// the main thread's once let two threads own one lock.)
const NO_THREAD: u32 = 0x7FFF_FFFE;

fn thread(c: &PpuContext) -> u32 {
    #[allow(clippy::cast_possible_truncation, reason = "ids are small")]
    let id = c.thread_id as u32;
    if id == 0 { NO_THREAD } else { id }
}

const fn answer(c: &mut PpuContext, code: i32) {
    c.gpr[3] = (code as i64).cast_unsigned();
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Takes `size` bytes at a multiple of `align` from a region that is never given back, whose
/// next free address is `next`.
fn bump(next: &Mutex<u32>, size: u32, align: u32) -> u32 {
    let mut next = lock(next);
    let at = next.next_multiple_of(align);
    *next = at + size;
    at
}

/// The main thread's TLS block goes here, below the stack.
static TLS_NEXT: Mutex<u32> = Mutex::new(0x0E00_0000);
/// A thread pointer is this far past its block.
const TLS_BIAS: u32 = 0x7000;

/// `sys_initialize_tls(thread, segment, file size, memory size)`: the main thread's TLS block,
/// and r13 at it.
fn initialize_tls(c: &mut PpuContext) {
    let (seg, file, mem) = (c.arg32(1), c.arg32(2), c.arg32(3));
    let block = bump(&TLS_NEXT, mem.saturating_add(TLS_BIAS + 0x1000), 0x1000);
    let file = if seg == 0 { 0 } else { file };
    guest::write(block, &guest::read(seg, file));
    guest::zero(block + file, mem.saturating_sub(file));
    c.gpr[13] = u64::from(block + TLS_BIAS);
    answer(c, OK);
    eprintln!(
        "[crt] sys_initialize_tls: block 0x{block:08X}, r13=0x{:08X} (seg 0x{seg:X}+{file}, mem {mem})",
        c.gpr[13]
    );
}

fn get_system_time(c: &mut PpuContext) {
    c.gpr[3] = crate::clock::guest_us();
}

/// `sys_process_is_stack`: the one region stacks are in.
fn is_stack(c: &mut PpuContext) {
    c.gpr[3] = u64::from((0x0E00_0000..0x1000_0000).contains(&c.arg32(0)));
}

/// Calls that have nothing to do: exit hooks, and mapping in a guest whose memory is all there.
fn ok(c: &mut PpuContext) {
    answer(c, OK);
}

mod mutex {
    //! `sys_lwmutex_t` in guest memory: owner @0, waiter @4, attribute @8, recursion @0xC, sleep
    //! queue @0x10, pad @0x14. The lock itself is [`lwmutex`]; the holder alone writes its id to
    //! `owner`, so whether we hold it already can be read without a race.
    use super::{
        Duration, EBUSY, ETIMEDOUT, OK, PpuContext, answer, first, guest, lwmutex, thread,
    };
    use std::sync::atomic::AtomicU32;

    const ATTRIBUTE: u32 = 0x08;
    const RECURSION: u32 = 0x0C;

    pub fn create(c: &mut PpuContext) {
        let (at, attr) = (c.arg32(0), c.arg32(1));
        // The attribute's protocol and recursion words, one flag word in the mutex.
        let flags = if attr == 0 {
            0
        } else {
            guest::r32(attr) | guest::r32(attr + 4)
        };
        for word in (0..0x18).step_by(4) {
            guest::w32(at + word, if word == ATTRIBUTE { flags } else { 0 });
        }
        // An address used again must not inherit a lock its last holder never let go.
        if let Some(l) = lwmutex::slot(at) {
            l.unlock();
        }
        answer(c, OK);
    }

    pub fn destroy(c: &mut PpuContext) {
        lwmutex::forget(c.arg32(0));
        answer(c, OK);
    }

    pub fn own(at: u32, thread: u32, depth: u32) {
        guest::w32(at, thread);
        guest::w32(at + RECURSION, depth);
    }

    pub fn owner(at: u32) -> (u32, u32) {
        (guest::r32(at), guest::r32(at + RECURSION))
    }

    /// Takes the mutex if that needs no wait: free, or ours already.
    fn take(at: u32, me: u32) -> bool {
        let (owner, depth) = owner(at);
        if owner == me && depth > 0 && at != 0 {
            guest::w32(at + RECURSION, depth + 1);
            return true;
        }
        // An address with no lock (0, or a full table) excludes nobody.
        let free = lwmutex::slot(at).is_none_or(lwmutex::Slot::try_lock);
        if free {
            own(at, me, 1);
        }
        free
    }

    pub fn lock(c: &mut PpuContext) {
        static BLOCKED: AtomicU32 = AtomicU32::new(0);
        let (at, timeout_us, me) = (c.arg32(0), c.arg64(1), thread(c));
        if !take(at, me) {
            let say = first(&BLOCKED, 40);
            if say {
                let (owner, depth) = owner(at);
                eprintln!(
                    "[LWM-BLOCK] tid={me} lwm=0x{at:08X} owner={owner} recur={depth} tmo={timeout_us}us"
                );
            }
            let limit = (timeout_us != 0 && timeout_us <= 1 << 40)
                .then(|| Duration::from_micros(timeout_us));
            if !lwmutex::slot(at).is_none_or(|l| l.lock(limit)) {
                answer(c, ETIMEDOUT);
                return;
            }
            own(at, me, 1);
            if say {
                eprintln!("[LWM-GOT] tid={me} lwm=0x{at:08X}");
            }
        }
        answer(c, OK);
    }

    pub fn try_lock(c: &mut PpuContext) {
        let r = if take(c.arg32(0), thread(c)) {
            OK
        } else {
            EBUSY
        };
        answer(c, r);
    }

    /// As [`lock`], if it need not wait.
    pub fn lock_fast(c: &mut PpuContext) -> bool {
        let done = take(c.arg32(0), thread(c));
        if done {
            answer(c, OK);
        }
        done
    }

    /// Any thread may unlock: guest code hands ownership across threads.
    pub fn unlock(c: &mut PpuContext) {
        let at = c.arg32(0);
        let depth = guest::r32(at + RECURSION);
        if depth > 1 {
            guest::w32(at + RECURSION, depth - 1);
        } else {
            own(at, 0, 0);
            if let Some(l) = lwmutex::slot(at) {
                l.unlock();
            }
        }
        answer(c, OK);
    }

    pub fn unlock_fast(c: &mut PpuContext) -> bool {
        unlock(c);
        true
    }
}

mod cond {
    //! `sys_lwcond_t` in guest memory: its lwmutex @0 (titles read it themselves) and an id @4.
    use super::{
        AtomicU32, ETIMEDOUT, OK, Ordering, PpuContext, answer, guest, lwcond, lwmutex, mutex,
    };

    pub fn create(c: &mut PpuContext) {
        static ID: AtomicU32 = AtomicU32::new(0x4C00_0001);
        let at = c.arg32(0);
        guest::w32(at, c.arg32(1));
        guest::w32(at + 4, ID.fetch_add(1, Ordering::Relaxed));
        answer(c, OK);
    }

    pub fn destroy(c: &mut PpuContext) {
        lwcond::forget(c.arg32(0));
        answer(c, OK);
    }

    pub fn signal(c: &mut PpuContext) {
        lwcond::signal(c.arg32(0), false);
        answer(c, OK);
    }

    pub fn signal_all(c: &mut PpuContext) {
        lwcond::signal(c.arg32(0), true);
        answer(c, OK);
    }

    /// Gives the lwmutex up at any depth, waits, and takes it back at the same one.
    pub fn wait(c: &mut PpuContext) {
        let (at, timeout_us) = (c.arg32(0), c.arg64(1));
        let m = guest::r32(at);
        // No condition or no mutex: nothing to wait on, and nothing changes.
        let Some(l) = lwmutex::slot(m).filter(|_| at != 0) else {
            answer(c, OK);
            return;
        };
        let (owner, depth) = mutex::owner(m);
        let signalled = lwcond::wait(at, timeout_us, || {
            mutex::own(m, 0, 0);
            l.unlock();
        });
        l.lock(None);
        mutex::own(m, owner, depth.max(1));
        answer(c, if signalled { OK } else { ETIMEDOUT });
    }
}

/// `sys_ppu_thread_get_id`: r3 = id out (u64*).
fn get_thread_id(c: &mut PpuContext) {
    let (out, id) = (c.arg32(0), thread(c));
    if out != 0 {
        guest::w32(out, 0);
        guest::w32(out + 4, id);
    }
    answer(c, OK);
}

/// Sizes of the memory blocks handed out, by id from [`FIRST_BLOCK`]: `sys_mmapper_search_and_map`
/// (lv2 337) lays them out by size.
static BLOCKS: Mutex<Vec<u32>> = Mutex::new(Vec::new());
const FIRST_BLOCK: u32 = 0x1000;

/// `sys_mmapper_allocate_memory(size, flags, id out)`: only an id, since the guest's memory is
/// all there.
fn allocate_memory(c: &mut PpuContext) {
    let (size, out) = (c.arg32(0), c.arg32(2));
    let mut blocks = lock(&BLOCKS);
    #[allow(clippy::cast_possible_truncation, reason = "nowhere near 2^32 blocks")]
    let id = FIRST_BLOCK + blocks.len() as u32;
    blocks.push(size);
    drop(blocks);
    if out != 0 {
        guest::w32(out, id);
    }
    answer(c, OK);
}

/// The size of memory block `id`, 0 for an unknown one.
pub fn block_size(id: u32) -> u32 {
    id.checked_sub(FIRST_BLOCK)
        .and_then(|i| lock(&BLOCKS).get(i as usize).copied())
        .unwrap_or(0)
}

/// `_sys_spu_image_import`: libsre loads the SPURS kernel with it.
fn image_import(c: &mut PpuContext) {
    // It has always answered success; the image it leaves is empty when there was none.
    let _ = crate::lv2::spu_image::import(c.arg32(0), c.arg32(1));
    answer(c, OK);
}

#[cfg(not(test))]
mod gcm {
    //! `_cellGcmInitBody`, which every game calls through `cellGcmInit`, and the callback a full
    //! command buffer makes.
    use super::{Mutex, OK, PpuContext, answer, bump};
    use crate::rsx::gcm::{self, World};

    unsafe extern "C" {
        fn ppu_register_function(addr: u64, f: super::hle::CtxFn);
    }

    /// A few control structures, below the main stack.
    fn alloc(size: u32, align: u32) -> u32 {
        static NEXT: Mutex<u32> = Mutex::new(0x0F80_0000);
        bump(&NEXT, size, align.max(16))
    }

    pub fn init(c: &mut PpuContext) {
        let [out, cmd, io_size, io] = [0, 1, 2, 3].map(|n| c.arg32(n));
        eprintln!(
            "[HLE] _cellGcmInitBody(ctx_out=0x{out:08X}, cmdSize=0x{cmd:X}, ioSize=0x{io_size:X}, ioAddr=0x{io:X})"
        );
        gcm::set_up_context(out, cmd, io_size, io, alloc);
        answer(c, OK);
    }

    unsafe extern "C" fn buffer_full(c: *mut PpuContext) {
        // SAFETY: the dispatcher passes the calling thread's context.
        let c = unsafe { &mut *c };
        gcm::recycle(c.arg32(0));
        answer(c, OK);
    }

    /// The game calls its GCM context's callback when the buffer is full; [`gcm::ring`] points
    /// that at this address.
    pub fn register() {
        // SAFETY: a constant by the time anything registers, and a function that lives for good.
        unsafe { ppu_register_function(gcm::Game.callback().into(), buffer_full) }
    }
}

macro_rules! handlers {
    ($($name:ident = $f:path;)*) => {$(
        unsafe extern "C" fn $name(c: *mut PpuContext) {
            // SAFETY: the dispatcher passes the calling thread's context.
            $f(unsafe { &mut *c });
        }
    )*};
}

handlers! {
    h_tls = initialize_tls;
    h_time = get_system_time;
    h_is_stack = is_stack;
    h_ok = ok;
    h_lwmutex_create = mutex::create;
    h_lwmutex_destroy = mutex::destroy;
    h_lwmutex_lock = mutex::lock;
    h_lwmutex_unlock = mutex::unlock;
    h_lwmutex_trylock = mutex::try_lock;
    h_lwcond_create = cond::create;
    h_lwcond_destroy = cond::destroy;
    h_lwcond_signal = cond::signal;
    h_lwcond_signal_all = cond::signal_all;
    h_lwcond_wait = cond::wait;
    h_thread_id = get_thread_id;
    h_allocate_memory = allocate_memory;
    h_image_import = image_import;
}

unsafe extern "C" fn fast_lock(c: *mut c_void) -> c_int {
    // SAFETY: the dispatcher passes the calling thread's context.
    c_int::from(mutex::lock_fast(unsafe { &mut *c.cast() }))
}

unsafe extern "C" fn fast_unlock(c: *mut c_void) -> c_int {
    // SAFETY: as `fast_lock`.
    c_int::from(mutex::unlock_fast(unsafe { &mut *c.cast() }))
}

const HANDLERS: [(&CStr, hle::CtxFn); 22] = [
    (c"sys_initialize_tls", h_tls),
    (c"sys_time_get_system_time", h_time),
    (c"sys_process_is_stack", h_is_stack),
    (c"_sys_process_atexitspawn", h_ok),
    (c"_sys_process_at_Exitspawn", h_ok),
    (c"sys_lwmutex_create", h_lwmutex_create),
    (c"sys_lwmutex_destroy", h_lwmutex_destroy),
    (c"sys_lwmutex_lock", h_lwmutex_lock),
    (c"sys_lwmutex_unlock", h_lwmutex_unlock),
    (c"sys_lwmutex_trylock", h_lwmutex_trylock),
    (c"sys_lwcond_create", h_lwcond_create),
    (c"sys_lwcond_destroy", h_lwcond_destroy),
    (c"sys_lwcond_signal", h_lwcond_signal),
    (c"sys_lwcond_signal_all", h_lwcond_signal_all),
    (c"sys_lwcond_wait", h_lwcond_wait),
    (c"sys_ppu_thread_get_id", h_thread_id),
    (c"sys_mmapper_allocate_memory", h_allocate_memory),
    (c"sys_mmapper_map_memory", h_ok),
    (c"sys_mmapper_unmap_memory", h_ok),
    (c"sys_mmapper_free_memory", h_ok),
    (c"_sys_spu_image_import", h_image_import),
    // Its number is known, not its name's hash.
    (c"_cellGcmInitBody", h_gcm_init),
];
const GCM_INIT_NID: u32 = 0x15BA_E46B;
const IMAGE_IMPORT_NID: u32 = 0xEBE5_F72F;

unsafe extern "C" fn h_gcm_init(c: *mut PpuContext) {
    #[cfg(not(test))]
    // SAFETY: the dispatcher passes the calling thread's context.
    gcm::init(unsafe { &mut *c });
    #[cfg(test)]
    let _ = c;
}

fn number(name: &CStr) -> u32 {
    match name.to_bytes() {
        b"_cellGcmInitBody" => GCM_INIT_NID,
        b"_sys_spu_image_import" => IMAGE_IMPORT_NID,
        n => crate::hle::nid(n),
    }
}

/// Every handler that is all Rust, with its import number and name.
pub fn handlers() -> impl Iterator<Item = (u32, &'static CStr, hle::CtxFn)> {
    HANDLERS
        .into_iter()
        .map(|(name, f)| (number(name), name, f))
}

pub mod ffi {
    //! What C and the game glue call.
    use super::{PpuContext, fast_lock, fast_unlock, handlers, hle, hle_fast, number};
    use crate::lv2::ppu_thread::ffi::{sys_ppu_thread_create, sys_ppu_thread_exit};

    /// The syscalls return their result; an import leaves it in r3.
    unsafe extern "C" fn create(c: *mut PpuContext) {
        // SAFETY: the dispatcher passes the calling thread's context.
        unsafe { (*c).gpr[3] = sys_ppu_thread_create(c).cast_unsigned() }
    }

    /// On any thread but the main one this never returns: the thread's start takes over, and the
    /// frames in between own nothing.
    unsafe extern "C" fn exit(c: *mut PpuContext) {
        // SAFETY: as `create`.
        unsafe { (*c).gpr[3] = sys_ppu_thread_exit(c).cast_unsigned() }
    }

    /// `void ppu_sysprx_register(void)`: called by the game's glue at start.
    #[unsafe(no_mangle)]
    pub extern "C" fn ppu_sysprx_register() {
        for (nid, name, f) in handlers() {
            hle::register_c_ctx(nid, name, f);
        }
        let _ = hle_fast::register(number(c"sys_lwmutex_lock"), fast_lock);
        let _ = hle_fast::register(number(c"sys_lwmutex_unlock"), fast_unlock);
        for (name, f) in [
            (c"sys_ppu_thread_create", create as hle::CtxFn),
            (c"sys_ppu_thread_exit", exit),
        ] {
            hle::register_c_ctx(number(name), name, f);
        }
        #[cfg(not(test))]
        {
            super::gcm::register();
            crate::libs::misc::avconf::avconf_register_ctx();
        }
    }
}

#[cfg(test)]
mod tests;

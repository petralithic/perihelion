//! lv2 event ports (syscalls 134-138), ported from `runtime/syscalls/sys_event.c`.
//!
//! A port remembers the queue it was connected to by id and generation, so once that queue is
//! destroyed the port is simply unconnected: no sweep over the ports, and no delivery into
//! whatever queue takes the id next.

use std::sync::{Mutex as HostMutex, MutexGuard, PoisonError};

use super::cell::{EAGAIN, EBUSY, EISCONN, ENOTCONN, ESRCH, OK};
use super::event_queue::{self as queue, Event, Refused};

/// Ports alive at once.
pub const MAX: usize = 256;

/// A queue id and the generation it had when the port was connected.
type Link = (u32, u32);

#[derive(Clone, Copy)]
struct Port {
    /// The source its events carry.
    name: u64,
    link: Option<Link>,
}

static TABLE: [HostMutex<Option<Port>>; MAX] = [const { HostMutex::new(None) }; MAX];

fn lock(m: &'static HostMutex<Option<Port>>) -> MutexGuard<'static, Option<Port>> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

fn slot(id: u32) -> Option<MutexGuard<'static, Option<Port>>> {
    TABLE
        .get(usize::try_from(id).ok()?.checked_sub(1)?)
        .map(lock)
}

fn connected(link: Option<Link>) -> bool {
    link.is_some_and(|(q, generation)| queue::generation(q) == Some(generation))
}

/// `sys_event_port_create`: a port whose events carry `name` as their source.
///
/// # Errors
/// `EAGAIN` when all [`MAX`] are in use.
pub fn create(name: u64) -> Result<u32, i32> {
    for (id, m) in (1..).zip(&TABLE) {
        let mut p = lock(m);
        if p.is_none() {
            *p = Some(Port { name, link: None });
            return Ok(id);
        }
    }
    Err(EAGAIN)
}

/// `sys_event_port_destroy`.
#[must_use]
pub fn destroy(id: u32) -> i32 {
    if slot(id).and_then(|mut p| p.take()).is_some() {
        OK
    } else {
        ESRCH
    }
}

/// `sys_event_port_connect_local`: `EISCONN` while connected to a live queue.
#[must_use]
pub fn connect(id: u32, queue: u32) -> i32 {
    let Some(mut s) = slot(id) else {
        return ESRCH;
    };
    let (Some(p), Some(generation)) = (s.as_mut(), queue::generation(queue)) else {
        return ESRCH;
    };
    if connected(p.link) {
        return EISCONN;
    }
    p.link = Some((queue, generation));
    OK
}

/// `sys_event_port_disconnect`: `ENOTCONN` when it is connected to no live queue.
#[must_use]
pub fn disconnect(id: u32) -> i32 {
    let Some(mut s) = slot(id) else {
        return ESRCH;
    };
    let Some(p) = s.as_mut() else {
        return ESRCH;
    };
    if connected(p.link.take()) {
        OK
    } else {
        ENOTCONN
    }
}

/// The port's name and link, copied out: a send holds no port lock while it queues.
fn target(id: u32) -> Result<(u64, Link), i32> {
    let p = slot(id).and_then(|p| *p).ok_or(ESRCH)?;
    p.link.map(|l| (p.name, l)).ok_or(ENOTCONN)
}

const fn sent(r: Result<(), Refused>) -> i32 {
    match r {
        Ok(()) => OK,
        Err(Refused::Full) => EBUSY,
        Err(Refused::Gone) => ENOTCONN,
    }
}

/// `sys_event_port_send`: `EBUSY` when the queue is full, `ENOTCONN` without one.
#[must_use]
pub fn send(id: u32, data: [u64; 3]) -> i32 {
    match target(id) {
        Ok((source, (q, generation))) => {
            sent(queue::push_to(q, generation, Event { source, data }))
        }
        Err(e) => e,
    }
}

pub mod ffi {
    //! The syscall handlers as `lv2_syscall_register` takes them.
    use std::sync::OnceLock;
    use std::sync::atomic::{AtomicU32, Ordering};

    use super::super::cell::{EBUSY, OK, env_on, ret, verbose};
    use super::super::event_queue::{Event, ffi::push_to};
    use crate::hle::guest;
    use crate::ppu::context::PpuContext;

    /// Writes the guest call stack of `ctx` to the log.
    pub(crate) fn dump_stack(ctx: *mut PpuContext, tag: &str) {
        #[cfg(not(test))]
        if let Ok(tag) = std::ffi::CString::new(tag) {
            unsafe extern "C" {
                fn ppu_dump_guest_stack(ctx: *mut PpuContext, tag: *const std::ffi::c_char);
            }
            // SAFETY: the calling thread's context and a string that outlives the call.
            unsafe { ppu_dump_guest_stack(ctx, tag.as_ptr()) }
        }
        #[cfg(test)]
        let _ = (ctx, tag);
    }

    /// `RD_SPU_INTERP`: persistent SPU workers run in the interpreter, one run per event sent to
    /// or awaited from their queues (`spu_dispatch_frame_by_queue`, which does nothing without
    /// it).
    pub(crate) fn interpreted_workers() -> bool {
        static ON: OnceLock<bool> = OnceLock::new();
        env_on(&ON, "RD_SPU_INTERP")
    }

    /// Runs the interpreted worker that completes into queue `id`; false when there is none.
    #[allow(clippy::missing_const_for_fn, reason = "const only in test builds")]
    pub(crate) fn run_worker(id: u32, work: u32) -> bool {
        #[cfg(not(test))]
        {
            unsafe extern "C" {
                fn spu_dispatch_frame_by_queue(comp_queue: u32, work_ea: u32) -> i32;
            }
            // SAFETY: a plain call into the SPU thread layer.
            unsafe { spu_dispatch_frame_by_queue(id, work) != 0 }
        }
        #[cfg(test)]
        {
            let _ = (id, work);
            false
        }
    }

    /// Offers an event to the interpreted worker behind queue `q`, whose completion queue is the
    /// next one. The worker's `sys_spu_thread_receive_event` reads the event staged here. True
    /// when a worker took it: nothing else drains its start queue, so it must not be queued too.
    #[allow(clippy::missing_const_for_fn, reason = "const only in test builds")]
    fn offer_to_worker(q: u32, data: [u64; 3]) -> bool {
        #[cfg(not(test))]
        {
            unsafe extern "C" {
                static g_spu_pending_evt: [AtomicU32; 3];
                static g_spu_pending_evt_valid: AtomicU32;
            }
            #[allow(
                clippy::cast_possible_truncation,
                reason = "an SPU takes the low words"
            )]
            let words = data.map(|d| d as u32);
            // SAFETY: C globals of the same size and alignment (`spu_interp.c`).
            let (staged, valid) = unsafe { (&g_spu_pending_evt, &g_spu_pending_evt_valid) };
            for (s, w) in staged.iter().zip(words) {
                s.store(w, Ordering::Relaxed);
            }
            valid.store(1, Ordering::Release);
            let taken = run_worker(q + 1, words[1]);
            if !taken {
                valid.store(0, Ordering::Release);
            }
            taken
        }
        #[cfg(test)]
        {
            let _ = (q, data);
            false
        }
    }

    /// `int64_t sys_event_port_create(ppu_context*)`: r3 = id out (u32*), r4 = type, r5 = name.
    ///
    /// # Safety
    /// `ctx` is the calling thread's context.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn sys_event_port_create(ctx: *mut PpuContext) -> i64 {
        // SAFETY: the caller's contract.
        let c = unsafe { &*ctx };
        let name = c.arg64(2);
        match super::create(name) {
            Ok(id) => {
                if c.arg32(0) != 0 {
                    guest::w32(c.arg32(0), id);
                }
                eprintln!(
                    "[evt] port_create -> id={id} type={} name=0x{name:X}",
                    c.arg32(1)
                );
                0
            }
            Err(e) => ret(e),
        }
    }

    /// `int64_t sys_event_port_destroy(ppu_context*)`: r3 = id.
    ///
    /// # Safety
    /// As [`sys_event_port_create`].
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn sys_event_port_destroy(ctx: *mut PpuContext) -> i64 {
        // SAFETY: the caller's contract.
        ret(super::destroy(unsafe { &*ctx }.arg32(0)))
    }

    /// `int64_t sys_event_port_connect_local(ppu_context*)`: r3 = id, r4 = queue id.
    ///
    /// # Safety
    /// As [`sys_event_port_create`].
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn sys_event_port_connect_local(ctx: *mut PpuContext) -> i64 {
        // SAFETY: the caller's contract.
        let c = unsafe { &*ctx };
        let r = super::connect(c.arg32(0), c.arg32(1));
        eprintln!(
            "[evt] port_connect_local(port={} -> q={}) -> 0x{r:08X}",
            c.arg32(0),
            c.arg32(1)
        );
        ret(r)
    }

    /// `int64_t sys_event_port_disconnect(ppu_context*)`: r3 = id.
    ///
    /// # Safety
    /// As [`sys_event_port_create`].
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn sys_event_port_disconnect(ctx: *mut PpuContext) -> i64 {
        // SAFETY: the caller's contract.
        ret(super::disconnect(unsafe { &*ctx }.arg32(0)))
    }

    /// `PS3_EVT_SEND_STACK`: the guest stack of the first send on each port.
    fn send_stack(ctx: *mut PpuContext, port: u32) {
        static ON: OnceLock<bool> = OnceLock::new();
        static SEEN: AtomicU32 = AtomicU32::new(0);
        if env_on(&ON, "PS3_EVT_SEND_STACK") {
            let bit = 1 << (port & 7);
            if SEEN.fetch_or(bit, Ordering::Relaxed) & bit == 0 {
                dump_stack(ctx, &format!("port_send producer port={port}"));
            }
        }
    }

    /// `int64_t sys_event_port_send(ppu_context*)`: r3 = id, r4..r6 = data.
    ///
    /// # Safety
    /// As [`sys_event_port_create`].
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn sys_event_port_send(ctx: *mut PpuContext) -> i64 {
        // SAFETY: the caller's contract.
        let c = unsafe { &*ctx };
        let (id, data) = (c.arg32(0), [c.arg64(1), c.arg64(2), c.arg64(3)]);
        send_stack(ctx, id);
        if verbose() {
            let [a, b, c] = data;
            eprintln!("[evt] port_send(port={id} data=0x{a:X}/0x{b:X}/0x{c:X})");
        }
        let r = match super::target(id) {
            Ok((source, (q, generation))) => {
                if interpreted_workers() && offer_to_worker(q, data) {
                    return 0;
                }
                super::sent(push_to(q, generation, Event { source, data }))
            }
            Err(e) => e,
        };
        if r != OK {
            let why = if r == EBUSY { " (queue full)" } else { "" };
            eprintln!("[evt] port_send(port={id}) -> 0x{r:08X}{why}");
        }
        ret(r)
    }
}

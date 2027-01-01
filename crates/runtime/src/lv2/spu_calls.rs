//! The SPU system calls as the guest makes them, and what a running SPU asks of lv2 through its
//! interrupting mailbox. The threads themselves are `spu_group.rs`, their programs `spu_image.rs`.

use super::cell::{EFAULT, EINVAL, ENOTCONN, ESRCH, OK, Table, first, ret};
use super::{event_flag, spu_group as group, spu_image as image};
use crate::hle::guest;
use crate::ppu::context::PpuContext;
use crate::spu::channel::Channel;
use crate::spu::mfc::ctx::SpuCtx;
use crate::spu::raw;
use std::sync::atomic::AtomicU32;

/// The four u64 arguments of a thread at `ea`.
fn arguments(ea: u32) -> [u64; 4] {
    std::array::from_fn(|i| {
        if ea == 0 {
            0
        } else {
            guest::r64(ea.wrapping_add(i as u32 * 8))
        }
    })
}

/// Writes a result, unless the guest passed no place for it.
fn out(ea: u32, v: u32) {
    if ea != 0 {
        guest::w32(ea, v);
    }
}

fn result(r: Result<(), i32>) -> i32 {
    r.err().unwrap_or(OK)
}

/// 169: how many SPUs the title wants. They are host threads, so there is nothing to set aside.
fn initialize(c: &mut PpuContext) -> i32 {
    eprintln!(
        "[SPU] initialize(nspu={}, nrawspu={})",
        c.arg32(0),
        c.arg32(1)
    );
    OK
}

/// 156: r3 = image out, r4 = path.
fn image_open(c: &mut PpuContext) -> i32 {
    let (to, path) = (c.arg32(0), c.arg32(1));
    if path == 0 {
        if to != 0 {
            guest::write(to, [1, 0, 0, 0].map(u32::to_be_bytes).as_flattened());
        }
        return OK;
    }
    let path = guest::cstr(path, 1024);
    result(image::open(to, &String::from_utf8_lossy(&path)))
}

/// 157: r3 = image out, r4 = the ELF.
fn image_import(c: &mut PpuContext) -> i32 {
    result(image::import(c.arg32(0), c.arg32(1)))
}

/// 170: r3 = id out, r4 = threads, r5 = priority, r6 = attributes: name length @0, name @4,
/// type @8.
fn group_create(c: &mut PpuContext) -> i32 {
    let (to, count, attributes) = (c.arg32(0), c.arg32(1), c.arg32(3));
    let name = match attributes {
        0 => Vec::new(),
        a => match (guest::r32(a), guest::r32(a.wrapping_add(4))) {
            (0, _) | (_, 0) => Vec::new(),
            (_, name) => guest::cstr(name, 31),
        },
    };
    let name = String::from_utf8_lossy(&name).into_owned();
    match group::create(count, name.clone()) {
        Ok(id) => {
            out(to, id);
            eprintln!(
                "[SPU] group_create -> id=0x{id:X} num={count} prio={} name={name}",
                c.arg32(2).cast_signed()
            );
            OK
        }
        Err(e) => {
            eprintln!("[SPU] group_create: out of groups");
            e
        }
    }
}

/// 171: r3 = group.
fn group_destroy(c: &mut PpuContext) -> i32 {
    let r = group::destroy(c.arg32(0));
    eprintln!("[SPU] group_destroy id=0x{:X} -> 0x{r:X}", c.arg32(0));
    r
}

/// 172: r3 = thread id out, r4 = group, r5 = which of its threads, r6 = image, r7 = attributes,
/// r8 = arguments.
fn thread_initialize(c: &mut PpuContext) -> i32 {
    let [to, id, slot, image, _, args] = std::array::from_fn(|i| c.arg32(i));
    let program = image::Image::read(image);
    let entry = program.entry;
    match group::initialize(id, slot, program, args, arguments(args)) {
        Ok(tid) => {
            out(to, tid);
            eprintln!(
                "[SPU] thread_init group=0x{id:X} index={slot} img=0x{image:08X} args=0x{args:08X} -> tid=0x{tid:X} entry=0x{entry:08X}"
            );
            OK
        }
        Err(e) => {
            eprintln!("[SPU] thread_init group=0x{id:X} index={slot} -> 0x{e:X}");
            e
        }
    }
}

/// 173: r3 = group.
fn group_start(c: &mut PpuContext) -> i32 {
    group::start(c.arg32(0))
}

/// 177: r3 = group, r4 = the status it ends with.
fn group_terminate(c: &mut PpuContext) -> i32 {
    let (id, status) = (c.arg32(0), c.arg32(1).cast_signed());
    group::terminate(id, status);
    eprintln!("[SPU] group_terminate id=0x{id:X} status={status}");
    OK
}

/// 178: r3 = group, r4 = cause out, r5 = status out. The join comes first and the pointers are
/// looked at after it: SPURS's handler thread joins its kernel's group with two nulls and stops
/// the title unless the answer is `EFAULT`.
fn group_join(c: &mut PpuContext) -> i32 {
    let (id, cause, status) = (c.arg32(0), c.arg32(1), c.arg32(2));
    let Some(exit) = group::join(id) else {
        // Titles probe with ids that are gone; those ended well.
        out(cause, group::ALL_THREADS_EXIT);
        out(status, 0);
        return OK;
    };
    eprintln!(
        "[SPU] group_join id=0x{id:X} cause={} status={}",
        exit.cause, exit.status
    );
    if cause == 0 || status == 0 {
        return EFAULT;
    }
    guest::w32(cause, exit.cause);
    guest::w32(status, exit.status.cast_unsigned());
    OK
}

/// 165: r3 = thread, r4 = status out.
fn exit_status(c: &mut PpuContext) -> i32 {
    result(group::exit_status(c.arg32(0)).map(|v| out(c.arg32(1), v.cast_unsigned())))
}

/// 166: r3 = thread, r4 = arguments.
fn set_argument(c: &mut PpuContext) -> i32 {
    let (tid, ea) = (c.arg32(0), c.arg32(1));
    group::set_argument(tid, ea, arguments(ea));
    OK
}

/// 181: r3 = thread, r4 = address, r5 = value, r6 = 1, 2, 4 or 8 bytes of it.
fn write_ls(c: &mut PpuContext) -> i32 {
    let (at, bytes) = (c.arg32(1), c.arg64(2).to_be_bytes());
    let Some(ctx) = group::context(c.arg32(0)) else {
        return ESRCH;
    };
    let [.., a] = bytes;
    let [.., a2, b2] = bytes;
    let [_, _, _, _, a4, b4, c4, d4] = bytes;
    let fits = match c.arg32(3) {
        1 => ctx.write_ls(at, [a]),
        2 => ctx.write_ls(at, [a2, b2]),
        4 => ctx.write_ls(at, [a4, b4, c4, d4]),
        8 => ctx.write_ls(at, bytes),
        _ => false,
    };
    if fits { OK } else { EINVAL }
}

/// 182: r3 = thread, r4 = address, r5 = value out (always a u64), r6 = 1, 2, 4 or 8 bytes. A SPURS
/// job chain's handle stands for the local store of its last job: SPURS's printf server reads its
/// format string there.
fn read_ls(c: &mut PpuContext) -> i32 {
    let (tid, at, to, size) = (c.arg32(0), c.arg32(1), c.arg32(2), c.arg32(3));
    if to == 0 {
        return EFAULT;
    }
    let job = crate::spurs::job::spurs_job_ls_for_handle(tid);
    let value = if job.is_null() {
        let Some(ctx) = group::context(tid) else {
            return ESRCH;
        };
        match size {
            1 => ctx.read_ls(at).map(|b| u64::from(u8::from_be_bytes(b))),
            2 => ctx.read_ls(at).map(|b| u64::from(u16::from_be_bytes(b))),
            4 => ctx.read_ls(at).map(|b| u64::from(u32::from_be_bytes(b))),
            8 => ctx.read_ls(at).map(u64::from_be_bytes),
            _ => None,
        }
    } else {
        let end = at.checked_add(size);
        end.filter(|&e| size <= 8 && e as usize <= crate::spu::ls::LS_SIZE)
            .map(|end| {
                (at..end).fold(0, |v, i| {
                    // SAFETY: a job's local store, in bounds.
                    v << 8 | u64::from(unsafe { job.add(i as usize).read_volatile() })
                })
            })
    };
    value.map_or(EINVAL, |v| {
        guest::w64(to, v);
        OK
    })
}

/// 184: r3 = thread, or a SPURS lane's id; r4 = register 0 or 1; r5 = value.
fn write_snr(c: &mut PpuContext) -> i32 {
    static MISSING: AtomicU32 = AtomicU32::new(0);
    let (tid, n, v) = (c.arg32(0), c.arg32(1), c.arg32(2));
    if n > 1 {
        return EINVAL;
    }
    if crate::spurs::instance::spurs_hle_write_snr(tid, n, v) != 0
        || group::signal(tid, n as usize, v)
    {
        return OK;
    }
    if first(&MISSING, 12) {
        eprintln!(
            "[SPU] write_snr tid=0x{tid:X} snr{} <- 0x{v:08X}: no such thread",
            n + 1
        );
    }
    ESRCH
}

/// 185: r3 = group, r4 = queue, r5 = event type.
fn group_connect_event(c: &mut PpuContext) -> i32 {
    let (id, queue, kind) = (c.arg32(0), c.arg32(1), c.arg32(2));
    let r = group::group_connect(id, queue, kind);
    eprintln!(
        "[SPU] group_connect_event group=0x{id:X} queue=0x{queue:X} et=0x{kind:X} -> 0x{r:X}"
    );
    r
}

/// 186: r3 = group, r4 = event type.
fn group_disconnect_event(c: &mut PpuContext) -> i32 {
    let (id, kind) = (c.arg32(0), c.arg32(1));
    group::group_disconnect(id, kind);
    eprintln!("[SPU] group_disconnect_event group=0x{id:X} et=0x{kind:X}");
    OK
}

/// 187: r3 = thread, r4 = configuration.
fn set_config(c: &mut PpuContext) -> i32 {
    group::set_config(c.arg32(0), c.arg64(1))
}

/// 188: r3 = thread, r4 = configuration out (u64*).
fn get_config(c: &mut PpuContext) -> i32 {
    group::config(c.arg32(0)).map_or(ESRCH, |v| {
        if c.arg32(1) != 0 {
            guest::w64(c.arg32(1), v);
        }
        OK
    })
}

/// 190: r3 = thread, r4 = word.
fn write_mailbox(c: &mut PpuContext) -> i32 {
    group::mail(c.arg32(0), c.arg32(1))
}

/// 191: r3 = thread, r4 = queue, r5 = event type, r6 = SPU port.
fn connect_event(c: &mut PpuContext) -> i32 {
    let (tid, queue, port) = (c.arg32(0), c.arg32(1), c.arg32(3));
    let r = group::connect(tid, queue, port);
    eprintln!(
        "[SPU] thread_connect_event tid=0x{tid:X} queue=0x{queue:X} spup=0x{port:X} -> 0x{r:X}"
    );
    r
}

/// 192: r3 = thread, r4 = event type, r5 = SPU port.
fn disconnect_event(c: &mut PpuContext) -> i32 {
    let (tid, port) = (c.arg32(0), c.arg32(2));
    let r = group::disconnect(tid, port);
    eprintln!("[SPU] thread_disconnect_event tid=0x{tid:X} spup=0x{port:X} -> 0x{r:X}");
    r
}

/// 251: r3 = group, r4 = queue, r5 = the ports to choose from, r6 = the chosen one out (u8*).
fn group_connect_ports(c: &mut PpuContext) -> i32 {
    let (id, queue, to) = (c.arg32(0), c.arg32(1), c.arg32(3));
    let ports = c.arg64(2);
    if to == 0 && ports != 0 && group::exists(id) {
        return EFAULT;
    }
    result(group::group_connect_ports(id, queue, ports).map(|port| guest::w8(to, port)))
}

/// 252: r3 = group, r4 = SPU port.
fn group_disconnect_ports(c: &mut PpuContext) -> i32 {
    group::group_disconnect_port(c.arg32(0), c.arg32(1))
}

/// Calls that succeed and do nothing here: an image holds nothing to give back (158), a group can't
/// be suspended, resumed or yield (174 to 176), and the events a thread sends by key (193, 194)
/// aren't modelled.
fn nothing(_: &mut PpuContext) -> i32 {
    OK
}

macro_rules! calls {
    ($($num:literal $f:ident)*) => {
        /// Registers the SPU calls.
        pub fn register(t: &mut Table) {
            $(t.set($num, {
                unsafe extern "C" fn call(ctx: *mut PpuContext) -> i64 {
                    // SAFETY: the dispatcher passes the calling thread's context.
                    ret($f(unsafe { &mut *ctx }))
                }
                call
            });)*
        }
    };
}

calls! {
    156 image_open
    157 image_import
    158 nothing
    165 exit_status
    166 set_argument
    169 initialize
    170 group_create
    171 group_destroy
    172 thread_initialize
    173 group_start
    174 nothing
    175 nothing
    176 nothing
    177 group_terminate
    178 group_join
    181 write_ls
    182 read_ls
    184 write_snr
    185 group_connect_event
    186 group_disconnect_event
    187 set_config
    188 get_config
    190 write_mailbox
    191 connect_event
    192 disconnect_event
    193 nothing
    194 nothing
    251 group_connect_ports
    252 group_disconnect_ports
}

/// What the top byte of an SPU's interrupting mailbox word asks for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Request {
    /// `sys_spu_thread_send_event` and `throw_event`: only the first is answered.
    Event { port: u32, answered: bool },
    /// `sys_event_flag_set_bit` and its form that does not wait for the answer.
    Flag { answered: bool },
}

impl Request {
    const fn of(word: u32) -> Option<Self> {
        match word >> 24 {
            code @ 0..64 => Some(Self::Event {
                port: code,
                answered: true,
            }),
            code @ 64..128 => Some(Self::Event {
                port: code - 64,
                answered: false,
            }),
            128 => Some(Self::Flag { answered: true }),
            192 => Some(Self::Flag { answered: false }),
            _ => None,
        }
    }
}

/// Serves the request in `word`, which `spu` wrote to its interrupting mailbox with data in the
/// plain one. False when it asks nothing of lv2.
///
/// # Safety
/// `spu` is the calling SPU's context.
pub unsafe fn request(spu: *mut SpuCtx, word: u32) -> bool {
    static UNBOUND: AtomicU32 = AtomicU32::new(0);
    // SAFETY: the caller's contract.
    if unsafe { raw::owns(spu) } {
        return false;
    }
    let Some(request) = Request::of(word) else {
        return false;
    };
    // SAFETY: the caller's contract.
    let (group, tid) = unsafe { ((*spu).spu_group_id, (*spu).spu_id) };
    // An SPU of no group runs under SPURS. Its events go through the ports SPURS bound, and the
    // rest is not lv2's.
    let spurs = match (group, request) {
        (0, Request::Event { port, .. }) => match crate::spurs::instance::spurs_port_queue(port) {
            0 => {
                if first(&UNBOUND, 16) {
                    eprintln!(
                        "[spu-evt] SPURS user event on unbound port {port} dropped (value=0x{word:08X})"
                    );
                }
                return false;
            }
            q => Some(q),
        },
        (0, Request::Flag { .. }) => return false,
        _ => None,
    };
    // SAFETY: as above.
    let data = unsafe { Channel::pop(&raw mut (*spu).ch_out_mbox) };
    let low = word & 0xFF_FFFF;
    let (Request::Event { answered, .. } | Request::Flag { answered }) = request;
    let answer = |code: i32| {
        if answered {
            // SAFETY: as above.
            unsafe { Channel::push(&raw mut (*spu).ch_in_mbox, code.cast_unsigned(), usize::MAX) };
        }
    };
    match (request, data) {
        (_, None) => answer(EINVAL),
        (Request::Flag { .. }, Some(_)) if low >= 64 => answer(EINVAL),
        (Request::Flag { .. }, Some(flag)) => {
            group::undivided(group, || answer(event_flag::set(flag, 1 << low)));
        }
        (Request::Event { port, .. }, Some(data)) => match spurs {
            Some(q) => answer(spurs_event(q, tid, port, low, data)),
            None => group::user_event(group, tid, port, word, data, answer),
        },
    }
    true
}

/// A user event of an SPU under SPURS, to the queue SPURS bound its port to.
fn spurs_event(q: u32, tid: u32, port: u32, low: u32, data: u32) -> i32 {
    use super::cell::EBUSY;
    use super::event_queue::ffi::sys_event_queue_push_by_id;
    let word = u64::from(port) << 32 | u64::from(low);
    match sys_event_queue_push_by_id(
        q,
        0xFFFF_FFFF_5350_5501,
        u64::from(tid),
        word,
        u64::from(data),
    ) {
        0 => OK,
        -1 => EBUSY,
        _ => ENOTCONN,
    }
}

pub mod ffi {
    //! For the C runtime (the C tests) and a port's stand-ins (`ps3emu/spu_fallback.h`).
    use super::{SpuCtx, group, raw};
    use std::ffi::c_int;

    /// Installed as `g_spu_user_event_hook`.
    ///
    /// # Safety
    /// `spu` is the calling SPU's context.
    pub unsafe extern "C" fn user_event(spu: *mut SpuCtx, word: u32) -> c_int {
        // SAFETY: the caller's contract.
        c_int::from(unsafe { super::request(spu, word) })
    }

    /// Installed as `g_spu_out_mbox_hook`.
    pub extern "C" fn out_word(group: u32, tid: u32, interrupt: c_int, value: u32) {
        if group == raw::GROUP {
            raw::interrupting_word(tid);
        } else {
            group::out_word(group, tid, value, interrupt != 0);
        }
    }

    /// Tells the C channels where an SPU's requests go.
    #[cfg(not(test))]
    pub fn install() {
        use crate::spu::hooks;
        use std::sync::atomic::Ordering::Release;
        hooks::g_spu_user_event_hook.store(user_event as *mut std::ffi::c_void, Release);
        hooks::g_spu_out_mbox_hook.store(out_word as *mut std::ffi::c_void, Release);
    }

    /// `uint8_t* spu_thread_get_local_store(uint32_t tid)`: the thread's 256 KB, null for no such
    /// thread. It lasts until the thread's group is destroyed.
    #[unsafe(no_mangle)]
    pub extern "C" fn spu_thread_get_local_store(tid: u32) -> *mut u8 {
        group::context(tid).map_or(std::ptr::null_mut(), |c| c.ls())
    }

    /// `uint32_t spu_thread_local_store_size(void)`.
    #[unsafe(no_mangle)]
    pub extern "C" fn spu_thread_local_store_size() -> u32 {
        crate::spu::ls::LS_SIZE as u32
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::spu::lifted_thread::Context;

    #[test]
    fn requests_by_the_top_byte() {
        let event = |port, answered| Some(Request::Event { port, answered });
        assert_eq!(Request::of(0x2A00_0001), event(0x2A, true));
        assert_eq!(Request::of(0x5100_0000), event(0x11, false));
        assert_eq!(
            Request::of(0x8000_0000),
            Some(Request::Flag { answered: true })
        );
        assert_eq!(
            Request::of(0xC000_003F),
            Some(Request::Flag { answered: false })
        );
        assert_eq!(Request::of(0x8100_0000), None);
    }

    /// A request from an SPU of a group, and its answer.
    fn ask(data: Option<u32>, word: u32) -> (bool, Vec<u32>) {
        let c = Context::new();
        // SAFETY: a live context.
        unsafe {
            (*c.ptr()).spu_group_id = 0xDEAD;
            if let Some(d) = data {
                Channel::push(&raw mut (*c.ptr()).ch_out_mbox, d, 1);
            }
            (request(c.ptr(), word), c.unread())
        }
    }

    #[test]
    fn a_task_exit_sets_its_bit_of_an_event_flag() {
        let flag = event_flag::create(0).expect("a flag");
        assert_eq!(ask(Some(flag), 0x8000_0002), (true, vec![0]));
        assert_eq!(ask(Some(flag), 0xC000_003F), (true, vec![]));
        assert_eq!(event_flag::get(flag), Ok(1 << 63 | 4));
        let refused = |e: i32| (true, vec![e.cast_unsigned()]);
        assert_eq!(ask(Some(flag), 0x8000_0040), refused(EINVAL));
        assert_eq!(ask(None, 0x8000_0002), refused(EINVAL));
        assert_eq!(event_flag::destroy(flag), OK);
        assert_eq!(ask(Some(flag), 0x8000_0002), refused(ESRCH));
        assert_eq!(ask(Some(1), 0x8100_0000), (false, vec![]));
    }
}

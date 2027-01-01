//! lv2's calls for raw SPUs and for the threads that serve their interrupts, and the two of
//! sysPrxForUser that load a raw SPU's program.
//!
//! The answers for an SPU that isn't there and for having none left are the C's, which had them
//! from no document.

use super::{CLASSES, COUNT, Mailbox, State, created, interrupts};
use crate::hle::err;
use crate::hle::guest;
use crate::lv2::cell::{EINVAL, ENOMEM, OK, Table, ret};
use crate::lv2::{ppu_thread, spu_image};
use crate::ppu::context::PpuContext;

const ENOENT: i32 = err(0x8001_0006);

fn done(ok: bool) -> i32 {
    if ok { OK } else { EINVAL }
}

/// Runs `f` on the state of the SPU in r3, with the interrupt class in r4.
fn with_class(c: &PpuContext, f: impl FnOnce(&mut State, usize)) -> i32 {
    let class = c.arg32(1) as usize;
    done(
        class < CLASSES
            && created(c.arg32(0))
                .map(|spu| f(&mut spu.state(), class))
                .is_some(),
    )
}

/// 160: r3 = id out, r4 = attributes, which nothing reads.
fn create(c: &mut PpuContext) -> i32 {
    let Some(n) = super::create() else {
        eprintln!("[spu-raw] create: all {COUNT} are taken");
        return ENOMEM;
    };
    if c.arg32(0) != 0 {
        guest::w32(c.arg32(0), n);
    }
    OK
}

/// 161: r3 = id.
fn destroy(c: &mut PpuContext) -> i32 {
    done(super::destroy(c.arg32(0)))
}

/// 150: r3 = id, r4 = class, r5 = hardware thread, r6 = tag out.
fn create_interrupt_tag(c: &mut PpuContext) -> i32 {
    let tag = created(c.arg32(0)).and_then(|_| interrupts::tag(c.arg32(0), c.arg32(1)));
    tag.map_or(EINVAL, |tag| {
        if c.arg32(3) != 0 {
            guest::w32(c.arg32(3), tag);
        }
        OK
    })
}

/// 151: r3 = id, r4 = class, r5 = mask.
fn set_interrupt_mask(c: &mut PpuContext) -> i32 {
    let mask = c.arg32(2);
    let r = with_class(c, |s, class| s.int_mask[class] = mask);
    interrupts::changed();
    r
}

/// Writes what `f` reads to the u64 at r5.
fn read_class(c: &PpuContext, f: impl FnOnce(&State, usize) -> u32) -> i32 {
    let mut v = 0;
    let r = with_class(c, |s, class| v = f(s, class));
    if r == OK && c.arg32(2) != 0 {
        guest::w64(c.arg32(2), v.into());
    }
    r
}

/// 152: r3 = id, r4 = class, r5 = mask out (u64*).
fn get_interrupt_mask(c: &mut PpuContext) -> i32 {
    read_class(c, |s, class| s.int_mask[class])
}

/// 153: r3 = id, r4 = class, r5 = the bits to clear.
fn clear_interrupt_status(c: &mut PpuContext) -> i32 {
    let bits = c.arg32(2);
    with_class(c, |s, class| s.int_status[class] &= !bits)
}

/// 154: r3 = id, r4 = class, r5 = the unmasked status out (u64*).
fn get_interrupt_status(c: &mut PpuContext) -> i32 {
    read_class(c, |s, class| s.int_status[class] & s.int_mask[class])
}

/// 163: r3 = id, r4 = the oldest word of the interrupting mailbox out.
fn read_interrupt_mailbox(c: &mut PpuContext) -> i32 {
    created(c.arg32(0)).map_or(EINVAL, |spu| {
        let word = spu.take(Mailbox::Interrupt);
        if c.arg32(1) != 0 {
            guest::w32(c.arg32(1), word);
        }
        OK
    })
}

/// 81: r3 = tag.
fn destroy_interrupt_tag(_: &mut PpuContext) -> i32 {
    OK
}

/// 84: r3 = handle out (u32*), r4 = tag, r5 = PPU thread, r6 = its argument. The handle is the tag.
fn interrupt_thread_establish(c: &mut PpuContext) -> i32 {
    let tag = c.arg32(1);
    interrupts::bind(tag, c.arg64(2), c.arg64(3));
    if c.arg32(0) != 0 {
        guest::w32(c.arg32(0), tag);
    }
    OK
}

/// 88. Does not return on a thread that serves an interrupt.
fn interrupt_thread_eoi(_: &mut PpuContext) -> i32 {
    // SAFETY: called from guest code through the syscall dispatcher, whose frames own nothing.
    unsafe { ppu_thread::end_of_interrupt() };
    OK
}

/// 89: r3 = handle, r4 = a u64 out that the C wrote as 0.
fn interrupt_thread_disestablish(c: &mut PpuContext) -> i32 {
    interrupts::unbind(c.arg32(0), c.thread_id);
    if c.arg32(1) != 0 {
        guest::w64(c.arg32(1), 0);
    }
    OK
}

/// `sys_raw_spu_image_load`: r3 = id, r4 = the image.
fn image_load(c: &mut PpuContext) -> i32 {
    done(super::load(c.arg32(0), &spu_image::Image::read(c.arg32(1))))
}

/// `sys_raw_spu_load`: r3 = id, r4 = path of the program, r5 = its entry point out.
fn file_load(c: &mut PpuContext) -> i32 {
    let path = guest::cstr(c.arg32(1), 1024);
    let path = String::from_utf8_lossy(&path);
    let Some(image) = spu_image::from_file(&path) else {
        eprintln!("[spu-raw] load: no SPU program at '{path}'");
        return ENOENT;
    };
    if !super::load(c.arg32(0), &image) {
        return EINVAL;
    }
    if c.arg32(2) != 0 {
        guest::w32(c.arg32(2), image.entry);
    }
    OK
}

/// Registers the two loaders, which titles reach as imports.
pub fn register_imports() {
    macro_rules! import {
        ($name:literal $f:ident) => {{
            unsafe extern "C" fn call(ctx: *mut PpuContext) {
                // SAFETY: the dispatcher passes the calling thread's context.
                let c = unsafe { &mut *ctx };
                c.gpr[3] = ret($f(c)).cast_unsigned();
            }
            crate::ppu::hle::register_c_ctx(crate::hle::nid($name.to_bytes()), $name, call);
        }};
    }
    import!(c"sys_raw_spu_image_load" image_load);
    import!(c"sys_raw_spu_load" file_load);
}

macro_rules! calls {
    ($($num:literal $f:ident)*) => {
        /// Registers the calls.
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
    81 destroy_interrupt_tag
    84 interrupt_thread_establish
    88 interrupt_thread_eoi
    89 interrupt_thread_disestablish
    150 create_interrupt_tag
    151 set_interrupt_mask
    152 get_interrupt_mask
    153 clear_interrupt_status
    154 get_interrupt_status
    160 create
    161 destroy
    163 read_interrupt_mailbox
}

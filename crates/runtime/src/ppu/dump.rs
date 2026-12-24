//! Diagnostics: a guest thread's registers and call chain, printed when it goes wrong.

use std::fmt::Write;

use super::context::PpuContext;
use super::dispatch::containing;

/// A guest word, or `None` where nothing is mapped (a stack's guard page, a bad pointer).
fn word(ea: u32) -> Option<u32> {
    let mut w = 0;
    // SAFETY: a valid out-pointer; the read itself goes through the kernel.
    unsafe { crate::vm::vm_stack_read(ea, &raw mut w) }.then(|| u32::from_be(w))
}

fn name(code: u32) -> Option<String> {
    let f = containing(code)?;
    (code - f < 0x1_0000).then(|| format!(" func_{f:08X}+{:#X}", code - f))
}

/// Prints `ctx`'s registers and where its thread is.
pub fn guest_stack(ctx: &PpuContext, tag: &str) {
    let sp = ctx.gpr[1] as u32;
    let mut out = format!(
        "[GSTACK:{tag}] tid={} sp={sp:#010X} cia={:#010X} lr={:#010X} ctr={:#010X}\n",
        ctx.thread_id, ctx.cia as u32, ctx.lr as u32, ctx.ctr as u32
    );
    for (i, row) in ctx.gpr.chunks(8).enumerate() {
        let _ = write!(out, "      r{:<2}:", i * 8);
        for &r in row {
            let _ = write!(out, " {:08X}", r as u32);
        }
        out.push('\n');
    }
    // The 64-bit PowerPC ABI: a function stores its caller's stack pointer at its own, and
    // the caller's return address is 16 bytes above that. Both are doublewords.
    let _ = write!(out, "[GSTACK:{tag}] chain:");
    let mut frame = sp;
    for _ in 0..24 {
        let Some(caller) = word(frame.wrapping_add(4)).filter(|&c| c > frame) else {
            break;
        };
        let Some(ra) = word(caller.wrapping_add(0x14)) else {
            break;
        };
        out.push_str(&name(ra).unwrap_or_else(|| format!(" {ra:#010X}")));
        frame = caller;
    }
    // Then every stack word that looks like a return address: a hand-written frame has no
    // back chain. Frames that already returned show up here too.
    let _ = write!(out, "\n[GSTACK:{tag}] scan:");
    let mut last = 0;
    let hits = (0..700u32)
        .map_while(|i| word(sp.wrapping_add(i * 4)))
        .filter(|&w| w >= 0x1_0000 && w & 3 == 0)
        .filter_map(|w| {
            let f = containing(w)?;
            (w != f && w - f < 0x4000 && std::mem::replace(&mut last, w) != w).then_some((f, w))
        })
        .take(32);
    for (f, w) in hits {
        let _ = write!(out, " func_{f:08X}+{:#X}", w - f);
    }
    eprintln!("{out}");
}

pub mod ffi {
    use super::PpuContext;
    use std::ffi::{CStr, c_char};

    /// `void ppu_dump_guest_stack(ppu_context*, const char* tag)`.
    ///
    /// # Safety
    /// `ctx` is null or a context, `tag` null or a C string.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn ppu_dump_guest_stack(ctx: *mut PpuContext, tag: *const c_char) {
        // SAFETY: the caller's contract. Another thread may be running the context: a stale
        // register is fine in a diagnostic.
        let Some(ctx) = (unsafe { ctx.as_ref() }) else {
            return;
        };
        let tag = if tag.is_null() {
            c"?"
        } else {
            unsafe { CStr::from_ptr(tag) }
        };
        super::guest_stack(ctx, &tag.to_string_lossy());
    }
}

//! Every instruction of code lifted with `--trace`: its address, and the register it wrote.
//!
//! ```text
//! 00ABC
//!   r3   0000000100000000 0000000000000000
//! ```
//!
//! `SPU_TRACE=1` prints it, `SPU_TRACE_FILE=<path>` writes it there. It ends after
//! `SPU_TRACE_MAX` instructions (200000; 0: never), since a program that waits in a loop would
//! fill the disk. `SPU_TRACE_IMG=<image>` keeps to one image.
//!
//! Ported from ps3recomp's `runtime/spu/spu_channels.c`, MIT, see CREDITS.md.

use std::cell::Cell;
use std::ffi::c_int;
use std::io::{LineWriter, Write};
use std::sync::{Mutex, OnceLock};

use super::ls::LS_SIZE;
use super::mfc::ctx::SpuCtx;
use crate::spurs::lock;

struct Trace {
    image: Option<c_int>,
    out: Mutex<Out>,
}

struct Out {
    to: Box<dyn Write + Send>,
    /// Instructions to go; `None` without a limit.
    left: Option<u64>,
}

impl Out {
    /// The line of an instruction about to run. False at the limit.
    fn pc(&mut self, pc: u32) -> bool {
        match &mut self.left {
            Some(0) => return false,
            Some(n) => {
                *n -= 1;
                if *n == 0 {
                    let _ = writeln!(self.to, "-- SPU_TRACE_MAX reached; trace stopped --");
                    return false;
                }
            }
            None => {}
        }
        writeln!(self.to, "{pc:05X}").is_ok()
    }

    fn rt(&mut self, rt: usize, v: [u32; 4]) {
        let _ = writeln!(
            self.to,
            "  r{rt:<3} {:08X}{:08X} {:08X}{:08X}",
            v[0], v[1], v[2], v[3]
        );
    }
}

fn trace() -> Option<&'static Trace> {
    static T: OnceLock<Option<Trace>> = OnceLock::new();
    T.get_or_init(|| {
        let file = std::env::var("SPU_TRACE_FILE").unwrap_or_default();
        if file.is_empty() && std::env::var_os("SPU_TRACE").is_none() {
            return None;
        }
        let to: Box<dyn Write + Send> = match std::fs::File::create(&file) {
            Ok(f) => Box::new(LineWriter::new(f)),
            Err(e) => {
                if !file.is_empty() {
                    eprintln!("[spu-trace] {file}: {e}");
                }
                Box::new(std::io::stderr())
            }
        };
        let max = std::env::var("SPU_TRACE_MAX")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(200_000_u64);
        Some(Trace {
            image: std::env::var("SPU_TRACE_IMG")
                .ok()
                .and_then(|v| v.parse().ok()),
            out: Mutex::new(Out {
                to,
                left: (max != 0).then_some(max),
            }),
        })
    })
    .as_ref()
}

thread_local! {
    /// Whether the last instruction on this thread was traced, so its register is too.
    static TRACED: Cell<bool> = const { Cell::new(false) };
}

/// The instruction at `pc` runs next.
///
/// # Safety
/// `ctx` is this thread's running context.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn spu_trace_pc(ctx: *const SpuCtx, pc: u32) {
    if let Some(t) = trace() {
        // SAFETY: the caller's.
        let image = unsafe { (*ctx).image_id };
        TRACED
            .set(t.image.is_none_or(|i| i == image) && lock(&t.out).pc(pc & (LS_SIZE as u32 - 1)));
    }
}

/// The instruction before wrote register `rt`.
///
/// # Safety
/// `ctx` is this thread's running context.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn spu_trace_rt(ctx: *const SpuCtx, rt: u32) {
    if let Some(t) = trace()
        && TRACED.get()
    {
        let rt = rt as usize & 127;
        // SAFETY: the caller's.
        let v = unsafe { (*ctx).gpr[rt] };
        lock(&t.out).rt(rt, v);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    #[derive(Clone, Default)]
    struct Shared(Arc<Mutex<Vec<u8>>>);
    impl Write for Shared {
        fn write(&mut self, b: &[u8]) -> std::io::Result<usize> {
            self.0.lock().unwrap().extend(b);
            Ok(b.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    #[test]
    fn it_stops_at_its_limit() {
        let text = Shared::default();
        let mut o = Out {
            to: Box::new(text.clone()),
            left: Some(2),
        };
        assert!(o.pc(0xABC));
        o.rt(3, [1, 2, 3, 0xF]);
        assert!(!o.pc(0xAC0) && !o.pc(0xAC4));
        assert_eq!(
            String::from_utf8(text.0.lock().unwrap().clone()).unwrap(),
            "00ABC\n  r3   0000000100000002 000000030000000F\n-- SPU_TRACE_MAX reached; trace stopped --\n"
        );
    }
}

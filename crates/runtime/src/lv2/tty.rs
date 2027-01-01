//! 403, `sys_tty_write`: the game's own log, on the host's standard output.

use std::io::Write as _;
use std::sync::atomic::AtomicU32;
use std::sync::{Mutex, PoisonError};

use super::cell::{OK, first};
use crate::hle::guest;
use crate::ppu::context::PpuContext;

/// The longest message taken. A garbage length would write out memory.
const LONGEST: u32 = 0x4000;

/// Messages of at least this many bytes are never taken for repeats.
const SHORT: usize = 128;

/// The last short message, and how often it came in a row. A retry loop can write one line
/// millions of times.
struct Repeats {
    last: Vec<u8>,
    run: u64,
}

/// What becomes of a message.
#[derive(Debug, PartialEq, Eq)]
enum Say {
    /// Written as it is.
    Plain,
    /// The previous one had come this often, more than was shown.
    After(u64),
    /// Written with its count.
    Again(u64),
    Nothing,
}

impl Repeats {
    fn note(&mut self, text: &[u8]) -> Say {
        if text.is_empty() || text.len() >= SHORT {
            return Say::Plain;
        }
        if self.run != 0 && self.last == text {
            self.run += 1;
            return if self.run > 4 && !self.run.is_multiple_of(1000) {
                Say::Nothing
            } else {
                Say::Again(self.run)
            };
        }
        let before = std::mem::replace(&mut self.run, 1);
        self.last.clear();
        self.last.extend_from_slice(text);
        if before > 4 {
            Say::After(before)
        } else {
            Say::Plain
        }
    }
}

/// r4 = the text, r5 = its length, r6 = where the length written goes.
pub fn write(c: &mut PpuContext) -> i32 {
    static LONG: AtomicU32 = AtomicU32::new(0);
    static REPEATS: Mutex<Repeats> = Mutex::new(Repeats {
        last: Vec::new(),
        run: 0,
    });
    let (buf, len, written) = (c.arg32(1), c.arg32(2), c.arg32(3));
    if len > LONGEST && first(&LONG, 20) {
        eprintln!("[tty] suspicious len={len} (buf={buf:#010X}) clamped");
    }
    // Only as far as there is guest memory (0: all 4 GB).
    let room = match crate::vm::size() {
        0 => u32::MAX,
        end => end.saturating_sub(buf),
    };
    let text = guest::read(buf, len.min(LONGEST).min(room));
    if written != 0 {
        guest::w32(written, len);
    }
    // Held until the text is out, so another thread's cannot land inside it.
    let mut repeats = REPEATS.lock().unwrap_or_else(PoisonError::into_inner);
    match repeats.note(&text) {
        Say::Nothing => return OK,
        Say::Plain => {}
        Say::After(n) => eprintln!("[tty] previous line repeated {n} times"),
        Say::Again(n) => eprint!("[tty] (x{n}) "),
    }
    let mut out = std::io::stdout().lock();
    // A log nobody can take (a closed pipe) is not the game's problem.
    let _ = out.write_all(&text).and_then(|()| out.flush());
    OK
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_repeated_line_is_counted() {
        let mut r = Repeats {
            last: Vec::new(),
            run: 0,
        };
        let line = b"retry\n";
        assert_eq!(r.note(line), Say::Plain);
        assert_eq!(
            [r.note(line), r.note(line), r.note(line)],
            [Say::Again(2), Say::Again(3), Say::Again(4)]
        );
        assert_eq!(r.note(line), Say::Nothing);
        for _ in 6..1000 {
            assert_eq!(r.note(line), Say::Nothing);
        }
        assert_eq!(r.note(line), Say::Again(1000));
        assert_eq!(r.note(&[b'x'; SHORT]), Say::Plain, "too long to compare");
        assert_eq!(r.note(b"other"), Say::After(1000));
        assert_eq!(r.note(line), Say::Plain);
    }

    #[test]
    fn the_length_goes_back() {
        guest::reset();
        let mut c = PpuContext::zeroed();
        c.gpr[4..7].copy_from_slice(&[0x100, 0, 0x200]);
        guest::w32(0x200, 9);
        assert_eq!((write(&mut c), guest::r32(0x200)), (OK, 0));
    }
}

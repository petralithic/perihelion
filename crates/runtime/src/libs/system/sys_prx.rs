//! sysPrxForUser: the C library calls the lifted libsre makes, and the end of the process.
//!
//! The lightweight mutexes and conditions of the same library are in `ppu/sysprx.rs`.

#![allow(non_snake_case, reason = "the firmware's names")]

use super::format::{Args, format};
use crate::hle::{CELL_OK, Ctx, err, guest};
use std::cmp::Ordering;
use std::io::Write;

pub mod modules;

const CELL_EFAULT: i32 = err(0x8001_000D);
const UNKNOWN_MODULE: i32 = err(0x8001_112E);
/// No limit: a string up to the end of guest memory.
const ANY: u32 = u32::MAX;

// ---- Memory and strings. Each answers its first argument, as in C, unless noted. ----

pub fn _sys_memcpy(to: u32, from: u32, size: u32) -> u32 {
    if to != 0 && from != 0 {
        guest::write(to, &guest::read(from, size));
    }
    to
}

pub fn _sys_memset(to: u32, value: u32, size: u32) -> u32 {
    if to != 0 {
        guest::write(to, &vec![value as u8; size as usize]);
    }
    to
}

const fn sign(o: Ordering) -> i32 {
    match o {
        Ordering::Less => -1,
        Ordering::Equal => 0,
        Ordering::Greater => 1,
    }
}

pub fn _sys_memcmp(a: u32, b: u32, size: u32) -> i32 {
    if a == 0 || b == 0 {
        return 0;
    }
    sign(guest::read(a, size).cmp(&guest::read(b, size)))
}

pub fn _sys_strlen(s: u32) -> u32 {
    if s == 0 {
        0
    } else {
        guest::cstr(s, ANY).len() as u32
    }
}

pub fn _sys_strncmp(a: u32, b: u32, size: u32) -> i32 {
    if a == 0 || b == 0 {
        return -1;
    }
    // Without its NUL, a string that starts another is the smaller of the two.
    sign(guest::cstr(a, size).cmp(&guest::cstr(b, size)))
}

pub fn _sys_strcpy(to: u32, from: u32) -> u32 {
    if to != 0 && from != 0 {
        let mut s = guest::cstr(from, ANY);
        s.push(0);
        guest::write(to, &s);
    }
    to
}

/// Exactly `size` bytes: cut there without a NUL, or filled up with them.
pub fn _sys_strncpy(to: u32, from: u32, size: u32) -> u32 {
    if to != 0 && from != 0 {
        let mut s = guest::cstr(from, size);
        s.resize(size as usize, 0);
        guest::write(to, &s);
    }
    to
}

pub fn _sys_strcat(to: u32, from: u32) -> u32 {
    if to != 0 {
        _sys_strcpy(to + _sys_strlen(to), from);
    }
    to
}

// ---- Messages ----

fn say(text: &[u8]) {
    let mut out = std::io::stdout().lock();
    // There may be nowhere to write to.
    let _ = out.write_all(b"[PS3] ").and_then(|()| out.write_all(text));
}

fn set_result(ctx: &mut Ctx, v: i32) {
    ctx.gpr[3] = i64::from(v).cast_unsigned();
}

/// `_sys_printf(format, ...)`: how many bytes it printed.
fn printf(ctx: &mut Ctx) {
    let at = ctx.gpr[3] as u32;
    let text = if at == 0 {
        Vec::new()
    } else {
        format(at, &mut Args::from(ctx, 1))
    };
    say(&text);
    set_result(ctx, text.len() as i32);
}

/// `_sys_snprintf(buffer, size, format, ...)`: how many bytes it wrote, less the NUL.
fn snprintf(ctx: &mut Ctx) {
    let [buffer, size, at] = [3, 4, 5].map(|r| ctx.gpr[r] as u32);
    let mut text = if at == 0 {
        Vec::new()
    } else {
        format(at, &mut Args::from(ctx, 3))
    };
    text.truncate(size.saturating_sub(1) as usize);
    let n = text.len();
    if buffer != 0 && size != 0 {
        text.push(0);
        guest::write(buffer, &text);
    }
    set_result(ctx, n as i32);
}

/// Calls with variable arguments.
pub static VARIADIC_EXPORTS: &[crate::hle::Export] = &[
    crate::hle::Export {
        name: c"_sys_printf",
        handler: printf,
    },
    crate::hle::Export {
        name: c"_sys_snprintf",
        handler: snprintf,
    },
];

/// The end of a failed assertion in the SDK, after the message that says which. With no
/// debugger attached a console carries on, and the caller unwinds by itself.
pub fn _sys_trap_process(message: u32) -> i32 {
    if message == 0 {
        say(b"(trap)\n");
    } else {
        say(&guest::cstr(message, 1024));
    }
    CELL_OK
}

// ---- The process ----

/// Ends the game.
pub fn sys_process_exit(code: i32) {
    ffi::sys_process_exit(code);
}

/// What a `sys_game_process_exitspawn` asks for, for the log.
fn spawn_request(path: u32, argv: u32, data_size: u32, priority: i32, flags: u64) -> String {
    let text = |at| String::from_utf8_lossy(&guest::cstr(at, 1024)).into_owned();
    let path = if path == 0 {
        "(null)".into()
    } else {
        text(path)
    };
    // A list of strings, ended by a null pointer.
    let arguments: Vec<String> = (0..64)
        .take_while(|_| argv != 0)
        .map(|i| guest::r32(argv + 4 * i))
        .take_while(|&at| at != 0)
        .map(text)
        .collect();
    format!(
        "'{path}' {arguments:?}, {data_size} bytes of data, priority {priority}, flags 0x{flags:X}"
    )
}

/// `sys_game_process_exitspawn(path, argv, envp, data, data size, priority, flags)`: ends the
/// game and starts the program at `path` in its place. On a console it does not come back.
///
/// Only the first half happens: another program is never started, so the log says which one
/// the game wanted. A game that has more than one program can put its own handler over this.
pub fn sys_game_process_exitspawn(
    path: u32,
    argv: u32,
    _envp: u32,
    _data: u32,
    data_size: u32,
    priority: i32,
    flags: u64,
) {
    eprintln!(
        "[sysPrxForUser] sys_game_process_exitspawn: ending the game, but not starting {}",
        spawn_request(path, argv, data_size, priority, flags)
    );
    sys_process_exit(0);
}

/// Another program is never started.
pub const fn sys_prx_exitspawn_with_level() -> i32 {
    CELL_OK
}

/// `sys_process_get_paramsfo(char buffer[64])`: nothing to tell. libsre keeps other locals right
/// after its buffer.
pub fn sys_process_get_paramsfo(buffer: u32) -> i32 {
    if buffer == 0 {
        return CELL_EFAULT;
    }
    guest::zero(buffer, 64);
    CELL_OK
}

/// No module is loaded by name. libsre asks for the SPURS profiler this way: told it is there,
/// it sets up tracing that fails, and its workloads never start.
pub fn sys_prx_get_module_id_by_name(name: u32, _flags: u64, id: u32) -> i32 {
    let shown = if name == 0 {
        Vec::new()
    } else {
        guest::cstr(name, 256)
    };
    println!(
        "[sysPrxForUser] no module '{}'",
        String::from_utf8_lossy(&shown)
    );
    if id != 0 {
        guest::w32(id, 0);
    }
    UNKNOWN_MODULE
}

pub mod ffi {
    //! For the lv2 system calls and the game's `main`.
    use std::ffi::c_int;
    use std::sync::atomic::{AtomicI32, Ordering};

    /// `int g_sys_process_exit_called`, `s32 g_sys_process_exit_code`: whether the title ended
    /// itself, and with what. The process's own exit code can't tell that from the host's.
    #[unsafe(no_mangle)]
    pub static g_sys_process_exit_called: AtomicI32 = AtomicI32::new(0);
    #[unsafe(no_mangle)]
    pub static g_sys_process_exit_code: AtomicI32 = AtomicI32::new(0);

    /// `void sys_process_exit(s32 code)`.
    #[unsafe(no_mangle)]
    pub extern "C" fn sys_process_exit(code: i32) {
        g_sys_process_exit_code.store(code, Ordering::Relaxed);
        // Release: a reader that sees the flag sees the code.
        g_sys_process_exit_called.store(1, Ordering::Release);
        println!("[sysPrxForUser] sys_process_exit(code={code})");
        std::process::exit(code);
    }

    /// `s32 sys_process_getpid(void)`.
    #[unsafe(no_mangle)]
    pub const extern "C" fn sys_process_getpid() -> c_int {
        1001
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const A: u32 = 0x1000;
    const B: u32 = 0x2000;

    fn memory(a: &[u8], b: &[u8]) {
        guest::reset();
        guest::write(A, &[0xAA; 32]);
        guest::write(A, a);
        guest::write(B, b);
    }

    #[test]
    fn copies_write_what_c_would_and_answer_the_destination() {
        memory(b"one\0", b"two!\0");
        assert_eq!(_sys_strcat(A, B), A);
        assert_eq!(guest::read(A, 9), b"onetwo!\0\xAA");
        assert_eq!(_sys_strcpy(A, B), A);
        assert_eq!(guest::read(A, 6), b"two!\0o");
        assert_eq!(_sys_strncpy(A, B, 2), A);
        assert_eq!(_sys_strncpy(A + 8, B, 7), A + 8);
        assert_eq!(guest::read(A + 8, 8), b"two!\0\0\0\xAA");
        assert_eq!(_sys_memset(A, 0x1FF, 3), A);
        assert_eq!(_sys_memcpy(A + 1, A, 4), A + 1);
        assert_eq!(guest::read(A, 5), b"\xFF\xFF\xFF\xFF!");
        assert_eq!((_sys_strcpy(0, B), _sys_memcpy(A, 0, 4)), (0, A));
    }

    #[test]
    fn comparisons_stop_at_the_nul_or_the_size() {
        memory(b"abc\0x", b"abd\0y");
        assert_eq!((_sys_strncmp(A, B, 3), _sys_strncmp(A, B, 2)), (-1, 0));
        assert_eq!(_sys_strncmp(B, A, 9), 1);
        assert_eq!((_sys_memcmp(A, B, 2), _sys_memcmp(B, A, 3)), (0, 1));
        assert_eq!((_sys_strlen(A), _sys_strlen(0)), (3, 0));
        memory(b"ab\0x", b"ab\0y");
        assert_eq!((_sys_strncmp(A, B, 4), _sys_memcmp(A, B, 4)), (0, -1));
    }

    #[test]
    fn snprintf_never_writes_past_the_buffer() {
        // SAFETY: a register file is plain numbers.
        let mut ctx: Box<Ctx> = Box::new(unsafe { std::mem::zeroed() });
        let mut run = |size: u64| {
            memory(b"", b"n=%d\0");
            ctx.gpr[3..7].copy_from_slice(&[A.into(), size, B.into(), 12345]);
            snprintf(&mut ctx);
            (ctx.gpr[3], guest::read(A, 9))
        };
        assert_eq!(run(32), (7, b"n=12345\0\xAA".to_vec()));
        assert_eq!(run(4), (3, b"n=1\0\xAA\xAA\xAA\xAA\xAA".to_vec()));
        assert_eq!(run(0), (0, vec![0xAA; 9]));
    }

    #[test]
    fn a_spawn_request_names_the_program_and_its_arguments() {
        memory(b"/dev_bdvd/other.self\0", b"-level\0two\0");
        let argv = 0x3000;
        guest::w32(argv, B);
        guest::w32(argv + 4, B + 7);
        assert_eq!(
            spawn_request(A, argv, 16, 1001, 0x20),
            r#"'/dev_bdvd/other.self' ["-level", "two"], 16 bytes of data, priority 1001, flags 0x20"#
        );
        assert_eq!(
            spawn_request(0, 0, 0, 0, 0),
            "'(null)' [], 0 bytes of data, priority 0, flags 0x0"
        );
    }

    /// The C cleared 256 bytes, over the locals after libsre's 64.
    #[test]
    fn paramsfo_stays_inside_its_buffer() {
        guest::reset();
        guest::write(A, &[0xAA; 256]);
        assert_eq!(sys_process_get_paramsfo(A), CELL_OK);
        assert_eq!(guest::read(A, 64), [0; 64]);
        assert_eq!(guest::read(A + 64, 192), [0xAA; 192]);
        assert_eq!(sys_process_get_paramsfo(0), CELL_EFAULT);
    }
}

//! Runs SPURS tasks: each lifted task on a host thread of its own, from its start to its exit.
//!
//! On the console the task set's policy module schedules tasks onto a few SPUs, saving and
//! restoring local store as they wait. Here a task has a whole local store and a thread for life,
//! so scheduling is only: start a task that is enabled and ready, once. The game creates tasks
//! with `cellSpursCreateTask`; SPU code also creates them, by setting the bits of the task set
//! itself. So the bits are looked at again when a task ends and when an SPU commits a change to
//! them ([`spu_taskset_line_committed`]).
//!
//! Ported from ps3recomp's `runtime/spu/spu_workload.c`, MIT, see CREDITS.md.

use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use super::taskset::{self, Guest, Mem, TI_ELF, taskinfo};
use super::{guest, lock, sys, task_signal};
use crate::spu::images::{self, Elf, Image};
use crate::spu::lifted_thread;
use crate::spu::ls::LS_SIZE;
use crate::spu::mfc::ctx::SpuCtx;

/// The most a task's ELF is taken to be: a program and its tables.
const LARGEST: u32 = 2 << 20;
/// A `CellSpursTaskset2`'s `task_exit_code`, 16 bytes a task.
const EXIT_CODES: u32 = 0x1980;
/// A lifted program's calls are host calls, with large frames: a video decoder's chains overran
/// 1 MB. Only what is touched takes memory.
const STACK: usize = 256 << 20;

/// Task `t` in a bitset, whose first byte's high bit is task 0.
const fn bit(t: u32) -> u128 {
    1 << (127 - t)
}

struct Set {
    ts: u32,
    /// `cellSpursCreateTaskset` made it, so SPU code may create tasks in it.
    known: bool,
    /// A `CellSpursTaskset2`, which has exit codes.
    v2: bool,
    /// The tasks that have a thread, or are being given one.
    running: u128,
}

static SETS: Mutex<Vec<Set>> = Mutex::new(Vec::new());

/// Which lines may be a known task set's, a bit for each of 64 hashes: every line an SPU commits
/// is looked up.
static LINES: AtomicU64 = AtomicU64::new(0);

const fn line_bit(line: u32) -> u64 {
    1 << ((line >> 7).wrapping_mul(0x9E37_79B1) >> 26)
}

fn set(sets: &mut Vec<Set>, ts: u32) -> &mut Set {
    let i = sets.iter().position(|s| s.ts == ts).unwrap_or_else(|| {
        sets.push(Set {
            ts,
            known: false,
            v2: false,
            running: 0,
        });
        sets.len() - 1
    });
    &mut sets[i]
}

/// A task set was created.
pub fn created(ts: u32, v2: bool) {
    let mut sets = lock(&SETS);
    let s = set(&mut sets, ts);
    (s.known, s.v2) = (true, v2);
    LINES.fetch_or(line_bit(ts), Ordering::Release);
}

/// A task to start.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Start {
    ts: u32,
    id: u32,
    elf: u32,
}

/// The program at `elf`, if there is one.
fn program<'a>(elf: u32) -> Option<&'a [u8]> {
    if elf == 0 {
        return None;
    }
    let most = LARGEST.min(u32::MAX - elf);
    // SAFETY: guest memory; a game leaves a task's program alone while it has the task.
    let bytes = unsafe { guest::slice(elf, most) };
    Some(&bytes[..Elf::new(bytes)?.size()])
}

impl Set {
    /// The task's exit code, which the SPU side of a join reads: state 2, exited, in byte 15 and
    /// the code at 8. Byte 14 set would read as no such task.
    fn exit_code(&self, id: u32, exited: bool) {
        if !self.v2 {
            return;
        }
        let ea = self.ts + EXIT_CODES + 16 * id;
        Guest.locked(ea, 16, ea, &mut |code| {
            code.fill(0);
            code[15] = if exited { 2 } else { 0 };
            true
        });
    }

    /// Takes `ended` out of the set, then takes every task that should run and does not.
    fn schedule(&mut self, ended: Option<u32>) -> Vec<Start> {
        let field = |line: &[u8], at: usize| {
            u128::from_be_bytes(*line[at..].first_chunk().unwrap_or(&[0; 16]))
        };
        let wanted = |line: &[u8], running: u128| {
            field(line, 0x30) & (field(line, 0x10) | field(line, 0x20)) & !running
        };
        let ended = ended.map_or(0, bit);
        // Most commits start nothing. Those take no lock and end no SPU's reservation of the line.
        if ended == 0 && wanted(&guest::bytes(self.ts, 0x40), self.running) == 0 {
            return Vec::new();
        }
        self.running &= !ended;
        let mut starts = Vec::new();
        Guest.locked(self.ts, 0x40, self.ts, &mut |line| {
            let mut started = 0;
            let mut left = wanted(line, self.running) & !ended;
            while left != 0 {
                let id = left.leading_zeros();
                left &= !bit(id);
                // The low bits of the address are flags.
                let elf = guest::r32(taskinfo(self.ts, id) + TI_ELF + 4) & !0xF;
                if program(elf).is_some() {
                    started |= bit(id);
                    starts.push(Start {
                        ts: self.ts,
                        id,
                        elf,
                    });
                }
            }
            self.running |= started;
            // Ready, pending and enabled end with the task; pending ends as it starts. Only the
            // bytes that change are stored, since a PPU thread may be changing others.
            let mut changed = false;
            for (at, off) in [(0x10, ended), (0x20, ended | started), (0x30, ended)] {
                for (b, off) in line[at..at + 16].iter_mut().zip(off.to_be_bytes()) {
                    if *b & off != 0 {
                        *b &= !off;
                        changed = true;
                    }
                }
            }
            changed
        });
        starts
    }
}

/// Before a task the game creates gets its bits: it is about to run, so nothing else starts it.
pub fn creating(ts: u32, id: u32) {
    let mut sets = lock(&SETS);
    let s = set(&mut sets, ts);
    s.running |= bit(id);
    s.exit_code(id, false);
}

/// Starts a task the game created, whose program is at `elf`.
pub fn start(ts: u32, id: u32, elf: u32) {
    Start {
        ts,
        id,
        elf: elf & !0xF,
    }
    .spawn();
}

fn ended(ts: u32, id: u32) {
    task_signal::ended(ts, id);
    let starts = {
        let mut sets = lock(&SETS);
        let s = set(&mut sets, ts);
        s.exit_code(id, true);
        s.schedule(Some(id))
    };
    for s in starts {
        eprintln!(
            "[spurs-task] start task {} of taskset 0x{ts:08X}, elf 0x{:08X}, as task {id} ended",
            s.id, s.elf
        );
        s.spawn();
    }
}

/// `void spu_taskset_line_committed(uint32_t line)`: an SPU committed a change to a 128-byte line
/// with PUTLLC or PUTLLUC. On the first of a task set it may have created tasks.
#[unsafe(no_mangle)]
pub extern "C" fn spu_taskset_line_committed(line: u32) {
    if LINES.load(Ordering::Acquire) & line_bit(line) == 0 {
        return;
    }
    let starts = {
        let mut sets = lock(&SETS);
        match sets.iter_mut().find(|s| s.known && s.ts == line) {
            Some(s) => s.schedule(None),
            None => return,
        }
    };
    for s in starts {
        eprintln!(
            "[spurs-task] start task {} of taskset 0x{line:08X}, elf 0x{:08X}, created by an SPU",
            s.id, s.elf
        );
        s.spawn();
    }
}

impl Start {
    /// Runs the task on a thread of its own: tasks are workers that wait for the game's threads,
    /// so the caller can't.
    fn spawn(self) {
        let Some(bytes) = program(self.elf) else {
            return;
        };
        let (fp, image) = images::find(bytes);
        let Some(image) = image else {
            images::missing("SPURS task", fp, bytes, self.elf);
            return;
        };
        let start = |stack: Option<usize>| {
            let mut b = std::thread::Builder::new().name("spu job".into());
            if let Some(size) = stack {
                b = b.stack_size(size);
            }
            b.spawn(move || {
                crate::thread::thread_started(c"spu job");
                // Room for the crash handler when a guest call chain overflows the stack.
                #[cfg(windows)]
                // SAFETY: a plain call about this thread.
                unsafe {
                    let mut bytes = 256 * 1024;
                    windows_sys::Win32::System::Threading::SetThreadStackGuarantee(&raw mut bytes);
                }
                if self.run(bytes, image) {
                    ended(self.ts, self.id);
                }
            })
        };
        // A host that will not reserve that much gets the thread on a default stack: a shallow
        // task runs fine there.
        if let Err(e) = start(Some(STACK)).or_else(|_| start(None)) {
            eprintln!("[spurs-task] no thread for task {}: {e}", self.id);
        }
    }

    /// Runs the task to its exit. False when its program can't be loaded.
    fn run(self, bytes: &[u8], image: Image) -> bool {
        // SAFETY: every field of the mirror is valid as zeroes.
        let mut ctx = unsafe { Box::<SpuCtx>::new_zeroed().assume_init() };
        lifted_thread::reset(&mut ctx, 0);
        if !self.set_up(bytes, &mut ctx) {
            eprintln!(
                "[spurs-task] task {} of taskset 0x{:08X}: a segment of its program lies outside \
                 local store: it will not run",
                self.id, self.ts
            );
            return false;
        }
        ctx.image_id = image.id;
        sys::run_lifted(image.entry, &mut ctx);
        // SPU_LS_DUMP=<prefix>: the local store as the task left it, to set beside another's.
        if let Some(prefix) = std::env::var_os("SPU_LS_DUMP") {
            let mut path = prefix;
            path.push(format!("_img{}.bin", image.id));
            if let Err(e) = std::fs::write(&path, &ctx.ls_store) {
                eprintln!("[spurs-task] {}: {e}", path.display());
            }
        }
        true
    }

    /// What the task set's policy module leaves for a task: its program and the task set's context
    /// in local store, its argument in r3, the task set's argument and the SPURS instance in r4,
    /// and a stack from the top.
    fn set_up(self, bytes: &[u8], ctx: &mut SpuCtx) -> bool {
        if !Elf::new(bytes).is_some_and(|e| e.load(&mut ctx.ls_store)) {
            return false;
        }
        taskset::build_context(&Guest, &mut ctx.ls_store, self.ts, self.id, 0, 0);
        let word = |ea: u32| guest::r32(ea);
        let (info, args) = (taskinfo(self.ts, self.id), self.ts + taskset::CSTS_ARGS);
        let spurs = self.ts + taskset::CSTS_SPURS;
        ctx.gpr[1][0] = LS_SIZE as u32 - 0x10;
        ctx.gpr[3] = [0, 4, 8, 12].map(|o| word(info + o));
        ctx.gpr[4] = [args, args + 4, spurs, spurs + 4].map(word);
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::spu::images::tests::elf;
    use std::ffi::c_int;

    const ELF: u32 = 0x3_0000;

    /// A task set with a program for each of `tasks`, all enabled and ready.
    fn guest_set(ts: u32, tasks: &[u32], flags: u32) {
        guest::reset();
        guest::write(ELF, &elf(0x3000, &[0x5A; 16], 16));
        for &t in tasks {
            let (id, args) = (u64::from(t), [t, 2, 3, 4]);
            taskset::add_task(&mut Guest, ts, t, u64::from(ELF | flags), id, args, [0; 4]);
        }
    }

    fn bits(ts: u32, at: u32) -> u128 {
        u128::from(guest::r64(ts + at)) << 64 | u128::from(guest::r64(ts + at + 8))
    }

    fn new(ts: u32, v2: bool) -> Set {
        Set {
            ts,
            known: true,
            v2,
            running: 0,
        }
    }

    #[test]
    fn a_ready_task_starts_once() {
        const TS: u32 = 0x1_0000;
        for flags in 0..16 {
            guest_set(TS, &[0, 9, 127], flags);
            // Task 9 is pending and not ready, as one an SPU creates.
            guest::raw_w8(TS + 0x11, 0);
            guest::raw_w8(TS + 0x21, 0x40);
            let mut s = new(TS, false);
            let ids: Vec<_> = s.schedule(None).iter().map(|s| (s.id, s.elf)).collect();
            assert_eq!(ids, [(0, ELF), (9, ELF), (127, ELF)]);
            assert_eq!(bits(TS, 0x20), 0, "pending ends as it starts");
            assert_eq!(bits(TS, 0x10), bit(0) | bit(127));
            assert_eq!(s.schedule(None), []);
        }
    }

    #[test]
    fn a_task_without_work_or_a_program_stays() {
        const TS: u32 = 0x1_0000;
        guest_set(TS, &[0, 1, 2, 3], 0);
        guest::raw_w8(TS + 0x30, 0x70); // 0 is not enabled
        guest::raw_w8(TS + 0x10, 0xB0); // 1 is not ready
        guest::raw_w32(taskinfo(TS, 2) + TI_ELF + 4, 7); // 2 has no program, only flags
        guest::raw_w32(taskinfo(TS, 3) + TI_ELF + 4, 0x5_0000); // nor has 3
        let mut s = new(TS, false);
        assert_eq!(s.schedule(None), []);
        assert_eq!((bits(TS, 0x10) >> 120, bits(TS, 0x30) >> 120), (0xB0, 0x70));
        assert_eq!(s.running, 0);
    }

    #[test]
    fn a_task_that_ends_leaves_and_makes_room() {
        const TS: u32 = 0x1_0000;
        guest_set(TS, &[4, 5], 0);
        let mut s = new(TS, true);
        s.running = bit(4);
        s.exit_code(4, true);
        let ids: Vec<_> = s.schedule(Some(4)).iter().map(|s| s.id).collect();
        assert_eq!(ids, [5], "the one that ended is not started again");
        assert_eq!(s.running, bit(5));
        assert_eq!((bits(TS, 0x10), bits(TS, 0x30)), (bit(5), bit(5)));
        assert_eq!(guest::r32(TS + EXIT_CODES + 4 * 16 + 12), 2);
        s.exit_code(4, false);
        assert_eq!(guest::r32(TS + EXIT_CODES + 4 * 16 + 12), 0);
    }

    /// The older kind ends before the exit codes, also where a newer one was before.
    #[test]
    fn a_taskset_without_exit_codes_is_not_written_past_its_end() {
        const TS: u32 = 0x4_0000;
        guest_set(TS, &[], 0);
        created(TS, true);
        created(TS, false);
        guest::fill(TS + EXIT_CODES, 0xEE, 16);
        creating(TS, 0);
        assert_eq!(guest::bytes(TS + EXIT_CODES, 16), [0xEE; 16]);
    }

    #[test]
    fn a_task_starts_with_its_argument_and_its_sets() {
        const TS: u32 = 0x1_0000;
        static SEEN: Mutex<Vec<u32>> = Mutex::new(Vec::new());
        unsafe extern "C-unwind" fn task(ctx: *mut SpuCtx) {
            // SAFETY: the running context.
            let ctx = unsafe { &*ctx };
            let mut seen = lock(&SEEN);
            seen.extend(ctx.gpr[3]);
            seen.extend(ctx.gpr[4]);
            let ls = |at: usize| u32::from_be_bytes(*ctx.ls_store[at..].first_chunk().unwrap());
            seen.extend([ctx.gpr[1][0], ctx.image_id as u32]);
            seen.extend([ls(0x3000), ls(0x27BC), ls(0x27D4)]);
        }
        const ID: c_int = 31;
        guest_set(TS, &[6], 0);
        guest::st64(TS + taskset::CSTS_SPURS, 0x7_0000);
        guest::st64(TS + taskset::CSTS_ARGS, 0x11_0000_0022);
        // The context area of a task that was saved there before: nothing to do with its argument.
        guest::st32(6 + 0x10, 0x0040_0000);
        let s = Start {
            ts: TS,
            id: 6,
            elf: ELF,
        };
        let bytes = program(ELF).expect("a program");
        assert!(s.run(
            bytes,
            Image {
                entry: task,
                id: ID
            }
        ));
        assert_eq!(
            *lock(&SEEN),
            [
                6,
                2,
                3,
                4,
                0x11,
                0x22,
                0,
                0x7_0000,
                0x3_FFF0,
                31,
                0x5A5A_5A5A,
                TS,
                6
            ]
        );
    }
}

//! The SPURS taskset's shared-memory layout and the taskset policy module's task selection
//! (ported from ps3recomp's `libs/spurs/spurs_taskset.c` and `spurs_pm.c`).
//!
//! `CellSpursTaskset` lives in guest memory, big-endian, 128-byte aligned. Its first line holds
//! six 128-bit task bitsets (task N is bit 127-N, the MSB of word 0 first), which the SPU task
//! library updates with GETLLAR/PUTLLC, so the host's read-modify-writes of them happen under
//! the lock-line lock with every reservation on the line dropped. The policy module half
//! selects a ready task round-robin and builds the `SpursTasksetContext` the task reads at local
//! store 0x2700. Layout cross-referenced against public CellSpurs documentation.

use super::guest;

const CSTS_RUNNING: u32 = 0x00;
const CSTS_READY: u32 = 0x10;
const CSTS_ENABLED: u32 = 0x30;
const CSTS_WAITING: u32 = 0x50;
const CSTS_SPURS: u32 = 0x60;
pub const CSTS_ARGS: u32 = 0x68;
pub const CSTS_WID: u32 = 0x74;
const CSTS_X78: u32 = 0x78;
const CSTS_TASKINFO: u32 = 0x80;
pub const CSTS_SIZE_FIELD: u32 = 0x1890;
pub const CSTS_EVENT_FLAG_ID1: u32 = 0x1898;
pub const CSTS_EVENT_FLAG_ID2: u32 = 0x189C;

const TI_SIZE: u32 = 48;
const TI_ARGS: u32 = 0x00;
const TI_ELF: u32 = 0x10;
const TI_CONTEXT: u32 = 0x18;
const TI_LS_PATTERN: u32 = 0x20;

const STC_BASE: usize = 0x2700;
const STC_TEMP_TASKINFO: usize = 0x2780;
const STC_TASKSET_PTR: usize = 0x27B8;
const STC_KERNEL_MGMT_ADDR: usize = 0x27C0;
const STC_SYSCALL_ADDR: usize = 0x27C4;
const STC_SPU_NUM: usize = 0x27CC;
const STC_DMA_TAG_ID: usize = 0x27D0;
const STC_TASK_ID: usize = 0x27D4;
const STC_TASKSET_MGMT_ADDR: usize = 0x2FB8;
const STC_X2FC0: usize = 0x2FC0;
/// The taskset policy module's in-LS syscall entry, which `spu_indirect_branch` intercepts.
const PM_SYSCALL_ADDR: u32 = 0xA70;

const fn taskinfo(taskset: u32, task: u32) -> u32 {
    taskset + CSTS_TASKINFO + task * TI_SIZE
}

/// Guest memory as the taskset code needs it: big-endian words, stores that keep SPU
/// reservations coherent, and byte updates under the lock-line lock.
pub trait Mem {
    fn read32(&self, ea: u32) -> u32;
    fn write32(&mut self, ea: u32, v: u32);
    fn read64(&self, ea: u32) -> u64 {
        u64::from(self.read32(ea)) << 32 | u64::from(self.read32(ea + 4))
    }
    fn write64(&mut self, ea: u32, v: u64);
    /// Runs `f` on the `len` guest bytes at `ea` under the lock-line lock, then raises a
    /// lost-reservation on the line of `notify` when `f` returns true.
    fn locked(&mut self, ea: u32, len: u32, notify: u32, f: &mut dyn FnMut(&mut [u8]) -> bool);
}

/// The running game's guest memory.
pub struct Guest;

#[cfg(not(test))]
mod real {
    unsafe extern "C" {
        // ppu_loader.cpp: guest stores with the coherency, write-watch and reservation work.
        pub fn vm_write32(a: u64, v: u32);
        pub fn vm_write64(a: u64, v: u64);
        // spu_coherency.c.
        pub fn spu_lockline_lock();
        pub fn spu_lockline_unlock();
        pub fn spu_coh_soft_enter_impl(ea: u32, n: u32);
        pub fn spu_coh_notify_write(ea: u32);
    }
}

impl Mem for Guest {
    fn read32(&self, ea: u32) -> u32 {
        guest::read32(ea)
    }
    #[cfg(not(test))]
    fn write32(&mut self, ea: u32, v: u32) {
        // SAFETY: the C runtime's guest store; any address is handled there.
        unsafe { real::vm_write32(u64::from(ea), v) }
    }
    #[cfg(test)]
    fn write32(&mut self, ea: u32, v: u32) {
        guest::write32(ea, v);
    }
    #[cfg(not(test))]
    fn write64(&mut self, ea: u32, v: u64) {
        // SAFETY: as `write32`.
        unsafe { real::vm_write64(u64::from(ea), v) }
    }
    #[cfg(test)]
    fn write64(&mut self, ea: u32, v: u64) {
        guest::write(ea, &v.to_be_bytes());
    }
    fn locked(&mut self, ea: u32, len: u32, notify: u32, f: &mut dyn FnMut(&mut [u8]) -> bool) {
        // SAFETY: the guest space is mapped and spans every 32-bit address; these bytes are
        // only changed under the lock-line lock taken below (the SPU side's PUTLLC takes it too).
        let bytes = unsafe {
            std::slice::from_raw_parts_mut(
                crate::vm::base().wrapping_add(ea as usize),
                len as usize,
            )
        };
        #[cfg(not(test))]
        // SAFETY: the lock pairs with the unlock below; soft lines are entered as a whole
        // critical section (none may land inside it).
        unsafe {
            real::spu_lockline_lock();
            real::spu_coh_soft_enter_impl(0, 0);
        }
        let changed = f(bytes);
        #[cfg(not(test))]
        // SAFETY: under the lock taken above.
        unsafe {
            if changed {
                real::spu_coh_notify_write(notify);
            }
            real::spu_lockline_unlock();
        }
        #[cfg(test)]
        let _ = (changed, notify);
    }
}

/// `spurs_taskset_init`: clears the six bitsets and writes the header.
pub fn init<M: Mem>(m: &mut M, ts: u32, spurs: u32, args: u64, wid: u32, size: u32, evf: [u32; 2]) {
    for off in (CSTS_RUNNING..=CSTS_WAITING).step_by(0x10) {
        m.write64(ts + off, 0);
        m.write64(ts + off + 8, 0);
    }
    m.write64(ts + CSTS_SPURS, u64::from(spurs));
    m.write64(ts + CSTS_ARGS, args);
    m.write32(ts + CSTS_WID, wid);
    m.write64(ts + CSTS_X78, 0);
    m.write32(ts + CSTS_SIZE_FIELD, size);
    m.write32(ts + CSTS_EVENT_FLAG_ID1, evf[0]);
    m.write32(ts + CSTS_EVENT_FLAG_ID2, evf[1]);
}

/// `spurs_taskset_bitset_update`: sets or clears one task's bit, under the lock-line lock.
pub fn bitset_update<M: Mem>(m: &mut M, bitset: u32, task: u32, set: bool) {
    let mask = 0x80u8 >> (task % 8);
    m.locked(bitset + task / 8, 1, bitset, &mut |b| {
        if set {
            b[0] |= mask;
        } else {
            b[0] &= !mask;
        }
        true
    });
}

/// `spurs_taskset_take_slot`: takes the lowest free task id (first clear enabled bit) as one
/// locked step; `max` when every id is taken.
pub fn take_slot<M: Mem>(m: &mut M, ts: u32, max: u32) -> u32 {
    let mut slot = max;
    m.locked(ts + CSTS_ENABLED, 16, ts + CSTS_ENABLED, &mut |en| {
        let Some(t) = (0..max.min(128)).find(|&t| en[t as usize / 8] & (0x80 >> (t % 8)) == 0)
        else {
            return false;
        };
        en[t as usize / 8] |= 0x80 >> (t % 8);
        slot = t;
        true
    });
    slot
}

/// `spurs_taskset_add_task`: writes the task's info and marks it enabled and ready.
pub fn add_task<M: Mem>(
    m: &mut M,
    ts: u32,
    task: u32,
    elf: u64,
    context: u64,
    arg: [u32; 4],
    ls_pattern: [u32; 4],
) {
    let ti = taskinfo(ts, task);
    for (i, a) in (0..).step_by(4).zip(arg) {
        m.write32(ti + TI_ARGS + i, a);
    }
    m.write64(ti + TI_ELF, elf);
    m.write64(ti + TI_CONTEXT, context);
    for (i, p) in (0..).step_by(4).zip(ls_pattern) {
        m.write32(ti + TI_LS_PATTERN + i, p);
    }
    bitset_update(m, ts + CSTS_ENABLED, task, true);
    bitset_update(m, ts + CSTS_READY, task, true);
}

fn bit<M: Mem>(m: &M, bitset: u32, task: u32) -> bool {
    m.read32(bitset + task / 32 * 4) & (0x8000_0000 >> (task % 32)) != 0
}

/// `spurs_pm_select_task`: the first task after `last` (round-robin over 128) that is ready
/// and not running.
pub fn select_task<M: Mem>(m: &M, ts: u32, last: u32) -> Option<u32> {
    (1..=128)
        .map(|i| last.wrapping_add(i) & 127)
        .find(|&t| bit(m, ts + CSTS_READY, t) && !bit(m, ts + CSTS_RUNNING, t))
}

/// `spurs_pm_mark_running`: moves the task from ready to running and records it as the last
/// scheduled (the byte at 0x73, the low byte of the word at 0x70).
pub fn mark_running<M: Mem>(m: &mut M, ts: u32, task: u32) {
    let mask = 0x8000_0000 >> (task % 32);
    let (ready, running) = (
        ts + CSTS_READY + task / 32 * 4,
        ts + CSTS_RUNNING + task / 32 * 4,
    );
    let r = m.read32(ready);
    m.write32(ready, r & !mask);
    let r = m.read32(running);
    m.write32(running, r | mask);
    let w = m.read32(ts + 0x70);
    m.write32(ts + 0x70, (w & 0xFFFF_FF00) | (task & 0xFF));
}

fn put32(ls: &mut [u8], at: usize, v: u32) {
    ls[at..at + 4].copy_from_slice(&v.to_be_bytes());
}

fn put64(ls: &mut [u8], at: usize, v: u64) {
    ls[at..at + 8].copy_from_slice(&v.to_be_bytes());
}

/// `spurs_pm_build_context`: builds the selected task's `SpursTasksetContext` in local store
/// and copies its task info to 0x2780; returns the task's ELF address (flags in the low 3 bits).
pub fn build_context<M: Mem>(
    m: &M,
    ls: &mut [u8],
    ts: u32,
    task: u32,
    spu_num: u32,
    dma_tag: u32,
) -> u64 {
    // The taskset header (bitsets, spurs and args): the task's r4 is built from 0x2760/0x2768.
    for o in (0..0x80).step_by(4) {
        put32(ls, STC_BASE + o, m.read32(ts + o as u32));
    }
    put64(ls, STC_TASKSET_PTR, u64::from(ts));
    put32(ls, STC_SPU_NUM, spu_num);
    put32(ls, STC_DMA_TAG_ID, dma_tag);
    put32(ls, STC_TASK_ID, task);
    put32(ls, STC_TASKSET_MGMT_ADDR, STC_BASE as u32);
    put64(ls, STC_X2FC0, 0);
    // A task's syscalls branch to the PM's syscall entry, which the dispatcher intercepts; the
    // kernel context is at 0x100.
    put32(ls, STC_KERNEL_MGMT_ADDR, 0x100);
    put32(ls, STC_SYSCALL_ADDR, PM_SYSCALL_ADDR);
    // The kernel context the task library checks before any wait: the SPURS instance, spu
    // number and tag, and module id "TK" (stamped on the neighbouring halfwords too).
    put64(ls, 0x1C0, u64::from(m.read32(ts + CSTS_SPURS + 4)));
    put32(ls, 0x1C8, spu_num);
    put32(ls, 0x1CC, dma_tag);
    ls[0x1E4..0x1EA].copy_from_slice(b"TKTKTK");
    let ti = taskinfo(ts, task);
    for o in (0..TI_SIZE as usize).step_by(4) {
        put32(ls, STC_TEMP_TASKINFO + o, m.read32(ti + o as u32));
    }
    // Every 2 KB block is the task's: each task runs in its own whole local store, so the
    // task library's stack-coverage check on blocking waits must see all ones.
    ls[STC_TEMP_TASKINFO + TI_LS_PATTERN as usize..][..16].fill(0xFF);
    m.read64(ti + TI_ELF)
}

/// Four big-endian words from a host array, or zeros for null.
///
/// # Safety
///
/// `p` is null or points to four readable `u32`s.
unsafe fn words(p: *const u32) -> [u32; 4] {
    // SAFETY: the caller's contract.
    unsafe { p.cast::<[u32; 4]>().as_ref() }
        .copied()
        .unwrap_or_default()
}

#[unsafe(no_mangle)]
pub extern "C" fn spurs_taskset_init(
    taskset_ea: u32,
    spurs_ea: u32,
    args: u64,
    wid: u32,
    size: u32,
    evf1: u32,
    evf2: u32,
) {
    init(
        &mut Guest,
        taskset_ea,
        spurs_ea,
        args,
        wid,
        size,
        [evf1, evf2],
    );
}

#[unsafe(no_mangle)]
pub extern "C" fn spurs_taskset_bitset_update(bitset_ea: u32, task_id: u32, set: i32) {
    bitset_update(&mut Guest, bitset_ea, task_id, set != 0);
}

#[unsafe(no_mangle)]
pub extern "C" fn spurs_taskset_take_slot(taskset_ea: u32, max_tasks: u32) -> u32 {
    take_slot(&mut Guest, taskset_ea, max_tasks)
}

/// # Safety
///
/// `arg` and `ls_pattern` are null or point to four `u32`s each.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn spurs_taskset_add_task(
    taskset_ea: u32,
    task_id: u32,
    elf_ea: u64,
    context: u64,
    arg: *const u32,
    ls_pattern: *const u32,
) {
    // SAFETY: the caller's contract.
    let (arg, pat) = unsafe { (words(arg), words(ls_pattern)) };
    add_task(&mut Guest, taskset_ea, task_id, elf_ea, context, arg, pat);
}

#[unsafe(no_mangle)]
pub extern "C" fn spurs_taskset_set_exit_handler(taskset_ea: u32, handler_ea: u64) {
    Guest.write64(taskset_ea + CSTS_X78, handler_ea);
}

#[unsafe(no_mangle)]
pub extern "C" fn spurs_pm_select_task(taskset_ea: u32, last_scheduled_task: u32) -> i32 {
    select_task(&Guest, taskset_ea, last_scheduled_task).map_or(-1, |t| t as i32)
}

#[unsafe(no_mangle)]
pub extern "C" fn spurs_pm_mark_running(taskset_ea: u32, task_id: u32) {
    mark_running(&mut Guest, taskset_ea, task_id);
}

/// # Safety
///
/// `ls` is a 256 KB local store no other thread writes during the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn spurs_pm_build_context(
    ls: *mut u8,
    taskset_ea: u32,
    task_id: u32,
    spu_num: u32,
    dma_tag_id: u32,
) -> u64 {
    // SAFETY: the caller's contract.
    let ls = unsafe { std::slice::from_raw_parts_mut(ls, crate::spu::ls::LS_SIZE) };
    build_context(&Guest, ls, taskset_ea, task_id, spu_num, dma_tag_id)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A guest of 64 KB at address 0.
    struct Buf(Vec<u8>);
    impl Mem for Buf {
        fn read32(&self, ea: u32) -> u32 {
            u32::from_be_bytes(self.0[ea as usize..][..4].try_into().unwrap())
        }
        fn write32(&mut self, ea: u32, v: u32) {
            self.0[ea as usize..][..4].copy_from_slice(&v.to_be_bytes());
        }
        fn write64(&mut self, ea: u32, v: u64) {
            self.0[ea as usize..][..8].copy_from_slice(&v.to_be_bytes());
        }
        fn locked(&mut self, ea: u32, len: u32, _: u32, f: &mut dyn FnMut(&mut [u8]) -> bool) {
            f(&mut self.0[ea as usize..][..len as usize]);
        }
    }
    const TS: u32 = 0x1000;

    fn fresh() -> Buf {
        let mut m = Buf(vec![0xEE; 0x1_0000]);
        init(&mut m, TS, 0x4000, 0x1122_3344_5566_7788, 3, 0x1900, [7, 8]);
        m
    }

    #[test]
    fn init_writes_the_header() {
        let m = fresh();
        assert!(m.0[TS as usize..][..0x60].iter().all(|&b| b == 0));
        assert_eq!(m.read64(TS + CSTS_SPURS), 0x4000);
        assert_eq!(m.read64(TS + CSTS_ARGS), 0x1122_3344_5566_7788);
        assert_eq!(m.read32(TS + CSTS_WID), 3);
        assert_eq!(m.read64(TS + CSTS_X78), 0);
        assert_eq!(m.read32(TS + CSTS_SIZE_FIELD), 0x1900);
        assert_eq!(
            (
                m.read32(TS + CSTS_EVENT_FLAG_ID1),
                m.read32(TS + CSTS_EVENT_FLAG_ID2)
            ),
            (7, 8)
        );
    }

    #[test]
    fn slots_and_tasks() {
        let mut m = fresh();
        assert_eq!(take_slot(&mut m, TS, 128), 0);
        assert_eq!(take_slot(&mut m, TS, 128), 1);
        bitset_update(&mut m, TS + CSTS_ENABLED, 0, false);
        assert_eq!(take_slot(&mut m, TS, 128), 0);
        assert_eq!(take_slot(&mut m, TS, 2), 2, "all taken");
        add_task(&mut m, TS, 37, 0xABC0_0003, 0x55, [1, 2, 3, 4], [9; 4]);
        let ti = taskinfo(TS, 37);
        assert_eq!(m.read32(ti + 0xC), 4);
        assert_eq!(m.read64(ti + TI_ELF), 0xABC0_0003);
        assert_eq!(m.read64(ti + TI_CONTEXT), 0x55);
        assert_eq!(m.read32(ti + TI_LS_PATTERN + 0xC), 9);
        assert_eq!(m.read32(TS + CSTS_READY + 4), 0x8000_0000 >> 5);
        assert!(bit(&m, TS + CSTS_ENABLED, 37));
    }

    #[test]
    fn selection_is_round_robin_over_ready_not_running() {
        let mut m = fresh();
        assert_eq!(select_task(&m, TS, 0), None);
        for t in [3, 100, 127] {
            bitset_update(&mut m, TS + CSTS_READY, t, true);
        }
        assert_eq!(select_task(&m, TS, 0), Some(3));
        assert_eq!(select_task(&m, TS, 3), Some(100));
        assert_eq!(select_task(&m, TS, 127), Some(3), "wraps");
        assert_eq!(select_task(&m, TS, u32::MAX), Some(3), "none scheduled yet");
        mark_running(&mut m, TS, 3);
        assert_eq!(m.0[TS as usize + 0x73], 3);
        assert_eq!(m.read32(TS + 0x74), 3, "wid untouched");
        assert!(!bit(&m, TS + CSTS_READY, 3) && bit(&m, TS + CSTS_RUNNING, 3));
        assert_eq!(select_task(&m, TS, 3), Some(100));
        bitset_update(&mut m, TS + CSTS_READY, 100, true);
        mark_running(&mut m, TS, 100);
        bitset_update(&mut m, TS + CSTS_READY, 100, true);
        assert_eq!(select_task(&m, TS, 3), Some(127), "running is skipped");
    }

    #[test]
    fn context_layout() {
        let mut m = fresh();
        add_task(&mut m, TS, 2, 0x0012_3405, 0, [0xA; 4], [0; 4]);
        let mut ls = vec![0u8; 0x4_0000];
        let elf = build_context(&m, &mut ls, TS, 2, 4, 31);
        assert_eq!(elf, 0x0012_3405);
        assert_eq!(&ls[0x2760..0x2768], &0x4000u64.to_be_bytes());
        assert_eq!(&ls[STC_TASKSET_PTR..][..8], &u64::from(TS).to_be_bytes());
        assert_eq!(&ls[STC_SYSCALL_ADDR..][..4], &0xA70u32.to_be_bytes());
        assert_eq!(&ls[STC_TASK_ID..][..4], &2u32.to_be_bytes());
        assert_eq!(&ls[STC_TASKSET_MGMT_ADDR..][..4], &0x2700u32.to_be_bytes());
        assert_eq!(&ls[0x1C0..0x1C8], &0x4000u64.to_be_bytes());
        assert_eq!(&ls[0x1E4..0x1EA], b"TKTKTK");
        assert_eq!(&ls[STC_TEMP_TASKINFO..][..4], &0xAu32.to_be_bytes());
        assert!(ls[0x27A0..0x27B0].iter().all(|&b| b == 0xFF));
    }
}

//! The SPURS taskset's shared-memory layout and the context its policy module gives a task
//! (ported from ps3recomp's `libs/spurs/spurs_taskset.c` and `spurs_pm.c`).
//!
//! `CellSpursTaskset` lives in guest memory, big-endian, 128-byte aligned. Its first line holds
//! six 128-bit task bitsets (task N is bit 127-N, the MSB of word 0 first), which the SPU task
//! library updates with GETLLAR/PUTLLC, so the host's read-modify-writes of them happen under
//! the lock-line lock with every reservation on the line dropped. The policy module half
//! builds the `SpursTasksetContext` the task reads at local
//! store 0x2700. Layout cross-referenced against public CellSpurs documentation.

use super::guest;

const CSTS_RUNNING: u32 = 0x00;
const CSTS_READY: u32 = 0x10;
const CSTS_ENABLED: u32 = 0x30;
/// Tasks in a set.
pub const MAX_TASK: u32 = 128;
pub const CSTS_SIGNALLED: u32 = 0x40;
const CSTS_WAITING: u32 = 0x50;
pub const CSTS_SPURS: u32 = 0x60;
pub const CSTS_ARGS: u32 = 0x68;
pub const CSTS_WID: u32 = 0x74;
const CSTS_X78: u32 = 0x78;
const CSTS_TASKINFO: u32 = 0x80;
pub const CSTS_SIZE_FIELD: u32 = 0x1890;
pub const CSTS_EVENT_FLAG_ID1: u32 = 0x1898;
pub const CSTS_EVENT_FLAG_ID2: u32 = 0x189C;

const TI_SIZE: u32 = 48;
const TI_ARGS: u32 = 0x00;
pub const TI_ELF: u32 = 0x10;
pub const TI_CONTEXT: u32 = 0x18;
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

pub const fn taskinfo(taskset: u32, task: u32) -> u32 {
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
use crate::spu::coherency as coh;

#[cfg(not(test))]
mod real {
    unsafe extern "C" {
        // ppu/memory.rs: guest stores with the coherency, write-watch and reservation work.
        pub fn vm_write32(a: u64, v: u32);
        pub fn vm_write64(a: u64, v: u64);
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
        let bytes = unsafe { std::slice::from_raw_parts_mut(guest::ptr(ea), len as usize) };
        // Soft lines are entered as a whole critical section (none may land inside it).
        #[cfg(not(test))]
        {
            coh::lock();
            coh::spu_coh_soft_enter_impl(0, 0);
        }
        let changed = f(bytes);
        #[cfg(not(test))]
        {
            if changed {
                coh::spu_coh_notify_write(notify);
            }
            coh::unlock();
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

#[cfg(test)]
fn bit<M: Mem>(m: &M, bitset: u32, task: u32) -> bool {
    m.read32(bitset + task / 32 * 4) & (0x8000_0000 >> (task % 32)) != 0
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

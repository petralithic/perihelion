//! Tasksets and tasks: creating them in the guest's big-endian `CellSpursTaskset` and starting
//! a task's lifted SPU program, plus their attributes, exit codes, barriers and the
//! local-store pattern helpers.
//!
//! Ported from ps3recomp's `libs/spurs/cellSpurs.c`, MIT, see CREDITS.md.

use std::sync::Mutex;
use std::sync::atomic::{AtomicU32, Ordering};

use super::taskset::{
    self, CSTS_ARGS, CSTS_EVENT_FLAG_ID1, CSTS_EVENT_FLAG_ID2, CSTS_SIZE_FIELD, CSTS_WID, Guest,
};
use super::{
    CORE_STAT, TASK_ALIGN, TASK_INVAL, TASK_NOMEM, TASK_NULL, TASK_SRCH, TASK_STAT, env_on, first,
    guest, lock, sys,
};

/// The taskset the last task was created in, its task id and the instance: the SPU
/// dispatch (`spu_workload.c`) builds a task's context from them.
#[unsafe(no_mangle)]
pub static g_ydkj_real_taskset_ea: AtomicU32 = AtomicU32::new(0);
#[unsafe(no_mangle)]
pub static g_ydkj_real_taskid: AtomicU32 = AtomicU32::new(0);
#[unsafe(no_mangle)]
pub static g_ydkj_real_spurs_ea: AtomicU32 = AtomicU32::new(0);

// Raw error codes of the task domain the SDK's own checks return.
const ERR_NULL: i32 = 0x8041_0911_u32.cast_signed();
const ERR_ALIGN: i32 = 0x8041_0910_u32.cast_signed();
const ERR_FAULT: i32 = 0x8041_090D_u32.cast_signed();
const ERR_SIZE: i32 = 0x8041_0902_u32.cast_signed();

const MAX_TASK: u32 = 128;
const TASKSET_SIZE: u32 = 0x1900;
const TASKSET2_SIZE: u32 = 0x2900;

// `CellSpursTasksetAttribute` (SDK layout).
const TSATTR_REVISION: u32 = 0x00;
const TSATTR_SDK: u32 = 0x04;
const TSATTR_ARGS: u32 = 0x08;
const TSATTR_PRIORITY: u32 = 0x10;
const TSATTR_MAX_CONT: u32 = 0x18;
const TSATTR_NAME: u32 = 0x1C;
const TSATTR_SIZE: u32 = 0x20;
const TSATTR_BYTES: u32 = 0x40;

// `CellSpursTasksetAttribute2`.
const TS2ATTR_BYTES: u32 = 0x80;
const TS2ATTR_ARGS: u32 = 0x08;
const TS2ATTR_PRIORITY: u32 = 0x10;
const TS2ATTR_MAX_CONT: u32 = 0x18;
const TS2ATTR_NAME_BUF: u32 = 0x20;

// `CellSpursTaskAttribute`, as our own initialiser writes it for our CreateTaskWithAttribute.
const TATTR_REVISION: u32 = 0x00;
const TATTR_SIZE_CTX: u32 = 0x04;
const TATTR_EA_CTX: u32 = 0x08;
const TATTR_EA_ELF: u32 = 0x10;
const TATTR_LS_PATTERN: u32 = 0x18;
const TATTR_ARGUMENT: u32 = 0x1C;
const TATTR_BYTES: u32 = 0x50;

// `CellSpursTaskAttribute2`.
const TASK2ATTR_SIZE_CTX: u32 = 0x04;
const TASK2ATTR_EA_CTX: u32 = 0x08;
const TASK2ATTR_LS_PAT: u32 = 0x10;
const TASK2ATTR_NAME: u32 = 0x20;

/// The tasks created, by (taskset, id): what `cellSpursJoinTask` finds.
static TASKS: Mutex<Vec<(u32, u32)>> = Mutex::new(Vec::new());

fn create_taskset(spurs: u32, ts: u32, args: u64, size: u32) -> i32 {
    if spurs == 0 || ts == 0 {
        eprintln!("[cellSpurs] CreateTaskset REJECT null (spurs=0x{spurs:08X} taskset=0x{ts:08X})");
        return TASK_NULL;
    }
    if !super::instance::is_instance(spurs) {
        eprintln!(
            "[cellSpurs] CreateTaskset REJECT unregistered spurs=0x{spurs:08X} (taskset=0x{ts:08X})"
        );
        return CORE_STAT;
    }
    if !guest::range_valid(ts, size) {
        return ERR_FAULT;
    }
    guest::fill(ts, 0, size);
    taskset::init(&mut Guest, ts, spurs, args, 0, size, [0, 0]);
    g_ydkj_real_taskset_ea.store(ts, Ordering::Relaxed);
    g_ydkj_real_spurs_ea.store(spurs, Ordering::Relaxed);
    // Known to the runtime from now on, so tasks an SPU creates in it start.
    sys::spu_taskset_register(ts);
    println!("[cellSpurs] CreateTaskset() ea=0x{ts:08X} spurs=0x{spurs:08X} (real BE layout)");
    0
}

pub fn cellSpursCreateTaskset(spurs: u32, ts: u32, args: u64, _priority: u32, _max: u32) -> i32 {
    create_taskset(spurs, ts, args, TASKSET_SIZE)
}

fn check_size(size: u32) -> bool {
    size == TASKSET_SIZE || size == TASKSET2_SIZE
}

pub fn cellSpursCreateTasksetWithAttribute(spurs: u32, ts: u32, attr: u32) -> i32 {
    if attr == 0 {
        return ERR_NULL;
    }
    if attr & 7 != 0 {
        return ERR_ALIGN;
    }
    if !guest::range_valid(attr, TSATTR_BYTES) {
        return ERR_FAULT;
    }
    let size = guest::r32(attr + TSATTR_SIZE);
    if !check_size(size) {
        return ERR_SIZE;
    }
    create_taskset(spurs, ts, guest::r64(attr + TSATTR_ARGS), size)
}

pub fn _cellSpursTasksetAttribute2Initialize(attr: u32, revision: u32) -> i32 {
    if attr == 0 {
        return TASK_NULL;
    }
    if !guest::range_valid(attr, TS2ATTR_BYTES) {
        return ERR_FAULT;
    }
    guest::fill(attr, 0, TS2ATTR_BYTES);
    guest::st32(attr, revision);
    guest::fill(attr + TS2ATTR_PRIORITY, 1, 8);
    guest::st32(attr + TS2ATTR_MAX_CONT, 8);
    0
}

/// (spurs, `CellSpursTaskset2*`, `const CellSpursTasksetAttribute2*`); a null attribute means
/// the defaults.
pub fn cellSpursCreateTaskset2(spurs: u32, ts: u32, attr: u32) -> i32 {
    let mut args = 0;
    if attr != 0 {
        if !guest::range_valid(attr, TS2ATTR_BYTES) {
            return ERR_FAULT;
        }
        args = guest::r64(attr + TS2ATTR_ARGS);
        if guest::r32(attr + TS2ATTR_NAME_BUF) & 0xF != 0 {
            return TASK_ALIGN;
        }
    }
    if ts & 0x7F != 0 {
        return TASK_ALIGN;
    }
    let rc = create_taskset(spurs, ts, args, TASKSET2_SIZE);
    if rc == 0 {
        // Only a Taskset2 has the exit-code array the SPU side of JoinTask2 reads, and two
        // lv2 event flags the SPU task library wants before it creates a task.
        sys::spu_taskset2_register(ts);
        sys::sys_event_flag_create_host(ts + CSTS_EVENT_FLAG_ID1, 0);
        sys::sys_event_flag_create_host(ts + CSTS_EVENT_FLAG_ID2, 0);
    }
    rc
}

fn logged_null(what: &str, ts: u32) -> i32 {
    if ts == 0 {
        return TASK_NULL;
    }
    println!("[cellSpurs] {what}()");
    0
}

pub fn cellSpursDestroyTaskset(ts: u32) -> i32 {
    logged_null("DestroyTaskset", ts)
}

pub fn cellSpursShutdownTaskset(ts: u32) -> i32 {
    logged_null("ShutdownTaskset", ts)
}

pub fn cellSpursJoinTaskset(ts: u32) -> i32 {
    logged_null("JoinTaskset", ts)
}

fn taskset_attribute(attr: u32, revision: u32, sdk: u32, args: u64) -> i32 {
    if attr == 0 {
        return TASK_NULL;
    }
    guest::fill(attr, 0, TSATTR_BYTES);
    guest::st32(attr + TSATTR_REVISION, revision);
    guest::st32(attr + TSATTR_SDK, sdk);
    guest::st64(attr + TSATTR_ARGS, args);
    guest::fill(attr + TSATTR_PRIORITY, 1, 8);
    guest::st32(attr + TSATTR_MAX_CONT, 8);
    guest::st32(attr + TSATTR_SIZE, TASKSET_SIZE);
    0
}

pub fn cellSpursTasksetAttributeInitialize(attr: u32) -> i32 {
    taskset_attribute(attr, 1, 0, 0)
}

/// The SDK's versioned initialiser; the taskset argument reaches every task in r4.
pub fn _cellSpursTasksetAttributeInitialize(
    attr: u32,
    revision: u32,
    sdk: u32,
    args: u64,
    priority: u32,
    max: u32,
) -> i32 {
    let rc = taskset_attribute(attr, if revision == 0 { 1 } else { revision }, sdk, args);
    if rc == 0 {
        if priority != 0 {
            guest::store(attr + TSATTR_PRIORITY, &guest::bytes(priority, 8));
        }
        guest::st32(attr + TSATTR_MAX_CONT, max);
        println!("[cellSpurs] _TasksetAttributeInitialize(rev={revision})");
    }
    rc
}

pub fn cellSpursTasksetAttributeSetName(attr: u32, name: u32) -> i32 {
    if attr == 0 {
        return TASK_NULL;
    }
    guest::st32(attr + TSATTR_NAME, name);
    0
}

pub fn cellSpursTasksetAttributeSetTasksetSize(attr: u32, size: u32) -> i32 {
    if attr == 0 {
        return ERR_NULL;
    }
    if attr & 7 != 0 {
        return ERR_ALIGN;
    }
    if !check_size(size) {
        return ERR_SIZE;
    }
    if !guest::range_valid(attr, TSATTR_BYTES) {
        return ERR_FAULT;
    }
    guest::st32(attr + TSATTR_SIZE, size);
    0
}

fn words(ea: u32) -> [u32; 4] {
    if ea == 0 {
        return [0; 4];
    }
    std::array::from_fn(|k| guest::r32(ea + 4 * k as u32))
}

/// `cellSpursCreateTask(taskset, id, elf, context, sizeContext, lsPattern, argument)`: seven
/// arguments. Takes the first free id of the taskset, writes the task into it and starts
/// the task's lifted SPU program, if there is one, on its own thread.
pub fn cellSpursCreateTask(
    ts: u32,
    id: u32,
    elf: u32,
    context: u32,
    _size: u32,
    ls_pattern: u32,
    argument: u32,
) -> i32 {
    let arg = words(argument);
    let lsp = words(ls_pattern);
    if ts == 0 {
        eprintln!("[cellSpurs] CreateTask REJECT null taskset (elf=0x{elf:08X})");
        return TASK_NULL;
    }
    if g_ydkj_real_taskset_ea.load(Ordering::Relaxed) == 0 {
        eprintln!("[cellSpurs] CreateTask REJECT no-init (taskset=0x{ts:08X} elf=0x{elf:08X})");
        return TASK_STAT;
    }
    // The search and the enabled bit are one atomic step, and ids recycle as tasks exit.
    let slot = taskset::take_slot(&mut Guest, ts, MAX_TASK);
    if slot >= MAX_TASK {
        eprintln!(
            "[cellSpurs] CreateTask: taskset 0x{ts:08X} has no free task id (all 128 enabled)"
        );
        return TASK_NOMEM;
    }
    {
        let mut t = lock(&TASKS);
        if !t.contains(&(ts, slot)) {
            t.push((ts, slot));
        }
    }
    // The id the guest signals with is the taskset slot, big-endian.
    if id != 0 {
        guest::st32(id, slot);
    }
    sys::spu_taskset_mark_running(ts, slot);
    sys::spu_taskset2_set_exit(ts, slot, 0, 0);
    taskset::add_task(
        &mut Guest,
        ts,
        slot,
        u64::from(elf),
        u64::from(context),
        arg,
        lsp,
    );
    g_ydkj_real_taskset_ea.store(ts, Ordering::Relaxed);
    g_ydkj_real_taskid.store(slot, Ordering::Relaxed);
    println!(
        "[cellSpurs] CreateTask(id={slot}, elf=0x{elf:08X}, arg={:08X} {:08X} {:08X} {:08X} ctx=0x{context:08X} lsp={:08X} {:08X} {:08X} {:08X})",
        arg[0], arg[1], arg[2], arg[3], lsp[0], lsp[1], lsp[2], lsp[3]
    );
    if elf != 0 {
        let image = guest::ptr(elf);
        let size = sys::elf_image_size(image, 2 << 20);
        if size != 0 {
            // SPURS tasks are persistent workers: run inline, this thread would block.
            sys::dispatch_async(image, size as u32, u64::from(context));
        }
    }
    0
}

/// The SDK's versioned task-attribute initialiser. Callers disagree on its shape: the default
/// is the six-argument form (r8 the 16-byte argument, r9/r10 leftovers) two unrelated titles
/// use; `SPURS_TASKATTR_LEGACY=1` reads all eight; `SPURS_TASKATTR_DESC=1` takes r7 as a
/// descriptor {context, size, lsPattern} and r8 as the argument.
#[allow(clippy::too_many_arguments, reason = "the firmware call")]
pub fn _cellSpursTaskAttributeInitialize(
    attr: u32,
    revision: u32,
    _sdk: u32,
    elf: u64,
    context: u64,
    size_ctx: u32,
    ls_pattern: u32,
    argument: u32,
) -> i32 {
    if attr == 0 {
        return TASK_NULL;
    }
    let (mut ctx, mut size, mut lsp, mut arg) = (context as u32, size_ctx, ls_pattern, argument);
    if !env_on("SPURS_TASKATTR_LEGACY") {
        (arg, lsp) = (size_ctx, 0);
    }
    if env_on("SPURS_TASKATTR_DESC") {
        let d = context as u32;
        (ctx, size, lsp, arg) = (
            guest::r32(d),
            guest::r32(d + 4),
            guest::r32(d + 8),
            size_ctx,
        );
    }
    guest::fill(attr, 0, TATTR_BYTES);
    guest::st32(attr + TATTR_REVISION, revision);
    guest::st32(attr + TATTR_SIZE_CTX, size);
    guest::st64(attr + TATTR_EA_CTX, u64::from(ctx));
    guest::st64(attr + TATTR_EA_ELF, elf);
    guest::st32(attr + TATTR_LS_PATTERN, lsp);
    guest::st32(attr + TATTR_ARGUMENT, arg);
    println!(
        "[cellSpurs] _TaskAttributeInitialize(eaElf=0x{elf:08X} ctx=0x{ctx:08X} szctx={size} lsp=0x{lsp:08X} arg=0x{arg:08X})"
    );
    0
}

pub fn cellSpursTaskAttributeInitialize(attr: u32) -> i32 {
    if attr == 0 {
        return TASK_NULL;
    }
    guest::fill(attr, 0, TATTR_BYTES);
    guest::st32(attr + TATTR_REVISION, 1);
    0
}

static TA_LOGS: AtomicU32 = AtomicU32::new(0);

pub fn cellSpursCreateTaskWithAttribute(ts: u32, id: u32, attr: u32) -> i32 {
    if attr == 0 {
        return TASK_NULL;
    }
    if first(&TA_LOGS, 6) {
        let w: Vec<String> = (0..16)
            .map(|k| format!("{:08X}", guest::r32(attr + 4 * k)))
            .collect();
        eprintln!(
            "[cellSpurs] CreateTaskWithAttr attr=0x{attr:08X} raw: {}",
            w.join(" ")
        );
    }
    cellSpursCreateTask(
        ts,
        id,
        guest::r64(attr + TATTR_EA_ELF) as u32,
        guest::r64(attr + TATTR_EA_CTX) as u32,
        guest::r32(attr + TATTR_SIZE_CTX),
        guest::r32(attr + TATTR_LS_PATTERN),
        guest::r32(attr + TATTR_ARGUMENT),
    )
}

pub fn _cellSpursTaskAttribute2Initialize(attr: u32, revision: u32) -> i32 {
    if attr == 0 {
        return TASK_NULL;
    }
    if !guest::range_valid(attr, 0x24) {
        return ERR_FAULT;
    }
    guest::fill(attr, 0, 0x24);
    guest::st32(attr, revision);
    0
}

/// Creates and starts a task like `cellSpursCreateTask`, context and LS pattern from the
/// attribute. No signal goes with it.
pub fn cellSpursCreateTask2(ts: u32, id: u32, elf: u32, argument: u32, attr: u32) -> i32 {
    if ts == 0 || id == 0 || elf == 0 {
        return TASK_NULL;
    }
    let (mut ctx, mut size, mut lsp) = (0, 0, 0);
    if attr != 0 {
        if !guest::range_valid(attr, TASK2ATTR_NAME + 4) {
            return ERR_FAULT;
        }
        size = guest::r32(attr + TASK2ATTR_SIZE_CTX);
        ctx = guest::r64(attr + TASK2ATTR_EA_CTX) as u32;
        lsp = attr + TASK2ATTR_LS_PAT;
    }
    cellSpursCreateTask(ts, id, elf, ctx, size, lsp, argument)
}

/// Finds a task created in `ts` with id `id`; its exit code is 0 (no task here reports one).
pub fn cellSpursJoinTask(ts: u32, id: u32, exit_code: u32) -> i32 {
    println!("[cellSpurs] JoinTask(id={id})");
    let mut t = lock(&TASKS);
    let Some(k) = t.iter().position(|&e| e == (ts, id)) else {
        return TASK_SRCH;
    };
    t.swap_remove(k);
    if exit_code != 0 {
        guest::st32(exit_code, 0);
    }
    0
}

/// Sets the task's bit in the taskset's signalled set and wakes it.
pub fn cellSpursSendSignal(ts: u32, id: u32) -> i32 {
    println!("[cellSpurs] SendSignal(taskset=0x{ts:08X} id={id})");
    if ts != 0 {
        sys::spu_taskset_signal_task(ts, id);
    }
    0
}

pub fn _cellSpursSendSignal(ts: u32, id: u32) -> i32 {
    cellSpursSendSignal(ts, id)
}

pub fn cellSpursTaskExitCodeInitialize(ea: u32) -> i32 {
    if ea == 0 {
        return ERR_NULL;
    }
    if ea & 0x7F != 0 {
        return ERR_ALIGN;
    }
    if !guest::range_valid(ea, 0x80) {
        return ERR_FAULT;
    }
    guest::fill(ea, 0, 0x80);
    0
}

const LS_BLOCK: u32 = 2048;
const LS_SIZE: u64 = 256 * 1024;

/// The local-store blocks (2 KB each, bit 0 the MSB of the first word) the ELF's read-only
/// `PT_LOAD` segments cover.
fn read_only_pattern(elf: &[u8]) -> [u64; 2] {
    let mut word = [0u64; 2];
    if elf.len() < 0x34 || elf[..6] != [0x7F, b'E', b'L', b'F', 1, 2] {
        return word;
    }
    let be32 = |o: usize| {
        elf.get(o..o + 4)
            .map_or(0, |b| u32::from_be_bytes([b[0], b[1], b[2], b[3]]))
    };
    let phoff = be32(0x1C) as usize;
    let phentsize = usize::from(u16::from_be_bytes([elf[0x2A], elf[0x2B]])).max(0x20);
    let phnum = usize::from(u16::from_be_bytes([elf[0x2C], elf[0x2D]]));
    for i in 0..phnum {
        let ph = phoff + i * phentsize;
        let (ty, vaddr, memsz, flags) = (be32(ph), be32(ph + 8), be32(ph + 0x14), be32(ph + 0x18));
        if ty != 1 || memsz == 0 || flags & 2 != 0 || u64::from(vaddr) + u64::from(memsz) > LS_SIZE
        {
            continue;
        }
        for b in vaddr / LS_BLOCK..=(vaddr + memsz - 1) / LS_BLOCK {
            word[(b >> 6) as usize] |= 1 << (63 - (b & 63));
        }
    }
    word
}

static RO_LOGS: AtomicU32 = AtomicU32::new(0);

pub fn cellSpursTaskGetReadOnlyAreaPattern(pattern: u32, elf: u32) -> i32 {
    if pattern == 0 {
        return TASK_NULL;
    }
    let word = if elf == 0 {
        [0; 2]
    } else {
        // The header and program headers lie within the first 64 KB of any task image.
        read_only_pattern(&guest::bytes(elf, 0x1_0000))
    };
    guest::st64(pattern, word[0]);
    guest::st64(pattern + 8, word[1]);
    if first(&RO_LOGS, 8) {
        println!(
            "[cellSpurs] TaskGetReadOnlyAreaPattern(elf=0x{elf:08X}) -> {:016X} {:016X}",
            word[0], word[1]
        );
    }
    0
}

/// The SPU registers (2 KB) plus 2 KB per local-store block the pattern says to save,
/// 128-aligned.
pub fn cellSpursTaskGetContextSaveAreaSize(size_out: u32, pattern: u32) -> i32 {
    if size_out == 0 || pattern == 0 {
        return TASK_NULL;
    }
    let blocks = guest::r64(pattern).count_ones() + guest::r64(pattern + 8).count_ones();
    let size = (2048 + blocks * LS_BLOCK).next_multiple_of(128);
    guest::st32(size_out, size);
    0
}

/// A barrier's SPU side reads the count of tasks still to arrive at +0x04 and the taskset at
/// +0x34; the rest starts zeroed.
pub fn cellSpursBarrierInitialize(ts: u32, barrier: u32, total: u32) -> i32 {
    if ts == 0 || barrier == 0 {
        return TASK_NULL;
    }
    if (ts | barrier) & 127 != 0 {
        return TASK_ALIGN;
    }
    if total == 0 || total > MAX_TASK {
        return TASK_INVAL;
    }
    guest::fill(barrier, 0, 128);
    guest::st32(barrier + 4, total);
    guest::st32(barrier + 0x34, ts);
    println!(
        "[cellSpurs] BarrierInitialize(taskset=0x{ts:08X}, barrier=0x{barrier:08X}, total={total})"
    );
    0
}

/// `CellSpursTasksetInfo`: 128 task entries of 0x48 bytes (left zero: "no task"), then the
/// taskset's argument, workload id, last task, name and handler, and size.
pub fn cellSpursGetTasksetInfo(ts: u32, info: u32) -> i32 {
    if ts == 0 || info == 0 {
        return TASK_NULL;
    }
    if ts & 127 != 0 {
        return TASK_ALIGN;
    }
    guest::fill(info, 0, 0x2420);
    guest::st64(info + 0x2400, guest::r64(ts + CSTS_ARGS));
    guest::st32(info + 0x2408, guest::r32(ts + CSTS_WID));
    guest::st32(info + 0x241C, guest::r32(ts + CSTS_SIZE_FIELD));
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn join_finds_the_id_create_handed_back() {
        // The C table recorded a global counter as the id but handed the guest the slot, so a
        // join by the returned id missed (SRCH) once ids diverged.
        lock(&TASKS).push((0x8000, 5));
        assert_eq!(cellSpursJoinTask(0x8000, 5, 0), 0);
        assert_eq!(cellSpursJoinTask(0x8000, 5, 0), TASK_SRCH);
    }

    #[test]
    fn context_size_and_pattern() {
        guest::reset();
        let mut elf = vec![0u8; 0x100];
        elf[..6].copy_from_slice(&[0x7F, b'E', b'L', b'F', 1, 2]);
        elf[0x1C..0x20].copy_from_slice(&0x40u32.to_be_bytes());
        elf[0x2A..0x2C].copy_from_slice(&0x20u16.to_be_bytes());
        elf[0x2C..0x2E].copy_from_slice(&2u16.to_be_bytes());
        // A read-only segment over LS 0..0x1000 (blocks 0, 1), a writable one after it.
        for (k, (vaddr, size, flags)) in [(0u32, 0x1000u32, 5u32), (0x1000, 0x800, 6)]
            .into_iter()
            .enumerate()
        {
            let ph = 0x40 + 0x20 * k;
            elf[ph..ph + 4].copy_from_slice(&1u32.to_be_bytes());
            elf[ph + 8..ph + 12].copy_from_slice(&vaddr.to_be_bytes());
            elf[ph + 0x14..ph + 0x18].copy_from_slice(&size.to_be_bytes());
            elf[ph + 0x18..ph + 0x1C].copy_from_slice(&flags.to_be_bytes());
        }
        assert_eq!(read_only_pattern(&elf), [0xC000_0000_0000_0000, 0]);
        guest::st64(0x100, 0xC000_0000_0000_0000);
        guest::st64(0x108, 1);
        assert_eq!(cellSpursTaskGetContextSaveAreaSize(0x200, 0x100), 0);
        assert_eq!(guest::r32(0x200), 2048 + 3 * 2048);
    }

    #[test]
    fn taskset_attribute_size_round_trip() {
        guest::reset();
        assert_eq!(
            _cellSpursTasksetAttributeInitialize(0x400, 0, 0, 0x1234, 0, 4),
            0
        );
        assert_eq!(cellSpursTasksetAttributeSetTasksetSize(0x400, 0x2900), 0);
        assert_eq!(
            cellSpursTasksetAttributeSetTasksetSize(0x400, 0x2000),
            ERR_SIZE
        );
        assert_eq!(
            (guest::r32(0x400), guest::r64(0x408), guest::r32(0x420)),
            (1, 0x1234, 0x2900)
        );
    }
}

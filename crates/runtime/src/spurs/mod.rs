//! SPURS, the SPU runtime: instances and workloads, tasksets and tasks, event flags, job
//! chains and their jobs, queues and Edge zlib, job queues and cellDaisy pipes.
//!
//! Ported from ps3recomp's `libs/spurs/cellSpurs.c` and `runtime/spu/spurs_job.c`, MIT, see
//! CREDITS.md. The kernel's scheduling rules are `crate::spu::spurs_sched` and
//! `crate::spu::spurs_admit`; this module is the HLE surface and what touches guest memory.

#![allow(non_snake_case, reason = "firmware names")]

pub mod daisy;
pub mod event_flag;
pub(crate) mod guest;
pub mod instance;
pub mod job;
pub mod job_chain;
pub mod job_queue;
pub mod jobs;
pub(crate) mod policy;
pub mod queue;
pub(crate) mod sys;
pub mod task;
pub(crate) mod task_run;
pub mod task_signal;
pub mod task_syscall;
pub mod taskset;

use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Mutex, MutexGuard, PoisonError, RwLock};

pub use instance::install_commit_hook;

const fn err(code: u32) -> i32 {
    code as i32
}

// CELL_SPURS_CORE_ERROR_*.
const CORE: u32 = 0x8041_0700;
pub const CORE_INVAL: i32 = err(CORE | 0x02);
pub const CORE_NOMEM: i32 = err(CORE | 0x04);
pub const CORE_SRCH: i32 = err(CORE | 0x05);
pub const CORE_PERM: i32 = err(CORE | 0x09);
pub const CORE_BUSY: i32 = err(CORE | 0x0A);
pub const CORE_STAT: i32 = err(CORE | 0x0F);
pub const CORE_ALIGN: i32 = err(CORE | 0x10);
pub const CORE_NULL: i32 = err(CORE | 0x11);
// CELL_SPURS_TASK_ERROR_*.
const TASK: u32 = 0x8041_0900;
pub const TASK_AGAIN: i32 = err(TASK | 0x01);
pub const TASK_INVAL: i32 = err(TASK | 0x02);
pub const TASK_NOMEM: i32 = err(TASK | 0x04);
pub const TASK_SRCH: i32 = err(TASK | 0x05);
pub const TASK_BUSY: i32 = err(TASK | 0x0A);
pub const TASK_STAT: i32 = err(TASK | 0x0F);
pub const TASK_ALIGN: i32 = err(TASK | 0x10);
pub const TASK_NULL: i32 = err(TASK | 0x11);
/// CELL_SPURS_POLICY_MODULE_ERROR_BUSY.
pub const POLICY_BUSY: i32 = err(0x8041_080A);

/// Locks `m`, through a poisoning: a panicked HLE call must not wedge every later one.
pub(crate) fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

/// True for the first `n` calls on `counter`: log the first few of something.
pub(crate) fn first(counter: &AtomicU32, n: u32) -> bool {
    counter.load(Ordering::Relaxed) < n && counter.fetch_add(1, Ordering::Relaxed) < n
}

/// Whether the environment variable `name` is set, read once per name.
pub(crate) fn env_on(name: &'static str) -> bool {
    static SEEN: RwLock<Vec<(&'static str, bool)>> = RwLock::new(Vec::new());
    let find = |v: &[(&'static str, bool)]| {
        v.iter()
            .find(|e| std::ptr::eq(e.0, name) || e.0 == name)
            .map(|e| e.1)
    };
    if let Some(on) = find(&SEEN.read().unwrap_or_else(PoisonError::into_inner)) {
        return on;
    }
    let on = std::env::var_os(name).is_some();
    let mut w = SEEN.write().unwrap_or_else(PoisonError::into_inner);
    if find(&w).is_none() {
        w.push((name, on));
    }
    on
}

#[allow(
    clippy::wildcard_imports,
    reason = "the export table names every handler"
)]
use {daisy::*, event_flag::*, instance::*, job_queue::*, jobs::*, queue::*, task::*};

/// The firmware names this module serves (cellSpurs, cellSpursJq and cellDaisy).
pub static EXPORTS: &[crate::hle::Export] = crate::hle_exports![
    // Instances and workloads.
    cellSpursInitialize,
    cellSpursInitializeWithAttribute,
    cellSpursInitializeWithAttribute2,
    cellSpursFinalize,
    cellSpursAttributeInitialize,
    _cellSpursAttributeInitialize,
    cellSpursAttributeSetNamePrefix,
    cellSpursAttributeSetSpuThreadGroupType,
    cellSpursAttributeEnableSpuPrintfIfAvailable,
    cellSpursAttributeEnableSystemWorkload,
    cellSpursGetNumSpuThread,
    cellSpursSetMaxContention,
    cellSpursSetPriorities,
    cellSpursAddWorkload,
    cellSpursAddWorkloadWithAttribute,
    cellSpursGetWorkloadFlag,
    _cellSpursWorkloadFlagReceiver,
    cellSpursWorkloadAttributeSetName,
    cellSpursRemoveWorkload,
    cellSpursReadyCountStore,
    cellSpursReadyCountSwap,
    cellSpursReadyCountCompareAndSwap,
    cellSpursWakeUp,
    cellSpursRequestIdleSpu,
    cellSpursShutdownWorkload,
    cellSpursWaitForWorkloadShutdown,
    cellSpursGetWorkloadInfo,
    cellSpursGetInfo,
    cellSpursSetExceptionEventHandler,
    cellSpursSetGlobalExceptionEventHandler,
    cellSpursAttachLv2EventQueue,
    cellSpursDetachLv2EventQueue,
    // Tasksets and tasks.
    cellSpursCreateTaskset,
    cellSpursCreateTasksetWithAttribute,
    _cellSpursTasksetAttribute2Initialize,
    cellSpursCreateTaskset2,
    cellSpursDestroyTaskset,
    cellSpursShutdownTaskset,
    cellSpursJoinTaskset,
    cellSpursTasksetAttributeInitialize,
    _cellSpursTasksetAttributeInitialize,
    cellSpursTasksetAttributeSetName,
    cellSpursTasksetAttributeSetTasksetSize,
    cellSpursCreateTask,
    _cellSpursTaskAttributeInitialize,
    cellSpursTaskAttributeInitialize,
    cellSpursCreateTaskWithAttribute,
    _cellSpursTaskAttribute2Initialize,
    cellSpursCreateTask2,
    cellSpursJoinTask,
    cellSpursSendSignal,
    _cellSpursSendSignal,
    cellSpursTaskExitCodeInitialize,
    cellSpursTaskGetReadOnlyAreaPattern,
    cellSpursTaskGetContextSaveAreaSize,
    cellSpursBarrierInitialize,
    cellSpursGetTasksetInfo,
    // Event flags.
    cellSpursEventFlagInitialize,
    _cellSpursEventFlagInitialize,
    cellSpursEventFlagAttachLv2EventQueue,
    cellSpursEventFlagDetachLv2EventQueue,
    cellSpursEventFlagSet,
    cellSpursEventFlagWait,
    cellSpursEventFlagTryWait,
    cellSpursEventFlagClear,
    cellSpursEventFlagGetDirection,
    // Job chains.
    _cellSpursJobChainAttributeInitialize,
    cellSpursJobChainAttributeSetName,
    cellSpursCreateJobChainWithAttribute,
    cellSpursCreateJobChain,
    cellSpursJobGuardInitialize,
    cellSpursJobGuardNotify,
    cellSpursJobGuardReset,
    cellSpursRunJobChain,
    cellSpursKickJobChain,
    cellSpursShutdownJobChain,
    cellSpursJoinJobChain,
    cellSpursJobChainGetError,
    // Queues.
    _cellSpursQueueInitialize,
    cellSpursQueueClear,
    cellSpursQueueSize,
    cellSpursQueuePushBody,
    cellSpursQueueAttachLv2EventQueue,
    _cellSpursLFQueueInitialize,
    cellSpursLFQueueAttachLv2EventQueue,
    cellSpursLFQueueDetachLv2EventQueue,
    _cellSpursLFQueuePushBody,
    // Job queues.
    cellSpursJobQueueAttributeInitialize,
    cellSpursJobQueueAttributeSetMaxGrab,
    cellSpursCreateJobQueue,
    cellSpursDestroyJobQueue,
    cellSpursJobQueuePush,
    cellSpursJobQueuePushJob,
    cellSpursJobQueuePort2Create,
    cellSpursJobQueuePort2Destroy,
    cellSpursJobQueuePort2PushSync,
    cellSpursJobQueueSendSignal,
    cellSpursJobQueueWait,
    cellSpursJobQueueTryWait,
    cellSpursJobQueueGetCount,
    cellSpursJobQueueSemaphoreTryAcquire,
    // cellDaisy.
    cellDaisyPipeAttributeInitialize,
    cellDaisyCreatePipe,
    cellDaisyDestroyPipe,
    cellDaisyPipePush,
    cellDaisyPipeTryPush,
    cellDaisyPipePop,
    cellDaisyPipeTryPop,
    cellDaisyPipeGetCount,
    cellDaisyPipeGetFreeCount,
];

/// The two nine-argument workload attribute initialisers, which read their last argument from
/// the caller's stack.
pub static STACK_ARG_EXPORTS: &[crate::hle::Export] = &[
    crate::hle::Export {
        name: c"_cellSpursWorkloadAttributeInitialize",
        handler: workload_attribute_initialize_ctx,
    },
    crate::hle::Export {
        name: c"cellSpursWorkloadAttributeInitialize",
        handler: public_workload_attribute_initialize_ctx,
    },
];

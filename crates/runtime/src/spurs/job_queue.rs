//! cellSpursJq, SPURS job queues (ported from ps3recomp's `libs/spurs/cellSpursJq.c`).
//!
//! No job runs: a push is accepted and completes at once, with a fresh id the guest can wait
//! on. A queue remembers the last 256 completed ids, so `Wait` and `TryWait` answer for those
//! and refuse others (`JOB_NOT_FOUND` and `BUSY`); before any push both refuse every id. A
//! port is the queue's handle. Signals and the semaphore succeed and do nothing.
//!
//! Differences from the C, both fixes: the queue handle and the attribute fields are big-endian
//! in guest memory (the C stored them in host order), and the pending count, which a push
//! raised and its immediate completion lowered again, is gone: it was always 0, so the queue
//! never filled and `GetCount` reports 0 as before.

use std::sync::{Mutex, MutexGuard, PoisonError};

use super::guest;

const ERROR_INVALID_ARGUMENT: i32 = 0x8041_0A03_u32.cast_signed();
const ERROR_OUT_OF_MEMORY: i32 = 0x8041_0A04_u32.cast_signed();
const ERROR_BUSY: i32 = 0x8041_0A05_u32.cast_signed();
const ERROR_JOB_NOT_FOUND: i32 = 0x8041_0A06_u32.cast_signed();

const MAX_QUEUES: usize = 16;
/// Completed ids a queue remembers.
const REMEMBERED: usize = 256;
/// `CellSpursJobQueueAttribute`: maxJobs, maxGrab, priorities[8], flags, reserved[4].
const ATTR_SIZE: usize = 36;
const PRIORITY_NORMAL: u8 = 8;

#[derive(Clone)]
struct Queue {
    next_id: u32,
    /// The last [`REMEMBERED`] completed ids, oldest overwritten first; 0 is never an id.
    done: [u32; REMEMBERED],
    done_at: usize,
}

impl Queue {
    const fn new() -> Self {
        Self {
            next_id: 1,
            done: [0; REMEMBERED],
            done_at: 0,
        }
    }

    /// Accepts a job; it completes at once. Returns its id.
    fn push(&mut self) -> u32 {
        let id = self.next_id;
        self.next_id = self.next_id.wrapping_add(1).max(1);
        self.done[self.done_at] = id;
        self.done_at = (self.done_at + 1) % REMEMBERED;
        id
    }

    fn completed(&self, id: u32) -> bool {
        id != 0 && self.done.contains(&id)
    }
}

struct Queues([Option<Box<Queue>>; MAX_QUEUES]);

impl Queues {
    fn create(&mut self) -> Result<u32, i32> {
        let slot = self
            .0
            .iter()
            .position(Option::is_none)
            .ok_or(ERROR_OUT_OF_MEMORY)?;
        self.0[slot] = Some(Box::new(Queue::new()));
        Ok(slot as u32)
    }

    fn get(&mut self, handle: u32) -> Result<&mut Queue, i32> {
        self.0
            .get_mut(handle as usize)
            .and_then(Option::as_deref_mut)
            .ok_or(ERROR_INVALID_ARGUMENT)
    }

    /// `Wait` and `TryWait`: whether job `id` has completed, else `missing`.
    fn wait(&mut self, handle: u32, id: u32, missing: i32) -> Result<(), i32> {
        if self.get(handle)?.completed(id) {
            Ok(())
        } else {
            Err(missing)
        }
    }
}

static QUEUES: Mutex<Queues> = Mutex::new(Queues([const { None }; MAX_QUEUES]));

fn queues() -> MutexGuard<'static, Queues> {
    QUEUES.lock().unwrap_or_else(PoisonError::into_inner)
}

const fn rc(r: Result<(), i32>) -> i32 {
    match r {
        Ok(()) => 0,
        Err(e) => e,
    }
}

/// The handle stored at guest `jq`.
fn handle(jq: u32) -> Result<u32, i32> {
    guest::ea(jq)
        .map(guest::read32)
        .ok_or(ERROR_INVALID_ARGUMENT)
}

fn push(handle: u32, id: u32) -> i32 {
    match queues().get(handle).map(Queue::push) {
        Ok(new) => {
            if let Some(out) = guest::ea(id) {
                guest::write32(out, new);
            }
            0
        }
        Err(e) => e,
    }
}

pub fn cellSpursJobQueueAttributeInitialize(attr: u32) -> i32 {
    let Some(attr) = guest::ea(attr) else {
        return ERROR_INVALID_ARGUMENT;
    };
    let mut b = [0u8; ATTR_SIZE];
    b[0..4].copy_from_slice(&64u32.to_be_bytes());
    b[4..8].copy_from_slice(&1u32.to_be_bytes());
    b[8..16].fill(PRIORITY_NORMAL);
    guest::write(attr, &b);
    0
}

pub fn cellSpursJobQueueAttributeSetMaxGrab(attr: u32, max_grab: u32) -> i32 {
    guest::ea(attr).map_or(ERROR_INVALID_ARGUMENT, |a| {
        guest::write32(a + 4, max_grab);
        0
    })
}

pub fn cellSpursCreateJobQueue(
    _spurs: u32,
    jq: u32,
    attr: u32,
    _buffer: u32,
    _buffer_size: u32,
) -> i32 {
    println!("[cellSpursJq] CreateJobQueue()");
    let (Some(jq), Some(_)) = (guest::ea(jq), guest::ea(attr)) else {
        return ERROR_INVALID_ARGUMENT;
    };
    match queues().create() {
        Ok(h) => {
            guest::write32(jq, h);
            0
        }
        Err(e) => e,
    }
}

pub fn cellSpursDestroyJobQueue(jq: u32) -> i32 {
    rc(handle(jq).and_then(|h| {
        let mut q = queues();
        q.get(h)?;
        println!("[cellSpursJq] DestroyJobQueue({h})");
        q.0[h as usize] = None;
        Ok(())
    }))
}

pub fn cellSpursJobQueuePush(jq: u32, _job: u32, _job_size: u32, _tag: u32, id: u32) -> i32 {
    handle(jq).map_or_else(|e| e, |h| push(h, id))
}

pub fn cellSpursJobQueuePushJob(jq: u32, job: u32, tag: u32, id: u32) -> i32 {
    cellSpursJobQueuePush(jq, job, 256, tag, id)
}

pub fn cellSpursJobQueuePort2Create(jq: u32, port: u32) -> i32 {
    let (Some(jq), Some(port)) = (guest::ea(jq), guest::ea(port)) else {
        return ERROR_INVALID_ARGUMENT;
    };
    guest::write32(port, guest::read32(jq));
    0
}

pub fn cellSpursJobQueuePort2Destroy(_port: u32) -> i32 {
    0
}

pub fn cellSpursJobQueuePort2PushSync(
    port: u32,
    _job: u32,
    _job_size: u32,
    _tag: u32,
    id: u32,
) -> i32 {
    handle(port).map_or_else(|e| e, |h| push(h, id))
}

pub fn cellSpursJobQueueSendSignal(_jq: u32, _id: u32) -> i32 {
    0
}

pub fn cellSpursJobQueueWait(jq: u32, id: u32) -> i32 {
    rc(handle(jq).and_then(|h| queues().wait(h, id, ERROR_JOB_NOT_FOUND)))
}

pub fn cellSpursJobQueueTryWait(jq: u32, id: u32) -> i32 {
    rc(handle(jq).and_then(|h| queues().wait(h, id, ERROR_BUSY)))
}

pub fn cellSpursJobQueueGetCount(jq: u32, count: u32) -> i32 {
    rc((|| {
        let out = guest::ea(count).ok_or(ERROR_INVALID_ARGUMENT)?;
        queues().get(handle(jq)?)?;
        guest::write32(out, 0);
        Ok(())
    })())
}

pub fn cellSpursJobQueueSemaphoreTryAcquire(_jq: u32) -> i32 {
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    fn table() -> Queues {
        Queues([const { None }; MAX_QUEUES])
    }

    #[test]
    fn push_completes_and_wait_answers() {
        let mut t = table();
        let h = t.create().unwrap();
        assert_eq!(t.wait(h, 1, ERROR_BUSY), Err(ERROR_BUSY));
        let q = t.get(h).unwrap();
        assert_eq!(q.push(), 1);
        assert_eq!(q.push(), 2);
        assert_eq!(t.wait(h, 1, ERROR_JOB_NOT_FOUND), Ok(()));
        assert_eq!(t.wait(h, 0, ERROR_BUSY), Err(ERROR_BUSY));
        assert_eq!(t.wait(h, 3, ERROR_BUSY), Err(ERROR_BUSY));
    }

    #[test]
    fn remembers_last_256() {
        let mut t = table();
        let h = t.create().unwrap();
        let q = t.get(h).unwrap();
        for _ in 0..300 {
            q.push();
        }
        assert!(!q.completed(44));
        assert!(q.completed(45));
        assert!(q.completed(300));
    }

    #[test]
    fn slots_fill_and_reuse() {
        let mut t = table();
        for i in 0..MAX_QUEUES as u32 {
            assert_eq!(t.create(), Ok(i));
        }
        assert_eq!(t.create(), Err(ERROR_OUT_OF_MEMORY));
        t.0[3] = None;
        assert_eq!(t.create(), Ok(3));
        assert_eq!(t.get(16).err(), Some(ERROR_INVALID_ARGUMENT));
    }
}

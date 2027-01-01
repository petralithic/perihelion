//! The threads that translate programs and build pipelines while the game draws. One slow compile
//! (up to 0.4 s on `MoltenVK`) does not hold the ones behind it, so there are several.

use super::Maker;
use super::shaders::{Build, Translation};
use crate::rsx::vulkan::lists::variants::MAX_WORDS;
use std::collections::VecDeque;
use std::ffi::CString;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::thread::JoinHandle;
use std::time::Duration;

/// The most jobs waiting.
const MOST: usize = 1024;

pub enum Job {
    Translate(Arc<Translation>),
    Build(Arc<Build>),
}

impl Job {
    /// Its pair was released: nobody else holds it.
    fn unwanted(&self) -> bool {
        match self {
            Self::Translate(t) => Arc::strong_count(t) == 1,
            Self::Build(b) => Arc::strong_count(b) == 1,
        }
    }
}

/// What the draws and these threads have to do: while there is any, the threads that build ahead
/// hold off, since the driver takes compiles in turn.
#[derive(Default)]
pub struct Load {
    /// Draws waiting for a pipeline or building one.
    pub urgent: AtomicU32,
    /// Jobs queued or running.
    pub active: AtomicU32,
}

impl Load {
    pub fn is_busy(&self) -> bool {
        self.urgent.load(Ordering::Relaxed) > 0 || self.is_active()
    }

    pub fn is_active(&self) -> bool {
        self.active.load(Ordering::Relaxed) > 0
    }
}

#[derive(Default)]
struct Queue {
    jobs: VecDeque<Job>,
    stop: bool,
}

#[derive(Default)]
struct Shared {
    queue: Mutex<Queue>,
    wake: Condvar,
}

impl Shared {
    fn lock(&self) -> MutexGuard<'_, Queue> {
        self.queue.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The next job, `None` to stop.
    fn next(&self) -> Option<Job> {
        let mut q = self
            .wake
            .wait_while(self.lock(), |q| q.jobs.is_empty() && !q.stop)
            .unwrap_or_else(PoisonError::into_inner);
        if q.stop { None } else { q.jobs.pop_front() }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Settings {
    pub threads: u32,
    /// `APH_PIPELINE_TEST_DELAY_MS`: every job takes this much longer, as with a slow driver's cold
    /// cache.
    pub delay: Duration,
}

/// Started by the first job.
pub struct Builders {
    settings: Settings,
    pub load: Arc<Load>,
    shared: Arc<Shared>,
    threads: Vec<JoinHandle<()>>,
    /// None could be started: a draw builds its own.
    off: bool,
}

impl Builders {
    /// With no threads in the settings there are never any.
    pub fn new(settings: Settings, load: Arc<Load>) -> Self {
        Self {
            settings,
            load,
            shared: Arc::default(),
            threads: Vec::new(),
            off: settings.threads == 0,
        }
    }

    pub const fn are_off(&self) -> bool {
        self.off
    }

    /// Whether it was taken: not when the queue is full or there are no threads.
    pub fn queue(&mut self, maker: &Arc<dyn Maker>, job: Job) -> bool {
        self.start(maker);
        if self.off {
            return false;
        }
        let mut q = self.shared.lock();
        if q.jobs.len() >= MOST {
            return false;
        }
        self.load.active.fetch_add(1, Ordering::Relaxed);
        q.jobs.push_back(job);
        drop(q);
        self.shared.wake.notify_one();
        true
    }

    fn start(&mut self, maker: &Arc<dyn Maker>) {
        if self.off || !self.threads.is_empty() {
            return;
        }
        self.threads = (0..self.settings.threads as usize)
            .map_while(|i| {
                let (maker, load) = (Arc::clone(maker), Arc::clone(&self.load));
                let (shared, delay) = (Arc::clone(&self.shared), self.settings.delay);
                std::thread::Builder::new()
                    .name(format!("pipeline build {i}"))
                    .spawn(move || work(i, &maker, &load, &shared, delay))
                    .ok()
            })
            .collect();
        self.off = self.threads.is_empty();
    }

    /// Each finishes the job it is on. The rest are forgotten.
    pub fn stop(&mut self) {
        let jobs = {
            let mut q = self.shared.lock();
            q.stop = true;
            std::mem::take(&mut q.jobs)
        };
        self.shared.wake.notify_all();
        for t in self.threads.drain(..) {
            let _ = t.join();
        }
        let left = u32::try_from(jobs.len()).unwrap_or(0);
        self.load.active.fetch_sub(left, Ordering::Relaxed);
        self.off = true;
    }
}

impl Drop for Builders {
    fn drop(&mut self) {
        self.stop();
    }
}

fn work(i: usize, maker: &Arc<dyn Maker>, load: &Load, shared: &Shared, delay: Duration) {
    super::super::threads::place(c"pipeline-build", false);
    if let Ok(name) = CString::new(format!("pipeline build {i}")) {
        crate::thread::thread_started(&name);
    }
    let mut words = vec![0; MAX_WORDS as usize];
    while let Some(job) = shared.next() {
        if !job.unwanted() {
            std::thread::sleep(delay);
            match &job {
                Job::Translate(t) => t.run(maker, &mut words),
                Job::Build(b) => b.run(maker, i),
            }
        }
        drop(job);
        load.active.fetch_sub(1, Ordering::Relaxed);
    }
}

//! `RSX_PIPELINE_LIST`'s variants built before a draw needs them, by threads of low priority.
//!
//! They are built when the pipeline cache gave nothing to start from: after a driver update every
//! area otherwise stalled once, 0.2 to 1.7 s at a time, while the new driver compiled its pipelines
//! at first use. `RSX_PIPELINE_PREWARM=0` never builds them, `1` always does.
//!
//! `keep`, the default on Apple's systems and Android and wherever shaders compile before play,
//! always builds them and keeps them for the draws ([`Kept`]): `MoltenVK` compiles the Metal
//! library even for a pipeline cache hit, 20 ms to 1.6 s on the render thread. The workers then
//! each have a cache of their own, merged into the main one once all are done.

use super::cache::{self, compiles_first};
use super::{Bench, Pipelines, Unbuilt, setting};
use crate::rsx::shader_cache::{self, Programs};
use crate::rsx::vulkan::lists::ffi as lists;
use crate::rsx::vulkan::lists::regen::Regen;
use crate::rsx::vulkan::lists::variants::{MAX_WORDS, Variant};
use crate::rsx::vulkan::threads::place;
use ash::vk;
use std::collections::HashMap;
use std::ffi::CString;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// The start's own workers (up to 8) and those that join them for the compile before play.
const WORKERS: usize = 16;

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Slot {
    Listed,
    Building,
    Ready(vk::Pipeline),
    /// It couldn't be built.
    None,
    /// A draw has it, or builds it itself.
    Taken,
}

/// What a draw finds of its variant.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Take {
    /// Not here: the draw builds it.
    None,
    /// Now the draw's.
    Ready(vk::Pipeline),
    /// Ask again.
    Building,
}

/// The variants kept for the draws, by key. They stay alive until the renderer stops, outside the
/// draw engine's eviction, so only the newest [`Self::most`] of the list are; the older ones are
/// still built, which warms the driver's cache, and destroyed.
#[derive(Default)]
pub(super) struct Kept {
    slots: HashMap<u64, Slot>,
    pub most: usize,
}

impl Kept {
    /// Lists the newest of `records`, which are newest last, that there is room for.
    pub fn list(&mut self, records: &[Variant]) {
        let room = self.most.saturating_sub(self.slots.len());
        for v in &records[records.len().saturating_sub(room)..] {
            self.slots.entry(v.key()).or_insert(Slot::Listed);
        }
    }

    pub fn take(&mut self, key: u64) -> Take {
        let Some(slot) = self.slots.get_mut(&key) else {
            return Take::None;
        };
        let found = match *slot {
            Slot::Building => return Take::Building,
            Slot::Ready(p) => Take::Ready(p),
            Slot::None => return Take::None,
            Slot::Listed | Slot::Taken => Take::None,
        };
        *slot = Slot::Taken;
        found
    }

    /// Whether a worker is to build it. `None` when it isn't kept.
    pub fn begin(&mut self, key: u64) -> Option<bool> {
        let slot = self.slots.get_mut(&key)?;
        let listed = *slot == Slot::Listed;
        if listed {
            *slot = Slot::Building;
        }
        Some(listed)
    }

    pub fn finish(&mut self, key: u64, built: Option<vk::Pipeline>) {
        self.slots
            .insert(key, built.map_or(Slot::None, Slot::Ready));
    }

    /// None of the rest will be built.
    fn give_up(&mut self) {
        for slot in self.slots.values_mut().filter(|s| **s == Slot::Listed) {
            *slot = Slot::None;
        }
    }

    /// How many were built or are a draw's.
    pub fn count(&self) -> usize {
        let has = |s: &&Slot| matches!(s, Slot::Ready(_) | Slot::Taken);
        self.slots.values().filter(has).count()
    }
}

/// What the workers build, and from which programs.
struct Work {
    records: Vec<Variant>,
    programs: Programs,
}

/// How far it is.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Counts {
    pub built: u32,
    pub failed: u32,
    pub absent: u32,
    pub running: bool,
    pub kept: u32,
    pub keep_cap: u32,
}

#[derive(Default)]
pub struct Prewarm {
    thread: Mutex<Option<JoinHandle<()>>>,
    /// Workers end after the pipeline they are building.
    stop: AtomicBool,
    /// The joined ones do.
    skip: AtomicBool,
    /// From its start until the last worker is out.
    running: AtomicBool,
    /// Every worker is out and their caches wait for [`Pipelines::release`].
    done: AtomicBool,
    /// Variants listed.
    total: AtomicU32,
    /// The next to build.
    next: AtomicU32,
    built: AtomicU32,
    failed: AtomicU32,
    absent: AtomicU32,
    /// Workers in. One may join only while it isn't 0.
    live: AtomicU32,
    /// The start's own workers, once they are in; 0 before.
    boot: AtomicU32,
    /// Places taken by joined workers.
    joined: [AtomicBool; WORKERS],
    work: Mutex<Option<Arc<Work>>>,
    keeps: AtomicBool,
    kept: Mutex<Kept>,
    /// The workers' own, when it keeps.
    caches: Mutex<[vk::PipelineCache; WORKERS]>,
    began: Mutex<Option<Instant>>,
}

impl Prewarm {
    fn seconds(&self) -> f64 {
        lock(&self.began).map_or(0.0, |t| t.elapsed().as_secs_f64())
    }

    fn stopped(&self) -> bool {
        self.stop.load(Ordering::Acquire)
    }

    pub fn is_running(&self) -> bool {
        self.running.load(Ordering::Acquire)
    }

    pub(super) fn keeps(&self, key: u64) -> bool {
        self.keeps.load(Ordering::Acquire) && lock(&self.kept).slots.contains_key(&key)
    }

    /// A draw's first need of a variant.
    pub fn take(&self, key: u64) -> Take {
        if self.keeps.load(Ordering::Acquire) {
            lock(&self.kept).take(key)
        } else {
            Take::None
        }
    }

    pub fn counts(&self) -> Counts {
        let kept = lock(&self.kept);
        Counts {
            built: self.built.load(Ordering::Relaxed),
            failed: self.failed.load(Ordering::Relaxed),
            absent: self.absent.load(Ordering::Relaxed),
            running: self.is_running(),
            kept: kept.count() as u32,
            keep_cap: kept.most as u32,
        }
    }

    pub fn skip(&self, on: bool) {
        self.skip.store(on, Ordering::Release);
    }

    /// Ends after the pipelines being built, and destroys what no draw took.
    pub(super) fn close(&self, device: &ash::Device) {
        self.stop.store(true, Ordering::Release);
        let thread = lock(&self.thread).take();
        if let Some(t) = thread {
            let _ = t.join();
        }
        for (_, slot) in lock(&self.kept).slots.drain() {
            if let Slot::Ready(p) = slot {
                // SAFETY: this device's, which is live, and no draw has it.
                unsafe { device.destroy_pipeline(p, None) };
            }
        }
        self.destroy_caches(device);
    }

    fn destroy_caches(&self, device: &ash::Device) {
        for c in std::mem::take(&mut *lock(&self.caches)) {
            // SAFETY: this device's or null, and the workers are out.
            unsafe { device.destroy_pipeline_cache(c, None) };
        }
    }
}

/// A worker, until it ends however it ends. The last one out closes the pre-warm.
struct Worker<'a> {
    pipelines: &'a Pipelines,
    of: usize,
}

impl Drop for Worker<'_> {
    fn drop(&mut self) {
        let warm = &self.pipelines.warm;
        if warm.live.fetch_sub(1, Ordering::AcqRel) != 1 {
            return;
        }
        let built = warm.built.load(Ordering::Relaxed);
        let whole = !warm.stopped();
        eprintln!(
            "[RSX vulkan] pipeline pre-warm: {}, {built} of {} variants built in {:.1} s \
             ({} without their programs, {} failed)",
            if whole { "done" } else { "stopped" },
            self.of,
            warm.seconds(),
            warm.absent.load(Ordering::Relaxed),
            warm.failed.load(Ordering::Relaxed)
        );
        if built > 0 {
            if whole {
                self.pipelines.cache.driver.write_state("ok");
            }
            self.pipelines.cache.changed();
        }
        if warm.keeps.load(Ordering::Acquire) {
            warm.done.store(true, Ordering::Release);
        }
        warm.running.store(false, Ordering::Release);
    }
}

/// The programs of `records` in the shader cache's file.
pub(super) fn programs_of(
    records: &[Variant],
    stopped: impl Fn() -> bool,
) -> Option<(Programs, usize, usize)> {
    let ids = records.iter().flat_map(Variant::programs).collect();
    let programs = shader_cache::programs(&ids, MAX_WORDS, stopped)?;
    let found = programs.len();
    Some((programs, found, ids.len()))
}

impl Pipelines {
    /// Reads the list and starts building it, if it should be: `rebuild` when the cache had nothing
    /// to start from. `data` is the cache's file, for the workers' own.
    pub(super) fn prewarm(self: &Arc<Self>, mut rebuild: bool, data: Vec<u8>) {
        let Some((mut records, must)) = setting("RSX_PIPELINE_LIST")
            .and_then(|p| lists::open_variants(p.as_ref(), self.builder.clamps))
        else {
            return;
        };
        if super::prepare::wanted() {
            super::prepare::leave(records); // it builds them
            return;
        }
        rebuild |= must;
        // Phones' drivers compile slower still, so the stutter it saves is larger.
        let keeps = cfg!(any(target_vendor = "apple", target_os = "android")) || compiles_first();
        let how = setting("RSX_PIPELINE_PREWARM").or_else(|| keeps.then(|| "keep".to_owned()));
        if let Some(how) = &how {
            rebuild = !how.starts_with('0');
        }
        if !rebuild {
            return;
        }
        if records.is_empty() {
            eprintln!(
                "[RSX vulkan] pipeline pre-warm: nothing listed yet; expect shader-compile stutter \
                 the first time each area is seen"
            );
            return;
        }
        let regen = lists::scan(&mut records);
        let warm = &self.warm;
        let n = records.len();
        if how.as_deref() == Some("keep") {
            let mut kept = lock(&warm.kept);
            kept.most = setting("RSX_PIPELINE_PREWARM_KEEP_MAX")
                .and_then(|v| v.trim().parse().ok())
                .unwrap_or(4096);
            if n > kept.most {
                eprintln!(
                    "[RSX vulkan] pipeline list: keeping the newest {} of {n} pre-built variants",
                    kept.most
                );
            }
            kept.list(&records);
            drop(kept);
            warm.keeps.store(true, Ordering::Release);
        }
        warm.total.store(n as u32, Ordering::Release);
        warm.running.store(true, Ordering::Release);
        let p = Arc::clone(self);
        let thread = std::thread::Builder::new()
            .name("pipeline prewarm".to_owned())
            .spawn(move || p.prewarm_thread(records, regen, &data));
        match thread {
            Ok(t) => {
                *lock(&warm.thread) = Some(t);
                eprintln!(
                    "[RSX vulkan] pipeline pre-warm: rebuilding the {n} listed variants in the \
                     background"
                );
            }
            Err(_) => {
                lock(&warm.kept).give_up();
                warm.running.store(false, Ordering::Release);
            }
        }
    }

    fn prewarm_thread(self: &Arc<Self>, mut records: Vec<Variant>, mut regen: Regen, data: &[u8]) {
        place(c"pipeline-prewarm", false);
        crate::thread::thread_started(c"pipeline prewarm");
        shader_cache::yield_to_the_game();
        let warm = &self.warm;
        *lock(&warm.began) = Some(Instant::now());
        let keeps = warm.keeps.load(Ordering::Acquire);
        // This build's texts that the cache lacks, and the variants that use them.
        let before = records.len();
        lists::translate(&mut regen, &mut records, || warm.stopped());
        if keeps {
            lock(&warm.kept).list(&records[before..]);
        }
        let n = records.len();
        warm.total.store(n as u32, Ordering::Release);
        let Some((programs, found, wanted)) = programs_of(&records, || warm.stopped()) else {
            eprintln!(
                "[RSX vulkan] pipeline pre-warm: no shader cache file to read the programs from"
            );
            lock(&warm.kept).give_up();
            warm.running.store(false, Ordering::Release);
            return;
        };
        eprintln!(
            "[RSX vulkan] pipeline pre-warm: {found} of the {wanted} programs found in the shader \
             cache ({:.1} s)",
            warm.seconds()
        );
        let threads = if keeps {
            // Playing keeps the other cores; the compile before play adds more.
            let set =
                setting("RSX_PIPELINE_PREWARM_THREADS").map(|v| v.trim().parse().unwrap_or(0));
            let threads = set.unwrap_or(2_usize).clamp(1, 8);
            self.worker_caches(threads, data);
            eprintln!(
                "[RSX vulkan] pipeline pre-warm: {n} variants on {threads} threads, kept for the \
                 draws"
            );
            threads
        } else {
            1
        };
        let work = Arc::new(Work { records, programs });
        warm.live.store(threads as u32, Ordering::Release);
        *lock(&warm.work) = Some(Arc::clone(&work));
        warm.boot.store(threads as u32, Ordering::Release);
        std::thread::scope(|s| {
            for i in 1..threads {
                let started = std::thread::Builder::new()
                    .name(format!("pipeline prewarm {i}"))
                    .spawn_scoped(s, {
                        let work = &work;
                        move || self.worker(work, i)
                    });
                if started.is_err() {
                    warm.live.fetch_sub(1, Ordering::AcqRel);
                }
            }
            self.worker(&work, 0);
        });
        // Those that joined use the device too.
        while warm.is_running() {
            std::thread::sleep(Duration::from_millis(1));
        }
        *lock(&warm.work) = None;
    }

    /// A cache for each of the start's workers, from the file.
    fn worker_caches(&self, threads: usize, data: &[u8]) {
        let from = Instant::now();
        let device = &self.builder.device;
        let mut caches = lock(&self.warm.caches);
        for c in &mut caches[..threads] {
            // SAFETY: the device lives until `close`, which joins this thread.
            *c = unsafe { cache::create(device, data).or_else(|_| cache::create(device, &[])) }
                .unwrap_or_default();
        }
        drop(caches);
        if !data.is_empty() {
            eprintln!(
                "[RSX vulkan] pipeline pre-warm: {threads} worker caches from the saved {} bytes \
                 in {:.0} ms",
                data.len(),
                from.elapsed().as_secs_f64() * 1e3
            );
        }
    }

    /// Builds one listed variant after another.
    fn worker(&self, work: &Work, i: usize) {
        let warm = &self.warm;
        let _in = Worker {
            pipelines: self,
            of: work.records.len(),
        };
        let name = CString::new(format!("pipeline prewarm {i}")).unwrap_or_default();
        crate::thread::thread_started(&name);
        shader_cache::yield_to_the_game();
        let keeps = warm.keeps.load(Ordering::Acquire);
        let cache = if keeps {
            lock(&warm.caches)[i]
        } else {
            self.cache.handle
        };
        if cache == vk::PipelineCache::null() {
            return;
        }
        let joined = i >= warm.boot.load(Ordering::Acquire) as usize;
        let mut bench = Bench::new(&self.builder, &work.programs);
        let mut said = Instant::now();
        while !(warm.stopped() || joined && warm.skip.load(Ordering::Acquire)) {
            // The driver takes compiles in turn, and a queue of these ahead of a draw's held the
            // frame for seconds.
            while self.load.is_busy() && !warm.stopped() {
                std::thread::sleep(Duration::from_millis(2));
            }
            crate::thread::compile_class(crate::prewarm::ffi::held());
            let at = warm.next.fetch_add(1, Ordering::Relaxed) as usize;
            let Some(v) = work.records.get(at) else {
                break;
            };
            let key = v.key();
            let keep = if keeps {
                lock(&warm.kept).begin(key)
            } else {
                None
            };
            if keep == Some(false) {
                continue; // a draw took it
            }
            // SAFETY: the device lives until the pre-warm is closed; the list holds only valid
            // variants.
            let built = unsafe { bench.build(v, cache) };
            match built {
                Err(Unbuilt::Absent) => &warm.absent,
                Err(Unbuilt::Failed) => &warm.failed,
                Ok(_) => &warm.built,
            }
            .fetch_add(1, Ordering::Relaxed);
            if keep.is_some() {
                lock(&warm.kept).finish(key, built.ok());
            } else if let Ok(p) = built {
                // SAFETY: just made, and nobody else has it.
                unsafe { self.builder.device.destroy_pipeline(p, None) };
            }
            let count = warm.built.load(Ordering::Relaxed);
            if built.is_ok() && !keeps && count.is_multiple_of(64) {
                self.cache.changed();
            }
            if i == 0 && said.elapsed() >= Duration::from_secs(5) {
                said = Instant::now();
                eprintln!(
                    "[RSX vulkan] pipeline pre-warm: {count} of {} built ({:.1} s)",
                    work.records.len(),
                    warm.seconds()
                );
            }
        }
    }

    /// The compile before play: workers join the start's own, up to `threads` in all, as places
    /// free up. Called on every poll while it runs. How many variants are listed.
    pub fn join(self: &Arc<Self>, threads: usize) -> u32 {
        let warm = &self.warm;
        let total = warm.total.load(Ordering::Acquire);
        let boot = warm.boot.load(Ordering::Acquire) as usize;
        if !warm.is_running() || boot == 0 || warm.skip.load(Ordering::Acquire) {
            return total;
        }
        let Some(work) = lock(&warm.work).clone() else {
            return total;
        };
        for (i, taken) in warm.joined[..threads.min(WORKERS)]
            .iter()
            .enumerate()
            .skip(boot)
        {
            if !taken.swap(true, Ordering::AcqRel) && !self.join_as(&work, i) {
                taken.store(false, Ordering::Release);
                break;
            }
        }
        total
    }

    fn join_as(self: &Arc<Self>, work: &Arc<Work>, i: usize) -> bool {
        let warm = &self.warm;
        // Only while one is in: the last one out ends the pre-warm, and the device may go.
        let enter = |live: u32| (live > 0).then(|| live + 1);
        if warm
            .live
            .try_update(Ordering::AcqRel, Ordering::Acquire, enter)
            .is_err()
        {
            return false;
        }
        if warm.keeps.load(Ordering::Acquire) {
            let mut caches = lock(&warm.caches);
            if caches[i] == vk::PipelineCache::null() {
                // SAFETY: the device is live while a worker is in.
                caches[i] = unsafe { cache::create(&self.builder.device, &[]) }.unwrap_or_default();
            }
        }
        let (p, work) = (Arc::clone(self), Arc::clone(work));
        let started = std::thread::Builder::new()
            .name(format!("pipeline prewarm {i}"))
            .spawn(move || {
                place(c"pipeline-prewarm", false);
                p.worker(&work, i);
                p.warm.joined[i].store(false, Ordering::Release);
            });
        if started.is_err() {
            drop(Worker {
                pipelines: self,
                of: warm.total.load(Ordering::Relaxed) as usize,
            });
        }
        started.is_ok()
    }

    /// Once the workers are out: their caches go, merged into the main one when that is saved.
    /// Finished pipelines outlive the cache they were made with.
    pub(super) fn release(&self) {
        let release = || {
            let device = &self.builder.device;
            let made: Vec<_> = lock(&self.warm.caches)
                .iter()
                .copied()
                .filter(|&c| c != vk::PipelineCache::null())
                .collect();
            if self.cache.is_kept() && !made.is_empty() {
                // SAFETY: this device's caches; no worker uses them, and no save is under way.
                match unsafe { self.cache.merge(device, &made) } {
                    None => return, // again next frame
                    Some(Ok(())) => self.cache.changed(),
                    Some(Err(_)) => {}
                }
            }
            self.warm.done.store(false, Ordering::Release);
            self.warm.destroy_caches(device);
        };
        if self.warm.done.load(Ordering::Acquire) {
            self.cache.unless_saving(release);
        }
    }
}

//! `APH_PREPARE=1`, the launcher's "Prepare shaders": Vulkan comes up without the game, and every
//! listed variant is built into the pipeline cache on all cores. No window: the launcher reads
//! `shaders.progress` in the cache's folder for its bar, and `shaders.stamp` says what the pipelines
//! were built for.

use super::cache::sibling;
use super::prewarm::programs_of;
use super::{Bench, Pipelines, Unbuilt, setting};
use crate::rsx::shader_cache;
use crate::rsx::vulkan::lists::ffi as lists;
use crate::rsx::vulkan::lists::regen::Prepared;
use crate::rsx::vulkan::lists::variants::Variant;
use crate::rsx::vulkan::threads::every_core;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant, SystemTime};

pub(super) fn wanted() -> bool {
    std::env::var("APH_PREPARE").is_ok_and(|v| v.starts_with('1'))
}

/// The list, read when the cache was opened.
static LIST: Mutex<Vec<Variant>> = Mutex::new(Vec::new());

pub(super) fn leave(records: Vec<Variant>) {
    *LIST.lock().unwrap_or_else(PoisonError::into_inner) = records;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
enum State {
    Reading = 1,
    Building = 2,
    Done = 3,
    Failed = 4,
    /// The recorded programs are generated again.
    Regenerating = 5,
}

/// [`State`], or 0 before it starts.
static STATE: AtomicU32 = AtomicU32::new(0);
/// Regenerated, of how many.
static AGAIN: [AtomicU32; 2] = [const { AtomicU32::new(0) }; 2];
static BUILT: AtomicU32 = AtomicU32::new(0);
static FAILED: AtomicU32 = AtomicU32::new(0);
static ABSENT: AtomicU32 = AtomicU32::new(0);
static TOTAL: AtomicU32 = AtomicU32::new(0);

fn is(state: State) {
    STATE.store(state as u32, Ordering::Relaxed);
}

/// The state, how many are done, of how many, and how many of them failed or lack their programs.
pub fn progress() -> [u32; 5] {
    let get = |n: &AtomicU32| n.load(Ordering::Relaxed);
    let state = get(&STATE);
    if state == State::Regenerating as u32 {
        return [state, get(&AGAIN[0]), get(&AGAIN[1]), 0, 0];
    }
    let (failed, absent) = (get(&FAILED), get(&ABSENT));
    let done = get(&BUILT) + failed + absent;
    [state, done, get(&TOTAL), failed, absent]
}

/// `shaders.progress`: one line, the last one in state 3 or 4.
fn write_progress() {
    if let Some(path) = sibling("shaders.progress") {
        let [state, done, total, failed, absent] = progress();
        let _ = std::fs::write(path, format!("{state} {done} {total} {failed} {absent}\n"));
    }
}

/// What it did, for the stamp.
struct Did {
    programs: Prepared,
    regenerated: f64,
    variants: usize,
    seconds: f64,
    threads: usize,
}

impl Did {
    fn stamp(&self, driver: &super::cache::Driver, tag: &str, time: u64) -> String {
        let (p, get) = (&self.programs, |n: &AtomicU32| n.load(Ordering::Relaxed));
        format!(
            "build={tag}\nprograms={}\nstages_changed={}\nremapped={}\nregen_failed={}\n\
             regen_seconds={:.1}\ndriver={}\ndriver_version={}\nvariants={}\nbuilt={}\nabsent={}\n\
             failed={}\nseconds={:.1}\nthreads={}\ntime={time}\n",
            p.programs,
            p.changed,
            p.renamed,
            p.failed,
            self.regenerated,
            driver.uuid_hex(),
            driver.version,
            self.variants,
            get(&BUILT),
            get(&ABSENT),
            get(&FAILED),
            self.seconds,
            self.threads
        )
    }
}

/// Builds the whole list. Whether nothing failed.
pub fn run(open: Option<&Arc<Pipelines>>) -> bool {
    let ended = AtomicBool::new(false);
    let done = std::thread::scope(|s| {
        // Without it the bar stands still, no more.
        let _ = std::thread::Builder::new()
            .name("shader prepare progress".to_owned())
            .spawn_scoped(s, || {
                while !ended.load(Ordering::Acquire) {
                    write_progress();
                    std::thread::park_timeout(Duration::from_millis(250));
                }
            });
        let done = build_all(open);
        ended.store(true, Ordering::Release);
        done
    });
    is(if done.is_none() {
        State::Failed
    } else {
        State::Done
    });
    write_progress();
    done.unwrap_or(false)
}

/// `None` when there is nothing to build from, else whether nothing failed.
fn build_all(open: Option<&Arc<Pipelines>>) -> Option<bool> {
    let from = Instant::now();
    is(State::Reading);
    let Some(p) = open.filter(|_| setting("RSX_SHADER_CACHE").is_some()) else {
        eprintln!("[RSX vulkan] shader prepare: no pipeline or shader cache to prepare");
        return None;
    };
    shader_cache::open();
    let mut records = std::mem::take(&mut *LIST.lock().unwrap_or_else(PoisonError::into_inner));
    let again = Instant::now();
    let programs = lists::prepare(&mut records, |done, of| {
        AGAIN[0].store(done as u32, Ordering::Relaxed);
        AGAIN[1].store(of as u32, Ordering::Relaxed);
        is(State::Regenerating);
    });
    let regenerated = again.elapsed().as_secs_f64();
    let n = records.len();
    TOTAL.store(n as u32, Ordering::Relaxed);
    is(State::Reading);
    if n == 0 {
        eprintln!("[RSX vulkan] shader prepare: nothing listed yet (play a while first)");
        return Some(true);
    }
    let Some((shaders, found, wanted)) = programs_of(&records, || false) else {
        eprintln!("[RSX vulkan] shader prepare: cannot read the shader cache");
        return None;
    };
    eprintln!(
        "[RSX vulkan] shader prepare: {n} variants, {found} of {wanted} programs in the shader \
         cache ({:.1} s)",
        from.elapsed().as_secs_f64()
    );
    is(State::Building);
    let threads = setting("APH_PREPARE_THREADS")
        .and_then(|v| v.trim().parse().ok())
        .filter(|&t| t > 0)
        .or_else(|| std::thread::available_parallelism().ok().map(Into::into))
        .unwrap_or(1_usize)
        .min(16);
    let next = AtomicUsize::new(0);
    let said = Mutex::new(Instant::now());
    let worker = || {
        every_core();
        crate::thread::thread_started(c"shader prepare");
        let mut bench = Bench::new(&p.builder, &shaders);
        while let Some(v) = records.get(next.fetch_add(1, Ordering::Relaxed)) {
            // SAFETY: the device is live, and the list holds only valid variants.
            let count = match unsafe { bench.build(v, p.cache.handle) } {
                Ok(made) => {
                    // SAFETY: just made; it has warmed the cache.
                    unsafe { p.builder.device.destroy_pipeline(made, None) };
                    &BUILT
                }
                Err(Unbuilt::Absent) => &ABSENT,
                Err(Unbuilt::Failed) => &FAILED,
            };
            let count = count.fetch_add(1, Ordering::Relaxed) + 1;
            if let Ok(mut t) = said.try_lock()
                && t.elapsed() >= Duration::from_secs(5)
            {
                *t = Instant::now();
                eprintln!(
                    "[RSX vulkan] shader prepare: {count} of {n} built ({:.1} s)",
                    from.elapsed().as_secs_f64()
                );
            }
        }
    };
    std::thread::scope(|s| {
        for _ in 1..threads {
            let _ = std::thread::Builder::new()
                .name("shader prepare".to_owned())
                .spawn_scoped(s, worker);
        }
        worker();
    });
    let did = Did {
        programs,
        regenerated,
        variants: n,
        seconds: from.elapsed().as_secs_f64(),
        threads,
    };
    let failed = FAILED.load(Ordering::Relaxed);
    eprintln!(
        "[RSX vulkan] shader prepare: {} of {n} variants built in {:.1} s on {threads} threads \
         ({} without their programs, {failed} failed)",
        BUILT.load(Ordering::Relaxed),
        did.seconds,
        ABSENT.load(Ordering::Relaxed)
    );
    p.cache.changed();
    if p.cache.due(true) {
        p.save(true);
    }
    if let Some(path) = sibling("shaders.stamp") {
        let time = SystemTime::now()
            .duration_since(SystemTime::UNIX_EPOCH)
            .map_or(0, |t| t.as_secs());
        let tag = setting("APH_PREPARE_TAG").unwrap_or_default();
        let _ = std::fs::write(path, did.stamp(&p.cache.driver, &tag, time));
    }
    p.cache.driver.write_state("ok");
    Some(failed == 0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_stamp_is_what_the_launcher_reads() {
        let driver = super::super::cache::Driver {
            uuid: [0xAB; 16],
            version: 7,
            gpu: "GPU".to_owned(),
        };
        let did = Did {
            programs: Prepared {
                programs: 4,
                changed: 3,
                renamed: 2,
                failed: 1,
                skipped: 0,
            },
            regenerated: 1.25,
            variants: 9,
            seconds: 2.0,
            threads: 8,
        };
        assert_eq!(
            did.stamp(&driver, "tag", 5),
            format!(
                "build=tag\nprograms=4\nstages_changed=3\nremapped=2\nregen_failed=1\n\
                 regen_seconds=1.2\ndriver={}\ndriver_version=7\nvariants=9\nbuilt=0\nabsent=0\n\
                 failed=0\nseconds=2.0\nthreads=8\ntime=5\n",
                "ab".repeat(16)
            )
        );
    }
}

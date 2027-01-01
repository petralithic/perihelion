//! `RSX_PIPELINE_CACHE=<file>`: the driver's pipeline cache, loaded at start and written back a few
//! seconds after new pipelines were built, so a later run skips the driver's own compile. A driver
//! refuses data of another driver or device itself, so a stale file is harmless.

use super::setting;
use crate::rsx::pipeline_key;
use crate::rsx::vulkan::threads::place;
use ash::vk;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, PoisonError, RwLock};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// `name` in the pipeline cache's folder; `None` when there is no such folder.
pub(in crate::rsx::vulkan) fn sibling(name: &str) -> Option<PathBuf> {
    beside(Path::new(&setting("RSX_PIPELINE_CACHE")?), name)
}

pub(super) fn beside(cache: &Path, name: &str) -> Option<PathBuf> {
    let folder = cache.parent().filter(|f| !f.as_os_str().is_empty())?;
    Some(folder.join(name))
}

/// Whether the file is loaded and saved.
///
/// On macOS `MoltenVK`'s cache holds MSL, and making one from a file compiles every Metal library
/// in it, one after another: 53 s for 15 MB on an M1 Pro. So there it is only used when shaders
/// compile before play (with Metal's own cache warm a 6.6 MB file took 37 ms, and that compile
/// 1.5 s instead of 8.5 s) or when `RSX_PIPELINE_CACHE_LOAD=1`.
pub(in crate::rsx::vulkan) fn on_disk() -> bool {
    let set = setting("RSX_PIPELINE_CACHE_LOAD");
    if cfg!(target_vendor = "apple") {
        set.map_or_else(compiles_first, |v| v.starts_with('1'))
    } else {
        !set.is_some_and(|v| v.starts_with('0'))
    }
}

/// Whether listed pipelines are built before play.
pub(super) fn compiles_first() -> bool {
    crate::prewarm::Setting::from_env() == crate::prewarm::Setting::AtStartup
}

/// The file. On macOS, unless `RSX_PIPELINE_CACHE_LOAD=1` names the old one, it is
/// `pipelines-metal.bin` beside it: a file from before the cache was loaded there holds Metal
/// libraries of shaders no longer made, and `MoltenVK` compiles every one of them.
fn path() -> Option<PathBuf> {
    let old = PathBuf::from(setting("RSX_PIPELINE_CACHE")?);
    let named = setting("RSX_PIPELINE_CACHE_LOAD").is_some_and(|v| v.starts_with('1'));
    if cfg!(target_vendor = "apple") && !named {
        return beside(&old, "pipelines-metal.bin");
    }
    Some(old)
}

/// The driver, as the launcher's files name it.
pub struct Driver {
    pub uuid: [u8; vk::UUID_SIZE],
    pub version: u32,
    pub gpu: String,
}

impl Driver {
    pub fn new(p: &vk::PhysicalDeviceProperties) -> Self {
        Self {
            uuid: p.pipeline_cache_uuid,
            version: p.driver_version,
            gpu: p
                .device_name_as_c_str()
                .unwrap_or_default()
                .to_string_lossy()
                .into_owned(),
        }
    }

    pub fn uuid_hex(&self) -> String {
        use std::fmt::Write;
        self.uuid.iter().fold(String::new(), |mut s, b| {
            let _ = write!(s, "{b:02x}");
            s
        })
    }

    /// Whether it made the cache `data`: the header's last 16 of 32 bytes. After a driver update it
    /// ignores the whole file without a word, and every pipeline compiles again when first drawn.
    fn made(&self, data: &[u8]) -> bool {
        data.get(16..32).is_none_or(|uuid| uuid == self.uuid)
    }

    /// `shaders.state` for the launcher: what this start found in the cache. `ok`, `empty`, or
    /// `refused` (another driver built it, so the shaders want preparing again).
    pub fn write_state(&self, found: &str) {
        let Some(path) = sibling("shaders.state") else {
            return;
        };
        let text = format!(
            "cache={found}\ndriver={}\ndriver_version={}\ngpu={}\n",
            self.uuid_hex(),
            self.version,
            self.gpu
        );
        let _ = std::fs::write(path, text);
    }
}

/// What the file held: nothing when it isn't one to start from.
fn load(path: &Path, key: u64) -> Vec<u8> {
    let Ok(len) = std::fs::metadata(path).map(|m| m.len()) else {
        return Vec::new();
    };
    // The driver keeps all of it in memory for the whole run and nothing prunes it (a developer's
    // reached 85 MB). High enough that no playthrough's pipelines trip it.
    let cap = setting("RSX_PIPELINE_CACHE_MB")
        .and_then(|v| v.trim().parse().ok())
        .filter(|&n| n > 0)
        .unwrap_or(192_u64);
    if len > cap << 20 {
        eprintln!(
            "[RSX vulkan] pipeline cache: {} is {} MB, over the {cap} MB cap: starting fresh",
            path.display(),
            len >> 20
        );
        return Vec::new();
    }
    let data = std::fs::read(path).unwrap_or_default();
    // Its MSL may bind textures where this build's layout has none, and Metal refuses those
    // pipelines.
    if !data.is_empty() && !pipeline_key::matches(path, key) {
        eprintln!(
            "[RSX vulkan] pipeline cache: {} was saved by another build or descriptor layout: \
             starting fresh",
            path.display()
        );
        return Vec::new();
    }
    data
}

/// The cache every draw's pipeline goes into, and its file.
pub struct Cache {
    pub handle: vk::PipelineCache,
    pub driver: Driver,
    /// `None` when it isn't kept.
    file: Option<PathBuf>,
    key: u64,
    /// Pipelines were built since the last save.
    changed: AtomicBool,
    /// One save at a time, and nothing is merged into the cache during one.
    saving: AtomicBool,
    /// Read by the threads that build into it whenever they like: nothing is merged into it then.
    pub(super) building: RwLock<()>,
    /// The save under way or the last one, and when it began.
    last: Mutex<(Option<JoinHandle<()>>, Option<Instant>)>,
}

/// A new cache, from `data` if the driver takes it.
///
/// # Safety
/// `device` is live.
pub(super) unsafe fn create(
    device: &ash::Device,
    data: &[u8],
) -> Result<vk::PipelineCache, vk::Result> {
    let info = vk::PipelineCacheCreateInfo::default().initial_data(data);
    // SAFETY: the caller's contract.
    unsafe { device.create_pipeline_cache(&info, None) }
}

impl Cache {
    /// Loads the file, calling `responsive` while the driver works through it. Also what the file
    /// held, and whether the listed pipelines must be built again. The handle is null when the
    /// driver makes none, and pipelines are then built without.
    ///
    /// # Safety
    /// `device` is live and `driver` its own.
    pub(super) unsafe fn open(
        device: &ash::Device,
        driver: Driver,
        key: u64,
        responsive: impl Fn(),
    ) -> (Self, Vec<u8>, bool) {
        let path = path();
        let file = path.as_ref().filter(|_| on_disk());
        if let (Some(path), None) = (&path, file) {
            eprintln!(
                "[RSX vulkan] pipeline cache: {} not loaded (RSX_PIPELINE_CACHE_LOAD=1 loads it; \
                 MoltenVK compiles all of it up front)",
                path.display()
            );
        }
        let mut data = file.map(|p| load(p, key)).unwrap_or_default();
        responsive();
        let from = Instant::now();
        // On a thread of its own while this one keeps taking window events: with Metal's compiler
        // cache cold it took 135 s.
        let made = crate::pump::run_pumping(
            // SAFETY: the caller's contract.
            || unsafe { create(device, &data) },
            &responsive,
            Duration::from_millis(16),
        );
        let mut rebuild = data.is_empty();
        let handle = match made {
            Ok(h) => h,
            Err(_) => {
                rebuild = true;
                // SAFETY: the caller's contract.
                unsafe { create(device, &[]) }.unwrap_or_default()
            }
        };
        if let Some(p) = file {
            eprintln!(
                "[RSX vulkan] pipeline cache: {}, {} bytes loaded in {:.0} ms",
                p.display(),
                data.len(),
                from.elapsed().as_secs_f64() * 1e3
            );
        }
        if !driver.made(&data) {
            eprintln!(
                "[RSX vulkan] pipeline cache: built by another driver version (graphics driver \
                 updated?) -- not usable, rebuilding"
            );
            rebuild = true;
        }
        driver.write_state(match (data.is_empty(), rebuild) {
            (true, _) => "empty",
            (_, true) => "refused",
            _ => "ok",
        });
        data.shrink_to_fit();
        let cache = Self {
            handle,
            driver,
            file: file
                .filter(|_| handle != vk::PipelineCache::null())
                .cloned(),
            key,
            changed: AtomicBool::new(false),
            saving: AtomicBool::new(false),
            building: RwLock::new(()),
            last: Mutex::default(),
        };
        (cache, data, rebuild)
    }

    pub fn changed(&self) {
        self.changed.store(true, Ordering::Release);
    }

    pub const fn is_kept(&self) -> bool {
        self.file.is_some()
    }

    pub fn is_saving(&self) -> bool {
        self.saving.load(Ordering::Acquire)
    }

    /// Runs `f` unless a save is under way.
    pub(super) fn unless_saving(&self, f: impl FnOnce()) {
        if !self.saving.swap(true, Ordering::AcqRel) {
            f();
            self.saving.store(false, Ordering::Release);
        }
    }

    /// Whether to save now: something changed, and the last save began 5 s ago (a burst of builds
    /// is saved once) or `now`. When it is, [`super::Pipelines::save`] must follow; until then the
    /// cache may be merged into.
    pub fn due(&self, now: bool) -> bool {
        let last = self.last.lock().unwrap_or_else(PoisonError::into_inner).1;
        self.is_kept()
            && self.changed.load(Ordering::Acquire)
            && (now || last.is_none_or(|t| t.elapsed() >= Duration::from_secs(5)))
            && !self.saving.swap(true, Ordering::AcqRel)
    }

    /// Merges `others` into it, unless a thread is building into it now. Whether it did.
    ///
    /// # Safety
    /// `device` is the live one all of them are of, no save is under way, and nobody else uses
    /// `others`.
    pub(super) unsafe fn merge(
        &self,
        device: &ash::Device,
        others: &[vk::PipelineCache],
    ) -> Option<Result<(), vk::Result>> {
        let _alone = self.building.try_write().ok()?;
        // SAFETY: the caller's contract, and nothing is built into it meanwhile.
        Some(unsafe { device.merge_pipeline_caches(self.handle, others) })
    }

    /// Reads the cache back and writes its file.
    ///
    /// # Safety
    /// `device` is the live one the cache is of.
    unsafe fn write(&self, device: &ash::Device) {
        let saved = self.file.as_ref().is_some_and(|path| {
            // Reading its data needs nothing held against pipelines being created into it.
            // SAFETY: the caller's contract.
            let read = unsafe { device.get_pipeline_cache_data(self.handle) };
            if let Err(why) = &read {
                eprintln!("[RSX vulkan] pipeline cache: reading the driver's data failed ({why})");
            }
            read.is_ok_and(|data| {
                !data.is_empty() && super::super::lists::replace(path, &data).is_ok() && {
                    let _ = pipeline_key::mark(path, self.key);
                    true
                }
            })
        });
        if !saved {
            self.changed();
        }
        self.saving.store(false, Ordering::Release);
    }

    /// Joins the last save.
    fn wait(&self) {
        let last = self
            .last
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .0
            .take();
        if let Some(t) = last {
            let _ = t.join();
        }
    }

    /// Destroys it, after the save under way.
    pub(super) fn close(&self, device: &ash::Device) {
        self.wait();
        // SAFETY: the device is live, and nothing builds any more.
        unsafe { device.destroy_pipeline_cache(self.handle, None) };
    }
}

impl super::Pipelines {
    /// Once a frame, on the thread that draws: saves the cache when it is time to, with what
    /// `others` hold. Whether they are in it now.
    ///
    /// # Safety
    /// `others` are the device's, and nothing else merges them.
    pub(in crate::rsx::vulkan) unsafe fn frame(
        self: &Arc<Self>,
        others: &[vk::PipelineCache],
    ) -> bool {
        self.release();
        if !self.cache.due(false) {
            return false;
        }
        let wanted = !others.is_empty() && !self.warm.is_running();
        // SAFETY: the caller's contract; `due` keeps other saves out.
        let merged = wanted.then(|| unsafe { self.cache.merge(&self.builder.device, others) });
        self.save(false);
        if merged == Some(None) {
            self.cache.changed(); // again next time
        }
        merged == Some(Some(Ok(())))
    }

    /// Saves the cache, once [`Cache::due`] said to: on a thread of its own, since for 18 MB it
    /// took 160 ms, a hitch every 5 s while new pipelines kept appearing; or `here`.
    pub(super) fn save(self: &Arc<Self>, here: bool) {
        self.cache.wait();
        // What is built from here on is for the next one.
        self.cache.changed.store(false, Ordering::Release);
        let p = Arc::clone(self);
        let work = move || {
            place(c"pcache-save", true);
            crate::thread::thread_started(c"pipeline cache save");
            // SAFETY: the device lives until `close`, which waits for this.
            unsafe { p.cache.write(&p.builder.device) };
        };
        let thread = if here {
            None
        } else {
            std::thread::Builder::new()
                .name("pipeline cache save".to_owned())
                .spawn(work)
                .ok()
        };
        if thread.is_none() {
            // SAFETY: as above, on this thread.
            unsafe { self.cache.write(&self.builder.device) };
        }
        *self
            .cache
            .last
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = (thread, Some(Instant::now()));
    }
}

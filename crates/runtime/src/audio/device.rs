//! The audio output on SDL3: an audio stream on the default playback device that `cellAudio`
//! queues finished blocks into (`ps3recomp/libs/audio/cellAudio.c`, the SDL backend's
//! `audio_backend_*`).
//!
//! Opens the playback device at its native sample rate on a bounded-timeout helper thread,
//! resamples from the guest mixer rate (48 kHz) when the device runs at another rate (such as
//! 44.1 kHz Bluetooth headphones), and falls back to an analytical host-clock null output if the
//! device is slow to open, fails, or stops draining so the guest audio clock never stalls.
//!
//! SDL3 comes from [`crate::sdl3`]: the one sdl2-compat already loaded. Windows builds without
//! SDL use WASAPI and never come here.

use std::ffi::{CStr, c_char, c_int, c_void};
use std::sync::atomic::{AtomicPtr, AtomicU32, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock, PoisonError};
use std::time::{Duration, Instant};

use super::resample::{self, Resampler};

/// `SDL_AudioSpec`.
#[repr(C)]
struct Spec {
    format: u32,
    channels: c_int,
    freq: c_int,
}

/// `SDL_AUDIO_F32` (native-endian 32-bit float; every target here is little-endian).
const F32: u32 = 0x8120;
const INIT_AUDIO: u32 = 0x10;
const DEFAULT_PLAYBACK: u32 = 0xFFFF_FFFF;
/// Bytes per stereo `f32` frame.
const FRAME_BYTES: u32 = 8;
/// Maximum time `open` waits for SDL/`CoreAudio` before starting on the host-clock null fallback.
const OPEN_TIMEOUT: Duration = Duration::from_millis(500);
/// Time a live device may hold queued audio without draining any frames before falling back to
/// the host-clock null output.
const STALL_TIMEOUT: Duration = Duration::from_millis(1000);

/// Android collects sound 20 ms at a time unless a stream gets its fast path, and SDL has only
/// two of its buffers ready then. Two of `cellAudio`'s 256 frames are 11 ms, so about an eighth of
/// every 20 ms was silence, heard as jitter; two of these are 27 ms.
const ANDROID_FRAMES: u32 = 640;
/// As deep as the device's buffers go for an output that still comes up short.
const DEEPEST_FRAMES: u32 = 2048;
/// How long after a stall a phone's output is tried again.
const RETRY_AFTER: Duration = Duration::from_secs(2);
const PHONE: bool = cfg!(any(target_os = "android", target_os = "ios"));

crate::sdl3::sdl3_fns!(
    /// The SDL3 calls the output makes.
    Sdl {
        was_init: unsafe extern "C" fn(u32) -> u32 = "SDL_WasInit",
        init_sub_system: unsafe extern "C" fn(u32) -> bool = "SDL_InitSubSystem",
        set_hint: unsafe extern "C" fn(*const c_char, *const c_char) -> bool = "SDL_SetHint",
        open: unsafe extern "C" fn(u32, *const Spec, *const c_void, *mut c_void) -> *mut c_void = "SDL_OpenAudioDeviceStream",
        set_stream_format: unsafe extern "C" fn(*mut c_void, *const Spec, *const Spec) -> bool = "SDL_SetAudioStreamFormat",
        resume: unsafe extern "C" fn(*mut c_void) -> bool = "SDL_ResumeAudioStreamDevice",
        pause: unsafe extern "C" fn(*mut c_void) -> bool = "SDL_PauseAudioStreamDevice",
        set_gain: unsafe extern "C" fn(*mut c_void, f32) -> bool = "SDL_SetAudioStreamGain",
        put: unsafe extern "C" fn(*mut c_void, *const c_void, c_int) -> bool = "SDL_PutAudioStreamData",
        queued: unsafe extern "C" fn(*mut c_void) -> c_int = "SDL_GetAudioStreamQueued",
        destroy: unsafe extern "C" fn(*mut c_void) = "SDL_DestroyAudioStream",
        device: unsafe extern "C" fn(*mut c_void) -> u32 = "SDL_GetAudioStreamDevice",
        device_format: unsafe extern "C" fn(u32, *mut Spec, *mut c_int) -> bool = "SDL_GetAudioDeviceFormat",
        devices: unsafe extern "C" fn(*mut c_int) -> *mut u32 = "SDL_GetAudioPlaybackDevices",
        device_name: unsafe extern "C" fn(u32) -> *const c_char = "SDL_GetAudioDeviceName",
        free: unsafe extern "C" fn(*mut c_void) = "SDL_free",
        add_event_watch: unsafe extern "C" fn(EventWatch, *mut c_void) -> bool = "SDL_AddEventWatch",
    }
);

/// `SDL_EventFilter`: called with each event as SDL queues it.
type EventWatch = unsafe extern "C" fn(*mut c_void, *mut c_void) -> bool;

/// `SDL_EVENT_WILL_ENTER_BACKGROUND`, `SDL_EVENT_DID_ENTER_FOREGROUND`, `SDL_EVENT_AUDIO_DEVICE_ADDED`.
const EV_WILL_ENTER_BACKGROUND: u32 = 0x103;
const EV_DID_ENTER_FOREGROUND: u32 = 0x106;
const EV_AUDIO_DEVICE_ADDED: u32 = 0x1100;

fn sdl() -> Option<&'static Sdl> {
    static SDL: OnceLock<Option<Sdl>> = OnceLock::new();
    SDL.get_or_init(Sdl::load).as_ref()
}

/// Raw `SDL_AudioStream*` handle moved between the open, mixer, and cleanup threads. `Copy` so
/// `destroy_async` can still destroy it itself when the close thread fails to spawn.
#[derive(Clone, Copy)]
struct SendPtr(*mut c_void);

// SAFETY: SDL3 audio stream handles are synchronized through `STATE` and destroyed once.
unsafe impl Send for SendPtr {}

/// A muted output that drains at the host clock: used for `APH_AUDIO_NULL=1`, while a slow audio
/// device open is still pending, or after an open failure / runtime drain stall.
struct NullOutput {
    rate: f64,
    last: Instant,
    queued: f64,
}

impl NullOutput {
    fn new(rate: u32, queued: f64) -> Self {
        Self {
            rate: f64::from(rate.max(1)),
            last: Instant::now(),
            queued: queued.max(0.0),
        }
    }

    fn drain_to(&mut self, now: Instant) {
        let secs = now.saturating_duration_since(self.last).as_secs_f64();
        self.queued = drained(self.queued, secs, self.rate);
        self.last = now;
    }

    fn push(&mut self, frames: usize, now: Instant) {
        self.drain_to(now);
        #[allow(clippy::cast_precision_loss)]
        let added = frames as f64;
        self.queued += added;
    }

    fn queued_frames(&mut self, now: Instant) -> u32 {
        self.drain_to(now);
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        {
            self.queued.clamp(0.0, f64::from(u32::MAX)) as u32
        }
    }
}

/// Detects an audio stream that accepted data but stopped draining it (for example a Bluetooth
/// output whose callback stalls after an audio route change).
#[derive(Clone, Debug)]
struct StallWatch {
    written_frames: u64,
    drained_frames: u64,
    stalled_since: Option<Instant>,
    timeout: Duration,
}

impl StallWatch {
    const fn new(timeout: Duration) -> Self {
        Self {
            written_frames: 0,
            drained_frames: 0,
            stalled_since: None,
            timeout,
        }
    }

    const fn note_write(&mut self, device_frames: u64) {
        self.written_frames = self.written_frames.saturating_add(device_frames);
    }

    /// Updates stall tracking with the stream's currently queued device frames.
    /// Returns `true` once queued audio has gone unconsumed for at least `self.timeout`.
    fn observe_queued(&mut self, queued_device_frames: u64, now: Instant) -> bool {
        if queued_device_frames == 0 {
            self.drained_frames = self.drained_frames.max(self.written_frames);
            self.stalled_since = None;
            return false;
        }
        let drained_now = self.written_frames.saturating_sub(queued_device_frames);
        if drained_now > self.drained_frames {
            self.drained_frames = drained_now;
            self.stalled_since = None;
            return false;
        }
        let since = *self.stalled_since.get_or_insert(now);
        now.saturating_duration_since(since) >= self.timeout
    }
}

/// Detects an output that plays holes: sound is waiting, yet the device takes clearly less of it
/// than its rate, because its buffers are shorter than what the system collects at once.
#[derive(Clone, Copy, Debug, Default)]
struct ShortWatch(Option<(Instant, u64)>);

impl ShortWatch {
    const WINDOW: Duration = Duration::from_secs(2);

    /// `drained` frames ever and `queued` ones now, at `rate`: `true` when the last window came up
    /// short.
    fn observe(&mut self, drained: u64, queued: u64, rate: u32, now: Instant) -> bool {
        // Nothing much to play: the game is short, not the device.
        if queued < u64::from(rate) / 100 {
            self.0 = None;
            return false;
        }
        let (from, before) = *self.0.get_or_insert((now, drained));
        let secs = now.saturating_duration_since(from);
        if secs < Self::WINDOW {
            return false;
        }
        self.0 = Some((now, drained));
        #[allow(clippy::cast_precision_loss, reason = "a few seconds of frames")]
        let part = drained.saturating_sub(before) as f64 / (secs.as_secs_f64() * f64::from(rate));
        part < 0.95
    }
}

struct LiveOutput {
    stream: SendPtr,
    name: String,
    resampler: Resampler,
    scratch: Vec<f32>,
    stall: StallWatch,
    short: ShortWatch,
}

struct OpenedStream {
    stream: SendPtr,
    name: String,
    in_rate: u32,
    out_rate: u32,
    channels: c_int,
    buffer_frames: c_int,
}

enum Backend {
    Closed,
    Null(NullOutput),
    Live(LiveOutput),
}

struct OutputState {
    generation: u64,
    backend: Backend,
    accept_late_open: bool,
    open_timed_out: bool,
    sdl_audio_unhealthy: bool,
    /// The last `open`'s rate and buffer frames, for reopening after the app returns.
    rate: u32,
    frames: u32,
    /// The app is in the background (Android): the device is paused, the output stays null.
    background: bool,
    /// When to try an output that stalled again.
    retry_at: Option<Instant>,
}

impl OutputState {
    const fn new() -> Self {
        Self {
            generation: 0,
            backend: Backend::Closed,
            accept_late_open: false,
            open_timed_out: false,
            sdl_audio_unhealthy: false,
            rate: 0,
            frames: 0,
            background: false,
            retry_at: None,
        }
    }

    fn take_live_stream(&mut self) -> Option<SendPtr> {
        match std::mem::replace(&mut self.backend, Backend::Closed) {
            Backend::Live(live) => Some(live.stream),
            Backend::Closed | Backend::Null(_) => None,
        }
    }
}

static STATE: Mutex<OutputState> = Mutex::new(OutputState::new());

/// The DualSense's own audio device (speaker and actuator channels), and its channel count.
static DS: AtomicPtr<c_void> = AtomicPtr::new(std::ptr::null_mut());
static DS_CHANNELS: AtomicU32 = AtomicU32::new(2);

fn error(_: &Sdl) -> String {
    crate::sdl3::error()
}

fn null_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("APH_AUDIO_NULL").is_ok_and(|v| v == "1"))
}

/// What is left queued after `secs` of playing at `rate` frames a second.
fn drained(queued: f64, secs: f64, rate: f64) -> f64 {
    secs.mul_add(-rate, queued).max(0.0)
}

/// Chooses the target device sample rate: the device's native rate when SDL reports a valid one,
/// otherwise the guest mixer's rate.
#[must_use]
fn choose_device_rate(input_rate: u32, has_native: bool, native_freq: c_int) -> u32 {
    if has_native && (8_000..=384_000).contains(&native_freq) {
        u32::try_from(native_freq).unwrap_or(input_rate)
    } else {
        input_rate
    }
}

/// Formats the startup / attach log line naming the chosen playback device and rate.
#[must_use]
fn format_device_log(
    name: &str,
    in_rate: u32,
    out_rate: u32,
    channels: c_int,
    buffer_frames: c_int,
    suffix: &str,
) -> String {
    if out_rate == in_rate {
        format!(
            "[cellAudio] output: \"{name}\", {out_rate} Hz, {channels} channels, \
             {buffer_frames}-sample buffer ({suffix})"
        )
    } else {
        format!(
            "[cellAudio] output: \"{name}\", {out_rate} Hz (resampling from {in_rate} Hz), \
             {channels} channels, {buffer_frames}-sample buffer ({suffix})"
        )
    }
}

/// Queries the human-readable device name for `dev_id`, falling back to the default playback
/// device name and finally `"default"`.
///
/// # Safety
///
/// `s` points to a loaded SDL3 table and audio is initialized.
unsafe fn device_name_for(s: &Sdl, dev_id: u32) -> String {
    for id in [dev_id, DEFAULT_PLAYBACK] {
        // SAFETY: SDL_GetAudioDeviceName returns a borrowed NUL-terminated string or null.
        let p = unsafe { (s.device_name)(id) };
        if !p.is_null() {
            // SAFETY: non-null pointer from SDL_GetAudioDeviceName.
            let name = unsafe { CStr::from_ptr(p) }.to_string_lossy();
            if !name.is_empty() {
                return name.into_owned();
            }
        }
    }
    String::from("default")
}

/// Opens an SDL3 audio stream on the default playback device at its native sample rate.
/// Called on a helper thread so a slow Bluetooth or `CoreAudio` device never blocks
/// `cellAudioInit`.
fn open_sdl_stream(s: &'static Sdl, rate: u32, frames: u32) -> Result<OpenedStream, String> {
    // SAFETY: plain SDL3 calls with valid arguments.
    unsafe {
        if (s.was_init)(INIT_AUDIO) == 0 && !(s.init_sub_system)(INIT_AUDIO) {
            return Err(format!("SDL audio init failed: {}", error(s)));
        }

        let mut native = Spec {
            format: 0,
            channels: 0,
            freq: 0,
        };
        let mut native_frames = 0;
        // SDL doesn't know Android's rate before it opens the device, and says 44,100 for every one:
        // asking for that kept the sound off the system's fast path.
        let has_native = !cfg!(target_os = "android")
            && (s.device_format)(DEFAULT_PLAYBACK, &raw mut native, &raw mut native_frames);
        let target_rate = choose_device_rate(rate, has_native, native.freq);

        let hint = std::ffi::CString::new(frames.to_string()).unwrap_or_default();
        (s.set_hint)(c"SDL_AUDIO_DEVICE_SAMPLE_FRAMES".as_ptr(), hint.as_ptr());

        let spec = Spec {
            format: F32,
            channels: 2,
            freq: c_int::try_from(target_rate).unwrap_or(48_000),
        };
        let st = (s.open)(
            DEFAULT_PLAYBACK,
            &raw const spec,
            std::ptr::null(),
            std::ptr::null_mut(),
        );
        if st.is_null() {
            return Err(format!("SDL_OpenAudioDeviceStream failed: {}", error(s)));
        }

        let dev_id = (s.device)(st);
        let mut have = Spec {
            format: 0,
            channels: 0,
            freq: 0,
        };
        let mut got = 0;
        let has_have = (s.device_format)(dev_id, &raw mut have, &raw mut got);
        let mut out_rate = target_rate;
        if has_have {
            let actual_rate = choose_device_rate(target_rate, true, have.freq);
            if actual_rate != out_rate {
                let native_src = Spec {
                    format: F32,
                    channels: 2,
                    freq: c_int::try_from(actual_rate).unwrap_or(spec.freq),
                };
                if (s.set_stream_format)(st, &raw const native_src, std::ptr::null()) {
                    out_rate = actual_rate;
                }
            }
        }

        let name = device_name_for(s, dev_id);
        if !(s.resume)(st) {
            let err = error(s);
            (s.destroy)(st);
            return Err(format!("SDL_ResumeAudioStreamDevice failed: {err}"));
        }

        let channels = if has_have && have.channels > 0 {
            have.channels
        } else {
            2
        };
        Ok(OpenedStream {
            stream: SendPtr(st),
            name,
            in_rate: rate,
            out_rate,
            channels,
            buffer_frames: got,
        })
    }
}

/// Destroys a stalled or errored SDL stream off the mixer thread so a wedged audio backend cannot
/// stall `write()` or `queued()`.
fn destroy_async(s: &'static Sdl, stream: SendPtr) {
    let spawned = std::thread::Builder::new()
        .name(String::from("audio close"))
        .spawn(move || {
            // Move the whole `SendPtr` in; capturing only the field would capture a raw pointer.
            let stream = stream;
            // SAFETY: stream handle owned exclusively by this cleanup thread.
            unsafe { (s.destroy)(stream.0) };
        });
    if spawned.is_err() {
        // SAFETY: fallback when thread creation fails.
        unsafe { (s.destroy)(stream.0) };
    }
}

fn install_open_result(
    s: &'static Sdl,
    my_gen: u64,
    rate: u32,
    result: Result<OpenedStream, String>,
) {
    let mut stray: Option<SendPtr> = None;
    let mut log_line: Option<String> = None;

    {
        let mut state = STATE.lock().unwrap_or_else(PoisonError::into_inner);
        if state.generation == my_gen && state.accept_late_open {
            state.accept_late_open = false;
            let late = state.open_timed_out;
            match result {
                Ok(opened) => {
                    let suffix = if late {
                        "SDL3, attached after slow open"
                    } else {
                        "SDL3"
                    };
                    log_line = Some(format_device_log(
                        &opened.name,
                        opened.in_rate,
                        opened.out_rate,
                        opened.channels,
                        opened.buffer_frames,
                        suffix,
                    ));
                    state.sdl_audio_unhealthy = false;
                    state.backend = Backend::Live(LiveOutput {
                        stream: opened.stream,
                        name: opened.name,
                        resampler: Resampler::new(opened.in_rate, opened.out_rate),
                        scratch: Vec::new(),
                        stall: StallWatch::new(STALL_TIMEOUT),
                        short: ShortWatch::default(),
                    });
                }
                Err(err) => {
                    state.sdl_audio_unhealthy = true;
                    log_line = Some(format!(
                        "[cellAudio] output: \"null\", {rate} Hz, 2 channels (fallback: {err})"
                    ));
                }
            }
        } else if let Ok(opened) = result {
            stray = Some(opened.stream);
        }
    }

    if let Some(line) = log_line {
        eprintln!("{line}");
    }
    if let Some(st) = stray {
        // SAFETY: open was superseded or closed before this stream attached.
        unsafe { (s.destroy)(st.0) };
    }
}

/// Opens the default playback device for guest audio at `rate` Hz, stereo `f32`, asking for
/// `frames`-frame device buffers. Resamples when the device's native rate differs, and falls back
/// to an analytical host-clock null device if opening fails or takes longer than [`OPEN_TIMEOUT`].
///
/// # Errors
///
/// Always succeeds by falling back to the host-clock null output when SDL3 or the audio device is
/// unavailable; the `Result` signature is preserved for existing callers.
pub fn open(rate: u32, frames: u32) -> Result<(), String> {
    let rate = rate.max(1);
    let frames = if cfg!(target_os = "android") {
        frames.max(ANDROID_FRAMES)
    } else {
        frames
    };
    let prev = {
        let mut state = STATE.lock().unwrap_or_else(PoisonError::into_inner);
        state.generation = state.generation.wrapping_add(1);
        state.accept_late_open = false;
        state.open_timed_out = false;
        state.sdl_audio_unhealthy = false;
        state.take_live_stream()
    };
    if let (Some(st), Some(s)) = (prev, sdl()) {
        // SAFETY: previous stream replaced by a new `open`.
        unsafe { (s.destroy)(st.0) };
    }

    if null_on() {
        let mut state = STATE.lock().unwrap_or_else(PoisonError::into_inner);
        state.backend = Backend::Null(NullOutput::new(rate, 0.0));
        drop(state);
        eprintln!(
            "[cellAudio] output: \"null\", {rate} Hz, 2 channels, muted at the host clock (APH_AUDIO_NULL=1)"
        );
        return Ok(());
    }

    let Some(s) = sdl() else {
        let mut state = STATE.lock().unwrap_or_else(PoisonError::into_inner);
        state.sdl_audio_unhealthy = true;
        state.backend = Backend::Null(NullOutput::new(rate, 0.0));
        drop(state);
        eprintln!(
            "[cellAudio] output: \"null\", {rate} Hz, 2 channels (fallback: SDL3 not found in the process)"
        );
        return Ok(());
    };

    // Android and iOS pause or stop the audio device in the background.
    if PHONE {
        watch_lifecycle(s);
    }

    let my_gen = {
        let mut state = STATE.lock().unwrap_or_else(PoisonError::into_inner);
        state.rate = rate;
        state.frames = frames;
        state.backend = Backend::Null(NullOutput::new(rate, 0.0));
        state.accept_late_open = true;
        state.open_timed_out = false;
        state.generation
    };

    let done = Arc::new((Mutex::new(false), Condvar::new()));
    let worker_done = Arc::clone(&done);
    let spawn = std::thread::Builder::new()
        .name(String::from("audio open"))
        .spawn(move || {
            let res = open_sdl_stream(s, rate, frames);
            install_open_result(s, my_gen, rate, res);
            let (lock, cvar) = &*worker_done;
            let mut finished = lock.lock().unwrap_or_else(PoisonError::into_inner);
            *finished = true;
            cvar.notify_all();
        });

    if let Err(err) = spawn {
        let mut state = STATE.lock().unwrap_or_else(PoisonError::into_inner);
        if state.generation == my_gen {
            state.accept_late_open = false;
            state.sdl_audio_unhealthy = true;
        }
        drop(state);
        eprintln!(
            "[cellAudio] output: \"null\", {rate} Hz, 2 channels (fallback: failed to spawn audio open thread: {err})"
        );
        return Ok(());
    }

    let (lock, cvar) = &*done;
    let guard = lock.lock().unwrap_or_else(PoisonError::into_inner);
    let _ = cvar.wait_timeout_while(guard, OPEN_TIMEOUT, |finished| !*finished);

    let timed_out = {
        let mut state = STATE.lock().unwrap_or_else(PoisonError::into_inner);
        if state.generation == my_gen && state.accept_late_open {
            state.open_timed_out = true;
            state.sdl_audio_unhealthy = true;
            true
        } else {
            false
        }
    };
    if timed_out {
        eprintln!(
            "[cellAudio] output: \"null\", {rate} Hz, 2 channels \
             (device open still pending after {} ms; advancing clock on host timer)",
            OPEN_TIMEOUT.as_millis()
        );
    }

    Ok(())
}

/// Registers (once) an SDL event watch that follows the Android and iOS app lifecycle. Both
/// pause the audio device while the app is in the background, which used to stall the stream into
/// the null fallback for good (Android). Going to the background parks the output on the null clock, seeded with
/// what was still queued so the guest clock does not jump; returning to the foreground, or a new
/// playback device appearing, reopens the device stream.
fn watch_lifecycle(s: &'static Sdl) {
    static ONCE: OnceLock<()> = OnceLock::new();
    ONCE.get_or_init(|| {
        // SAFETY: a static callback with the `SDL_EventFilter` signature and no userdata.
        if !unsafe { (s.add_event_watch)(on_event, std::ptr::null_mut()) } {
            eprintln!("[cellAudio] lifecycle watch failed: {}", error(s));
        }
    });
}

unsafe extern "C" fn on_event(_: *mut c_void, event: *mut c_void) -> bool {
    if event.is_null() {
        return true;
    }
    // SAFETY: every `SDL_Event` starts with its `Uint32` type.
    let kind = unsafe { event.cast::<u32>().read() };
    match kind {
        EV_WILL_ENTER_BACKGROUND => park(),
        EV_DID_ENTER_FOREGROUND => {
            STATE
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .background = false;
            reopen(None);
        }
        EV_AUDIO_DEVICE_ADDED => reopen(None),
        _ => {}
    }
    true
}

/// Moves a live output onto the null clock while the app is in the background.
fn park() {
    let Some(s) = sdl() else { return };
    let parked = {
        let mut state = STATE.lock().unwrap_or_else(PoisonError::into_inner);
        state.background = true;
        // An open still in flight must not attach while the device is paused.
        state.accept_late_open = false;
        let seed = match &state.backend {
            Backend::Live(live) => {
                // SAFETY: the open stream.
                let raw = unsafe { (s.queued)(live.stream.0) };
                let dev_frames = u32::try_from(raw.max(0)).unwrap_or(0) / FRAME_BYTES;
                let in_rate = live.resampler.in_rate();
                let q = resample::to_input_frames(dev_frames, in_rate, live.resampler.out_rate());
                Some((in_rate, q.min(in_rate)))
            }
            Backend::Closed | Backend::Null(_) => None,
        };
        seed.and_then(|(in_rate, q)| {
            match std::mem::replace(
                &mut state.backend,
                Backend::Null(NullOutput::new(in_rate, f64::from(q))),
            ) {
                Backend::Live(live) => Some((live.stream, live.name)),
                Backend::Closed | Backend::Null(_) => None,
            }
        })
    };
    if let Some((st, name)) = parked {
        eprintln!("[cellAudio] output: \"{name}\" parked on the null clock (app in background)");
        destroy_async(s, st);
    }
}

/// Reopens the device stream when the output sits on the null clock in the foreground. The null
/// output keeps the guest clock running until the new stream attaches. `old` is closed first: the
/// device keeps its buffers while anything still uses it.
fn reopen(old: Option<SendPtr>) {
    let Some(s) = sdl() else { return };
    if null_on() {
        return;
    }
    let (my_gen, rate, frames) = {
        let mut state = STATE.lock().unwrap_or_else(PoisonError::into_inner);
        if state.background
            || state.accept_late_open
            || state.rate == 0
            || !matches!(state.backend, Backend::Null(_))
        {
            drop(state);
            if let Some(st) = old {
                destroy_async(s, st);
            }
            return;
        }
        state.accept_late_open = true;
        state.open_timed_out = false;
        (state.generation, state.rate, state.frames)
    };
    let spawned = std::thread::Builder::new()
        .name(String::from("audio reopen"))
        .spawn(move || {
            let old = old;
            if let Some(st) = old {
                // SAFETY: taken out of the state, so this thread's alone.
                unsafe { (s.destroy)(st.0) };
            }
            let res = open_sdl_stream(s, rate, frames);
            install_open_result(s, my_gen, rate, res);
        });
    if spawned.is_err() {
        STATE
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .accept_late_open = false;
    }
}

/// Closes the output, if open.
pub fn close() {
    let prev = {
        let mut state = STATE.lock().unwrap_or_else(PoisonError::into_inner);
        state.generation = state.generation.wrapping_add(1);
        state.accept_late_open = false;
        state.open_timed_out = false;
        state.sdl_audio_unhealthy = false;
        state.take_live_stream()
    };
    if let (Some(st), Some(s)) = (prev, sdl()) {
        // SAFETY: the stream `open` made, closed once.
        unsafe { (s.destroy)(st.0) };
    }
}

/// Queues stereo frames (`2 * n` floats at the guest mixer rate).
pub fn write(stereo: &[f32]) {
    let in_frames = stereo.len() / 2;
    if in_frames == 0 {
        return;
    }

    let mut failed: Option<(SendPtr, String, u32, String)> = None;
    let s = sdl();

    {
        let mut state = STATE.lock().unwrap_or_else(PoisonError::into_inner);
        match &mut state.backend {
            Backend::Closed => {}
            Backend::Null(n) => {
                n.push(in_frames, Instant::now());
            }
            Backend::Live(live) => {
                let Some(s) = s else {
                    return;
                };
                let (payload, dev_frames) = if live.resampler.is_passthrough() {
                    (&stereo[..in_frames * 2], in_frames)
                } else {
                    let n = live.resampler.process(stereo, &mut live.scratch);
                    (live.scratch.as_slice(), n)
                };
                if dev_frames == 0 {
                    return;
                }
                let bytes = c_int::try_from(std::mem::size_of_val(payload)).unwrap_or(0);
                // SAFETY: the open stream and a buffer of `bytes` bytes.
                let ok = unsafe { (s.put)(live.stream.0, payload.as_ptr().cast(), bytes) };
                if ok {
                    live.stall
                        .note_write(u64::try_from(dev_frames).unwrap_or(u64::MAX));
                } else {
                    let err = error(s);
                    let in_rate = live.resampler.in_rate();
                    let old = std::mem::replace(
                        &mut state.backend,
                        Backend::Null(NullOutput::new(in_rate, 0.0)),
                    );
                    state.sdl_audio_unhealthy = true;
                    if let Backend::Live(old_live) = old {
                        failed = Some((old_live.stream, old_live.name, in_rate, err));
                    }
                }
            }
        }
    }

    if let (Some((st, name, in_rate, err)), Some(s)) = (failed, s) {
        eprintln!(
            "[cellAudio] output: \"{name}\" write failed ({err}); falling back to \"null\" at {in_rate} Hz"
        );
        destroy_async(s, st);
    }
}

/// Frames queued and not yet played (in guest mixer rate units); `None` with no output.
#[must_use]
pub fn queued() -> Option<u32> {
    let s = sdl();
    let mut stalled: Option<(SendPtr, String)> = None;
    let mut deeper: Option<SendPtr> = None;
    let mut again = false;

    let result = {
        let mut state = STATE.lock().unwrap_or_else(PoisonError::into_inner);
        match &mut state.backend {
            Backend::Closed => return None,
            Backend::Null(n) => {
                let now = Instant::now();
                let q = n.queued_frames(now);
                if state.retry_at.is_some_and(|t| now >= t) && !state.background {
                    state.retry_at = None;
                    again = true;
                }
                Some(q)
            }
            Backend::Live(live) => {
                let s = s?;
                // SAFETY: the open stream.
                let raw = unsafe { (s.queued)(live.stream.0) };
                let in_rate = live.resampler.in_rate();
                if raw < 0 {
                    let err = error(s);
                    let old = std::mem::replace(
                        &mut state.backend,
                        Backend::Null(NullOutput::new(in_rate, 0.0)),
                    );
                    state.sdl_audio_unhealthy = true;
                    if let Backend::Live(old_live) = old {
                        stalled = Some((
                            old_live.stream,
                            format!(
                                "[cellAudio] output: \"{}\" query failed ({err}); \
                                 falling back to \"null\" at {in_rate} Hz",
                                old_live.name
                            ),
                        ));
                    }
                    Some(0)
                } else {
                    let dev_frames = u32::try_from(raw).unwrap_or(0) / FRAME_BYTES;
                    let out_rate = live.resampler.out_rate();
                    let in_frames = resample::to_input_frames(dev_frames, in_rate, out_rate);
                    if live
                        .stall
                        .observe_queued(u64::from(dev_frames), Instant::now())
                    {
                        let seed = in_frames.min(in_rate);
                        let old = std::mem::replace(
                            &mut state.backend,
                            Backend::Null(NullOutput::new(in_rate, f64::from(seed))),
                        );
                        state.sdl_audio_unhealthy = true;
                        state.retry_at = PHONE.then(|| Instant::now() + RETRY_AFTER);
                        if let Backend::Live(old_live) = old {
                            stalled = Some((
                                old_live.stream,
                                format!(
                                    "[cellAudio] output: \"{}\" stalled (no audio drained for {} ms); \
                                     falling back to \"null\" at {in_rate} Hz",
                                    old_live.name,
                                    STALL_TIMEOUT.as_millis()
                                ),
                            ));
                        }
                        Some(seed)
                    } else if cfg!(target_os = "android")
                        && live.short.observe(
                            live.stall.drained_frames,
                            u64::from(dev_frames),
                            out_rate,
                            Instant::now(),
                        )
                        && state.frames < DEEPEST_FRAMES
                    {
                        let seed = in_frames.min(in_rate);
                        state.frames = (state.frames * 2).min(DEEPEST_FRAMES);
                        let old = std::mem::replace(
                            &mut state.backend,
                            Backend::Null(NullOutput::new(in_rate, f64::from(seed))),
                        );
                        if let Backend::Live(l) = old {
                            deeper = Some(l.stream);
                        }
                        eprintln!(
                            "[cellAudio] output: the device plays holes; opening it again with {}-sample buffers",
                            state.frames
                        );
                        Some(seed)
                    } else {
                        Some(in_frames)
                    }
                }
            }
        }
    };

    if let (Some((st, msg)), Some(s)) = (stalled, s) {
        eprintln!("{msg}");
        destroy_async(s, st);
    }
    if again || deeper.is_some() {
        reopen(deeper);
    }
    result
}

/// What the mixer may queue now: `block` frames while under `dev_min` blocks are queued,
/// else `0`; `-1` with no output. SDL queues without bound, so this is the limit.
#[must_use]
pub fn room(dev_min: u32, block: u32) -> c_int {
    queued().map_or(-1, |q| {
        if q < block.saturating_mul(dev_min) {
            c_int::try_from(block).unwrap_or(0)
        } else {
            0
        }
    })
}

/// How many steps, 2 ms apart, the sound fades over before a hold and after it.
const FADE: u8 = 8;

/// Stops the output where it is for a hold ([`crate::world`]): fades out, then pauses the
/// device, so what was queued plays on when [`release`] starts it again. Called on the mixer's
/// thread, which writes nothing in between.
pub(crate) fn hold() {
    fade((0..FADE).rev());
    with_live(|s, live| {
        // SAFETY: the open stream.
        unsafe { (s.pause)(live.stream.0) };
    });
}

/// Goes on from where [`hold`] stopped.
pub(crate) fn release() {
    {
        let mut state = STATE.lock().unwrap_or_else(PoisonError::into_inner);
        match &mut state.backend {
            // The time held is neither a stall nor time the muted output played.
            Backend::Live(live) => {
                live.stall.stalled_since = None;
                live.short = ShortWatch::default();
            }
            Backend::Null(n) => n.last = Instant::now(),
            Backend::Closed => {}
        }
    }
    with_live(|s, live| {
        // SAFETY: the open stream.
        unsafe { (s.resume)(live.stream.0) };
    });
    fade(1..=FADE);
}

fn fade(steps: impl Iterator<Item = u8>) {
    for k in steps {
        let live = with_live(|s, live| {
            // SAFETY: the open stream.
            unsafe { (s.set_gain)(live.stream.0, f32::from(k) / f32::from(FADE)) };
        });
        if !live {
            return;
        }
        std::thread::sleep(Duration::from_millis(2));
    }
}

/// Runs `f` on the open device stream; false when there is none.
fn with_live(f: impl FnOnce(&Sdl, &mut LiveOutput)) -> bool {
    let Some(s) = sdl() else { return false };
    let mut state = STATE.lock().unwrap_or_else(PoisonError::into_inner);
    let Backend::Live(live) = &mut state.backend else {
        return false;
    };
    f(s, live);
    true
}

/// The DualSense's output: the first playback device whose name has `part` in it, opened at
/// its own channel count (4 on USB: speaker and jack, then the two actuators), as SDL2's
/// `SDL_AUDIO_ALLOW_CHANNELS_CHANGE` did. Lists the devices it saw. `Ok(None)` with no such
/// device; otherwise its name, channels and rate.
///
/// # Errors
///
/// Returns an error string when SDL3 is missing, audio init fails, the device reports more than
/// 8 channels, or opening the stream fails.
pub fn ds_open(part: &str, rate: u32, frames: u32) -> Result<Option<(String, u32, i32)>, String> {
    let unhealthy = STATE
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .sdl_audio_unhealthy;
    if unhealthy {
        return Ok(None);
    }
    let s = sdl().ok_or("SDL3 not found in the process")?;
    // SAFETY: plain SDL3 calls; the device list is freed with SDL_free.
    unsafe {
        if (s.was_init)(INIT_AUDIO) == 0 && !(s.init_sub_system)(INIT_AUDIO) {
            return Err(format!("SDL audio init failed: {}", error(s)));
        }
        let mut n = 0;
        let list = (s.devices)(&raw mut n);
        let mut pick = None;
        if !list.is_null() {
            for i in 0..usize::try_from(n).unwrap_or(0) {
                let id = *list.add(i);
                let p = (s.device_name)(id);
                if p.is_null() {
                    continue;
                }
                let name = CStr::from_ptr(p).to_string_lossy().into_owned();
                eprintln!("[cellAudio] output device {i}: {name}");
                if pick.is_none() && name.contains(part) {
                    pick = Some((id, name));
                }
            }
            (s.free)(list.cast());
        }
        let Some((id, name)) = pick else {
            return Ok(None);
        };
        let mut dev = Spec {
            format: 0,
            channels: 0,
            freq: 0,
        };
        let mut got = 0;
        (s.device_format)(id, &raw mut dev, &raw mut got);
        let channels = if dev.channels > 0 { dev.channels } else { 2 };
        if channels > 8 {
            return Err(format!("{name}: {channels} channels"));
        }
        let hint = std::ffi::CString::new(frames.to_string()).unwrap_or_default();
        (s.set_hint)(c"SDL_AUDIO_DEVICE_SAMPLE_FRAMES".as_ptr(), hint.as_ptr());
        let spec = Spec {
            format: F32,
            channels,
            freq: c_int::try_from(rate).unwrap_or(48_000),
        };
        let st = (s.open)(id, &raw const spec, std::ptr::null(), std::ptr::null_mut());
        if st.is_null() {
            return Err(format!("open failed: {}", error(s)));
        }
        (s.resume)(st);
        let ch = u32::try_from(channels).unwrap_or(2);
        DS_CHANNELS.store(ch, Ordering::Relaxed);
        DS.store(st, Ordering::Release);
        Ok(Some((name, ch, spec.freq)))
    }
}

/// Closes the DualSense output, if open.
pub fn ds_close() {
    let st = DS.swap(std::ptr::null_mut(), Ordering::AcqRel);
    if let (false, Some(s)) = (st.is_null(), sdl()) {
        // SAFETY: the stream `ds_open` made, closed once.
        unsafe { (s.destroy)(st) };
    }
}

/// Queues interleaved frames at the DualSense's channel count.
pub fn ds_write(frames: &[f32]) {
    let st = DS.load(Ordering::Acquire);
    if let (false, Some(s)) = (st.is_null(), sdl()) {
        let bytes = c_int::try_from(std::mem::size_of_val(frames)).unwrap_or(0);
        // SAFETY: the open stream and a buffer of `bytes` bytes.
        unsafe { (s.put)(st, frames.as_ptr().cast(), bytes) };
    }
}

/// Frames queued on the DualSense output; `0` with none.
#[must_use]
pub fn ds_queued() -> u32 {
    let st = DS.load(Ordering::Acquire);
    let (false, Some(s)) = (st.is_null(), sdl()) else {
        return 0;
    };
    // SAFETY: the open stream.
    let b = u32::try_from(unsafe { (s.queued)(st) }.max(0)).unwrap_or(0);
    b / (4 * DS_CHANNELS.load(Ordering::Relaxed).max(1))
}

pub mod ffi {
    use std::ffi::c_int;

    /// `int ps3_audio_dev_open(unsigned rate, unsigned frames)`: [`super::open`]; 0 or -1.
    #[unsafe(no_mangle)]
    pub extern "C" fn ps3_audio_dev_open(rate: u32, frames: u32) -> c_int {
        match super::open(rate, frames) {
            Ok(()) => 0,
            Err(e) => {
                eprintln!("[cellAudio] {e}");
                -1
            }
        }
    }

    /// `void ps3_audio_dev_close(void)`.
    #[unsafe(no_mangle)]
    pub extern "C" fn ps3_audio_dev_close() {
        super::close();
    }

    /// `void ps3_audio_dev_write(const float* stereo, unsigned frames)`.
    ///
    /// # Safety
    ///
    /// `stereo` is null or points at `2 * frames` floats.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn ps3_audio_dev_write(stereo: *const f32, frames: u32) {
        if stereo.is_null() {
            return;
        }
        // SAFETY: the caller's contract.
        super::write(unsafe { std::slice::from_raw_parts(stereo, frames as usize * 2) });
    }

    /// `unsigned ps3_audio_dev_queued(void)`: frames queued, 0 with no output.
    #[unsafe(no_mangle)]
    pub extern "C" fn ps3_audio_dev_queued() -> u32 {
        super::queued().unwrap_or(0)
    }

    /// `int ps3_audio_dev_room(unsigned dev_min, unsigned block)`: [`super::room`].
    #[unsafe(no_mangle)]
    pub extern "C" fn ps3_audio_dev_room(dev_min: u32, block: u32) -> c_int {
        super::room(dev_min, block)
    }

    /// `int ps3_audio_ds_open(const char* part, unsigned rate, unsigned frames, int* channels,
    /// int* freq, char* name, int name_len)`: [`super::ds_open`]. 0 open, 1 no such device,
    /// -1 failed (said why).
    ///
    /// # Safety
    ///
    /// `part` is NUL-terminated; the out pointers are null or writable, `name` for `name_len` bytes.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn ps3_audio_ds_open(
        part: *const std::ffi::c_char,
        rate: u32,
        frames: u32,
        channels: *mut c_int,
        freq: *mut c_int,
        name: *mut std::ffi::c_char,
        name_len: c_int,
    ) -> c_int {
        if part.is_null() {
            return -1;
        }
        // SAFETY: the caller's contract.
        let part = unsafe { std::ffi::CStr::from_ptr(part) }.to_string_lossy();
        match super::ds_open(&part, rate, frames) {
            Ok(None) => 1,
            Ok(Some((n, ch, hz))) => {
                // SAFETY: the caller's contract.
                unsafe {
                    if !channels.is_null() {
                        *channels = c_int::try_from(ch).unwrap_or(2);
                    }
                    if !freq.is_null() {
                        *freq = hz;
                    }
                    if !name.is_null() && name_len > 0 {
                        let cap = usize::try_from(name_len).unwrap_or(1) - 1;
                        let b = &n.as_bytes()[..n.len().min(cap)];
                        std::ptr::copy_nonoverlapping(b.as_ptr(), name.cast::<u8>(), b.len());
                        *name.add(b.len()) = 0;
                    }
                }
                0
            }
            Err(e) => {
                eprintln!("[cellAudio] DualSense speaker: {e}");
                -1
            }
        }
    }

    /// `void ps3_audio_ds_close(void)`.
    #[unsafe(no_mangle)]
    pub extern "C" fn ps3_audio_ds_close() {
        super::ds_close();
    }

    /// `void ps3_audio_ds_write(const float* data, unsigned samples)`: `samples` floats,
    /// interleaved at the opened channel count.
    ///
    /// # Safety
    ///
    /// `data` is null or points at `samples` floats.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn ps3_audio_ds_write(data: *const f32, samples: u32) {
        if data.is_null() {
            return;
        }
        // SAFETY: the caller's contract.
        super::ds_write(unsafe { std::slice::from_raw_parts(data, samples as usize) });
    }

    /// `unsigned ps3_audio_ds_queued(void)`: frames queued on the DualSense output.
    #[unsafe(no_mangle)]
    pub extern "C" fn ps3_audio_ds_queued() -> u32 {
        super::ds_queued()
    }

    /// `void ps3_audio_dev_wait(void)`: a millisecond, while the device plays.
    #[unsafe(no_mangle)]
    pub extern "C" fn ps3_audio_dev_wait() {
        crate::world::audio_wait();
        std::thread::sleep(super::Duration::from_millis(1));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_muted_output_plays_at_its_rate_and_not_below_empty() {
        assert!((drained(4800.0, 0.05, 48_000.0) - 2400.0).abs() < 1e-6);
        assert_eq!(drained(100.0, 1.0, 48_000.0), 0.0);
    }

    #[test]
    fn no_output_means_no_room_and_nothing_queued() {
        close();
        assert_eq!(room(8, 256), -1);
        assert_eq!(ffi::ps3_audio_dev_queued(), 0);
        write(&[0.0; 512]); // a no-op with no stream
        ds_close();
        assert_eq!(ds_queued(), 0);
        ds_write(&[0.0; 1024]);
    }

    #[test]
    fn choose_device_rate_uses_native_when_sane() {
        assert_eq!(choose_device_rate(48_000, true, 44_100), 44_100);
        assert_eq!(choose_device_rate(48_000, true, 96_000), 96_000);
        assert_eq!(choose_device_rate(48_000, false, 44_100), 48_000);
        assert_eq!(choose_device_rate(48_000, true, 0), 48_000);
        assert_eq!(choose_device_rate(48_000, true, -1), 48_000);
        assert_eq!(choose_device_rate(48_000, true, 1_000_000), 48_000);
    }

    #[test]
    fn format_device_log_notes_resampling_only_when_rates_differ() {
        let same = format_device_log("Built-in", 48_000, 48_000, 2, 256, "SDL3");
        assert!(same.contains("\"Built-in\", 48000 Hz, 2 channels"));
        assert!(!same.contains("resampling"));

        let diff = format_device_log("Bluetooth Earbuds", 48_000, 44_100, 2, 512, "SDL3");
        assert!(diff.contains("\"Bluetooth Earbuds\", 44100 Hz (resampling from 48000 Hz)"));
    }

    #[test]
    fn stall_watch_allows_steady_draining_and_catches_hung_queue() {
        let t0 = Instant::now();
        let mut w = StallWatch::new(Duration::from_millis(1000));

        // Empty queue never stalls.
        assert!(!w.observe_queued(0, t0));
        assert!(!w.observe_queued(0, t0 + Duration::from_secs(10)));

        // Steady-state playback: writing 256 frames while the device drains 256 keeps `queued`
        // constant, yet cumulative drained frames advance so it never false-triggers.
        w.note_write(2048);
        assert!(!w.observe_queued(2048, t0));
        for step in 1..=20u64 {
            let t = t0 + Duration::from_millis(step * 100);
            w.note_write(256);
            assert!(!w.observe_queued(2048, t));
        }

        // Now the device stops draining: queued holds steady with no further progress.
        let stall_start = t0 + Duration::from_secs(3);
        assert!(!w.observe_queued(2048, stall_start));
        assert!(!w.observe_queued(2048, stall_start + Duration::from_millis(999)));
        assert!(w.observe_queued(2048, stall_start + Duration::from_millis(1000)));
    }

    /// A phone's log: 768 frames ready each time the system collected 882.
    #[test]
    fn an_output_that_plays_holes_is_noticed() {
        let t0 = Instant::now();
        let run = |ready: u64, queued: u64| {
            let mut w = ShortWatch::default();
            (0..250u64).any(|n| {
                w.observe(
                    n * ready,
                    queued,
                    44_100,
                    t0 + Duration::from_millis(n * 20),
                )
            })
        };
        assert!(run(768, 1900));
        assert!(!run(882, 1900), "all of it");
        assert!(!run(768, 100), "the game had no more");
    }

    #[test]
    fn null_output_advances_clock_at_guest_rate() {
        let t0 = Instant::now();
        let mut n = NullOutput {
            rate: 48_000.0,
            last: t0,
            queued: 0.0,
        };
        n.push(2048, t0);
        assert_eq!(n.queued_frames(t0), 2048);
        // After 20 ms at 48 kHz, 960 frames have drained -> 1088 remain.
        assert_eq!(n.queued_frames(t0 + Duration::from_millis(20)), 1088);
        // After 100 ms total, the queue is empty and stays at 0.
        assert_eq!(n.queued_frames(t0 + Duration::from_millis(100)), 0);
    }
}

//! The output of a Windows build without SDL: the default playback device in WASAPI shared mode,
//! filled by the mixing thread itself, which its buffer paces.
//!
//! 60 ms are queued (`PS3_AUDIO_BUF_MS`, 10 to 500): 20 ran dry whenever the mixing thread lost
//! the CPU for a moment. `PS3_MUTE=1` plays silence, with the pace unchanged.
//!
//! COM is used on the mixing thread only.

use std::time::{Duration, Instant};

use windows::Win32::Foundation::{CloseHandle, HANDLE};
use windows::Win32::Media::Audio::{
    AUDCLNT_BUFFERFLAGS_SILENT, AUDCLNT_SHAREMODE_SHARED, AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM,
    AUDCLNT_STREAMFLAGS_EVENTCALLBACK, AUDCLNT_STREAMFLAGS_SRC_DEFAULT_QUALITY, IAudioClient,
    IAudioRenderClient, IMMDeviceEnumerator, MMDeviceEnumerator, WAVEFORMATEX, eConsole, eRender,
};
use windows::Win32::System::Com::{
    CLSCTX_ALL, COINIT_MULTITHREADED, CoCreateInstance, CoInitializeEx,
};
use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject};
use windows::core::Result;

use super::{RATE, var, var_num};

/// `WAVE_FORMAT_IEEE_FLOAT`.
const FLOAT: u16 = 3;
/// Bytes of a stereo frame.
const FRAME: u16 = 8;
/// How long after the device was lost, or didn't open, it is tried again.
const RETRY: Duration = Duration::from_secs(2);

/// An event the device sets when it has taken some.
struct Event(HANDLE);

impl Drop for Event {
    fn drop(&mut self) {
        // SAFETY: the event this made, closed once.
        let _ = unsafe { CloseHandle(self.0) };
    }
}

struct Stream {
    client: IAudioClient,
    render: IAudioRenderClient,
    /// The buffer's size in frames.
    frames: u32,
    /// After the client, which uses it: fields drop in order.
    event: Option<Event>,
}

impl Stream {
    fn open() -> Result<Self> {
        let ms = var_num::<i64>("PS3_AUDIO_BUF_MS")
            .filter(|ms| (10..=500).contains(ms))
            .unwrap_or(60);
        let format = WAVEFORMATEX {
            wFormatTag: FLOAT,
            nChannels: 2,
            nSamplesPerSec: RATE,
            nAvgBytesPerSec: RATE * u32::from(FRAME),
            nBlockAlign: FRAME,
            wBitsPerSample: 32,
            cbSize: 0,
        };
        // Shared mode takes only the device's own format unless the stream asks for a
        // conversion: a 44.1 kHz or 5.1 output refused this one, and every title ran silent.
        let convert = AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM | AUDCLNT_STREAMFLAGS_SRC_DEFAULT_QUALITY;
        // SAFETY: COM on this thread, with interfaces and out-parameters of our own.
        unsafe {
            // S_FALSE or another model: COM is up either way.
            let _ = CoInitializeEx(None, COINIT_MULTITHREADED);
            let devices: IMMDeviceEnumerator =
                CoCreateInstance(&MMDeviceEnumerator, None, CLSCTX_ALL)?;
            let device = devices.GetDefaultAudioEndpoint(eRender, eConsole)?;
            let open = |flags| -> Result<IAudioClient> {
                let c: IAudioClient = device.Activate(CLSCTX_ALL, None)?;
                // In units of 100 ns.
                c.Initialize(
                    AUDCLNT_SHAREMODE_SHARED,
                    flags,
                    ms * 10_000,
                    0,
                    &raw const format,
                    None,
                )?;
                Ok(c)
            };
            let event = CreateEventW(None, false, false, None).map(Event)?;
            let (client, event) = match open(convert | AUDCLNT_STREAMFLAGS_EVENTCALLBACK) {
                Ok(c) => {
                    c.SetEventHandle(event.0)?;
                    (c, Some(event))
                }
                Err(_) => (open(convert)?, None),
            };
            let frames = client.GetBufferSize()?;
            let render = client.GetService()?;
            client.Start()?;
            Ok(Self {
                client,
                render,
                frames,
                event,
            })
        }
    }

    /// Frames there is room for.
    fn room(&self) -> Result<u32> {
        // SAFETY: an open client.
        let queued = unsafe { self.client.GetCurrentPadding() }?;
        Ok(self.frames.saturating_sub(queued))
    }

    /// Queues as much of `stereo` as there is room for; how many frames.
    fn write(&self, stereo: &[f32], mute: bool) -> Result<u32> {
        let n = self.room()?.min((stereo.len() / 2) as u32);
        if n == 0 {
            return Ok(0);
        }
        let flags = if mute {
            AUDCLNT_BUFFERFLAGS_SILENT.0 as u32
        } else {
            0
        };
        // SAFETY: `GetBuffer` gives room for `n` stereo f32 frames until `ReleaseBuffer`.
        unsafe {
            let to = self.render.GetBuffer(n)?;
            std::ptr::copy_nonoverlapping(
                stereo.as_ptr().cast::<u8>(),
                to,
                n as usize * usize::from(FRAME),
            );
            self.render.ReleaseBuffer(n, flags)?;
        }
        Ok(n)
    }
}

impl Drop for Stream {
    fn drop(&mut self) {
        // SAFETY: an open client.
        let _ = unsafe { self.client.Stop() };
    }
}

/// The default device, opened at first use and again when it was lost.
pub struct Output {
    stream: Option<Stream>,
    retry: Option<Instant>,
    mute: bool,
    dropped: u64,
}

impl Default for Output {
    fn default() -> Self {
        Self {
            stream: None,
            retry: None,
            mute: var("PS3_MUTE").is_some(),
            dropped: 0,
        }
    }
}

impl Output {
    /// The device is gone (another became the default, sleep): the guest's clock paces the game
    /// until it is back.
    fn lost(&mut self, what: &str, e: &windows::core::Error) {
        if self.retry.is_none() {
            eprintln!("[cellAudio] WASAPI {what}: {e}; paced by the clock, trying again");
        }
        self.stream = None;
        self.retry = Some(Instant::now() + RETRY);
    }

    /// Frames there is room for; `None` without a device.
    pub fn room(&mut self) -> Option<usize> {
        if self.stream.is_none() && self.retry.is_none_or(|t| Instant::now() >= t) {
            match Stream::open() {
                Ok(s) => {
                    eprintln!(
                        "[cellAudio] output: WASAPI, {RATE} Hz, 2 channels, {}-sample buffer",
                        s.frames
                    );
                    self.stream = Some(s);
                    self.retry = None;
                }
                Err(e) => self.lost("open failed", &e),
            }
        }
        match self.stream.as_ref()?.room() {
            Ok(n) => Some(n as usize),
            Err(e) => {
                self.lost("device lost", &e);
                None
            }
        }
    }

    pub fn write(&mut self, stereo: &[f32]) {
        let Some(s) = &self.stream else { return };
        match s.write(stereo, self.mute) {
            Ok(n) => self.dropped += (stereo.len() / 2) as u64 - u64::from(n),
            Err(e) => self.lost("write failed", &e),
        }
    }

    /// Until the device has taken some, at most 10 ms.
    pub fn wait(&self) {
        match self.stream.as_ref().and_then(|s| s.event.as_ref()) {
            // SAFETY: an event of our own.
            Some(e) => drop(unsafe { WaitForSingleObject(e.0, 10) }),
            None => std::thread::sleep(Duration::from_millis(1)),
        }
    }

    /// Frames dropped for want of room, and the buffer's size.
    #[must_use]
    pub fn dropped(&self) -> (u64, usize) {
        (
            self.dropped,
            self.stream.as_ref().map_or(0, |s| s.frames as usize),
        )
    }
}

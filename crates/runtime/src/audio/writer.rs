//! The threads' priorities: the one that mixes, and the ones that run the game's sound job.
//!
//! The mixing thread carries the clock the game's synth runs on and does little else: a late wake
//! is a late read index for the whole game. The sound job has an SPU to itself on the console;
//! on a host's normal priority, behind the game's other threads, it lost whole time slices (125
//! to 185 of 187.5 blocks a second under load). `APH_AUDIO_BOOST=0` leaves both alone, 2 raises
//! the job further than 1, the default.

use std::cell::Cell;

use super::var_num;

fn boost() -> i32 {
    var_num("APH_AUDIO_BOOST").unwrap_or(1)
}

/// The calling thread just wrote a finished block: raises it, once per thread, since SPURS moves
/// the job between lanes. ([`crate::spu::lane_prio`] lowers a lane again when the job leaves it.)
pub fn wrote_block() {
    thread_local! {
        static RAISED: Cell<bool> = const { Cell::new(false) };
    }
    crate::spurs::instance::spurs_mark_audio_workload();
    if RAISED.replace(true) {
        return;
    }
    let level = boost();
    if level != 0 {
        raise(level);
    }
    eprintln!(
        "[cellAudio] audio writer thread {}, boost {level}",
        crate::thread::host_id()
    );
}

/// Level with the game's raised threads. Higher was worse on 6 cores: it starved the work the
/// job itself waits on.
#[cfg(windows)]
fn raise(level: i32) {
    use windows_sys::Win32::System::Threading::{
        GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_ABOVE_NORMAL, THREAD_PRIORITY_HIGHEST,
    };
    let p = if level >= 2 {
        THREAD_PRIORITY_HIGHEST
    } else {
        THREAD_PRIORITY_ABOVE_NORMAL
    };
    // SAFETY: the calling thread's pseudo handle.
    unsafe { SetThreadPriority(GetCurrentThread(), p) };
}

/// Without `CAP_SYS_NICE` or an `RLIMIT_NICE` grant, a thread stays where it was.
#[cfg(target_os = "linux")]
fn raise(level: i32) {
    nice(if level >= 2 { -10 } else { -5 });
}

/// On a phone whose few big cores carry the job, five SPU lanes and the render threads, -5 sat
/// below the lanes: the job waited 386 ms a second for a core and dialogue slurred. -12 is above
/// them and level with the job's own feeders, so it cannot starve what it waits on.
/// `APH_SOUND_NICE=<n>` sets another; 0 keeps the Linux levels.
#[cfg(target_os = "android")]
fn raise(level: i32) {
    nice(match var_num("APH_SOUND_NICE").unwrap_or(-12) {
        0 if level >= 2 => -10,
        0 => -5,
        n => n,
    });
}

/// On Apple silicon the class decides performance or efficiency cores.
#[cfg(target_vendor = "apple")]
fn raise(_: i32) {
    crate::thread::interactive();
}

#[cfg(not(any(
    windows,
    target_os = "linux",
    target_os = "android",
    target_vendor = "apple"
)))]
const fn raise(_: i32) {}

/// The calling thread's nice value: Linux keeps one per thread.
#[cfg(any(target_os = "linux", target_os = "android"))]
fn nice(n: i32) {
    // SAFETY: 0 is the calling thread; a refusal leaves it as it is.
    unsafe { libc::setpriority(libc::PRIO_PROCESS, 0, n) };
}

/// The calling thread is the mixing thread: its name and its priority.
pub fn mixer_started() {
    crate::thread::thread_started(c"audio mix");
    mixer_priority();
}

#[cfg(target_vendor = "apple")]
fn mixer_priority() {
    if boost() != 0 {
        crate::thread::interactive();
    }
}

/// Ahead of the game's threads, which keep every core busy, with MMCSS "Pro Audio" when the
/// service is there.
#[cfg(windows)]
fn mixer_priority() {
    use windows_sys::Win32::Foundation::GetLastError;
    use windows_sys::Win32::System::Threading::{
        AvSetMmThreadCharacteristicsW, GetCurrentThread, SetThreadPriority,
        THREAD_PRIORITY_TIME_CRITICAL,
    };
    let name: Vec<u16> = "Pro Audio\0".encode_utf16().collect();
    let mut task = 0;
    // SAFETY: the calling thread's pseudo handle, a NUL-terminated name and an out-parameter.
    unsafe {
        SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_TIME_CRITICAL);
        if AvSetMmThreadCharacteristicsW(name.as_ptr(), &raw mut task).is_null() {
            eprintln!(
                "[cellAudio] MMCSS Pro Audio unavailable ({})",
                GetLastError()
            );
        }
    }
}

/// Where Android's own audio threads run, -16, and on the small cores: it wakes every
/// millisecond, and on the big ones took them from the main thread and the SPU lanes a thousand
/// times a second, for a few milliseconds of work a second. `APH_AUDIO_LITTLE=0` leaves it where
/// it is. Profilers and the game's `[sched]` log know it as "cellAudio mix".
#[cfg(target_os = "android")]
fn mixer_priority() {
    unsafe extern "C" {
        /// The game (Aphelion: `boot/android/threads.rs`): puts the calling thread on the small
        /// cores; 0 where none are kept apart.
        fn aph_little_thread() -> std::ffi::c_int;
    }
    nice(-16);
    // SAFETY: a NUL-terminated name of at most 16 bytes.
    unsafe { libc::prctl(libc::PR_SET_NAME, c"cellAudio mix".as_ptr(), 0, 0, 0) };
    // SAFETY: a plain call on the calling thread.
    if var_num("APH_AUDIO_LITTLE") != Some(0) && unsafe { aph_little_thread() } != 0 {
        eprintln!("[cellAudio] mixing thread on the small cores");
    }
}

#[cfg(not(any(windows, target_os = "android", target_vendor = "apple")))]
const fn mixer_priority() {}

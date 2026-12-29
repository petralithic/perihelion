//! cellAudio: the game's calls. The ports are [`crate::audio::ports`], the mixing thread and the
//! output [`crate::audio::engine`].

#![allow(non_snake_case, reason = "the firmware's names")]

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::thread::JoinHandle;

use crate::audio::engine::{Engine, Options, Shared};
use crate::audio::ports::{Ports, Refused};
use crate::audio::{live, var, writer};
use crate::hle::{CELL_OK, err, guest};
use crate::lv2::event_queue;

const ALREADY_INIT: i32 = err(0x8031_0701);
const AUDIOSYSTEM: i32 = err(0x8031_0702);
const NOT_INIT: i32 = err(0x8031_0703);
const PARAM: i32 = err(0x8031_0704);
const PORT_FULL: i32 = err(0x8031_0705);
const PORT_ALREADY_RUN: i32 = err(0x8031_0706);
const PORT_NOT_OPEN: i32 = err(0x8031_0707);
const PORT_NOT_RUN: i32 = err(0x8031_0708);
const TRANS_EVENT: i32 = err(0x8031_0709);
const TAG_NOT_FOUND: i32 = err(0x8031_070A);

/// `cellAudioPortGetStatus` and the port configuration.
const STATUS_CLOSE: u32 = 0;
const STATUS_READY: u32 = 1;
const STATUS_RUN: u32 = 2;

/// Events a queue made here holds.
const QUEUE_DEPTH: i32 = 8;

impl Refused {
    const fn code(self) -> i32 {
        match self {
            Self::Full => PORT_FULL,
            Self::NoMemory => AUDIOSYSTEM,
            Self::NotOpen => PORT_NOT_OPEN,
            Self::AlreadyRunning => PORT_ALREADY_RUN,
            Self::NotRunning => PORT_NOT_RUN,
        }
    }
}

/// The library between `Init` and `Quit`.
struct Service {
    running: Arc<AtomicBool>,
    /// `None` when the thread didn't start: the game runs on without sound.
    mixer: Option<JoinHandle<()>>,
    /// Block 0's time, on the clock the timebase and `sys_time_get_system_time` run on.
    start_us: u64,
}

static SERVICE: Mutex<Option<Service>> = Mutex::new(None);
static SHARED: Shared = Shared::new();

fn service() -> MutexGuard<'static, Option<Service>> {
    SERVICE.lock().unwrap_or_else(PoisonError::into_inner)
}

/// `f` with the library's start time, or `NOT_INIT`.
fn with(f: impl FnOnce(u64) -> Result<(), i32>) -> i32 {
    let start = service().as_ref().map(|s| s.start_us);
    crate::libs::rc(start.ok_or(NOT_INIT).and_then(f))
}

/// An SPU PUT is in guest memory ([`crate::spu::mfc`], after each one).
#[inline]
pub fn put(ea: u32, lsa: u32, size: u32) {
    if SHARED.filled.put(ea, lsa, size) {
        writer::wrote_block();
    }
}

fn start() -> Option<Service> {
    let output = live::Opened::open();
    let start_us = crate::clock::guest_us();
    let running = Arc::new(AtomicBool::new(true));
    let on = Arc::clone(&running);
    let mixer = std::thread::Builder::new()
        .name("audio mix".into())
        .spawn(move || {
            writer::mixer_started();
            println!("[cellAudio] Mixing thread started");
            let mut engine = Engine::new(&SHARED, output.live(), Options::from_env());
            while on.load(Ordering::Acquire) {
                engine.turn();
            }
            println!("[cellAudio] Mixing thread stopped");
        })
        .inspect_err(|e| eprintln!("[cellAudio] could not start the mixing thread: {e}"))
        .ok();
    Some(Service {
        running,
        mixer,
        start_us,
    })
}

/// Init and Quit take turns. A quit has given the service up while it waits for the mixer to end: an
/// init in that time started one whose output and ports the quit then closed.
static TURN: Mutex<()> = Mutex::new(());

pub fn cellAudioInit() -> i32 {
    // The library is not there: a title takes its silent path, where its sound would otherwise
    // hold up a boot.
    if var("PS3_NO_AUDIO").is_some() {
        println!("[cellAudio] PS3_NO_AUDIO -- reporting audio unavailable");
        return NOT_INIT;
    }
    println!("[cellAudio] Init()");
    let _turn = TURN.lock().unwrap_or_else(PoisonError::into_inner);
    let mut s = service();
    if s.is_some() {
        return ALREADY_INIT;
    }
    SHARED.reset();
    *s = start();
    CELL_OK
}

pub fn cellAudioQuit() -> i32 {
    println!("[cellAudio] Quit()");
    let _turn = TURN.lock().unwrap_or_else(PoisonError::into_inner);
    let Some(s) = service().take() else {
        return NOT_INIT;
    };
    s.running.store(false, Ordering::Release);
    if let Some(t) = s.mixer {
        // It closes the output as it ends. One that panicked has said so.
        let _ = t.join();
    }
    SHARED.reset();
    CELL_OK
}

/// `param`: channels u64, blocks u64, attributes u64, level f32.
pub fn cellAudioPortOpen(param: u32, port: u32) -> i32 {
    with(|_| {
        if param == 0 || port == 0 {
            return Err(PARAM);
        }
        let (channels, blocks) = (guest::r64(param), guest::r64(param + 8));
        println!("[cellAudio] PortOpen(nChannel={channels}, nBlock={blocks})");
        if !matches!(channels, 2 | 8) || !matches!(blocks, 8 | 16 | 32) {
            return Err(PARAM);
        }
        let n = SHARED
            .lock()
            .ports
            .open(&SHARED.filled, &live::Guest, channels as u32, blocks as u32)
            .map_err(Refused::code)?;
        guest::w32(port, n);
        Ok(())
    })
}

pub fn cellAudioPortClose(port: u32) -> i32 {
    println!("[cellAudio] PortClose(port={port})");
    with(|_| {
        SHARED
            .lock()
            .ports
            .close(&SHARED.filled, port)
            .map_err(Refused::code)
    })
}

fn set_running(port: u32, on: bool) -> i32 {
    with(|_| {
        SHARED
            .lock()
            .ports
            .set_running(port, on)
            .map_err(Refused::code)
    })
}

pub fn cellAudioPortStart(port: u32) -> i32 {
    println!("[cellAudio] PortStart(port={port})");
    set_running(port, true)
}

pub fn cellAudioPortStop(port: u32) -> i32 {
    println!("[cellAudio] PortStop(port={port})");
    set_running(port, false)
}

/// The position the game sees of an open port, and its blocks.
fn position(port: u32) -> Result<(u64, u64), i32> {
    if port >= crate::audio::ports::PORTS as u32 {
        return Err(PARAM);
    }
    let s = SHARED.lock();
    let p = s.ports.get(port).ok_or(PORT_NOT_OPEN)?;
    Ok((p.published, u64::from(p.blocks)))
}

/// The tag of ring block `block` the next time it plays.
const fn block_tag(published: u64, blocks: u64, block: u64) -> u64 {
    let at = published % blocks;
    let lap = if block < at { blocks } else { 0 };
    published - at + block + lap
}

/// When block `tag` plays.
const fn block_time(start_us: u64, tag: u64) -> u64 {
    start_us + tag * 256_000_000 / 48_000
}

pub fn cellAudioGetPortBlockTag(port: u32, block: u64, tag: u32) -> i32 {
    with(|_| {
        let (published, blocks) = position(port)?;
        if tag == 0 || block >= blocks {
            return Err(PARAM);
        }
        guest::w64(tag, block_tag(published, blocks, block));
        Ok(())
    })
}

pub fn cellAudioGetPortTimestamp(port: u32, tag: u64, stamp: u32) -> i32 {
    with(|start_us| {
        let (published, _) = position(port)?;
        if stamp == 0 {
            return Err(PARAM);
        }
        if tag > published {
            return Err(TAG_NOT_FOUND);
        }
        guest::w64(stamp, block_time(start_us, tag));
        Ok(())
    })
}

/// Makes the queue the game waits on for audio periods and registers it: the game never calls
/// `SetNotifyEventQueue` for this one. `id` is a u32, `key` a u64.
pub fn cellAudioCreateNotifyEventQueue(id: u32, key: u32) -> i32 {
    // The game's other queues have key 0, and periods find theirs by key: each its own.
    static NEXT: AtomicU64 = AtomicU64::new(0x8000_0000_0000_0001);
    with(|_| {
        if id == 0 || key == 0 {
            return Err(PARAM);
        }
        if SHARED.lock().queues.is_full() {
            return Err(PARAM);
        }
        let k = NEXT.fetch_add(1, Ordering::Relaxed);
        let q = event_queue::ffi::sys_event_queue_create_direct(k, QUEUE_DEPTH);
        if q == 0 {
            return Err(TRANS_EVENT);
        }
        if !SHARED.lock().queues.add(k) {
            // Another thread took the last place meanwhile.
            let _ = event_queue::destroy(q, true);
            return Err(PARAM);
        }
        guest::w32(id, q);
        guest::w64(key, k);
        println!("[cellAudio] CreateNotifyEventQueue -> id={q} key=0x{k:X}");
        Ok(())
    })
}

pub fn cellAudioSetNotifyEventQueue(key: u64) -> i32 {
    println!("[cellAudio] SetNotifyEventQueue(key=0x{key:X})");
    with(|_| {
        let mut s = SHARED.lock();
        if s.queues.add(key) {
            Ok(())
        } else if s.queues.is_full() {
            Err(PARAM)
        } else {
            Err(TRANS_EVENT)
        }
    })
}

pub fn cellAudioRemoveNotifyEventQueue(key: u64) -> i32 {
    println!("[cellAudio] RemoveNotifyEventQueue(key=0x{key:X})");
    with(|_| SHARED.lock().queues.remove(key).then_some(()).ok_or(PARAM))
}

/// Writes `CellAudioPortConfig`, 32 bytes: a `sys_addr_t` is 4 on the PPU's 32-bit ABI. As 8 it
/// moved every field after the first, and games read the index's address as 0.
fn write_config(config: u32, port: u32, p: &crate::audio::ports::Port) {
    let (ring, index) = Ports::addresses(port);
    guest::w32(config, index);
    guest::w32(config + 4, status(Some(p)));
    guest::w64(config + 8, u64::from(p.channels));
    guest::w64(config + 16, u64::from(p.blocks));
    guest::w32(config + 24, p.bytes());
    guest::w32(config + 28, ring);
}

fn status(p: Option<&crate::audio::ports::Port>) -> u32 {
    p.map_or(STATUS_CLOSE, |p| {
        if p.running { STATUS_RUN } else { STATUS_READY }
    })
}

pub fn cellAudioGetPortConfig(port: u32, config: u32) -> i32 {
    static SAID: AtomicU32 = AtomicU32::new(0);
    with(|_| {
        let p = SHARED
            .lock()
            .ports
            .get(port)
            .cloned()
            .ok_or(PORT_NOT_OPEN)?;
        if config == 0 {
            return Err(PARAM);
        }
        write_config(config, port, &p);
        if SAID.load(Ordering::Relaxed) < 24 {
            SAID.fetch_add(1, Ordering::Relaxed);
            let (ring, index) = Ports::addresses(port);
            eprintln!(
                "[cellAudio] GetPortConfig(port={port}) status={} bufEA=0x{ring:08X} ridxEA=0x{index:08X}",
                if p.running { "RUN" } else { "READY" }
            );
        }
        Ok(())
    })
}

pub fn cellAudioPortGetStatus(port: u32, out: u32) -> i32 {
    with(|_| {
        if port >= crate::audio::ports::PORTS as u32 || out == 0 {
            return Err(PARAM);
        }
        let v = status(SHARED.lock().ports.get(port));
        guest::w32(out, v);
        Ok(())
    })
}

/// Sound for one player's headset: every port plays on the one output here.
pub fn cellAudioSetPersonalDevice(stream: i32, device: i32) -> i32 {
    println!("[cellAudio] SetPersonalDevice(stream={stream}, device={device}) - stub");
    CELL_OK
}

pub fn cellAudioUnsetPersonalDevice(stream: i32) -> i32 {
    println!("[cellAudio] UnsetPersonalDevice(stream={stream}) - stub");
    CELL_OK
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A game fills `block` when its tag has played: the tag is the next pass over that block.
    #[test]
    fn tags_name_the_blocks_next_pass() {
        assert_eq!(block_tag(35, 32, 3), 35);
        assert_eq!(block_tag(35, 32, 2), 66);
        assert_eq!(block_tag(35, 32, 31), 63);
        assert_eq!(block_tag(0, 8, 0), 0);
        assert_eq!(
            block_time(1_000_000, 35),
            1_000_000 + 35 * 256_000_000 / 48_000
        );
    }

    #[test]
    fn the_configuration_is_32_bytes_with_4_byte_addresses() {
        use crate::audio::ports::{Memory, WINDOW};
        struct Nowhere;
        impl Memory for Nowhere {
            fn commit(&self, _: u32, _: u32) -> bool {
                true
            }
            fn read(&self, _: u32, _: &mut [u8]) {}
            fn clear(&self, _: u32, _: u32) {}
            fn write64(&self, _: u32, _: u64) {}
        }
        guest::reset();
        let shared = Shared::new();
        let mut s = shared.lock();
        for n in 0..2 {
            assert_eq!(s.ports.open(&shared.filled, &Nowhere, 8, 32), Ok(n));
        }
        s.ports.set_running(1, true).unwrap();
        guest::w32(0x120, 0xAAAA_AAAA);
        write_config(0x100, 1, s.ports.get(1).unwrap());
        assert_eq!(guest::r32(0x100), WINDOW + 0x30_0000);
        assert_eq!(guest::r32(0x104), STATUS_RUN);
        assert_eq!((guest::r64(0x108), guest::r64(0x110)), (8, 32));
        assert_eq!(guest::r32(0x118), 32 * 256 * 8 * 4);
        assert_eq!(guest::r32(0x11C), WINDOW + 0x20_0000);
        assert_eq!(guest::r32(0x120), 0xAAAA_AAAA);
    }

    #[test]
    fn calls_before_init_say_so() {
        guest::reset();
        assert_eq!(cellAudioPortOpen(0x100, 0x200), NOT_INIT);
        assert_eq!(cellAudioPortStart(0), NOT_INIT);
        assert_eq!(cellAudioSetNotifyEventQueue(1), NOT_INIT);
        assert_eq!(cellAudioQuit(), NOT_INIT);
    }
}

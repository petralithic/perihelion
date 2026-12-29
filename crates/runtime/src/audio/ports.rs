//! The game's audio ports: eight rings of 256-sample blocks in guest memory, what plays next from
//! each, and the read index the game sees.
//!
//! Two kinds of thread meet here. SPU threads finish blocks ([`Filled::put`], once per DMA, no
//! lock); the mixing thread and the game's own `cellAudio` calls share [`Ports`] under one lock.
//! A finished block's bit is set with release after its samples are in memory and read with
//! acquire before they are, so the mixer never plays a block whose samples it can't see yet.
//!
//! # The read index
//!
//! A game's synth writes while its write position differs from the port's read index, and may
//! treat "equal" as "ring full, nothing to do" and sleep. So the index has to keep moving, in
//! real time, as on the console. Holding it while a block was late made such a game wait for the
//! reader that waited for it: 203 ms silences, for good. Hence two positions:
//! - `published`, the index the game sees, moves by the clock ([`Ports::tick`]), never held for a
//!   late block and never in a burst;
//! - `read` is the playback cursor: it plays each block the game finished, in order, and waits
//!   for the next.
//!
//! A port the game doesn't fill by SPU PUT has no finished blocks to wait for: it is read on, and
//! `published` follows `read`.

use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

use super::cadence::Cadence;
use super::cursor::{self, Step};
use super::{BLOCK, mix_port};

/// `CELL_AUDIO_PORT_MAX`.
pub const PORTS: usize = 8;
/// The longest ring, `CELL_AUDIO_BLOCK_32`: a finished block is a bit of a `u32`.
pub const MAX_BLOCKS: usize = 32;
/// The bytes of the largest block (7.1).
pub const MAX_BLOCK_BYTES: usize = BLOCK * 8 * 4;
/// The guest memory kept for port rings (`VM_AUDIO_BASE`), which nothing else in the runtime
/// hands out. The rings were once put on "free" memory that was not: games lost descriptors and
/// heaps to the first `PortOpen`.
pub const WINDOW: u32 = 0x5800_0000;
/// Each port's share (`VM_AUDIO_PORT_SIZE`): its ring at the start, 1 MB aligned because
/// middleware checks that, and its read index 1 MB in.
pub const PORT_SPAN: u32 = 0x0020_0000;
const INDEX_AT: u32 = 0x0010_0000;
/// Where in local store the game's synth keeps the finished, interleaved block. It writes each
/// ring block in four PUTs, three of them scratch passes from other addresses; playing one of
/// those was a click every 32 samples when the game ran late.
const FINAL_LSA: u32 = 0x1_2000;
/// Behind this many blocks the read index waits once for the game.
const HOLD_LAG: i32 = 6;

/// Guest memory as the ports use it.
pub trait Memory {
    /// Makes the range usable; false when the host refuses.
    fn commit(&self, ea: u32, len: u32) -> bool;
    fn read(&self, ea: u32, out: &mut [u8]);
    fn clear(&self, ea: u32, len: u32);
    /// Stores a big-endian `u64`.
    fn write64(&self, ea: u32, v: u64);
}

const fn ring_ea(port: usize) -> u32 {
    WINDOW + port as u32 * PORT_SPAN
}

/// What SPU threads touch of one port.
struct Fill {
    /// `channels << 8 | blocks`, 0 while the port is closed. Stored last when it opens.
    shape: AtomicU32,
    /// Finished blocks not played yet, a bit each.
    done: AtomicU32,
    /// Blocks finished, ever (wraps).
    finished: AtomicU32,
    /// The game fills this port by PUT.
    seen: AtomicBool,
}

/// The SPU side of all ports.
pub struct Filled([Fill; PORTS]);

impl Default for Filled {
    fn default() -> Self {
        Self::new()
    }
}

impl Filled {
    #[must_use]
    pub const fn new() -> Self {
        Self(
            [const {
                Fill {
                    shape: AtomicU32::new(0),
                    done: AtomicU32::new(0),
                    finished: AtomicU32::new(0),
                    seen: AtomicBool::new(false),
                }
            }; PORTS],
        )
    }

    /// An SPU PUT of `size` bytes from `lsa` to `ea` is in guest memory. True when it finished a
    /// block of an open port. Called for every PUT: all but a finished block leave at once.
    #[inline]
    pub fn put(&self, ea: u32, lsa: u32, size: u32) -> bool {
        lsa == FINAL_LSA && self.finish(ea, size)
    }

    fn finish(&self, ea: u32, size: u32) -> bool {
        let off = ea.wrapping_sub(WINDOW);
        let Some(f) = self.0.get((off / PORT_SPAN) as usize) else {
            return false;
        };
        let shape = f.shape.load(Ordering::Acquire);
        let (bytes, at) = ((shape >> 8) * BLOCK as u32 * 4, off % PORT_SPAN);
        if shape == 0 || size != bytes || at >= bytes * (shape & 0xFF) {
            return false;
        }
        f.finished.fetch_add(1, Ordering::Relaxed);
        f.seen.store(true, Ordering::Relaxed);
        // Release: whoever sees the bit sees the samples.
        f.done.fetch_or(1 << (at / bytes), Ordering::Release);
        true
    }

    /// Blocks port `p` has finished, ever (wraps).
    #[must_use]
    pub fn finished(&self, p: usize) -> u32 {
        self.0[p].finished.load(Ordering::Relaxed)
    }
}

/// One open port.
#[derive(Clone, Debug)]
pub struct Port {
    pub running: bool,
    pub channels: u32,
    pub blocks: u32,
    /// The playback cursor, in blocks since the port opened.
    read: u64,
    /// The position the game sees, in the same count.
    pub published: u64,
    /// Steps of `published` by the clock, and `finished` when they began (moved at each hold).
    steps: u32,
    finished_base: u32,
    /// The cursor has met the game's blocks.
    synced: bool,
    /// The last block played held sound.
    sound: bool,
    /// For `AUDIO_RATE`: empty blocks right after one with sound.
    holes: u32,
    /// Blocks mixed while the port was stopped, for the one warning about it; `None` once said.
    idle: Option<u32>,
}

impl Port {
    const fn block_bytes(&self) -> u32 {
        self.channels * BLOCK as u32 * 4
    }
    /// The ring's size.
    #[must_use]
    pub const fn bytes(&self) -> u32 {
        self.block_bytes() * self.blocks
    }
}

/// Why a port call was refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Refused {
    Full,
    NoMemory,
    NotOpen,
    AlreadyRunning,
    NotRunning,
}

/// What the ports have for the output ([`Ports::align`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Supply {
    /// A port has no finished block, and no other port wants mixing.
    pub late: bool,
    /// Nothing here sets the pace (a port not filled by PUT, or none running): mix to keep the
    /// output fed.
    pub unpaced: bool,
    /// A cursor skipped unfinished blocks: the next block does not follow the last one.
    pub jumped: bool,
}

/// One step of the clock the game sees ([`Ports::tick`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Tick {
    /// Ports that moved.
    pub steps: u32,
    /// Finished blocks waiting, and how far the read index is ahead of the game, of the port
    /// with the most; `None` with no running port filled by PUT.
    pub waiting: Option<(u32, i32)>,
}

/// What a mixed block was, for the diagnostics.
pub struct Played<'a> {
    pub port: usize,
    pub channels: u32,
    /// Its samples as the game wrote them, big-endian.
    pub samples: &'a [u8],
}

/// All ports, as the mixing thread and the game's calls share them.
pub struct Ports {
    slots: [Option<Port>; PORTS],
    /// The block being mixed.
    block: [u8; MAX_BLOCK_BYTES],
}

impl Default for Ports {
    fn default() -> Self {
        Self::new()
    }
}

fn running(slots: &mut [Option<Port>; PORTS]) -> impl Iterator<Item = (usize, &mut Port)> {
    slots
        .iter_mut()
        .enumerate()
        .filter_map(|(i, p)| p.as_mut().filter(|p| p.running).map(|p| (i, p)))
}

fn silent(samples: &[u8]) -> bool {
    samples.as_chunks::<4>().0.iter().all(|s| *s == [0; 4])
}

impl Ports {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            slots: [const { None }; PORTS],
            block: [0; MAX_BLOCK_BYTES],
        }
    }

    /// Port `n`, if open.
    #[must_use]
    pub fn get(&self, n: u32) -> Option<&Port> {
        self.slots.get(n as usize)?.as_ref()
    }

    /// The guest addresses of port `n`'s ring and read index.
    #[must_use]
    pub const fn addresses(n: u32) -> (u32, u32) {
        let ring = ring_ea(n as usize);
        (ring, ring + INDEX_AT)
    }

    /// Opens the first free port.
    ///
    /// # Errors
    /// [`Refused::Full`], or [`Refused::NoMemory`] when its ring can't be mapped.
    pub fn open(
        &mut self,
        filled: &Filled,
        mem: &impl Memory,
        channels: u32,
        blocks: u32,
    ) -> Result<u32, Refused> {
        debug_assert!(blocks as usize <= MAX_BLOCKS && channels <= 8);
        let n = self
            .slots
            .iter()
            .position(Option::is_none)
            .ok_or(Refused::Full)?;
        let (ring, index) = Self::addresses(n as u32);
        if !mem.commit(ring, PORT_SPAN) {
            return Err(Refused::NoMemory);
        }
        let f = &filled.0[n];
        let port = Port {
            running: false,
            channels,
            blocks,
            read: 0,
            published: 0,
            steps: 0,
            finished_base: f.finished.load(Ordering::Relaxed),
            synced: false,
            sound: false,
            holes: 0,
            idle: Some(0),
        };
        mem.clear(ring, port.bytes());
        // A 64-bit index: games load all eight bytes and compare the low word.
        mem.write64(index, 0);
        f.done.store(0, Ordering::Relaxed);
        f.seen.store(false, Ordering::Relaxed);
        f.shape.store(channels << 8 | blocks, Ordering::Release);
        self.slots[n] = Some(port);
        Ok(n as u32)
    }

    /// Closes port `n`. Its ring stays mapped, in the window that is only ever a port's.
    ///
    /// # Errors
    /// [`Refused::NotOpen`].
    pub fn close(&mut self, filled: &Filled, n: u32) -> Result<(), Refused> {
        let slot = self
            .slots
            .get_mut(n as usize)
            .filter(|s| s.is_some())
            .ok_or(Refused::NotOpen)?;
        filled.0[n as usize].shape.store(0, Ordering::Release);
        *slot = None;
        Ok(())
    }

    /// Closes every port.
    pub fn close_all(&mut self, filled: &Filled) {
        for n in 0..PORTS as u32 {
            let _ = self.close(filled, n);
        }
    }

    /// Starts or stops port `n`.
    ///
    /// # Errors
    /// [`Refused::NotOpen`], or that it already is as asked.
    pub fn set_running(&mut self, n: u32, on: bool) -> Result<(), Refused> {
        let p = self
            .slots
            .get_mut(n as usize)
            .and_then(Option::as_mut)
            .ok_or(Refused::NotOpen)?;
        match (p.running, on) {
            (true, true) => Err(Refused::AlreadyRunning),
            (false, false) => Err(Refused::NotRunning),
            _ => {
                p.running = on;
                Ok(())
            }
        }
    }

    /// Adds the next block of every running port to `mix` and clears it in the ring, as the
    /// firmware does: a game that stalls then doesn't hear its old blocks again, and some watch
    /// for the zeros. With `wait`, a port filled by PUT gives nothing until its block is
    /// finished. `played` sees each block before it goes.
    pub fn mix(
        &mut self,
        filled: &Filled,
        mem: &impl Memory,
        wait: bool,
        mix: &mut [f32],
        mut played: impl FnMut(Played<'_>),
    ) {
        for (i, p) in running(&mut self.slots) {
            let f = &filled.0[i];
            let block = (p.read % u64::from(p.blocks)) as u32;
            let by_put = wait && f.seen.load(Ordering::Relaxed);
            if by_put && f.done.load(Ordering::Acquire) >> block & 1 == 0 {
                continue;
            }
            let bytes = p.block_bytes();
            let ea = ring_ea(i) + block * bytes;
            // Copied out first: the game's threads may write this memory at any time.
            let samples = &mut self.block[..bytes as usize];
            mem.read(ea, samples);
            mix_port(mix, samples, p.channels as usize, 1.0);
            played(Played {
                port: i,
                channels: p.channels,
                samples,
            });
            let had_sound = std::mem::replace(&mut p.sound, !silent(samples));
            p.holes += u32::from(had_sound && !p.sound);
            mem.clear(ea, bytes);
            f.done.fetch_and(!(1 << block), Ordering::Relaxed);
            p.read += 1;
            if !by_put {
                p.published = p.read;
                publish(mem, i, p);
            }
        }
        self.warn_idle(mem);
    }

    /// Says once that a port holds sound but was never started: silence by the game's choice.
    fn warn_idle(&mut self, mem: &impl Memory) {
        for (i, p) in self.slots.iter_mut().enumerate() {
            let Some(p) = p.as_mut().filter(|p| !p.running) else {
                continue;
            };
            let Some(n) = p.idle.as_mut() else { continue };
            *n = n.wrapping_add(1);
            // A block of the ring at a time.
            let mut buf = [0u8; MAX_BLOCK_BYTES];
            let block = *n % p.blocks;
            let bytes = p.block_bytes();
            mem.read(ring_ea(i) + block * bytes, &mut buf[..bytes as usize]);
            if !silent(&buf[..bytes as usize]) {
                p.idle = None;
                eprintln!(
                    "[cellAudio] port {i} HAS DATA but is not started -- game withheld PortStart"
                );
            }
        }
    }

    /// Moves each cursor to its next finished block. Played blocks are cleared, so a finished
    /// one is an unread one, and the game writes in order: the cursor moves only when a port
    /// starts, or when the writer lapped it. `cadence` learns when the game hands blocks over.
    pub fn align(&mut self, filled: &Filled, cadence: &mut Cadence, now_ms: f64) -> Supply {
        let (mut late, mut other, mut put) = (false, false, false);
        let mut jumped = false;
        for (i, p) in running(&mut self.slots) {
            let f = &filled.0[i];
            if !f.seen.load(Ordering::Relaxed) {
                other = true;
                continue;
            }
            put = true;
            let cur = (p.read % u64::from(p.blocks)) as u32;
            let done = f.done.load(Ordering::Acquire);
            cadence.saw(i + 1, now_ms, done);
            match cursor::step(done, p.blocks, cur, &mut p.synced) {
                Step::Ready => {}
                Step::Late => late = true,
                Step::Skip { n, jump } => {
                    p.read += u64::from(n);
                    jumped |= jump;
                    if jump {
                        eprintln!("[cellAudio] jump: port {i} skipped {n} unfinished blocks");
                    } else {
                        eprintln!(
                            "[cellAudio] port {i}: first finished block {n} ahead of the cursor, moved there"
                        );
                    }
                }
            }
        }
        Supply {
            late: late && !other,
            unpaced: other || !put,
            jumped,
        }
    }

    /// One block of real time: the read index of each port filled by PUT moves on. A ring still
    /// entirely unread holds it, or the writer would overwrite the block about to play.
    pub fn tick(&mut self, filled: &Filled, mem: &impl Memory) -> Tick {
        let mut t = Tick::default();
        for (i, p) in running(&mut self.slots) {
            let f = &filled.0[i];
            if !f.seen.load(Ordering::Relaxed) {
                continue;
            }
            let unread = f.done.load(Ordering::Relaxed).count_ones();
            let (most, ahead) = t.waiting.get_or_insert((0, -1000));
            *most = unread.max(*most);
            if unread >= p.blocks {
                continue;
            }
            // Hold once at the threshold, then measure from there: holding again and again at
            // the same lag starves the game's refill loop.
            let finished = f.finished.load(Ordering::Relaxed);
            let lag = p
                .steps
                .wrapping_sub(finished.wrapping_sub(p.finished_base))
                .cast_signed();
            *ahead = lag.max(*ahead);
            if !(-32..HOLD_LAG).contains(&lag) {
                p.finished_base = finished.wrapping_sub(p.steps);
            }
            if lag >= HOLD_LAG {
                continue;
            }
            p.steps = p.steps.wrapping_add(1);
            t.steps += 1;
            p.published += 1;
            publish(mem, i, p);
        }
        t
    }

    /// Whether any port's last block held sound; forgets it.
    pub fn take_sound(&mut self) -> bool {
        self.slots
            .iter_mut()
            .flatten()
            .fold(false, |s, p| s | std::mem::take(&mut p.sound))
    }

    /// Holes of ports 0 and 1 since the last call (`AUDIO_RATE`).
    pub fn take_holes(&mut self) -> [u32; 2] {
        [0, 1].map(|i| {
            self.slots[i]
                .as_mut()
                .map_or(0, |p| std::mem::take(&mut p.holes))
        })
    }

    /// Port `i`'s ring as the `AUDIO_PEAK` map shows it: `#` for a block that holds data.
    pub fn ring_map(&self, mem: &impl Memory, i: usize) -> Option<String> {
        let p = self.slots[i].as_ref().filter(|p| p.running)?;
        let mut buf = [0u8; MAX_BLOCK_BYTES];
        let bytes = p.block_bytes();
        let ring: String = (0..p.blocks)
            .map(|b| {
                mem.read(ring_ea(i) + b * bytes, &mut buf[..bytes as usize]);
                if silent(&buf[..bytes as usize]) {
                    '.'
                } else {
                    '#'
                }
            })
            .collect();
        Some(format!(
            "port {i} ridx={} blk={} ring=[{ring}]",
            p.read,
            p.read % u64::from(p.blocks)
        ))
    }
}

/// The ring slot, not the running count: a game multiplies it by the block size as it is.
fn publish(mem: &impl Memory, i: usize, p: &Port) {
    mem.write64(ring_ea(i) + INDEX_AT, p.published % u64::from(p.blocks));
}

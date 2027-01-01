//! Geometry on a thread of its own.
//!
//! The render thread reads the title's commands and works out each draw's targets, pipeline,
//! textures and constants. What a draw's vertices need of the registers goes into a queue here, in
//! the order of the draws, and the geometry thread, which alone has the caches of [`Geometry`],
//! reads guest memory and gives the backend's thread the vertices and the draw. In the render
//! thread's own queue a turn stands where the draw belongs ([`crate::rsx::be_proxy::geom_turn`]).
//!
//! So this thread is the last to read what a title gave a draw, and the title must not be told that
//! the draw is done before it is through:
//!
//! - a report is an entry of the queue, written once the draws before it have been read;
//! - before anything else the title can see (`get`, a label, a reference, a flip) and before a write
//!   into guest memory of our own, the render thread waits: [`settle`].
//!
//! It is on by default on Windows with 8 hardware threads or more, where games were measured faster with it, and off
//! elsewhere. `RSX_GEOM_THREAD=1` turns it on, `0` off. With `2` the render thread waits after every draw, to
//! tell a fault of the order from another.

use std::cell::UnsafeCell;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use super::group::{Batch, Group, Immediate, Inline};
use super::guest::Live;
use super::{Config, Geometry};
use crate::clock;
use crate::rsx::be_proxy::ring::{Blob, Consumer, Producer, Rec, Shared};
use crate::rsx::be_proxy::{self, backend::Backend, backend::Enum};
use crate::rsx::dispatch::Rsx;
use crate::rsx::draw::diag::counts;
use crate::rsx::gcm;
use crate::rsx::tiling::ffi::TiledMem;
use crate::rsx::vertex_fetch::{Layout, NUM_ATTR};

/// Of it, no more than a frame's worth is ever waiting: a flip settles.
const QUEUE: u32 = 8 << 20;
/// More than any entry takes: a list this long goes in a block of its own.
const ENTRY: u64 = 2 << 20;

/// Whether geometry has its thread. Not where the write watch is the walker's alone.
pub fn wanted() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let able = !cfg!(any(target_os = "android", target_family = "wasm"));
        // The engine's tests have a backend with it, and ones without.
        able && (cfg!(test)
            || asked(
                std::env::var("RSX_GEOM_THREAD").ok().as_deref(),
                by_default(),
            ))
    })
}

/// What `RSX_GEOM_THREAD` says, or else `default`.
fn asked(said: Option<&str>, default: bool) -> bool {
    said.filter(|v| !v.is_empty())
        .map_or(default, |v| !v.starts_with('0'))
}

/// It takes half a core more, so not where cores are few.
fn by_default() -> bool {
    cfg!(windows) && std::thread::available_parallelism().is_ok_and(|n| n.get() >= 8)
}

mod op {
    pub const DRAW: u32 = 2;
    pub const REPORT: u32 = 3;
    pub const PRESENT: u32 = 4;
    pub const CLEAR: u32 = 5;
}

/// The registers besides an attribute's that say where vertices and indices are.
const PLACES: [u32; 7] = [
    0x1738, // the base of the arrays
    0x173C, // the base of the indices
    0x1FC0, // which arrays step by a modulo
    0x1DAC, // restarts
    0x1DB0, // the index that is one
    0x181C, // the index array
    0x1820, // its form
];
const FORMAT: u32 = 0x1740;
const OFFSET: u32 = 0x1680;
const VALUE: u32 = 0x1C00;

const fn at(register: u32) -> usize {
    register as usize >> 2
}

/// An attribute's registers.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Attribute {
    index: u32,
    format: u32,
    offset: u32,
    /// Whether its value was ever written.
    written: u32,
    value: [u32; 4],
}

impl Attribute {
    fn read(rsx: &Rsx, index: u32) -> Self {
        let value = at(VALUE + index * 16);
        Self {
            index,
            format: rsx.reg(FORMAT + index * 4),
            offset: rsx.reg(OFFSET + index * 4),
            written: u32::from(rsx.seen[value..value + 4].iter().any(|&n| n != 0)),
            value: std::array::from_fn(|i| rsx.regs[value + i]),
        }
    }

    fn write(&self, rsx: &mut Rsx) {
        rsx.regs[at(FORMAT + self.index * 4)] = self.format;
        rsx.regs[at(OFFSET + self.index * 4)] = self.offset;
        let value = at(VALUE + self.index * 16);
        rsx.regs[value..value + 4].copy_from_slice(&self.value);
        rsx.seen[value..value + 4].fill(self.written);
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Draw {
    topology: Enum,
    primitive: u32,
    triangles: u32,
    frame: u32,
    layout: Layout,
    places: [u32; PLACES.len()],
    /// The group has a stream in the FIFO, even an empty one.
    streamed: u32,
    attributes: Blob,
    arrays: Blob,
    indexed: Blob,
    immediate: Blob,
    stream: Blob,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Report {
    word: u32,
    dma: u32,
    /// [`clock::host_ns`] when the statistics want it, else 0.
    since: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Present {
    now_us: u64,
    frame: u32,
    draws: u32,
}

/// Any of the queue's plain values as bytes.
///
/// # Safety
/// `T` has no padding.
const unsafe fn bytes<T: Copy>(list: &[T]) -> &[u8] {
    // SAFETY: the caller's contract; as many bytes as the list has.
    unsafe { std::slice::from_raw_parts(list.as_ptr().cast(), size_of_val(list)) }
}

/// The payload `b` of `r` as the list it was made of.
///
/// # Safety
/// It was made of `T`s, which the queue's 16 byte alignment suits.
unsafe fn list<T: Copy>(r: &Rec, b: Blob) -> &[T] {
    let p = r.ptr(b);
    if p.is_null() {
        return &[];
    }
    // SAFETY: the caller's contract. A block of its own is of bytes, but as long as these are it
    // comes from the allocator's large ones, aligned to 16 or more.
    unsafe { std::slice::from_raw_parts(p.cast(), b.len() as usize / size_of::<T>()) }
}

/// The render thread's end of the queue.
struct Ahead(UnsafeCell<Option<Producer<'static>>>);

// SAFETY: only the render thread uses it, by the contract of the functions here.
unsafe impl Sync for Ahead {}

static AHEAD: Ahead = Ahead(UnsafeCell::new(None));

/// The queue, for as long as one push or wait.
///
/// # Safety
/// On the render thread, and not while another borrow lives.
#[inline]
unsafe fn queue<'a>() -> Option<&'a mut Producer<'static>> {
    // SAFETY: the caller's contract.
    unsafe { (*AHEAD.0.get()).as_mut() }
}

/// The backend's queue is about to be published, with turns for what is in this one.
fn publish() {
    // SAFETY: only the render thread publishes there, and never while it holds this queue.
    if let Some(q) = unsafe { queue() } {
        q.publish();
    }
}

/// Starts the thread for a backend that takes geometry from one; false when there is none. Later
/// calls find it running.
///
/// # Safety
/// On the render thread, which all of this module's functions but those of the statistics are for.
pub unsafe fn start(be: &Backend, config: Config, memory: fn() -> TiledMem) -> bool {
    if !be_proxy::takes_geometry(be) {
        return false;
    }
    // SAFETY: the caller's contract.
    if unsafe { queue() }.is_some() {
        return true;
    }
    let Some(shared) = Shared::new(QUEUE) else {
        return false;
    };
    let shared: &'static Shared = Box::leak(Box::new(shared));
    let (tx, rx) = shared.split();
    let run = move || {
        be_proxy::started("rsx geometry", c"rsx geometry");
        Thread {
            geometry: Geometry::new(config),
            // SAFETY: all zero is a value of it, as it is of the engine's before its start. Its
            // sinks stay unset: nothing here calls a method.
            rsx: unsafe { Box::new_zeroed().assume_init() },
            be: be_proxy::geometry_table(),
            memory,
        }
        .run(rx);
    };
    let started = std::thread::Builder::new()
        .name("rsx geometry".into())
        .spawn(run);
    if started.is_err() {
        eprintln!("[rsx engine] no thread for geometry: the render thread does it");
        return false;
    }
    eprintln!("[rsx engine] geometry has a thread of its own (RSX_GEOM_THREAD)");
    // SAFETY: the caller's contract.
    unsafe { *AHEAD.0.get() = Some(tx) };
    be_proxy::publish_first(publish);
    true
}

/// Room for an entry. The geometry thread may itself wait for the backend, which waits for turns
/// not yet published.
#[inline]
fn make_room() {
    // SAFETY (both): the render thread's, by the contract of the callers.
    if unsafe { queue() }.is_some_and(|q| q.room() < ENTRY) {
        be_proxy::publish();
    }
}

/// The group's draw, at this place of the backend's queue.
pub fn draw(
    rsx: &Rsx,
    group: &Group,
    layout: &Layout,
    primitive: u32,
    topology: Enum,
    triangles: bool,
    frame: u32,
) {
    make_room();
    // A stream has every enabled attribute in it, also those the program does not read.
    let mut attributes = [Attribute::default(); NUM_ATTR];
    let mut n = 0;
    let mut add = |index: u32| {
        attributes[n] = Attribute::read(rsx, index);
        n += 1;
    };
    if group.inline.is_some() {
        (0..NUM_ATTR as u32).for_each(&mut add);
    } else {
        let read = &layout.attrs[..usize::from(layout.count).min(NUM_ATTR)];
        read.iter().for_each(|&a| add(u32::from(a)));
    }
    // SAFETY: the dispatcher keeps an inline stream until the next BEGIN.
    let stream = group.inline.map_or(&[][..], |i| unsafe {
        std::slice::from_raw_parts(i.data, i.bytes as usize)
    });
    // SAFETY: the render thread's; none of the lists has padding.
    unsafe {
        let Some(q) = queue() else { return };
        q.push_with(
            op::DRAW,
            [
                bytes(&attributes[..n]),
                bytes(&group.arrays),
                bytes(&group.indexed),
                bytes(&group.immediate),
                stream,
            ],
            |[attributes, arrays, indexed, immediate, stream]| Draw {
                topology,
                primitive,
                triangles: u32::from(triangles),
                frame,
                layout: *layout,
                places: PLACES.map(|r| rsx.reg(r)),
                streamed: u32::from(group.inline.is_some()),
                attributes,
                arrays,
                indexed,
                immediate,
                stream,
            },
            false,
        );
    }
    be_proxy::geom_turn();
    static EACH: OnceLock<bool> = OnceLock::new();
    if *EACH.get_or_init(|| std::env::var("RSX_GEOM_THREAD").is_ok_and(|v| v.starts_with('2'))) {
        settle();
    }
}

/// The end of a frame, for [`Geometry::present`].
pub fn present(now_us: u64, frame: u32, draws: u32) {
    let body = Present {
        now_us,
        frame,
        draws,
    };
    turn(op::PRESENT, body);
}

/// Lets everything go that is kept.
pub fn clear() {
    turn(op::CLEAR, 0u32);
}

fn turn<T: Copy>(op: u32, body: T) {
    make_room();
    // SAFETY: the render thread's.
    if let Some(q) = unsafe { queue() } {
        q.push(op, body, false);
        be_proxy::geom_turn();
    }
}

/// A report, written once the draws before it have been read. False without a thread: the caller
/// writes it.
pub fn report(word: u32, dma: u32) -> bool {
    make_room();
    // SAFETY: the render thread's.
    let Some(q) = (unsafe { queue() }) else {
        return false;
    };
    let since = if counts::wanted() {
        clock::host_ns()
    } else {
        0
    };
    q.push(op::REPORT, Report { word, dma, since }, false);
    true
}

/// Waits until the geometry thread has read everything the draws so far name. Before the title
/// learns that they are done, and before guest memory is written over.
#[inline]
pub fn settle() {
    // SAFETY: the render thread's.
    if unsafe { queue() }.is_some_and(Producer::busy) {
        wait();
    }
}

#[cold]
fn wait() {
    // The geometry thread may be waiting for the backend, and that for turns.
    be_proxy::publish();
    let since = counts::wanted().then(clock::host_ns);
    // SAFETY: the render thread's.
    if let Some(q) = unsafe { queue() } {
        q.drained(be_proxy::spin_count());
    }
    if let Some(since) = since {
        SAID.waits.fetch_add(1, Relaxed);
        let took = clock::host_ns().saturating_sub(since);
        SAID.waited_ns.fetch_add(took, Relaxed);
    }
}

/// What the statistics say of the thread.
struct Said {
    waits: AtomicU64,
    waited_ns: AtomicU64,
    reports: AtomicU64,
    late_ns: AtomicU64,
    latest_ns: AtomicU64,
    draws: AtomicU64,
    busy_ns: AtomicU64,
    /// Bytes held, for whole draws and in blocks, at the last present.
    held: [AtomicU64; 2],
}

static SAID: Said = Said {
    waits: AtomicU64::new(0),
    waited_ns: AtomicU64::new(0),
    reports: AtomicU64::new(0),
    late_ns: AtomicU64::new(0),
    latest_ns: AtomicU64::new(0),
    draws: AtomicU64::new(0),
    busy_ns: AtomicU64::new(0),
    held: [const { AtomicU64::new(0) }; 2],
};

/// [`Geometry::held`] at the last present.
#[must_use]
pub fn held() -> (u64, u64) {
    let [whole, blocks] = SAID.held.each_ref().map(|v| v.load(Relaxed));
    (whole, blocks)
}

/// A line about the thread since the last.
pub fn statistics() {
    let take = |v: &AtomicU64| v.swap(0, Relaxed);
    let ms = |v: &AtomicU64| take(v) as f64 / 1e6;
    let (reports, late) = (take(&SAID.reports), take(&SAID.late_ns));
    eprintln!(
        "[rsx engine] geometry thread: {} draws, {:.1} ms at work; the render thread waited {} times, {:.1} ms; \
         {reports} reports written {:.1} us after their turn, {:.1} us at most",
        take(&SAID.draws),
        ms(&SAID.busy_ns),
        take(&SAID.waits),
        ms(&SAID.waited_ns),
        late as f64 / 1e3 / reports.max(1) as f64,
        take(&SAID.latest_ns) as f64 / 1e3,
    );
}

/// The geometry thread.
struct Thread {
    geometry: Geometry,
    /// The registers of the draw at hand that geometry reads. The others are not kept.
    rsx: Box<Rsx>,
    be: &'static Backend,
    memory: fn() -> TiledMem,
}

impl Thread {
    fn run(mut self, mut rx: Consumer<'static>) {
        let spin = be_proxy::spin_count();
        loop {
            let Some(r) = rx.peek() else {
                be_proxy::geom_publish();
                if rx.idle(spin) {
                    continue;
                }
                return;
            };
            let since = counts::wanted().then(clock::host_ns);
            self.entry(&r);
            if let Some(since) = since {
                let took = clock::host_ns().saturating_sub(since);
                SAID.busy_ns.fetch_add(took, Relaxed);
            }
            rx.advance(r);
        }
    }

    fn entry(&mut self, r: &Rec) {
        // SAFETY (every `body` below): each op's entry was pushed with the body type read.
        match r.op {
            op::DRAW => {
                let d: Draw = unsafe { r.body() };
                // SAFETY: a draw's entry.
                unsafe { self.draw(r, &d) };
                for b in [d.attributes, d.arrays, d.indexed, d.immediate, d.stream] {
                    b.free();
                }
                be_proxy::geom_end();
            }
            op::REPORT => {
                let a: Report = unsafe { r.body() };
                gcm::report_now(a.word, a.dma);
                if a.since != 0 {
                    let late = clock::host_ns().saturating_sub(a.since);
                    SAID.reports.fetch_add(1, Relaxed);
                    SAID.late_ns.fetch_add(late, Relaxed);
                    SAID.latest_ns.fetch_max(late, Relaxed);
                }
            }
            op::PRESENT => {
                let p: Present = unsafe { r.body() };
                (self.geometry).present(p.now_us, p.frame, p.draws, self.be);
                self.note_held();
                be_proxy::geom_end();
            }
            op::CLEAR => {
                self.geometry.clear(self.be);
                self.note_held();
                be_proxy::geom_end();
            }
            _ => {}
        }
    }

    fn note_held(&self) {
        let (whole, blocks) = self.geometry.held();
        SAID.held[0].store(whole, Relaxed);
        SAID.held[1].store(blocks, Relaxed);
    }

    /// # Safety
    /// `d` is the body of `r`.
    unsafe fn draw(&mut self, r: &Rec, d: &Draw) {
        // SAFETY (each list): made of the type it is read as.
        for a in unsafe { list::<Attribute>(r, d.attributes) } {
            a.write(&mut self.rsx);
        }
        for (&register, &v) in PLACES.iter().zip(&d.places) {
            self.rsx.regs[at(register)] = v;
        }
        let stream: &[u8] = unsafe { list(r, d.stream) };
        let group = &mut self.geometry.group;
        group.set(
            unsafe { list::<Batch>(r, d.arrays) },
            unsafe { list::<Batch>(r, d.indexed) },
            unsafe { list::<Immediate>(r, d.immediate) },
            (d.streamed != 0).then_some(Inline {
                data: stream.as_ptr(),
                bytes: stream.len() as u32,
            }),
        );
        let memory = (self.memory)();
        // SAFETY: the stream stays while the entry does, and the backend is the one there is.
        let drawn = unsafe {
            self.geometry.get(
                &self.rsx,
                &d.layout,
                d.primitive,
                d.triangles != 0,
                d.frame,
                &Live(&memory),
                self.be,
            )
        };
        if counts::wanted() {
            SAID.draws.fetch_add(1, Relaxed);
        }
        match drawn {
            // SAFETY: of this draw, and nothing has touched the geometry since.
            Ok(drawn) => unsafe {
                (self.geometry).issue(&drawn, self.be, d.topology, d.layout.stride);
            },
            Err(why) => counts::ended(why as usize),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rsx::draw::geometry::build::Indices;
    use crate::rsx::vertex_fetch::Regs;

    #[test]
    fn the_switch_goes_before_the_default() {
        for default in [false, true] {
            assert!(asked(Some("1"), default) && asked(Some("2"), default));
            assert!(!asked(Some("0"), default));
            assert_eq!(asked(None, default), default);
            assert_eq!(asked(Some(""), default), default);
        }
    }

    /// Everything the geometry reads of the registers is among those that go with a draw: after
    /// a trip through the queue's form the other file gives the same answers.
    #[test]
    fn a_draws_registers_arrive() {
        let mut from = crate::rsx::dispatch::tests::file();
        let mut n = 1u32;
        for r in PLACES {
            n = n.wrapping_mul(0x9E37_79B1) | 1;
            from.regs[at(r)] = n;
        }
        // Restart indices within 16 bits, of a 16-bit index array.
        (from.regs[at(0x1DB0)], from.regs[at(0x1820)]) = (0xFFFF, 0x11);
        for a in 0..NUM_ATTR as u32 {
            for (base, step) in [(FORMAT, 4), (OFFSET, 4)] {
                n = n.wrapping_mul(0x9E37_79B1) | 1;
                from.regs[at(base + a * step)] = n;
            }
            if a % 3 == 0 {
                from.regs[at(VALUE + a * 16)] = n;
                from.seen[at(VALUE + a * 16)] = 7;
            }
        }
        let mut to = crate::rsx::dispatch::tests::file();
        for a in 0..NUM_ATTR as u32 {
            Attribute::read(&from, a).write(&mut to);
        }
        for r in PLACES {
            to.regs[at(r)] = from.reg(r);
        }
        let (a, b) = (Regs::new(&from), Regs::new(&to));
        for i in 0..NUM_ATTR as u32 {
            assert_eq!(a.default_value(i), b.default_value(i), "value {i}");
        }
        assert_eq!(a.inline_layout(), b.inline_layout());
        let form = |r: &Rsx| format!("{:?}", Indices::new(r));
        assert_eq!(form(&from), form(&to));
        assert!(form(&from).contains("Some"), "restarts are on");
        let layout = Layout::new(0xFFFF);
        let key = |r| crate::rsx::draw::geometry::streams::Streams::new(r, &layout).key;
        assert_eq!(key(&from), key(&to));
    }
}

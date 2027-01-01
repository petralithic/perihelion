use super::*;
use std::cell::{Cell, RefCell};
use std::sync::MutexGuard;

const MB: usize = 1 << 20;

/// The driver and the batches of a test. There is one heap, so a test at a time.
pub struct Fake {
    _one: MutexGuard<'static, ()>,
    /// The chunks the driver still has.
    left: Cell<usize>,
    memory: RefCell<Vec<Vec<u8>>>,
    pub freed: Cell<usize>,
    pub oldest: Cell<u64>,
    /// Released while a batch read them.
    kept: RefCell<Vec<u32>>,
    reclaims: Cell<usize>,
}

impl Host for Fake {
    fn chunk(&self, bytes: u64) -> Option<Buffer> {
        self.left.set(self.left.get().checked_sub(1)?);
        let mut bytes = vec![0; bytes as usize];
        let b = Buffer {
            at: bytes.as_mut_ptr().cast(),
            ..Buffer::default()
        };
        self.memory.borrow_mut().push(bytes);
        Some(b)
    }

    fn free(&self, _: Buffer) {
        self.freed.set(self.freed.get() + 1);
    }

    fn oldest(&self) -> u64 {
        self.oldest.get()
    }

    fn reclaim(&self) {
        self.reclaims.set(self.reclaims.get() + 1);
        self.oldest.set(u64::MAX);
        for h in self.kept.take() {
            finish(self, h);
        }
    }

    fn spare(&self) {}
}

impl Fake {
    pub fn new(limit_mb: u64, chunks: usize) -> Self {
        static ONE: Mutex<()> = Mutex::new(());
        let fake = Self {
            _one: ONE.lock().unwrap_or_else(PoisonError::into_inner),
            left: Cell::new(chunks),
            memory: RefCell::default(),
            freed: Cell::new(0),
            oldest: Cell::new(1),
            kept: RefCell::default(),
            reclaims: Cell::new(0),
        };
        close(&fake);
        fake.freed.set(0);
        start(&fake, || limit_mb << 20);
        fake
    }

    fn upload(&self, bytes: usize) -> u32 {
        upload(self, &vec![1; bytes], &[])
    }

    fn release(&self, mesh: u32) {
        release(self, mesh, |h| {
            self.kept.borrow_mut().push(h);
            true
        });
    }

    fn backed() -> usize {
        with(|g| g.backed()).unwrap()
    }
}

fn next_frame() {
    FRAME.fetch_add(1, Ordering::Relaxed);
}

/// Drawn by a batch.
fn draw(mesh: u32, batch: u64) {
    with(|g| g.heap.touch(mesh, FRAME.load(Ordering::Relaxed), batch)).unwrap();
}

#[test]
fn a_mesh_is_where_its_draws_look() {
    let f = Fake::new(64, 4);
    let first = f.upload(100);
    let mesh = upload(&f, &[7; 20], &[1, 0, 0, 0, 2, 0, 0, 0]);
    assert!(is_live(first) && is_live(mesh));
    let (at, count) = ffi::indices(mesh);
    // SAFETY: a mapped mesh of two indices.
    let indices = unsafe { [at.read(), at.add(1).read()] };
    assert_eq!((count, indices), (2, [1, 2]));
    let block = with(|g| g.heap.lookup(mesh)).flatten().unwrap();
    assert_eq!(
        block.ioff - block.off,
        32,
        "after the vertices, at a multiple of 16"
    );
    let at = block.off as usize;
    assert_eq!(
        f.memory.borrow()[0][at..at + 21],
        [&[7; 20][..], &[0]].concat()
    );

    f.release(mesh);
    assert!(!is_live(mesh) && is_live(first));
    let (at, count) = ffi::indices(mesh);
    assert!(at.is_null());
    assert_eq!(count, 0);
}

#[test]
fn nothing_and_too_much_are_refused() {
    let f = Fake::new(64, 4);
    assert_eq!(f.upload(0), 0);
    assert_eq!(f.upload(CHUNK as usize + 1), 0);
    assert_ne!(f.upload(CHUNK as usize), 0);
    assert!(!is_live(0));
}

#[test]
fn no_memory_for_a_first_chunk_turns_it_off() {
    let f = Fake::new(64, 0);
    f.left.set(4);
    assert_eq!(f.upload(100), 0);
    assert_eq!(f.left.get(), 4, "it doesn't ask again");
}

#[test]
fn one_drawn_long_ago_gives_way() {
    let f = Fake::new(32, 2);
    let [old, new] = [(); 2].map(|()| {
        next_frame();
        f.upload(12 * MB)
    });
    next_frame();
    draw(old, 0);
    next_frame();
    let third = f.upload(12 * MB);
    assert!(is_live(third) && is_live(old));
    assert!(!is_live(new), "the one drawn before the other");
}

#[test]
fn the_frames_own_meshes_stay() {
    let f = Fake::new(32, 2);
    next_frame();
    let meshes = [(); 2].map(|()| f.upload(12 * MB));
    assert_eq!(f.upload(12 * MB), 0);
    assert!(meshes.iter().all(|&m| is_live(m)));
}

#[test]
fn one_a_batch_reads_gives_way_once_it_is_done() {
    let f = Fake::new(16, 1);
    next_frame();
    let mesh = f.upload(12 * MB);
    draw(mesh, 5);
    f.oldest.set(5);
    next_frame();
    let next = f.upload(12 * MB);
    assert_eq!(f.reclaims.get(), 1);
    assert!(is_live(next) && !is_live(mesh));
}

#[test]
fn a_released_mesh_keeps_its_room_while_a_batch_reads_it() {
    let f = Fake::new(16, 1);
    let mesh = f.upload(12 * MB);
    draw(mesh, 5);
    f.oldest.set(5);
    f.release(mesh);
    assert!(!is_live(mesh));
    assert_eq!(with(|g| g.mb()), Some(12));
    f.reclaim();
    assert_eq!(with(|g| g.mb()), Some(0));
    f.release(mesh);
    assert_eq!(with(|g| g.mb()), Some(0));
}

#[test]
fn a_driver_without_memory_is_not_asked_for_each_mesh() {
    let f = Fake::new(64, 1);
    next_frame();
    f.upload(12 * MB);
    assert_eq!(f.upload(12 * MB), 0);
    f.left.set(1);
    assert_eq!(f.upload(12 * MB), 0);
    assert_eq!(f.left.get(), 1);
    with(|g| g.reset(&f));
    assert!([(); 2].map(|()| f.upload(12 * MB)).iter().all(|&m| m != 0));
}

#[test]
fn one_empty_chunk_is_kept() {
    let f = Fake::new(64, 4);
    let meshes = [(); 3].map(|()| f.upload(12 * MB));
    assert_eq!(Fake::backed(), 3);
    f.release(meshes[1]);
    assert_eq!((Fake::backed(), f.freed.get()), (3, 0));
    f.release(meshes[2]);
    assert_eq!((Fake::backed(), f.freed.get()), (2, 1));
    assert_ne!(f.upload(12 * MB), 0);
    assert_eq!(Fake::backed(), 2);
}

#[test]
fn a_reset_forgets_every_mesh_and_keeps_a_chunk() {
    let f = Fake::new(64, 4);
    let meshes = [(); 3].map(|()| f.upload(12 * MB));
    with(|g| g.reset(&f));
    assert!(!meshes.iter().any(|&m| is_live(m)));
    assert_eq!((Fake::backed(), f.freed.get()), (1, 2));
    assert_ne!(f.upload(CHUNK as usize), 0);
    assert_eq!(Fake::backed(), 1);
    close(&f);
    assert_eq!(f.freed.get(), 3);
}

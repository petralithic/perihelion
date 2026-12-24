//! cellDaisy, SPURS's producer-consumer pipes (ported from ps3recomp's `libs/spurs/cellDaisy.c`).
//!
//! No SPU takes part: a pipe is a host ring of `depth` entries of `entrySize` bytes, and push
//! and pop copy whole entries from and to guest memory. The try forms behave as the plain ones,
//! since nothing ever blocks.
//!
//! Differences from the C, all fixes: the pipe handle and the attribute fields are big-endian in
//! guest memory (the C mixed host- and big-endian, and wrote the new handle through a host
//! address taken as a guest one), and a pipe with a zero entry size or a depth outside 1..=256
//! is refused instead of dividing by zero.

use std::sync::{Mutex, MutexGuard, PoisonError};

use super::guest;

const ERROR_INVALID_ARGUMENT: i32 = 0x8041_0B03_u32.cast_signed();
const ERROR_OUT_OF_MEMORY: i32 = 0x8041_0B04_u32.cast_signed();
const ERROR_QUEUE_FULL: i32 = 0x8041_0B05_u32.cast_signed();
const ERROR_QUEUE_EMPTY: i32 = 0x8041_0B06_u32.cast_signed();

const MAX_PIPES: usize = 32;
const MAX_DEPTH: u32 = 256;
/// `CellDaisyPipeAttribute`: direction, entrySize, depth, flags, reserved[4].
const ATTR_SIZE: usize = 32;

struct Pipe {
    entry: usize,
    depth: usize,
    head: usize,
    count: usize,
    ring: Vec<u8>,
}

impl Pipe {
    fn push(&mut self, data: &[u8]) -> Result<(), i32> {
        if self.count >= self.depth {
            return Err(ERROR_QUEUE_FULL);
        }
        let at = (self.head + self.count) % self.depth * self.entry;
        self.ring[at..at + self.entry].copy_from_slice(data);
        self.count += 1;
        Ok(())
    }

    fn pop(&mut self, out: &mut [u8]) -> Result<(), i32> {
        if self.count == 0 {
            return Err(ERROR_QUEUE_EMPTY);
        }
        let at = self.head * self.entry;
        out.copy_from_slice(&self.ring[at..at + self.entry]);
        self.head = (self.head + 1) % self.depth;
        self.count -= 1;
        Ok(())
    }
}

/// The pipe table; a handle is the slot index.
struct Pipes([Option<Pipe>; MAX_PIPES]);

impl Pipes {
    fn create(&mut self, entry: u32, depth: u32) -> Result<u32, i32> {
        if entry == 0 || depth == 0 || depth > MAX_DEPTH {
            return Err(ERROR_INVALID_ARGUMENT);
        }
        let slot = self
            .0
            .iter()
            .position(Option::is_none)
            .ok_or(ERROR_OUT_OF_MEMORY)?;
        let (entry, depth) = (entry as usize, depth as usize);
        let mut ring = Vec::new();
        ring.try_reserve_exact(entry * depth)
            .map_err(|_| ERROR_OUT_OF_MEMORY)?;
        ring.resize(entry * depth, 0);
        self.0[slot] = Some(Pipe {
            entry,
            depth,
            head: 0,
            count: 0,
            ring,
        });
        Ok(slot as u32)
    }

    fn get(&mut self, handle: u32) -> Result<&mut Pipe, i32> {
        self.0
            .get_mut(handle as usize)
            .and_then(Option::as_mut)
            .ok_or(ERROR_INVALID_ARGUMENT)
    }
}

static PIPES: Mutex<Pipes> = Mutex::new(Pipes([const { None }; MAX_PIPES]));

fn pipes() -> MutexGuard<'static, Pipes> {
    PIPES.lock().unwrap_or_else(PoisonError::into_inner)
}

const fn rc(r: Result<(), i32>) -> i32 {
    match r {
        Ok(()) => 0,
        Err(e) => e,
    }
}

/// The handle stored at guest `pipe`.
fn handle(pipe: u32) -> Result<u32, i32> {
    guest::ea(pipe)
        .map(guest::read32)
        .ok_or(ERROR_INVALID_ARGUMENT)
}

pub fn cellDaisyPipeAttributeInitialize(
    attr: u32,
    direction: u32,
    entry_size: u32,
    depth: u32,
) -> i32 {
    let Some(attr) = guest::ea(attr) else {
        return ERROR_INVALID_ARGUMENT;
    };
    if entry_size == 0 || depth == 0 || depth > MAX_DEPTH {
        return ERROR_INVALID_ARGUMENT;
    }
    let mut b = [0u8; ATTR_SIZE];
    b[0..4].copy_from_slice(&direction.to_be_bytes());
    b[4..8].copy_from_slice(&entry_size.to_be_bytes());
    b[8..12].copy_from_slice(&depth.to_be_bytes());
    guest::write(attr, &b);
    0
}

pub fn cellDaisyCreatePipe(
    _spurs: u32,
    pipe: u32,
    attr: u32,
    _buffer: u32,
    _buffer_size: u32,
) -> i32 {
    let (pipe, attr) = (guest::ea(pipe), guest::ea(attr));
    let (entry, depth) = attr.map_or((0, 0), |a| (guest::read32(a + 4), guest::read32(a + 8)));
    println!("[cellDaisy] CreatePipe(entrySize={entry}, depth={depth})");
    let (Some(pipe), Some(_)) = (pipe, attr) else {
        return ERROR_INVALID_ARGUMENT;
    };
    match pipes().create(entry, depth) {
        Ok(h) => {
            guest::write32(pipe, h);
            0
        }
        Err(e) => e,
    }
}

pub fn cellDaisyDestroyPipe(pipe: u32) -> i32 {
    rc(handle(pipe).and_then(|h| {
        let mut p = pipes();
        p.get(h)?;
        println!("[cellDaisy] DestroyPipe({h})");
        p.0[h as usize] = None;
        Ok(())
    }))
}

pub fn cellDaisyPipePush(pipe: u32, data: u32) -> i32 {
    rc((|| {
        let data = guest::ea(data).ok_or(ERROR_INVALID_ARGUMENT)?;
        let h = handle(pipe)?;
        let mut p = pipes();
        let pipe = p.get(h)?;
        let mut entry = vec![0u8; pipe.entry];
        guest::read(data, &mut entry);
        pipe.push(&entry)
    })())
}

pub fn cellDaisyPipeTryPush(pipe: u32, data: u32) -> i32 {
    cellDaisyPipePush(pipe, data)
}

pub fn cellDaisyPipePop(pipe: u32, data: u32) -> i32 {
    rc((|| {
        let data = guest::ea(data).ok_or(ERROR_INVALID_ARGUMENT)?;
        let h = handle(pipe)?;
        let mut p = pipes();
        let pipe = p.get(h)?;
        let mut entry = vec![0u8; pipe.entry];
        pipe.pop(&mut entry)?;
        guest::write(data, &entry);
        Ok(())
    })())
}

pub fn cellDaisyPipeTryPop(pipe: u32, data: u32) -> i32 {
    cellDaisyPipePop(pipe, data)
}

fn report(pipe: u32, count: u32, f: impl FnOnce(&Pipe) -> usize) -> i32 {
    rc((|| {
        let out = guest::ea(count).ok_or(ERROR_INVALID_ARGUMENT)?;
        let h = handle(pipe)?;
        let n = f(pipes().get(h)?);
        guest::write32(out, n as u32);
        Ok(())
    })())
}

pub fn cellDaisyPipeGetCount(pipe: u32, count: u32) -> i32 {
    report(pipe, count, |p| p.count)
}

pub fn cellDaisyPipeGetFreeCount(pipe: u32, count: u32) -> i32 {
    report(pipe, count, |p| p.depth - p.count)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn table() -> Pipes {
        Pipes([const { None }; MAX_PIPES])
    }

    #[test]
    fn fifo_order_full_and_empty() {
        let mut t = table();
        let h = t.create(4, 3).unwrap();
        let p = t.get(h).unwrap();
        for i in 0..3u32 {
            p.push(&i.to_be_bytes()).unwrap();
        }
        assert_eq!(p.push(&[9; 4]), Err(ERROR_QUEUE_FULL));
        let mut out = [0u8; 4];
        p.pop(&mut out).unwrap();
        assert_eq!(u32::from_be_bytes(out), 0);
        p.push(&7u32.to_be_bytes()).unwrap();
        for want in [1, 2, 7] {
            p.pop(&mut out).unwrap();
            assert_eq!(u32::from_be_bytes(out), want);
        }
        assert_eq!(p.pop(&mut out), Err(ERROR_QUEUE_EMPTY));
    }

    #[test]
    fn create_checks_and_slots() {
        let mut t = table();
        assert_eq!(t.create(0, 4), Err(ERROR_INVALID_ARGUMENT));
        assert_eq!(t.create(4, 0), Err(ERROR_INVALID_ARGUMENT));
        assert_eq!(t.create(4, 257), Err(ERROR_INVALID_ARGUMENT));
        for i in 0..MAX_PIPES as u32 {
            assert_eq!(t.create(16, 1), Ok(i));
        }
        assert_eq!(t.create(16, 1), Err(ERROR_OUT_OF_MEMORY));
        t.0[5] = None;
        assert_eq!(t.create(16, 1), Ok(5));
        assert!(t.get(99).is_err());
    }
}

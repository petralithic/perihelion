//! Getting the walker going again when it cannot take the next word.
//!
//! It goes to `put`, or to the start of an SPU's command buffer that ends there. Draws in between
//! are lost, a frame's worth. What a title waits for is not: references, label releases and flips
//! in the commands it skips are still carried out.

use std::sync::atomic::{AtomicU32, Ordering::Release, fence};

use super::iomap::PAGE;
use super::ring::{Markers, World, is_flip_marker};
use crate::lv2::cell::first;
use crate::rsx::walker::{Word, decode};

/// Further below `put`'s block than this, the walker had left the ring.
const NEAR: u32 = 0x10_0000;
/// NV406E.
const SET_REFERENCE: u32 = 0x50;
const SEMAPHORE_OFFSET: u32 = 0x64;
const SEMAPHORE_RELEASE: u32 = 0x6C;

/// What is carried out of the commands a resync skips.
pub trait Sink {
    fn reference(&mut self, value: u32);
    fn semaphore_offset(&mut self, offset: u32);
    /// An NV406E release at the offset set last.
    fn release(&mut self, value: u32);
    /// NV4097's semaphore context, offset and releases (0x1A4, 0x1D6C to 0x1D74).
    fn method(&mut self, method: u32, data: u32);
}

/// Where the walker was, and how far below `put` it last read.
#[derive(Clone, Copy)]
pub struct From {
    pub get: u32,
    pub last_ring: u32,
}

/// Carries out what may not be lost between `from` and `land`, the offset the walker goes to.
/// `block` is the start of `put`'s block when the walker took a JUMP to it lately.
pub fn sweep(
    w: &impl World,
    sink: &mut impl Sink,
    markers: &Markers,
    from: From,
    land: u32,
    block: Option<u32>,
) {
    let mut at = if from.get <= land {
        from.get
    } else {
        from.last_ring
    };
    // Far below the block, the walker left the ring through a JUMP into data, and between the two
    // lie megabytes of textures and old frames. A Crack in Time queued thousands of old references
    // that way, never got the releases at the head of `put`'s block, and stood still until its own
    // 40 s watchdog. The block's head is just what was skipped.
    if let Some(block) = block.filter(|&b| at < b && b - at > NEAR) {
        static LOGS: AtomicU32 = AtomicU32::new(0);
        if first(&LOGS, 8) {
            eprintln!(
                "[cellGcmSys] resync from 0x{at:08X}, outside the ring: sweeping put's block 0x{block:08X}..0x{land:08X} instead"
            );
        }
        at = block;
    }
    if at >= land {
        return;
    }
    let references = references(w, sink, markers, at, land);
    let labels = labels(w, sink, at, land);
    if references + labels != 0 {
        static LOGS: AtomicU32 = AtomicU32::new(0);
        if first(&LOGS, 8) {
            eprintln!(
                "[cellGcmSys] resync rescued {references} fence(s) and {labels} label write(s) from 0x{at:08X}..0x{land:08X}"
            );
        }
    }
}

/// Every word that sets a reference or marks a flip. Word by word, since the walker may have
/// stopped in the middle of a packet.
fn references(
    w: &impl World,
    sink: &mut impl Sink,
    markers: &Markers,
    from: u32,
    land: u32,
) -> u32 {
    let (mut io, mut n) = (from, 0);
    while land.saturating_sub(io) >= 8 {
        let Some(ea) = w.ea(io) else {
            // Nothing in this megabyte. `put` may be anything a title stored there.
            let Some(next) = (io | (PAGE - 1)).checked_add(1) else {
                break;
            };
            io = next;
            continue;
        };
        let word = w.r32(ea);
        // A flip nobody will reach would hold up every one after it.
        let flip = is_flip_marker(word) && markers.reach();
        if !flip
            && word >> 29 == 0
            && word & 0x1FFC == SET_REFERENCE
            && let Some(ea) = w.ea(io + 4)
        {
            sink.reference(w.r32(ea));
            n += 1;
        }
        io += 4;
    }
    n
}

/// The label releases, read as a command stream from its start up to the first word that is none.
/// inFAMOUS 2 waits for one from a block an SPU fills.
fn labels(w: &impl World, sink: &mut impl Sink, from: u32, land: u32) -> u32 {
    let (mut io, mut n) = (from, 0);
    while land.saturating_sub(io) >= 4 {
        let Some(ea) = w.ea(io) else { break };
        let word = w.r32(ea);
        if word == 0 || is_flip_marker(word) {
            io += 4;
            continue;
        }
        let (method, count, subch, incrementing) = match decode(word) {
            // A park: the title was to write over it.
            Word::Jump(to) if to == io => {
                io += 4;
                continue;
            }
            Word::Jump(to) if to > io && to < land => {
                io = to;
                continue;
            }
            // What it calls is lost, draws mostly. What comes after is not. Data often has a
            // CALL's low bits.
            Word::Call(to) if word >> 29 == 0 && w.ea(to).is_some() => {
                io += 4;
                continue;
            }
            Word::Methods {
                method,
                count,
                subch,
                incrementing,
            } => (method, count, subch, incrementing),
            _ => break,
        };
        let end = io + 4 + count * 4;
        if count == 0 || end > land {
            break;
        }
        if subch == 0 {
            for i in 0..count {
                let Some(ea) = w.ea(io + 4 + i * 4) else {
                    break;
                };
                let v = w.r32(ea);
                match if incrementing { method + i * 4 } else { method } {
                    SEMAPHORE_OFFSET => sink.semaphore_offset(v),
                    SEMAPHORE_RELEASE => {
                        fence(Release);
                        sink.release(v);
                        n += 1;
                    }
                    m @ (0x1A4 | 0x1D6C) => sink.method(m, v),
                    m @ (0x1D70 | 0x1D74) => {
                        sink.method(m, v);
                        n += 1;
                    }
                    _ => {}
                }
            }
        }
        io = end;
    }
    n
}

//! The engine with its backend and its geometry on threads of their own, as in a game: every draw
//! keeps its place among the clears, and has the vertices guest memory held at its time.

use super::*;
use crate::rsx::be_proxy::{rsx_be_proxy_sync, rsx_be_proxy_wrap};
use crate::rsx::draw::geometry::ahead;
use std::ffi::c_int;

/// What was uploaded, by handle: x of each vertex, and the elements.
type Held = BTreeMap<u32, (Vec<f32>, Vec<u32>)>;
static HELD: Mutex<Held> = Mutex::new(BTreeMap::new());

fn held() -> MutexGuard<'static, Held> {
    HELD.lock().unwrap_or_else(PoisonError::into_inner)
}

/// The built-in pair takes every attribute, four floats each.
const STRIDE: u32 = 256;
/// In guest memory a vertex is attribute 0 alone.
const VERTEX: u32 = 16;

/// x of the `n` vertices at `p`.
///
/// # Safety
/// They are there.
unsafe fn xs(p: *const c_void, n: u32) -> Vec<f32> {
    let at = |i: u32| {
        p.cast::<u8>()
            .wrapping_add((i * STRIDE) as usize)
            .cast::<f32>()
    };
    // SAFETY: the caller's contract.
    (0..n).map(|i| unsafe { at(i).read_unaligned() }).collect()
}

/// # Safety
/// `p` holds `n` elements, or is null.
unsafe fn list(p: *const u32, n: u32) -> Vec<u32> {
    let n = if p.is_null() { 0 } else { n as usize };
    // SAFETY: the caller's contract.
    (0..n)
        .map(|i| unsafe { p.add(i).read_unaligned() })
        .collect()
}

fn corners(xs: &[f32], n: u32, list: &[u32], base: c_int) {
    let at = |&i: &u32| xs[i.wrapping_add_signed(base) as usize];
    say(Call::Corners(if list.is_empty() {
        xs[..n as usize].to_vec()
    } else {
        list.iter().map(at).collect()
    }));
}

unsafe extern "C" fn upload(
    _: User,
    p: *const c_void,
    bytes: u32,
    elements: *const u32,
    n: u32,
) -> u32 {
    let i = gpu().make("geometry");
    // SAFETY: the engine's vertices and elements.
    let v = unsafe { (xs(p, bytes / STRIDE), list(elements, n / 4)) };
    held().insert(i, v);
    i
}
unsafe extern "C" fn geometry_release(_: User, i: u32) {
    gpu().release("geometry", i);
    held().remove(&i);
}
unsafe extern "C" fn plain(
    _: User,
    _: Enum,
    p: *const c_void,
    n: u32,
    stride: u32,
    elements: *const u32,
    count: u32,
) {
    assert_eq!(stride, STRIDE);
    // SAFETY: the engine's vertices and elements.
    let (xs, list) = unsafe { (xs(p, n), list(elements, count)) };
    corners(&xs, n, &list, 0);
}
unsafe extern "C" fn cached(_: User, _: Enum, i: u32, n: u32, stride: u32, count: u32) {
    assert_eq!(stride, STRIDE);
    let held = held();
    let (xs, list) = &held[&i];
    corners(xs, n, &list[..count as usize], 0);
}
unsafe extern "C" fn cached_vi(
    _: User,
    _: Enum,
    i: u32,
    n: u32,
    _: u32,
    elements: *const u32,
    count: u32,
    base: c_int,
) {
    // SAFETY: the engine's elements.
    let list = unsafe { list(elements, count) };
    corners(&held()[&i].0, n, &list, base);
}

/// x of the corners of triangle `slot` from now on.
fn put(slot: u32, x: f32) {
    let to = (&raw mut MEMORY).cast::<u8>();
    for corner in 0..3 {
        let vertex = [x + corner as f32, 0.0, 0.0, 1.0].map(|v: f32| v.to_bits().to_be_bytes());
        let at = VERTICES + (slot * 3 + corner) * VERTEX;
        // SAFETY: within the megabyte, which no one reads now: one test at a time, and the
        // geometry thread is done with what it was told.
        unsafe { to.add(at as usize).cast::<[[u8; 4]; 4]>().write(vertex) };
    }
}

#[test]
fn draws_keep_their_order_and_their_vertices() {
    const SLOTS: u32 = 7;
    let one = ONE.lock().unwrap_or_else(PoisonError::into_inner);
    let real = Backend {
        geom_upload: Some(upload),
        geom_release: Some(geometry_release),
        draw_cached: Some(cached),
        draw_cached_vi: Some(cached_vi),
        draw: Some(plain),
        ..recorder()
    };
    // SAFETY: the table stays. This is the only test with threads, so this one is their render
    // thread for good.
    let be = unsafe { rsx_be_proxy_wrap(Box::leak(Box::new(real))) };
    let e = Engine::start(one, be);
    rsx_draw_engine_set_display_buffer(3, 0, COLOUR, 1024, 256, 256);
    let mut want = Vec::new();
    for frame in 0..200u32 {
        // The title may write there once it has learned that the draws are done.
        ahead::settle();
        let x = |slot| (frame * 100 + slot * 10) as f32;
        (0..SLOTS).for_each(|slot| put(slot, x(slot)));
        for n in 0..frame % 60 {
            let slot = n * 3 % SLOTS;
            e.set(&[
                (0x1680, VERTICES + slot * 3 * VERTEX),
                (0x1808, 5),
                (0x1814, 2 << 24),
                (0x1808, 0),
            ]);
            want.push(Some([0.0, 1.0, 2.0].map(|c| x(slot) + c).to_vec()));
            if n % 5 == 4 {
                e.method(CLEAR, 0xF0);
                want.push(None);
            }
        }
        e.method(0xE944, 3);
    }
    ahead::settle();
    rsx_be_proxy_sync();
    let got: Vec<_> = said()
        .into_iter()
        .filter_map(|c| match c {
            Call::Corners(xs) => Some(Some(xs)),
            Call::Clear(..) => Some(None),
            _ => None,
        })
        .collect();
    let wrong = got.iter().zip(&want).position(|(a, b)| a != b);
    assert_eq!(wrong, None, "of {}", want.len());
    assert_eq!(got.len(), want.len());
    // With the engine all its geometry goes, too.
    drop(e);
    assert!(held().is_empty());
}

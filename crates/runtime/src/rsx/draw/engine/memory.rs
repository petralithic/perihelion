//! Guest memory as the draws read it, and what a call on the held images needs of the engine.

use std::ffi::c_void;
use std::ptr::null_mut;
use std::sync::atomic::{
    AtomicPtr, AtomicU32,
    Ordering::{Acquire, Relaxed, Release},
};

use super::scale;
use crate::rsx::be_proxy::backend::Backend;
use crate::rsx::draw::held::{Scales, World};
use crate::rsx::draw::watched::Watched;
use crate::rsx::gcm::MAP;
use crate::rsx::texture::argb_is_rgba;
use crate::rsx::tiling::ffi::TiledMem;

/// `rsx_vertex_guest_ptr_fn`: where `bytes` at `offset` of a location (0 the RSX's own memory, 1
/// main memory) start in the host's, or null.
pub type Reader = unsafe extern "C" fn(*mut c_void, u32, u32, u32) -> *const u8;

/// No texture, vertex array or target is larger: a length past it is a register that holds
/// something else.
const MOST: u32 = 256 << 20;

/// A replay's own memory in place of the game's: a [`Reader`], null for none, and its
/// `user`.
static READER: AtomicPtr<()> = AtomicPtr::new(null_mut());
static USER: AtomicPtr<c_void> = AtomicPtr::new(null_mut());

pub(super) fn set_reader(reader: Option<Reader>, user: *mut c_void) {
    USER.store(user, Relaxed);
    READER.store(reader.map_or(null_mut(), |f| f as *mut ()), Release);
}

/// `rsx_tiled_mem.ptr`.
unsafe extern "C" fn find(_: *mut c_void, location: u32, offset: u32, len: u32) -> *mut u8 {
    if len == 0 || len > MOST {
        return null_mut();
    }
    let reader = READER.load(Acquire);
    if !reader.is_null() {
        // SAFETY: `set_reader` stored a `Reader`, whose user is the one stored before it.
        return unsafe {
            let f = std::mem::transmute::<*mut (), Reader>(reader);
            f(USER.load(Relaxed), location, offset, len).cast_mut()
        };
    }
    let base = crate::vm::base();
    if base.is_null() {
        return null_mut();
    }
    // The located resolve takes the opposite sense: 1 is the RSX's own memory.
    let ea = MAP.resolve(location == 0, offset);
    let size = crate::vm::size();
    if ea == 0 || size != 0 && u64::from(ea) + u64::from(len) > u64::from(size) {
        return null_mut();
    }
    base.wrapping_add(ea as usize)
}

/// The game's memory, or the replay's.
pub(super) const fn guest() -> TiledMem {
    TiledMem::new(find)
}

/// What the held images need of the rest, as it is now.
pub(super) fn world<'a, 'm>(
    be: &'a Backend,
    mem: &'a mut Watched<'m>,
    frame: u32,
) -> World<'a, Watched<'m>> {
    World {
        be,
        mem,
        frame,
        scales: scales(),
        tight: scale::g_rsx_vram_tight.load(Relaxed) != 0,
        argb_as_rgba: argb_is_rgba(),
    }
}

pub(super) fn scales() -> Scales {
    let of = |a: &AtomicU32| f32::from_bits(a.load(Relaxed));
    Scales {
        scene: of(&scale::g_rsx_res_scale),
        x: of(&scale::g_rsx_res_scale_x),
        y: of(&scale::g_rsx_res_scale_y),
        shown: of(&scale::SHOWN),
        picture: [0, 1].map(|i| scale::PICTURE[i].load(Relaxed)),
        shadow: of(&scale::g_rsx_shadow_scale),
        depth_bytes: scale::g_rsx_depth_bpp.load(Relaxed),
    }
}

use std::cell::RefCell;
use std::ffi::c_void;

use super::ask::Ask;
use super::source::{Place, key, ordered, stored, unwritten};
use super::upload::{Quality, Staging, image};
use crate::rsx::be_proxy::backend::{Backend, Enum};
use crate::rsx::dispatch::ffi::Texture;
use crate::rsx::draw::geometry::guest::Host;
use crate::rsx::draw::geometry::streams::Range;
use crate::rsx::draw::texels::Extent;

const PAGE: usize = 1 << 20;
const MAIN: u32 = 1;

/// Main memory whose IO pages lie in the host's in any order, or nowhere.
struct Memory {
    bytes: Vec<u8>,
    pages: Vec<Option<usize>>,
    /// A tile that keeps every byte 64 away from where the RSX sees it, over all memory.
    tile: Option<u64>,
    /// Where in `bytes` something was written in epoch 2.
    written: Option<usize>,
}

impl Memory {
    fn new(pages: &[Option<usize>]) -> Self {
        let n = pages.iter().flatten().max().unwrap() + 1;
        Self {
            bytes: vec![0; n * PAGE],
            pages: pages.to_vec(),
            tile: None,
            written: None,
        }
    }
}

impl Host for Memory {
    fn ptr(&self, r: Range) -> Option<*const u8> {
        let page = (*self.pages.get(r.offset as usize / PAGE)?)?;
        let at = page * PAGE + r.offset as usize % PAGE;
        (r.location == MAIN && at + r.len as usize <= self.bytes.len())
            .then(|| self.bytes[at..].as_ptr())
    }
    fn tiled(&self, _: Range) -> bool {
        self.tile.is_some()
    }
    fn detile(&self, r: Range, out: &mut [u8]) {
        for (at, b) in (r.offset as usize..).zip(out) {
            *b = self.bytes[at ^ 64];
        }
    }
    fn stored(&self, r: Range) -> (Range, u64) {
        let Some(tile) = self.tile else { return (r, 0) };
        let first = r.offset & !127;
        let len = (r.offset + r.len).next_multiple_of(128) - first;
        let wide = Range {
            offset: first,
            len,
            ..r
        };
        (wide, tile)
    }
    fn arrangement(&self) -> u32 {
        0
    }
    fn epoch(&self) -> Option<u32> {
        Some(2)
    }
    fn written_since(&self, p: *const u8, len: u32, epoch: u32) -> bool {
        let first = p.addr() - self.bytes.as_ptr().addr();
        epoch < 2
            && self
                .written
                .is_some_and(|w| (first..first + len as usize).contains(&w))
    }
}

/// The bytes the C's hashes of `draw::hash`'s tests are of.
fn bytes(n: usize) -> Vec<u8> {
    (0..n as u32)
        .map(|i| (i.wrapping_mul(2_654_435_761) >> 13) as u8)
        .collect()
}

fn texture(format: u32, w: u32, h: u32) -> Texture {
    Texture {
        enabled: 1,
        location: MAIN,
        format,
        dimension: 2,
        mipmaps: 1,
        width: w,
        height: h,
        depth: 1,
        remap: 0xAAE4,
        ..Texture::default()
    }
}

fn ask(t: &Texture) -> Ask {
    Ask::fragment(t, true, true).unwrap()
}

fn key_of(mem: &Memory, t: &Texture) -> Option<u64> {
    let place = Place::of(mem, ask(t).id.range());
    key(mem, &place, &mut Vec::new())
}

/// Players' texture packs find their images by these. The values are the C's (`draw::hash`): the
/// first for hosts with AES in their baseline, the second for the rest.
#[test]
fn pack_keys_keep_their_values() {
    let pick = |aes, other| {
        if cfg!(all(target_arch = "aarch64", target_feature = "aes")) {
            aes
        } else {
            other
        }
    };
    let mut mem = Memory::new(&[Some(0)]);
    mem.bytes[..2500].copy_from_slice(&bytes(2500));
    let long = pick(0xBBF0_08B3_82AC_7018, 0x1A44_CFE4_725C_E13C);
    // 25 x 25 of four bytes, linear.
    assert_eq!(key_of(&mem, &texture(0xA5, 25, 25)), Some(long));
    // The bytes between the rows count.
    let pitched = Texture {
        pitch: 125,
        ..texture(0xA1, 100, 20)
    };
    assert_eq!(key_of(&mem, &pitched), Some(long));
    // Swizzled, 16 x 16 of four bytes.
    let k = pick(0x97A7_61DE_4C60_1858, 0x43F5_1A4D_66B3_9A11);
    assert_eq!(key_of(&mem, &texture(0x85, 16, 16)), Some(k));
    // Every level counts: 10 x 8 and 5 x 4 of a byte.
    let levels = Texture {
        mipmaps: 2,
        ..texture(0xA1, 10, 8)
    };
    let name = stored(&mem, ask(&levels).id.range(), &mut Vec::new())
        .unwrap()
        .len();
    assert_eq!(name, 100);
    assert_eq!(key_of(&mem, &levels), Some(0xE5B6_73AC_4D9F_2E02));
}

/// What a build of the C before the port (`f7fde68c`) gives for textures of so many bytes.
#[test]
fn pack_keys_are_those_of_the_c() {
    let same = |key| (key, key);
    let mut mem = Memory::new(&[Some(0)]);
    mem.bytes[..2500].copy_from_slice(&bytes(2500));
    for (n, (aes, other)) in [
        (1, same(0xDE6C_182B_4906_1C0C)),
        (31, same(0x6BC2_941A_5980_BF6B)),
        (255, same(0x98EF_8309_8997_69D1)),
        (256, (0xBEC2_8BB3_ED2D_C863, 0x9368_6D38_0B97_F4C5)),
        (257, (0x5A7D_89FA_A2CE_AFB5, 0x6B35_4178_139A_739A)),
        (300, (0x475E_1E6E_B95D_194F, 0x4024_3522_4E46_EE43)),
        (2048, (0x78C9_4453_8F9C_1917, 0xEA2E_D8E4_4E72_5BE6)),
    ] {
        let aes_here = cfg!(all(target_arch = "aarch64", target_feature = "aes"));
        let key = if aes_here { aes } else { other };
        assert_eq!(key_of(&mem, &texture(0xA1, n, 1)), Some(key), "{n} bytes");
    }
}

/// The C read straight on past the first page, into another texture.
#[test]
fn a_texture_across_io_pages_that_lie_apart() {
    let mut mem = Memory::new(&[Some(1), Some(0), Some(2)]);
    let b = bytes(2500);
    mem.bytes[2 * PAGE - 1000..][..1000].copy_from_slice(&b[..1000]);
    mem.bytes[..1500].copy_from_slice(&b[1000..]);
    let t = Texture {
        offset: PAGE as u32 - 1000,
        ..texture(0xA5, 25, 25)
    };
    let (r, mut room) = (ask(&t).id.range(), Vec::new());
    assert_eq!(ordered(&mem, r, &mut room), Some(&b[..]));
    let place = Place::of(&mem, r);
    assert!(unwritten(&mem, &place, 1));
    mem.written = Some(1499);
    assert!(!unwritten(&mem, &place, 1), "a write to the second page");
}

/// A texture's declared size may reach past what is mapped. It is still drawn, and keeps its key.
#[test]
fn a_texture_past_the_mapped_pages() {
    let mut mem = Memory::new(&[Some(0), None, Some(1)]);
    let b = bytes(2500);
    mem.bytes[PAGE - 1000..][..2500].copy_from_slice(&b);
    let t = Texture {
        offset: PAGE as u32 - 1000,
        ..texture(0xA5, 25, 25)
    };
    assert_eq!(
        stored(&mem, ask(&t).id.range(), &mut Vec::new()),
        Some(&b[..])
    );
}

/// The C asked the write watch about the range the RSX sees, not the bytes it is stored in.
#[test]
fn a_write_to_a_tiled_texture_is_seen_where_it_is_stored() {
    let mut mem = Memory::new(&[Some(0)]);
    mem.bytes[..2500].copy_from_slice(&bytes(2500));
    mem.tile = Some(1);
    // Rows 0 to 63 as the RSX sees them are stored from 64 on.
    let t = texture(0xA1, 64, 1);
    let r = ask(&t).id.range();
    assert_eq!(ordered(&mem, r, &mut Vec::new()), Some(&bytes(128)[64..]));
    let place = Place::of(&mem, r);
    assert_eq!(place.stored.len, 128);
    mem.written = Some(100);
    assert!(!unwritten(&mem, &place, 1));
    mem.tile = Some(3);
    assert_ne!(Place::of(&mem, r), place, "another tile, another picture");
}

#[test]
fn a_page_mapped_elsewhere_is_another_place() {
    let mut mem = Memory::new(&[Some(0), Some(1), Some(2)]);
    let r = Range {
        location: MAIN,
        offset: PAGE as u32 - 8,
        len: 16,
    };
    let place = Place::of(&mem, r);
    mem.pages[1] = Some(2);
    assert_ne!(Place::of(&mem, r), place);
}

/// In the C the first of two such units gave the other its image, in every frame.
#[test]
fn levels_and_slices_are_part_of_what_a_texture_is() {
    let flat = texture(0x85, 8, 8);
    let volume = Texture {
        dimension: 3,
        depth: 4,
        ..flat
    };
    let levels = Texture { mipmaps: 4, ..flat };
    assert_ne!(ask(&flat).id, ask(&volume).id);
    assert_ne!(ask(&flat).id, ask(&levels).id);
    // More levels than there are is all of them, but a pack is told what the registers say.
    let more = ask(&Texture { mipmaps: 9, ..flat });
    assert_eq!((more.id, more.levels), (ask(&levels).id, 9));
    // Without volumes in the backend it is its first slice.
    assert_eq!(
        Ask::fragment(&volume, true, false).unwrap().id,
        ask(&flat).id
    );
}

#[test]
fn stacked_and_signed_only_with_dynamic_modes() {
    let t = Texture {
        dimension: 3,
        depth: 4,
        mipmaps: 3,
        filter: 0xF << 28,
        ..texture(0xA5, 8, 8)
    };
    let id = ask(&t).id;
    assert_eq!((id.h, id.levels, id.extent), (32, 1, Extent::Flat));
    assert!(id.signed);
    let id = Ask::fragment(&t, false, true).unwrap().id;
    assert_eq!((id.h, id.extent, id.signed), (8, Extent::Volume(4), false));
    assert_eq!(Ask::fragment(&texture(0x85, 4097, 1), true, true), None);
    assert_eq!(Ask::fragment(&texture(0x85, 0, 1), true, true), None);
}

#[derive(Debug, PartialEq)]
enum Call {
    /// Format, width, height, depth or faces, levels, crossbar.
    Create([u32; 6]),
    /// Handle, face or slice, level, width, height, then the bytes.
    Upload([u32; 5], Vec<u8>),
}

type Calls = RefCell<Vec<Call>>;

fn log(user: *mut c_void, call: Call) {
    // SAFETY: `backend` set it to a live list.
    unsafe { &*user.cast::<Calls>() }.borrow_mut().push(call);
}

unsafe extern "C" fn create(
    user: *mut c_void,
    format: Enum,
    w: u32,
    h: u32,
    mips: u32,
    faces: u32,
    remap: u32,
    _: u32,
) -> u32 {
    log(
        user,
        Call::Create([format as u32, w, h, faces, mips, remap]),
    );
    7
}

unsafe extern "C" fn create_3d(
    user: *mut c_void,
    format: Enum,
    w: u32,
    h: u32,
    depth: u32,
    mips: u32,
    remap: u32,
    _: u32,
) -> u32 {
    log(
        user,
        Call::Create([format as u32, w, h, depth, mips, remap]),
    );
    8
}

unsafe extern "C" fn upload(
    user: *mut c_void,
    handle: u32,
    face: u32,
    mip: u32,
    w: u32,
    h: u32,
    src: *const c_void,
    row: u32,
    rows: u32,
) {
    // SAFETY: the uploader passes `rows` rows of `row` bytes.
    let b = unsafe { std::slice::from_raw_parts(src.cast::<u8>(), (row * rows) as usize) };
    log(user, Call::Upload([handle, face, mip, w, h], b.to_vec()));
}

unsafe extern "C" fn upload_3d(
    user: *mut c_void,
    handle: u32,
    z: u32,
    mip: u32,
    w: u32,
    h: u32,
    src: *const c_void,
    row: u32,
) {
    // SAFETY: as above, and the format is not compressed.
    unsafe { upload(user, handle, z, mip, w, h, src, row, h) };
}

fn uploaded(t: &Texture, src: &[u8], quality: Quality, into: Option<u32>) -> (u32, Vec<Call>) {
    let calls = Calls::default();
    let be = Backend {
        user: (&raw const calls).cast_mut().cast(),
        texture_create: Some(create),
        texture_upload: Some(upload),
        texture_create_3d: Some(create_3d),
        texture_upload_3d: Some(upload_3d),
        ..Backend::EMPTY
    };
    let id = ask(t).id;
    let src = &src[..id.range().len as usize];
    let handle = image(&be, &id, src, quality, into, &mut Staging::default()).unwrap();
    (handle, calls.into_inner())
}

#[test]
fn every_level_and_face_goes_up() {
    let src = bytes(1 << 12);
    let t = Texture {
        mipmaps: 2,
        ..texture(0xA1, 4, 2)
    };
    let (handle, calls) = uploaded(&t, &src, Quality::High, None);
    assert_eq!(handle, 7);
    let level = |face, mip, w, h, at: usize| {
        let n = (w * h) as usize;
        Call::Upload([7, face, mip, w, h], src[at..at + n].to_vec())
    };
    let made = Call::Create([1, 4, 2, 1, 2, 0xAAE4]);
    assert_eq!(calls, [made, level(0, 0, 4, 2, 0), level(0, 1, 2, 1, 8)]);
    // An image there already takes the new bytes.
    let (handle, calls) = uploaded(&t, &src, Quality::High, Some(7));
    assert_eq!((handle, calls.len()), (7, 2));
    // Faces start 128 bytes apart.
    let cube = Texture {
        cubemap: 1,
        ..texture(0xA1, 4, 4)
    };
    let (_, calls) = uploaded(&cube, &src, Quality::High, None);
    assert_eq!(calls[0], Call::Create([1, 4, 4, 6, 1, 0xAAE4]));
    for face in 0..6 {
        let at = face as usize * 128;
        assert_eq!(calls[1 + face as usize], level(face, 0, 4, 4, at));
    }
}

#[test]
fn a_volume_goes_up_slice_by_slice() {
    let src = bytes(1 << 10);
    let t = Texture {
        dimension: 3,
        depth: 3,
        mipmaps: 2,
        ..texture(0xA1, 2, 2)
    };
    let calls = Calls::default();
    let be = Backend {
        user: (&raw const calls).cast_mut().cast(),
        texture_create_3d: Some(create_3d),
        texture_upload_3d: Some(upload_3d),
        ..Backend::EMPTY
    };
    // Linear, so with the dynamic modes it would be stacked.
    let id = Ask::fragment(&t, false, true).unwrap().id;
    let src = &src[..id.range().len as usize];
    assert_eq!(src.len(), 13);
    let handle = image(
        &be,
        &id,
        src,
        Quality::Low,
        Some(5),
        &mut Staging::default(),
    );
    assert_eq!(handle, Some(8), "made anew");
    let slice = |z, mip, w, at: usize| {
        let n = (w * w) as usize;
        Call::Upload([8, z, mip, w, w], src[at..at + n].to_vec())
    };
    assert_eq!(
        calls.into_inner(),
        [
            Call::Create([1, 2, 2, 3, 2, 0xAAE4]),
            slice(0, 0, 2, 0),
            slice(1, 0, 2, 4),
            slice(2, 0, 2, 8),
            slice(0, 1, 1, 12),
        ]
    );
}

#[test]
fn signed_channels_are_stored_as_offset_binary() {
    let t = Texture {
        filter: 0xF << 28,
        ..texture(0xA5, 1, 1)
    };
    let (_, calls) = uploaded(&t, &[0x02, 0xFE, 0x7F, 0x80], Quality::High, None);
    let Call::Upload(_, b) = &calls[1] else {
        panic!("{calls:?}")
    };
    let mut b = b.clone();
    b.sort_unstable();
    assert_eq!(b, [0x00, 0x7E, 0x82, 0xFF]);
}

/// The C took "0" for low and did not know "2", which the options menu shows as low.
#[test]
fn quality_is_what_the_menu_says_and_the_device_affords() {
    let q = Quality::new;
    assert_eq!(
        [q(None, 0), q(Some("0"), 0), q(Some("high"), 0)],
        [Quality::High; 3]
    );
    assert_eq!([q(Some("1"), 0), q(None, 1)], [Quality::Medium; 2]);
    assert_eq!([q(Some("2"), 0), q(Some("low"), 1)], [Quality::Low; 2]);

    let src = vec![0; 1 << 18];
    let first = |w, h, mipmaps, quality| {
        let t = Texture {
            mipmaps,
            ..texture(0xA1, w, h)
        };
        match uploaded(&t, &src, quality, None).1[0] {
            Call::Create([_, w, h, _, levels, _]) => (w, h, levels),
            Call::Upload(..) => panic!("nothing made"),
        }
    };
    assert_eq!(first(256, 256, 9, Quality::Medium), (128, 128, 8));
    assert_eq!(first(256, 256, 9, Quality::Low), (64, 64, 7));
    assert_eq!(first(256, 128, 9, Quality::Medium), (256, 128, 9));
    assert_eq!(
        first(256, 256, 1, Quality::Low),
        (256, 256, 1),
        "one level stays"
    );
    assert_eq!(
        first(256, 256, 2, Quality::Low),
        (128, 128, 1),
        "the last one stays"
    );
}

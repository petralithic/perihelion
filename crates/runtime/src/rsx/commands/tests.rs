//! The register decoding, the label writes and the backend's callbacks. The first four tests
//! were C (`test_rsx_vp_run.c`, `test_rsx_transform_constants.c`,
//! `test_rsx_command_texture_offset.c`).

use super::*;

fn fresh() -> Box<State> {
    let mut s = State::boxed();
    s.reset();
    s
}

/// xorshift, for repeatable runs.
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 16) as u32
    }
    fn below(&mut self, n: u32) -> u32 {
        self.next() % n
    }
}

/// A run leaves the state as its words do one by one, or is refused with nothing done.
#[test]
fn a_run_is_its_words_one_by_one() {
    let (mut a, mut b) = (fresh(), fresh());
    let mut r = Rng(0x9E37_79B9_7F4A_7C15);
    let mut taken = 0;
    for i in 0..40_000 {
        if i % 7 == 0 {
            let load = r.below(1030);
            for s in [&mut a, &mut b] {
                s.apply(nv::PROGRAM_LOAD, load);
                s.apply(nv::CONSTANT_LOAD, load / 2);
                s.vertex_constants_dirty = 0;
                s.vp_dirty = 0;
            }
        }
        let base = [nv::PROGRAM, nv::CONSTANT, nv::CONSTANT_LOAD, 0x1EA0][r.below(4) as usize];
        let method = base + r.below(3) / 2 * 4 * r.below(34);
        let words: Vec<u32> = (0..=r.below(34)).map(|_| r.below(5)).collect();
        let be: Vec<[u8; 4]> = words.iter().map(|w| w.to_be_bytes()).collect();
        if a.vp_run(method, &be) {
            taken += 1;
            for (m, &w) in (method..).step_by(4).zip(&words) {
                assert_eq!(b.apply(m, w), Outcome::Done);
            }
        }
        assert!(*a == *b, "run {i} at 0x{method:X}, {} words", words.len());
    }
    assert!(taken > 5000, "{taken}");
}

#[test]
fn registers_past_the_constant_window_are_not_constants() {
    let mut s = fresh();
    s.apply(nv::CONSTANT_LOAD, 256);
    for m in [0x1FC0, 0x1FD8, 0x1FF0, 0x1FF4, 0x1FF8] {
        assert_eq!(s.apply(m, 0x81), Outcome::Done);
    }
    assert!(s.vertex_constants.as_flattened().iter().all(|&c| c == 0.0));
    let masks = (
        s.frequency_divider_op,
        s.vertex_attrib_input_mask,
        s.transform_branch_bits,
    );
    assert_eq!(masks, (0x81, 0x81, 0x81));
    s.apply(nv::CONSTANT + 31 * 4, 2.5f32.to_bits());
    assert_eq!(s.vertex_constants[263][3], 2.5);
    assert_eq!((s.vertex_constants_lo, s.vertex_constants_hi), (263, 263));
}

#[test]
fn a_texture_offset_is_31_bits() {
    let mut s = fresh();
    s.apply(0x1A00 + 2 * 0x20, 0x82A2_2900);
    s.apply(0x0900 + 0x20, 0x8010_0000);
    assert_eq!(s.textures[2].offset, 0x02A2_2900);
    assert_eq!(s.vertex_textures[1].offset, 0x10_0000);
    // A vertex unit has its pitch where a fragment unit has its crossbar.
    s.apply(0x0910, 0x40);
    s.apply(0x1A10, 0x50);
    assert_eq!(
        (s.vertex_textures[0].control3, s.vertex_textures[0].control1),
        (0x40, 0)
    );
    assert_eq!((s.textures[0].control3, s.textures[0].control1), (0, 0x50));
}

#[test]
fn only_a_word_that_differs_changes_the_program() {
    let mut s = fresh();
    s.apply(nv::PROGRAM_LOAD, 0);
    s.apply(nv::PROGRAM, 7);
    assert_eq!((s.vp_dirty, s.vp_ucode_bytes), (1, 4));
    s.vp_dirty = 0;
    s.apply(nv::PROGRAM_LOAD, 0);
    s.apply(nv::PROGRAM, 7);
    assert_eq!(s.vp_dirty, 0);
    s.apply(nv::PROGRAM_LOAD, 0);
    s.apply(nv::PROGRAM, 8);
    assert_eq!(s.vp_dirty, 1);
}

/// In the C the load slots wrapped: instruction 2^28 was instruction 0, and word 4 of an upload
/// to constant 2^32 - 1 was constant 0.
#[test]
fn load_slots_past_the_end_reach_nothing() {
    let mut s = fresh();
    for run in [false, true] {
        s.apply(nv::PROGRAM_LOAD, 1 << 28);
        s.apply(nv::CONSTANT_LOAD, u32::MAX);
        if run {
            assert!(s.vp_run(nv::PROGRAM, &[[1; 4]; 8]));
            assert!(s.vp_run(nv::CONSTANT, &[[1; 4]; 8]));
        } else {
            s.apply(nv::PROGRAM, 0x0101_0101);
            s.apply(nv::CONSTANT + 16, 0x0101_0101);
        }
        assert_eq!((s.vp_ucode_bytes, s.vertex_constants_dirty), (0, 0));
        assert!(s.vp_ucode.iter().all(|&b| b == 0));
        assert_eq!(s.vertex_constants[0], [0.0; 4]);
    }
}

#[test]
fn begin_opens_an_epoch_and_draws_unpack() {
    let mut s = fresh();
    assert_eq!(s.apply(0x1808, 5), Outcome::Begin);
    assert_eq!((s.primitive_type, s.in_begin_end, s.begin_epoch), (5, 1, 1));
    let want = |first, count| {
        (
            Outcome::Draw { first, count },
            Outcome::DrawIndexed { first, count },
        )
    };
    let got = (
        s.apply(nv::DRAW_ARRAYS, 0xFF00_0010),
        s.apply(nv::DRAW_INDEX_ARRAY, 0xFF00_0010),
    );
    assert_eq!(got, want(16, 256));
    assert_eq!(s.apply(0x1808, 0), Outcome::Done);
    assert_eq!((s.primitive_type, s.in_begin_end, s.begin_epoch), (5, 0, 1));
}

#[test]
fn releases_go_where_the_context_says() {
    guest::reset();
    let (c, reference) = (Channel::new(), AtomicU32::new(0));
    let run = |m, v| assert!(c.run(m, v, &reference));
    run(nv::SEMAPHORE_OFFSET, 0x410);
    // Bytes 0 and 2 swap for the back end only.
    run(nv::BACK_END_RELEASE, 0x1122_3344);
    assert_eq!(guest::r32(0x1410), 0x1144_3322);
    run(nv::TEXTURE_READ_RELEASE, 0x1122_3344);
    assert_eq!(guest::r32(0x1410), 0x1122_3344);
    run(nv::CONTEXT_DMA_SEMAPHORE, HOST_BUFFER);
    run(nv::TEXTURE_READ_RELEASE, 5);
    assert_eq!((guest::r32(0x1410), guest::r32(0x4410)), (0x1122_3344, 5));
    // An offset that is not mapped writes nothing and wakes nobody.
    run(nv::SEMAPHORE_OFFSET, 0x5000_0000);
    run(nv::TEXTURE_READ_RELEASE, 6);
    assert_eq!(gcm::WOKEN.take(), [0x4410]);
    run(nv::SET_REFERENCE, 9);
    assert_eq!(reference.load(Ordering::Relaxed), 9);
    assert!(!c.run(0x1D7C, 0, &reference));
}

#[test]
fn a_notify_writes_the_time_and_a_zero() {
    guest::reset();
    let (c, reference) = (Channel::new(), AtomicU32::new(0));
    guest::w64(0x8008, 1);
    c.run(nv::NOTIFY, 0, &reference);
    assert_eq!(guest::r64(0x8000), 0, "no notify context");
    c.run(nv::CONTEXT_DMA_NOTIFIES, 0x6660_420F, &reference);
    c.run(nv::NOTIFY, 0, &reference);
    assert_eq!(guest::r64(0x8000), 0x1_0000_0001 * 1_000_000);
    assert_eq!(guest::r64(0x8008), 0);
    c.run(nv::CONTEXT_DMA_NOTIFIES, 0x6660_420D, &reference);
    c.run(nv::NOTIFY, 0, &reference);
    assert_ne!(guest::r64(0x8080), 0, "slot 2");
}

/// The backend gets each changed group once, may read the state through the pointer it kept, and
/// the flags are clear afterwards.
#[test]
fn a_backend_gets_what_changed() {
    use super::ffi::{Backend, rsx_process_method, rsx_set_backend};
    use std::ffi::c_void;
    #[derive(Default)]
    struct Seen {
        kept: Option<*const State>,
        calls: Vec<String>,
    }
    unsafe extern "C" fn target(u: *mut c_void, s: *const State) {
        let u = unsafe { &mut *u.cast::<Seen>() };
        u.kept = Some(s);
        u.calls.push("target".into());
    }
    unsafe extern "C" fn bind(u: *mut c_void, unit: u32, t: *const crate::rsx::state::Texture) {
        let (u, t) = unsafe { (&mut *u.cast::<Seen>(), &*t) };
        u.calls.push(format!("texture {unit} {:X}", t.offset));
    }
    unsafe extern "C" fn draw(u: *mut c_void, prim: u32, first: u32, count: u32) {
        let u = unsafe { &mut *u.cast::<Seen>() };
        let format = unsafe { (*u.kept.unwrap()).surface_format };
        u.calls
            .push(format!("draw {prim} {first} {count} on {format:X}"));
    }
    unsafe extern "C" fn clear(u: *mut c_void, mask: u32, color: u32, depth: f32, stencil: u8) {
        let u = unsafe { &mut *u.cast::<Seen>() };
        u.calls
            .push(format!("clear {mask:X} {color:X} {depth} {stencil:X}"));
    }
    let mut seen = Seen::default();
    // SAFETY: null is a valid value of every field.
    let mut b: Backend = unsafe { std::mem::zeroed() };
    b.userdata = (&raw mut seen).cast();
    b.set_render_target = Some(target);
    b.bind_texture = Some(bind);
    b.draw_arrays = Some(draw);
    b.clear = Some(clear);
    rsx_set_backend(&raw mut b);
    let s = Box::into_raw(fresh());
    let methods = [
        (0x0208, 0x148),
        (0x1A00 + 3 * 0x20, 0x1000),
        (0x1808, 5),
        (0x1814, 0x0200_0000),
        (0x1808, 0),
        (0x1808, 6),
        (0x1D8C, 0xFFFF_FF07),
        (0x1D90, 0xAABB),
        (0x1D94, 0xF3),
    ];
    for (m, v) in methods {
        assert_eq!(unsafe { rsx_process_method(s, m, v) }, 0);
    }
    assert_eq!(unsafe { rsx_process_method(s, 0x1FE0, 0) }, -1);
    rsx_set_backend(std::ptr::null_mut());
    let s = unsafe { Box::from_raw(s) };
    assert_eq!(
        (s.surface_dirty, s.texture_dirty, s.textures[3].dirty),
        (0, 0, 0)
    );
    assert_eq!(
        seen.calls,
        [
            "target",
            "texture 3 1000",
            "draw 5 0 3 on 148",
            "clear F3 AABB 1 7"
        ]
    );
}

/// With the draw engine on, `cellGcmSys.c` sends only the methods of its
/// `gcm_legacy_method_has_effect`. They have to be the ones [`Channel`] carries out: one missing
/// there is a label the title waits on for good. (`apply` can touch only the state.)
#[test]
fn the_walker_sends_every_method_with_an_effect() {
    guest::reset();
    let (c, reference) = (Channel::new(), AtomicU32::new(0));
    for m in (0..0x2000).step_by(4) {
        assert_eq!(c.run(m, 0, &reference), has_effect(m), "0x{m:04X}");
    }
}

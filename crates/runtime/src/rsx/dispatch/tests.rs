use super::ffi::*;
use super::*;
use std::cell::RefCell;

/// A zeroed, initialised dispatcher on the heap (180 KB) with the recording sink.
pub(in crate::rsx) fn file() -> Box<Rsx> {
    let mut b = Box::<Rsx>::new_uninit();
    // SAFETY: init writes the whole struct.
    unsafe {
        Rsx::init(b.as_mut_ptr(), Some(&SINK));
        b.assume_init()
    }
}

// What the sink got, per test thread.
thread_local!(static EVENTS: RefCell<Vec<String>> = const { RefCell::new(Vec::new()) });

fn ev(s: String) {
    EVENTS.with_borrow_mut(|e| e.push(s));
}

unsafe extern "C" fn clear(_: *mut c_void, _: *const Rsx, m: u32) {
    ev(format!("clear {m:x}"));
}
unsafe extern "C" fn begin(_: *mut c_void, _: *const Rsx, p: u32) {
    ev(format!("begin {p}"));
}
unsafe extern "C" fn end(_: *mut c_void, r: *const Rsx) {
    // SAFETY: the dispatcher calling.
    let r = unsafe { &*r };
    ev(format!("end fmt0 {:x}", r.reg(M_VTXFMT)));
}
unsafe extern "C" fn arrays(_: *mut c_void, _: *const Rsx, f: u32, n: u32) {
    ev(format!("arrays {f} {n}"));
}
unsafe extern "C" fn indexed(_: *mut c_void, _: *const Rsx, f: u32, n: u32) {
    ev(format!("indexed {f} {n}"));
}
unsafe extern "C" fn inline(_: *mut c_void, _: *const Rsx, d: *const u8, n: u32) {
    // SAFETY: `n` bytes of stream.
    let s = unsafe { std::slice::from_raw_parts(d, n as usize) };
    ev(format!("inline {s:02x?}"));
}
unsafe extern "C" fn flip(_: *mut c_void, _: *const Rsx, a: u32) {
    ev(format!("flip {a}"));
}

const SINK: Sink = Sink {
    user: std::ptr::null_mut(),
    clear: Some(clear),
    begin: Some(begin),
    end: Some(end),
    draw_arrays: Some(arrays),
    draw_index_array: Some(indexed),
    inline_array: Some(inline),
    flip: Some(flip),
    immediate_vertex: None,
};

fn w(v: u32) -> [u8; 4] {
    v.to_be_bytes()
}

#[test]
fn init_seeds_the_reset_values() {
    let f = file();
    assert_eq!(f.reg(M_COLOR_MASK), 0x0101_0101);
    assert_eq!(f.reg(M_FRONT_FACE), 0x0901);
    assert_eq!(f.reg(M_CLEAR_DEPTH_VALUE), ZSTENCIL_CLEAR_RESET);
    assert_eq!(f.reg(M_ZMIN_MAX_CONTROL), 1);
    assert_eq!(f.reg(M_ALPHA_FUNC_FUNC), 0x0207);
    assert_eq!((f.state_gen, f.seen[0x0324 >> 2]), (0, 0));
}

#[test]
fn classes_and_constants() {
    let all = |c, ms: &[u32]| ms.iter().all(|&m| class_of(m) == c);
    assert!(all(
        Class::Texture,
        &[0x1A00, 0x1A1C, 0x1BFC, 0x1840, 0x187C]
    ));
    assert!(all(Class::VertexTexture, &[0x0900, 0x097C]));
    assert!(all(Class::Plain, &[0x0980, 0x1740, 0x1EA0, 0x0208]));
    let geometry = [
        0x1680, 0x16BC, 0x1738, 0x173C, 0x181C, 0x1820, 0x1C08, 0x1E98, 0x1E9C, 0x1EFC,
    ];
    assert!(all(Class::Geometry, &geometry));
    assert!(all(Class::Draw, &[0x1808, 0x1814, 0x1824]));
    assert!(all(Class::Slow, &[0x1508, 0x1C0C, 0x1D94]));

    let mut f = file();
    // Unit 1: two new words (two bumps), the offset again unchanged (none), then a new one.
    f.methods(0x1A20, &[w(5), w(7)], true);
    f.methods(0x1A20, &[w(5)], false);
    f.methods(0x1A20, &[w(6)], false);
    assert_eq!((f.tex_gen[1], f.tex_gen_all), (3, 3));
    assert_eq!((f.regs[0x1A24 >> 2], f.seen[0x1A20 >> 2]), (7, 3));
    // Constants: id 3, a burst from word 2 that crosses into constant 4.
    f.methods(0x1EFC, &[w(3)], false);
    f.methods(0x1F00 + 2 * 4, &[w(0x11), w(0x22), w(0x33)], true);
    assert_eq!(f.constants[3][2..], [0x11, 0x22]);
    assert_eq!(f.constants[4][0], 0x33);
    assert_eq!((f.const_dirty_lo.get(), f.const_dirty_hi.get()), (3, 5));
    // One word through the single path lands the same way.
    f.method(0x1F00 + 4 * 4, 0x44);
    assert_eq!(f.constants[4][0], 0x44);
    assert_eq!((f.const_dirty_lo.get(), f.const_dirty_hi.get()), (3, 5));
}

#[test]
fn state_generation() {
    let mut f = file();
    f.methods(0x0208, &[w(5)], false);
    f.methods(0x0208, &[w(5)], false);
    assert_eq!(f.state_gen, 1);
    // Geometry, texture and constant-window words leave it alone.
    f.methods(0x1680, &[w(1), w(2)], true);
    f.methods(0x181C, &[w(9)], false);
    f.methods(0x1A00, &[w(3)], false);
    f.methods(0x1EFC, &[w(4)], false);
    f.methods(0x1F00, &[w(4)], false);
    f.method(0x1D94, 3);
    // What draws read anew: the fragment program, the blend constant and GET_REPORT.
    f.methods(0x08E4, &[w(0x101)], false);
    f.methods(0x031C, &[w(5)], false);
    f.method(0x1800, 0x0100_0010);
    assert_eq!(f.state_gen, 1);
    f.methods(0x1740, &[w(0x22)], false);
    f.method(0x0204, 9);
    assert_eq!(f.state_gen, 3);
    EVENTS.take();
}

#[test]
fn program_upload() {
    assert!([0x0B80, 0x0BFC].map(class_of) == [Class::VpInst; 2]);
    assert_eq!(class_of(0x0C00), Class::Plain);
    let mut f = file();
    let load = (M_VP_UPLOAD_FROM_ID >> 2) as usize;
    f.methods(M_VP_UPLOAD_FROM_ID, &[w(2)], false);
    let words: Vec<[u8; 4]> = (1..=8).map(w).collect();
    f.methods(M_VP_UPLOAD_INST, &words, true);
    assert_eq!(f.vp[8..16], [1, 2, 3, 4, 5, 6, 7, 8]);
    assert_eq!((f.regs[load], f.vp_gen), (4, 8));
    assert_eq!((f.regs[0x0B9C >> 2], f.seen[0x0B80 >> 2]), (8, 1));
    f.methods(M_VP_UPLOAD_FROM_ID, &[w(2)], false);
    f.methods(M_VP_UPLOAD_INST, &words[..4], true);
    assert_eq!((f.vp_gen, f.regs[load]), (8, 3));
    // The single path: lane 3 moves the pointer.
    for (k, v) in (0..4).zip([9, 10, 11, 12]) {
        f.method(M_VP_UPLOAD_INST + k * 4, v);
    }
    assert_eq!((&f.vp[12..16], f.regs[load]), (&[9, 10, 11, 12][..], 4));
}

#[test]
fn draws_and_inline_stream() {
    let mut f = file();
    EVENTS.take();
    f.method(M_CLEAR_BUFFERS, 0xF3);
    f.method(M_VERTEX_BEGIN_END, 5);
    f.method(M_VB_VERTEX_BATCH, (2 << 24) | 10);
    f.method(M_VB_INDEX_BATCH, 7);
    f.methods(M_INLINE_ARRAY, &[w(0x0102_0304), w(0x0506_0708)], false);
    f.method(M_VERTEX_BEGIN_END, 0);
    f.method(M_GCM_DRIVER_FLIP, 1);
    assert_eq!(
        EVENTS.take(),
        [
            "clear f3",
            "begin 5",
            "arrays 10 3",
            "indexed 7 1",
            "inline [01, 02, 03, 04, 05, 06, 07, 08]",
            "end fmt0 0",
            "flip 1",
        ]
    );
    assert_eq!((f.in_begin_end, f.inline_len), (0, 0));
}

#[test]
fn immediate_vertices_become_an_inline_stream() {
    let mut f = file();
    EVENTS.take();
    f.method(M_VP_ATTRIB_EN, 0b101);
    f.method(M_VERTEX_BEGIN_END, 7);
    // Attribute 2 as DATA4UB (255, 0, 0, 255), then a DATA2S position (3, -1).
    f.method(0x1948, 0xFF00_00FF);
    f.method(0x1900, 0xFFFF_0003);
    f.method(M_VERTEX_BEGIN_END, 0);
    let be = |v: f32| v.to_bits().to_be_bytes();
    let mut want = Vec::new();
    for v in [3.0, -1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0] {
        want.extend(be(v));
    }
    assert_eq!(
        EVENTS.take(),
        [
            "begin 7".to_string(),
            format!("inline {want:02x?}"),
            // Float4 at a 32-byte stride for this one draw...
            format!("end fmt0 {:x}", 2 | (4 << 4) | (32 << 8)),
        ]
    );
    // ...and the title's formats after it.
    assert_eq!(f.reg(M_VTXFMT), 0);
}

#[test]
fn inline_stream_past_the_cap_is_dropped_whole() {
    let mut f = file();
    EVENTS.take();
    f.method(M_VERTEX_BEGIN_END, 5);
    f.inline_len = INLINE_MAX - 2;
    f.inline_cap = 0;
    // A reserve past the cap drops the stream without allocating.
    f.method(M_INLINE_ARRAY, 1);
    f.method(M_INLINE_ARRAY, 2);
    assert_eq!(
        (f.inline_dropped, f.inline_len, f.inline_overflow),
        (1, 0, 1)
    );
    f.method(M_VERTEX_BEGIN_END, 0);
    assert_eq!(EVENTS.take(), ["begin 5", "end fmt0 0"]);
}

#[test]
fn vertex_data_variants_fold_into_the_defaults() {
    let mut f = file();
    assert_eq!(f.vertex_default(3), [0.0, 0.0, 0.0, 1.0]);
    f.method(0x1E40 + 3 * 4, 2.5f32.to_bits()); // DATA1F
    assert_eq!(f.vertex_default(3), [2.5, 0.0, 0.0, 1.0]);
    f.method(0x1880 + 4 * 8 + 4, 7.0f32.to_bits()); // DATA2F y of attr 4
    f.method(0x1880 + 4 * 8, 6.0f32.to_bits()); // x
    assert_eq!(f.vertex_default(4), [6.0, 7.0, 0.0, 1.0]);
    f.method(0x0A80 + 5 * 8, 0x8001_7FFF); // SCALED4S x, y of attr 5
    let d = f.vertex_default(5);
    assert_eq!((d[0], d[1]), (1.0, -1.0));
    f.method(0x1500 + 6 * 16 + 8, 9.0f32.to_bits()); // DATA3F z only
    assert_eq!(f.vertex_default(6), [0.0, 0.0, 9.0, 0.0]);
    // Folded components count as written, zeros included.
    assert_eq!(f.seen[(0x1C00 + 3 * 16 + 4) >> 2], 1);
}

#[test]
fn methods_past_the_file_are_dropped() {
    let mut f = file();
    let before = f.state_gen;
    f.method(0x10000, 5);
    assert_eq!(f.state_gen, before);
}

#[test]
fn getters() {
    let mut f = file();
    f.method(M_RT_FORMAT, 5 | (2 << 5) | (1 << 8) | (5 << 12));
    f.method(M_RT_HORIZ, (320 << 16) | 4);
    f.method(M_RT_VERT, (180 << 16) | 2);
    f.method(M_DMA_COLOR1, DMA_HANDLE_MAIN);
    let s = f.surface();
    assert_eq!(
        (s.color_format, s.depth_format, s.raster_type, s.antialias),
        (5, 2, 1, 5)
    );
    assert_eq!(
        (s.clip_x, s.clip_w, s.clip_y, s.clip_h),
        (4, 320, 2, 180),
        "pixels, not samples"
    );
    assert_eq!(s.color_location, [LOCAL, MAIN, LOCAL, LOCAL]);

    let t = 0x1A00 + 2 * 0x20;
    f.method(t, 0x82A2_2900);
    f.method(t + 4, 2 | (1 << 2) | (2 << 4) | (0x85 << 8) | (3 << 16));
    f.method(t + 0x0C, 0x8000_0000);
    f.method(t + 0x18, (256 << 16) | 128);
    f.method(0x1840 + 2 * 4, (1 << 20) | 1024);
    let x = f.texture(2);
    assert_eq!(
        (x.enabled, x.offset, x.location, x.format),
        (1, 0x02A2_2900, MAIN, 0x85)
    );
    assert_eq!(
        (x.dimension, x.cubemap, x.mipmaps, x.width, x.height),
        (2, 1, 3, 256, 128)
    );
    assert_eq!((x.pitch, x.depth), (1024, 1));
    assert_eq!(f.texture(16), Texture::default());

    // The offset is 31 bits in both kinds of unit; the location is the format word's alone.
    f.method(M_TEX_OFFSET, 0x0043_8000);
    f.method(M_TEX_OFFSET + 4, 0x0001_8101);
    assert_eq!(
        (f.texture(0).offset, f.texture(0).location),
        (0x0043_8000, LOCAL)
    );
    f.method(M_VERTEX_TEXTURE + 0x20, 0x8010_0000);
    f.method(M_VERTEX_TEXTURE + 0x24, 0x0001_8102);
    let v = f.vertex_texture(1);
    assert_eq!((v.offset, v.location), (0x0010_0000, MAIN));

    f.method(M_VTXFMT + 4, 2 | (3 << 4) | (12 << 8) | (1 << 16));
    f.method(M_VTXBUF_OFFSET + 4, 0x8000_0010);
    let a = f.vertex_attr(1);
    assert_eq!(
        (a.kind, a.size, a.stride, a.frequency, a.offset, a.location),
        (2, 3, 12, 1, 0x10, 1)
    );

    f.method(M_IDXBUF_FORMAT, 1 | (1 << 4));
    assert_eq!(f.index_array().is_u32, 0);
    f.method(M_FP_ACTIVE_PROGRAM, 0x81F0_C102);
    assert_eq!(f.fragment_program(), (0x01F0_C100, MAIN));

    f.method(M_RESTART_INDEX_ENABLE, 1);
    f.method(M_RESTART_INDEX, 0x1_0000);
    assert!(f.restart_index_enabled(true) && !f.restart_index_enabled(false));
    EVENTS.take();
}

/// However a packet is taken (one word, constants, registers, any mix), it does what its words do
/// one by one through [`Rsx::method`].
#[test]
fn a_packet_does_what_its_words_do() {
    let (mut packets, mut words) = (file(), file());
    // Where packets start: each class, both windows and what is just before and in them.
    let starts = [
        0x0208, 0x0310, 0x0A20, 0x0B00, 0x0B70, 0x0B80, 0x0BF0, 0x0C00, 0x1680, 0x1740, 0x1800,
        0x1808, 0x1814, 0x1824, 0x1840, 0x1A00, 0x1BF0, 0x1D80, 0x1E90, 0x1EF0, 0x1EFC, 0x1F00,
        0x1F70, 0x0900, 0x1FE0,
    ];
    let mut x = 1u32;
    let mut next = || {
        x = x.wrapping_mul(0x9E37_79B1).rotate_left(13) ^ 0x55;
        x
    };
    for round in 0..4000 {
        let method = starts[next() as usize % starts.len()];
        let len = [1, 1, 2, 5, 17, 33, 40][next() as usize % 7];
        let incrementing = !next().is_multiple_of(4);
        // Small values, so that some repeat and the load pointers stay in and near their files.
        let be: Vec<_> = (0..len).map(|_| w(next() % 600)).collect();
        EVENTS.take();
        packets.methods(method, &be, incrementing);
        let events = EVENTS.take();
        for (i, b) in (0..).zip(&be) {
            let m = method + if incrementing { i * 4 } else { 0 };
            words.method(m & 0x1FFC, u32::from_be_bytes(*b));
        }
        let at = format!("round {round}: {method:04X} x{len} {incrementing}");
        assert_eq!(events, EVENTS.take(), "{at}");
        let gens = |f: &Rsx| (f.vp_gen, f.tex_gen, f.tex_gen_all, f.vtex_gen, f.state_gen);
        assert_eq!(gens(&packets), gens(&words), "{at}");
        assert!(packets.constants == words.constants, "{at}: constants");
        assert!(packets.vp == words.vp, "{at}: program");
        // The constant window's own registers and counts are not kept by packets.
        let window = ix(M_VP_UPLOAD_CONST)..ix(0x1F80);
        for i in (0..METHODS).filter(|i| !window.contains(i)) {
            assert_eq!(packets.regs[i], words.regs[i], "{at}: 0x{:04X}", i * 4);
            assert_eq!(
                packets.seen[i],
                words.seen[i],
                "{at}: 0x{:04X} count",
                i * 4
            );
        }
        let dirty = |f: &Rsx| f.const_dirty_lo.replace(0)..f.const_dirty_hi.replace(0);
        assert_eq!(dirty(&packets), dirty(&words), "{at}");
    }
}

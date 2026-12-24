use super::*;

static SERIAL: Mutex<()> = Mutex::new(());

fn png(w: u32, h: u32, color: png::ColorType, px: &[u8]) -> Vec<u8> {
    let mut v = Vec::new();
    let mut e = png::Encoder::new(&mut v, w, h);
    e.set_color(color);
    e.set_depth(png::BitDepth::Eight);
    e.write_header().unwrap().write_image_data(px).unwrap();
    v
}

/// A buffer source at 0x1000 holding `file`; the source struct at 0x100.
fn buffer_src(file: &[u8]) -> u32 {
    guest::write(0x1000, file);
    guest::w32(0x100, BUFFER);
    guest::w32(0x114, 0x1000);
    guest::w32(0x118, file.len() as u32);
    0x100
}

/// Create and Open: (main, sub).
fn start(
    create: fn(u32, u32, u32) -> i32,
    open: fn(u32, u32, u32, u32) -> i32,
    src: u32,
) -> (u32, u32) {
    assert_eq!(create(0x200, 0, 0x204), CELL_OK);
    assert_eq!(guest::r32(0x204), CODEC_VERSION);
    let main = guest::r32(0x200);
    assert_eq!(open(main, 0x208, src, 0x20C), CELL_OK);
    (main, guest::r32(0x208))
}

#[test]
fn png_decodes_at_the_title_pitch() {
    let _g = SERIAL.lock().unwrap_or_else(PoisonError::into_inner);
    guest::reset();
    let f = png(
        2,
        2,
        png::ColorType::Rgb,
        &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12],
    );
    let (main, sub) = start(cellPngDecCreate, cellPngDecOpen, buffer_src(&f));
    assert_eq!(cellPngDecReadHeader(main, sub, 0x300), CELL_OK);
    assert_eq!(
        [
            guest::r32(0x300),
            guest::r32(0x304),
            guest::r32(0x308),
            guest::r32(0x30C)
        ],
        [2, 2, 3, PNG_RGB]
    );
    guest::w32(0x400 + 8, PNG_ARGB);
    assert_eq!(cellPngDecSetParameter(main, sub, 0x400, 0x440), CELL_OK);
    assert_eq!(r64(0x440), 8);
    assert_eq!(guest::r32(0x440 + 28), PNG_ARGB);
    w64(0x480, 16); // pitch
    assert_eq!(
        cellPngDecDecodeData(main, sub, 0x8000, 0x480, 0x490),
        CELL_OK
    );
    assert_eq!(guest::read(0x8000, 8), [255, 1, 2, 3, 255, 4, 5, 6]);
    assert_eq!(
        guest::read(0x8008, 8),
        [0; 8],
        "the pitch's padding is untouched"
    );
    assert_eq!(guest::read(0x8010, 8), [255, 7, 8, 9, 255, 10, 11, 12]);
    assert_eq!(guest::r32(0x490 + 12), STATUS_FINISH);
    assert_eq!(cellPngDecClose(main, sub), CELL_OK);
    assert_eq!(cellPngDecClose(main, sub), PNG_ERR.seq);
    assert_eq!(cellPngDecDestroy(main), CELL_OK);
}

/// The C reported and wrote GRAYSCALE_ALPHA as RGBA: twice the buffer the title sized.
#[test]
fn png_grayscale_alpha_is_two_components() {
    let _g = SERIAL.lock().unwrap_or_else(PoisonError::into_inner);
    guest::reset();
    let f = png(2, 1, png::ColorType::Rgba, &[10, 10, 10, 7, 20, 20, 20, 8]);
    let (main, sub) = start(cellPngDecCreate, cellPngDecOpen, buffer_src(&f));
    assert_eq!(cellPngDecReadHeader(main, sub, 0x300), CELL_OK);
    guest::w32(0x400 + 8, PNG_GRAYSCALE_ALPHA);
    assert_eq!(cellPngDecSetParameter(main, sub, 0x400, 0x440), CELL_OK);
    assert_eq!((r64(0x440), guest::r32(0x440 + 16)), (4, 2));
    assert_eq!(cellPngDecDecodeData(main, sub, 0x8000, 0, 0), CELL_OK);
    assert_eq!(guest::read(0x8000, 5), [10, 7, 20, 8, 0]);
    let _ = cellPngDecDestroy(main);
}

/// FIX_ALPHA sets every pixel's alpha to outputColorAlpha; it was ignored.
#[test]
fn png_fixed_alpha() {
    let _g = SERIAL.lock().unwrap_or_else(PoisonError::into_inner);
    guest::reset();
    let f = png(1, 1, png::ColorType::Rgba, &[1, 2, 3, 4]);
    let (main, sub) = start(cellPngDecCreate, cellPngDecOpen, buffer_src(&f));
    assert_eq!(cellPngDecReadHeader(main, sub, 0x300), CELL_OK);
    guest::w32(0x400 + 8, PNG_RGBA);
    guest::w32(0x400 + 20, PNG_FIX_ALPHA);
    guest::w32(0x400 + 24, 0x40);
    assert_eq!(cellPngDecSetParameter(main, sub, 0x400, 0x440), CELL_OK);
    assert_eq!(cellPngDecDecodeData(main, sub, 0x8000, 0, 0), CELL_OK);
    assert_eq!(guest::read(0x8000, 4), [1, 2, 3, 0x40]);
    let _ = cellPngDecDestroy(main);
}

#[test]
fn png_sequence_errors() {
    let _g = SERIAL.lock().unwrap_or_else(PoisonError::into_inner);
    guest::reset();
    let f = png(1, 1, png::ColorType::Rgb, &[1, 2, 3]);
    let (main, sub) = start(cellPngDecCreate, cellPngDecOpen, buffer_src(&f));
    assert_eq!(cellPngDecSetParameter(main, sub, 0x400, 0x440), PNG_ERR.seq);
    assert_eq!(cellPngDecDecodeData(main, sub, 0x8000, 0, 0), PNG_ERR.seq);
    assert_eq!(cellPngDecReadHeader(main, 7, 0x300), PNG_ERR.seq);
    guest::write(0x1000, b"not a png");
    assert_eq!(cellPngDecReadHeader(main, sub, 0x300), PNG_ERR.header);
    assert_eq!(cellPngDecDestroy(main), CELL_OK);
    assert_eq!(
        cellPngDecReadHeader(main, sub, 0x300),
        PNG_ERR.seq,
        "Destroy closed its subs"
    );
}

fn jpeg_gray(w: u16, h: u16) -> Vec<u8> {
    // A baseline greyscale JPEG of one flat level, written by hand: every block is DC only.
    let mut v = vec![0xFF, 0xD8];
    // Quantisation table 0, all ones.
    v.extend_from_slice(&[0xFF, 0xDB, 0, 67, 0]);
    v.extend_from_slice(&[1; 64]);
    // SOF0: 8-bit, h x w, one component, 1x1, table 0.
    v.extend_from_slice(&[0xFF, 0xC0, 0, 11, 8]);
    v.extend_from_slice(&h.to_be_bytes());
    v.extend_from_slice(&w.to_be_bytes());
    v.extend_from_slice(&[1, 1, 0x11, 0]);
    // DC table 0: one code of length 1 for category 0. AC table 0: one code (EOB).
    v.extend_from_slice(&[
        0xFF, 0xC4, 0, 20, 0x00, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    ]);
    v.extend_from_slice(&[
        0xFF, 0xC4, 0, 20, 0x10, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x00,
    ]);
    // SOS, then each block: DC diff 0 ("0"), EOB ("0"): two zero bits per block.
    v.extend_from_slice(&[0xFF, 0xDA, 0, 8, 1, 1, 0x00, 0, 63, 0]);
    let blocks = usize::from(w.div_ceil(8)) * usize::from(h.div_ceil(8));
    v.extend(std::iter::repeat_n(0u8, (blocks * 2).div_ceil(8)));
    v.extend_from_slice(&[0xFF, 0xD9]);
    v
}

/// The C read the colour space from the method's slot and wrote the full image whatever the
/// downscale; with the fixed alpha the title asked for.
#[test]
fn jpeg_downscale_and_colour_alpha() {
    let _g = SERIAL.lock().unwrap_or_else(PoisonError::into_inner);
    guest::reset();
    let f = jpeg_gray(16, 8);
    let (main, sub) = start(cellJpgDecCreate, cellJpgDecOpen, buffer_src(&f));
    assert_eq!(cellJpgDecReadHeader(main, sub, 0x300), CELL_OK);
    assert_eq!(
        [
            guest::r32(0x300),
            guest::r32(0x304),
            guest::r32(0x308),
            guest::r32(0x30C)
        ],
        [16, 8, 1, JPG_GRAYSCALE]
    );
    guest::w32(0x400 + 4, 2); // downScale
    guest::w32(0x400 + 8, 7); // method, which the C took for the colour space
    guest::w32(0x400 + 16, JPG_RGBA);
    guest::w8(0x400 + 20, 0x33);
    assert_eq!(cellJpgDecSetParameter(main, sub, 0x400, 0x440), CELL_OK);
    assert_eq!(r64(0x440), 8 * 4);
    assert_eq!(
        [guest::r32(0x448), guest::r32(0x44C), guest::r32(0x450)],
        [8, 4, 4]
    );
    guest::write(0x8000, &[0xEE; 200]);
    assert_eq!(cellJpgDecDecodeData(main, sub, 0x8000, 0, 0x490), CELL_OK);
    let px = guest::read(0x8000, 8 * 4 * 4);
    assert!(
        px.as_chunks::<4>()
            .0
            .iter()
            .all(|p| p[0] == p[1] && p[1] == p[2] && p[3] == 0x33),
        "{px:?}"
    );
    assert_eq!(
        guest::read(0x8000 + 128, 4),
        [0xEE; 4],
        "nothing past the downscaled image"
    );
    assert_eq!((guest::r32(0x494), guest::r32(0x498)), (4, STATUS_FINISH));
    let _ = cellJpgDecDestroy(main);
}

fn gif_file() -> Vec<u8> {
    let mut v = Vec::new();
    {
        let mut e = gif::Encoder::new(&mut v, 2, 1, &[255, 0, 0, 0, 0, 255]).unwrap();
        let mut f = gif::Frame {
            width: 2,
            height: 1,
            ..Default::default()
        };
        f.buffer = std::borrow::Cow::Owned(vec![0, 1]);
        e.write_frame(&f).unwrap();
    }
    v
}

/// The C read the source with an inline file name (so nothing opened), took the pitch for the
/// out info, and left the record type 0.
#[test]
fn gif_source_out_info_and_record_type() {
    let _g = SERIAL.lock().unwrap_or_else(PoisonError::into_inner);
    guest::reset();
    let (main, sub) = start(cellGifDecCreate, cellGifDecOpen, buffer_src(&gif_file()));
    assert_eq!(cellGifDecReadHeader(main, sub, 0x300), CELL_OK);
    assert_eq!(
        [guest::r32(0x300), guest::r32(0x304), guest::r32(0x308)],
        [2, 1, 1]
    );
    guest::w32(0x404, GIF_RGBA);
    assert_eq!(cellGifDecSetParameter(main, sub, 0x400, 0x440), CELL_OK);
    assert_eq!(
        [guest::r32(0x450), guest::r32(0x454), guest::r32(0x458)],
        [4, 8, GIF_RGBA]
    );
    w64(0x480, 8);
    guest::w32(0x490, 0xFFFF_FFFF);
    assert_eq!(
        cellGifDecDecodeData(main, sub, 0x8000, 0x480, 0x490),
        CELL_OK
    );
    assert_eq!(guest::read(0x8000, 8), [255, 0, 0, 255, 0, 0, 255, 255]);
    assert_eq!(r64(0x480), 8, "the control parameter is read, not written");
    assert_eq!(
        (guest::r32(0x490), guest::r32(0x49C)),
        (GIF_RECORD_IMAGE_DESC, STATUS_FINISH)
    );
    let _ = cellGifDecDestroy(main);
}

#[test]
fn handles_run_out() {
    let _g = SERIAL.lock().unwrap_or_else(PoisonError::into_inner);
    guest::reset();
    let mains: Vec<u32> = (0..MAINS)
        .map(|_| {
            assert_eq!(cellGifDecCreate(0x200, 0, 0), CELL_OK);
            guest::r32(0x200)
        })
        .collect();
    assert_eq!(cellGifDecCreate(0x200, 0, 0), GIF_ERR.busy);
    assert_eq!(cellGifDecCreate(0, 0, 0), GIF_ERR.arg);
    for m in mains {
        assert_eq!(cellGifDecDestroy(m), CELL_OK);
    }
    assert_eq!(cellGifDecDestroy(0), GIF_ERR.arg);
}

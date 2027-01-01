use super::*;

fn post(x: i32, y: i32, w: i32, h: i32) -> photo::Post {
    photo::Post {
        k: [0.0; 32],
        capture: 1,
        x,
        y,
        w,
        h,
    }
}

#[test]
fn a_photo_is_the_part_of_the_picture_on_the_canvas() {
    let bars = [0, 60, 1280, 720];
    let canvas = [1280, 840];
    let all = photo_area(&post(0, 0, 1280, 720), bars, canvas);
    assert_eq!(all, Some(([0, 60], [1280, 720])));
    let cropped = photo_area(&post(160, 0, 960, 720), bars, canvas);
    assert_eq!(cropped, Some(([160, 60], [960, 720])));
    // Past the picture, or the canvas, there is nothing.
    let past = photo_area(&post(-10, 700, 100, 100), bars, canvas);
    assert_eq!(past, Some(([0, 760], [90, 20])));
    let small = photo_area(&post(0, 0, 1280, 720), bars, [640, 400]);
    assert_eq!(small, Some(([0, 60], [640, 340])));
    assert_eq!(photo_area(&post(1280, 0, 10, 10), bars, canvas), None);
    assert_eq!(photo_area(&post(0, 0, 0, 10), bars, canvas), None);
}

#[test]
fn the_brightness_and_the_highlights() {
    let mut o = HostOptions::default();
    assert_eq!(gamma(&o), 1.0);
    o.brightness = 10;
    assert_eq!(gamma(&o), 0.5);
    assert_eq!(headroom(&o), 0.0, "no paper white");
    (o.hdr_paper, o.hdr_peak) = (200, 1000);
    assert_eq!(headroom(&o), 4.0);
    o.hdr_peak = 100;
    assert_eq!(headroom(&o), 0.0, "paper white is the most it shows");
}

#[test]
fn a_blit_is_all_of_the_image_into_the_rectangle() {
    let b = blit([640, 360], [10, 20, 1280, 720]);
    let at = |o: vk::Offset3D| [o.x, o.y, o.z];
    assert_eq!(b.src_offsets.map(at), [[0, 0, 0], [640, 360, 1]]);
    assert_eq!(b.dst_offsets.map(at), [[10, 20, 0], [1290, 740, 1]]);
}

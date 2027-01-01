use super::dump::{numbered, ppm};
use super::swapchain::{ANY, geometry};
use ash::vk;

type T = vk::SurfaceTransformFlagsKHR;

fn caps([width, height]: [u32; 2], now: T, can: T) -> vk::SurfaceCapabilitiesKHR {
    let e = |n| vk::Extent2D {
        width: n,
        height: n,
    };
    vk::SurfaceCapabilitiesKHR {
        current_extent: vk::Extent2D { width, height },
        min_image_extent: e(100),
        max_image_extent: e(4000),
        current_transform: now,
        supported_transforms: can,
        ..Default::default()
    }
}

fn shape(c: &vk::SurfaceCapabilitiesKHR, pixels: [u32; 2], landscape: bool) -> ([u32; 2], T) {
    let (e, t) = geometry(c, || pixels, landscape);
    ([e.width, e.height], t)
}

#[test]
fn a_window_gives_its_size() {
    let c = caps([1280, 720], T::IDENTITY, T::IDENTITY);
    assert_eq!(shape(&c, [1, 1], false), ([1280, 720], T::IDENTITY));
    let c = caps([0, 0], T::IDENTITY, T::IDENTITY);
    assert_eq!(shape(&c, [1, 1], false).0, [0, 0]);
}

#[test]
fn a_surface_without_one_takes_the_windows_within_its_limits() {
    let c = caps([ANY, ANY], T::IDENTITY, T::IDENTITY);
    assert_eq!(shape(&c, [1920, 1080], false).0, [1920, 1080]);
    assert_eq!(shape(&c, [50, 9000], false).0, [100, 4000]);
}

#[test]
fn a_turned_panel_is_drawn_upright() {
    let c = caps([1080, 2400], T::ROTATE_90, T::ROTATE_90 | T::IDENTITY);
    assert_eq!(shape(&c, [1, 1], true), ([2400, 1080], T::IDENTITY));
    let c = caps([2400, 1080], T::ROTATE_180, T::ROTATE_180 | T::IDENTITY);
    assert_eq!(shape(&c, [1, 1], true), ([2400, 1080], T::IDENTITY));
    // Nobody else turns it: the size is as it is.
    let c = caps([2400, 1080], T::ROTATE_90, T::ROTATE_90);
    assert_eq!(shape(&c, [1, 1], true), ([2400, 1080], T::ROTATE_90));
}

#[test]
fn a_landscape_game_never_gets_a_portrait_picture() {
    let c = caps([1080, 1920], T::IDENTITY, T::IDENTITY);
    assert_eq!(shape(&c, [1, 1], true).0, [1920, 1080]);
    assert_eq!(shape(&c, [1, 1], false).0, [1080, 1920]);
}

#[test]
fn a_dumps_name_counts() {
    assert_eq!(numbered("a.ppm", 7), "a.ppm");
    assert_eq!(numbered("f_%04u.ppm", 7), "f_0007.ppm");
    assert_eq!(numbered("f_%u.ppm", 12345), "f_12345.ppm");
    assert_eq!(numbered("f_%3d.ppm", 7), "f_  7.ppm");
    assert_eq!(numbered("100%", 7), "100%");
}

#[test]
fn a_dump_has_no_alpha() {
    let mut out = Vec::new();
    ppm(&mut out, &[1, 2, 3, 255, 4, 5, 6, 0], [2, 1]).unwrap();
    assert_eq!(out, b"P6\n2 1\n255\n\x01\x02\x03\x04\x05\x06");
}

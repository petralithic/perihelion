use super::*;
use crate::touch::{Held, Input};
use std::ffi::c_void;
use std::sync::Mutex;

/// Every shape once, every name a pill can have, and a hidden button.
struct Pad {
    layout: Vec<Button>,
    held: Held,
    frame: Mutex<Option<([f32; 4], f32)>>,
}

impl Pad {
    fn new(held: Held) -> Self {
        let pills = [0, 1, 2, 4, 8, 0x100, 0x200, 0x400, 0x800];
        let shapes = (0..=11).map(|s| (s, 0x4000));
        let layout = shapes
            .chain(pills.map(|m| (shape::PILL, m)))
            .enumerate()
            .map(|(i, (shape, mask))| Button {
                x: 0.05 + 0.04 * i as f32,
                y: 0.9 - 0.03 * i as f32,
                r: 0.03 + 0.002 * i as f32,
                shape,
                mask,
            })
            .chain([Button {
                x: 0.5,
                y: 0.5,
                r: 0.0,
                shape: shape::CROSS,
                mask: 0x4000,
            }])
            .collect();
        Self {
            layout,
            held,
            frame: Mutex::new(None),
        }
    }
}

impl Controls for Pad {
    fn active(&self) -> bool {
        true
    }
    fn set_mode(&self, _: i32) {}
    fn set_gamepad(&self, _: bool) {}
    fn set_frame(&self, frame: [f32; 4], aspect: f32) {
        *self.frame.lock().expect("lock") = Some((frame, aspect));
    }
    fn frame(&self) -> [f32; 4] {
        [0.0, 0.0, 1.0, 1.0]
    }
    fn layout(&self) -> &[Button] {
        &self.layout
    }
    fn icon(&self, i: usize) -> Option<usize> {
        (i < 4).then_some(i)
    }
    fn opacity(&self) -> f32 {
        0.5
    }
    fn held(&self) -> Held {
        self.held
    }
    fn poll(&self, _: f32) -> Input {
        Input::default()
    }
    fn look(&self) -> Option<(i32, i32)> {
        None
    }
    fn reset(&self) {}
    unsafe fn event(&self, _: *const c_void) {}
}

const HEADLESS: Frame = Frame {
    size: [1280, 720],
    window: [0, 0],
    guest: [1280, 720],
    aspect: 0,
    icons: 0,
};

fn held() -> Held {
    Held {
        buttons: 0b1010_0110,
        stick: Some(Stick {
            anchor: [0.2, 0.7],
            thumb: [0.4, 0.5],
        }),
        right_stick: Some(Stick {
            anchor: [0.8, 0.7],
            thumb: [0.75, 0.72],
        }),
    }
}

/// The same vertices as the C it replaced drew: their count, and a sum that weighs each number by
/// its place, both taken from that C.
#[test]
fn the_shapes_are_the_c_overlays() {
    for (held, sum) in [(Held::default(), 753_958.633), (held(), 813_531.652)] {
        let v = vertices(&HEADLESS, &Pad::new(held), Vec::new());
        let numbers = v.iter().flat_map(|v| v.at.into_iter().chain(v.colour));
        let got: f64 = numbers
            .zip((1..=97).cycle())
            .map(|(x, place)| f64::from(x) * f64::from(place))
            .sum();
        assert_eq!(v.len(), 6345);
        assert!((got - sum).abs() < 0.5, "{got} against {sum}");
    }
}

/// A button with a picture is the host UI's; the stick is always drawn here.
#[test]
fn a_button_with_a_picture_is_left_out() {
    let count = |icons| {
        let f = Frame { icons, ..HEADLESS };
        vertices(&f, &Pad::new(Held::default()), Vec::new()).len()
    };
    let one = |shape| {
        let mut p = Pad::new(Held::default());
        p.layout.retain(|b| b.shape == shape);
        vertices(&HEADLESS, &p, Vec::new()).len()
    };
    assert_eq!(count(0) - count(1), (0..4).map(one).sum::<usize>());
}

/// In a window of another shape a button is as much narrower in the image as the window makes it
/// wider, and the touches hear of the picture's place.
#[test]
fn a_button_is_round_as_shown() {
    let mut p = Pad::new(Held::default());
    p.layout.truncate(1);
    let shown = Frame {
        window: [2000, 1000],
        ..HEADLESS
    };
    let v = vertices(&shown, &p, Vec::new());
    let (frame, aspect) = p.frame.lock().expect("lock").expect("set");
    let across = |i: usize| {
        let c = v.iter().map(|v| v.at[i]);
        c.clone().fold(f32::MIN, f32::max) - c.fold(f32::MAX, f32::min)
    };
    // In the image's height units: x spans 1280/720 of what y does, shown at `aspect`.
    assert!((across(0) * aspect - across(1)).abs() < 1e-3);
    assert!(frame[0] >= 0.0 && frame[2] <= 1.0 && frame[1] >= 0.0 && frame[3] <= 1.0);
}

//! Photo mode from the game's and the renderer's side. One test: the state is the process's.

use super::*;
use perihelion_photo::{Row, Time};

const GAME: Basis = Basis {
    right: [1.0, 0.0, 0.0],
    up: [0.0, 1.0, 0.0],
    forward: [0.0, 0.0, 1.0],
    pos: [5.0, 6.0, 7.0],
};

fn state() {
    *lock(&STATE) = Some(State {
        photo: Photo::default(),
        camera: None,
        game_fov: 0.0,
        last_view: None,
        input: input::Held::default(),
        shutter: false,
        step: false,
        frame: 0,
    });
    OPEN.store(true, Ordering::Release);
}

#[test]
fn a_session_from_open_to_close() {
    // A game without photo mode never speaks: the keys do nothing.
    assert!(!offered() && !open());
    // Before the game has spoken, and while it says no.
    assert!(refusal().is_some() && scene().is_none() && view(&GAME, 60.0).is_none());
    let mut post = std::mem::MaybeUninit::<Post>::uninit();
    // SAFETY: a writable Post.
    let mut ask = || unsafe { rsx_photo_frame(1920, 1080, post.as_mut_ptr()) };
    allow(None);
    assert!(offered());
    assert!(refusal().is_some(), "the renderer has no photo pass");
    assert_eq!(ask(), 0, "closed: the renderer draws as ever");
    assert_eq!(refusal(), None);
    allow(Some("a movie is playing"));
    assert_eq!(refusal(), Some("a movie is playing"));

    state();
    // Paused, HUD off, hero shown; a step runs one frame and no more.
    let s = scene().unwrap();
    assert!(s.time == 0.0 && s.hero && !s.hud);
    input::act(input::Act::Advance);
    assert!((scene().unwrap().time - 1.0).abs() < 1e-6);
    assert!(scene().unwrap().time == 0.0);
    with(|s| s.photo.time = Time::Running);
    input::act(input::Act::Advance);
    assert!((scene().unwrap().time - 1.0).abs() < 1e-6);

    // The camera opens on the game's own view, whatever the panel's default field of view.
    let (b, fov) = view(&GAME, 47.0).unwrap();
    assert!((fov - 47.0).abs() < 1e-6);
    for (a, g) in b.pos.iter().zip(GAME.pos) {
        assert!((a - g).abs() < 1e-4);
    }
    assert!((b.forward[2] - 1.0).abs() < 1e-4);
    let nan = Basis {
        pos: [f32::NAN; 3],
        ..GAME
    };
    assert!(view(&nan, 47.0).is_none(), "a broken view stays the game's");
    with(|s| s.photo.step(Row::Fov, 5));
    assert!((view(&GAME, 47.0).unwrap().1 - 52.0).abs() < 1e-4);
    input::act(input::Act::HomeCamera);
    assert!((view(&GAME, 47.0).unwrap().1 - 47.0).abs() < 1e-4);

    // A picture is one frame.
    input::act(input::Act::Picture);
    let p = frame(1920, 1080).unwrap();
    assert_eq!((p.capture, p.x, p.y, p.w, p.h), (1, 0, 0, 1920, 1080));
    assert_eq!(frame(1920, 1080).unwrap().capture, 0);
    assert!(frame(0, 1080).is_none());

    // The game takes it away: a movie, another level.
    allow(Some("a movie is playing"));
    assert!(!is_open() && scene().is_none() && frame(1920, 1080).is_none());
    // SAFETY: a static NUL-terminated string.
    let src = unsafe { std::ffi::CStr::from_ptr(rsx_photo_hlsl()) };
    assert_eq!(src.to_str().unwrap(), perihelion_photo::POST_HLSL);
}

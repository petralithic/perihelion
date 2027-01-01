use std::sync::MutexGuard;
use std::sync::atomic::AtomicI32;
use std::time::Duration;

use super::*;
use crate::host_draw::{Draw, Vtx};
use crate::host_font::{Font, Glyph};

const W: i32 = 1280;
const H: i32 = 720;

static DELETED: AtomicI32 = AtomicI32::new(0);
fn del(dir: &str) -> bool {
    DELETED.fetch_add(1, Ordering::SeqCst);
    dir == "SAVE1"
}

/// The tests share the one screen.
fn turn() -> MutexGuard<'static, ()> {
    static ONE: Mutex<()> = Mutex::new(());
    DELETED.store(0, Ordering::SeqCst);
    ONE.lock().unwrap_or_else(PoisonError::into_inner)
}

fn entry(dir: &str, mtime: i64) -> Entry {
    Entry {
        dir: dir.into(),
        mtime,
        ..Entry::default()
    }
}

/// `n` saves, latest first as they are numbered.
fn saves(n: i64) -> Vec<Entry> {
    (0..n)
        .map(|i| entry(&format!("SAVE{i}"), 100 - i))
        .collect()
}

fn frame(now: Instant, touch: bool) -> usize {
    let f = Font {
        px: 24,
        line_h: 28,
        ascent: 20,
        atlas_w: 1024,
        atlas_h: 64,
        pixels: Vec::new(),
        g: [Glyph {
            x: 8,
            y: 0,
            w: 10,
            h: 20,
            xoff: 0,
            adv: 9,
        }; 96],
        gen_: 1,
    };
    let mut v = vec![Vtx::default(); 20_000];
    let mut d = Draw {
        v: &mut v,
        n: 0,
        font: &f,
        aw: 1024.0,
        ah: 2000.0,
    };
    draw(&mut d, W, H, now, touch);
    d.n
}

fn with<R>(f: impl FnOnce(&mut Screen) -> R) -> R {
    f(screen().as_mut().expect("the screen is up"))
}

/// The middle of something on screen.
fn middle(h: Hit) -> (f32, f32) {
    with(|s| {
        let b = s.hits.iter().find(|b| b.1 == h);
        let b = b.unwrap_or_else(|| panic!("{h:?} isn't on screen")).0;
        ((b[0] + b[2]) * 0.5, (b[1] + b[3]) * 0.5)
    })
}

/// A tap on it, and the frame after.
fn tap(h: Hit, now: Instant) {
    let (x, y) = middle(h);
    with(|s| {
        s.input(Input::FingerDown { id: 7, x, y, ms: 0 }, now);
        s.input(Input::FingerUp { id: 7, ms: 60 }, now);
    });
    frame(now, true);
}

fn sel() -> usize {
    with(|s| s.sel)
}

fn confirm() -> Confirm {
    with(|s| s.confirm)
}

#[test]
fn pick_overwrite_delete_and_draw() {
    let _t = turn();
    let es = vec![entry("SAVE0", 10), entry("SAVE1", 30), entry("SAVE2", 20)];
    begin(1, es, true, 2, Some(del));
    assert!(active());
    let rows = with(|s| s.rows());
    assert_eq!(
        rows,
        vec![PICK_NEW, 1, 2, 0],
        "new first, then latest first"
    );
    assert_eq!(sel(), 2, "starts on entry 2");
    input(Input::Delete(By::Pad));
    input(Input::Activate(By::Pad));
    assert_eq!(DELETED.load(Ordering::SeqCst), 0, "No is the default");
    input(Input::Up(By::Pad));
    input(Input::Delete(By::Pad));
    input(Input::Toggle(By::Pad));
    input(Input::Activate(By::Pad));
    assert_eq!(DELETED.load(Ordering::SeqCst), 1);
    assert_eq!(with(|s| s.rows()), vec![PICK_NEW, 2, 0], "SAVE1 gone");
    assert!(frame(Instant::now(), false) > 100);
    // The mouse: over a row selects it, a click picks it.
    let (x, y) = middle(Hit::Row(2));
    input(Input::MouseMove(x, y));
    assert_eq!(sel(), 2);
    let (x, y) = middle(Hit::Row(1));
    input(Input::MouseDown { x, y, right: false });
    assert_eq!((sel(), confirm()), (1, Confirm::Overwrite));
    input(Input::Back(By::Keys));
    input(Input::MouseDown { x, y, right: true });
    assert_eq!(confirm(), Confirm::Delete, "the right button deletes");
    input(Input::Back(By::Keys));
    assert_eq!(result(), None, "back leaves the question first");
    input(Input::Up(By::Keys));
    input(Input::Activate(By::Keys));
    assert_eq!(result(), Some(PICK_NEW));
    end();
    assert!(!active() && result().is_none());
}

#[test]
fn keys_and_the_stick_step_wrap_and_keep_the_row_on_screen() {
    let _t = turn();
    begin(0, saves(12), false, 0, Some(del));
    let t = Instant::now();
    frame(t, false);
    let seen = |r: usize| with(|s| s.hits.iter().any(|h| h.1 == Hit::Row(r)));
    assert!(seen(0) && seen(4) && !seen(5), "five whole rows");
    with(|s| s.input(Input::Up(By::Keys), t));
    assert_eq!(sel(), 11, "round to the last");
    frame(t, false);
    assert!(moving(), "gliding there");
    let t = t + Duration::from_secs(2);
    frame(t, false);
    assert!(!moving() && seen(11) && seen(7) && !seen(6));
    // The stick steps once a push.
    let stick = |value| with(|s| s.input(Input::Stick { y: true, value }, t));
    stick(30000);
    stick(31000);
    assert_eq!(sel(), 0);
    stick(0);
    stick(30000);
    assert_eq!(sel(), 1);
    with(|s| s.input(Input::Wheel(-1), t));
    assert_eq!(sel(), 2);
    with(|s| s.input(Input::Activate(By::Pad), t));
    assert_eq!(result(), Some(2), "a load doesn't ask");
    end();
}

#[test]
fn a_tap_selects_and_the_button_loads() {
    let _t = turn();
    begin(0, saves(3), false, 0, Some(del));
    let t = Instant::now();
    frame(t, true);
    tap(Hit::Row(2), t);
    assert_eq!((sel(), result()), (2, None));
    tap(Hit::Row(2), t);
    assert_eq!(result(), None, "nor does a second tap load");
    tap(Hit::Go, t);
    assert_eq!(result(), Some(2));
    end();
}

#[test]
fn back_cancels() {
    let _t = turn();
    for mode in [0, 1, MODE_DELETE] {
        begin(mode, saves(3), mode == 1, 0, Some(del));
        frame(Instant::now(), true);
        tap(Hit::Back, Instant::now());
        assert_eq!(result(), Some(PICK_CANCEL));
        begin(mode, saves(3), mode == 1, 0, Some(del));
        input(Input::Back(By::Touch));
        assert_eq!(result(), Some(PICK_CANCEL), "the phone's own");
    }
    // Nothing to load: still a way out.
    begin(0, Vec::new(), false, 0, Some(del));
    frame(Instant::now(), true);
    tap(Hit::Back, Instant::now());
    assert_eq!(result(), Some(PICK_CANCEL));
    end();
}

#[test]
fn delete_asks_first() {
    let _t = turn();
    begin(1, saves(3), true, 1, Some(del));
    let t = Instant::now();
    frame(t, true);
    tap(Hit::Delete, t);
    assert_eq!((confirm(), with(|s| s.yes)), (Confirm::Delete, false));
    tap(Hit::No, t);
    assert_eq!(confirm(), Confirm::None);
    assert_eq!(DELETED.load(Ordering::SeqCst), 0);
    tap(Hit::Delete, t);
    tap(Hit::Yes, t);
    assert_eq!(DELETED.load(Ordering::SeqCst), 1);
    assert_eq!(result(), None);
    // A new save is nothing to delete.
    tap(Hit::Row(0), t);
    assert!(with(|s| s.hits.iter().all(|h| h.1 != Hit::Delete)));
    // Saving over one asks, too.
    tap(Hit::Row(1), t);
    tap(Hit::Go, t);
    assert_eq!(confirm(), Confirm::Overwrite);
    tap(Hit::Yes, t);
    assert_eq!(result(), Some(0));
    end();
}

#[test]
fn a_drag_scrolls_and_leaves_the_selection() {
    let _t = turn();
    begin(0, saves(30), false, 0, None);
    let t = Instant::now();
    frame(t, true);
    let (x, y) = middle(Hit::Row(3));
    let at = |ms: u32| t + Duration::from_millis(ms.into());
    with(|s| {
        s.input(Input::FingerDown { id: 1, x, y, ms: 0 }, t);
        // A second finger changes nothing.
        s.input(Input::FingerDown { id: 2, x, y, ms: 4 }, t);
        for k in 1..=5u8 {
            let (y, ms) = (f32::from(k).mul_add(-60.0, y), u32::from(k) * 16);
            s.input(Input::FingerMotion { id: 1, x, y, ms }, at(ms));
        }
        s.input(Input::FingerUp { id: 2, ms: 81 }, at(81));
        assert!(s.scroll.at(at(81)) > 250.0, "the list went with the finger");
        s.input(Input::FingerUp { id: 1, ms: 82 }, at(82));
    });
    frame(at(82), true);
    assert!(moving() && sel() == 0 && result().is_none());
    // A touch stops it, and picks nothing.
    frame(at(200), true);
    let (x, y) = middle(Hit::Go);
    let list = (x, y - 200.0);
    with(|s| {
        let (x, y) = list;
        s.input(
            Input::FingerDown {
                id: 1,
                x,
                y,
                ms: 200,
            },
            at(200),
        );
        s.input(Input::FingerUp { id: 1, ms: 250 }, at(250));
    });
    frame(at(250), true);
    assert!(!moving() && sel() == 0);
    // The selected save is out of sight: Load shows it before it loads it.
    tap(Hit::Go, at(250));
    assert_eq!(result(), None);
    frame(at(3000), true);
    tap(Hit::Go, at(3000));
    assert_eq!(result(), Some(0));
    end();
}

#[test]
fn a_finger_sliding_off_a_button_presses_nothing() {
    let _t = turn();
    begin(0, saves(3), false, 0, None);
    let t = Instant::now();
    frame(t, true);
    let (x, y) = middle(Hit::Go);
    with(|s| {
        s.input(Input::FingerDown { id: 1, x, y, ms: 0 }, t);
        let y = y - 150.0;
        s.input(
            Input::FingerMotion {
                id: 1,
                x,
                y,
                ms: 16,
            },
            t,
        );
        s.input(Input::FingerUp { id: 1, ms: 32 }, t);
    });
    assert_eq!(result(), None);
    end();
}

#[test]
fn buttons_are_a_thumbs_size_and_inside_the_screen() {
    let _t = turn();
    begin(1, saves(30), true, 0, Some(del));
    frame(Instant::now(), true);
    let check = |want: &[Hit]| {
        with(|s| {
            for h in want {
                let b = s.hits.iter().find(|b| b.1 == *h).expect("there").0;
                assert!(b[3] - b[1] >= H as f32 * 0.119, "{h:?}");
                assert!(b[0] > 0.0 && b[2] < W as f32 && b[3] < H as f32 * 0.99);
            }
        });
    };
    tap(Hit::Row(1), Instant::now());
    check(&[Hit::Back, Hit::Delete, Hit::Go]);
    tap(Hit::Delete, Instant::now());
    check(&[Hit::Yes, Hit::No]);
    end();
}

/// `APH_UI_PICTURES=<folder>`: the list on a phone, on a desktop, mid-pull and asking.
#[test]
#[ignore = "writes pictures for a person to look at"]
#[allow(clippy::cast_possible_truncation, reason = "a screen's size")]
fn pictures() {
    use crate::host_ui::picture::{Picture, font, paint};
    let _t = turn();
    let dir = std::path::PathBuf::from(std::env::var_os("APH_UI_PICTURES").expect("a folder"));
    let some = |n: i64| {
        let mut e = saves(n);
        for (i, e) in e.iter_mut().enumerate() {
            e.subtitle = format!("Chapter {}, the long way round", n - i as i64);
            e.detail = format!("{}h 12m played", n - i as i64);
            e.when = format!("Dec {:02}, 2026  17:45", 30 - i);
        }
        e
    };
    let shot = |name: &str, (w, h, px): (usize, usize, i32), touch: bool, t: Instant| {
        let mut p = Picture::flat(w, h, [60, 80, 84]);
        paint(&mut p, &font(px), |d| {
            draw(d, w as i32, h as i32, t, touch);
        });
        p.save(&dir.join(format!("{name}.png")));
    };
    let (phone, desk) = ((2772, 1272, 42), (1920, 1080, 25));
    let t = Instant::now();
    begin(0, some(12), false, 1, Some(del));
    shot("phone-load", phone, true, t);
    let pull = |y0: f32, y1: f32| {
        with(|s| {
            let x = 1300.0;
            s.input(
                Input::FingerDown {
                    id: 1,
                    x,
                    y: y0,
                    ms: 0,
                },
                t,
            );
            s.input(
                Input::FingerMotion {
                    id: 1,
                    x,
                    y: y1,
                    ms: 16,
                },
                t,
            );
        });
    };
    pull(800.0, 500.0);
    shot("phone-scrolled", phone, true, t);
    with(|s| s.input(Input::FingerUp { id: 1, ms: 500 }, t));
    pull(400.0, 1100.0);
    shot("phone-pulled", phone, true, t);
    with(|s| s.input(Input::FingerUp { id: 1, ms: 500 }, t));
    with(|s| s.input(Input::Delete(By::Pad), t));
    let t = t + Duration::from_secs(3);
    shot("phone-delete", phone, true, t);
    begin(1, some(12), true, 0, Some(del));
    with(|s| s.input(Input::Down(By::Pad), t));
    shot("phone-save-pad", phone, true, t);
    begin(1, some(12), true, 0, Some(del));
    shot("desk-save", desk, false, t);
    end();
}

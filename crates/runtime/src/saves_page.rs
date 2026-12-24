//! The in-game menu's Saves page: save sync's status, Sync now, and pairing with another
//! device (show a one-time code, or enter the other device's).
//!
//! Game-agnostic. What syncing and pairing do belongs to the game's side, a [`SyncHost`]
//! registered with [`set_host`] from Rust or `rsx_host_ui_set_sync` from C; with none, the page
//! says the game has no save sync. Every host call runs on a thread of its own, so a sync or a
//! pairing wait never holds up the menu or the frame. The page follows `msg_dialog.rs`:
//! `rsx_host_ui.c` hands it input ([`Page::event`], [`Page::text`]) and draws its ops
//! ([`Page::layout`]).

#![allow(
    clippy::suboptimal_flops,
    reason = "screen layout in pixels: plain arithmetic reads better, and fused precision does not matter"
)]

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, LazyLock, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use crate::msg_dialog::{Event, Font, Op};

/// How long a shown code waits for the other device, as `--pair` does.
pub const PAIR_WAIT: Duration = Duration::from_secs(600);
/// How long one [`SyncHost::pair_wait`] call may block, so Cancel answers quickly.
const WAIT_SLICE: Duration = Duration::from_millis(500);
/// How often the status lines are read again while the page is up.
const STATUS_EVERY: Duration = Duration::from_secs(3);

/// What a pairing wait found.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Wait {
    /// The other device used the code.
    Paired,
    /// Not yet: ask again.
    Waiting,
    /// Pairing stopped with this error.
    Failed(String),
}

/// The game's save sync, as the Saves page drives it. Calls come from the page's own threads,
/// one job at a time, never from the event or render thread.
pub trait SyncHost: Send + Sync {
    /// One or two lines on where sync stands (on or off, paired devices, the last sync). Read
    /// every few seconds while the page is up, so no network here.
    fn status(&self) -> String;
    /// Syncs now, without touching a save the game is writing. What moved, one line per save,
    /// empty when nothing changed, or the error.
    fn sync_now(&self) -> String;
    /// Makes this device's one-time code and starts waiting for it to be used.
    ///
    /// # Errors
    /// Why no code could be made.
    fn pair_start(&self) -> Result<String, String>;
    /// Waits up to `slice` for the code from [`Self::pair_start`] to be used.
    fn pair_wait(&self, slice: Duration) -> Wait;
    /// Gives up on the code from [`Self::pair_start`].
    fn pair_cancel(&self);
    /// Pairs with the device that shows `code`.
    ///
    /// # Errors
    /// Why pairing failed.
    fn pair_with(&self, code: &str) -> Result<(), String>;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mode {
    /// Status, Sync now and the two ways to pair.
    Main,
    /// This device's code on screen, waiting for the other device.
    Show,
    /// Typing or pasting the other device's code.
    Enter,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Row {
    SyncNow,
    ShowCode,
    EnterCode,
    Copy,
    Cancel,
    Paste,
    Pair,
    Clear,
    Back,
}

impl Row {
    const fn label(self) -> &'static str {
        match self {
            Self::SyncNow => "Sync now",
            Self::ShowCode => "Pair a device: show a code",
            Self::EnterCode => "Pair a device: enter a code",
            Self::Copy => "Copy the code",
            Self::Cancel => "Cancel",
            Self::Paste => "Paste",
            Self::Pair => "Pair",
            Self::Clear => "Clear",
            Self::Back => "Back",
        }
    }
}

/// Bits [`Page::event`] returns.
pub const USED: u32 = 1;
/// The page wants the clipboard's text: hand it to [`Page::text`].
pub const PASTE: u32 = 2;

struct Inner {
    host: Option<Arc<dyn SyncHost>>,
    mode: Mode,
    sel: usize,
    /// A job running on its own thread: what the page says meanwhile.
    busy: Option<&'static str>,
    /// The last job's outcome.
    note: String,
    status: String,
    status_at: Option<Instant>,
    status_busy: bool,
    /// The shown code and when it stops waiting.
    code_shown: String,
    until: Option<Instant>,
    /// The code being entered.
    code: String,
    /// Text for the clipboard (the shown code), taken by the event thread.
    copy: Option<String>,
    /// Stops the running pairing wait.
    cancel: Arc<AtomicBool>,
    /// Bumped whenever a job's result would be stale (the host changed).
    generation: u64,
    /// Where the rows were drawn: x range, and each row's y range.
    hit_x: (f32, f32),
    hit_y: Vec<(f32, f32)>,
    /// The left stick past its threshold, per axis.
    held: [bool; 2],
}

/// The Saves page. The menu uses the one in [`page`]; tests make their own.
pub struct Page(Arc<Mutex<Inner>>);

impl Default for Page {
    fn default() -> Self {
        Self::new()
    }
}

/// SDL2's event types and codes the page reads (see `msg_dialog.rs`).
mod sdl {
    pub const KEYDOWN: u32 = 0x300;
    pub const MOUSEMOTION: u32 = 0x400;
    pub const MOUSEBUTTONDOWN: u32 = 0x401;
    pub const CONTROLLERAXISMOTION: u32 = 0x650;
    pub const CONTROLLERBUTTONDOWN: u32 = 0x651;
    const SCANCODE: i32 = 1 << 30;
    pub const K_DOWN: i32 = SCANCODE | 0x51;
    pub const K_UP: i32 = SCANCODE | 0x52;
    pub const K_KP_ENTER: i32 = SCANCODE | 0x58;
    pub const K_RETURN: i32 = 13;
    pub const K_ESCAPE: i32 = 27;
    pub const K_BACKSPACE: i32 = 8;
    pub const K_SPACE: i32 = 32;
    pub const K_V: i32 = 0x76; // 'v'
    pub const KMOD_ALT: u16 = 0x0300;
    pub const KMOD_CTRL: u16 = 0x00C0;
    pub const KMOD_GUI: u16 = 0x0C00;
    pub const B_A: u8 = 0;
    pub const B_B: u8 = 1;
    pub const B_X: u8 = 2;
    pub const B_DPAD_UP: u8 = 11;
    pub const B_DPAD_DOWN: u8 = 12;
    pub const BUTTON_LEFT: u8 = 1;
}

fn lock(m: &Mutex<Inner>) -> MutexGuard<'_, Inner> {
    m.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// The note after a sync: what moved, or that nothing did.
fn sync_note(lines: &str) -> String {
    if lines.trim().is_empty() {
        "Synced: everything was already up to date.".to_owned()
    } else {
        lines.trim().to_owned()
    }
}

/// The characters a code is made of: printable ASCII without spaces (a pasted code may carry a
/// line break or spaces from wrapping).
fn code_chars(s: &str) -> impl Iterator<Item = char> + '_ {
    s.chars().filter(char::is_ascii_graphic)
}

impl Inner {
    fn rows(&self) -> &'static [Row] {
        match (self.mode, self.host.is_some()) {
            (_, false) => &[],
            (Mode::Main, true) => &[Row::SyncNow, Row::ShowCode, Row::EnterCode],
            (Mode::Show, true) => &[Row::Copy, Row::Cancel],
            (Mode::Enter, true) => &[Row::Paste, Row::Pair, Row::Clear, Row::Back],
        }
    }

    fn go(&mut self, mode: Mode) {
        self.mode = mode;
        self.sel = 0;
        self.hit_y.clear();
    }

    fn step(&mut self, dir: isize) {
        let n = self.rows().len();
        if n > 0 {
            self.sel = if dir < 0 {
                (self.sel + n - 1) % n
            } else {
                (self.sel + 1) % n
            };
        }
    }
}

impl Page {
    #[must_use]
    pub fn new() -> Self {
        Self(Arc::new(Mutex::new(Inner {
            host: None,
            mode: Mode::Main,
            sel: 0,
            busy: None,
            note: String::new(),
            status: String::new(),
            status_at: None,
            status_busy: false,
            code_shown: String::new(),
            until: None,
            code: String::new(),
            copy: None,
            cancel: Arc::new(AtomicBool::new(false)),
            generation: 0,
            hit_x: (0.0, 0.0),
            hit_y: Vec::new(),
            held: [false; 2],
        })))
    }

    /// Sets (or clears) the game's sync. A job of the previous host finishes but its result
    /// is dropped.
    pub fn set_host(&self, host: Option<Arc<dyn SyncHost>>) {
        let mut s = lock(&self.0);
        s.cancel.store(true, Ordering::Release);
        s.cancel = Arc::new(AtomicBool::new(false));
        s.host = host;
        s.generation += 1;
        s.busy = None;
        s.note.clear();
        s.status.clear();
        s.status_at = None;
        s.go(Mode::Main);
    }

    /// Runs `job` with the host on a thread of its own; `done` then applies its result to the
    /// page unless the host changed meanwhile.
    fn spawn<T: Send + 'static>(
        &self,
        busy: &'static str,
        job: impl FnOnce(&dyn SyncHost, &AtomicBool) -> T + Send + 'static,
        done: impl FnOnce(&mut Inner, T) + Send + 'static,
    ) {
        let (host, cancel, generation) = {
            let mut s = lock(&self.0);
            let Some(host) = s.host.clone() else { return };
            if s.busy.is_some() {
                return;
            }
            s.busy = Some(busy);
            s.note.clear();
            (host, s.cancel.clone(), s.generation)
        };
        let page = self.0.clone();
        let started = std::thread::Builder::new()
            .name("saves-page".to_owned())
            .spawn(move || {
                let out = job(host.as_ref(), &cancel);
                let mut s = lock(&page);
                if s.generation == generation {
                    s.busy = None;
                    s.status_at = None; // read the status again
                    done(&mut s, out);
                }
                drop(s);
            });
        if started.is_err() {
            let mut s = lock(&self.0);
            s.busy = None;
            "Couldn't start: no thread for it.".clone_into(&mut s.note);
        }
    }

    fn activate(&self, row: Row) -> u32 {
        match row {
            Row::SyncNow => self.spawn(
                "Syncing...",
                |h, _| h.sync_now(),
                |s, lines| s.note = sync_note(&lines),
            ),
            Row::ShowCode => self.show_code(),
            Row::EnterCode => {
                let mut s = lock(&self.0);
                s.code.clear();
                s.note.clear();
                s.go(Mode::Enter);
            }
            Row::Copy => {
                let mut s = lock(&self.0);
                s.copy = Some(s.code_shown.clone());
                "The code is on the clipboard.".clone_into(&mut s.note);
            }
            Row::Cancel | Row::Back => self.back(),
            Row::Paste => return PASTE,
            Row::Clear => lock(&self.0).code.clear(),
            Row::Pair => self.pair_with(),
        }
        0
    }

    fn show_code(&self) {
        {
            let mut s = lock(&self.0);
            s.cancel = Arc::new(AtomicBool::new(false));
        }
        let page = self.0.clone();
        self.spawn(
            "Making a code...",
            move |h, cancel| {
                let ticket = h.pair_start()?;
                {
                    let mut s = lock(&page);
                    // Under the page's lock, so set_host can't come between the check and the
                    // switch to Show (it sets the flag under the same lock). Acquire pairs with
                    // the Release store of Cancel, Back and set_host.
                    if cancel.load(Ordering::Acquire) {
                        drop(s);
                        h.pair_cancel();
                        return Err("Pairing cancelled.".to_owned());
                    }
                    s.busy = Some("Waiting for the other device...");
                    s.code_shown.clone_from(&ticket);
                    s.copy = Some(ticket);
                    s.until = Some(Instant::now() + PAIR_WAIT);
                    s.go(Mode::Show);
                }
                let until = Instant::now() + PAIR_WAIT;
                while Instant::now() < until {
                    // Acquire pairs with the Release store of Cancel and Back.
                    if cancel.load(Ordering::Acquire) {
                        h.pair_cancel();
                        return Err("Pairing cancelled.".to_owned());
                    }
                    match h.pair_wait(WAIT_SLICE) {
                        Wait::Paired => return Ok(()),
                        Wait::Waiting => {}
                        Wait::Failed(e) => return Err(e),
                    }
                }
                h.pair_cancel();
                Err("Nobody used the code in time.".to_owned())
            },
            |s, r: Result<(), String>| {
                s.note = match r {
                    Ok(()) => "Paired. Saves sync with that device from now on.".to_owned(),
                    Err(e) => e,
                };
                s.code_shown.clear();
                s.until = None;
                if s.mode == Mode::Show {
                    s.go(Mode::Main);
                }
            },
        );
    }

    fn pair_with(&self) {
        let code: String = {
            let mut s = lock(&self.0);
            if s.code.is_empty() {
                "Paste or type the other device's code first.".clone_into(&mut s.note);
                return;
            }
            s.code.clone()
        };
        self.spawn(
            "Pairing...",
            move |h, _| h.pair_with(&code),
            |s, r| match r {
                Ok(()) => {
                    "Paired. Saves sync with that device from now on.".clone_into(&mut s.note);
                    s.code.clear();
                    s.go(Mode::Main);
                }
                Err(e) => s.note = e,
            },
        );
    }

    /// Back to the main rows; a shown code stops waiting.
    fn back(&self) {
        let mut s = lock(&self.0);
        if s.mode == Mode::Show {
            // Release pairs with the waiting thread's Acquire load.
            s.cancel.store(true, Ordering::Release);
        }
        s.go(Mode::Main);
    }

    /// One input event while the page is up. Returns [`USED`] when it was the page's (the rest,
    /// such as Tab, F1 and the PS button, goes on to the menu: Esc and Circle on the main rows
    /// close it), and [`PASTE`] when the clipboard's text should come in through [`Self::text`].
    #[allow(
        clippy::must_use_candidate,
        reason = "a caller driving the page by script may ignore what the event did"
    )]
    #[allow(clippy::too_many_lines, reason = "one match over every input kind")]
    pub fn event(&self, e: &Event) -> u32 {
        let (mode, row, has_host, typing) = {
            let s = lock(&self.0);
            let rows = s.rows();
            (
                s.mode,
                rows.get(s.sel).copied(),
                s.host.is_some(),
                s.mode == Mode::Enter,
            )
        };
        if !has_host {
            return 0;
        }
        let pick = |page: &Self| row.map_or(USED, |r| page.activate(r) | USED);
        match e.kind {
            sdl::KEYDOWN => {
                let shortcut = e.keymod & (sdl::KMOD_CTRL | sdl::KMOD_GUI) != 0;
                match e.key {
                    sdl::K_UP => lock(&self.0).step(-1),
                    sdl::K_DOWN => lock(&self.0).step(1),
                    sdl::K_V if typing && shortcut => return USED | PASTE,
                    sdl::K_RETURN | sdl::K_KP_ENTER => {
                        if e.keymod & sdl::KMOD_ALT != 0 {
                            return 0; // Alt+Enter: fullscreen
                        }
                        if e.repeat == 0 {
                            return pick(self);
                        }
                    }
                    sdl::K_BACKSPACE if typing => {
                        let mut s = lock(&self.0);
                        if s.code.pop().is_none() && e.repeat == 0 {
                            s.go(Mode::Main);
                        }
                    }
                    sdl::K_ESCAPE | sdl::K_BACKSPACE if mode != Mode::Main => {
                        if e.repeat == 0 {
                            self.back();
                        }
                    }
                    // Letters, digits and Space are the code's while typing (TEXTINPUT brings
                    // them); otherwise W and S move and Space picks, as on the other pages.
                    k if typing && (sdl::K_SPACE..127).contains(&k) => {}
                    k if k == i32::from(b'w') => lock(&self.0).step(-1),
                    k if k == i32::from(b's') => lock(&self.0).step(1),
                    sdl::K_SPACE if e.repeat == 0 => return pick(self),
                    _ => return 0,
                }
                USED
            }
            sdl::CONTROLLERBUTTONDOWN => match e.button {
                sdl::B_DPAD_UP => {
                    lock(&self.0).step(-1);
                    USED
                }
                sdl::B_DPAD_DOWN => {
                    lock(&self.0).step(1);
                    USED
                }
                sdl::B_A => pick(self),
                // Square pastes while entering a code.
                sdl::B_X if typing => USED | PASTE,
                sdl::B_B if mode != Mode::Main => {
                    self.back();
                    USED
                }
                _ => 0,
            },
            sdl::CONTROLLERAXISMOTION if e.axis == 1 => {
                let mut s = lock(&self.0);
                let v = e.value;
                if v.unsigned_abs() < 12000 {
                    s.held[1] = false;
                } else if v.unsigned_abs() > 20000 && !s.held[1] {
                    s.held[1] = true;
                    s.step(if v < 0 { -1 } else { 1 });
                }
                USED
            }
            sdl::MOUSEMOTION | sdl::MOUSEBUTTONDOWN => {
                let hit = {
                    let mut s = lock(&self.0);
                    let inside = e.x >= s.hit_x.0 && e.x < s.hit_x.1;
                    let k = s
                        .hit_y
                        .iter()
                        .position(|&(y0, y1)| inside && e.y >= y0 && e.y < y1);
                    if let Some(k) = k {
                        s.sel = k;
                    }
                    let row = k.map(|k| s.rows()[k]);
                    drop(s);
                    row
                };
                match hit {
                    Some(r) if e.kind == sdl::MOUSEBUTTONDOWN && e.button == sdl::BUTTON_LEFT => {
                        self.activate(r) | USED
                    }
                    Some(_) => USED,
                    None => 0,
                }
            }
            _ => 0,
        }
    }

    /// Typed or pasted text: goes into the code being entered (spaces and line breaks
    /// dropped). Nothing otherwise.
    pub fn text(&self, t: &str) {
        let mut s = lock(&self.0);
        if s.mode == Mode::Enter && s.host.is_some() {
            s.code.extend(code_chars(t));
            s.code.truncate(4096);
        }
    }

    /// Whether the page is taking typed text (a code being entered): a touch screen shows its
    /// keyboard then.
    #[must_use]
    pub fn typing(&self) -> bool {
        let s = lock(&self.0);
        s.mode == Mode::Enter && s.host.is_some()
    }

    /// Text to put on the clipboard, once: the code this device shows.
    #[must_use]
    pub fn take_copy(&self) -> Option<String> {
        lock(&self.0).copy.take()
    }

    /// Reads the status lines again on a thread of their own when they are old.
    fn refresh_status(&self) {
        let (host, generation) = {
            let mut s = lock(&self.0);
            let fresh = s.status_at.is_some_and(|t| t.elapsed() < STATUS_EVERY);
            let Some(host) = s.host.clone().filter(|_| !fresh && !s.status_busy) else {
                return;
            };
            s.status_busy = true;
            (host, s.generation)
        };
        let page = self.0.clone();
        let started = std::thread::Builder::new()
            .name("saves-status".to_owned())
            .spawn(move || {
                let status = host.status();
                let mut s = lock(&page);
                s.status_busy = false;
                if s.generation == generation {
                    s.status = status;
                    s.status_at = Some(Instant::now());
                }
            });
        if started.is_err() {
            lock(&self.0).status_busy = false;
        }
    }

    /// The page in the menu's content area `[x0, x1) x [y0, y1)`: what to draw, in order.
    /// Remembers where its rows are for [`Self::event`].
    #[allow(clippy::too_many_lines, reason = "one page, drawn top to bottom")]
    #[allow(
        clippy::significant_drop_tightening,
        reason = "the page is read and its row positions written under one short lock"
    )]
    #[must_use]
    pub fn layout(&self, f: &Font, x0: f32, x1: f32, y0: f32, y1: f32) -> Vec<Op> {
        self.refresh_status();
        // The menu's colours (host_ui/draw.rs).
        let white = rgba(243, 234, 215, 255);
        let grey = rgba(169, 189, 187, 255);
        let dim = rgba(105, 124, 125, 255);
        let amber = rgba(242, 163, 60, 255);
        let lh = f.line_h;
        let pad = f.px * 1.1;
        let (tx0, tx1) = (x0 + pad, x1 - pad);
        let maxw = tx1 - tx0;
        let mut ops = Vec::new();
        let mut y = y0;
        let mut s = lock(&self.0);
        let lines = |ops: &mut Vec<Op>, y: &mut f32, text: &str, rgba: u32, max: usize| {
            for l in f.wrap(text, maxw, max) {
                if *y + lh > y1 {
                    break;
                }
                ops.push(Op::Text {
                    x: tx0,
                    y: *y,
                    text: l,
                    rgba,
                });
                *y += lh;
            }
        };
        let head = |ops: &mut Vec<Op>, y: &mut f32, text: &str| {
            let h = lh * 1.45;
            ops.push(Op::Text {
                x: tx0,
                y: *y + (h - lh) * 0.75,
                text: text.to_owned(),
                rgba: grey,
            });
            ops.push(Op::Rect {
                x0: tx0,
                y0: *y + h - f.px * 0.12,
                x1: tx1,
                y1: *y + h - f.px * 0.06,
                rgba: rgba(169, 189, 187, 70),
            });
            *y += h + lh * 0.3;
        };
        if s.host.is_none() {
            lines(
                &mut ops,
                &mut y,
                "This game has no save sync set up, so its saves stay on this device.",
                grey,
                3,
            );
            s.hit_y.clear();
            return ops;
        }
        let status = if s.status.is_empty() {
            "Reading the sync settings..."
        } else {
            s.status.as_str()
        };
        lines(&mut ops, &mut y, status, white, 3);
        y += lh * 0.4;
        match s.mode {
            Mode::Main => {}
            Mode::Show => {
                head(&mut ops, &mut y, "Pair a device: this device's code");
                lines(
                    &mut ops,
                    &mut y,
                    "On the other device, open the Saves page (or the launcher's Saves > Pair a device) and enter this code. It is on the clipboard too, and works once.",
                    grey,
                    4,
                );
                y += lh * 0.3;
                let code = s.code_shown.clone();
                lines(&mut ops, &mut y, &code, amber, 8);
                if let Some(until) = s.until {
                    let left = until.saturating_duration_since(Instant::now()).as_secs();
                    let wait = format!(
                        "Waiting for the other device: {}:{:02} left",
                        left / 60,
                        left % 60
                    );
                    y += lh * 0.3;
                    lines(&mut ops, &mut y, &wait, grey, 1);
                }
            }
            Mode::Enter => {
                head(&mut ops, &mut y, "Pair a device: enter its code");
                lines(
                    &mut ops,
                    &mut y,
                    "Show a code on the other device, then paste it here (Paste, Ctrl+V or Cmd+V, Square on a pad) or type it.",
                    grey,
                    3,
                );
                y += lh * 0.3;
                let shown = if s.code.is_empty() {
                    "(no code yet)".to_owned()
                } else {
                    format!("{}_", s.code)
                };
                let field = f.wrap(&shown, maxw - pad, 6);
                let fh = lh * f32::from(u8::try_from(field.len()).unwrap_or(u8::MAX)) + pad * 0.6;
                ops.push(Op::Rect {
                    x0: tx0,
                    y0: y,
                    x1: tx1,
                    y1: y + fh,
                    rgba: rgba(15, 46, 54, 255),
                });
                let c = if s.code.is_empty() { dim } else { amber };
                let mut fy = y + pad * 0.3;
                for l in field {
                    ops.push(Op::Text {
                        x: tx0 + pad * 0.5,
                        y: fy,
                        text: l,
                        rgba: c,
                    });
                    fy += lh;
                }
                y += fh + lh * 0.4;
            }
        }
        // The rows: greyed while a job runs (a shown code's own rows stay live).
        let live = s.busy.is_none() || s.mode == Mode::Show;
        let row_h = lh * 1.30;
        let rows = s.rows();
        s.hit_x = (x0 + pad * 0.5, x1 - pad * 0.5);
        s.hit_y.clear();
        for (i, r) in rows.iter().enumerate() {
            if y + row_h > y1 {
                break;
            }
            let sel = i == s.sel && live;
            if sel {
                ops.push(Op::Rect {
                    x0: x0 + pad * 0.5,
                    y0: y + f.px * 0.06,
                    x1: x1 - pad * 0.5,
                    y1: y + row_h - f.px * 0.06,
                    rgba: rgba(23, 69, 79, 255),
                });
            }
            ops.push(Op::Text {
                x: tx0,
                y: y + (row_h - lh) * 0.5,
                text: r.label().to_owned(),
                rgba: if live { white } else { dim },
            });
            if live {
                s.hit_y.push((y, y + row_h));
            }
            y += row_h;
        }
        y += lh * 0.4;
        if let Some(busy) = s.busy.filter(|_| s.mode != Mode::Show) {
            lines(&mut ops, &mut y, busy, amber, 1);
        }
        let note = s.note.clone();
        if !note.is_empty() {
            lines(&mut ops, &mut y, &note, amber, 6);
        }
        ops
    }

    /// Waits until no job runs (tests).
    #[cfg(test)]
    fn idle(&self, max: Duration) -> bool {
        let end = Instant::now() + max;
        while Instant::now() < end {
            if lock(&self.0).busy.is_none() {
                return true;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        false
    }
}

const fn rgba(r: u32, g: u32, b: u32, a: u32) -> u32 {
    r | (g << 8) | (b << 16) | (a << 24)
}

/// The menu's Saves page.
#[must_use]
pub fn page() -> &'static Page {
    static PAGE: LazyLock<Page> = LazyLock::new(Page::new);
    &PAGE
}

/// Registers the game's sync with the menu's Saves page (`None`: no sync).
pub fn set_host(host: Option<Arc<dyn SyncHost>>) {
    page().set_host(host);
}

pub mod ffi {
    //! The Saves page for `rsx_host_ui.c`, and `rsx_host_ui_set_sync` for a game in C or in
    //! another library.

    use std::ffi::{CStr, c_char, c_int};
    use std::sync::Arc;
    use std::time::Duration;

    use super::{SyncHost, Wait, page};
    use crate::msg_dialog::Event;

    type Out = unsafe extern "C" fn(out: *mut c_char, n: c_int) -> c_int;

    /// `rsx_sync_api`: a game's save sync as C functions, each writing UTF-8 into `out` (`n`
    /// bytes, NUL-terminated). The page calls them from its own threads, one at a time.
    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct CApi {
        /// Writes the status lines.
        pub status: Option<Out>,
        /// Syncs now; writes what moved (empty: nothing) or the error.
        pub sync_now: Option<Out>,
        /// Writes the code and returns 1, or the error and returns 0.
        pub pair_start: Option<Out>,
        /// Waits up to `ms`: 1 paired, 0 still waiting, -1 failed (the error in `out`).
        pub pair_wait: Option<unsafe extern "C" fn(ms: c_int, out: *mut c_char, n: c_int) -> c_int>,
        /// Gives up on the shown code.
        pub pair_cancel: Option<unsafe extern "C" fn()>,
        /// Pairs with the device showing `code`: 1, or 0 with the error in `out`.
        pub pair_with:
            Option<unsafe extern "C" fn(code: *const c_char, out: *mut c_char, n: c_int) -> c_int>,
    }

    struct CHost(CApi);

    /// A host over a C table, as `rsx_host_ui_set_sync` registers it (for a Rust caller that
    /// holds an `rsx_sync_api`, and tests of one).
    #[must_use]
    pub fn host_from(api: CApi) -> Arc<dyn SyncHost> {
        Arc::new(CHost(api))
    }

    /// Calls `f` with a buffer and returns (its result, the text it wrote).
    fn call(f: impl FnOnce(*mut c_char, c_int) -> c_int) -> (c_int, String) {
        let mut buf = vec![0u8; 8192];
        let r = f(
            buf.as_mut_ptr().cast(),
            c_int::try_from(buf.len() - 1).unwrap_or(0),
        );
        let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
        (r, String::from_utf8_lossy(&buf[..end]).into_owned())
    }

    impl SyncHost for CHost {
        fn status(&self) -> String {
            // SAFETY: the registered function, with a buffer of the size it is told.
            self.0
                .status
                .map_or_else(String::new, |f| call(|o, n| unsafe { f(o, n) }).1)
        }

        fn sync_now(&self) -> String {
            // SAFETY: as above.
            self.0.sync_now.map_or_else(
                || "This game can't sync from here.".to_owned(),
                |f| call(|o, n| unsafe { f(o, n) }).1,
            )
        }

        fn pair_start(&self) -> Result<String, String> {
            let f = self.0.pair_start.ok_or("This game can't pair from here.")?;
            // SAFETY: as above.
            match call(|o, n| unsafe { f(o, n) }) {
                (1, code) => Ok(code),
                (_, e) => Err(e),
            }
        }

        fn pair_wait(&self, slice: Duration) -> Wait {
            let Some(f) = self.0.pair_wait else {
                return Wait::Failed("This game can't pair from here.".to_owned());
            };
            let ms = c_int::try_from(slice.as_millis()).unwrap_or(c_int::MAX);
            // SAFETY: as above.
            match call(|o, n| unsafe { f(ms, o, n) }) {
                (1, _) => Wait::Paired,
                (0, _) => Wait::Waiting,
                (_, e) => Wait::Failed(e),
            }
        }

        fn pair_cancel(&self) {
            if let Some(f) = self.0.pair_cancel {
                // SAFETY: the registered function; it takes nothing.
                unsafe { f() };
            }
        }

        fn pair_with(&self, code: &str) -> Result<(), String> {
            let f = self.0.pair_with.ok_or("This game can't pair from here.")?;
            let code = std::ffi::CString::new(code).map_err(|e| e.to_string())?;
            // SAFETY: as above; `code` is NUL-terminated and outlives the call.
            match call(|o, n| unsafe { f(code.as_ptr(), o, n) }) {
                (1, _) => Ok(()),
                (_, e) => Err(e),
            }
        }
    }

    /// `void rsx_host_ui_set_sync(const rsx_sync_api* api)`: the game's save sync for the
    /// Saves page; NULL removes it. The functions are copied, so `api` may go after the call.
    ///
    /// # Safety
    /// `api` is NULL or points to a readable `rsx_sync_api` whose functions stay callable from
    /// any thread for as long as they are registered.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn rsx_host_ui_set_sync(api: *const CApi) {
        // SAFETY: the caller's contract.
        let host = unsafe { api.as_ref() }.map(|a| host_from(*a));
        page().set_host(host);
    }

    /// `int rsx_sync_event(const rsx_msg_ev* e)`: [`super::Page::event`]'s bits (1 the page's,
    /// 2 paste the clipboard through `rsx_sync_text`).
    ///
    /// # Safety
    /// `e` points to a readable `rsx_msg_ev`.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn rsx_sync_event(e: *const Event) -> c_int {
        // SAFETY: the caller's contract.
        let Some(e) = (unsafe { e.as_ref() }) else {
            return 0;
        };
        c_int::try_from(page().event(e)).unwrap_or(0)
    }

    /// `void rsx_sync_text(const char* utf8)`: typed or pasted text for the code being
    /// entered.
    ///
    /// # Safety
    /// `utf8` is NULL or a NUL-terminated string.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn rsx_sync_text(utf8: *const c_char) {
        if utf8.is_null() {
            return;
        }
        // SAFETY: the caller's contract.
        page().text(&unsafe { CStr::from_ptr(utf8) }.to_string_lossy());
    }

    /// `int rsx_sync_typing(void)`: 1 while a code is being entered (show the on-screen
    /// keyboard).
    #[unsafe(no_mangle)]
    pub extern "C" fn rsx_sync_typing() -> c_int {
        c_int::from(page().typing())
    }

    /// `int rsx_sync_take_copy(char* out, int n)`: 1 and the text for the clipboard, once, or
    /// 0. Text longer than `n - 1` bytes is not given (a cut code is no use).
    ///
    /// # Safety
    /// `out` points to `n` writable bytes.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn rsx_sync_take_copy(out: *mut c_char, n: c_int) -> c_int {
        let n = usize::try_from(n).unwrap_or(0);
        if out.is_null() || n == 0 {
            return 0;
        }
        let Some(t) = page().take_copy().filter(|t| t.len() < n) else {
            return 0;
        };
        // SAFETY: the caller's contract; t.len() + 1 <= n.
        unsafe {
            std::ptr::copy_nonoverlapping(t.as_ptr(), out.cast::<u8>(), t.len());
            out.add(t.len()).write(0);
        }
        1
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;

    /// A host that pairs on the third wait and records what it was asked.
    #[derive(Default)]
    struct Fake {
        waits: AtomicUsize,
        cancelled: AtomicBool,
        paired_with: Mutex<String>,
    }

    impl SyncHost for Fake {
        fn status(&self) -> String {
            "Paired with 1 device.".to_owned()
        }
        fn sync_now(&self) -> String {
            "pull: SLOT_1 from the other device".to_owned()
        }
        fn pair_start(&self) -> Result<String, String> {
            Ok("meld1test".to_owned())
        }
        fn pair_wait(&self, _: Duration) -> Wait {
            if self.waits.fetch_add(1, Ordering::AcqRel) >= 2 {
                Wait::Paired
            } else {
                std::thread::sleep(Duration::from_millis(5));
                Wait::Waiting
            }
        }
        fn pair_cancel(&self) {
            self.cancelled.store(true, Ordering::Release);
        }
        fn pair_with(&self, code: &str) -> Result<(), String> {
            *self.paired_with.lock().unwrap() = code.to_owned();
            if code == "meld1good" {
                Ok(())
            } else {
                Err("bad code".to_owned())
            }
        }
    }

    fn key(k: i32) -> Event {
        Event {
            kind: sdl::KEYDOWN,
            key: k,
            ..Event::default()
        }
    }

    fn pad(b: u8) -> Event {
        Event {
            kind: sdl::CONTROLLERBUTTONDOWN,
            button: b,
            ..Event::default()
        }
    }

    fn texts(p: &Page) -> Vec<String> {
        let adv = [8.0f32; 95];
        let f = Font {
            adv: &adv,
            px: 16.0,
            line_h: 20.0,
        };
        p.layout(&f, 0.0, 1200.0, 0.0, 900.0)
            .into_iter()
            .filter_map(|o| match o {
                Op::Text { text, .. } => Some(text),
                Op::Rect { .. } => None,
            })
            .collect()
    }

    #[test]
    fn without_a_host_the_page_only_says_so() {
        let p = Page::new();
        assert_eq!(p.event(&key(sdl::K_RETURN)), 0);
        assert_eq!(p.event(&key(sdl::K_ESCAPE)), 0);
        assert!(texts(&p).iter().any(|t| t.contains("no save sync")));
    }

    #[test]
    fn sync_now_runs_off_the_thread_and_notes_what_moved() {
        let p = Page::new();
        p.set_host(Some(Arc::new(Fake::default())));
        assert_eq!(p.event(&pad(sdl::B_A)), USED); // Sync now
        assert!(p.idle(Duration::from_secs(5)));
        assert!(texts(&p).iter().any(|t| t.contains("SLOT_1")));
        // Esc on the main rows is the menu's (it closes).
        assert_eq!(p.event(&key(sdl::K_ESCAPE)), 0);
    }

    #[test]
    fn show_a_code_waits_until_the_other_device_uses_it() {
        let p = Page::new();
        let host = Arc::new(Fake::default());
        p.set_host(Some(host.clone()));
        p.event(&key(sdl::K_DOWN));
        p.event(&key(sdl::K_RETURN)); // show a code
        assert!(p.idle(Duration::from_secs(5)));
        assert!(host.waits.load(Ordering::Acquire) >= 3);
        assert_eq!(p.take_copy().as_deref(), Some("meld1test"));
        assert!(texts(&p).iter().any(|t| t.starts_with("Paired.")));
    }

    #[test]
    fn cancel_gives_the_code_up() {
        /// Never paired.
        struct Slow(AtomicBool);
        impl SyncHost for Slow {
            fn status(&self) -> String {
                String::new()
            }
            fn sync_now(&self) -> String {
                String::new()
            }
            fn pair_start(&self) -> Result<String, String> {
                Ok("meld1slow".to_owned())
            }
            fn pair_wait(&self, slice: Duration) -> Wait {
                std::thread::sleep(slice.min(Duration::from_millis(20)));
                Wait::Waiting
            }
            fn pair_cancel(&self) {
                self.0.store(true, Ordering::Release);
            }
            fn pair_with(&self, _: &str) -> Result<(), String> {
                Err(String::new())
            }
        }
        let p = Page::new();
        let host = Arc::new(Slow(AtomicBool::new(false)));
        p.set_host(Some(host.clone()));
        p.event(&key(sdl::K_DOWN));
        p.event(&key(sdl::K_RETURN));
        let end = Instant::now() + Duration::from_secs(5);
        while lock(&p.0).mode != Mode::Show && Instant::now() < end {
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(texts(&p).iter().any(|t| t.contains("meld1slow")));
        assert_eq!(p.event(&key(sdl::K_ESCAPE)), USED); // back: stops waiting
        assert!(p.idle(Duration::from_secs(5)));
        assert!(host.0.load(Ordering::Acquire));
        assert!(texts(&p).iter().any(|t| t.contains("cancelled")));
    }

    #[test]
    fn enter_a_code_by_paste_and_typing() {
        let p = Page::new();
        let host = Arc::new(Fake::default());
        p.set_host(Some(host.clone()));
        p.event(&key(sdl::K_UP)); // wraps to "enter a code"
        p.event(&key(sdl::K_RETURN));
        assert!(p.typing());
        // Letters are the code's while typing: W doesn't move, Q doesn't change the page.
        assert_eq!(p.event(&key(i32::from(b'w'))), USED);
        // Paste (the selected row) asks for the clipboard; a wrapped code comes in whole.
        assert_eq!(p.event(&key(sdl::K_RETURN)), USED | PASTE);
        p.text("meld1 go\n");
        p.text("od");
        p.event(&key(sdl::K_DOWN)); // Pair
        p.event(&key(sdl::K_RETURN));
        assert!(p.idle(Duration::from_secs(5)));
        assert_eq!(*host.paired_with.lock().unwrap(), "meld1good");
        assert!(!p.typing());
        assert!(texts(&p).iter().any(|t| t.starts_with("Paired.")));
    }

    #[test]
    fn a_wrong_code_stays_on_the_entry_with_the_error() {
        let p = Page::new();
        p.set_host(Some(Arc::new(Fake::default())));
        p.event(&key(sdl::K_UP));
        p.event(&key(sdl::K_RETURN));
        p.text("meld1bad");
        assert_eq!(p.event(&key(sdl::K_BACKSPACE)), USED); // deletes a character
        p.event(&key(sdl::K_DOWN));
        p.event(&key(sdl::K_RETURN));
        assert!(p.idle(Duration::from_secs(5)));
        assert!(p.typing());
        assert!(texts(&p).iter().any(|t| t == "bad code"));
        assert!(texts(&p).iter().any(|t| t.starts_with("meld1ba_")));
    }

    #[test]
    fn rows_answer_clicks_where_they_were_drawn() {
        let p = Page::new();
        p.set_host(Some(Arc::new(Fake::default())));
        let _ = texts(&p);
        let (x, y) = {
            let s = lock(&p.0);
            (s.hit_x.0 + 5.0, s.hit_y[2].0 + 1.0)
        };
        let click = Event {
            kind: sdl::MOUSEBUTTONDOWN,
            button: sdl::BUTTON_LEFT,
            x,
            y,
            ..Event::default()
        };
        assert_eq!(p.event(&click), USED);
        assert!(p.typing()); // the third row: enter a code
        let off = Event { y: -50.0, ..click };
        assert_eq!(p.event(&off), 0); // a tab or the panel: the menu's
    }
}

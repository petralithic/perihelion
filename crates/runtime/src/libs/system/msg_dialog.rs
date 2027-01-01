//! cellMsgDialog: the message box a title opens.
//!
//! With a window, [`crate::msg_dialog`] shows it and the player answers its buttons; the answer
//! reaches the title on its next sysutil poll. Without one, or in a run nobody is there to
//! answer, a box with buttons answers itself with Yes or OK (`MSGDIALOG_ANSWER=no`: No).

#![allow(non_snake_case, reason = "the firmware's names")]

use super::sysutil;
use crate::hle::{CELL_OK, guest};
use std::sync::{Mutex, PoisonError};

pub mod progress;

const BUTTONS: u32 = 0x30;
const YES_NO: u32 = 0x10;
const OK: u32 = 0x20;
const PROGRESS_BARS: u32 = 0xF000;

/// `CELL_MSGDIALOG_BUTTON_*`: Yes is OK.
const BUTTON_NONE: i32 = -1;
const BUTTON_YES: i32 = 1;
const BUTTON_NO: i32 = 2;
const BUTTON_ESCAPE: i32 = 3;

/// Longest message a title may pass (`CELL_MSGDIALOG_STRING_SIZE`).
const TEXT_MAX: u32 = 512;

/// The box on screen.
trait Panel {
    /// Shows a box; its id, 0 with no window.
    fn open(&self, kind: u32, text: &str, ask: bool) -> i32;
    fn answer(&self, id: i32) -> Option<i32>;
    fn close(&self, id: i32);
    fn progress(&self, id: i32, bar: i32, percent: i32, text: Option<&str>);
}

/// The title's function to call with the button pressed.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Callback {
    opd: u32,
    userdata: u32,
}

/// The one dialog a title can have.
#[derive(Default)]
struct Dialog {
    /// Its panel, 0 for none. It stays up until the title aborts the dialog, opens another or
    /// the player answers, also for a box already answered [`BUTTON_NONE`]: a game's error
    /// message must stay readable, not leave a blank screen.
    panel: i32,
    /// Who gets the player's answer, while the title waits for one.
    waiting: Option<Callback>,
    /// Its progress bars, while a dialog that has them is up.
    bars: Option<progress::Bars>,
}

impl Dialog {
    const fn new() -> Self {
        Self {
            panel: 0,
            waiting: None,
            bars: None,
        }
    }

    fn take_down(&mut self, screen: &impl Panel) {
        if self.panel != 0 {
            screen.close(self.panel);
        }
        *self = Self::new();
    }

    /// Opens a dialog in place of the last one, whose answer is dropped. Returns the button
    /// that answers it at once; none when an answer is still to come, or never will.
    fn open(
        &mut self,
        screen: &impl Panel,
        kind: u32,
        text: &str,
        callback: Callback,
        people: bool,
        yes: bool,
    ) -> Option<i32> {
        self.take_down(screen);
        let buttons = kind & BUTTONS;
        let bars = kind & PROGRESS_BARS != 0;
        let asks = matches!(buttons, YES_NO | OK) && !bars;
        // A box that answers itself isn't shown.
        if !asks || people {
            self.panel = screen.open(kind, text, asks);
        }
        if bars {
            self.bars = Some(progress::Bars::new(callback));
            return None; // Up until the title takes it down.
        }
        if !asks {
            return Some(BUTTON_NONE);
        }
        if self.panel != 0 {
            self.waiting = Some(callback);
            return None;
        }
        Some(if buttons == YES_NO && !yes {
            BUTTON_NO
        } else {
            BUTTON_YES
        })
    }

    /// The player's answer, once, and who gets it.
    fn answered(&mut self, screen: &impl Panel) -> Option<(Callback, i32)> {
        let callback = self.waiting?;
        let button = screen.answer(self.panel)?;
        self.take_down(screen);
        Some((callback, button))
    }
}

/// The host UI.
struct Window;

impl Panel for Window {
    fn open(&self, kind: u32, text: &str, ask: bool) -> i32 {
        crate::host_ui::open_message(kind, text, ask)
    }
    fn answer(&self, id: i32) -> Option<i32> {
        crate::msg_dialog::answer(id)
    }
    fn close(&self, id: i32) {
        crate::msg_dialog::close(id);
    }
    fn progress(&self, id: i32, bar: i32, percent: i32, text: Option<&str>) {
        crate::msg_dialog::progress(id, bar, percent, text);
    }
}

/// Lock order: this, then the host UI's or sysutil's. No guest code runs under it.
static DIALOG: Mutex<Dialog> = Mutex::new(Dialog::new());

const fn name(button: i32) -> &'static str {
    match button {
        BUTTON_NONE => "nothing (it has no buttons)",
        BUTTON_NO => "No",
        BUTTON_ESCAPE => "Escape (Circle)",
        _ => "Yes or OK",
    }
}

fn deliver(callback: Callback, button: i32) {
    let button = i64::from(button).cast_unsigned();
    let args = [button, u64::from(callback.userdata), 0, 0, 0, 0, 0, 0];
    sysutil::queue_completion(callback.opd, args);
}

fn open(kind: u32, text: &str, callback: Callback) {
    println!("[cellMsgDialog] Open2(type=0x{kind:08X}): {text}");
    let yes = !std::env::var("MSGDIALOG_ANSWER").is_ok_and(|a| a.starts_with(['n', 'N']));
    let people = crate::msg_dialog::ask_player();
    let mut dialog = DIALOG.lock().unwrap_or_else(PoisonError::into_inner);
    let at_once = dialog.open(&Window, kind, text, callback, people, yes);
    if let Some(button) = at_once {
        println!("[cellMsgDialog] answered by itself: {}", name(button));
        deliver(callback, button);
    }
}

/// The host UI's test script: a dialog as a title opens one, whose answer only reaches the log.
pub fn test_open(kind: u32, text: &str) {
    open(kind, text, Callback::default());
}

/// Hands the player's answer, if there is one now, to the title's callback queue.
pub fn poll() {
    let mut dialog = DIALOG.lock().unwrap_or_else(PoisonError::into_inner);
    if let Some((callback, button)) = dialog.answered(&Window) {
        println!("[cellMsgDialog] the player answered {}", name(button));
        deliver(callback, button);
    }
}

/// The callback never runs before this returns: titles start to wait for it afterwards.
pub fn cellMsgDialogOpen2(kind: u32, text: u32, callback: u32, userdata: u32, _ext: u32) -> i32 {
    let text = if text == 0 {
        Vec::new()
    } else {
        guest::cstr(text, TEXT_MAX)
    };
    let callback = Callback {
        opd: callback,
        userdata,
    };
    open(kind, &String::from_utf8_lossy(&text), callback);
    CELL_OK
}

/// Takes the dialog down without telling its callback, and succeeds with none open, as the
/// console does. Reporting a button here could cancel the title's next dialog.
pub fn cellMsgDialogAbort() -> i32 {
    println!("[cellMsgDialog] Abort()");
    DIALOG
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .take_down(&Window);
    CELL_OK
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use std::cell::{Cell, RefCell};

    /// A window, or none, that notes what it is told.
    #[derive(Default)]
    pub struct Screen {
        window: bool,
        next: Cell<i32>,
        pub answer: Cell<Option<i32>>,
        pub log: RefCell<Vec<String>>,
    }

    impl Panel for Screen {
        fn open(&self, _: u32, text: &str, ask: bool) -> i32 {
            if !self.window {
                return 0;
            }
            self.next.set(self.next.get() + 1);
            let id = self.next.get();
            self.log
                .borrow_mut()
                .push(format!("open {id} {text} {ask}"));
            id
        }
        fn answer(&self, _: i32) -> Option<i32> {
            self.answer.take()
        }
        fn close(&self, id: i32) {
            self.log.borrow_mut().push(format!("close {id}"));
        }
        fn progress(&self, id: i32, bar: i32, percent: i32, text: Option<&str>) {
            let line = format!("bar {id}.{bar} {percent}% {text:?}");
            self.log.borrow_mut().push(line);
        }
    }

    pub(super) const CB: Callback = Callback {
        opd: 0x100,
        userdata: 0x200,
    };

    pub fn window() -> Screen {
        Screen {
            window: true,
            ..Screen::default()
        }
    }

    #[test]
    fn with_no_window_a_dialog_answers_itself() {
        let s = Screen::default();
        let mut d = Dialog::new();
        let mut ask = |kind, yes| d.open(&s, kind, "?", CB, true, yes);
        assert_eq!(ask(0x11, true), Some(BUTTON_YES));
        assert_eq!(ask(0x11, false), Some(BUTTON_NO));
        assert_eq!(ask(0x21, false), Some(BUTTON_YES));
        assert_eq!(ask(0x01, true), Some(BUTTON_NONE));
        assert_eq!(ask(0x1001, true), None);
        assert_eq!(d.answered(&s), None);
    }

    #[test]
    fn the_player_answers_once_and_the_box_goes() {
        let s = window();
        let mut d = Dialog::new();
        assert_eq!(d.open(&s, 0x11, "Save?", CB, true, true), None);
        assert_eq!(d.answered(&s), None);
        s.answer.set(Some(BUTTON_ESCAPE));
        assert_eq!(d.answered(&s), Some((CB, BUTTON_ESCAPE)));
        s.answer.set(Some(BUTTON_YES));
        assert_eq!(d.answered(&s), None);
        assert_eq!(*s.log.borrow(), ["open 1 Save? true", "close 1"]);
    }

    #[test]
    fn an_error_with_no_buttons_stays_up_until_the_next_dialog() {
        let s = window();
        let mut d = Dialog::new();
        assert_eq!(
            d.open(&s, 0x01, "Corrupted", CB, true, true),
            Some(BUTTON_NONE)
        );
        assert_eq!(d.open(&s, 0x11, "Retry?", CB, true, true), None);
        assert_eq!(
            *s.log.borrow(),
            ["open 1 Corrupted false", "close 1", "open 2 Retry? true"]
        );
    }

    #[test]
    fn an_aborted_dialog_reports_nothing() {
        let s = window();
        let mut d = Dialog::new();
        d.open(&s, 0x11, "Quit?", CB, true, true);
        s.answer.set(Some(BUTTON_YES));
        d.take_down(&s);
        assert_eq!(d.answered(&s), None);
        d.take_down(&s);
        assert_eq!(*s.log.borrow(), ["open 1 Quit? true", "close 1"]);
    }

    #[test]
    fn a_run_nobody_watches_shows_no_question() {
        let s = window();
        let mut d = Dialog::new();
        assert_eq!(d.open(&s, 0x11, "Save?", CB, false, true), Some(BUTTON_YES));
        assert!(s.log.borrow().is_empty());
        d.open(&s, 0x1001, "Copying", CB, false, true);
        assert_eq!(*s.log.borrow(), ["open 1 Copying false"]);
    }
}

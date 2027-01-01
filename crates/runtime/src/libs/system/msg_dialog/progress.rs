//! Closing a dialog, and its progress bars.
//!
//! The signatures are PSL1GHT's `sysutil/msg.h`; the behaviour is that of this repository's
//! earlier C cellMsgDialog.

use super::{BUTTON_NONE, Callback, DIALOG, Dialog, Panel, TEXT_MAX, Window, deliver, guest};
use crate::hle::{CELL_OK, err};
use std::sync::PoisonError;

const ERROR_PARAM: i32 = err(0x8002_B001);
const ERROR_NOT_OPENED: i32 = err(0x8002_B010);

/// An open dialog with progress bars.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Bars {
    callback: Callback,
    percent: [u32; 2],
}

impl Bars {
    pub(super) const fn new(callback: Callback) -> Self {
        Self {
            callback,
            percent: [0; 2],
        }
    }
}

impl Dialog {
    /// Takes the dialog down. Who to tell that it closed with no button pressed; an error when
    /// none is up.
    fn close(&mut self, screen: &impl Panel) -> Result<Option<Callback>, i32> {
        let told = self.waiting.or(self.bars.map(|b| b.callback));
        // One without buttons has had its answer, and is up until now.
        let up = told.is_some() || self.panel != 0;
        self.take_down(screen);
        if up { Ok(told) } else { Err(ERROR_NOT_OPENED) }
    }

    /// Moves bar `bar` by `delta` percent, up to 100, or changes the text over it.
    fn bar(
        &mut self,
        screen: &impl Panel,
        bar: u32,
        delta: u32,
        text: Option<&str>,
    ) -> Result<(), i32> {
        let i = bar as usize;
        if i >= 2 {
            return Err(ERROR_PARAM);
        }
        let bars = self.bars.as_mut().ok_or(ERROR_NOT_OPENED)?;
        bars.percent[i] = bars.percent[i].saturating_add(delta).min(100);
        screen.progress(self.panel, i as i32, bars.percent[i] as i32, text);
        Ok(())
    }
}

fn bar(bar: u32, delta: u32, text: Option<&str>) -> i32 {
    let mut dialog = DIALOG.lock().unwrap_or_else(PoisonError::into_inner);
    crate::libs::rc(dialog.bar(&Window, bar, delta, text))
}

/// Closes the dialog at once: the title's delay is the longest it may take.
pub fn cellMsgDialogClose(delay_ms: f32) -> i32 {
    println!("[cellMsgDialog] Close({delay_ms} ms)");
    let mut dialog = DIALOG.lock().unwrap_or_else(PoisonError::into_inner);
    match dialog.close(&Window) {
        Ok(told) => {
            if let Some(callback) = told {
                deliver(callback, BUTTON_NONE);
            }
            CELL_OK
        }
        Err(e) => e,
    }
}

pub fn cellMsgDialogProgressBarInc(index: u32, delta: u32) -> i32 {
    bar(index, delta, None)
}

pub fn cellMsgDialogProgressBarSetMsg(index: u32, text: u32) -> i32 {
    if text == 0 {
        return ERROR_PARAM;
    }
    let text = guest::cstr(text, TEXT_MAX);
    bar(index, 0, Some(&String::from_utf8_lossy(&text)))
}

#[cfg(test)]
mod tests {
    use super::super::tests::{CB, window};
    use super::*;

    #[test]
    fn bars_move_until_the_dialog_closes() {
        let s = window();
        let mut d = Dialog::new();
        assert_eq!(d.bar(&s, 0, 1, None), Err(ERROR_NOT_OPENED));
        assert_eq!(d.open(&s, 0x1081, "Installing", CB, true, true), None);
        assert_eq!(d.bar(&s, 0, 30, None), Ok(()));
        assert_eq!(d.bar(&s, 0, 0, Some("file 2")), Ok(()));
        assert_eq!(d.bar(&s, 0, 200, None), Ok(()));
        assert_eq!(d.bar(&s, 2, 1, None), Err(ERROR_PARAM));
        assert_eq!(d.close(&s), Ok(Some(CB)));
        assert_eq!(d.close(&s), Err(ERROR_NOT_OPENED));
        assert_eq!(d.bar(&s, 0, 1, None), Err(ERROR_NOT_OPENED));
        assert_eq!(
            *s.log.borrow(),
            [
                "open 1 Installing false",
                "bar 1.0 30% None",
                "bar 1.0 30% Some(\"file 2\")",
                "bar 1.0 100% None",
                "close 1"
            ]
        );
    }

    /// A dialog without buttons was answered when it opened: closing it tells nobody again.
    #[test]
    fn a_dialog_is_answered_once() {
        let s = window();
        let mut d = Dialog::new();
        assert_eq!(d.open(&s, 0x81, "Wait", CB, true, true), Some(BUTTON_NONE));
        assert_eq!(d.close(&s), Ok(None));
        assert_eq!(d.open(&s, 0x11, "Sure?", CB, true, true), None);
        assert_eq!(d.close(&s), Ok(Some(CB)));
        s.answer.set(Some(1));
        assert_eq!(d.answered(&s), None);
    }
}

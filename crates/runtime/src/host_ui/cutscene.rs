//! START while a cutscene plays: the world stands still under a small card, Resume, Skip cutscene
//! and Settings, instead of the cutscene ending at once.
//!
//! The title says each frame that one plays ([`playing`]) and whether it may be skipped. The pad
//! asks here when START goes down ([`start_pressed`]) and keeps that press from the title. Skip
//! gives the title the START it was kept from ([`crate::libs::input::pad::skip_press`]), so the
//! title ends the cutscene its own way.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Duration;

use super::items::{Act, Done, Item, Page};
use super::menu;
use crate::clock::host_ns;

/// A title that stopped saying so has no cutscene on any more.
const FRESH: Duration = Duration::from_millis(500);
/// START's own key or button event may follow the card it opened: it doesn't close it.
const JUST: Duration = Duration::from_millis(300);

/// When the title last said one plays (host nanoseconds, 0 never), and that it may be skipped.
/// Only a hint for a press: Relaxed.
static SEEN: AtomicU64 = AtomicU64::new(0);
static MAY_SKIP: AtomicBool = AtomicBool::new(false);
/// Asked for by the pad, opened on the window's thread.
static ASKED: AtomicBool = AtomicBool::new(false);
static UP_SINCE: AtomicU64 = AtomicU64::new(0);

fn within(since: &AtomicU64, d: Duration) -> bool {
    let t = since.load(Ordering::Relaxed);
    t != 0 && u128::from(host_ns().saturating_sub(t)) < d.as_nanos()
}

/// The title, each frame: a cutscene plays, and may be skipped or not.
pub fn playing(may_skip: bool) {
    MAY_SKIP.store(may_skip, Ordering::Relaxed);
    SEEN.store(host_ns(), Ordering::Relaxed);
}

/// START went down as the title would see it. True when the card takes it.
pub fn start_pressed() -> bool {
    let mine = within(&SEEN, FRESH) && super::sdl::present() && !super::capturing();
    if mine {
        ASKED.store(true, Ordering::Release);
    }
    mine
}

/// The window's thread, each pump: opens the card that was asked for.
pub(super) fn poll() {
    if !ASKED.swap(false, Ordering::AcqRel) || super::is_open() {
        return;
    }
    UP_SINCE.store(host_ns(), Ordering::Relaxed);
    super::set_src("START in a cutscene");
    super::open_menu(true);
    menu::pause_card(MAY_SKIP.load(Ordering::Relaxed));
}

/// The menu opened a moment ago with the card, by the press whose event may only arrive now.
pub(super) fn just_opened() -> bool {
    within(&UP_SINCE, JUST)
}

fn skip() -> Done {
    crate::libs::input::pad::skip_press();
    closed()
}

const fn closed() -> Done {
    Done {
        say: String::new(),
        close: true,
    }
}

/// To the first page of settings, the world still held.
fn settings() -> Done {
    menu::go(Page::ALL[0]);
    Done::default()
}

/// The card's rows.
pub(super) fn rows(may_skip: bool) -> impl Iterator<Item = Item> {
    let row = |key, label, run| Item {
        act: Act::Run(run),
        ..Item::setting(Page::Gameplay, key, label)
    };
    [
        Some(row("resume", "Resume", closed as fn() -> Done)),
        may_skip.then(|| row("skip", "Skip cutscene", skip)),
        Some(row("settings", "Settings", settings)),
    ]
    .into_iter()
    .flatten()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_card_offers_to_skip_only_what_may_be_skipped() {
        let labels = |skip| rows(skip).map(|i| i.label).collect::<Vec<_>>();
        assert_eq!(labels(false), ["Resume", "Settings"]);
        assert_eq!(labels(true), ["Resume", "Skip cutscene", "Settings"]);
    }

    #[test]
    fn a_title_that_stops_saying_so_has_no_cutscene() {
        let since = AtomicU64::new(0);
        assert!(!within(&since, FRESH), "never said");
        since.store(host_ns(), Ordering::Relaxed);
        assert!(within(&since, FRESH));
        assert!(!within(&since, Duration::ZERO));
    }
}

//! What a public release hides: settings for features that aren't finished or verified yet.
//! The in-game menu leaves their rows out ([`crate::host_ui::items`]), the options read them as unset
//! (their defaults) whatever the settings file says ([`crate::host_options::from_env`]), and a
//! menu save leaves their lines in the file alone. Each game's launcher keeps its own side of the
//! list. `false` brings them all back.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, PoisonError};

/// Whether the release hides the [`HIDDEN`] settings.
pub const HIDE_UNFINISHED: bool = true;

/// The settings the runtime reads that the release hides.
pub const HIDDEN: &[&str] = &[
    // HDR output: a draft, never checked on an HDR display.
    "APH_HDR",
    "APH_HDR_PAPER_WHITE",
    "APH_HDR_PEAK",
    // The game's look switch (its F4 key and Look row): the game's second look isn't finished.
    "APH_LOOK",
    // The level-skip row the menu labels "(testing)".
    "APH_SKIP_CLANK",
];

/// The scene's second sample, which a game asks for ([`offer_msaa`]): not every game draws a
/// two-sample scene, and one may fold it into an anti-aliasing setting of its own.
const MSAA: &str = "APH_MSAA";
static MSAA_OFFERED: AtomicBool = AtomicBool::new(false);

/// The game offers `APH_MSAA` as a setting of its own: its menu row shows and its saved value
/// counts. Call it before the window opens, which is when the options are read.
pub fn offer_msaa() {
    MSAA_OFFERED.store(true, Ordering::Relaxed);
}

static REPLACED: Mutex<Vec<&'static str>> = Mutex::new(Vec::new());

/// The game has an option of its own for what setting `key` does: the setting reads as unset from
/// here on, so there aren't two. Call it before the window opens, as [`offer_msaa`].
pub fn replace(key: &'static str) {
    let mut all = REPLACED.lock().unwrap_or_else(PoisonError::into_inner);
    if !all.contains(&key) {
        all.push(key);
    }
}

/// Whether setting `key` is hidden in this release, not offered by the game or replaced by it.
#[must_use]
pub fn hidden(key: &str) -> bool {
    is_hidden(key, MSAA_OFFERED.load(Ordering::Relaxed))
        || REPLACED
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .contains(&key)
}

fn is_hidden(key: &str, msaa_offered: bool) -> bool {
    (HIDE_UNFINISHED && HIDDEN.contains(&key)) || (key == MSAA && !msaa_offered)
}

/// Setting `key` from the environment, or `None` when it is unset or [`hidden`].
#[must_use]
pub fn env(key: &str) -> Option<String> {
    if hidden(key) {
        None
    } else {
        std::env::var(key).ok()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hidden_keys_read_as_unset() {
        if HIDE_UNFINISHED {
            assert!(hidden("APH_HDR") && hidden("APH_LOOK"));
            assert_eq!(env("APH_HDR"), None);
        }
        // MSAA until the game asks for it.
        assert!(is_hidden(MSAA, false) && !is_hidden(MSAA, true));
        assert!(hidden(MSAA), "no test offers it");
        assert!(!hidden("APH_TEST_ONLY"));
        replace("APH_TEST_ONLY");
        assert!(hidden("APH_TEST_ONLY"), "the game has its own");
        assert!(!is_hidden("APH_FPS", false));
        assert!(!hidden("APH_DUALSENSE_PLUS") && !hidden("APH_DS_TRIGGERS"));
        assert!(!hidden("APH_DS_SWAP") && !hidden("APH_DS_RUMBLE") && !hidden("APH_FPS"));
    }
}

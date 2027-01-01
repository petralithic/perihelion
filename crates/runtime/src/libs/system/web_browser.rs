//! cellWebBrowser: there is no browser, so a page closes as soon as it opens.
//!
//! What a title needs is the system callback it gives [`cellWebBrowserInitialize`]. Quest for
//! Booty opens its manual this way, and after a new game's first save it shuts the browser down
//! and polls until the callback says so.

#![allow(non_snake_case, reason = "the firmware's names")]

use std::sync::atomic::{AtomicU32, Ordering};

use crate::hle::{CELL_OK, guest};

/// What the callback's first argument says has finished.
#[derive(Clone, Copy)]
enum Finished {
    Initializing = 1,
    ShuttingDown = 4,
    Loading = 5,
    Unloading = 7,
}

/// What a browser is said to need: 1 MB, the least a memory container is made of.
const MEMORY: u32 = 1 << 20;

/// The title's system callback; 0 for none.
static CALLBACK: AtomicU32 = AtomicU32::new(0);

/// `callback(event, session, userdata)` comes on the title's next poll of cellSysutil.
fn tell(event: Finished) {
    let callback = CALLBACK.load(Ordering::Relaxed);
    if callback != 0 {
        guest::queue(callback, &[event as u64, 0, 0]);
    }
}

/// `(callback, container)`.
pub fn cellWebBrowserInitialize(callback: u32, _container: u32) -> i32 {
    CALLBACK.store(callback, Ordering::Relaxed);
    tell(Finished::Initializing);
    CELL_OK
}

/// The configuration is the title's own memory, and nothing here reads it.
pub const fn cellWebBrowserConfig2(_config: u32, _version: u32) -> i32 {
    CELL_OK
}

/// `(config, functions)`.
pub const fn cellWebBrowserConfigSetFunction2(_config: u32, _functions: u32) -> i32 {
    CELL_OK
}

/// How large a memory container the browser wants: `(config, size out)`.
pub fn cellWebBrowserEstimate2(_config: u32, size: u32) -> i32 {
    if size != 0 {
        guest::w32(size, MEMORY);
    }
    CELL_OK
}

/// Opens a page: `(id out, config, url)`.
pub fn cellWebBrowserCreate2(_id: u32, _config: u32, _url: u32) -> i32 {
    println!("[cellWebBrowser] a page was opened; there is no browser, so it closes at once");
    tell(Finished::Loading);
    tell(Finished::Unloading);
    CELL_OK
}

/// Closes a page, which has closed already.
pub const fn cellWebBrowserDestroy2(_id: u32) -> i32 {
    CELL_OK
}

pub fn cellWebBrowserShutdown() -> i32 {
    tell(Finished::ShuttingDown);
    CELL_OK
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_title_hears_of_every_step() {
        guest::reset();
        let heard = || -> Vec<(u32, u64)> {
            guest::QUEUED.with_borrow(|q| q.iter().map(|c| (c.0, c.1[0])).collect())
        };
        cellWebBrowserInitialize(0, 0);
        cellWebBrowserShutdown();
        assert!(heard().is_empty(), "no callback to tell");

        cellWebBrowserEstimate2(0, 0x100);
        assert_eq!(guest::r32(0x100), MEMORY);
        cellWebBrowserInitialize(0x40, 0);
        cellWebBrowserCreate2(0, 0, 0);
        cellWebBrowserDestroy2(0);
        cellWebBrowserShutdown();
        assert_eq!(heard(), [1, 5, 7, 4].map(|event| (0x40, event)));
        guest::reset();
    }
}

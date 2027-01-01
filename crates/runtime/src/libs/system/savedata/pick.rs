//! Which save the player means: the save screen where the console shows its list, a choice of
//! our own where there is no window, and "Continue at start", which takes the newest save once
//! without asking.

use super::store::{Info, SaveDir, Store};
#[cfg(test)]
use crate::host_saves::Delete;
use crate::host_saves::{Entry, Icon};
#[cfg(not(test))]
use crate::host_ui::script::pick_save;
use crate::host_ui::script::{Choice, SaveScreen};
use crate::libs::codec::image::decode::{Kind, convert, decode};
use crate::libs::input::pad;
use crate::local_time;
use perihelion_photo::name::civil;
use std::sync::atomic::{AtomicBool, AtomicI32, Ordering};

/// Continue at start: the next load list picks the newest save itself, once.
pub struct AutoPick {
    armed: AtomicBool,
    /// How many armed picks load lists have used up, whether they found a save or not.
    taken: AtomicI32,
}

/// The game's.
pub static AUTO: AutoPick = AutoPick::new();

impl AutoPick {
    pub const fn new() -> Self {
        Self {
            armed: AtomicBool::new(false),
            taken: AtomicI32::new(0),
        }
    }

    pub fn arm(&self) {
        self.armed.store(true, Ordering::Release);
    }

    pub fn cancel(&self) {
        self.armed.store(false, Ordering::Release);
    }

    pub fn is_armed(&self) -> bool {
        self.armed.load(Ordering::Acquire)
    }

    pub fn taken(&self) -> i32 {
        self.taken.load(Ordering::Acquire)
    }

    /// Uses up the armed pick, if there is one.
    fn take(&self) -> bool {
        let armed = self.armed.swap(false, Ordering::AcqRel);
        if armed {
            // What is left of the pressed Cross would reach the next screen.
            pad::host_clear();
            self.taken.fetch_add(1, Ordering::AcqRel);
        }
        armed
    }
}

/// Where a title wants the list's cursor (`CELL_SAVEDATA_FOCUSPOS_*`).
const FOCUS_NAMED: u32 = 0;
const FOCUS_TAIL: u32 = 2;
const FOCUS_OLDEST: u32 = 4;
const FOCUS_NEW: u32 = 5;

/// What a title's list callback asked for.
#[derive(Debug, Default)]
pub struct Offer {
    pub saves: Vec<String>,
    /// The folder of a new save, when it offers one.
    pub new: Option<String>,
    pub focus: u32,
    pub focus_name: Option<String>,
}

#[derive(Debug, PartialEq, Eq)]
pub enum Pick {
    Save(String),
    /// The player closed the list.
    Closed,
    /// Nothing to choose from.
    Nothing,
}

#[cfg(test)]
thread_local! {
    /// The screens a test's picks asked for, and how many saves each had.
    pub static ASKED: std::cell::RefCell<Vec<(SaveScreen, usize)>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Tests have no window.
#[cfg(test)]
fn pick_save(s: SaveScreen, e: Vec<Entry>, _: Option<usize>, _: Delete) -> Option<Choice> {
    ASKED.with_borrow_mut(|a| a.push((s, e.len())));
    None
}

/// `Dec 21, 2026  17:45`.
fn when(unix: i64) -> String {
    const MONTHS: [&str; 12] = [
        "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
    ];
    if unix == 0 {
        return String::new();
    }
    let (y, mo, d, h, mi, _) = civil(unix, local_time::utc_offset(unix));
    let month = MONTHS[(mo as usize + 11) % 12];
    format!("{month} {d:02}, {y}  {h:02}:{mi:02}")
}

fn icon(save: &SaveDir) -> Option<Icon> {
    let file = save.icon()?;
    let image = decode(Kind::Png, &file, false)?;
    Some(Icon {
        w: image.width as usize,
        h: image.height as usize,
        rgba: convert(&image, 4, 255),
    })
}

/// The list's rows for the saves that are there, newest first.
fn rows(store: &Store, names: &[String]) -> Vec<Entry> {
    store
        .newest_first(names.to_vec())
        .into_iter()
        .map(|name| (store.save(&name), name))
        .filter(|(save, name)| !name.is_empty() && save.is_dir())
        .map(|(save, name)| {
            let Info {
                title,
                subtitle,
                detail,
                ..
            } = save.info();
            let text = |b: Vec<u8>| String::from_utf8_lossy(&b).into_owned();
            let mtime = save.written();
            Entry {
                dir: name,
                title: text(title),
                subtitle: text(subtitle),
                detail: text(detail),
                when: when(mtime),
                mtime,
                icon: icon(&save),
            }
        })
        .collect()
}

/// The player's choice from what the title offers. `person`: one is at the controls, and an
/// armed pick is theirs to make.
pub fn from_list(
    store: &Store,
    auto: &AutoPick,
    person: bool,
    saving: bool,
    offer: &Offer,
) -> Pick {
    let rows = rows(store, &offer.saves);
    let mut at_start = false;
    if !saving {
        if person {
            auto.cancel();
        }
        let newest = rows.iter().find(|r| store.save(&r.dir).is_loadable());
        if auto.take() {
            if let Some(save) = newest {
                println!("[cellSaveData] continue at start: loading {}", save.dir);
                return Pick::Save(save.dir.clone());
            }
            at_start = true;
            println!("[cellSaveData] continue at start: no save to load here");
        }
    }
    let new = offer.new.as_ref().filter(|_| saving);
    // A player who asks to load is told when there is nothing, as the console's list does. At
    // the start nobody asked.
    if !rows.is_empty() || new.is_some() || !(saving || at_start) {
        let last = rows.len().wrapping_sub(1);
        let named = || {
            let name = offer.focus_name.as_ref()?;
            rows.iter().position(|r| r.dir == *name)
        };
        let start = match offer.focus {
            FOCUS_NAMED => named().or_else(|| new.is_none().then_some(0)),
            FOCUS_TAIL | FOCUS_OLDEST if !rows.is_empty() => Some(last),
            FOCUS_NEW if new.is_some() => None,
            _ if rows.is_empty() => None,
            _ => Some(0),
        };
        let screen = if saving {
            SaveScreen::Save { new: new.is_some() }
        } else {
            SaveScreen::Load
        };
        let names: Vec<String> = rows.iter().map(|r| r.dir.clone()).collect();
        match pick_save(screen, rows, start, |dir| Store::player().delete(dir)) {
            Some(Choice::Closed) => return Pick::Closed,
            Some(Choice::New) => return new.cloned().map_or(Pick::Nothing, Pick::Save),
            Some(Choice::Row(i)) => {
                return names.into_iter().nth(i).map_or(Pick::Nothing, Pick::Save);
            }
            None => {} // no window
        }
    }
    unasked(store, saving, offer)
}

/// A choice with nobody to ask: the save the title points at; for a save, the new one, which
/// can't overwrite anything; for a load, the newest.
fn unasked(store: &Store, saving: bool, offer: &Offer) -> Pick {
    let focus = offer.focus_name.as_ref().filter(|n| !n.is_empty());
    let saves = store.newest_first(offer.saves.clone());
    let newest = || saves.iter().find(|n| !n.is_empty());
    focus
        .filter(|_| offer.focus == FOCUS_NAMED)
        .or_else(|| offer.new.as_ref().filter(|_| saving))
        .or_else(|| {
            if saving {
                offer.saves.first()
            } else {
                newest()
            }
        })
        .or(offer.new.as_ref())
        .or(focus)
        .map_or(Pick::Nothing, |n| Pick::Save(n.clone()))
}

/// The console's own list of saves to delete. Without a window there is nothing to show.
pub fn delete_list(store: &Store) {
    let rows = rows(store, &store.list(""));
    pick_save(SaveScreen::Delete, rows, Some(0), |dir| {
        Store::player().delete(dir)
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dates_read_as_a_person_writes_them() {
        assert_eq!(when(0), "");
        // Noon UTC on 5 March 2026 is the 5th or 6th everywhere.
        let s = when(1_772_712_000);
        assert!(s.starts_with("Mar 0") && s.contains(", 2026  "), "{s}");
    }
}

//! The Settings menu's rows: what they are ([`Item`]) and the values behind them.
//!
//! A game registers its whole menu once, from one table ([`register`]): the runtime has no rows
//! of its own. A row is a setting of settings.txt by its key, one of the game's own options
//! ([`Act::Game`]), a page behind the page ([`Act::Open`]) or something to do ([`Act::Run`]).
//!
//! A setting's value is its text in settings.txt. The ones the runtime keeps as numbers
//! (`HostOptions`) are read back from there, so F3, F11 and a dragged window show at once; the
//! rest are kept here. What a row changes is saved on its own line and nothing else is
//! ([`changed_lines`]), so a default that changes in an update still reaches players who never
//! touched the row.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

/// The menu's pages, in order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Page {
    Display,
    Graphics,
    Sound,
    Controls,
    Gameplay,
    Accessibility,
    Saves,
    Advanced,
    /// Restart and quit, at the foot of the menu.
    Quit,
}

impl Page {
    pub const ALL: [Self; 9] = [
        Self::Display,
        Self::Graphics,
        Self::Sound,
        Self::Controls,
        Self::Gameplay,
        Self::Accessibility,
        Self::Saves,
        Self::Advanced,
        Self::Quit,
    ];

    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Display => "Display",
            Self::Graphics => "Graphics",
            Self::Sound => "Sound",
            Self::Controls => "Controls",
            Self::Gameplay => "Gameplay",
            Self::Accessibility => "Accessibility",
            Self::Saves => "Saves",
            Self::Advanced => "Advanced",
            Self::Quit => "Quit",
        }
    }

    /// The page called `name`.
    #[must_use]
    pub fn named(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|p| p.name() == name)
    }
}

/// A page behind a page.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Sub {
    Trophies,
    /// Backing up and syncing saves (`saves_page`).
    Sync,
    /// The game's cheats (`host_cheats`).
    Cheats,
    /// START in a cutscene ([`super::cutscene`]): resume, skip it when `true`, settings.
    Paused(bool),
    /// Rows of their own, under this heading: the items whose `sub` says so.
    Rows(&'static str),
    /// A question over the page it came from ([`Ask`]).
    Ask,
}

impl Sub {
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Trophies => "Trophies",
            Self::Sync => "Back up and sync",
            Self::Cheats => "Cheats",
            Self::Paused(_) => "Paused",
            Self::Rows(n) => n,
            Self::Ask => "",
        }
    }
}

/// What a row's press did.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Done {
    /// What the row says for a few seconds ("" for nothing).
    pub say: String,
    /// The menu closes, so the player sees what it did.
    pub close: bool,
}

/// A question to answer before a row's choice counts: a box over the menu, its last button Back.
#[derive(Clone, Debug)]
pub struct Ask {
    pub title: String,
    pub text: String,
    pub answers: Vec<Answer>,
}

/// A button of an [`Ask`].
#[derive(Clone, Debug)]
pub struct Answer {
    pub label: String,
    /// Runs on the menu's thread, as [`Act::Run`].
    pub run: fn() -> Next,
}

/// What an [`Answer`] leaves.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Next {
    /// The question stays, and its button says this.
    Stay(String),
    /// It is answered: back to where it came from.
    Leave,
}

/// What a row is.
#[derive(Clone, Copy, Debug)]
pub enum Act {
    /// A setting in settings.txt, by its key.
    Setting,
    /// One of the game's own options, by its key: its value now (`None` while the game has none
    /// to show: the row is greyed), and a change to it.
    Game {
        get: fn(&str) -> Option<String>,
        set: fn(&str, &str),
    },
    /// A page. With choices, the row is the setting's too and shows its value: the page has an
    /// [`Act::Pick`] for each.
    Open(Sub),
    /// One value of setting `of`, on a row of its own. `ask` may have a question first; whoever
    /// answers it sets the value ([`choose`]).
    Pick {
        of: &'static str,
        value: &'static str,
        ask: fn() -> Option<Ask>,
    },
    /// Runs on the menu's thread: it should only queue work for the game's threads.
    Run(fn() -> Done),
    /// The keys or buttons for something the player does (`APH_BIND_*`, `APH_PAD_*`): the next
    /// one pressed. Its value "" is the runtime's own.
    Bind(Device),
    /// Only something to read.
    Note,
}

/// What a [`Act::Bind`] row takes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Device {
    /// Keys and mouse buttons.
    Keys,
    Pad,
}

impl Device {
    /// The settings' prefix.
    #[must_use]
    pub const fn prefix(self) -> &'static str {
        match self {
            Self::Keys => "APH_BIND_",
            Self::Pad => "APH_PAD_",
        }
    }
}

/// `(value, label)`.
pub type Choice = (&'static str, &'static str);
/// `(value, the settings it stands for)`.
pub type Bundle = (&'static str, &'static [(&'static str, &'static str)]);

/// One row.
#[derive(Clone, Copy, Debug)]
pub struct Item {
    pub page: Page,
    /// The page behind it that the row is on instead ([`Sub::Rows`]), "" for none.
    pub sub: &'static str,
    pub key: &'static str,
    pub label: &'static str,
    /// What it does, in a sentence or two.
    pub help: &'static str,
    pub default: &'static str,
    /// In the order a step takes them.
    pub choices: &'static [Choice],
    /// A bar from the first choice to the last.
    pub bar: bool,
    /// The game has to start again for a change to show.
    pub restart: bool,
    /// Shown only while this setting has this value.
    pub when: Option<(&'static str, &'static str)>,
    /// A row for several settings at once: what each choice sets.
    pub bundle: &'static [Bundle],
    pub act: Act,
}

impl Item {
    /// A setting's row; the rest of the fields as most rows have them.
    #[must_use]
    pub const fn setting(page: Page, key: &'static str, label: &'static str) -> Self {
        Self {
            page,
            sub: "",
            key,
            label,
            help: "",
            default: "",
            choices: &[],
            bar: false,
            restart: false,
            when: None,
            bundle: &[],
            act: Act::Setting,
        }
    }

    /// It has a value in settings.txt with choices of its own.
    pub(super) const fn is_setting(&self) -> bool {
        match self.act {
            Act::Setting => true,
            Act::Open(_) => !self.key.is_empty() && !self.choices.is_empty(),
            _ => false,
        }
    }

    /// The settings in settings.txt behind the row.
    fn keys(&self) -> impl Iterator<Item = &'static str> {
        let own = (self.is_setting() || matches!(self.act, Act::Bind(_))) && self.bundle.is_empty();
        own.then_some(self.key).into_iter().chain(
            self.bundle
                .first()
                .into_iter()
                .flat_map(|b| b.1.iter().map(|&(k, _)| k)),
        )
    }
}

/// A setting that decides others while it is on (a power saver): they show what it makes them,
/// greyed.
#[derive(Clone, Copy, Debug)]
pub struct Holder {
    pub key: &'static str,
    pub on: &'static str,
    /// What its rows say about it.
    pub why: &'static str,
    pub sets: &'static [(&'static str, &'static str)],
}

/// The settings the runtime keeps itself: read and written as text, by key.
pub trait Host: Sync {
    /// The value now; `None` for a key that isn't the runtime's.
    fn get(&self, key: &str) -> Option<String>;
    /// Changes it, at once where it can.
    fn set(&self, key: &str, value: &str);
    /// What it makes of text `v` for `key`, as [`Host::get`] would give it back.
    fn normal(&self, key: &str, v: &str) -> Option<String>;
    /// The choices this machine has, when they aren't the table's.
    fn choices(&self, key: &str) -> Option<Vec<(String, String)>>;
}

/// A setting's text as the game started with it, and now.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Value {
    start: String,
    now: String,
    /// It has been changed since the start: its line in settings.txt is the menu's.
    touched: bool,
}

#[derive(Default)]
struct State {
    items: Vec<Item>,
    holder: Option<Holder>,
    values: BTreeMap<&'static str, Value>,
    /// What a row said after a press, and until when.
    said: Option<(&'static str, String, Instant)>,
}

static STATE: Mutex<Option<State>> = Mutex::new(None);

fn with<R>(f: impl FnOnce(&mut State) -> R) -> R {
    let mut g: MutexGuard<'_, Option<State>> = STATE.lock().unwrap_or_else(PoisonError::into_inner);
    f(g.get_or_insert_default())
}

/// How long a row says what its press did.
const SAY_FOR: Duration = Duration::from_secs(7);

/// Whether two texts are the same value: "1.00" is "1", "On" is "on".
#[must_use]
pub fn same(a: &str, b: &str) -> bool {
    a.eq_ignore_ascii_case(b)
        || matches!((a.parse::<f64>(), b.parse::<f64>()), (Ok(x), Ok(y)) if (x - y).abs() < 1e-6)
}

/// The menu's rows, in the order they show, each at the value `value_of` gives for its key
/// (normally the environment's, where the launcher puts settings.txt). Replaces what was there.
pub fn register_with(
    items: Vec<Item>,
    holder: Option<Holder>,
    value_of: impl Fn(&str) -> Option<String>,
) {
    with(|s| {
        s.values.clear();
        for it in &items {
            for k in it.keys() {
                // Its own row's, else what the default of the row for several sets.
                let def = items
                    .iter()
                    .find(|i| i.key == k && i.is_setting())
                    .map(|i| i.default)
                    .or_else(|| {
                        let sets = it.bundle.iter().find(|b| b.0 == it.default)?.1;
                        sets.iter().find(|s| s.0 == k).map(|s| s.1)
                    })
                    .unwrap_or("");
                let v = value_of(k)
                    .filter(|v| !v.is_empty())
                    .unwrap_or_else(|| def.into());
                s.values.insert(
                    k,
                    Value {
                        start: v.clone(),
                        now: v,
                        touched: false,
                    },
                );
            }
        }
        s.items = items;
        s.holder = holder;
    });
}

/// [`register_with`] the environment's values, but the player's own from settings.txt for what
/// `holder` holds: the launcher gave the game the holder's.
pub fn register(items: Vec<Item>, holder: Option<Holder>) {
    let file = std::env::var_os("APH_SETTINGS_FILE")
        .and_then(|p| std::fs::read(p).ok())
        .map(|b| String::from_utf8_lossy(&b).into_owned())
        .unwrap_or_default();
    register_with(items, holder, |k| std::env::var(k).ok());
    if let Some(h) = holder {
        with(|s| {
            for (k, _) in h.sets {
                if let (Some(v), Some(l)) = (s.values.get_mut(k), line(&file, k)) {
                    v.now = l.into();
                }
            }
        });
    }
}

/// `key`'s value in a settings file.
fn line<'a>(file: &'a str, key: &str) -> Option<&'a str> {
    file.lines()
        .find_map(|l| l.strip_prefix(key)?.strip_prefix('='))
        .map(str::trim)
}

/// The rows on `page` (`sub` "") or on the page behind it called `sub`, hidden ones left out.
#[must_use]
pub fn shown(h: &dyn Host, page: Page, sub: &str) -> Vec<Item> {
    let items: Vec<Item> = with(|s| {
        s.items
            .iter()
            .filter(|i| i.page == page && i.sub == sub)
            .copied()
            .collect()
    });
    items
        .into_iter()
        .filter(|i| i.when.is_none_or(|(k, v)| same(&value(h, k), v)))
        .collect()
}

/// Every row there is.
#[must_use]
pub fn all() -> Vec<Item> {
    with(|s| s.items.clone())
}

/// Setting `key`'s value: as it will be saved, whatever holds it.
#[must_use]
pub fn value(h: &dyn Host, key: &str) -> String {
    let own = with(|s| s.values.get(key).map(|v| v.now.clone()));
    // The runtime's numbers come first: something else may have changed them. But two texts can
    // be one number to it ("" and "en"), and the row's is what the player picked.
    match (h.get(key), own) {
        (Some(n), Some(v)) => {
            if h.normal(key, &v).is_some_and(|m| same(&m, &n)) {
                v
            } else {
                n
            }
        }
        (Some(n), None) => n,
        (None, Some(v)) => v,
        (None, None) => String::new(),
    }
}

/// The setting holding `key` now, and the value it gives it.
#[must_use]
pub fn held(h: &dyn Host, key: &str) -> Option<(&'static str, &'static str)> {
    let holder = with(|s| s.holder)?;
    let v = holder.sets.iter().find(|(k, _)| *k == key)?.1;
    same(&value(h, holder.key), holder.on).then_some((v, holder.why))
}

/// Row `it`'s value: a setting's text, a bundle's choice ("" for none of them), the game's own
/// (`None` while it has none).
#[must_use]
pub fn row_value(h: &dyn Host, it: &Item) -> Option<String> {
    match it.act {
        Act::Game { get, .. } => get(it.key),
        Act::Setting if !it.bundle.is_empty() => Some(
            it.bundle
                .iter()
                .find(|(_, sets)| sets.iter().all(|(k, v)| same(&value(h, k), v)))
                .map_or_else(String::new, |b| b.0.into()),
        ),
        Act::Bind(_) => Some(value(h, it.key)),
        _ if it.is_setting() => {
            Some(held(h, it.key).map_or_else(|| value(h, it.key), |(v, _)| v.into()))
        }
        _ => Some(String::new()),
    }
}

/// Row `it`'s choices on this machine.
#[must_use]
pub fn choices(h: &dyn Host, it: &Item) -> Vec<(String, String)> {
    h.choices(it.key).unwrap_or_else(|| {
        it.choices
            .iter()
            .map(|&(v, l)| (v.to_owned(), l.to_owned()))
            .collect()
    })
}

/// Sets row `it` to `v`: true when that changed something.
pub fn set_row(h: &dyn Host, it: &Item, v: &str) -> bool {
    if row_value(h, it).is_none_or(|now| same(&now, v) && !(now.is_empty() && !v.is_empty())) {
        return false;
    }
    match it.act {
        Act::Game { set, .. } => {
            set(it.key, v);
            return true;
        }
        Act::Bind(_) => {}
        _ if it.is_setting() => {}
        _ => return false,
    }
    if it.bundle.is_empty() {
        set(h, it.key, v);
        return true;
    }
    let Some((_, sets)) = it.bundle.iter().find(|b| b.0 == v) else {
        return false;
    };
    for (k, v) in *sets {
        set(h, k, v);
    }
    true
}

/// Sets setting `key`.
pub fn set(h: &dyn Host, key: &str, v: &str) {
    if !same(&value(h, key), v) || h.get(key).is_none() {
        h.set(key, v);
    }
    with(|s| {
        if let Some(x) = s.values.get_mut(key) {
            v.clone_into(&mut x.now);
            x.touched = true;
            // What a player changed, for bug reports.
            eprintln!("[settings] {key}={v}");
        }
    });
    if [Device::Keys, Device::Pad]
        .iter()
        .any(|d| key.starts_with(d.prefix()))
    {
        BINDINGS.fetch_add(1, Ordering::Release);
    }
}

/// Sets setting `key` and has it saved, from any thread: a question was answered, or what it was
/// about has arrived.
pub fn choose(key: &str, v: &str) {
    set(&super::Own, key, v);
    super::mark_dirty();
    super::game_menu::touch();
}

/// Counts the changes to keys and buttons.
static BINDINGS: AtomicU32 = AtomicU32::new(0);

/// How often the player changed a key or a button: what reads them reads them again.
#[inline]
#[must_use]
pub fn bindings() -> u32 {
    BINDINGS.load(Ordering::Acquire)
}

/// Setting `key` as the player changed it since the start; `None` for one left alone.
#[must_use]
pub fn picked(key: &str) -> Option<String> {
    with(|s| {
        s.values
            .get(key)
            .filter(|v| v.touched)
            .map(|v| v.now.clone())
    })
}

/// The keys or inputs behind binding `key` now, by their settings names.
#[must_use]
pub fn bound(h: &dyn Host, d: Device, key: &str) -> Vec<String> {
    let v = value(h, key);
    let name = key.strip_prefix(d.prefix()).unwrap_or(key);
    let list = if v.is_empty() {
        match d {
            Device::Keys => crate::libs::input::pad::kbm::default_keys(name),
            Device::Pad => crate::libs::input::pad::remap::default_inputs(name),
        }
        .unwrap_or("")
    } else {
        &v
    };
    crate::libs::input::pad::kbm::entries(list)
        .into_iter()
        .filter(|e| !e.is_empty() && !e.eq_ignore_ascii_case("none"))
        .map(|e| if e == "," { "Comma" } else { e }.to_owned())
        .collect()
}

/// One step along row `it`'s choices, `dir` -1 or +1: past the end a list starts over and a bar
/// stays. True when that changed something.
pub fn step(h: &dyn Host, it: &Item, dir: i32) -> bool {
    let all = choices(h, it);
    let Some(now) = row_value(h, it).filter(|_| !all.is_empty()) else {
        return false;
    };
    let n = all.len();
    let next = match all.iter().position(|(v, _)| same(v, &now)) {
        Some(i) if it.bar => {
            if dir > 0 {
                (i + 1).min(n - 1)
            } else {
                i.saturating_sub(1)
            }
        }
        Some(i) => {
            if dir > 0 {
                (i + 1) % n
            } else {
                (i + n - 1) % n
            }
        }
        // Not one of them (a line written by hand): the nearest number that way, else an end.
        None => {
            let num = |t: &str| t.parse::<f64>().ok();
            let past = num(&now).and_then(|x| {
                let on = |v: &String| num(v).is_some_and(|y| if dir > 0 { y > x } else { y < x });
                if dir > 0 {
                    all.iter().position(|(v, _)| on(v))
                } else {
                    all.iter().rposition(|(v, _)| on(v))
                }
            });
            past.unwrap_or(if dir > 0 { 0 } else { n - 1 })
        }
    };
    set_row(h, it, &all[next].0)
}

/// Whether row `it` is as the game comes. Something with no default counts as such.
#[must_use]
pub fn is_default(h: &dyn Host, it: &Item) -> bool {
    let has = it.is_setting() || matches!(it.act, Act::Game { .. } | Act::Bind(_));
    !has || row_value(h, it).is_none_or(|v| same(&v, it.default)) || held(h, it.key).is_some()
}

/// Whether row `it` waits for the game to start again.
#[must_use]
pub fn waiting(h: &dyn Host, it: &Item) -> bool {
    it.restart
        && it.keys().any(|k| {
            let now = value(h, k);
            held(h, k).is_none() && with(|s| s.values.get(k).is_some_and(|v| !same(&v.start, &now)))
        })
}

/// How many rows wait for that.
#[must_use]
pub fn waiting_count(h: &dyn Host) -> usize {
    all().iter().filter(|i| waiting(h, i)).count()
}

/// The row said this.
pub fn say(key: &'static str, what: String) {
    with(|s| s.said = (!what.is_empty()).then(|| (key, what, Instant::now() + SAY_FOR)));
}

/// What row `key` is saying.
#[must_use]
pub fn saying(key: &str) -> Option<String> {
    with(|s| {
        s.said
            .as_ref()
            .filter(|(k, _, until)| *k == key && Instant::now() < *until)
            .map(|(_, t, _)| t.clone())
    })
}

/// The `KEY=value` lines of the settings changed since the start.
#[must_use]
pub fn changed_lines() -> Vec<String> {
    with(|s| {
        s.values
            .iter()
            .filter(|(_, v)| v.touched)
            .map(|(k, v)| format!("{k}={}", v.now))
            .collect()
    })
}

/// Whether the menu has a row for `key`.
#[must_use]
pub fn has(key: &str) -> bool {
    with(|s| s.values.contains_key(key))
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use std::sync::atomic::{AtomicI32, Ordering};

    /// One number of the runtime's, `NUM`; everything else is the menu's.
    pub struct OneNumber(pub AtomicI32);
    impl Host for OneNumber {
        fn get(&self, key: &str) -> Option<String> {
            (key == "NUM").then(|| self.0.load(Ordering::Relaxed).to_string())
        }
        fn set(&self, key: &str, value: &str) {
            if key == "NUM" {
                self.0.store(value.parse().unwrap_or(0), Ordering::Relaxed);
            }
        }
        fn normal(&self, key: &str, v: &str) -> Option<String> {
            (key == "NUM").then(|| v.parse::<i32>().unwrap_or(0).to_string())
        }
        fn choices(&self, _: &str) -> Option<Vec<(String, String)>> {
            None
        }
    }

    const ON_OFF: &[Choice] = &[("0", "Off"), ("1", "On")];

    fn table() -> Vec<Item> {
        let g = |key, label| Item::setting(Page::Graphics, key, label);
        vec![
            Item {
                default: "1",
                choices: &[("0", "None"), ("1", "One"), ("2", "Two")],
                restart: true,
                ..g("NUM", "A number")
            },
            Item {
                default: "",
                choices: &[("", "As the system"), ("en", "English"), ("fr", "French")],
                ..g("WORD", "A word")
            },
            Item {
                default: "0",
                choices: ON_OFF,
                when: Some(("WORD", "fr")),
                ..g("DEEP", "Only in French")
            },
            Item {
                default: "50",
                choices: &[("0", "0%"), ("50", "50%"), ("100", "100%")],
                bar: true,
                ..g("BAR", "A bar")
            },
            Item {
                default: "0",
                choices: ON_OFF,
                ..g("SAVER", "Saver")
            },
            Item {
                default: "plain",
                choices: &[("plain", "Plain"), ("rich", "Rich")],
                bundle: &[
                    ("plain", &[("NUM", "1"), ("BAR", "50")]),
                    ("rich", &[("NUM", "2"), ("BAR", "100")]),
                ],
                ..g("", "Both at once")
            },
        ]
    }

    const SAVER: Holder = Holder {
        key: "SAVER",
        on: "1",
        why: "The saver sets this.",
        sets: &[("BAR", "0")],
    };

    /// The registry is one: its tests take turns.
    pub fn turn() -> MutexGuard<'static, ()> {
        static ONE: Mutex<()> = Mutex::new(());
        ONE.lock().unwrap_or_else(PoisonError::into_inner)
    }

    #[test]
    fn rows_step_hide_hold_and_wait() {
        let _t = turn();
        let h = OneNumber(AtomicI32::new(1));
        register_with(table(), Some(SAVER), |k| (k == "BAR").then(|| "70".into()));
        let row = |label: &str| *all().iter().find(|i| i.label == label).unwrap();
        let (num, word, bar) = (row("A number"), row("A word"), row("A bar"));
        assert_eq!(
            shown(&h, Page::Graphics, "").len(),
            5,
            "the French row hides"
        );
        assert!(is_default(&h, &num) && !is_default(&h, &bar));

        // A list goes round, a bar stops, and a value between two goes to the next.
        assert!(step(&h, &num, 1) && step(&h, &num, 1));
        assert_eq!(value(&h, "NUM"), "0");
        assert!(waiting(&h, &num));
        assert_eq!(waiting_count(&h), 1);
        assert!(step(&h, &bar, 1));
        assert_eq!(value(&h, "BAR"), "100");
        assert!(!step(&h, &bar, 1), "a bar's end");

        assert!(step(&h, &word, -1));
        assert_eq!(value(&h, "WORD"), "fr");
        assert_eq!(shown(&h, Page::Graphics, "").len(), 6);

        // Changed from outside (a key, a dragged window): the row follows.
        h.set("NUM", "2");
        assert_eq!(row_value(&h, &num).as_deref(), Some("2"));
        let both = row("Both at once");
        assert_eq!(row_value(&h, &both).as_deref(), Some("rich"));
        assert!(step(&h, &both, 1));
        assert_eq!(
            (value(&h, "NUM"), value(&h, "BAR")),
            ("1".into(), "50".into())
        );
        assert!(!waiting(&h, &num), "back where it started");

        // Held: greyed at the holder's value, the player's own kept.
        assert!(step(&h, &row("Saver"), 1));
        assert_eq!(row_value(&h, &bar).as_deref(), Some("0"));
        assert_eq!(value(&h, "BAR"), "50");
        assert!(held(&h, "BAR").is_some() && held(&h, "NUM").is_none());

        let lines = changed_lines();
        assert_eq!(
            lines,
            ["BAR=50", "NUM=1", "SAVER=1", "WORD=fr"],
            "DEEP was never touched"
        );
    }

    #[test]
    fn values_compare_as_the_game_reads_them() {
        assert!(same("1.00", "1") && same("On", "on") && same("", ""));
        assert!(!same("", "0") && !same("a", "b") && !same("1", "1.5"));
        assert_eq!(line("#A=1\nA=2\r\nAB=3\n", "A"), Some("2"));
    }
}

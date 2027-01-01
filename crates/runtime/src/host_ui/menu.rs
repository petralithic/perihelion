//! The Settings menu: where the player is in it, what shows there ([`view`]), and what a press
//! does ([`press`], [`pick`]). The rows and their values are [`super::items`]'s, the picture
//! [`super::layout`]'s.
//!
//! A change applies at once and is saved. A row that needs the game to start again says so and
//! waits; "Apply and restart" comes after the last row while any does.

use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant, SystemTime};

use super::items::{self, Act, Ask, Device, Host, Item, Next, Page, Sub};
use super::words::{fill, joined, tr, tr_text};
use crate::host_cheats;

/// What a press on a pad, a key or a button on the screen means here.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Press {
    Up,
    Down,
    Left,
    Right,
    Ok,
    Back,
    PrevPage,
    NextPage,
    /// The row picked, or every row of the page, as the game comes.
    ResetRow,
    ResetPage,
}

/// What the caller has to do after a press.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Then {
    Nothing,
    /// A setting changed: it wants saving.
    Changed,
    Close,
    Restart,
    Quit,
}

/// What a second press confirms.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Armed {
    Restart,
    Quit,
    ResetPage,
}

/// Whether leaving the game now is worth a question: it loses more than a few minutes, or
/// nobody knows how much.
fn asks(age: Option<u64>) -> bool {
    age.is_none_or(|m| m >= OLD_SAVE_MIN)
}

/// A question that is up, where it came from, and what a button of it said.
#[derive(Clone, Debug)]
struct Asked {
    ask: Ask,
    sub: Option<Sub>,
    sel: usize,
    said: Option<(usize, String)>,
}

/// Where the player is.
#[derive(Clone, Debug)]
pub(super) struct Place {
    page: Page,
    sub: Option<Sub>,
    /// The row picked: one past the last is "Apply and restart".
    sel: usize,
    /// The row picked on the page, while on a page behind it.
    sel_under: usize,
    armed: Option<Armed>,
    /// The row picked waits for a key or a button, until then; `true` adds it to the others.
    asking: Option<(Device, bool, Instant)>,
    /// The page behind the page is up by itself: Back closes the menu.
    alone: bool,
    /// With [`Sub::Ask`].
    asked: Option<Asked>,
}

impl Place {
    /// Back to where the question came from.
    fn answered(&mut self) {
        if let Some(a) = self.asked.take() {
            (self.sub, self.sel, self.armed) = (a.sub, a.sel, None);
        }
    }
}

/// How long a row waits for a key.
const ASK_FOR: Duration = Duration::from_secs(5);
/// Keys or buttons a row takes.
const MOST_KEYS: usize = 4;

static PLACE: Mutex<Place> = Mutex::new(Place {
    page: Page::Display,
    sub: None,
    sel: 0,
    sel_under: 0,
    armed: None,
    asking: None,
    alone: false,
    asked: None,
});

fn place() -> MutexGuard<'static, Place> {
    PLACE.lock().unwrap_or_else(PoisonError::into_inner)
}

/// How a row shows and works.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Kind {
    /// A heading.
    Head,
    /// A choice, stepped with Left and Right.
    Choice,
    /// A bar, this full.
    Bar(f32),
    /// Opens a page.
    Open,
    /// Does something.
    Do,
    /// The keys for it.
    Keys,
    /// The controller buttons for it: the value is their settings names, with commas.
    Buttons,
    Note,
}

/// One row as it shows.
#[derive(Clone, Debug, PartialEq)]
pub struct Row {
    pub kind: Kind,
    pub label: String,
    pub value: String,
    pub help: String,
    /// It isn't as the game comes.
    pub changed: bool,
    /// It can be changed now.
    pub live: bool,
    /// Something is off with it (a key used twice).
    pub warn: bool,
}

/// What shows.
#[derive(Clone, Debug, PartialEq)]
pub struct View {
    /// The question's, "" on a page.
    pub title: String,
    pub page: Page,
    pub sub: Option<Sub>,
    pub rows: Vec<Row>,
    pub sel: usize,
    /// Rows that wait for a restart, and what the line beside the button says.
    pub waiting: usize,
    pub note: String,
    /// The same in a few words, for a small screen.
    pub saved: String,
    /// What the row picked does.
    pub help: String,
}

const RESTART: &str = "restart";
const QUIT: &str = "quit";

/// The rows at the foot of the menu, the same for every game.
const FOOT: [Item; 2] = [
    Item {
        act: Act::Note,
        ..Item::setting(Page::Quit, RESTART, "Restart game")
    },
    Item {
        act: Act::Note,
        ..Item::setting(Page::Quit, QUIT, "Quit game")
    },
];

/// A row before it is drawn: a setting's, a cheat's or a question's button.
enum From {
    Item(Item),
    Cheat(i32),
    Button(Row),
}

/// The question's buttons, and Back.
fn buttons(a: &Asked) -> impl Iterator<Item = Row> {
    let labels = a.ask.answers.iter().map(|b| b.label.clone());
    labels
        .chain([tr("Back").to_owned()])
        .enumerate()
        .map(|(i, label)| Row {
            kind: Kind::Do,
            label,
            value: (a.said.as_ref().filter(|s| s.0 == i)).map_or_else(String::new, |s| s.1.clone()),
            help: String::new(),
            changed: false,
            live: true,
            warn: false,
        })
}

/// Older than this, the last save is worth a second press.
const OLD_SAVE_MIN: u64 = 5;

/// How long ago the last save was, in whole minutes.
fn save_age(now: SystemTime) -> Option<u64> {
    #[cfg(not(test))]
    let at = crate::libs::system::savedata::last_written()?;
    #[cfg(test)]
    let at = tests::LAST_SAVE.lock().ok().and_then(|t| *t)?;
    now.duration_since(at).ok().map(|d| d.as_secs() / 60)
}

/// "12 minutes ago".
fn ago(min: u64) -> String {
    let some = |n: u64, [one, more]: [&'static str; 2]| {
        fill(if n == 1 { one } else { more }, &[&n.to_string()])
    };
    match min {
        0 => tr("less than a minute ago").into(),
        1..60 => some(min, ["{} minute ago", "{} minutes ago"]),
        60..1440 => some(min / 60, ["{} hour ago", "{} hours ago"]),
        _ => some(min / 1440, ["{} day ago", "{} days ago"]),
    }
}

/// Where a restart or quitting leaves the player.
fn last_save(age: Option<u64>, quit: bool) -> String {
    let back = if quit {
        "Next time you'll be back at your last save, {}."
    } else {
        "You'll be back at your last save, {}."
    };
    age.map_or_else(
        || tr("There is no save yet: you would start over.").into(),
        |m| fill(back, &[&ago(m)]),
    )
}

fn list(h: &dyn Host, page: Page, sub: Option<Sub>) -> Vec<From> {
    match sub {
        Some(Sub::Ask) => (place().asked.iter().flat_map(buttons))
            .map(From::Button)
            .collect(),
        Some(Sub::Cheats) => host_cheats::ROWS.iter().map(|r| From::Cheat(r.0)).collect(),
        Some(Sub::Trophies | Sub::Sync) => Vec::new(),
        Some(Sub::Paused(skip)) => super::cutscene::rows(skip).map(From::Item).collect(),
        Some(Sub::Rows(name)) => items::shown(h, page, name)
            .into_iter()
            .map(From::Item)
            .collect(),
        None if page == Page::Quit => FOOT.into_iter().map(From::Item).collect(),
        None => items::shown(h, page, "")
            .into_iter()
            .map(From::Item)
            .collect(),
    }
}

/// A sentence more, after a space.
fn and(help: &str, more: &str) -> String {
    if help.is_empty() {
        more.into()
    } else {
        format!("{help} {more}")
    }
}

#[allow(clippy::cast_precision_loss, reason = "a handful of choices")]
fn row(h: &dyn Host, f: &From, armed: Option<Armed>, taken: &Taken) -> Row {
    let it = match f {
        From::Item(it) => it,
        From::Cheat(id) => return cheat_row(*id),
        From::Button(r) => return r.clone(),
    };
    let mut r = Row {
        kind: Kind::Note,
        label: tr(it.label).into(),
        value: String::new(),
        help: tr(it.help).into(),
        changed: false,
        live: true,
        warn: false,
    };
    match it.act {
        Act::Bind(d) => bind_row(h, it, d, taken, &mut r),
        Act::Open(_) => {
            r.kind = Kind::Open;
            if it.is_setting() {
                let now = items::row_value(h, it).unwrap_or_default();
                let all = items::choices(h, it);
                let named = all.iter().find(|(v, _)| items::same(v, &now));
                r.value = named.map_or(now, |(_, label)| tr_text(label));
                r.changed = !items::is_default(h, it);
                if it.restart {
                    r.help = and(&r.help, tr("Changes after a restart."));
                }
            }
        }
        Act::Pick { of, value, .. } => {
            r.kind = Kind::Do;
            r.value = match items::saying(it.key) {
                Some(said) => tr_text(&said),
                None if items::same(&items::value(h, of), value) => tr("In use").into(),
                None => String::new(),
            };
            if let Some((_, why)) = items::held(h, of) {
                (r.live, r.help) = (false, tr(why).into());
            }
        }
        Act::Run(_) => {
            r.kind = Kind::Do;
            r.value = tr_text(&items::saying(it.key).unwrap_or_default());
        }
        Act::Note => {
            let sure = match it.key {
                RESTART => Some(Armed::Restart),
                QUIT => Some(Armed::Quit),
                _ => return r,
            };
            r.kind = Kind::Do;
            r.help = last_save(save_age(SystemTime::now()), it.key == QUIT);
            if armed == sure {
                r.value = tr("Press again").into();
            }
        }
        Act::Setting | Act::Game { .. } => {
            let all = items::choices(h, it);
            let now = items::row_value(h, it);
            r.changed = !items::is_default(h, it);
            r.kind = Kind::Choice;
            let at = now.as_deref().and_then(|n| {
                let exact = all.iter().position(|(v, _)| items::same(v, n));
                exact.or_else(|| nearest(&all, n).filter(|_| it.bar))
            });
            r.value = match (&now, at) {
                (_, Some(i)) => tr_text(&all[i].1),
                (Some(v), None) if !it.bundle.is_empty() && v.is_empty() => tr("Custom").into(),
                (Some(v), None) => v.clone(),
                (None, None) => {
                    r.live = false;
                    r.help = and(tr(it.help), tr("It can be changed once a game is loaded."));
                    "–".into()
                }
            };
            if it.bar && all.len() > 1 {
                r.kind = Kind::Bar(at.unwrap_or(0) as f32 / (all.len() - 1) as f32);
            }
            if let Some((_, why)) = items::held(h, it.key) {
                (r.live, r.help) = (false, tr(why).into());
            } else if it.restart {
                r.help = and(&r.help, tr("Changes after a restart."));
            }
        }
    }
    r
}

/// The choice nearest to number `now`: a bar's value can be between two.
fn nearest(all: &[(String, String)], now: &str) -> Option<usize> {
    let now: f64 = now.parse().ok()?;
    let far = |v: &str| v.parse::<f64>().map_or(f64::MAX, |v| (v - now).abs());
    (0..all.len()).min_by(|&a, &b| far(&all[a].0).total_cmp(&far(&all[b].0)))
}

fn cheat_row(id: i32) -> Row {
    let &(_, kind, label) = host_cheats::ROWS
        .iter()
        .find(|r| r.0 == id)
        .unwrap_or(&host_cheats::ROWS[0]);
    Row {
        kind,
        label: tr(label).into(),
        value: tr_text(&host_cheats::value(id).unwrap_or_default()),
        help: String::new(),
        changed: false,
        live: true,
        warn: false,
    }
}

/// The setting behind a binding's row. The bumpers and triggers can be swapped, and fire moved to
/// R2, on top of the buttons: the row named Fire is always what fires.
fn bind_key(h: &dyn Host, it: &Item) -> &'static str {
    const L1: &str = "APH_PAD_L1";
    const L2: &str = "APH_PAD_L2";
    const R1: &str = "APH_PAD_R1";
    const R2: &str = "APH_PAD_R2";
    let shoulders = items::same(&items::value(h, "APH_SWAP_SHOULDERS"), "1");
    let fire = items::same(&items::value(h, "APH_FIRE_BUTTON"), "r2");
    match it.key {
        L1 if shoulders => L2,
        L2 if shoulders => L1,
        R1 if shoulders != fire => R2,
        R2 if shoulders != fire => R1,
        k => k,
    }
}

/// What every key and button does now, read once for all the rows of a page.
#[derive(Default)]
struct Taken {
    keys: std::cell::OnceCell<Vec<Use>>,
    pad: std::cell::OnceCell<Vec<Use>>,
}

struct Use {
    key: &'static str,
    label: &'static str,
    by: Vec<String>,
}

impl Taken {
    fn of(&self, h: &dyn Host, d: Device) -> &[Use] {
        let cell = match d {
            Device::Keys => &self.keys,
            Device::Pad => &self.pad,
        };
        cell.get_or_init(|| {
            items::all()
                .into_iter()
                .filter(|o| matches!(o.act, Act::Bind(e) if e == d))
                .map(|o| Use {
                    key: o.key,
                    label: o.label,
                    by: items::bound(h, d, bind_key(h, &o)),
                })
                .collect()
        })
    }
}

/// The rows of the same kind as `it` that share a key with it. The quick select's keys work only
/// while its ring is open, so they may be others' too.
fn clashes(all: &[Use], it: &Item) -> Vec<&'static str> {
    const RING: &str = "APH_BIND_QS_";
    let Some(mine) = all.iter().find(|u| u.key == it.key) else {
        return Vec::new();
    };
    all.iter()
        .filter(|o| {
            o.key != it.key
                && o.key.starts_with(RING) == it.key.starts_with(RING)
                && o.by
                    .iter()
                    .any(|k| mine.by.iter().any(|m| m.eq_ignore_ascii_case(k)))
        })
        .map(|o| o.label)
        .collect()
}

/// A key's name as a player reads it.
fn key_name(k: &str) -> String {
    let name = match k.to_ascii_lowercase().as_str() {
        "mouse1" => "Left click",
        "mouse2" => "Middle click",
        "mouse3" => "Right click",
        "mouse4" => "Mouse 4",
        "mouse5" => "Mouse 5",
        "wheelup" => "Wheel up",
        "wheeldown" => "Wheel down",
        "return" => "Enter",
        "escape" => "Esc",
        _ => return k.into(),
    };
    tr(name).into()
}

fn bind_row(h: &dyn Host, it: &Item, d: Device, taken: &Taken, r: &mut Row) {
    let key = bind_key(h, it);
    let all = items::bound(h, d, key);
    r.changed = !items::value(h, key).is_empty();
    (r.kind, r.value) = match d {
        Device::Keys => {
            let names: Vec<String> = all.iter().map(|k| key_name(k)).collect();
            let names: Vec<&str> = names.iter().map(String::as_str).collect();
            (Kind::Keys, joined(&names, "{} or {}"))
        }
        Device::Pad => (Kind::Buttons, all.join(",")),
    };
    if all.is_empty() {
        (r.kind, r.value) = (Kind::Keys, tr("None").into());
    }
    let also = clashes(taken.of(h, d), it);
    r.warn = !also.is_empty() || all.is_empty();
    if !also.is_empty() {
        let also: Vec<&str> = also.into_iter().map(tr).collect();
        r.help = fill("Also used for {}.", &[&joined(&also, "{} and {}")]);
    } else if all.is_empty() {
        r.help = tr("Nothing does this now.").into();
    }
}

/// The row picked waits for a key or a button.
#[must_use]
pub fn asking() -> Option<Device> {
    let mut p = place();
    if p.asking.is_some_and(|a| Instant::now() >= a.2) {
        p.asking = None;
    }
    p.asking.map(|a| a.0)
}

/// A row waits for a key, or had it a moment ago: the game isn't to see it, nor it let go.
#[must_use]
pub fn taking() -> bool {
    let had = *HAD.lock().unwrap_or_else(PoisonError::into_inner);
    asking().is_some() || had.is_some_and(|t| t.elapsed() < Duration::from_millis(400))
}

/// When a row last had its key.
static HAD: Mutex<Option<Instant>> = Mutex::new(None);

/// Stops waiting for a key.
pub fn stop_asking() {
    place().asking = None;
}

/// The key or button pressed for the row that waits, by its settings name.
pub fn answer(h: &dyn Host, name: &str) -> Then {
    let Some((d, add, _)) = place().asking.take() else {
        return Then::Nothing;
    };
    *HAD.lock().unwrap_or_else(PoisonError::into_inner) = Some(Instant::now());
    let sel = view(h).sel;
    let Some(it) = item(h, sel).filter(|_| !name.is_empty()) else {
        return Then::Nothing;
    };
    let key = bind_key(h, &it);
    let mut all = if add {
        items::bound(h, d, key)
    } else {
        Vec::new()
    };
    if !all.iter().any(|k| k.eq_ignore_ascii_case(name)) {
        all.push(name.to_owned());
    }
    all.truncate(MOST_KEYS);
    items::set(h, key, &all.join(","));
    Then::Changed
}

/// Takes the last key or button off the row picked.
fn take_one(h: &dyn Host, it: &Item, d: Device) -> Then {
    let key = bind_key(h, it);
    let mut all = items::bound(h, d, key);
    if all.pop().is_none() {
        return Then::Nothing;
    }
    let left = if all.is_empty() {
        "none".into()
    } else {
        all.join(",")
    };
    items::set(h, key, &left);
    Then::Changed
}

/// A page's rows for the game's own menu ([`super::game_menu`]), each with its place in the page
/// and what it is. One of the game's own options that has no value now is left out.
pub(super) fn rows_at(
    h: &dyn Host,
    page: Page,
    sub: Option<Sub>,
) -> Vec<(usize, Row, Option<Item>)> {
    let ask = asking();
    let p = place().clone();
    let taken = Taken::default();
    let here = ask.filter(|_| (p.page, p.sub) == (page, sub));
    list(h, page, sub)
        .iter()
        .enumerate()
        .filter_map(|(i, f)| {
            let item = match f {
                From::Item(it) => Some(*it),
                From::Cheat(_) | From::Button(_) => None,
            };
            // The size of our own menu's letters does nothing to the game's.
            if item.is_some_and(|it| it.key == "APH_MENU_TEXT") {
                return None;
            }
            let mut r = row(h, f, None, &taken);
            if !r.live && matches!(item, Some(it) if matches!(it.act, Act::Game { .. })) {
                return None;
            }
            if here.is_some() && i == p.sel {
                (r.kind, r.value) = (Kind::Keys, tr("Press one...").into());
            }
            Some((i, r, item))
        })
        .collect()
}

/// The page whole, and a restart, asked for once there and to be pressed again.
pub(super) fn sure_at(page: Page, sub: Option<Sub>) -> (bool, bool) {
    let p = place();
    let is = |a| (p.page, p.sub) == (page, sub) && p.armed == Some(a);
    (is(Armed::ResetPage), is(Armed::Restart))
}

/// To row `sel` of a page: what was asked for there stays asked.
pub(super) fn aim(page: Page, sub: Option<Sub>, sel: usize) {
    let mut p = place();
    if (p.page, p.sub, p.sel) != (page, sub, sel) {
        (p.page, p.sub, p.sel, p.armed, p.asking) = (page, sub, sel, None, None);
        p.asked = None;
    }
}

/// Where the player is, for [`alone`].
pub(super) fn here() -> Place {
    place().clone()
}

/// The menu was opened for the page behind the page, or the question, at `at`: Back closes it.
pub(super) fn alone(at: Place) {
    *place() = Place { alone: true, ..at };
}

/// What the question is over; `None` without one, and over the game's own menu.
#[must_use]
pub fn below(h: &dyn Host) -> Option<View> {
    let mut p = place().clone();
    p.asked.is_some().then(|| p.answered());
    (p.sub != Some(Sub::Ask) && !p.alone && sub() == Some(Sub::Ask)).then(|| view_at(h, &p))
}

/// What shows now.
#[must_use]
pub fn view(h: &dyn Host) -> View {
    let p = place().clone();
    view_at(h, &p)
}

fn view_at(h: &dyn Host, p: &Place) -> View {
    let ask = asking();
    let asked = p.asked.as_ref().filter(|_| p.sub == Some(Sub::Ask));
    let taken = Taken::default();
    let mut rows: Vec<Row> = list(h, p.page, p.sub)
        .iter()
        .map(|f| row(h, f, p.armed, &taken))
        .collect();
    // The question's buttons are all there is to press.
    let waiting = if asked.is_some() {
        0
    } else {
        items::waiting_count(h)
    };
    let age = save_age(SystemTime::now());
    let sel = settle(p.sel, &rows, waiting);
    if let (Some(d), Some(r)) = (ask, rows.get_mut(sel)) {
        let what = match d {
            Device::Keys => "Press a key or mouse button for {}, or wait to leave it.",
            Device::Pad => "Press a button on the controller for {}, or wait to leave it.",
        };
        r.help = fill(what, &[&r.label]);
        (r.kind, r.value, r.warn) = (Kind::Keys, tr("Press one...").into(), false);
    }
    let help = if p.armed == Some(Armed::ResetPage) {
        fill(
            "Every setting on {} goes back to how the game comes. Press again.",
            &[tr(p.sub.map_or(p.page.name(), Sub::name))],
        )
    } else if let Some(a) = asked {
        a.ask.text.clone()
    } else {
        rows.get(sel).map_or_else(String::new, |r| r.help.clone())
    };
    let note = if p.armed == Some(Armed::Restart) && p.page != Page::Quit {
        age.map_or_else(
            || tr("There is no save yet. Press again to restart.").into(),
            |m| fill("Your last save was {}. Press again to restart.", &[&ago(m)]),
        )
    } else {
        let one = if waiting == 1 {
            "{} change is waiting. {}"
        } else {
            "{} changes are waiting. {}"
        };
        fill(one, &[&waiting.to_string(), &last_save(age, false)])
    };
    let saved = age.map_or_else(
        || tr("No save yet").into(),
        |m| fill("Last save {}", &[&ago(m)]),
    );
    View {
        title: asked.map_or_else(String::new, |a| a.ask.title.clone()),
        saved: if p.armed == Some(Armed::Restart) {
            fill("{}: press again", &[&saved])
        } else {
            saved
        },
        page: p.page,
        sub: p.sub,
        rows,
        sel,
        waiting,
        note,
        help,
    }
}

/// `sel` where there is a row to pick: rows come and go with the settings above them.
fn settle(sel: usize, rows: &[Row], waiting: usize) -> usize {
    let n = rows.len() + usize::from(waiting > 0);
    let ok = |i: &usize| rows.get(*i).is_none_or(|r| r.kind != Kind::Head);
    let sel = sel.min(n.saturating_sub(1));
    (sel..n)
        .find(ok)
        .or_else(|| (0..sel).rev().find(ok))
        .unwrap_or(0)
}

/// The menu opens: where it was, with nothing half confirmed. `Some`: on that page.
pub fn open_at(page: Option<Page>) {
    let mut p = place();
    (p.armed, p.asking, p.alone) = (None, None, false);
    p.answered();
    if let Some(page) = page {
        (p.page, p.sub, p.sel) = (page, None, 0);
    } else if matches!(p.sub, Some(Sub::Paused(_))) {
        (p.sub, p.sel) = (None, 0);
    }
}

/// START in a cutscene: its card instead of a page.
pub(super) fn pause_card(may_skip: bool) {
    let mut p = place();
    (p.sub, p.sel, p.sel_under) = (Some(Sub::Paused(may_skip)), 0, 0);
}

/// Restart or quit was picked in the game's own menu: the menu asks to confirm it.
pub fn confirm(quit: bool) {
    open_at(Some(Page::Quit));
    let mut p = place();
    (p.sel, p.armed) = if quit {
        (1, Some(Armed::Quit))
    } else {
        (0, Some(Armed::Restart))
    };
}

/// The page behind the page, if the player is on one.
#[must_use]
pub fn sub() -> Option<Sub> {
    place().sub
}

/// To page `page`.
pub fn go(page: Page) {
    let mut p = place();
    if p.page != page || p.sub.is_some() {
        (p.page, p.sub, p.sel, p.armed) = (page, None, 0, None);
        p.asked = None;
    }
}

/// The pointer is over row `i`.
pub fn hover(i: usize) {
    let mut p = place();
    if p.sel != i {
        (p.sel, p.armed) = (i, None);
    }
}

/// Row `i` picked and pressed, stepping `dir` when it is a choice.
pub fn pick(h: &dyn Host, i: usize, dir: i32) -> Then {
    hover(i);
    if sub() == Some(Sub::Ask) {
        return press_ask(h, Press::Ok);
    }
    act(h, dir, true)
}

/// Row `i`'s bar set where the pointer is, `x` from 0 to 1.
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    reason = "a handful of choices"
)]
pub fn slide(h: &dyn Host, i: usize, x: f32) -> Then {
    hover(i);
    let Some(it) = item(h, i).filter(|it| items::held(h, it.key).is_none()) else {
        return Then::Nothing;
    };
    let all = items::choices(h, &it);
    let at = (x.clamp(0.0, 1.0) * all.len().saturating_sub(1) as f32).round() as usize;
    match all.get(at) {
        Some((v, _)) if items::set_row(h, &it, v) => Then::Changed,
        _ => Then::Nothing,
    }
}

/// Row `i`'s setting.
fn item(h: &dyn Host, i: usize) -> Option<Item> {
    let p = place().clone();
    match list(h, p.page, p.sub).into_iter().nth(i)? {
        From::Item(it) => Some(it),
        From::Cheat(_) | From::Button(_) => None,
    }
}

/// The button after the rows, pressed.
pub fn apply(h: &dyn Host) -> Then {
    let v = view(h);
    if v.waiting == 0 {
        return Then::Nothing;
    }
    hover(v.rows.len());
    restart()
}

/// "Apply and restart": a second press when that loses more than a few minutes.
fn restart() -> Then {
    let mut p = place();
    if asks(save_age(SystemTime::now())) && p.armed != Some(Armed::Restart) {
        p.armed = Some(Armed::Restart);
        return Then::Nothing;
    }
    p.armed = None;
    Then::Restart
}

/// Button `i` of the question pressed; the one after the last is Back.
fn answer_ask(i: usize) {
    let run = {
        let p = place();
        let answers = p.asked.as_ref().map(|a| &a.ask.answers);
        answers.and_then(|a| a.get(i)).map(|b| b.run)
    };
    // Not under the lock: it may call the menu.
    let next = run.map_or(Next::Leave, |run| run());
    let mut p = place();
    match (next, p.asked.as_mut()) {
        (Next::Stay(said), Some(a)) => a.said = Some((i, said)),
        _ => p.answered(),
    }
}

/// Ok on the row picked (`ok`), or Left or Right on it.
fn act(h: &dyn Host, dir: i32, ok: bool) -> Then {
    let p = place().clone();
    let v = view(h);
    if v.sel >= v.rows.len() {
        return if ok && v.waiting > 0 {
            restart()
        } else {
            Then::Nothing
        };
    }
    let Some(from) = list(h, p.page, p.sub).into_iter().nth(v.sel) else {
        return Then::Nothing;
    };
    let it = match from {
        From::Item(it) => it,
        From::Cheat(id) => {
            return match host_cheats::adjust(id, dir, ok) {
                host_cheats::Press::Close => Then::Close,
                _ => Then::Nothing,
            };
        }
        From::Button(_) => {
            if ok {
                answer_ask(v.sel);
            }
            return Then::Nothing;
        }
    };
    match it.act {
        Act::Setting | Act::Game { .. } => {
            place().armed = None;
            if v.rows[v.sel].live && items::step(h, &it, dir) {
                Then::Changed
            } else {
                Then::Nothing
            }
        }
        Act::Bind(d) if !ok && dir < 0 => take_one(h, &it, d),
        Act::Bind(d) => {
            let mut p = place();
            (p.armed, p.asking) = (None, Some((d, !ok, Instant::now() + ASK_FOR)));
            Then::Nothing
        }
        Act::Open(s) if ok => {
            let mut p = place();
            (p.sel_under, p.sel, p.sub, p.armed) = (v.sel, 0, Some(s), None);
            Then::Nothing
        }
        Act::Pick { of, value, ask } if ok => {
            if !v.rows[v.sel].live || items::same(&items::value(h, of), value) {
                return Then::Nothing;
            }
            let Some(ask) = ask() else {
                items::set(h, of, value);
                return Then::Changed;
            };
            let mut p = place();
            p.asked = Some(Asked {
                ask,
                sub: p.sub,
                sel: v.sel,
                said: None,
            });
            (p.sub, p.sel, p.armed) = (Some(Sub::Ask), 0, None);
            Then::Nothing
        }
        Act::Run(f) if ok => {
            let done = f();
            items::say(it.key, done.say);
            if done.close {
                Then::Close
            } else {
                Then::Nothing
            }
        }
        Act::Note if ok && it.page == Page::Quit => {
            let (what, then) = if it.key == QUIT {
                (Armed::Quit, Then::Quit)
            } else {
                (Armed::Restart, Then::Restart)
            };
            let sure = !asks(save_age(SystemTime::now()));
            let mut p = place();
            if p.armed.replace(what) == Some(what) || sure {
                p.armed = None;
                then
            } else {
                Then::Nothing
            }
        }
        _ => Then::Nothing,
    }
}

/// A press while a question is up.
fn press_ask(h: &dyn Host, what: Press) -> Then {
    let n = list(h, Page::Display, Some(Sub::Ask)).len();
    match what {
        Press::Up => place().sel = (view(h).sel + n - 1) % n,
        Press::Down => place().sel = (view(h).sel + 1) % n,
        Press::Ok => return leave_alone(act(h, 1, true)),
        Press::Back => {
            place().answered();
            return leave_alone(Then::Nothing);
        }
        _ => {}
    }
    Then::Nothing
}

/// `then`, but closes the menu when it was up only for the question and that is answered.
fn leave_alone(then: Then) -> Then {
    let mut p = place();
    if p.sub != Some(Sub::Ask) && std::mem::take(&mut p.alone) {
        return Then::Close;
    }
    then
}

/// A press.
pub fn press(h: &dyn Host, what: Press) -> Then {
    if sub() == Some(Sub::Ask) {
        return press_ask(h, what);
    }
    match what {
        Press::Up | Press::Down => {
            let v = view(h);
            let n = v.rows.len() + usize::from(v.waiting > 0);
            let mut p = place();
            p.armed = None;
            let mut i = v.sel;
            for _ in 0..n {
                i = if what == Press::Up {
                    (i + n - 1) % n
                } else {
                    (i + 1) % n
                };
                if v.rows.get(i).is_none_or(|r| r.kind != Kind::Head) {
                    break;
                }
            }
            p.sel = i;
            Then::Nothing
        }
        Press::Left => act(h, -1, false),
        Press::Right => act(h, 1, false),
        Press::Ok => act(h, 1, true),
        Press::Back => {
            let mut p = place();
            if p.armed.take().is_some() && p.page != Page::Quit {
                return Then::Nothing;
            }
            if matches!(p.sub, Some(Sub::Paused(_))) {
                return Then::Close;
            }
            if p.sub.take().is_some() {
                p.sel = p.sel_under;
                if std::mem::take(&mut p.alone) {
                    return Then::Close;
                }
                return Then::Nothing;
            }
            Then::Close
        }
        Press::PrevPage | Press::NextPage => {
            let all = Page::ALL;
            let at = all.iter().position(|q| *q == place().page).unwrap_or(0);
            let step = if what == Press::NextPage {
                1
            } else {
                all.len() - 1
            };
            go(all[(at + step) % all.len()]);
            Then::Nothing
        }
        Press::ResetRow => {
            let v = view(h);
            let Some(it) = item(h, v.sel).filter(|_| v.rows[v.sel].live) else {
                return Then::Nothing;
            };
            let done = if matches!(it.act, Act::Bind(_)) {
                let key = bind_key(h, &it);
                let any = !items::value(h, key).is_empty();
                if any {
                    items::set(h, key, "");
                }
                any
            } else {
                items::set_row(h, &it, it.default)
            };
            if done { Then::Changed } else { Then::Nothing }
        }
        Press::ResetPage => reset_page(h),
    }
}

fn reset_page(h: &dyn Host) -> Then {
    let page = {
        let mut p = place();
        if p.page == Page::Quit
            || matches!(
                p.sub,
                Some(Sub::Trophies | Sub::Sync | Sub::Cheats | Sub::Paused(_))
            )
        {
            return Then::Nothing;
        }
        if p.armed != Some(Armed::ResetPage) {
            p.armed = Some(Armed::ResetPage);
            return Then::Nothing;
        }
        p.armed = None;
        (p.page, p.sub)
    };
    let mut any = false;
    // The rows for several settings last: what they stand for has rows of its own.
    for from in list(h, page.0, page.1) {
        if let From::Item(it) = from
            && it.bundle.is_empty()
            && items::held(h, it.key).is_none()
        {
            any |= items::set_row(h, &it, it.default);
        }
        if let From::Item(it) = from
            && let Act::Pick { of, .. } = it.act
            && let Some(own) = items::all().iter().find(|i| i.key == of)
        {
            any |= items::set_row(h, own, own.default);
        }
    }
    for from in list(h, page.0, page.1) {
        if let From::Item(it) = from
            && !it.bundle.is_empty()
            && !it.default.is_empty()
        {
            any |= items::set_row(h, &it, it.default);
        }
    }
    if any { Then::Changed } else { Then::Nothing }
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use crate::host_ui::items::tests::{OneNumber, turn};
    use std::sync::atomic::AtomicI32;
    use std::time::Duration;

    pub static LAST_SAVE: Mutex<Option<SystemTime>> = Mutex::new(None);

    const YES: &[items::Choice] = &[("0", "No"), ("1", "Yes")];

    fn setup() -> OneNumber {
        let s = |page, key, label| Item {
            default: "0",
            choices: YES,
            help: "Does something.",
            ..Item::setting(page, key, label)
        };
        let mut v = vec![
            Item {
                restart: true,
                choices: &[("0", "Low"), ("1", "Middle"), ("2", "High")],
                ..s(Page::Display, "NUM", "First")
            },
            s(Page::Display, "B", "Second"),
            Item {
                act: Act::Open(Sub::Rows("Deeper")),
                ..s(Page::Display, "", "Deeper")
            },
            Item {
                sub: "Deeper",
                ..s(Page::Display, "C", "Third")
            },
            Item {
                act: Act::Run(|| items::Done {
                    say: "Done".into(),
                    close: false,
                }),
                ..s(Page::Graphics, "run", "Run")
            },
        ];
        v.extend([Item {
            act: Act::Game {
                get: |_| None,
                set: |_, _| {},
            },
            ..s(Page::Graphics, "game", "The game's")
        }]);
        items::register_with(v, None, |_| None);
        open_at(Some(Page::Display));
        *LAST_SAVE.lock().unwrap() = None;
        OneNumber(AtomicI32::new(0))
    }

    #[test]
    fn a_change_that_waits_brings_the_button_and_an_old_save_a_question() {
        let _t = turn();
        let h = setup();
        assert_eq!(view(&h).waiting, 0);
        assert_eq!(press(&h, Press::Right), Then::Changed);
        let v = view(&h);
        assert_eq!((v.waiting, v.rows[0].value.as_str()), (1, "Middle"));
        assert_eq!(
            v.note,
            "1 change is waiting. There is no save yet: you would start over."
        );
        assert!(v.help.ends_with("Changes after a restart."));
        // Up from the first row is the button.
        press(&h, Press::Up);
        assert_eq!(view(&h).sel, 3);
        *LAST_SAVE.lock().unwrap() = Some(SystemTime::now() - Duration::from_secs(12 * 60 + 5));
        assert!(view(&h).note.contains("12 minutes ago"));
        assert_eq!(press(&h, Press::Ok), Then::Nothing);
        assert_eq!(
            view(&h).note,
            "Your last save was 12 minutes ago. Press again to restart."
        );
        assert_eq!(press(&h, Press::Ok), Then::Restart);
        *LAST_SAVE.lock().unwrap() = Some(SystemTime::now() - Duration::from_secs(70));
        assert_eq!(
            press(&h, Press::Ok),
            Then::Restart,
            "a new save: no question"
        );
        press(&h, Press::Down);
        assert_eq!(press(&h, Press::ResetRow), Then::Changed);
        assert_eq!(view(&h).waiting, 0);
    }

    /// START in a cutscene: Back resumes, Settings goes to the pages, and the card is gone when
    /// the menu opens again.
    fn asked() -> Option<Ask> {
        let one = |label: &str, run| items::Answer {
            label: label.into(),
            run,
        };
        Some(Ask {
            title: "Q".into(),
            text: "Why".into(),
            answers: vec![
                one("Read", || Next::Stay("Opened".into())),
                one("Agree", || {
                    items::set(&crate::host_ui::Own, "UP", "b");
                    Next::Leave
                }),
            ],
        })
    }

    /// A page of a setting's values: one is taken at once, one asks first, and Back leaves all as it was.
    #[test]
    fn a_choice_with_a_question_counts_once_it_is_answered() {
        let _t = turn();
        let h = setup();
        let pick = |key, value, ask| Item {
            sub: "Up",
            act: Act::Pick {
                of: "UP",
                value,
                ask,
            },
            ..Item::setting(Page::Graphics, key, key)
        };
        let v = vec![
            Item {
                act: Act::Open(Sub::Rows("Up")),
                default: "off",
                choices: &[("off", "Off"), ("b", "Bee")],
                restart: true,
                ..Item::setting(Page::Graphics, "UP", "Up")
            },
            pick("pick-off", "off", || None),
            pick("pick-b", "b", asked),
        ];
        items::register_with(v, None, |_| None);
        open_at(Some(Page::Graphics));
        let at = |h: &dyn Host| (view(h).sub, view(h).sel);
        let values = |h: &dyn Host| -> Vec<String> {
            let rows = view(h).rows.into_iter();
            rows.map(|r| r.value).collect()
        };
        assert_eq!(
            (values(&h), view(&h).rows[0].kind),
            (vec!["Off".into()], Kind::Open)
        );
        press(&h, Press::Ok);
        assert_eq!(values(&h), ["In use", ""]);
        press(&h, Press::Down);
        assert_eq!(press(&h, Press::Ok), Then::Nothing);
        let v = view(&h);
        assert_eq!(
            (v.sub, v.sel, v.title.as_str(), v.help.as_str()),
            (Some(Sub::Ask), 0, "Q", "Why")
        );
        let labels: Vec<_> = v.rows.iter().map(|r| r.label.as_str()).collect();
        assert_eq!(labels, ["Read", "Agree", "Back"]);
        assert_eq!(below(&h).unwrap().sub, Some(Sub::Rows("Up")));
        // Reading stays, and nothing turns the page or resets under it.
        press(&h, Press::Ok);
        for p in [
            Press::NextPage,
            Press::ResetPage,
            Press::ResetPage,
            Press::Right,
        ] {
            assert_eq!(press(&h, p), Then::Nothing);
        }
        assert_eq!(
            (at(&h), values(&h)[0].as_str()),
            ((Some(Sub::Ask), 0), "Opened")
        );
        assert_eq!(press(&h, Press::Back), Then::Nothing);
        assert_eq!(at(&h), (Some(Sub::Rows("Up")), 1));
        assert!(below(&h).is_none());
        assert_eq!(items::value(&h, "UP"), "off");
        // Its Back button, then its yes.
        press(&h, Press::Ok);
        pick_row(&h, 2);
        assert_eq!((at(&h).1, items::value(&h, "UP").as_str()), (1, "off"));
        press(&h, Press::Ok);
        pick_row(&h, 1);
        assert_eq!(values(&h), ["", "In use"]);
        assert_eq!(view(&h).waiting, 1);
        // The one in use asks nothing, and resetting the page takes the default.
        press(&h, Press::Ok);
        assert_eq!(at(&h).0, Some(Sub::Rows("Up")));
        press(&h, Press::ResetPage);
        press(&h, Press::ResetPage);
        assert_eq!(values(&h), ["In use", ""]);
        // Over the game's own menu there is nothing of ours under it, and leaving it closes.
        press(&h, Press::Ok);
        let here = here();
        open_at(None);
        alone(here);
        assert!(view(&h).sub == Some(Sub::Ask) && below(&h).is_none());
        assert_eq!(press(&h, Press::Ok), Then::Nothing);
        assert_eq!(press(&h, Press::Back), Then::Close);
        // Closed any other way, it isn't there the next time.
        press(&h, Press::Ok);
        open_at(None);
        assert_eq!(at(&h).0, Some(Sub::Rows("Up")));
        go(Page::Display);
    }

    fn pick_row(h: &dyn Host, i: usize) {
        super::pick(h, i, 1);
    }

    #[test]
    fn the_cutscene_card_closes_or_goes_to_the_settings() {
        let _t = turn();
        let h = setup();
        pause_card(true);
        assert_eq!(view(&h).rows.len(), 3);
        assert_eq!(press(&h, Press::ResetPage), Then::Nothing);
        assert_eq!(press(&h, Press::Back), Then::Close);
        open_at(None);
        assert_eq!(sub(), None);
        pause_card(false);
        assert_eq!(press(&h, Press::Ok), Then::Close, "Resume");
        press(&h, Press::Down);
        assert_eq!(press(&h, Press::Ok), Then::Nothing);
        assert_eq!((sub(), view(&h).page), (None, Page::ALL[0]));
    }

    #[test]
    fn pages_go_round_and_back_goes_up_then_out() {
        let _t = turn();
        let h = setup();
        press(&h, Press::Down);
        press(&h, Press::Down);
        press(&h, Press::Ok);
        assert_eq!(sub(), Some(Sub::Rows("Deeper")));
        assert_eq!(view(&h).rows[0].label, "Third");
        assert_eq!(press(&h, Press::Ok), Then::Changed);
        assert_eq!(press(&h, Press::Back), Then::Nothing);
        assert_eq!((sub(), view(&h).sel), (None, 2), "back where it was opened");
        assert_eq!(press(&h, Press::Back), Then::Close);
        press(&h, Press::PrevPage);
        assert_eq!(view(&h).page, Page::Quit);
        press(&h, Press::Down);
        assert_eq!(press(&h, Press::Ok), Then::Nothing);
        assert_eq!(view(&h).rows[1].value, "Press again");
        assert_eq!(press(&h, Press::Ok), Then::Quit);
        *LAST_SAVE.lock().unwrap() = Some(SystemTime::now() - Duration::from_secs(9 * 60));
        assert!(view(&h).rows[1].help.contains("9 minutes ago"));
        assert_eq!(press(&h, Press::Ok), Then::Nothing, "an old save: asks");
        press(&h, Press::Up);
        *LAST_SAVE.lock().unwrap() = Some(SystemTime::now());
        assert_eq!(
            press(&h, Press::Ok),
            Then::Restart,
            "just saved: no question"
        );
        press(&h, Press::NextPage);
        assert_eq!(view(&h).page, Page::Display);
    }

    #[test]
    fn resetting_a_page_asks_first_and_a_row_with_nothing_to_show_is_grey() {
        let _t = turn();
        let h = setup();
        press(&h, Press::Down);
        press(&h, Press::Ok);
        assert!(view(&h).rows[1].changed);
        assert_eq!(press(&h, Press::ResetPage), Then::Nothing);
        assert!(view(&h).help.contains("Press again"));
        assert_eq!(press(&h, Press::ResetPage), Then::Changed);
        assert!(!view(&h).rows[1].changed);

        go(Page::Graphics);
        assert_eq!(press(&h, Press::Ok), Then::Nothing);
        let v = view(&h);
        assert_eq!(v.rows[0].value, "Done");
        assert!(!v.rows[1].live && v.rows[1].value == "–");
        press(&h, Press::Down);
        assert_eq!(press(&h, Press::Right), Then::Nothing);
        confirm(true);
        assert_eq!(press(&h, Press::Ok), Then::Quit);
    }

    #[test]
    fn a_key_is_picked_added_taken_off_and_warned_about() {
        let _t = turn();
        let h = setup();
        let bind = |key, label, d| Item {
            act: Act::Bind(d),
            ..Item::setting(Page::Controls, key, label)
        };
        items::register_with(
            vec![
                bind("APH_BIND_CROSS", "Jump", Device::Keys),
                bind("APH_BIND_SQUARE", "Swing", Device::Keys),
                bind("APH_BIND_QS_1", "Ring: top", Device::Keys),
                bind("APH_PAD_R1", "Fire", Device::Pad),
                bind("APH_PAD_R2", "Throw", Device::Pad),
                Item {
                    choices: &[("r1", "R1"), ("r2", "R2")],
                    default: "r1",
                    ..Item::setting(Page::Controls, "APH_FIRE_BUTTON", "Fire button")
                },
            ],
            None,
            |_| None,
        );
        go(Page::Controls);
        let g = items::bindings();
        let shows = |i: usize| view(&h).rows[i].value.clone();
        assert_eq!(shows(0), "Space or Enter");
        assert_eq!(press(&h, Press::Ok), Then::Nothing);
        assert_eq!(asking(), Some(Device::Keys));
        assert!(
            view(&h)
                .help
                .starts_with("Press a key or mouse button for Jump")
        );
        assert_eq!(answer(&h, "F"), Then::Changed);
        assert_eq!((asking(), shows(0).as_str()), (None, "F"));
        assert_ne!(items::bindings(), g, "the game reads them again");
        let v = view(&h);
        assert!(v.rows[0].warn && v.rows[1].warn && !v.rows[2].warn);
        assert_eq!(v.help, "Also used for Swing.");

        // Right adds one, Left takes the last off, down to none at all.
        press(&h, Press::Right);
        answer(&h, "Mouse1");
        assert_eq!(shows(0), "F or Left click");
        press(&h, Press::Left);
        press(&h, Press::Left);
        assert_eq!(shows(0), "None");
        assert_eq!(items::picked("APH_BIND_CROSS").as_deref(), Some("none"));
        assert_eq!(press(&h, Press::ResetRow), Then::Changed);
        assert_eq!(shows(0), "Space or Enter");
        // The ring's keys only count while it is open: no warning.
        place().sel = 0;
        press(&h, Press::Ok);
        answer(&h, "1");
        assert!(!view(&h).rows[0].warn);

        // The row named Fire is what fires, wherever the Fire button is.
        assert_eq!(
            (shows(3), shows(4)),
            ("rightshoulder".into(), "righttrigger".into())
        );
        items::set(&h, "APH_FIRE_BUTTON", "r2");
        assert_eq!(
            (shows(3), shows(4)),
            ("righttrigger".into(), "rightshoulder".into())
        );
        place().sel = 3;
        press(&h, Press::Ok);
        assert_eq!(asking(), Some(Device::Pad));
        answer(&h, "x");
        assert_eq!(items::picked("APH_PAD_R2").as_deref(), Some("x"));
        assert_eq!(shows(3), "x");
        // Nothing pressed: left as it was.
        press(&h, Press::Ok);
        stop_asking();
        assert_eq!((asking(), shows(3).as_str()), (None, "x"));
    }

    #[test]
    fn ages_read_as_a_person_says_them() {
        let all = [0, 1, 12, 60, 130, 1440, 5000].map(ago);
        assert_eq!(
            all,
            [
                "less than a minute ago",
                "1 minute ago",
                "12 minutes ago",
                "1 hour ago",
                "2 hours ago",
                "1 day ago",
                "3 days ago"
            ]
        );
    }
}

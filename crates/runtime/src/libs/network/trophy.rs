//! sceNpTrophy: the title's own trophy set, read from the disc, with the player's unlocks.
//!
//! The set is `PS3_GAME/TROPDIR/<NPCOMMID>_00/TROPHY.TRP`, a TRP archive of `TROPCONF.SFM`,
//! `TROP.SFM` and `TROP_xx.SFM` per language (XML with each trophy's grade, hidden flag, name
//! and description) plus `ICON0.PNG` and `TROPnnn.PNG`.
//!
//! Registration installs the set as the console does, into the player's folder on the PS3 hard
//! drive, `dev_hdd0/home/00000001/trophy/<NPCOMMID>_00/` (`TROPCONF.SFM`, `TROP.SFM` in the
//! chosen language, the icons), and the unlocks are kept there in `trophies.txt` (`<id> <unix
//! seconds> <name>` per line). Older builds kept them in `gamedata/trophies/<commId>.json`
//! beside the program; those files are merged in at registration (the program's own, other
//! builds' on Windows, and every `.json` in `<trophy folder>/import`), never removed.
//!
//! The structs the title reads are big-endian guest memory. Error codes are the system's: a
//! title tells "already unlocked" from a failure by them. The set shows in the host menu's
//! Trophies page and an unlock as its notice (`crate::host_trophies`).
//!
//! The host's own API (`sceNpTrophyHostUnlock`, `...SetUnlockGate`, `...SetUnlockHook`) stays
//! a C ABI in [`ffi`] for the game's project.

#![allow(non_snake_case, reason = "the firmware's names")]

use std::ffi::c_int;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard, PoisonError};

use crate::hle::{CELL_OK, err, guest};

const ALREADY_INITIALIZED: i32 = err(0x8002_2901);
const NOT_INITIALIZED: i32 = err(0x8002_2902);
const CONTEXT_NOT_REGISTERED: i32 = err(0x8002_2904);
const INVALID_ARGUMENT: i32 = err(0x8002_2906);
const EXCEEDS_MAX: i32 = err(0x8002_2907);
const UNKNOWN_CONTEXT: i32 = err(0x8002_290A);
const INVALID_CONTEXT: i32 = err(0x8002_290E);
const UNKNOWN_HANDLE: i32 = err(0x8002_2911);
const CANNOT_UNLOCK_PLATINUM: i32 = err(0x8002_2914);
const ALREADY_UNLOCKED: i32 = err(0x8002_2915);
const INVALID_HANDLE: i32 = err(0x8002_2917);
const INVALID_NP_COMM_ID: i32 = err(0x8002_2918);

/// `SCE_NP_TROPHY_MAX_NUM_TROPHIES`.
const MAX: usize = 128;
const NAME_SIZE: u32 = 128;
const DESC_SIZE: u32 = 1024;
/// Contexts and handles: ids 1 to 4 (0 is the invalid id).
const SLOTS: usize = 4;

/// `SCE_NP_TROPHY_GRADE_*`.
const PLATINUM: i32 = 1;

/// `SCE_NP_TROPHY_STATUS_*`.
const INSTALLED: u64 = 3;
const PROCESSING_COMPLETE: u64 = 8;

/// One trophy as the set describes it.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct Def {
    /// 1 platinum, 2 gold, 3 silver, 4 bronze, 0 unknown.
    grade: i32,
    hidden: bool,
    /// The platinum it counts towards.
    pid: Option<usize>,
    name: String,
    detail: String,
}

/// The set of one communication id and the player's unlocks.
struct Set {
    comm: String,
    /// Read from the disc (with at least one trophy).
    loaded: bool,
    title: String,
    title_detail: String,
    /// By id; as many as the highest id in the set plus one.
    t: Vec<Def>,
    /// The player's trophy folder.
    dir: PathBuf,
    /// Unlocked at (unix seconds, at least 1), by id.
    when: [Option<i64>; MAX],
}

impl Default for Set {
    fn default() -> Self {
        Self {
            comm: String::new(),
            loaded: false,
            title: String::new(),
            title_detail: String::new(),
            t: Vec::new(),
            dir: PathBuf::new(),
            when: [None; MAX],
        }
    }
}

impl Set {
    /// How many ids the title may use: the set's, or any id without a set.
    fn count(&self) -> usize {
        if self.t.is_empty() { MAX } else { self.t.len() }
    }

    fn valid(&self, id: i32) -> Option<usize> {
        usize::try_from(id).ok().filter(|&i| i < self.count())
    }

    fn unlocked_count(&self) -> usize {
        self.when[..self.count()].iter().flatten().count()
    }

    fn grade(&self, i: usize) -> i32 {
        self.t.get(i).map_or(0, |d| d.grade)
    }

    /// The platinum, if every trophy that counts towards it is unlocked and it is not: those
    /// whose `pid` names it, or every other graded one in a set without pids.
    fn platinum_due(&self) -> Option<usize> {
        let p = self.t.iter().position(|d| d.grade == PLATINUM)?;
        if self.when[p].is_some() {
            return None;
        }
        let linked = self
            .t
            .iter()
            .enumerate()
            .any(|(i, d)| i != p && d.pid == Some(p));
        let mut counts = self
            .t
            .iter()
            .enumerate()
            .filter(|&(i, d)| i != p && d.grade != 0 && (!linked || d.pid == Some(p)))
            .peekable();
        counts.peek()?;
        counts.all(|(i, _)| self.when[i].is_some()).then_some(p)
    }

    fn path(&self, name: &str) -> PathBuf {
        self.dir.join(name)
    }
}

#[derive(Clone, Copy, Default)]
struct Context {
    registered: bool,
}

#[derive(Default)]
struct Lib {
    on: bool,
    ctx: [Option<(Context, String)>; SLOTS],
    handle: [bool; SLOTS],
    set: Set,
}

static LIB: Mutex<Option<Lib>> = Mutex::new(None);

fn lib() -> MutexGuard<'static, Option<Lib>> {
    LIB.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Runs `f` on the library state, created on first use.
fn with<R>(f: impl FnOnce(&mut Lib) -> R) -> R {
    f(lib().get_or_insert_with(Lib::default))
}

/// The game's hooks (see [`ffi`]).
static GATE: Mutex<Option<extern "C" fn() -> c_int>> = Mutex::new(None);
static HOOK: Mutex<Option<extern "C" fn(c_int)>> = Mutex::new(None);

fn hook() -> Option<extern "C" fn(c_int)> {
    *HOOK.lock().unwrap_or_else(PoisonError::into_inner)
}

/// The game says no unlock counts now (cheats on or used in this save).
fn gate_closed(id: i32) -> bool {
    let g = *GATE.lock().unwrap_or_else(PoisonError::into_inner);
    if !g.is_some_and(|g| g() != 0) {
        return false;
    }
    static SAID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    if SAID.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 16 {
        eprintln!("[trophy] {id} not unlocked: cheats are on or were used in this save");
    }
    true
}

fn now() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(1, |d| i64::try_from(d.as_secs()).unwrap_or(i64::MAX))
}

const fn grade_name(g: i32) -> &'static str {
    match g {
        1 => "platinum",
        2 => "gold",
        3 => "silver",
        4 => "bronze",
        _ => "?",
    }
}

// ---- Files ----

/// A guest path on the host, where cellFs has it.
#[cfg(not(test))]
pub(crate) fn translate(ps3: &str) -> Option<PathBuf> {
    // Without a hard disk folder cellFs has the disc's tree there, which is not ours to write
    // the player's trophies into.
    if let Some(rest) = ps3.strip_prefix("/dev_hdd0/")
        && std::env::var_os("PS3_HDD0_ROOT").is_none()
    {
        return Some(Path::new("./gamedata/dev_hdd0").join(rest));
    }
    let host = crate::ppu::fs::host_path(ps3);
    (!host.is_empty()).then(|| host.into())
}

#[cfg(test)]
pub(crate) fn translate(ps3: &str) -> Option<PathBuf> {
    tests::ROOT.with_borrow(|r| r.as_ref().map(|r| r.join(ps3.trim_start_matches('/'))))
}

fn file_size(p: &Path) -> Option<u64> {
    std::fs::metadata(p).ok().map(|m| m.len())
}

/// Writes `data` to `p` through a temporary file, so a crash leaves the old one.
fn write_all(p: &Path, data: &[u8]) -> std::io::Result<()> {
    let mut tmp = p.as_os_str().to_owned();
    tmp.push(".tmp");
    let tmp = PathBuf::from(tmp);
    crate::durable::replace(p, &tmp, data)
}

/// Writes `data` to `p` unless a file of that size is already there.
fn install(p: &Path, data: &[u8]) -> bool {
    file_size(p) != Some(data.len() as u64) && write_all(p, data).is_ok()
}

// ---- TROPHY.TRP: a 0x40 header (magic DC A2 4D 00, version, file size, entry count, entry
// size), then entries: name[32], offset and size (u64 BE). ----

fn trp_find<'a>(d: &'a [u8], name: &str) -> Option<&'a [u8]> {
    if d.len() < 0x40 || d[..4] != [0xDC, 0xA2, 0x4D, 0x00] {
        return None;
    }
    let be32 = |o: usize| u32::from_be_bytes([d[o], d[o + 1], d[o + 2], d[o + 3]]) as usize;
    let (count, size) = (be32(16), be32(20));
    if size < 48 || count > 4096 {
        return None;
    }
    let e = (0..count)
        .map(|i| 0x40 + i * size)
        .take_while(|&e| e + 48 <= d.len())
        .find(|&e| {
            let nm = &d[e..e + 32];
            &nm[..nm.iter().position(|&b| b == 0).unwrap_or(32)] == name.as_bytes()
        })?;
    let be64 = |o: usize| u64::from_be_bytes(d[o..o + 8].try_into().unwrap_or_default());
    let (off, len) = (be64(e + 32), be64(e + 40));
    let end = off.checked_add(len).filter(|&end| end <= d.len() as u64)?;
    d.get(usize::try_from(off).ok()?..usize::try_from(end).ok()?)
}

// ---- SFM (XML) ----

/// XML text: entities decoded, line breaks and tabs as spaces, trailing spaces trimmed.
fn xml_text(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut rest = s;
    while let Some(c) = rest.chars().next() {
        if c == '&'
            && let Some(semi) = rest.bytes().take(11).position(|b| b == b';')
        {
            let ent = &rest[1..semi];
            let cp = match ent {
                "amp" => Some('&'),
                "lt" => Some('<'),
                "gt" => Some('>'),
                "quot" => Some('"'),
                "apos" => Some('\''),
                _ => ent.strip_prefix('#').and_then(|n| {
                    let v = n
                        .strip_prefix('x')
                        .map_or_else(|| n.parse().ok(), |h| u32::from_str_radix(h, 16).ok())?;
                    char::from_u32(v).filter(|&c| c != '\0')
                }),
            };
            if let Some(cp) = cp {
                out.push(cp);
                rest = &rest[semi + 1..];
                continue;
            }
        }
        out.push(if matches!(c, '\r' | '\n' | '\t') {
            ' '
        } else {
            c
        });
        rest = &rest[c.len_utf8()..];
    }
    out.truncate(out.trim_end_matches(' ').len());
    out
}

/// The value of attribute `a` in the tag text `tag`.
fn xml_attr(tag: &str, a: &str) -> Option<String> {
    let b = tag.as_bytes();
    tag.match_indices(a).find_map(|(p, _)| {
        if p > 0 && b[p - 1].is_ascii_alphanumeric() {
            return None;
        }
        let after = &tag[p + a.len()..];
        let mut it = after.chars();
        if it.next() != Some('=') {
            return None;
        }
        let q = it.next().filter(|&q| q == '"' || q == '\'')?;
        let v = &after[2..];
        Some(v.find(q).map(|e| xml_text(&v[..e])))
    })?
}

/// The text of `<tag>...</tag>` in `s`.
fn xml_elem(s: &str, tag: &str) -> Option<String> {
    let open = format!("<{tag}>");
    let a = s.find(&open)? + open.len();
    let b = s[a..].find(&format!("</{tag}>"))?;
    Some(xml_text(&s[a..a + b]))
}

/// Every `<trophy ...>` of an SFM into `set`: grade, hidden, pid and, with `names`, the
/// title, name and detail.
fn sfm_parse(set: &mut Set, x: &str, names: bool) {
    let first = x.find("<trophy ").unwrap_or(x.len());
    if names {
        if let Some(t) = xml_elem(&x[..first], "title-name") {
            set.title = t;
        }
        if let Some(t) = xml_elem(&x[..first], "title-detail") {
            set.title_detail = t;
        }
    }
    for (p, _) in x.match_indices("<trophy ") {
        let Some(te) = x[p..].find('>').map(|e| p + e) else {
            break;
        };
        let tag = &x[p..te];
        let Some(id) = xml_attr(tag, "id")
            .and_then(|v| atoi(&v).try_into().ok())
            .filter(|&i: &usize| i < MAX)
        else {
            continue;
        };
        if set.t.len() <= id {
            set.t.resize(id + 1, Def::default());
        }
        let d = &mut set.t[id];
        if let Some(v) = xml_attr(tag, "ttype") {
            d.grade = match v.as_bytes().first() {
                Some(b'P') => 1,
                Some(b'G') => 2,
                Some(b'S') => 3,
                Some(b'B') => 4,
                _ => 0,
            };
        }
        if let Some(v) = xml_attr(tag, "hidden") {
            d.hidden = v == "yes";
        }
        // A language file that leaves the link out keeps the configuration's.
        match xml_attr(tag, "pid") {
            Some(v) => d.pid = usize::try_from(atoi(&v)).ok(),
            None if !names => d.pid = None,
            None => {}
        }
        if names {
            let body = &x[te..];
            let lim = match (
                body[1..].find("<trophy ").map(|n| n + 1),
                body.find("</trophy>"),
            ) {
                (Some(n), Some(c)) if c < n => c,
                (Some(n), _) => n,
                (None, Some(c)) => c,
                (None, None) => body.len(),
            };
            if let Some(n) = xml_elem(&body[..lim], "name").filter(|n| !n.is_empty()) {
                d.name = n;
            }
            if let Some(n) = xml_elem(&body[..lim], "detail").filter(|n| !n.is_empty()) {
                d.detail = n;
            }
        }
    }
}

/// C `atoi`: an optional sign and leading digits, 0 for none.
fn atoi(s: &str) -> i64 {
    let s = s.trim_start();
    let (neg, digits) = s
        .strip_prefix('-')
        .map_or((false, s.strip_prefix('+').unwrap_or(s)), |d| (true, d));
    let v = digits
        .bytes()
        .take_while(u8::is_ascii_digit)
        .fold(0i64, |v, d| {
            v.saturating_mul(10).saturating_add(i64::from(d - b'0'))
        });
    if neg { -v } else { v }
}

/// The overlay's font is ASCII: accents folded, typographic marks to plain ones, at most
/// `cap - 1` bytes.
fn fold_ascii(s: &str, cap: usize) -> String {
    const LATIN1: [&str; 64] = [
        "A", "A", "A", "A", "A", "A", "AE", "C", "E", "E", "E", "E", "I", "I", "I", "I", "D", "N",
        "O", "O", "O", "O", "O", "x", "O", "U", "U", "U", "U", "Y", "Th", "ss", "a", "a", "a", "a",
        "a", "a", "ae", "c", "e", "e", "e", "e", "i", "i", "i", "i", "d", "n", "o", "o", "o", "o",
        "o", "/", "o", "u", "u", "u", "u", "y", "th", "y",
    ];
    let mut out = String::new();
    for c in s.chars() {
        if out.len() + 4 >= cap {
            break;
        }
        let one;
        let r = match c as u32 {
            32..=126 => {
                one = c.to_string();
                one.as_str()
            }
            0..=31 | 0xA0 => " ",
            v @ 0xC0..=0xFF => LATIN1[(v - 0xC0) as usize],
            0x2018 | 0x2019 | 0x201A | 0x2032 | 0xB4 => "'",
            0x201C | 0x201D | 0x201E | 0xAB | 0xBB => "\"",
            0x2013 | 0x2014 | 0x2212 => "-",
            0x2026 => "...",
            0x152 => "OE",
            0x153 => "oe",
            0xA1 | 0xBF | 0xAD => "",
            0x2122 => "(TM)",
            0xAE => "(R)",
            0xA9 => "(C)",
            0xBA | 0xB0 => "o",
            0xAA => "a",
            _ => "?",
        };
        for b in r.chars() {
            if out.len() + 1 >= cap {
                break;
            }
            out.push(b);
        }
    }
    out
}

/// `TROP_xx.SFM` by `APH_LANGUAGE` (the system language numbers); English when unset or
/// unknown.
fn chosen_language() -> u32 {
    let Ok(e) = std::env::var("APH_LANGUAGE") else {
        return 1;
    };
    let l = e.to_ascii_lowercase();
    [
        ("en", "english", 1),
        ("fr", "french", 2),
        ("es", "spanish", 3),
        ("de", "german", 4),
        ("it", "italian", 5),
        ("nl", "dutch", 6),
    ]
    .into_iter()
    .find(|&(code, name, id)| l == code || l == name || atoi(&l) == i64::from(id))
    .map_or(1, |(_, _, id)| id)
}

/// RGBA8 pixels of a PNG.
fn png_rgba(data: &[u8]) -> Option<(Vec<u8>, usize, usize)> {
    let mut d = png::Decoder::new(std::io::Cursor::new(data));
    d.set_transformations(
        png::Transformations::normalize_to_color8() | png::Transformations::ALPHA,
    );
    let mut r = d.read_info().ok()?;
    let mut buf = vec![0; r.output_buffer_size()?];
    let info = r.next_frame(&mut buf).ok()?;
    buf.truncate(info.buffer_size());
    let (w, h) = (info.width as usize, info.height as usize);
    let px = match info.color_type {
        png::ColorType::Rgba => buf,
        png::ColorType::GrayscaleAlpha => buf
            .as_chunks::<2>()
            .0
            .iter()
            .flat_map(|&[g, a]| [g, g, g, a])
            .collect(),
        png::ColorType::Rgb => buf
            .as_chunks::<3>()
            .0
            .iter()
            .flat_map(|&[r, g, b]| [r, g, b, 255])
            .collect(),
        png::ColorType::Grayscale => buf.iter().flat_map(|&g| [g, g, g, 255]).collect(),
        png::ColorType::Indexed => return None,
    };
    Some((px, w, h))
}

// ---- Loading ----

/// Reads the set of `comm` and installs it in the player's folder (once per id).
fn set_load(set: &mut Set, comm: &str) {
    if set.comm == comm {
        return;
    }
    *set = Set {
        comm: comm.to_owned(),
        ..Set::default()
    };
    let disc = format!("/dev_bdvd/PS3_GAME/TROPDIR/{comm}/TROPHY.TRP");
    let trp_path = translate(&disc)
        .filter(|p| file_size(p).is_some_and(|n| n > 0))
        .unwrap_or_else(|| {
            let root = std::env::var("PS3_VFS_ROOT")
                .ok()
                .filter(|r| !r.is_empty())
                .unwrap_or_else(|| ".".into());
            PathBuf::from(format!("{root}/PS3_GAME/TROPDIR/{comm}/TROPHY.TRP"))
        });
    let data = std::fs::read(&trp_path)
        .ok()
        .filter(|d| !d.is_empty() && d.len() <= 64 << 20);
    if data.is_none() {
        eprintln!(
            "[trophy] no trophy set: {} not found (trophies are still kept, without names)",
            trp_path.display()
        );
    }
    let d = data.as_deref().unwrap_or_default();
    let lname = format!("TROP_{:02}.SFM", chosen_language());
    let deflt = trp_find(d, "TROP.SFM");
    let (lang, lname) =
        trp_find(d, &lname).map_or((deflt, "TROP.SFM".to_owned()), |l| (Some(l), lname));
    if let Some(c) = trp_find(d, "TROPCONF.SFM") {
        sfm_parse(set, &String::from_utf8_lossy(c), false);
    }
    // English names first: a language file missing one keeps it.
    if let Some(e) = deflt {
        sfm_parse(set, &String::from_utf8_lossy(e), true);
    }
    if let Some(l) = lang.filter(|l| Some(l.as_ptr()) != deflt.map(<[u8]>::as_ptr)) {
        sfm_parse(set, &String::from_utf8_lossy(l), true);
    }
    if !set.t.is_empty() {
        set.loaded = true;
        let mut g = [0; 5];
        for d in &set.t {
            g[usize::try_from(d.grade)
                .ok()
                .filter(|&g| g <= 4)
                .unwrap_or(0)] += 1;
        }
        eprintln!(
            "[trophy] {comm}: \"{}\", {} trophies ({} platinum, {} gold, {} silver, {} bronze), names from {lname}",
            set.title,
            set.t.len(),
            g[1],
            g[2],
            g[3],
            g[4]
        );
    }
    // The player's folder on the PS3 hard drive.
    set.dir = translate(&format!("/dev_hdd0/home/00000001/trophy/{comm}")).unwrap_or_else(|| {
        let h = std::env::var("PS3_HDD0_ROOT")
            .ok()
            .filter(|h| !h.is_empty())
            .unwrap_or_else(|| "dev_hdd0".into());
        [h.as_str(), "home", "00000001", "trophy", comm]
            .iter()
            .collect()
    });
    let _ = std::fs::create_dir_all(&set.dir);
    // Before anything can be unlocked, and saved without these.
    if let Err(e) = state_load(set) {
        eprintln!(
            "[trophy] {} can't be read: {e}",
            set.path("trophies.txt").display()
        );
    }
    if data.is_some() {
        install_and_icons(set, d, lang);
    }
}

/// The set into the player's folder (the launcher reads it there), the icons to the overlay.
fn install_and_icons(set: &Set, trp: &[u8], lang: Option<&[u8]>) {
    let fresh =
        trp_find(trp, "TROPCONF.SFM").is_some_and(|c| install(&set.path("TROPCONF.SFM"), c));
    if let Some(l) = lang {
        install(&set.path("TROP.SFM"), l);
    }
    if let Some(png) = trp_find(trp, "ICON0.PNG") {
        install(&set.path("ICON0.PNG"), png);
    }
    for i in 0..set.t.len() {
        let name = format!("TROP{i:03}.PNG");
        let Some(png) = trp_find(trp, &name) else {
            continue;
        };
        install(&set.path(&name), png);
        if let Some((px, w, h)) = png_rgba(png) {
            crate::host_trophies::set_icon(i, &px, w, h);
        }
    }
    if fresh {
        eprintln!(
            "[trophy] installed the trophy set into {}",
            set.dir.display()
        );
    }
}

// ---- trophies.txt and the older JSON files ----

fn state_load(set: &mut Set) -> std::io::Result<usize> {
    let d = match std::fs::read(set.path("trophies.txt")) {
        Ok(d) => d,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(0),
        Err(e) => return Err(e),
    };
    let mut got = 0;
    for line in String::from_utf8_lossy(&d)
        .lines()
        .filter(|l| l.as_bytes().first().is_some_and(u8::is_ascii_digit))
    {
        let mut f = line.split_ascii_whitespace();
        let Some(id) = f
            .next()
            .map(atoi)
            .and_then(|i| usize::try_from(i).ok())
            .filter(|&i| i < MAX)
        else {
            continue;
        };
        let t = f.next().map_or(0, atoi).max(1);
        got += 1;
        set.when[id] = Some(set.when[id].map_or(t, |w| w.min(t)));
    }
    Ok(got)
}

/// Writes the unlocks, with any the file already has. When the file is there and can't be read
/// it is left alone, as it may hold more than we know of: the next unlock tries again.
fn state_save(set: &mut Set) {
    use std::fmt::Write;
    if let Err(e) = state_load(set) {
        eprintln!(
            "[trophy] WARNING: {} can't be read ({e}), so it is not replaced",
            set.path("trophies.txt").display()
        );
        return;
    }
    let mut b = format!(
        "# Aphelion trophies: {} ({})\n# <trophy id> <unlocked at, unix seconds UTC> <name>\n",
        set.title, set.comm
    );
    for (i, w) in set.when.iter().enumerate() {
        if let Some(w) = w {
            let name = set.t.get(i).map_or("", |d| d.name.as_str());
            let _ = writeln!(b, "{i} {w} {}", fold_ascii(name, 128));
        }
    }
    let p = set.path("trophies.txt");
    if write_all(&p, b.as_bytes()).is_err() {
        eprintln!("[trophy] WARNING: could not write {}", p.display());
    }
}

/// `{"trophies": [{"id": N, "timestamp": T}, ...]}`, the format of builds before 0.9.7: each
/// id not yet unlocked (or unlocked later than the file says) taken.
fn legacy_merge(set: &mut Set, path: &Path) -> usize {
    let Ok(d) = std::fs::read_to_string(path) else {
        return 0;
    };
    let mut got = 0;
    let ids: Vec<usize> = d.match_indices("\"id\"").map(|(p, _)| p).collect();
    for (k, &p) in ids.iter().enumerate() {
        let Some(c) = d[p + 4..].find(':').map(|c| p + 4 + c) else {
            break;
        };
        let next = ids.get(k + 1).copied().unwrap_or(d.len());
        let t = d[c..]
            .find("\"timestamp\"")
            .map(|ts| c + ts)
            .filter(|&ts| ts < next)
            .and_then(|ts| d[ts + 11..].find(':').map(|tc| atoi(&d[ts + 12 + tc..])))
            .unwrap_or(0);
        let Some(id) = usize::try_from(atoi(&d[c + 1..]))
            .ok()
            .filter(|&i| i < set.count())
        else {
            continue;
        };
        match set.when[id] {
            None => {
                got += 1;
                set.when[id] = Some(t.max(1));
            }
            Some(w) if t > 0 && t < w => set.when[id] = Some(t),
            Some(_) => {}
        }
    }
    if got > 0 {
        eprintln!(
            "[trophy] brought over {got} unlock(s) from {}",
            path.display()
        );
    }
    got
}

/// Every `*.json` in `dir`.
fn legacy_scan_dir(set: &mut Set, dir: &Path) -> usize {
    let Ok(rd) = std::fs::read_dir(dir) else {
        return 0;
    };
    rd.flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.is_file()
                && p.extension().is_some_and(|x| x == "json")
                && p.file_name().is_some_and(|n| n.len() >= 6)
        })
        .map(|p| legacy_merge(set, &p))
        .sum()
}

fn legacy_import(set: &mut Set, comm9: &str) -> usize {
    let file = format!("{comm9}.json");
    let mut got = legacy_merge(set, &Path::new("gamedata/trophies").join(&file));
    got += legacy_scan_dir(set, &set.path("import"));
    // The Windows launcher runs builds\vNN\<game>.exe: its other builds kept their own.
    #[cfg(windows)]
    if let Some(dir) = std::env::current_exe()
        .ok()
        .and_then(|e| e.parent().map(Path::to_path_buf))
    {
        let parent = dir.parent().filter(|p| {
            p.file_name()
                .is_some_and(|n| n.eq_ignore_ascii_case("builds"))
        });
        match parent.and_then(|p| std::fs::read_dir(p).ok()) {
            Some(rd) => {
                for b in rd.flatten().filter(|e| {
                    e.path().is_dir() && !e.file_name().to_string_lossy().starts_with('.')
                }) {
                    got +=
                        legacy_merge(set, &b.path().join("gamedata").join("trophies").join(&file));
                }
            }
            None => got += legacy_merge(set, &dir.join("gamedata").join("trophies").join(&file)),
        }
    }
    got
}

// ---- The overlay ----

fn ui_push(set: &Set) {
    let t = set
        .t
        .iter()
        .take(crate::host_trophies::MAX)
        .enumerate()
        .map(|(i, d)| crate::host_trophies::Trophy {
            id: i as i32,
            grade: d.grade,
            hidden: d.hidden,
            when: set.when[i].unwrap_or(0),
            name: if d.name.is_empty() {
                format!("Trophy {i}")
            } else {
                fold_ascii(&d.name, 128)
            },
            detail: fold_ascii(&d.detail, 256),
        })
        .collect();
    crate::host_trophies::set(&fold_ascii(&set.title, 128), t);
}

/// Unlocks `id` now with the platinum it completes; `Ok(platinum)`, or `Err(true)` already
/// unlocked, `Err(false)` no such trophy.
fn unlock(set: &mut Set, id: i32) -> Result<Option<usize>, bool> {
    let i = set.valid(id).ok_or(false)?;
    if set.when[i].is_some() {
        return Err(true);
    }
    let t = now();
    set.when[i] = Some(t);
    let p = set.platinum_due();
    if let Some(p) = p {
        set.when[p] = Some(t);
    }
    state_save(set);
    Ok(p)
}

fn announce(set: &Set, id: usize, why: Option<&str>) {
    let d = set.t.get(id);
    let name = d.map_or("?", |d| {
        if d.name.is_empty() {
            "?"
        } else {
            d.name.as_str()
        }
    });
    eprintln!(
        "[trophy] unlocked {id} \"{}\" ({}){} -- {} of {}",
        fold_ascii(name, 128),
        grade_name(set.grade(id)),
        why.map_or(String::new(), |w| format!(": {w}")),
        set.unlocked_count(),
        set.t.len()
    );
    crate::host_trophies::unlocked(id as i32, set.when[id].unwrap_or(0), true);
}

/// The host unlocks `id` itself (the game's own rules): 0 unlocked now, 1 already (or the
/// gate is closed), -1 no set or no such trophy.
pub fn host_unlock(id: i32, why: &str) -> i32 {
    if !with(|l| l.set.loaded && !l.set.dir.as_os_str().is_empty()) {
        return -1;
    }
    if gate_closed(id) {
        return 1;
    }
    let r = with(|l| {
        let r = unlock(&mut l.set, id);
        if let Ok(p) = r {
            announce(&l.set, id as usize, Some(why));
            if let Some(p) = p {
                announce(&l.set, p, Some("every other trophy"));
            }
        }
        r
    });
    match r {
        Ok(_) => {
            if let Some(h) = hook() {
                h(id);
            }
            0
        }
        Err(true) => 1,
        Err(false) => -1,
    }
}

// ---- Guest memory ----

/// `s` into a `cap`-byte field, NUL-padded.
fn put_str(ea: u32, s: &str, cap: u32) {
    let b = &s.as_bytes()[..s.len().min(cap as usize - 1)];
    guest::write(ea, b);
    guest::zero(ea + b.len() as u32, cap - b.len() as u32);
}

/// CellRtcTick: microseconds since 0001-01-01 00:00 UTC.
const fn rtc_tick(unix_s: i64) -> u64 {
    (unix_s as u64)
        .wrapping_mul(1_000_000)
        .wrapping_add(62_135_596_800_000_000)
}

/// The context's index, or its error.
fn ctx_index(l: &Lib, c: i32) -> Result<usize, i32> {
    if c == 0 {
        return Err(INVALID_CONTEXT);
    }
    usize::try_from(c - 1)
        .ok()
        .filter(|&i| i < SLOTS && l.ctx[i].is_some())
        .ok_or(UNKNOWN_CONTEXT)
}

fn handle_index(l: &Lib, h: i32) -> Result<usize, i32> {
    if h == 0 {
        return Err(INVALID_HANDLE);
    }
    usize::try_from(h - 1)
        .ok()
        .filter(|&i| i < SLOTS && l.handle[i])
        .ok_or(UNKNOWN_HANDLE)
}

/// Checks a call on a registered context: initialised, the context exists and is registered.
/// Its set is then the one loaded: a title may have a context for another set too, and every
/// unlock is on disk already.
fn registered(l: &mut Lib, c: i32) -> Result<usize, i32> {
    if !l.on {
        return Err(NOT_INITIALIZED);
    }
    let i = ctx_index(l, c)?;
    let comm = match &l.ctx[i] {
        Some((c, comm)) if c.registered => comm,
        _ => return Err(CONTEXT_NOT_REGISTERED),
    };
    if l.set.comm != *comm {
        set_load(&mut l.set, comm);
        ui_push(&l.set);
    }
    Ok(i)
}

fn rc(r: Result<(), i32>) -> i32 {
    crate::libs::rc(r)
}

// ---- API ----

pub fn sceNpTrophyInit(_pool: u32, _size: u32, _container: u32, _options: u64) -> i32 {
    with(|l| {
        if l.on {
            return ALREADY_INITIALIZED;
        }
        l.on = true;
        l.ctx = Default::default();
        l.handle = [false; SLOTS];
        CELL_OK
    })
}

/// Every unlock is saved when it happens; the set stays loaded for the next init.
pub fn sceNpTrophyTerm() -> i32 {
    with(|l| {
        if !l.on {
            return NOT_INITIALIZED;
        }
        l.on = false;
        l.ctx = Default::default();
        l.handle = [false; SLOTS];
        CELL_OK
    })
}

/// The communication id is nine letters or digits and a two-digit number:
/// `"NPWR00941_00"`.
pub fn sceNpTrophyCreateContext(context: u32, comm_id: u32, _sign: u32, _options: u64) -> i32 {
    with(|l| {
        if !l.on {
            return NOT_INITIALIZED;
        }
        if context == 0 || comm_id == 0 {
            return INVALID_ARGUMENT;
        }
        let id9: String = guest::read(comm_id, 9)
            .into_iter()
            .take_while(u8::is_ascii_alphanumeric)
            .map(char::from)
            .collect();
        if id9.is_empty() {
            return INVALID_NP_COMM_ID;
        }
        let comm = format!("{id9}_{:02}", guest::read(comm_id + 10, 1)[0]);
        let Some(i) = l.ctx.iter().position(Option::is_none) else {
            return EXCEEDS_MAX;
        };
        if !l.ctx.iter().flatten().any(|(c, _)| c.registered) {
            set_load(&mut l.set, &comm);
        }
        l.ctx[i] = Some((Context::default(), comm));
        guest::w32(context, i as u32 + 1);
        CELL_OK
    })
}

pub fn sceNpTrophyDestroyContext(context: i32) -> i32 {
    with(|l| {
        if !l.on {
            return NOT_INITIALIZED;
        }
        rc(ctx_index(l, context).map(|i| l.ctx[i] = None))
    })
}

pub fn sceNpTrophyCreateHandle(handle: u32) -> i32 {
    with(|l| {
        if !l.on {
            return NOT_INITIALIZED;
        }
        if handle == 0 {
            return INVALID_ARGUMENT;
        }
        let Some(i) = l.handle.iter().position(|&u| !u) else {
            return EXCEEDS_MAX;
        };
        l.handle[i] = true;
        guest::w32(handle, i as u32 + 1);
        CELL_OK
    })
}

pub fn sceNpTrophyDestroyHandle(handle: i32) -> i32 {
    with(|l| {
        if !l.on {
            return NOT_INITIALIZED;
        }
        rc(handle_index(l, handle).map(|i| l.handle[i] = false))
    })
}

/// Loads the set and the player's unlocks, reports "installed" to `status_cb` at once and
/// "processing complete" on the title's next sysutil poll.
pub fn sceNpTrophyRegisterContext(
    context: i32,
    handle: i32,
    status_cb: u32,
    arg: u32,
    _options: u64,
) -> i32 {
    let had = with(|l| {
        if !l.on {
            return Err(NOT_INITIALIZED);
        }
        let i = ctx_index(l, context)?;
        handle_index(l, handle)?;
        if status_cb == 0 {
            return Err(INVALID_ARGUMENT);
        }
        let comm = l.ctx[i]
            .as_ref()
            .map(|(_, c)| c.clone())
            .unwrap_or_default();
        let comm9 = comm
            .rsplit_once('_')
            .map_or(comm.as_str(), |(a, _)| a)
            .to_owned();
        let set = &mut l.set;
        set_load(set, &comm);
        let (mut got, mut merged, mut plat) = (0, 0, None);
        if !set.dir.as_os_str().is_empty() {
            got = state_load(set).unwrap_or(0);
            merged = legacy_import(set, &comm9);
            plat = set.platinum_due();
            if let Some(p) = plat {
                set.when[p] = Some(now());
            }
            if merged > 0 || plat.is_some() {
                state_save(set);
            }
        }
        if let Some((c, _)) = l.ctx[i].as_mut() {
            c.registered = true;
        }
        let set = &l.set;
        eprintln!(
            "[trophy] {} of {} unlocked ({got} from {}{})",
            set.unlocked_count(),
            set.t.len(),
            set.path("trophies.txt").display(),
            if merged > 0 {
                ", the rest from older builds' files"
            } else {
                ""
            }
        );
        ui_push(set);
        if let Some(p) = plat {
            announce(set, p, Some("every other trophy"));
        }
        Ok((0..set.count())
            .filter(|&i| set.when[i].is_some())
            .collect::<Vec<_>>())
    });
    let had = match had {
        Ok(h) => h,
        Err(e) => return e,
    };
    // The game's rules for what was unlocked before this start too (a higher trophy that
    // brings lower ones, found unlocked, is never asked for again).
    if let Some(h) = hook() {
        for i in had {
            h(i as c_int);
        }
    }
    let ctx = u64::from(context.cast_unsigned());
    guest::call(status_cb, &[ctx, INSTALLED, 0, 0, u64::from(arg)]);
    // The callback may have ended the library or the context.
    let still = with(|l| {
        if !l.on {
            return Err(NOT_INITIALIZED);
        }
        ctx_index(l, context).map_err(|_| UNKNOWN_CONTEXT)?;
        handle_index(l, handle).map_err(|_| UNKNOWN_HANDLE)
    });
    if let Err(e) = still {
        return e;
    }
    guest::queue(status_cb, &[ctx, PROCESSING_COMPLETE, 0, 0, u64::from(arg)]);
    CELL_OK
}

/// 1 MiB, as a 64-bit big-endian value.
pub fn sceNpTrophyGetRequiredDiskSpace(context: i32, _handle: i32, req: u32, _options: u64) -> i32 {
    with(|l| {
        if !l.on {
            return NOT_INITIALIZED;
        }
        if let Err(e) = ctx_index(l, context) {
            return e;
        }
        if req == 0 {
            return INVALID_ARGUMENT;
        }
        guest::write(req, &(1u64 << 20).to_be_bytes());
        CELL_OK
    })
}

pub fn sceNpTrophyGetGameInfo(context: i32, _handle: i32, details: u32, data: u32) -> i32 {
    with(|l| {
        if let Err(e) = registered(l, context) {
            return e;
        }
        let set = &l.set;
        let (mut all, mut got) = ([0u32; 5], [0u32; 5]);
        for (i, d) in set.t.iter().enumerate() {
            let g = usize::try_from(d.grade)
                .ok()
                .filter(|&g| (1..=4).contains(&g))
                .unwrap_or(0);
            all[g] += 1;
            got[g] += u32::from(set.when[i].is_some());
        }
        let unlocked = if set.t.is_empty() {
            set.unlocked_count() as u32
        } else {
            got.iter().sum()
        };
        if details != 0 {
            guest::w32(details, set.count() as u32);
            for (k, n) in all[1..].iter().enumerate() {
                guest::w32(details + 4 + 4 * k as u32, *n);
            }
            put_str(details + 20, &set.title, NAME_SIZE);
            put_str(details + 148, &set.title_detail, DESC_SIZE);
            guest::zero(details + 1172, 4);
        }
        if data != 0 {
            guest::w32(data, unlocked);
            for (k, n) in got[1..].iter().enumerate() {
                guest::w32(data + 4 + 4 * k as u32, *n);
            }
        }
        CELL_OK
    })
}

pub fn sceNpTrophyGetTrophyInfo(
    context: i32,
    _handle: i32,
    id: i32,
    details: u32,
    data: u32,
) -> i32 {
    with(|l| {
        if let Err(e) = registered(l, context) {
            return e;
        }
        let set = &l.set;
        let Some(i) = set.valid(id) else {
            return INVALID_ARGUMENT;
        };
        let d = set.t.get(i).cloned().unwrap_or_default();
        if details != 0 {
            guest::w32(details, i as u32);
            guest::wi32(details + 4, d.grade);
            put_str(details + 8, &d.name, NAME_SIZE);
            put_str(details + 136, &d.detail, DESC_SIZE);
            guest::w8(details + 1160, u8::from(d.hidden));
            guest::zero(details + 1161, 3);
        }
        if data != 0 {
            let tick = set.when[i].map_or(0, rtc_tick);
            guest::write(data, &tick.to_be_bytes());
            guest::w32(data + 8, i as u32);
            guest::w8(data + 12, u8::from(set.when[i].is_some()));
            guest::zero(data + 13, 3);
        }
        CELL_OK
    })
}

pub fn sceNpTrophyUnlockTrophy(context: i32, handle: i32, id: i32, platinum: u32) -> i32 {
    let checked = with(|l| {
        if !l.on {
            return Err(NOT_INITIALIZED);
        }
        ctx_index(l, context)?;
        handle_index(l, handle)?;
        registered(l, context)?;
        if platinum != 0 {
            guest::wi32(platinum, -1);
        }
        let i = l.set.valid(id).ok_or(INVALID_ARGUMENT)?;
        if l.set.grade(i) == PLATINUM {
            return Err(CANNOT_UNLOCK_PLATINUM);
        }
        Ok(())
    });
    if let Err(e) = checked {
        return e;
    }
    if gate_closed(id) {
        return ALREADY_UNLOCKED;
    }
    let r = with(|l| {
        if l.set.dir.as_os_str().is_empty() {
            return Err(false);
        }
        let r = unlock(&mut l.set, id);
        if let Ok(p) = r {
            announce(&l.set, id as usize, None);
            if let Some(p) = p {
                if platinum != 0 {
                    guest::w32(platinum, p as u32);
                }
                announce(&l.set, p, Some("every other trophy"));
            }
        }
        r
    });
    match r {
        Ok(_) => {
            if let Some(h) = hook() {
                h(id);
            }
            CELL_OK
        }
        Err(true) => ALREADY_UNLOCKED,
        Err(false) => INVALID_ARGUMENT,
    }
}

/// One bit per trophy (bit `i % 32` of word `i / 32`, big-endian words) and the count.
pub fn sceNpTrophyGetTrophyUnlockState(context: i32, _handle: i32, flags: u32, count: u32) -> i32 {
    with(|l| {
        if let Err(e) = registered(l, context) {
            return e;
        }
        if flags == 0 || count == 0 {
            return INVALID_ARGUMENT;
        }
        let set = &l.set;
        let mut w = [0u32; MAX / 32];
        for i in (0..set.count()).filter(|&i| set.when[i].is_some()) {
            w[i / 32] |= 1 << (i % 32);
        }
        for (k, v) in w.iter().enumerate() {
            guest::w32(flags + 4 * k as u32, *v);
        }
        guest::w32(count, set.count() as u32);
        CELL_OK
    })
}

pub fn sceNpTrophyGetGameProgress(context: i32, _handle: i32, percentage: u32) -> i32 {
    with(|l| {
        if let Err(e) = registered(l, context) {
            return e;
        }
        if percentage == 0 {
            return INVALID_ARGUMENT;
        }
        let set = &l.set;
        guest::w32(
            percentage,
            (set.unlocked_count() * 100 / set.count()) as u32,
        );
        CELL_OK
    })
}

pub mod ffi {
    //! The game project's calls.
    use std::ffi::{CStr, c_char, c_int};

    /// `int sceNpTrophyHostUnlock(int id, const char* why)`: [`super::host_unlock`].
    ///
    /// # Safety
    /// `why` is null or NUL-terminated.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn sceNpTrophyHostUnlock(id: c_int, why: *const c_char) -> c_int {
        let why = if why.is_null() {
            String::new()
        } else {
            // SAFETY: as the caller promises.
            unsafe { CStr::from_ptr(why) }
                .to_string_lossy()
                .into_owned()
        };
        super::host_unlock(id, &why)
    }

    /// `void sceNpTrophySetUnlockGate(int (*gate)(void))`: while `gate` answers nonzero, no
    /// unlock counts.
    #[unsafe(no_mangle)]
    pub extern "C" fn sceNpTrophySetUnlockGate(gate: Option<extern "C" fn() -> c_int>) {
        *super::GATE
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = gate;
    }

    /// `void sceNpTrophySetUnlockHook(void (*hook)(int))`: called after each unlock, and at
    /// registration for each trophy already unlocked.
    #[unsafe(no_mangle)]
    pub extern "C" fn sceNpTrophySetUnlockHook(hook: Option<extern "C" fn(c_int)>) {
        *super::HOOK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = hook;
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use std::cell::RefCell;

    thread_local! {
        /// Where the guest's paths land in these tests.
        pub static ROOT: RefCell<Option<PathBuf>> = const { RefCell::new(None) };
    }

    static SERIAL: Mutex<()> = Mutex::new(());

    /// A TRP of `files`.
    fn trp(files: &[(&str, &[u8])]) -> Vec<u8> {
        let mut d = vec![0u8; 0x40];
        d[..4].copy_from_slice(&[0xDC, 0xA2, 0x4D, 0]);
        d[16..20].copy_from_slice(&(files.len() as u32).to_be_bytes());
        d[20..24].copy_from_slice(&0x40u32.to_be_bytes());
        let mut off = 0x40 + 0x40 * files.len();
        let mut body = Vec::new();
        for (name, data) in files {
            let mut e = [0u8; 0x40];
            e[..name.len()].copy_from_slice(name.as_bytes());
            e[32..40].copy_from_slice(&(off as u64).to_be_bytes());
            e[40..48].copy_from_slice(&(data.len() as u64).to_be_bytes());
            d.extend_from_slice(&e);
            body.extend_from_slice(data);
            off += data.len();
        }
        d.extend(body);
        d
    }

    const CONF: &str = r#"<trophyconf><trophy id="000" hidden="no" ttype="P" pid="-1"></trophy>
<trophy id="001" hidden="no" ttype="B" pid="000"></trophy><trophy id="002" hidden="yes" ttype="G" pid="000"></trophy></trophyconf>"#;
    const NAMES: &str = r#"<trophyconf><title-name>Caf&#233; &amp; Co</title-name><title-detail>All
of them</title-detail>
<trophy id="000" ttype="P"><name>Platinum</name><detail>Everything</detail></trophy>
<trophy id="001" ttype="B"><name>First &quot;one&quot;</name><detail>Do it</detail></trophy>
<trophy id="002" ttype="G"><name>Second</name><detail>Again</detail></trophy></trophyconf>"#;

    struct Env {
        _g: MutexGuard<'static, ()>,
        dir: PathBuf,
    }

    impl Drop for Env {
        fn drop(&mut self) {
            ROOT.with_borrow_mut(|r| *r = None);
            let _ = std::fs::remove_dir_all(&self.dir);
        }
    }

    /// A disc with the set above under a fresh root, the library reset.
    fn env(name: &str) -> Env {
        let g = SERIAL.lock().unwrap_or_else(PoisonError::into_inner);
        let dir = std::env::temp_dir().join(format!("peri-trophy-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let tropdir = dir.join("dev_bdvd/PS3_GAME/TROPDIR/NPWR00001_00");
        std::fs::create_dir_all(&tropdir).unwrap();
        std::fs::write(
            tropdir.join("TROPHY.TRP"),
            trp(&[
                ("TROPCONF.SFM", CONF.as_bytes()),
                ("TROP.SFM", NAMES.as_bytes()),
            ]),
        )
        .unwrap();
        ROOT.with_borrow_mut(|r| *r = Some(dir.clone()));
        *lib() = None;
        *HOOK.lock().unwrap() = None;
        *GATE.lock().unwrap() = None;
        guest::reset();
        guest::write(0x100, b"NPWR00001\0\0");
        Env { _g: g, dir }
    }

    /// Init, a context and a handle (both 1), registered.
    fn register() {
        assert_eq!(sceNpTrophyInit(0, 0, 0, 0), CELL_OK);
        assert_eq!(sceNpTrophyCreateContext(0x200, 0x100, 0, 0), CELL_OK);
        assert_eq!(sceNpTrophyCreateHandle(0x204), CELL_OK);
        assert_eq!(sceNpTrophyRegisterContext(1, 1, 0x300, 0xCAFE, 0), CELL_OK);
    }

    #[test]
    fn the_set_is_read_from_the_disc() {
        let e = env("read");
        register();
        with(|l| {
            assert_eq!(l.set.title, "Caf\u{e9} & Co");
            assert_eq!(l.set.title_detail, "All of them");
            assert_eq!(l.set.t.len(), 3);
            assert_eq!(l.set.t[1].name, "First \"one\"");
            assert_eq!(
                (l.set.t[2].grade, l.set.t[2].hidden, l.set.t[2].pid),
                (2, true, Some(0))
            );
            assert_eq!(l.set.t[0].pid, None);
        });
        let home = e.dir.join("dev_hdd0/home/00000001/trophy/NPWR00001_00");
        assert_eq!(
            std::fs::read(home.join("TROPCONF.SFM")).unwrap(),
            CONF.as_bytes()
        );
        assert_eq!(sceNpTrophyGetGameInfo(1, 1, 0x1000, 0x2000), CELL_OK);
        assert_eq!(
            [0, 4, 8, 12, 16].map(|o| guest::r32(0x1000 + o)),
            [3, 1, 1, 0, 1]
        );
        assert_eq!(guest::cstr(0x1000 + 20, 128), "Caf\u{e9} & Co".as_bytes());
    }

    #[test]
    fn registration_reports_installed_then_complete_on_the_next_poll() {
        let _e = env("reg");
        register();
        let calls = guest::CALLS.with_borrow(Clone::clone);
        assert_eq!(calls, [(0x300, [1, 3, 0, 0, 0xCAFE, 0, 0, 0])]);
        let q = guest::QUEUED.with_borrow(Clone::clone);
        assert_eq!(q, [(0x300, [1, 8, 0, 0, 0xCAFE, 0, 0, 0])]);
    }

    #[test]
    fn ids_and_limits() {
        let _e = env("ids");
        assert_eq!(
            sceNpTrophyCreateContext(0x200, 0x100, 0, 0),
            NOT_INITIALIZED
        );
        assert_eq!(sceNpTrophyInit(0, 0, 0, 0), CELL_OK);
        assert_eq!(sceNpTrophyInit(0, 0, 0, 0), ALREADY_INITIALIZED);
        assert_eq!(sceNpTrophyCreateContext(0, 0x100, 0, 0), INVALID_ARGUMENT);
        for i in 1..=4 {
            assert_eq!(sceNpTrophyCreateContext(0x200, 0x100, 0, 0), CELL_OK);
            assert_eq!(guest::r32(0x200), i);
            assert_eq!(sceNpTrophyCreateHandle(0x204), CELL_OK);
            assert_eq!(guest::r32(0x204), i);
        }
        assert_eq!(sceNpTrophyCreateContext(0x200, 0x100, 0, 0), EXCEEDS_MAX);
        assert_eq!(sceNpTrophyCreateHandle(0x204), EXCEEDS_MAX);
        // 0 is the invalid id, not an unknown one.
        assert_eq!(sceNpTrophyDestroyContext(0), INVALID_CONTEXT);
        assert_eq!(sceNpTrophyDestroyHandle(0), INVALID_HANDLE);
        assert_eq!(sceNpTrophyDestroyContext(5), UNKNOWN_CONTEXT);
        assert_eq!(sceNpTrophyGetRequiredDiskSpace(1, 1, 0x208, 0), CELL_OK);
        assert_eq!(guest::read(0x208, 8), (1u64 << 20).to_be_bytes());
        assert_eq!(sceNpTrophyDestroyContext(4), CELL_OK);
        assert_eq!(sceNpTrophyDestroyHandle(4), CELL_OK);
        assert_eq!(
            sceNpTrophyGetGameProgress(1, 1, 0x20C),
            CONTEXT_NOT_REGISTERED
        );
        guest::write(0x100, b"!bad");
        assert_eq!(
            sceNpTrophyCreateContext(0x200, 0x100, 0, 0),
            INVALID_NP_COMM_ID
        );
        assert_eq!(sceNpTrophyTerm(), CELL_OK);
        assert_eq!(sceNpTrophyTerm(), NOT_INITIALIZED);
    }

    #[test]
    fn unlocks_bring_the_platinum_and_persist() {
        let e = env("unlock");
        register();
        static SEEN: Mutex<Vec<c_int>> = Mutex::new(Vec::new());
        extern "C" fn seen(id: c_int) {
            SEEN.lock().unwrap().push(id);
        }
        ffi::sceNpTrophySetUnlockHook(Some(seen));
        assert_eq!(
            sceNpTrophyUnlockTrophy(1, 1, 0, 0x10),
            CANNOT_UNLOCK_PLATINUM
        );
        assert_eq!(sceNpTrophyUnlockTrophy(1, 1, 3, 0x10), INVALID_ARGUMENT);
        assert_eq!(sceNpTrophyUnlockTrophy(1, 1, 1, 0x10), CELL_OK);
        assert_eq!(guest::r32(0x10).cast_signed(), -1);
        assert_eq!(sceNpTrophyUnlockTrophy(1, 1, 1, 0x10), ALREADY_UNLOCKED);
        assert_eq!(host_unlock(2, "test"), 0);
        assert_eq!(sceNpTrophyGetTrophyUnlockState(1, 1, 0x40, 0x50), CELL_OK);
        assert_eq!(
            guest::r32(0x40),
            0b111,
            "the platinum came with the last one"
        );
        assert_eq!(guest::r32(0x50), 3);
        assert_eq!(sceNpTrophyGetGameProgress(1, 1, 0x20C), CELL_OK);
        assert_eq!(guest::r32(0x20C), 100);
        assert_eq!(*SEEN.lock().unwrap(), [1, 2]);
        assert_eq!(sceNpTrophyGetTrophyInfo(1, 1, 1, 0x1000, 0x2000), CELL_OK);
        assert_eq!(guest::cstr(0x1008, 128), b"First \"one\"");
        assert_eq!(guest::read(0x200C, 1), [1]);
        let txt = std::fs::read_to_string(
            e.dir
                .join("dev_hdd0/home/00000001/trophy/NPWR00001_00/trophies.txt"),
        )
        .unwrap();
        assert!(
            txt.lines()
                .any(|l| l.starts_with("1 ") && l.ends_with(" First \"one\"")),
            "{txt}"
        );
        assert_eq!(txt.lines().filter(|l| !l.starts_with('#')).count(), 3);
        // A new start reads them back.
        *lib() = None;
        register();
        assert_eq!(sceNpTrophyGetTrophyUnlockState(1, 1, 0x40, 0x50), CELL_OK);
        assert_eq!(guest::r32(0x40), 0b111);
        ffi::sceNpTrophySetUnlockHook(None);
    }

    /// A game's own rule may unlock one before the title has registered its context.
    #[test]
    fn an_unlock_before_registration_keeps_the_earlier_ones() {
        let _e = env("early");
        register();
        assert_eq!(sceNpTrophyUnlockTrophy(1, 1, 1, 0), CELL_OK);
        *lib() = None;
        assert_eq!(sceNpTrophyInit(0, 0, 0, 0), CELL_OK);
        assert_eq!(sceNpTrophyCreateContext(0x200, 0x100, 0, 0), CELL_OK);
        assert_eq!(host_unlock(2, "test"), 0);
        *lib() = None;
        register();
        with(|l| assert_eq!(l.set.unlocked_count(), 3));
    }

    #[test]
    fn a_damaged_or_unreadable_file_loses_nothing() {
        let e = env("damaged");
        let home = e.dir.join("dev_hdd0/home/00000001/trophy/NPWR00001_00");
        std::fs::create_dir_all(&home).unwrap();
        std::fs::write(home.join("trophies.txt"), b"1 1700000000 First \xFF\n").unwrap();
        register();
        with(|l| assert_eq!(l.set.when[1], Some(1_700_000_000)));

        // Anything but a missing file is left as it is, and tried again at the next unlock.
        *lib() = None;
        std::fs::remove_file(home.join("trophies.txt")).unwrap();
        std::fs::create_dir(home.join("trophies.txt")).unwrap();
        register();
        assert_eq!(sceNpTrophyUnlockTrophy(1, 1, 1, 0), CELL_OK);
        assert!(home.join("trophies.txt").is_dir());
        std::fs::remove_dir(home.join("trophies.txt")).unwrap();
        std::fs::write(home.join("trophies.txt"), b"0 5 x\n").unwrap();
        assert_eq!(sceNpTrophyUnlockTrophy(1, 1, 2, 0), CELL_OK);
        let txt = std::fs::read_to_string(home.join("trophies.txt")).unwrap();
        assert_eq!(txt.lines().filter(|l| !l.starts_with('#')).count(), 3);
        assert!(txt.contains("\n0 5 "), "{txt}");
    }

    #[test]
    fn a_second_set_keeps_its_unlocks_apart() {
        let e = env("two");
        register();
        guest::write(0x120, b"NPWR00002\0\0");
        assert_eq!(sceNpTrophyCreateContext(0x200, 0x120, 0, 0), CELL_OK);
        assert_eq!(sceNpTrophyRegisterContext(2, 1, 0x300, 0, 0), CELL_OK);
        assert_eq!(sceNpTrophyUnlockTrophy(1, 1, 1, 0), CELL_OK);
        let home = e.dir.join("dev_hdd0/home/00000001/trophy");
        assert!(home.join("NPWR00001_00/trophies.txt").exists());
        assert!(!home.join("NPWR00002_00/trophies.txt").exists());
    }

    #[test]
    fn older_json_files_merge_in() {
        let e = env("legacy");
        let import = e
            .dir
            .join("dev_hdd0/home/00000001/trophy/NPWR00001_00/import");
        std::fs::create_dir_all(&import).unwrap();
        std::fs::write(
            import.join("old.json"),
            r#"{"trophies": [ {"id": 2, "timestamp": 1700000000}, {"id": 9} ]}"#,
        )
        .unwrap();
        register();
        with(|l| {
            assert_eq!(l.set.when[2], Some(1_700_000_000));
            assert_eq!(l.set.when[1], None);
        });
    }

    #[test]
    fn the_gate_keeps_unlocks_out() {
        let _e = env("gate");
        register();
        extern "C" fn closed() -> c_int {
            1
        }
        ffi::sceNpTrophySetUnlockGate(Some(closed));
        assert_eq!(sceNpTrophyUnlockTrophy(1, 1, 1, 0), ALREADY_UNLOCKED);
        assert_eq!(host_unlock(1, "x"), 1);
        ffi::sceNpTrophySetUnlockGate(None);
        assert_eq!(host_unlock(1, "x"), 0);
    }

    #[test]
    fn text_helpers() {
        assert_eq!(
            fold_ascii("Caf\u{e9} \u{2014} \u{201C}x\u{201D}\u{2026}", 128),
            "Cafe - \"x\"..."
        );
        assert_eq!(fold_ascii("abcdefgh", 6), "ab");
        assert_eq!(xml_text("a &lt;b&gt;\r\n&#x41;  "), "a <b>  A");
        // The byte the entity search stops at may be inside a character.
        assert_eq!(xml_text("&quot;Sauv\u{e9}&quot;"), "\"Sauv\u{e9}\"");
        assert_eq!(
            xml_text("& \u{30E9}\u{30C1}\u{30A7}"),
            "& \u{30E9}\u{30C1}\u{30A7}"
        );
        assert_eq!(
            xml_attr(r#"<trophy xid="9" id='3'"#, "id").as_deref(),
            Some("3")
        );
        assert_eq!(atoi(" -12x"), -12);
        assert_eq!(rtc_tick(0), 62_135_596_800_000_000);
    }
}

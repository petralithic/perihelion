//! Guest path to host path: the one resolver, for cellFs, the system calls and everything else
//! in the runtime that is given a console path.
//!
//! A path is made canonical first (`.`, `..`, doubled slashes), as text, and only then matched
//! to a mount point. So `..` can't climb out of a mount or be taken through a link on the host,
//! and two spellings of one file always reach the same one. Links the player or a launcher put
//! in the game folder are followed: Aphelion builds the update's folder from them.

use super::{env, host, vfs_root};
use std::sync::OnceLock;

/// The longest guest path, with its NUL (`CELL_FS_MAX_FS_PATH_LENGTH`).
pub const GUEST_MAX: usize = 1024;
/// Room for a path the menu-archive hook writes back.
pub const HOST_MAX: usize = 1100;

/// `s` cut to at most `cap - 1` bytes, on a character boundary. For names in the log only: a cut
/// path is another file's.
pub fn cut(mut s: String, cap: usize) -> String {
    if s.len() >= cap {
        let mut end = cap.saturating_sub(1);
        while !s.is_char_boundary(end) {
            end -= 1;
        }
        s.truncate(end);
    }
    s
}

fn slashes(s: String) -> String {
    if s.contains('\\') {
        s.replace('\\', "/")
    } else {
        s
    }
}

/// The mod folders from `APH_MODS` (';'-separated, first = highest priority) and the game
/// root they mirror, read once.
struct Mods {
    dirs: Vec<String>,
    root: String,
}

fn mods() -> &'static Mods {
    static MODS: OnceLock<Mods> = OnceLock::new();
    MODS.get_or_init(|| {
        let dirs: Vec<String> = env("APH_MODS")
            .unwrap_or_default()
            .split(';')
            .filter(|m| !m.is_empty() && m.len() < 512)
            .take(16)
            .map(|m| m.replace('\\', "/"))
            .collect();
        for m in &dirs {
            eprintln!("[mods] {m}");
        }
        // The path has forward slashes; the root may be a Windows path.
        let root = vfs_root()
            .replace('\\', "/")
            .trim_end_matches('/')
            .to_owned();
        Mods { dirs, root }
    })
}

/// Where the console's folders are on the host.
#[derive(Clone, Copy, Default)]
pub struct Places<'a> {
    /// The game folder, the one that holds `PS3_GAME`.
    pub root: &'a str,
    /// `/dev_hdd0`, which holds the installed update (`game/<title>/`): base data comes from
    /// `/dev_bdvd` and update data from here, as on the console.
    pub hdd0: Option<&'a str>,
    /// `/dev_hdd1`, the cache partition. Without a folder of its own it is inside the disc's,
    /// which may be read-only: a title's first cache open then fails, and it never starts its
    /// media threads.
    pub hdd1: Option<&'a str>,
    /// `/dev_hdd0/home`: the update has its own installed files but the disc game's saves and
    /// trophies.
    pub home: Option<&'a str>,
    /// The update's `PARAM.SFO`, in place of the disc's.
    pub param_sfo: Option<&'a str>,
    /// Firmware folders, a list like `PATH`'s. Inside the game folder every firmware lookup
    /// missed (YDKJ's FMOD asks for `/dev_flash/sys/external/flashMP3.pic` and crashes).
    pub flash: &'a str,
    /// Where a bare `/USRDIR/...` goes (`PS3_USRDIR_BASE`): `ps1_netemu` keeps its settings so.
    pub usrdir: Option<&'a str>,
    /// The title's id when it runs from the hard disk.
    pub hdd_title: Option<&'a str>,
    /// Whether "Data/x" is a file in the working folder (`PS3_RELATIVE_PATHS=1`). By default it
    /// is no file: Into the Nexus asks for its archives so before they are installed, and finding
    /// them on the disc kept its installer waiting for ever.
    pub relative: bool,
}

impl<'a> Places<'a> {
    fn from_env(root: &'a str) -> Self {
        let set = |name| env(name).filter(|v| !v.is_empty());
        Self {
            root,
            hdd0: set("PS3_HDD0_ROOT"),
            hdd1: set("PS3_HDD1_ROOT"),
            home: set("PS3_HDD0_HOME_ROOT"),
            param_sfo: set("PS3_UPDATE_PARAM_SFO"),
            flash: set("PS3_DEV_FLASH").unwrap_or("D:/recomp/tools/rpcs3/dev_flash"),
            usrdir: set("PS3_USRDIR_BASE"),
            hdd_title: host::hdd_title(),
            relative: env("PS3_RELATIVE_PATHS") == Some("1"),
        }
    }
}

/// `p` as Windows would name the file, or `None` where it would open something else: a device
/// (`NUL`, `com1.txt`), a stream of another file or a drive (`a:b`).
fn windows_name(p: &str) -> Option<&str> {
    // Win32 drops these at the end of a name, which would make ".. " climb.
    let p = p.trim_end_matches(['.', ' ']);
    if p.is_empty() || p.contains(|c: char| c < ' ' || "<>:\"|?*".contains(c)) {
        return None;
    }
    let stem = p.split('.').next().unwrap_or(p).trim_end();
    let numbered = |s: &str| {
        s.get(..3)
            .is_some_and(|d| d.eq_ignore_ascii_case("COM") || d.eq_ignore_ascii_case("LPT"))
            && matches!(
                s.get(3..),
                Some("0" | "1" | "2" | "3" | "4" | "5" | "6" | "7" | "8" | "9" | "¹" | "²" | "³")
            )
    };
    let device = ["CON", "PRN", "AUX", "NUL", "CONIN$", "CONOUT$"]
        .iter()
        .any(|d| stem.eq_ignore_ascii_case(d));
    (!device && !numbered(stem)).then_some(p)
}

/// The path with one spelling: `/a/b`, and a slash at the end if it had one. `None` for a name
/// the host can't have.
pub fn canonical(guest: &str, windows: bool) -> Option<String> {
    let mut parts: Vec<&str> = Vec::new();
    for p in guest.split(['/', '\\']) {
        match p {
            "" | "." => {}
            ".." => {
                parts.pop();
            }
            p => parts.push(p),
        }
    }
    // A title may name its install folder with something in front ("e:/app_home/...").
    if parts.first().is_some_and(|p| !is_device(p))
        && let Some(i) = parts.iter().position(|&p| p == "app_home")
    {
        parts.drain(..i);
    }
    let mut out = String::with_capacity(guest.len() + 1);
    for p in parts {
        out.push('/');
        out.push_str(if windows { windows_name(p)? } else { p });
    }
    if out.is_empty() || guest.ends_with(['/', '\\']) {
        out.push('/');
    }
    Some(out)
}

/// The first part of a path that names a device, whose files are in the game folder unless
/// [`Places`] says otherwise.
fn is_device(part: &str) -> bool {
    matches!(
        part,
        "dev_bdvd"
            | "app_home"
            | "dev_hdd0"
            | "dev_hdd1"
            | "dev_flash"
            | "host_root"
            | "dev_usb000"
            | "dev_usb"
    )
}

/// What follows `folder` in `path`: "" for the folder itself.
fn under<'a>(path: &'a str, folder: &str) -> Option<&'a str> {
    let rest = path.strip_prefix(folder)?;
    if rest.is_empty() {
        Some(rest)
    } else {
        rest.strip_prefix('/')
    }
}

/// The path from its part `name` on.
fn from_part<'a>(path: &'a str, name: &str) -> Option<&'a str> {
    let mut at = 0;
    for p in path.split('/') {
        if p == name {
            return Some(&path[at..]);
        }
        at += p.len() + 1;
    }
    None
}

/// The host path of a guest one, or `None` for a name the host can't have and for one that starts
/// with neither a slash nor a device. `exists` is asked only where a game folder has more than one shape.
pub fn resolve(p: &Places, guest: &str, exists: impl Fn(&str) -> bool) -> Option<String> {
    let path = canonical(guest, cfg!(windows))?;
    let join = |folder: &str, rest: &str| slashes(format!("{folder}/{rest}"));
    if let (Some(home), Some(rest)) = (p.home, under(&path, "/dev_hdd0/home")) {
        return Some(join(home, rest));
    }
    if let (Some(sfo), "/dev_bdvd/PS3_GAME/PARAM.SFO") = (p.param_sfo, path.as_str()) {
        return Some(slashes(sfo.to_owned()));
    }
    for (folder, mount) in [(p.hdd0, "/dev_hdd0"), (p.hdd1, "/dev_hdd1")] {
        if let (Some(folder), Some(rest)) = (folder, under(&path, mount)) {
            return Some(join(folder, rest));
        }
    }
    if let Some(rest) = under(&path, "/dev_flash") {
        return Some(slashes(dev_flash_path(p.flash, rest)));
    }
    let bare = &path[1..];
    let (device, after) = bare.split_once('/').unwrap_or((bare, ""));
    if !p.relative && !guest.starts_with(['/', '\\']) && !is_device(device) {
        return None;
    }
    // A device by itself is the folder it is mounted on: a title that asks for "/dev_bdvd" to
    // see that the disc is there (YDKJ, 27 times a boot) read "no disc" at <root>/dev_bdvd.
    let (device, rel) = if is_device(device) {
        (device, after)
    } else {
        ("", bare)
    };
    if let (Some(base), "") = (p.usrdir, device)
        && rel.starts_with("USRDIR/")
    {
        return Some(join(base, rel));
    }
    let first = join(p.root, rel);
    if exists(&first) {
        return Some(first);
    }
    let other = |rest: String| Some(join(p.root, &rest)).filter(|c| exists(c));
    // A title that runs from the hard disk has its game folder at game/<title>/. A disc title's
    // is its update, and a file missing there is missing.
    if device == "dev_hdd0" {
        let game = p
            .hdd_title
            .and_then(|id| under(rel, &format!("game/{id}")))
            .and_then(|rest| other(format!("PS3_GAME/{rest}")).or_else(|| other(rest.to_owned())));
        return Some(game.unwrap_or(first));
    }
    // A game folder is the disc's layout (PS3_GAME/USRDIR) or flattened (USRDIR), and some
    // titles leave parts out: their working folder is USRDIR, and "/Data/x" means a file there.
    let short = under(rel, "PS3_GAME").map(str::to_owned);
    let usrdir = from_part(rel, "USRDIR");
    let working = (matches!(device, "" | "app_home") && usrdir.is_none()).then_some(rel);
    let found = short
        .and_then(other)
        .or_else(|| {
            let rest = usrdir?;
            ["", "PS3_GAME/", "extracted/"]
                .iter()
                .find_map(|d| other(format!("{d}{rest}")))
        })
        .or_else(|| {
            let rest = working?;
            ["USRDIR/", "PS3_GAME/USRDIR/"]
                .iter()
                .find_map(|d| other(format!("{d}{rest}")))
        });
    Some(found.unwrap_or(first))
}

/// True for the root of a mount, which a title may not remove, move or replace.
pub fn is_mount(guest: &str) -> bool {
    canonical(guest, false).is_none_or(|p| {
        let p = p.trim_matches('/');
        p.is_empty() || is_device(p) || p == "dev_hdd0/home"
    })
}

/// The host path a title's call changes: never a mod's file.
pub fn own_path(guest: &str) -> Option<String> {
    let root = vfs_root();
    resolve(&Places::from_env(&root), guest, |p| metadata(p).is_ok())
}

/// Translates a guest path to a host path. An empty result is a name the host can't have, which
/// no file is found at.
pub fn host_path(guest: &str) -> String {
    let Some(out) = own_path(guest) else {
        return String::new();
    };
    // Mods (the launchers' mods folders): APH_MODS lists the enabled mods' files/ folders; each
    // mirrors the game folder (PS3_GAME/USRDIR/...), and a file a mod has replaces the game's,
    // whole. Unset: nothing changes.
    let m = mods();
    if !m.dirs.is_empty()
        && !m.root.is_empty()
        && let Some(sub) = out
            .strip_prefix(m.root.as_str())
            .and_then(|s| s.strip_prefix('/'))
    {
        for d in &m.dirs {
            let cand = format!("{d}/{sub}");
            if std::fs::metadata(&cand).is_ok() {
                static SAID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                if SAID.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 64 {
                    eprintln!("[mods] {guest} -> {cand}");
                }
                return cand;
            }
        }
    }
    out
}

/// A firmware file on the host. `roots` is a list like `PATH`'s, for a few dumped files kept in
/// front of a whole firmware tree: the first folder that has the file, else the first folder.
pub fn dev_flash_path(roots: &str, file: &str) -> String {
    let folders = || {
        let split = if cfg!(windows) { ';' } else { ':' };
        roots.split(split).filter(|r| !r.is_empty())
    };
    let mut paths = folders().map(|r| format!("{r}/{file}"));
    paths
        .find(|p| std::fs::metadata(p).is_ok())
        .unwrap_or_else(|| format!("{}/{file}", folders().next().unwrap_or("")))
}

/// `stat` of a host path, with Windows' trailing-slash quirk: `_stat64` refuses one, so the C
/// stripped them there (not after a drive's colon).
pub fn metadata(path: &str) -> std::io::Result<std::fs::Metadata> {
    #[cfg(windows)]
    {
        let mut p = path;
        while p.len() > 1 && p.ends_with(['/', '\\']) && !p[..p.len() - 1].ends_with(':') {
            p = &p[..p.len() - 1];
        }
        std::fs::metadata(p)
    }
    #[cfg(not(windows))]
    {
        std::fs::metadata(path)
    }
}

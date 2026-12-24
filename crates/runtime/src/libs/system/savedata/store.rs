//! Saves on the host's disk: a folder each under `<hard disk>/home/00000001/savedata`, holding
//! the title's files, `PARAM.SFO` (the save's title, place and details) and `PARAM.PFD`.
//!
//! The console's `PARAM.PFD` is a signed table ([`pfd`](super::pfd)); ours only lists the files
//! the title wrote as secure, one name a line, so that they come back as secure. A save copied
//! from a console keeps the console's, byte for byte, and it says which files are secure.
//!
//! Beside `savedata`, `savedata_backup` has each file as it was before it was last replaced,
//! `savedata_deleted` what the player deleted, and `savedata_secure` what a console's table
//! can't say about files written since. Nothing of ours is in the save itself, where the title,
//! a sync and a console would meet it.

use super::super::psf::{Psf, Save};
use super::pfd;
use crate::{durable, local_time};
use perihelion_photo::name::civil;
use std::cmp::Reverse;
use std::fs::{self, File, Metadata, OpenOptions};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

pub const SFO: &str = "PARAM.SFO";
const PFD: &str = "PARAM.PFD";
/// Where A Crack in Time keeps its progress: a save without it can't be loaded.
const GAME_FILE: &str = "GAME.SAV";

/// Whether `name` names something directly inside a folder.
pub fn is_plain_name(name: &str) -> bool {
    !matches!(name, "" | "." | "..") && !name.contains(['/', '\\'])
}

/// A file's times, in Unix seconds.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Times {
    pub accessed: i64,
    pub modified: i64,
    /// Last change on Unix, creation on Windows.
    pub changed: i64,
}

fn unix(t: io::Result<SystemTime>) -> i64 {
    t.ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map_or(0, |d| d.as_secs().cast_signed())
}

impl Times {
    fn of(m: &Metadata) -> Self {
        Self {
            accessed: unix(m.accessed()),
            modified: unix(m.modified()),
            #[cfg(unix)]
            changed: std::os::unix::fs::MetadataExt::ctime(m),
            #[cfg(not(unix))]
            changed: unix(m.created()),
        }
    }
}

/// A file of the title's own in a save.
pub struct SaveFile {
    pub name: String,
    pub size: u64,
    pub times: Times,
    pub secure: bool,
}

/// What a save's PARAM.SFO says.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Info {
    pub title: Vec<u8>,
    pub subtitle: Vec<u8>,
    pub detail: Vec<u8>,
    pub attribute: u32,
    pub list_param: Vec<u8>,
}

impl Info {
    /// The seconds played, when the save's text gives them as `29:05:49`; else 0.
    pub fn played(&self) -> u64 {
        let clock = |word: &str| {
            let mut parts = word.split(':').map(|p| p.parse::<u64>().ok());
            let (h, m, s) = (parts.next()??, parts.next()??, parts.next()??);
            (parts.next().is_none() && m < 60 && s < 60)
                .then(|| h.saturating_mul(3600).saturating_add(m * 60 + s))
        };
        [&self.detail, &self.subtitle]
            .into_iter()
            .find_map(|t| {
                String::from_utf8_lossy(t)
                    .split_whitespace()
                    .find_map(clock)
            })
            .unwrap_or(0)
    }

    fn read(file: &[u8]) -> Self {
        Psf::parse(file).map_or_else(
            || Self::from_text(file),
            |psf| {
                let text = |key| psf.text(key).unwrap_or_default().to_vec();
                Self {
                    title: text("TITLE"),
                    subtitle: text("SUB_TITLE"),
                    detail: text("DETAIL"),
                    attribute: psf.int("ATTRIBUTE").unwrap_or(0),
                    list_param: text("SAVEDATA_LIST_PARAM"),
                }
            },
        )
    }

    /// The `KEY=value` lines early builds wrote. The next save makes it a real PARAM.SFO.
    fn from_text(file: &[u8]) -> Self {
        let mut info = Self::default();
        for line in String::from_utf8_lossy(file).lines() {
            let Some((key, value)) = line.split_once('=') else {
                continue;
            };
            match key {
                "TITLE" => info.title = value.into(),
                "SUB_TITLE" => info.subtitle = value.into(),
                "DETAIL" => info.detail = value.into(),
                "ATTRIBUTE" => info.attribute = value.trim().parse().unwrap_or(0),
                "LIST_PARAM" => info.list_param = value.into(),
                _ => {}
            }
        }
        info
    }
}

/// The saves folder.
pub struct Store {
    root: PathBuf,
}

impl Store {
    pub const fn new(root: PathBuf) -> Self {
        Self { root }
    }

    /// The player's: on the hard disk the rest of the runtime uses (`PS3_HDD0_HOME_ROOT`, else
    /// `PS3_HDD0_ROOT`), else under `PS3_GAMEDATA_ROOT` or `./gamedata`.
    #[cfg(not(test))]
    pub fn player() -> &'static Self {
        static STORE: std::sync::OnceLock<Store> = std::sync::OnceLock::new();
        STORE.get_or_init(|| {
            let var = |k| std::env::var_os(k).filter(|v| !v.is_empty());
            let home = var("PS3_HDD0_HOME_ROOT").map_or_else(
                || {
                    var("PS3_HDD0_ROOT")
                        .map_or_else(
                            || {
                                var("PS3_GAMEDATA_ROOT")
                                    .map_or_else(|| "./gamedata".into(), PathBuf::from)
                                    .join("dev_hdd0")
                            },
                            PathBuf::from,
                        )
                        .join("home")
                },
                PathBuf::from,
            );
            Self::new(home.join("00000001/savedata"))
        })
    }

    /// A test's own, [`tests::ROOT`](super::tests).
    #[cfg(test)]
    pub fn player() -> &'static Self {
        super::tests::store()
    }

    pub fn save(&self, directory: &str) -> SaveDir {
        SaveDir {
            path: self.root.join(directory),
            backup: self.beside("savedata_backup").join(directory),
            since: self.beside("savedata_secure").join(directory),
            part: self.beside(""),
            directory: directory.to_owned(),
        }
    }

    fn beside(&self, name: &str) -> PathBuf {
        self.root.with_file_name(name)
    }

    /// The saves whose folder starts with `prefix`, in name order.
    pub fn list(&self, prefix: &str) -> Vec<String> {
        // A title may look at the folder itself.
        let _ = fs::create_dir_all(&self.root);
        let mut names = names_in(&self.root, Metadata::is_dir);
        names.retain(|(n, _)| n.starts_with(prefix));
        names.into_iter().map(|(n, _)| n).collect()
    }

    /// `names` with the newest save first.
    ///
    /// Saves copied in together (an import, a sync) carry the time of the copy, so the first
    /// place goes to the most played of those written within a minute of the newest.
    pub fn newest_first(&self, names: Vec<String>) -> Vec<String> {
        let mut saves: Vec<_> = names
            .into_iter()
            .map(|n| (self.save(&n).written(), n))
            .collect();
        saves.sort_by_key(|(at, _)| Reverse(*at));
        let newest = saves.first().map_or(0, |(at, _)| *at);
        let together = saves.partition_point(|(at, _)| *at >= newest.saturating_sub(60));
        if together > 1 {
            saves[..together].sort_by_cached_key(|(_, n)| Reverse(self.save(n).info().played()));
        }
        saves.into_iter().map(|(_, n)| n).collect()
    }

    /// `names` by their subtitles.
    pub fn by_subtitle(&self, mut names: Vec<String>) -> Vec<String> {
        names.sort_by_cached_key(|n| self.save(n).info().subtitle);
        names
    }

    /// Moves a save, and its backup, to `savedata_deleted`: one wrong press must never be the
    /// end of a save.
    pub fn delete(&self, directory: &str) -> bool {
        if !is_plain_name(directory) || directory.starts_with('.') {
            return false;
        }
        let now = unix(Ok(SystemTime::now()));
        let (y, mo, d, h, mi, s) = civil(now, local_time::utc_offset(now));
        let deleted = self.beside("savedata_deleted");
        let stamped = format!("{directory}_{y:04}{mo:02}{d:02}_{h:02}{mi:02}{s:02}");
        let save = self.save(directory);
        let moved = fs::create_dir_all(&deleted)
            .and_then(|()| fs::rename(&save.path, deleted.join(&stamped)));
        if let Err(e) = moved {
            println!("[cellSaveData] could not delete '{directory}': {e}");
            return false;
        }
        // There may be none.
        let _ = fs::rename(&save.backup, deleted.join(format!("{stamped}_backup")));
        let _ = fs::rename(&save.since, deleted.join(format!("{stamped}_secure")));
        println!("[cellSaveData] save '{directory}' moved to savedata_deleted");
        true
    }
}

/// What is in `folder` and passes `keep`, in name order, without hidden files.
fn names_in(folder: &Path, keep: impl Fn(&Metadata) -> bool) -> Vec<(String, Metadata)> {
    let mut found: Vec<_> = fs::read_dir(folder)
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|e| {
            let name = e.file_name().into_string().ok()?;
            let m = fs::metadata(e.path()).ok()?;
            (!name.starts_with('.') && keep(&m)).then_some((name, m))
        })
        .collect();
    found.sort_by(|a, b| a.0.cmp(&b.0));
    found
}

/// What a save's PARAM.PFD is.
enum Table {
    /// Our list, or none yet.
    Ours(Vec<String>),
    Console(Vec<u8>),
    /// Something else, or not readable now: not ours to write over.
    Other,
}

/// One save's folder, there or not.
pub struct SaveDir {
    path: PathBuf,
    backup: PathBuf,
    /// What has changed since a console's table: `+NAME`, now secure, or `-NAME`, no longer.
    since: PathBuf,
    /// Where a file is put together before it takes its place.
    part: PathBuf,
    directory: String,
}

impl SaveDir {
    pub fn is_dir(&self) -> bool {
        self.path.is_dir()
    }

    /// Whether there is a save and not only a folder: the console writes a PARAM.SFO into each.
    /// A title told that an empty folder is a save calls it corrupt.
    pub fn exists(&self) -> bool {
        self.path.join(SFO).exists()
    }

    /// Whether the title could load it.
    pub fn is_loadable(&self) -> bool {
        fs::metadata(self.path.join(GAME_FILE)).is_ok_and(|m| m.is_file() && m.len() > 0)
    }

    pub fn times(&self) -> Times {
        fs::metadata(&self.path).map_or_else(|_| Times::default(), |m| Times::of(&m))
    }

    /// When it was last written, by its files: on Windows, replacing a file leaves the folder's
    /// time alone.
    pub fn written(&self) -> i64 {
        [SFO, GAME_FILE]
            .iter()
            .filter_map(|f| fs::metadata(self.path.join(f)).ok())
            .map(|m| unix(m.modified()))
            .max()
            .unwrap_or(0)
    }

    pub fn info(&self) -> Info {
        fs::read(self.path.join(SFO)).map_or_else(|_| Info::default(), |f| Info::read(&f))
    }

    pub fn write_info(&self, info: &Info) -> io::Result<()> {
        let psf = Save {
            directory: self.directory.as_bytes(),
            title: &info.title,
            subtitle: &info.subtitle,
            detail: &info.detail,
            attribute: info.attribute,
            list_param: &info.list_param,
        }
        .to_psf();
        fs::create_dir_all(&self.path).and_then(|()| self.replace(SFO, &psf))
    }

    fn table(&self) -> Table {
        match fs::read(self.path.join(PFD)) {
            Err(e) if e.kind() == io::ErrorKind::NotFound => Table::Ours(Vec::new()),
            Err(_) => Table::Other,
            Ok(file) if pfd::is_console(&file) => Table::Console(file),
            Ok(file) => pfd::lines(&file).map_or(Table::Other, Table::Ours),
        }
    }

    /// The names of the files written as secure.
    fn secure(&self) -> Vec<String> {
        let mut names = match self.table() {
            Table::Ours(names) => return names,
            Table::Console(file) => pfd::names(&file),
            Table::Other => Vec::new(),
        };
        for line in fs::read_to_string(&self.since).unwrap_or_default().lines() {
            if let Some(name) = line.strip_prefix('+') {
                names.push(name.to_owned());
            } else if let Some(name) = line.strip_prefix('-') {
                names.retain(|n| n != name);
            }
        }
        names
    }

    /// The title's files, without the console's own two.
    pub fn files(&self) -> Vec<SaveFile> {
        let secure = self.secure();
        names_in(&self.path, |m| !m.is_dir())
            .into_iter()
            .filter(|(n, _)| n != SFO && n != PFD)
            .map(|(name, m)| SaveFile {
                size: m.len(),
                times: Times::of(&m),
                secure: secure.contains(&name),
                name,
            })
            .collect()
    }

    pub fn icon(&self) -> Option<Vec<u8>> {
        fs::read(self.path.join("ICON0.PNG")).ok()
    }

    /// Up to `size` bytes of a file from `offset`; fewer at its end.
    pub fn read(&self, name: &str, offset: u32, size: u32) -> io::Result<Vec<u8>> {
        let mut f = File::open(self.path.join(name))?;
        f.seek(SeekFrom::Start(offset.into()))?;
        let mut data = Vec::new();
        f.take(size.into()).read_to_end(&mut data)?;
        Ok(data)
    }

    /// Writes `data` at `offset`. `truncate`: the file ends there.
    ///
    /// The version a write from the start replaces is kept in `savedata_backup`: a title that
    /// saves at every step rewrites the player's only copy many times an hour.
    pub fn write(
        &self,
        name: &str,
        offset: u32,
        data: &[u8],
        truncate: bool,
        secure: bool,
    ) -> io::Result<()> {
        fs::create_dir_all(&self.path)?;
        let path = self.path.join(name);
        if offset == 0 && path.is_file() {
            // A save goes ahead without its backup.
            let _ = fs::create_dir_all(&self.backup)
                .and_then(|()| fs::copy(&path, self.backup.join(name)));
        }
        if truncate {
            self.replace(name, data)?;
        } else {
            let mut f = OpenOptions::new()
                .write(true)
                .create(true)
                .truncate(false)
                .open(&path)?;
            f.seek(SeekFrom::Start(offset.into()))?;
            f.write_all(data)?;
        }
        self.note_secure(name, secure);
        self.mend_pfd();
        Ok(())
    }

    /// Makes `data` the whole of a file in one step, so that a crash or a full disk leaves the
    /// old one. The new file is written outside the save, where a title never sees it.
    fn replace(&self, name: &str, data: &[u8]) -> io::Result<()> {
        let path = self.path.join(name);
        let part = &self.part.join(format!(".{}.{name}.part", self.directory));
        let Err(e) = durable::replace(&path, part, data) else {
            return Ok(());
        };
        // Windows won't replace a file another program has open (access denied, or
        // ERROR_SHARING_VIOLATION), but may let us write to it. After any other failure, such as
        // a disk that is full or dying, writing over the old file could lose that too.
        if e.kind() == io::ErrorKind::PermissionDenied
            || cfg!(windows) && e.raw_os_error() == Some(32)
        {
            return durable::write(&path, data);
        }
        Err(e)
    }

    /// Lists a file as secure, or no longer. The file itself is written by now, so a list that
    /// can't be is no failed save.
    fn note_secure(&self, name: &str, secure: bool) {
        let listed = self.secure().iter().any(|n| n == name);
        if listed == secure {
            return;
        }
        let done = if let Table::Ours(mut names) = self.table() {
            if secure {
                names.push(name.to_owned());
            } else {
                names.retain(|n| n != name);
            }
            let list: String = names.iter().flat_map(|n| [n.as_str(), "\n"]).collect();
            self.replace(PFD, list.as_bytes())
        } else {
            self.note_since(name, secure)
        };
        if let Err(e) = done {
            println!(
                "[cellSaveData] '{}': {name}'s kind not kept: {e}",
                self.directory
            );
        }
    }

    fn note_since(&self, name: &str, secure: bool) -> io::Result<()> {
        let mut list: String = fs::read_to_string(&self.since)
            .unwrap_or_default()
            .lines()
            .filter(|l| l.get(1..) != Some(name))
            .flat_map(|l| [l, "\n"])
            .collect();
        list += if secure { "+" } else { "-" };
        list += name;
        list += "\n";
        if let Some(folder) = self.since.parent() {
            fs::create_dir_all(folder)?;
        }
        let part = self.part.join(format!(".{}.secure.part", self.directory));
        durable::replace(&self.since, &part, list.as_bytes())
    }

    /// Takes the lines older builds added off the end of a console's PARAM.PFD, when they are
    /// just that: names of this save's files. The file as it was goes to `savedata_backup`.
    fn mend_pfd(&self) {
        let path = self.path.join(PFD);
        if !fs::metadata(&path).is_ok_and(|m| m.len() > pfd::SIZE as u64) {
            return;
        }
        let Table::Console(file) = self.table() else {
            return;
        };
        let Some((whole, added)) = pfd::added(&file) else {
            return;
        };
        let signed = pfd::names(whole);
        if !added
            .iter()
            .all(|n| signed.contains(n) || self.path.join(n).is_file())
        {
            return;
        }
        let done = fs::create_dir_all(&self.backup)
            .and_then(|()| fs::copy(&path, self.backup.join(PFD)))
            .and_then(|_| {
                // What the title said of a file since is newer than an older build's line.
                let since = fs::read_to_string(&self.since).unwrap_or_default();
                let said = |n: &str| since.lines().any(|l| l.get(1..) == Some(n));
                let mut new = added.iter().filter(|n| !signed.contains(n) && !said(n));
                new.try_for_each(|n| self.note_since(n, true))
            })
            .and_then(|()| self.replace(PFD, whole));
        println!(
            "[cellSaveData] '{}': {} bytes of ours taken off its {PFD}: {done:?}",
            self.directory,
            file.len() - whole.len()
        );
    }

    pub fn remove(&self, name: &str) -> io::Result<()> {
        match fs::remove_file(self.path.join(name)) {
            // Already gone is as good.
            Err(e) if e.kind() != io::ErrorKind::NotFound => return Err(e),
            _ => {}
        }
        self.note_secure(name, false);
        Ok(())
    }
}

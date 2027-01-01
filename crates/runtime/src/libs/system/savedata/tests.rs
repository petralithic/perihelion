//! A scripted title saves, loads, overwrites and fails, and everything it was handed and
//! everything on disk afterwards is compared with what the C did.
//!
//! [`BEFORE`] has the SHA-1 of each step's dump from `cellSaveData.c` at `b6e6f834`, driven by
//! the same script: the bytes of a player's saves must not change. The dumps list folders and
//! files by name, where the C took the host's order, and leave out times.

use super::*;
use crate::host_ui::script::SaveScreen;
use std::cell::{Cell, RefCell};
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::rc::Rc;

thread_local! {
    static STORE: Cell<Option<&'static Store>> = const { Cell::new(None) };
}

/// This test's saves, never the player's.
pub fn store() -> &'static Store {
    STORE.get().expect("the test has set its folder")
}

/// A folder of its own, removed at the end, with this thread's saves under it.
struct Disk(PathBuf);

impl Disk {
    fn new(name: &str) -> Self {
        let root = std::env::temp_dir().join(format!("ph-save-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let saves = root.join("hdd0/home/00000001/savedata");
        fs::create_dir_all(&saves).unwrap();
        STORE.set(Some(Box::leak(Box::new(Store::new(saves)))));
        Self(root)
    }

    fn save(&self, path: &str) -> PathBuf {
        self.0.join("hdd0/home/00000001/savedata").join(path)
    }
}

impl Drop for Disk {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

const BEFORE: [(&str, &str); 27] = [
    ("01_new_save", "f02cb044540ddcbf90e5329663be489a98ee749f"),
    ("02_overwrite", "6462a5bb0b97c9095048fd53e528d223d7afbedc"),
    ("03_load", "0dac1db59a08997e5bfd6266d10b2f684c17796c"),
    (
        "04_read_missing",
        "3eeabeba0941acff12c45669e72e2bb3683aaec2",
    ),
    ("05_load_none", "50035864d6b0e9676ffdabbfbb1153d900b6124b"),
    ("06_stat_error", "feb46c7ee39e31e63f2143cd11ac8cbb60513207"),
    ("07_stat_last", "167cea6ef140ebad8af94b9578bb0c12d58b0dc6"),
    ("08_file_nodata", "eac7e0ad168f535ede3b75ccc1d110fff6d8416d"),
    ("09_file_error", "f17ac9cf83cdc4406e903944b90d055a9e282bf5"),
    ("10_fixed_error", "69cc7fe11372aa2f74d74c0089f255138fdbfa99"),
    ("11_fixed_last", "4df23321320e3de852e33fdcc26ae9bcaf585db4"),
    ("12_bad_name", "39305ad85a0270abc6bb60bdbd45b4d88c3efd0c"),
    ("13_dotdot", "041654c54668746f965858c1d35b14eb6f19daeb"),
    ("14_no_name", "38d23644a7bffa594eda7969f29e51a9350e707e"),
    ("15_bad_file", "6b2d846a2288cbb41b3fffe3ecd96deed80e9720"),
    ("16_bad_type", "8b51d23d924c24ee00c2bf2c7351fde5787c1bc3"),
    ("17_long_file", "7b3dfaaf41d51a2cdd20d14d8bc1f1be8ba99816"),
    ("18_list_new", "8adf526ab876a0ca80e2a3edb8e37f29d9a2af29"),
    (
        "19_list_load_newest",
        "5a2b89bd8adff10a3c1860bbe6ba68602470f728",
    ),
    (
        "20_list_load_focus",
        "906b8ef863e5975ad5b0817a39bc1aead043b012",
    ),
    (
        "21_list_save_focus",
        "a455518e83c4123d36a0dfa48f494ad0b9052bbb",
    ),
    ("22_list_error", "4f3adcaa5e6ea0215a53942ed55d9973c428df0c"),
    (
        "23_old_text_sfo",
        "d4676870c6cd41fcc3922d85812e6abcba11e012",
    ),
    ("24_short_lists", "925c8ee86a3896eddfc7537afac6f0593d1978b9"),
    (
        "25_list_too_long",
        "5c47340fb546c34ba2b24233d80514e98484ef2f",
    ),
    (
        "26_dirs_too_many",
        "fe25b66ce68e4b9dbae2394a37bd885aef3a0a58",
    ),
    (
        "27_list_load_nothing",
        "8d133491ead788459ab9d02b825a4a586f4c0a12",
    ),
];

const FIXED: u32 = 0x800;
const LIST: u32 = 0x700;
const STAT: u32 = 0x900;
const FILE: u32 = 0xA00;
const STRINGS: u32 = 0x2_0000;
const PARAMS: u32 = 0x3_0000;
const OUT: u32 = 0x4_0000;
const IN: u32 = 0x5_0000;
const SET_LIST: u32 = 0x200;
const SET_BUF: u32 = 0x300;

/// One file operation: what, file type, name, offset, size, buffer size, first byte.
type Op = (u32, u32, Option<&'static str>, u32, u32, u32, u8);

/// What the title answers its callbacks.
#[derive(Clone, Copy, Default)]
struct Script {
    pick: Option<&'static str>,
    new: Option<&'static str>,
    focus: Option<&'static str>,
    focus_at: u32,
    offer_all: bool,
    chosen: i32,
    stat: i32,
    title: Option<&'static str>,
    ops: &'static [Op],
    end: i32,
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().fold(String::new(), |mut s, b| {
        let _ = write!(s, "{b:02x}");
        s
    })
}

fn dump(ea: u32, n: u32) -> String {
    hex(&guest::read(ea, n))
}

fn string(at: u32, s: &str) -> u32 {
    guest::write(at, s.as_bytes());
    guest::w8(at + s.len() as u32, 0);
    at
}

/// The title's side of the callbacks.
fn title(s: &Script, step: &Cell<usize>, log: &RefCell<String>, opd: u32, a: [u64; 8]) {
    let [cb, get, set] = [a[0], a[1], a[2]].map(|v| v as u32);
    let mut out = log.borrow_mut();
    let flag = |at| u8::from(guest::r64(at) != 0);
    match opd {
        FIXED | LIST => {
            let (n, list) = (guest::r32(get + 4), guest::r32(get + 8));
            let kind = if opd == FIXED { "fixed" } else { "list" };
            let _ = write!(
                out,
                "{kind} cb {} num {} listed {n}",
                dump(cb, 20),
                guest::r32(get)
            );
            for i in 0..n {
                let _ = write!(out, " {}", dump(list + i * 48, 48));
            }
            guest::wi32(cb, s.chosen);
            guest::w32(cb + 16, 0xBEEF);
            if opd == FIXED {
                if let Some(name) = s.pick {
                    guest::w32(set, string(STRINGS, name));
                }
                guest::w32(set + 8, 1);
            } else {
                guest::w32(set, s.focus_at);
                if let Some(name) = s.focus {
                    guest::w32(set + 4, string(STRINGS + 64, name));
                }
                if s.offer_all {
                    guest::w32(set + 8, n);
                    guest::w32(set + 12, list);
                }
                if let Some(name) = s.new {
                    guest::w32(STRINGS + 260, string(STRINGS + 128, name));
                    guest::w32(set + 16, STRINGS + 256);
                }
            }
        }
        STAT => {
            let (n, list) = (guest::r32(get + 1632), guest::r32(get + 1636));
            let times = [8, 16, 24].map(|o| flag(get + o));
            let _ = write!(
                out,
                "stat cb {} get {} times {}{}{} {}",
                dump(cb, 20),
                dump(get, 8),
                times[0],
                times[1],
                times[2],
                dump(get + 32, 1636 - 32)
            );
            for at in (0..n).map(|i| list + i * 56) {
                let _ = write!(out, " file {} {}", dump(at, 16), dump(at + 40, 16));
            }
            guest::wi32(cb, s.stat);
            guest::w32(cb + 16, 0xCAFE);
            if let Some(name) = s.title {
                guest::zero(PARAMS, 1552);
                string(PARAMS, name);
                string(PARAMS + 128, "Agorian Arena");
                guest::write(PARAMS + 256, &[b'd'; 1024]);
                guest::w32(PARAMS + 1280, 1);
                guest::write(PARAMS + 1288, b"12345678");
                guest::w32(set, PARAMS);
            }
        }
        _ => {
            let _ = write!(out, "file cb {} get {}", dump(cb, 20), dump(get, 0x44));
            let i = step.get();
            if i > 0 && s.ops[i - 1].0 == 0 {
                let _ = write!(out, " read {}", dump(IN, 64));
            }
            let Some(&(op, kind, name, offset, size, room, first)) = s.ops.get(i) else {
                guest::wi32(cb, s.end);
                out.push('\n');
                return;
            };
            step.set(i + 1);
            guest::w32(cb + 16, 0xCAFE + i as u32 + 1);
            if op == 0 {
                guest::write(IN, &[0xEE; 64]);
            } else {
                for k in 0..room {
                    guest::w8(OUT + k, first.wrapping_add(k as u8));
                }
            }
            if let Some(name) = name {
                guest::w32(set + 28, string(STRINGS + 512, name));
            }
            for (o, v) in [(0, op), (8, kind), (32, offset), (36, size), (40, room)] {
                guest::w32(set + o, v);
            }
            if op != 2 {
                guest::w32(set + 44, if op == 0 { IN } else { OUT });
            }
        }
    }
    out.push('\n');
}

/// Every folder and file under `root`, in name order.
fn tree(root: &Path, inside: &str, out: &mut String) {
    let mut names: Vec<String> = fs::read_dir(root.join(inside))
        .unwrap()
        .map(|e| e.unwrap().file_name().into_string().unwrap())
        .collect();
    names.sort();
    for name in names {
        let path = if inside.is_empty() {
            name
        } else {
            format!("{inside}/{name}")
        };
        if root.join(&path).is_dir() {
            let _ = writeln!(out, "dir {path}");
            tree(root, &path, out);
        } else {
            let _ = writeln!(out, "{path} {}", hex(&fs::read(root.join(&path)).unwrap()));
        }
    }
}

/// Starts a title that answers as `s` says; its log.
fn start(s: Script) -> Rc<RefCell<String>> {
    let log = Rc::new(RefCell::new(String::new()));
    let (step, to) = (Cell::new(0), Rc::clone(&log));
    guest::set_guest(move |opd, a| title(&s, &step, &to, opd, a));
    log
}

fn auto(saving: bool) -> i32 {
    rc(automatic(
        saving,
        [0, 0, SET_LIST, SET_BUF, FIXED, STAT, FILE, 0, 7],
    ))
}

#[test]
fn a_quiet_save_or_load_lasts_as_long_as_a_console_takes() {
    let ms = Duration::from_millis;
    for r in [Ok(()), Err(ERROR_NODATA)] {
        assert_eq!(left_of(ms(1000), ms(3), r), ms(997));
        assert_eq!(left_of(ms(1000), ms(1200), r), ms(0));
    }
    for r in [Err(ERROR_PARAM), Err(CLOSED)] {
        assert_eq!(left_of(ms(1000), ms(3), r), ms(0));
    }
}

fn list(saving: bool) -> i32 {
    let call = if saving {
        cellSaveDataListSave2
    } else {
        cellSaveDataListLoad2
    };
    call(0, SET_LIST, SET_BUF, LIST, STAT, FILE, 0, 7)
}

fn memory() {
    guest::reset();
    guest::grow(ARENA_END as usize);
    guest::w32(SET_LIST + 8, string(0x100, "BCUS98124"));
    for (at, v) in [(0, 16), (4, 8), (32, 48 * 16), (36, 0x6_0000)] {
        guest::w32(SET_BUF + at, v);
    }
}

#[test]
fn saves_and_loads_are_byte_for_byte_as_before() {
    const NEW: &[Op] = &[
        (1, 0, Some("GAME.SAV"), 0, 100, 100, 1),
        (3, 0, Some("GAME.SAV"), 50, 100, 100, 9),
        (1, 2, None, 0, 40, 40, 3),
        (1, 1, Some("NOTES"), 0, 90, 30, 5),
        (2, 1, Some("NOTES"), 0, 0, 0, 0),
    ];
    const SAVE: &[Op] = &[(1, 0, Some("GAME.SAV"), 0, 60, 60, 77)];
    const LOAD: &[Op] = &[
        (0, 0, Some("GAME.SAV"), 10, 100, 20, 0),
        (0, 0, Some("GAME.SAV"), 55, 64, 64, 0),
        (0, 2, None, 0, 64, 64, 0),
        (0, 1, Some("GONE"), 0, 8, 8, 0),
    ];
    let disk = Disk::new("before");
    memory();
    let mut wrong = Vec::new();
    let mut before = BEFORE.iter();
    let mut run = |s: Script, call: &dyn Fn() -> i32| {
        let (name, sha) = before.next().unwrap();
        let log = start(s);
        let r = call();
        let mut out = log.take();
        let _ = writeln!(out, "= {name} -> {r:08x}");
        tree(&disk.0, "", &mut out);
        if let Ok(dir) = std::env::var("PH_SAVE_DUMP") {
            fs::write(format!("{dir}/{name}.txt"), &out).unwrap();
        }
        // The C gave the stat callback the caller's own pointer after a list callback, not the
        // one that callback left; `the_next_callback_gets_the_pointer_the_list_left` has it.
        if name.contains("_list_") {
            let left = format!("stat cb {}", "00".repeat(16));
            out = out.replace(&format!("{left}0000beef"), &format!("{left}00000007"));
        }
        if sha1_smol::Sha1::from(&out).digest().to_string() != *sha {
            wrong.push(*name);
        }
    };
    let (save, load) = (|| auto(true), || auto(false));
    let (list_save, list_load) = (|| list(true), || list(false));

    let a = Script {
        pick: Some("BCUS98124-A"),
        end: 1,
        ..Script::default()
    };
    let titled = |title, ops| Script {
        title: Some(title),
        ops,
        ..a
    };
    run(titled("Ratchet", NEW), &save);
    run(titled("Ratchet 2", SAVE), &save);
    run(
        Script {
            ops: &LOAD[..3],
            ..a
        },
        &load,
    );
    run(Script { ops: LOAD, ..a }, &load);
    let z = Script {
        pick: Some("BCUS98124-Z"),
        ..a
    };
    for stat in [-4, -1, 1] {
        run(Script { stat, ..z }, &load);
    }
    for end in [-4, -2] {
        run(Script { end, ..z }, &load);
    }
    for chosen in [-4, 1] {
        run(Script { chosen, ..z }, &save);
    }
    for pick in [Some("a/b"), Some(".."), None] {
        run(Script { pick, ..z }, &save);
    }
    const BAD: [&[Op]; 3] = [
        &[(1, 1, Some("../X"), 0, 4, 4, 0)],
        &[(1, 9, Some("X"), 0, 4, 4, 0)],
        &[(1, 1, Some("THIRTEENCHARS"), 0, 4, 4, 0)],
    ];
    for op in BAD {
        run(Script { ops: op, ..a }, &save);
    }
    let offered = Script {
        new: Some("BCUS98124-B"),
        offer_all: true,
        focus_at: 5,
        ..titled("New slot", SAVE)
    };
    run(offered, &list_save);
    // Lists go by write time in whole seconds: fixed, so that a second that ends while the test
    // runs can't change their order.
    let written_at_once = |saves: &[&str]| {
        for save in saves {
            for name in ["PARAM.SFO", "GAME.SAV"] {
                let file = disk.save(save).join(name);
                if let Ok(f) = fs::File::options().write(true).open(file) {
                    f.set_modified(std::time::UNIX_EPOCH + Duration::from_secs(1000))
                        .unwrap();
                }
            }
        }
    };
    written_at_once(&["BCUS98124-A"]);
    let newest = Script {
        offer_all: true,
        focus_at: 3,
        ops: &LOAD[..1],
        ..a
    };
    run(newest, &list_load);
    let named = Script {
        focus: Some("BCUS98124-A"),
        focus_at: 0,
        ..newest
    };
    run(named, &list_load);
    let same = Script {
        title: Some("Same slot"),
        new: Some("BCUS98124-C"),
        ops: SAVE,
        ..named
    };
    run(same, &list_save);
    let refused = Script {
        focus: None,
        chosen: -1,
        ..same
    };
    run(refused, &list_save);

    fs::create_dir(disk.save("BCUS98124-T")).unwrap();
    let text = "TITLE=Old\r\nSUB_TITLE=Text\nDETAIL=file\nATTRIBUTE=3\nLIST_PARAM=ab\n";
    fs::write(disk.save("BCUS98124-T/PARAM.SFO"), text).unwrap();
    written_at_once(&["BCUS98124-A", "BCUS98124-B", "BCUS98124-T"]);
    run(
        Script {
            pick: Some("BCUS98124-T"),
            ..a
        },
        &load,
    );
    let sizes = |saves, files| {
        guest::w32(SET_BUF, saves);
        guest::w32(SET_BUF + 4, files);
    };
    sizes(1, 1);
    run(a, &load);
    sizes(1, 2049);
    run(a, &load);
    sizes(2049, 8);
    run(a, &load);
    sizes(16, 8);
    string(0x100, "NPUA");
    guest::zero(0x104, 8);
    run(newest, &list_load);
    assert!(wrong.is_empty(), "different from the C: {wrong:?}");
}

/// The C emptied the file and then filled it: a disk that ran full, or a crash, left neither
/// the old save nor the new.
#[test]
fn a_save_that_fails_leaves_the_old_one() {
    let disk = Disk::new("whole");
    let save = store().save("A");
    save.write("GAME.SAV", 0, b"first", true, true).unwrap();
    save.write("GAME.SAV", 0, b"second", true, true).unwrap();
    assert_eq!(fs::read(disk.save("A/GAME.SAV")).unwrap(), b"second");
    let home = disk.0.join("hdd0/home/00000001");
    assert_eq!(
        fs::read(home.join("savedata_backup/A/GAME.SAV")).unwrap(),
        b"first"
    );
    let mut out = String::new();
    tree(&home, "", &mut out);
    assert!(!out.contains(".part"), "{out}");

    // Whatever a cut-short write leaves is outside the save, and hidden.
    fs::write(home.join(".A.GAME.SAV.part"), b"sec").unwrap();
    assert_eq!(store().list(""), ["A"]);
    let names: Vec<String> = save.files().into_iter().map(|f| f.name).collect();
    assert_eq!(names, ["GAME.SAV"]);
    assert_eq!(save.read("GAME.SAV", 0, 99).unwrap(), b"second");
}

fn kinds(save: &SaveDir) -> Vec<(String, bool)> {
    save.files()
        .into_iter()
        .map(|f| (f.name, f.secure))
        .collect()
}

fn file(name: &str, secure: bool) -> (String, bool) {
    (name.to_owned(), secure)
}

fn inside(folder: &Path) -> Vec<String> {
    let mut names: Vec<_> = fs::read_dir(folder)
        .unwrap()
        .map(|e| e.unwrap().file_name().into_string().unwrap())
        .collect();
    names.sort();
    names
}

/// A save copied from a console brings its signed table, which we can't make again.
#[test]
fn a_consoles_own_table_stays_as_it_was() {
    let disk = Disk::new("console");
    let table = pfd::made_up(&["PARAM.SFO", "GAME.SAV"]);
    fs::create_dir(disk.save("A")).unwrap();
    fs::write(disk.save("A/PARAM.PFD"), &table).unwrap();
    fs::write(disk.save("A/GAME.SAV"), b"console").unwrap();
    fs::write(disk.save("A/ICON0.PNG"), b"icon").unwrap();
    let save = store().save("A");
    let from_the_console = [file("GAME.SAV", true), file("ICON0.PNG", false)];
    assert_eq!(kinds(&save), from_the_console);
    for _ in 0..3 {
        save.write("GAME.SAV", 0, b"ours", true, true).unwrap();
        save.write("ICON0.PNG", 0, b"icon", true, false).unwrap();
        assert_eq!(fs::read(disk.save("A/PARAM.PFD")).unwrap(), table);
    }
    // What the table can't say, and nothing of ours in the save: a title lists it, a sync
    // copies and compares it, and a console may get it back.
    save.write("X", 0, b"x", true, true).unwrap();
    save.write("GAME.SAV", 0, b"ours", true, false).unwrap();
    let changed = [
        file("GAME.SAV", false),
        file("ICON0.PNG", false),
        file("X", true),
    ];
    assert_eq!(kinds(&save), changed);
    assert_eq!(
        inside(&disk.save("A")),
        ["GAME.SAV", "ICON0.PNG", "PARAM.PFD", "X"]
    );
    assert_eq!(fs::read(disk.save("A/PARAM.PFD")).unwrap(), table);
    save.remove("X").unwrap();
    save.write("X", 0, b"x", true, false).unwrap();
    save.write("GAME.SAV", 0, b"ours", true, true).unwrap();
    assert!(!save.files().iter().any(|f| f.name == "X" && f.secure));

    // A sync or a restore brings the save's folder and nothing else.
    fs::rename(disk.save("A"), disk.save("B")).unwrap();
    fs::remove_file(disk.save("B/X")).unwrap();
    assert_eq!(kinds(&store().save("B")), from_the_console);
}

/// Our own saves list their secure files where they always have, so that goes along too.
#[test]
fn our_own_list_travels_with_the_save() {
    let disk = Disk::new("travels");
    let save = store().save("A");
    save.write("GAME.SAV", 0, b"x", true, true).unwrap();
    save.write("NOTES", 0, b"x", true, true).unwrap();
    save.write("NOTES", 0, b"x", true, false).unwrap();
    assert_eq!(fs::read(disk.save("A/PARAM.PFD")).unwrap(), b"GAME.SAV\n");
    fs::rename(disk.save("A"), disk.save("B")).unwrap();
    let there = [file("GAME.SAV", true), file("NOTES", false)];
    assert_eq!(kinds(&store().save("B")), there);
    assert_eq!(
        inside(&disk.0.join("hdd0/home/00000001")),
        ["savedata", "savedata_backup"]
    );
}

#[test]
fn a_time_played_that_is_none_counts_as_none() {
    let info = |detail: &str| Info {
        detail: detail.into(),
        ..Info::default()
    };
    assert_eq!(info("Level 3 29:05:49").played(), 104_749);
    for bad in ["0:400000000000000000:0", "1:60:00", "1:00:60"] {
        assert_eq!(info(bad).played(), 0, "{bad}");
    }
}

/// The title wrote the file as an open one: an older build's line doesn't make it secure again.
#[test]
fn putting_a_table_right_keeps_what_the_title_said_since() {
    let disk = Disk::new("grown-open");
    let table = pfd::made_up(&["PARAM.SFO", "GAME.SAV"]);
    fs::create_dir(disk.save("A")).unwrap();
    let grown = [&table[..], b"OTHER\n"].concat();
    fs::write(disk.save("A/PARAM.PFD"), &grown).unwrap();
    let save = store().save("A");
    save.write("OTHER", 0, b"x", true, false).unwrap();
    assert_eq!(fs::read(disk.save("A/PARAM.PFD")).unwrap(), table);
    assert_eq!(kinds(&save), [file("OTHER", false)]);
}

/// Builds up to #439's added a line of theirs to a console's table at every save.
#[test]
fn a_table_that_grew_loads_and_is_put_right() {
    let disk = Disk::new("grown");
    let table = pfd::made_up(&["PARAM.SFO", "GAME.SAV"]);
    let grown = [&table[..], &b"GAME.SAV\n".repeat(4), b"OTHER\n"].concat();
    fs::create_dir(disk.save("A")).unwrap();
    fs::write(disk.save("A/PARAM.PFD"), &grown).unwrap();
    for name in ["GAME.SAV", "OTHER", "PLAIN"] {
        fs::write(disk.save("A").join(name), b"x").unwrap();
    }
    let save = store().save("A");
    let there = [
        file("GAME.SAV", true),
        file("OTHER", true),
        file("PLAIN", false),
    ];
    assert_eq!(kinds(&save), there);
    assert_eq!(fs::read(disk.save("A/PARAM.PFD")).unwrap(), grown);
    save.write("GAME.SAV", 0, b"y", true, true).unwrap();
    assert_eq!(fs::read(disk.save("A/PARAM.PFD")).unwrap(), table);
    let backup = disk
        .0
        .join("hdd0/home/00000001/savedata_backup/A/PARAM.PFD");
    assert_eq!(fs::read(backup).unwrap(), grown);
    assert_eq!(kinds(&save), there);

    // Anything else after the table stays: a name that is no file of this save's, or no name.
    for rest in [&b"GAME.SAV\nWHO\n"[..], b"GAME.SAV\n\0"] {
        let other = [&table[..], rest].concat();
        fs::write(disk.save("A/PARAM.PFD"), &other).unwrap();
        save.write("GAME.SAV", 0, b"z", true, true).unwrap();
        assert_eq!(fs::read(disk.save("A/PARAM.PFD")).unwrap(), other);
    }
}

/// Neither ours nor a console's: never written over.
#[test]
fn an_unknown_table_is_left_alone() {
    let disk = Disk::new("unknown");
    fs::create_dir(disk.save("A")).unwrap();
    fs::write(disk.save("A/PARAM.PFD"), b"\0\x01\xFF").unwrap();
    let save = store().save("A");
    save.write("GAME.SAV", 0, b"x", true, true).unwrap();
    assert_eq!(kinds(&save), [file("GAME.SAV", true)]);
    assert_eq!(fs::read(disk.save("A/PARAM.PFD")).unwrap(), b"\0\x01\xFF");
}

#[test]
fn a_list_callback_can_stop_and_never_picks_a_save_to_overwrite() {
    let disk = Disk::new("stop");
    memory();
    let save = store().save("BCUS98124-A");
    save.write("GAME.SAV", 0, b"mine", true, true).unwrap();
    save.write_info(&Info::default()).unwrap();
    const SAVE: &[Op] = &[(1, 0, Some("GAME.SAV"), 0, 4, 4, 9)];
    let answers = |chosen, offer_all| Script {
        chosen,
        offer_all,
        ops: SAVE,
        end: 1,
        ..Script::default()
    };
    // Done, with or without a word to the player.
    for chosen in [LAST, LAST_NOCONFIRM] {
        let log = start(answers(chosen, true));
        assert_eq!(list(true), CELL_OK);
        assert!(!log.borrow().contains("stat cb"), "{}", log.borrow());
    }
    // It goes on, offering nothing.
    start(answers(NEXT, false));
    assert_eq!(list(true), ERROR_NODATA);
    assert_eq!(
        fs::read(disk.save("BCUS98124-A/GAME.SAV")).unwrap(),
        b"mine"
    );
}

#[test]
fn the_next_callback_gets_the_pointer_the_list_left() {
    let _disk = Disk::new("pointer");
    memory();
    let log = start(Script {
        new: Some("BCUS98124-N"),
        end: 1,
        ..Script::default()
    });
    assert_eq!(list(true), CELL_OK);
    let zeros = "00".repeat(16);
    assert!(
        log.borrow().contains(&format!("stat cb {zeros}0000beef")),
        "{}",
        log.borrow()
    );
}

/// A new save without its details would be told to the title as no save at all.
#[test]
fn a_save_whose_details_cant_be_written_fails() {
    let disk = Disk::new("details");
    memory();
    // A folder where PARAM.SFO should go: neither a rename nor a write gets past it.
    fs::create_dir_all(disk.save("BCUS98124-A/PARAM.SFO")).unwrap();
    start(Script {
        pick: Some("BCUS98124-A"),
        title: Some("Ratchet"),
        end: 1,
        ..Script::default()
    });
    assert_eq!(auto(true), ERROR_ACCESS);
}

#[test]
fn a_save_is_on_disk_before_it_replaces_the_old_one() {
    let _disk = Disk::new("flushed");
    let save = store().save("A");
    crate::durable::steps();
    save.write("GAME.SAV", 0, b"x", true, false).unwrap();
    assert_eq!(crate::durable::steps()[..2], ["flush", "rename"]);
}

#[test]
fn a_deleted_save_is_kept_aside() {
    let disk = Disk::new("deleted");
    let save = store().save("BCUS98124-A");
    save.write("GAME.SAV", 0, b"one", true, false).unwrap();
    save.write("GAME.SAV", 0, b"two", true, false).unwrap();
    for bad in ["", ".", "..", "a/b", "../savedata", ".hidden", "none"] {
        assert!(!store().delete(bad), "{bad}");
    }
    assert!(store().delete("BCUS98124-A"));
    assert!(store().list("").is_empty());
    let mut kept = String::new();
    tree(
        &disk.0.join("hdd0/home/00000001/savedata_deleted"),
        "",
        &mut kept,
    );
    let files: Vec<&str> = kept.lines().filter(|l| !l.starts_with("dir")).collect();
    assert_eq!(files.len(), 2, "{kept}");
    assert!(
        files[0].ends_with("/GAME.SAV 74776f") && files[1].ends_with("_backup/GAME.SAV 6f6e65")
    );
}

/// A title that loads by itself takes the first save it is given: by name, that was slot 1.
#[test]
fn a_title_gets_its_saves_in_the_order_it_asks_for() {
    let disk = Disk::new("order");
    memory();
    for (name, area, detail, at) in [
        ("BCUS98124-1", "Zolar Forest", "0:13 Time Played", 5000),
        ("BCUS98124-2", "Axiom City", "29:05:49 Time Played", 90_000),
        (
            "BCUS98124-3",
            "Corvus Sector",
            "3:00:00 Time Played",
            90_020,
        ),
        ("BCUS98124-4", "Great Clock", "99:00:00 Time Played", 80_000),
    ] {
        let save = store().save(name);
        save.write("GAME.SAV", 0, b"x", true, false).unwrap();
        save.write_info(&Info {
            subtitle: area.into(),
            detail: detail.into(),
            ..Info::default()
        })
        .unwrap();
        for f in ["GAME.SAV", "PARAM.SFO"] {
            let f = fs::File::options()
                .write(true)
                .open(disk.save(name).join(f))
                .unwrap();
            f.set_modified(std::time::UNIX_EPOCH + Duration::from_secs(at))
                .unwrap();
        }
    }
    let order = |kind, direction| {
        guest::w32(SET_LIST, kind);
        guest::w32(SET_LIST + 4, direction);
        let names = listed(SET_LIST);
        names.iter().map(|n| &n[10..]).collect::<String>()
    };
    // Slots 2 and 3 were copied in together, so the longer played one leads.
    assert_eq!(order(0, 0), "2341");
    assert_eq!(order(0, 1), "1432");
    assert_eq!(order(1, 1), "2341");
    assert_eq!(order(1, 0), "1432");
}

#[test]
fn continue_at_start_takes_the_newest_loadable_save_once() {
    let disk = Disk::new("continue");
    for (name, file, at) in [
        ("A", "GAME.SAV", 3000),
        ("B", "GAME.SAV", 2000),
        ("C", "X", 4000),
    ] {
        let save = store().save(name);
        save.write(file, 0, b"x", true, false).unwrap();
        save.write_info(&Info::default()).unwrap();
        for f in [file, "PARAM.SFO"] {
            let f = fs::File::options()
                .write(true)
                .open(disk.save(name).join(f))
                .unwrap();
            f.set_modified(std::time::UNIX_EPOCH + Duration::from_secs(at))
                .unwrap();
        }
    }
    let offer = Offer {
        saves: store().list(""),
        ..Offer::default()
    };
    let auto = pick::AutoPick::new();
    let load = |person| pick::from_list(store(), &auto, person, false, &offer);
    let save = |name: &str| Pick::Save(name.into());
    // C is newer than A but has nothing to load; unasked, it is still the newest.
    auto.arm();
    assert_eq!(load(false), save("A"));
    assert_eq!((auto.taken(), auto.is_armed()), (1, false));
    assert_eq!(load(false), save("C"));
    // Someone at the controls keeps the list.
    auto.arm();
    assert_eq!(load(true), save("C"));
    assert_eq!((auto.taken(), auto.is_armed()), (1, false));
}

/// A player who asks to load with no saves gets the empty list, not a menu that never moves on.
/// "Continue at start" asks nobody, and a save that offers nothing has no list.
#[test]
fn a_load_with_no_saves_shows_the_empty_list() {
    let _disk = Disk::new("empty");
    let (auto, offer) = (pick::AutoPick::new(), Offer::default());
    let asked = |saving| {
        pick::ASKED.with_borrow_mut(Vec::clear);
        assert_eq!(
            pick::from_list(store(), &auto, false, saving, &offer),
            Pick::Nothing
        );
        pick::ASKED.with_borrow(Vec::clone)
    };
    assert_eq!(asked(false), [(SaveScreen::Load, 0)]);
    assert_eq!(asked(true), []);
    auto.arm();
    assert_eq!(asked(false), []);
}

/// The argument past r10 is on the stack: 112 bytes above the caller's stack pointer.
#[test]
fn the_ninth_argument_comes_from_the_stack() {
    let _disk = Disk::new("ninth");
    memory();
    let log = start(Script {
        chosen: 1,
        ..Script::default()
    });
    guest::write(0x1000 + 112, &0x1234_5678_u64.to_be_bytes());
    // SAFETY: a register file is plain numbers.
    let mut ctx: Box<Ctx> = Box::new(unsafe { std::mem::zeroed() });
    ctx.gpr[1] = 0x1000;
    ctx.gpr[3..11].copy_from_slice(&[0, 0, SET_LIST, SET_BUF, FIXED, STAT, FILE, 0].map(u64::from));
    list_auto_load(&mut ctx);
    assert_eq!(ctx.gpr[3], 0);
    assert!(
        log.borrow()
            .starts_with(&format!("fixed cb {}12345678 num 0", "00".repeat(16)))
    );
    ctx.gpr[4] = 3;
    list_auto_save(&mut ctx);
    assert_eq!(ctx.gpr[3] as u32, ERROR_PARAM.cast_unsigned());
}

/// The user's id comes after the version, and moves every other argument along by one.
#[test]
fn a_list_for_a_user_is_the_list_with_the_user_put_in() {
    let _disk = Disk::new("user");
    memory();
    let log = start(Script {
        chosen: 1,
        ..Script::default()
    });
    guest::write(0x1000 + 112, &9_u64.to_be_bytes()); // the container
    guest::write(0x1000 + 120, &0x1234_5678_u64.to_be_bytes());
    // SAFETY: a register file is plain numbers.
    let mut ctx: Box<Ctx> = Box::new(unsafe { std::mem::zeroed() });
    let mut call = |user: u32, auto: bool, f: fn(&mut Ctx)| {
        log.borrow_mut().clear();
        ctx.gpr[1] = 0x1000;
        let args = if auto {
            [1, user, 0, SET_LIST, SET_BUF, FIXED, STAT, FILE]
        } else {
            [1, user, SET_LIST, SET_BUF, LIST, STAT, FILE, 9]
        };
        ctx.gpr[3..11].copy_from_slice(&args.map(u64::from));
        f(&mut ctx);
        (ctx.gpr[3] as u32, log.borrow().clone())
    };
    let zeros = "00".repeat(16);
    for user in [0, 1] {
        for f in [user::list_auto_load, user::list_auto_save] {
            let (r, log) = call(user, true, f);
            assert_eq!(r, 0);
            assert!(
                log.starts_with(&format!("fixed cb {zeros}12345678 num 0")),
                "{log}"
            );
        }
        for f in [user::list_load, user::list_save] {
            let (r, log) = call(user, false, f);
            assert_eq!(r, 0);
            assert!(
                log.starts_with(&format!("list cb {zeros}00000009 num 0")),
                "{log}"
            );
        }
    }
    let (r, log) = call(2, true, user::list_auto_load);
    assert_eq!((r, log.as_str()), (ERROR_PARAM.cast_unsigned(), ""));
}

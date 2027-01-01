//! The resolver, on made-up folders: no environment and no files.

use crate::ppu::fs::path::{Places, resolve};

const HERE: Places = Places {
    root: "/g",
    hdd0: Some("/h0"),
    hdd1: Some("/h1"),
    home: Some("/saves/disc home"),
    param_sfo: Some("/u/PARAM.SFO"),
    flash: "/fw",
    usrdir: None,
    hdd_title: None,
    relative: false,
};

fn at(p: &Places, guest: &str, files: &[&str]) -> String {
    resolve(p, guest, |f| files.contains(&f)).unwrap_or_default()
}

#[test]
fn every_mount_has_its_folder() {
    for (guest, want) in [
        ("/dev_bdvd/PS3_GAME/USRDIR/é x", "/g/PS3_GAME/USRDIR/é x"),
        ("/dev_bdvd/PS3_GAME/PARAM.SFO", "/u/PARAM.SFO"),
        (
            "/dev_bdvd/PS3_GAME/USRDIR/PARAM.SFO",
            "/g/PS3_GAME/USRDIR/PARAM.SFO",
        ),
        ("/dev_hdd0/game/T/USRDIR/a", "/h0/game/T/USRDIR/a"),
        ("/dev_hdd1/c", "/h1/c"),
        ("/dev_flash/f", "/fw/f"),
        ("/dev_hdd0/home", "/saves/disc home/"),
        (
            "/dev_hdd0/home/00000001/savedata",
            "/saves/disc home/00000001/savedata",
        ),
        ("/dev_hdd0/homeland", "/h0/homeland"),
        // The hard disk's own folder, not the disc's.
        ("/dev_hdd0", "/h0/"),
        ("e:/app_home/m.bik", "/g/m.bik"),
        ("app_home/m.bik", "/g/m.bik"),
    ] {
        assert_eq!(at(&HERE, guest, &[]), want, "{guest}");
    }
}

/// `..` was handed to the host as it came, so a guest path could name any file on the machine, and
/// after a link (the launcher makes the game folder of them) one beside the link's target.
#[test]
fn no_path_leaves_the_mounts() {
    for (guest, want) in [
        ("/dev_hdd0/../../../etc/passwd", "/g/etc/passwd"),
        ("/dev_hdd0/game/../../..", "/g/"),
        ("/dev_hdd1/a/../../dev_hdd0/x", "/h0/x"),
        ("/dev_bdvd/PS3_GAME/USRDIR/../x", "/g/PS3_GAME/x"),
        ("/dev_flash/../../../etc/passwd", "/g/etc/passwd"),
        ("/../../etc/passwd", "/g/etc/passwd"),
        ("/..\\..\\etc", "/g/etc"),
        ("//etc/passwd", "/g/etc/passwd"),
        ("/dev_hdd0/home/../../../x", "/g/x"),
    ] {
        assert_eq!(at(&HERE, guest, &[]), want, "{guest}");
    }
}

/// Written with two slashes, the saves folder was the update's own, not the one the disc game and
/// the update share: a save written so was not found again.
#[test]
fn every_spelling_of_the_saves_folder_is_the_saves_folder() {
    for guest in [
        "/dev_hdd0/home/1/S",
        "/dev_hdd0//home/1/S",
        "//dev_hdd0/home/1/S",
        "/dev_hdd0/./home/1/S",
        "/dev_hdd0/game/../home/1//S",
    ] {
        assert_eq!(at(&HERE, guest, &[]), "/saves/disc home/1/S", "{guest}");
    }
}

#[test]
fn both_shapes_of_a_game_folder_are_found() {
    let find = |guest, file| at(&HERE, guest, &[file]);
    for (guest, file) in [
        // Flattened, asked for as on the disc.
        ("/dev_bdvd/PS3_GAME/USRDIR/a", "/g/USRDIR/a"),
        ("/dev_bdvd/PS3_GAME/USRDIR", "/g/USRDIR"),
        // The disc's shape, asked for without PS3_GAME.
        ("/dev_bdvd/USRDIR/a", "/g/PS3_GAME/USRDIR/a"),
        ("/USRDIR/a", "/g/PS3_GAME/USRDIR/a"),
        ("/app_home/deep/USRDIR/a", "/g/USRDIR/a"),
        ("/dev_bdvd/PS3_GAME/USRDIR/a", "/g/extracted/USRDIR/a"),
        // A title's working folder is its USRDIR.
        ("/Data/first.xml", "/g/USRDIR/Data/first.xml"),
        ("/app_home/Data/a", "/g/PS3_GAME/USRDIR/Data/a"),
    ] {
        assert_eq!(find(guest, file), file, "{guest}");
    }
    // Neither: the path the title asked for.
    assert_eq!(at(&HERE, "/USRDIR/a", &[]), "/g/USRDIR/a");
    let base = Places {
        usrdir: Some("/b"),
        ..HERE
    };
    assert_eq!(
        at(&base, "/USRDIR/CONFIG", &["/g/USRDIR/CONFIG"]),
        "/b/USRDIR/CONFIG"
    );
}

#[test]
fn a_hard_disk_title_has_its_game_folder_at_its_id() {
    let none = Places { hdd0: None, ..HERE };
    let hdd = Places {
        hdd_title: Some("NPUB1"),
        ..none
    };
    let file = "/g/PS3_GAME/USRDIR/a";
    assert_eq!(at(&hdd, "/dev_hdd0/game/NPUB1/USRDIR/a", &[file]), file);
    // A disc title's is its update: a miss there is a miss.
    let miss = "/g/game/NPUB1/USRDIR/a";
    assert_eq!(at(&none, "/dev_hdd0/game/NPUB1/USRDIR/a", &[file]), miss);
}

#[test]
fn windows_names_that_are_not_files_are_refused() {
    use crate::ppu::fs::path::canonical;
    for guest in [
        "/dev_hdd0/NUL",
        "/dev_hdd0/com1.txt",
        "/dev_hdd0/Aux .x/a",
        "/dev_hdd0/LPT\u{b9}",
        "/dev_hdd0/C:/x",
        "/dev_hdd0/save:stream",
        "/dev_hdd0/.. /.. /x",
        "/dev_hdd0/.../x",
        "/dev_hdd0/a?",
    ] {
        assert_eq!(canonical(guest, true), None, "{guest}");
        assert!(canonical(guest, false).is_some(), "{guest}");
    }
    let same = "/dev_hdd0/Jeux vidéo (été)/console/com10/nul_1";
    assert_eq!(canonical(same, true).as_deref(), Some(same));
    assert_eq!(canonical("/a./b ", true).as_deref(), Some("/a/b"));
}

/// Into the Nexus asks for "packed/game/game.psarc" before its data is installed. It was found on
/// the disc, and the installer waited for ever for the game to close it.
#[test]
fn a_path_without_a_slash_is_no_file() {
    let file = "/g/PS3_GAME/USRDIR/packed/game/game.psarc";
    let guest = "packed/game/game.psarc";
    for guest in [guest, "", ".", "../../etc/passwd"] {
        assert_eq!(resolve(&HERE, guest, |f| f == file), None, "{guest:?}");
    }
    let lenient = Places {
        relative: true,
        ..HERE
    };
    assert_eq!(at(&lenient, guest, &[file]), file);
}

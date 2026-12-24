//! Guest path to host path: the mount points under `ppu_vfs_root`, the update and cache
//! partitions, firmware, and the mods overlay.

use super::{env, host, vfs_root};
use std::sync::OnceLock;

/// The C's buffer sizes: a guest path is cut at 1023 bytes, a host path at 1099.
pub const GUEST_MAX: usize = 1024;
pub const HOST_MAX: usize = 1100;

/// `s` cut to at most `cap - 1` bytes, on a character boundary (`snprintf` into `cap`).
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

/// Translates a guest path to a host path under `ppu_vfs_root`: known PS3 mount prefixes are
/// stripped and the rest appended to the root. An empty result is a path the C runtime's
/// override refuses.
pub fn host_path(guest: &str) -> String {
    if let Some(over) = host::override_path(guest, HOST_MAX) {
        return over.unwrap_or_default();
    }
    // /dev_hdd0 overlays the installed game-update folder (a disc title patched to e.g. v1.30
    // runs the update's EBOOT and reads its patchN.farc from /dev_hdd0/game/<title>/), as on
    // the PS3 and RPCS3: base data on /dev_bdvd, update data on /dev_hdd0. PS3_HDD0_ROOT is
    // the host folder /dev_hdd0 maps into (the one holding game/<title>/).
    if let (Some(root), Some(rest)) = (env("PS3_HDD0_ROOT"), guest.strip_prefix("/dev_hdd0/")) {
        return slashes(cut(format!("{root}/{rest}"), HOST_MAX));
    }
    // /dev_hdd1 is the cache partition (cellSysCacheMount mounts it), and it must be writable
    // and apart from the disc: without its own root the mount table below puts it inside the
    // read-only disc tree, a title's first cache open fails and it never starts its media
    // threads. PS3_HDD1_ROOT is its host folder.
    if let (Some(root), Some(rest)) = (
        env("PS3_HDD1_ROOT").filter(|r| !r.is_empty()),
        guest.strip_prefix("/dev_hdd1/"),
    ) {
        return slashes(cut(format!("{root}/{rest}"), HOST_MAX));
    }
    // /dev_flash is firmware, not game data: inside the game root every firmware lookup missed
    // (YDKJ's FMOD asks for /dev_flash/sys/external/flashMP3.pic and crashes on a miss). It is
    // served from a real dev_flash tree, $PS3_DEV_FLASH, else RPCS3's.
    if let Some(rest) = guest.strip_prefix("/dev_flash/") {
        let fw = env("PS3_DEV_FLASH")
            .filter(|f| !f.is_empty())
            .unwrap_or("D:/recomp/tools/rpcs3/dev_flash");
        return slashes(cut(dev_flash_path(fw, rest), HOST_MAX));
    }
    const MOUNTS: [&str; 8] = [
        "/dev_bdvd/",
        "/app_home/",
        "/dev_hdd0/",
        "/dev_hdd1/",
        "/dev_flash/",
        "/host_root/",
        "/dev_usb000/",
        "/dev_usb/",
    ];
    // A bare device root ("/dev_bdvd") maps to the mount folder itself: a title that opens or
    // stats the device to see that the medium is there (YDKJ, 27 times a boot; Tokyo Jungle in
    // cellFs.c) read "no disc" when it resolved to <root>/dev_bdvd.
    let rel = MOUNTS
        .iter()
        .find_map(|m| {
            guest
                .strip_prefix(m)
                .or_else(|| (guest == &m[..m.len() - 1]).then_some(""))
        })
        .unwrap_or_else(|| guest.strip_prefix('/').unwrap_or(guest));
    let out = slashes(cut(format!("{}/{rel}", vfs_root()), HOST_MAX));
    let out = host::ps3game_fallback(&out, HOST_MAX);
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
            let cand = cut(format!("{d}/{sub}"), 1024);
            if std::fs::metadata(&cand).is_ok() {
                static SAID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                if SAID.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 64 {
                    eprintln!("[mods] {guest} -> {cand}");
                }
                return cut(cand, HOST_MAX);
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

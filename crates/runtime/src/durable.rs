//! Whole files that survive a crash or a power cut: the player's saves, trophies and settings.

use std::fs::{self, File};
use std::io::{self, Write};
use std::path::Path;

/// Makes `data` the whole of the file at `path`: written to `part` (same disk), flushed there,
/// then renamed over. Without the flush the rename can reach the disk before the data, and a
/// power cut then leaves an empty file where the old one was. On an error the old file is still
/// there and `part` is gone.
///
/// # Errors
/// The new file can't be written, flushed or renamed.
pub fn replace(path: &Path, part: &Path, data: &[u8]) -> io::Result<()> {
    let staged = write(part, data).and_then(|()| {
        note("rename");
        fs::rename(part, path)
    });
    if let Err(e) = staged {
        let _ = fs::remove_file(part);
        return Err(e);
    }
    // The rename itself, too (ext4, f2fs). The old file or the new one is there either way.
    #[cfg(unix)]
    if let Some(dir) = path.parent().filter(|d| !d.as_os_str().is_empty()) {
        note("flush folder");
        let _ = File::open(dir).and_then(|d| flush(&d));
    }
    Ok(())
}

/// Writes a whole file in place and flushes it.
///
/// # Errors
/// The file can't be written, or the disk couldn't keep it.
pub fn write(path: &Path, data: &[u8]) -> io::Result<()> {
    let mut f = File::create(path)?;
    f.write_all(data)?;
    note("flush");
    flush(&f)
}

/// Flushes a file to the disk. Some network and removable disks can't, which is no reason to
/// lose a save that was written.
///
/// # Errors
/// The disk failed or is full.
pub fn flush(f: &File) -> io::Result<()> {
    #[cfg(target_vendor = "apple")]
    {
        use std::os::fd::AsRawFd;
        // Everything written before this reaches the disk before anything after it: what a
        // rename needs. `sync_all` empties the drive's whole cache instead (F_FULLFSYNC), which
        // took four to five times as long for a save (31 ms against 7).
        // SAFETY: a command without an argument on an open file.
        if unsafe { libc::fcntl(f.as_raw_fd(), libc::F_BARRIERFSYNC) } == 0 {
            return Ok(());
        }
    }
    f.sync_all().or_else(|e| {
        #[cfg(unix)]
        let lost = matches!(
            e.raw_os_error(),
            Some(libc::EIO | libc::ENOSPC | libc::EDQUOT)
        );
        #[cfg(not(unix))]
        let lost = !matches!(
            e.kind(),
            io::ErrorKind::Unsupported | io::ErrorKind::InvalidInput
        );
        if lost { Err(e) } else { Ok(()) }
    })
}

#[cfg(not(test))]
const fn note(_: &str) {}

#[cfg(test)]
thread_local! {
    static STEPS: std::cell::RefCell<Vec<&'static str>> = const { std::cell::RefCell::new(Vec::new()) };
}

#[cfg(test)]
fn note(step: &'static str) {
    STEPS.with_borrow_mut(|s| s.push(step));
}

/// What this thread's writes did since the last call, in order.
#[cfg(test)]
pub fn steps() -> Vec<&'static str> {
    STEPS.take()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_data_is_on_disk_before_the_name_is() {
        let dir = std::env::temp_dir().join(format!("ph-durable-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let (path, part) = (dir.join("a"), dir.join("a.part"));
        fs::write(&path, b"old").unwrap();
        steps();
        replace(&path, &part, b"new").unwrap();
        assert_eq!(steps()[..2], ["flush", "rename"]);
        assert_eq!(fs::read(&path).unwrap(), b"new");
        // A failure keeps the old file and leaves nothing beside it.
        assert!(replace(&dir.join("none/a"), &part, b"newer").is_err());
        assert!(!part.exists());
        fs::remove_dir_all(&dir).unwrap();
    }
}

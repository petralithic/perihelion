//! An open file as cellFs sees it: one position, reads and writes from it, and absolute
//! transfers (AIO) that leave it alone.
//!
//! The C kept a stdio `FILE*`, which needed a reposition between a write and a read on the
//! same stream (`fs_set_dir`), 64-bit seek calls on Windows, and the stream lock around an
//! AIO's seek, read and seek back. Here every transfer names its own offset, so none of that
//! is needed: a write followed by a read sees the write, a seek past 4 GiB keeps all 64 bits,
//! and an AIO never moves the descriptor's position. Small reads go through a 4 KiB read-ahead,
//! as stdio's buffer did.

use std::fs::File;
use std::io;
use std::sync::atomic::{AtomicU64, Ordering::SeqCst};

/// stdio's buffer size on the hosts we run on.
const AHEAD: usize = 4096;

/// Counts the title's writes, to any file: a read-ahead from before one may be out of date, since
/// two descriptors can have the same file open.
static WRITES: AtomicU64 = AtomicU64::new(0);

pub struct Stream {
    file: File,
    pos: u64,
    append: bool,
    /// Read-ahead: `buf` holds the file's bytes from `buf_at`.
    buf: Vec<u8>,
    buf_at: u64,
    /// [`WRITES`] when `buf` was read.
    buf_when: u64,
}

/// What `cellFsStat`/`cellFsFstat` report: size and the three times in seconds since 1970.
#[derive(Clone, Copy, Default)]
pub struct Times {
    pub size: u64,
    pub atime: i64,
    pub mtime: i64,
    pub ctime: i64,
    pub dir: bool,
    pub perm: u32,
}

#[cfg(not(unix))]
fn secs(t: io::Result<std::time::SystemTime>) -> i64 {
    t.ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map_or(0, |d| i64::try_from(d.as_secs()).unwrap_or(0))
}

/// A host file's size, times and permission bits, as the C's `stat` gave them.
#[must_use]
pub fn times(m: &std::fs::Metadata) -> Times {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        Times {
            size: m.len(),
            atime: m.atime(),
            mtime: m.mtime(),
            ctime: m.ctime(),
            dir: m.is_dir(),
            perm: m.mode() & 0o777,
        }
    }
    #[cfg(not(unix))]
    {
        // The CRT's `_stat`: read for everyone, write unless read-only, execute for folders.
        let ro = m.permissions().readonly();
        let perm = if m.is_dir() {
            if ro { 0o555 } else { 0o777 }
        } else if ro {
            0o444
        } else {
            0o666
        };
        Times {
            size: m.len(),
            atime: secs(m.accessed()),
            mtime: secs(m.modified()),
            ctime: secs(m.created()),
            dir: m.is_dir(),
            perm,
        }
    }
}

#[cfg(unix)]
fn read_at(f: &File, buf: &mut [u8], at: u64) -> io::Result<usize> {
    std::os::unix::fs::FileExt::read_at(f, buf, at)
}
#[cfg(windows)]
fn read_at(f: &File, buf: &mut [u8], at: u64) -> io::Result<usize> {
    std::os::windows::fs::FileExt::seek_read(f, buf, at)
}
#[cfg(unix)]
fn write_at(f: &File, buf: &[u8], at: u64) -> io::Result<usize> {
    std::os::unix::fs::FileExt::write_at(f, buf, at)
}
#[cfg(windows)]
fn write_at(f: &File, buf: &[u8], at: u64) -> io::Result<usize> {
    std::os::windows::fs::FileExt::seek_write(f, buf, at)
}

impl Stream {
    #[must_use]
    pub fn new(file: File, append: bool) -> Self {
        // Opening may have emptied it.
        WRITES.fetch_add(1, SeqCst);
        Self {
            file,
            pos: 0,
            append,
            buf: Vec::new(),
            buf_at: 0,
            buf_when: 0,
        }
    }

    #[must_use]
    pub const fn pos(&self) -> u64 {
        self.pos
    }

    /// The file's length now.
    pub fn len(&self) -> io::Result<u64> {
        self.file.metadata().map(|m| m.len())
    }

    /// The length and the last change, by which the file is known to be the one read before.
    pub fn stamp(&self) -> Option<(u64, std::time::SystemTime)> {
        let m = self.file.metadata().ok()?;
        Some((m.len(), m.modified().ok()?))
    }

    /// Size and times (`fstat`).
    pub fn times(&self) -> io::Result<Times> {
        self.file.metadata().map(|m| times(&m))
    }

    /// Moves the position (any value, past the end included).
    pub const fn set_pos(&mut self, pos: u64) {
        self.pos = pos;
    }

    /// Reads at `at` until `out` is full, the end of the file, or an error. What came before
    /// the error is kept, as `read` does: the next one reports it.
    pub fn read_at(&self, out: &mut [u8], at: u64) -> io::Result<usize> {
        let mut n = 0;
        while n < out.len() {
            match read_at(&self.file, &mut out[n..], at + n as u64) {
                Ok(0) => break,
                Ok(k) => n += k,
                Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
                Err(e) if n == 0 => return Err(e),
                Err(_) => break,
            }
        }
        Ok(n)
    }

    /// Reads at the position and moves it past what was read.
    pub fn read(&mut self, out: &mut [u8]) -> io::Result<usize> {
        let n = if out.len() >= AHEAD {
            self.read_at(out, self.pos)?
        } else {
            let in_buf = |s: &Self| {
                s.buf_when == WRITES.load(SeqCst)
                    && s.pos >= s.buf_at
                    && s.pos + out.len() as u64 <= s.buf_at + s.buf.len() as u64
            };
            if !in_buf(self) {
                let mut b = std::mem::take(&mut self.buf);
                self.buf_when = WRITES.load(SeqCst);
                b.resize(AHEAD, 0);
                let got = self.read_at(&mut b, self.pos);
                b.truncate(*got.as_ref().unwrap_or(&0));
                self.buf = b;
                self.buf_at = self.pos;
                got?;
            }
            let from = usize::try_from(self.pos - self.buf_at)
                .unwrap_or(usize::MAX)
                .min(self.buf.len());
            let n = (self.buf.len() - from).min(out.len());
            out[..n].copy_from_slice(&self.buf[from..from + n]);
            n
        };
        self.pos += n as u64;
        Ok(n)
    }

    /// Writes all of `data` at `at` (at the end in append mode), or what fits before an error,
    /// which the next write reports. Returns the bytes written and where they ended.
    pub fn write_at(&mut self, data: &[u8], at: u64) -> io::Result<(usize, u64)> {
        let at = if self.append {
            self.len().unwrap_or(at)
        } else {
            at
        };
        let mut n = 0;
        while n < data.len() {
            match write_at(&self.file, &data[n..], at + n as u64) {
                Ok(0) => break,
                Ok(k) => n += k,
                Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
                Err(e) if n == 0 => return Err(e),
                Err(_) => break,
            }
        }
        WRITES.fetch_add(1, SeqCst);
        Ok((n, at + n as u64))
    }

    /// Writes at the position and moves it past what was written.
    pub fn write(&mut self, data: &[u8]) -> io::Result<usize> {
        // Nothing to write moves nothing, in append mode too.
        if data.is_empty() {
            return Ok(0);
        }
        let (n, end) = self.write_at(data, self.pos)?;
        self.pos = end;
        Ok(n)
    }

    /// Has the disk keep what was written (`fsync`).
    pub fn flush(&self) -> io::Result<()> {
        crate::durable::flush(&self.file).or_else(|e| match e.kind() {
            // Windows saves only files open for writing. One open for reading has nothing to save.
            io::ErrorKind::PermissionDenied => Ok(()),
            _ => Err(e),
        })
    }

    /// Cuts or extends the file to `size` (`ftruncate`).
    pub fn set_len(&mut self, size: u64) -> io::Result<()> {
        let done = self.file.set_len(size);
        WRITES.fetch_add(1, SeqCst);
        done
    }
}

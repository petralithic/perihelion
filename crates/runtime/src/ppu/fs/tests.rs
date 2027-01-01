//! The handlers on real files in a scratch folder, through a guest buffer the test installs:
//! the C fixtures' checks (`runtime/ppu/tests/test_fs_*.cpp`, `test_ppu_directory.cpp`) and the
//! ones the port adds.

use super::host::{Ctx, test as stand_in};
use super::*;
use std::path::PathBuf;
use std::sync::atomic::Ordering::SeqCst;

mod paths;
mod syscalls;

const MEM: usize = 4 << 20;
const PATH: u32 = 0x100;
const PATH2: u32 = 0x300;
const FDP: u32 = 0x500;
const NP: u32 = 0x508;
const POSP: u32 = 0x510;
const STATB: u32 = 0x600;
const DENT: u32 = 0x800;
const BUF: u32 = 0x1000;
const RBUF: u32 = 0x2000;

/// One test at a time: the descriptor table, the VFS root and guest memory are process-wide.
static SERIAL: Mutex<()> = Mutex::new(());

struct Fixture {
    _serial: MutexGuard<'static, ()>,
    mem: &'static mut [u8],
    dir: PathBuf,
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let mut t = lock(&TABLE);
        for s in &mut t.slots {
            *s = Slot::Free;
        }
        drop(t);
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

fn fixture(name: &str) -> Fixture {
    let serial = lock(&SERIAL);
    static BUF_MEM: OnceLock<usize> = OnceLock::new();
    let base = *BUF_MEM
        .get_or_init(|| Box::leak(vec![0u8; MEM].into_boxed_slice()).as_mut_ptr() as usize)
        as *mut u8;
    stand_in::BASE.store(base, SeqCst);
    stand_in::SIZE.store(MEM as u32, SeqCst);
    // SAFETY: the buffer above, used by one test at a time.
    let mem = unsafe { std::slice::from_raw_parts_mut(base, MEM) };
    mem.fill(0);
    let dir = std::env::temp_dir().join(format!("ph-fs-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let root = std::ffi::CString::new(dir.to_str().unwrap()).unwrap();
    // SAFETY: tests are serial; the string is leaked so the pointer stays valid.
    unsafe { ffi::ppu_vfs_root = Box::leak(root.into_boxed_c_str()).as_ptr() };
    Fixture {
        _serial: serial,
        mem,
        dir,
    }
}

fn mk(a: &[u64]) -> Ctx {
    let mut c = Ctx::zeroed();
    c.gpr[3..3 + a.len()].copy_from_slice(a);
    c
}

fn rc(c: &Ctx) -> u32 {
    c.gpr[3] as u32
}

impl Fixture {
    fn rd32(&self, a: u32) -> u32 {
        u32::from_be_bytes(self.mem[a as usize..a as usize + 4].try_into().unwrap())
    }
    fn rd64(&self, a: u32) -> u64 {
        u64::from_be_bytes(self.mem[a as usize..a as usize + 8].try_into().unwrap())
    }
    fn put(&mut self, a: u32, s: &str) {
        self.mem[a as usize..a as usize + s.len()].copy_from_slice(s.as_bytes());
        self.mem[a as usize + s.len()] = 0;
    }
    fn open(&mut self, guest: &str, flags: u32) -> Result<u32, u32> {
        self.put(PATH, guest);
        let mut c = mk(&[PATH.into(), flags.into(), FDP.into()]);
        open(&mut c);
        if rc(&c) == 0 {
            Ok(self.rd32(FDP))
        } else {
            Err(rc(&c))
        }
    }
    fn seek(&self, fd: u32, off: i64, whence: u32) -> Result<u64, u32> {
        let mut c = mk(&[fd.into(), off.cast_unsigned(), whence.into(), POSP.into()]);
        lseek(&mut c);
        if rc(&c) == 0 {
            Ok(self.rd64(POSP))
        } else {
            Err(rc(&c))
        }
    }
    fn read(&self, fd: u32, buf: u32, n: u64) -> (u32, u64) {
        let mut c = mk(&[fd.into(), buf.into(), n, NP.into()]);
        read(&mut c);
        (rc(&c), self.rd64(NP))
    }
    fn write(&mut self, fd: u32, buf: u32, data: &[u8]) -> u64 {
        self.mem[buf as usize..buf as usize + data.len()].copy_from_slice(data);
        let mut c = mk(&[fd.into(), buf.into(), data.len() as u64, NP.into()]);
        write(&mut c);
        self.rd64(NP)
    }
    fn size(&self, fd: u32) -> u64 {
        let mut c = mk(&[fd.into(), STATB.into()]);
        fstat(&mut c);
        self.rd64(STATB + 0x24)
    }
    #[allow(clippy::unused_self, reason = "reads as the fixture's other calls")]
    fn close(&self, fd: u32) {
        close(&mut mk(&[fd.into()]));
    }
    fn host(&self, name: &str) -> PathBuf {
        self.dir.join(name)
    }
}

#[test]
fn the_context_matches_the_c_layout() {
    assert_eq!(std::mem::offset_of!(Ctx, cr), 1024);
    assert_eq!(std::mem::offset_of!(Ctx, lr), 1032);
}

#[test]
fn error_codes_seeks_times_and_the_fd_table() {
    let mut f = fixture("errors");
    assert_eq!(EIO.cast_unsigned(), 0x8001_002B, "EIO, not EAGAIN");
    assert_eq!(EBADF.cast_unsigned(), 0x8001_002A);
    assert_eq!(EMFILE.cast_unsigned(), 0x8001_002C);
    // An fd that is not open.
    for h in [read as fn(&mut Ctx), write, lseek, fstat, readdir] {
        let mut c = mk(&[77, u64::from(BUF), 16, u64::from(NP)]);
        h(&mut c);
        assert_eq!(rc(&c), 0x8001_002A);
    }
    let fd = f
        .open("/dev_hdd1/fs_errors.bin", O_RDWR | O_CREAT)
        .expect("O_RDWR|O_CREAT creates the file");
    assert_eq!(f.write(fd, BUF, b"0123456789"), 10);
    assert_eq!(f.seek(fd, 4, 0), Ok(4));
    assert_eq!(f.seek(fd, 2, 1), Ok(6));
    assert_eq!(f.seek(fd, -3, 2), Ok(7));
    assert_eq!(f.seek(fd, -100, 0), Err(0x8001_0002), "before the start");
    assert_eq!(f.seek(fd, 0, 1), Ok(7), "the failed seek left the offset");
    f.mem[BUF as usize..BUF as usize + 8].fill(0);
    assert_eq!(f.read(fd, BUF, 3), (0, 3));
    assert_eq!(&f.mem[BUF as usize..BUF as usize + 3], b"789");
    assert_eq!(f.seek(fd, 0, 3), Err(0x8001_0002), "unknown whence");
    assert_eq!(f.seek(fd, 0, 1), Ok(10));
    assert_eq!(
        f.seek(fd, 0x1_4000_0000, 0),
        Ok(0x1_4000_0000),
        "past 4 GiB keeps 64 bits"
    );
    f.close(fd);
    // Times: the host file's.
    f.put(PATH, "/dev_hdd1/fs_errors.bin");
    let mut c = mk(&[PATH.into(), STATB.into()]);
    stat(&mut c);
    assert_eq!(rc(&c), 0);
    let m = std::fs::metadata(f.host("fs_errors.bin")).unwrap();
    let t = stream::times(&m);
    assert!(f.rd64(STATB + 0x14) != 0 && f.rd64(STATB + 0x14) == t.mtime.cast_unsigned());
    assert!(f.rd64(STATB + 0x0C) != 0 && f.rd64(STATB + 0x1C) != 0);
    assert_eq!(f.rd32(STATB), S_IFREG | 0x1B6);
    let fd2 = f.open("/dev_hdd1/fs_errors.bin", O_RDONLY).unwrap();
    assert_eq!(f.size(fd2), 10);
    assert!(f.rd64(STATB + 0x14) != 0 && f.rd64(STATB + 0x1C) != 0);
    f.close(fd2);
    // readdir: "." and ".." are folders.
    std::fs::create_dir(f.host("fs_errors.d")).unwrap();
    std::fs::write(f.host("fs_errors.d/inner.txt"), "x").unwrap();
    f.put(PATH, "/dev_hdd1/fs_errors.d");
    let mut c = mk(&[PATH.into(), FDP.into()]);
    opendir(&mut c);
    assert_eq!(rc(&c), 0);
    let dfd = f.rd32(FDP);
    let mut seen = Vec::new();
    for _ in 0..16 {
        let mut c = mk(&[dfd.into(), DENT.into(), NP.into()]);
        readdir(&mut c);
        if rc(&c) != 0 || f.rd64(NP) == 0 {
            break;
        }
        assert_eq!(f.rd64(NP), 0x102);
        let len = f.mem[DENT as usize + 1] as usize;
        let name =
            String::from_utf8(f.mem[DENT as usize + 2..DENT as usize + 2 + len].to_vec()).unwrap();
        assert_eq!(f.mem[DENT as usize + 2 + len], 0);
        seen.push((name, f.mem[DENT as usize]));
    }
    seen.sort();
    assert_eq!(
        seen,
        [
            (".".into(), TYPE_DIR),
            ("..".into(), TYPE_DIR),
            ("inner.txt".into(), TYPE_REG)
        ]
    );
    closedir(&mut mk(&[dfd.into()]));
    // A full table is EMFILE, for files and folders, and a close makes room.
    let mut fds = Vec::new();
    while let Ok(fd) = f.open("/dev_hdd1/fs_errors.bin", O_RDONLY) {
        fds.push(fd);
    }
    assert_eq!(fds.len(), FS_MAX - 3);
    assert_eq!(
        f.open("/dev_hdd1/fs_errors.bin", O_RDONLY),
        Err(0x8001_002C)
    );
    f.put(PATH, "/dev_hdd1");
    let mut c = mk(&[PATH.into(), FDP.into()]);
    opendir(&mut c);
    assert_eq!(rc(&c), 0x8001_002C);
    f.close(fds[0]);
    assert_eq!(f.open("/dev_hdd1/fs_errors.bin", O_RDONLY), Ok(fds[0]));
}

/// A second close of a number comes late, when another file is open: it was that file's, once.
#[test]
fn a_second_close_leaves_the_next_file_open() {
    let mut f = fixture("twice");
    std::fs::write(f.host("a.bin"), "first").unwrap();
    std::fs::write(f.host("b.bin"), "second").unwrap();
    let a = f.open("/dev_hdd1/a.bin", O_RDONLY).unwrap();
    f.close(a);
    let b = f.open("/dev_hdd1/b.bin", O_RDONLY).unwrap();
    assert_ne!(a, b);
    f.close(a);
    assert_eq!(f.read(b, BUF, 6), (0, 6));
    f.close(b);
    // Every number comes round, and only then the first again.
    let mut seen = Vec::new();
    for _ in 3..FS_MAX {
        let fd = f.open("/dev_hdd1/a.bin", O_RDONLY).unwrap();
        f.close(fd);
        seen.push(fd);
    }
    assert_eq!(seen.last(), Some(&b));
    seen.sort_unstable();
    seen.dedup();
    assert_eq!(seen.len(), FS_MAX - 3);
}

/// FIOS writes a 512-byte header into a new cache.idx and reads straight on; the MSVC CRT
/// once returned stale buffer bytes and the header never reached the file (ICO's black
/// screen).
#[test]
fn a_read_after_a_write_and_a_write_after_a_read() {
    let mut f = fixture("rw_switch");
    let fd = f
        .open("/dev_hdd1/fs_rw_switch.idx", O_RDWR | O_CREAT)
        .unwrap();
    assert_eq!(f.write(fd, BUF, &[0xAB; 512]), 512);
    f.mem[RBUF as usize..RBUF as usize + 0x10000].fill(0xEE);
    assert_eq!(f.read(fd, RBUF, 0x10000), (0, 0), "at the end of the file");
    assert_eq!(f.size(fd), 512);
    assert_eq!(f.seek(fd, 0, 0), Ok(0));
    assert_eq!(f.read(fd, RBUF, 16), (0, 16));
    assert!(
        f.mem[RBUF as usize..RBUF as usize + 16]
            .iter()
            .all(|&b| b == 0xAB)
    );
    assert_eq!(
        f.write(fd, BUF, &[0xCD; 16]),
        16,
        "lands where the read stopped"
    );
    f.close(fd);
    let disk = std::fs::read(f.host("fs_rw_switch.idx")).unwrap();
    assert_eq!(disk.len(), 512);
    assert!(
        disk[..16].iter().all(|&b| b == 0xAB)
            && disk[16..32].iter().all(|&b| b == 0xCD)
            && disk[32] == 0xAB
    );
}

/// A sparse 5 GiB file with a marker near its end: every size and offset comes back whole (the
/// LLP64 bug #358 fixed in the C).
#[test]
#[cfg_attr(
    windows,
    ignore = "NTFS fills a file set_len grows; the C fixture marked it sparse"
)]
fn files_past_4_gib() {
    const SIZE: u64 = (5 << 30) + 16;
    const MARK: u64 = (5 << 30) + 8;
    let mut f = fixture("large_file");
    {
        let h = std::fs::File::create(f.host("big.bin")).unwrap();
        h.set_len(MARK).unwrap();
        stream::Stream::new(h, false)
            .write_at(b"MARKtail", MARK)
            .unwrap();
    }
    f.put(PATH, "/dev_hdd1/big.bin");
    let mut c = mk(&[PATH.into(), 0x400]);
    stat(&mut c);
    assert_eq!((rc(&c), f.rd64(0x400 + 0x24)), (0, SIZE));
    let fd = f.open("/dev_hdd1/big.bin", O_RDONLY).unwrap();
    assert_eq!(f.seek(fd, MARK.cast_signed(), 0), Ok(MARK));
    assert_eq!(f.read(fd, 0x600, 4), (0, 4));
    assert_eq!(&f.mem[0x600..0x604], b"MARK");
    assert_eq!(f.seek(fd, 0, 2), Ok(SIZE));
    assert_eq!(f.size(fd), SIZE);
    // An AIO read near the end, from an offset past 4 GiB.
    for (a, v) in [(0x300u32 + 0x08, MARK + 4), (0x300 + 0x18, 4)] {
        f.mem[a as usize..a as usize + 8].copy_from_slice(&v.to_be_bytes());
    }
    f.mem[0x300..0x304].copy_from_slice(&fd.to_be_bytes());
    f.mem[0x310..0x314].copy_from_slice(&0x700u32.to_be_bytes());
    aio_read(&mut mk(&[0x300]));
    assert_eq!(&f.mem[0x700..0x704], b"tail");
    f.close(fd);
}

#[test]
fn aio_reads_keep_the_position_and_race_safely() {
    const WORDS: u32 = 1 << 16;
    let mut f = fixture("aio");
    let data: Vec<u8> = (0..WORDS).flat_map(|i| (i * 4).to_be_bytes()).collect();
    std::fs::write(f.host("aio.bin"), &data).unwrap();
    let fd = f.open("/dev_hdd1/aio.bin", O_RDONLY).unwrap();
    let aio = |f: &mut Fixture, at: u32, off: u64, buf: u32, len: u64| {
        let m = &mut f.mem[at as usize..at as usize + 0x28];
        m[..4].copy_from_slice(&fd.to_be_bytes());
        m[8..16].copy_from_slice(&off.to_be_bytes());
        m[16..20].copy_from_slice(&buf.to_be_bytes());
        m[24..32].copy_from_slice(&len.to_be_bytes());
    };
    let holds = |m: &[u8], buf: u32, off: u64, len: u32| {
        (0..len).step_by(4).all(|i| {
            let a = (buf + i) as usize;
            u32::from_be_bytes(m[a..a + 4].try_into().unwrap()) == (off + u64::from(i)) as u32
        })
    };
    assert_eq!(f.seek(fd, 0x40, 0), Ok(0x40));
    aio(&mut f, 0x300, 0x8000, 0x1000, 0x100);
    stand_in::CALLS.lock().unwrap().clear();
    aio_read(&mut mk(&[0x300, u64::from(NP), 0x9000]));
    assert!(
        holds(f.mem, 0x1000, 0x8000, 0x100),
        "the AIO read's own offset"
    );
    let calls = stand_in::CALLS.lock().unwrap().clone();
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].0, 0x9000, "the callback");
    assert_eq!(
        calls[0].1[..4],
        [0x300, 0, u64::from(f.rd32(NP)), 0x100],
        "(aio, error, id, size)"
    );
    assert_eq!(f.read(fd, 0x2000, 16), (0, 16));
    assert!(
        holds(f.mem, 0x2000, 0x40, 16),
        "a plain read continues from the fd's position"
    );
    // AIO reads racing on the same fd each get their own bytes.
    let bad = AtomicU32::new(0);
    std::thread::scope(|s| {
        for t in 0..4u32 {
            let bad = &bad;
            s.spawn(move || {
                let (at, buf) = (0x400 + 0x40 * t, 0x10000 + 0x10000 * t);
                let mut seed = 0x9E37_79B9u32.wrapping_mul(t + 1);
                // SAFETY: each thread uses its own control block and buffer.
                let mem = unsafe { std::slice::from_raw_parts_mut(stand_in::base(), MEM) };
                for _ in 0..2000 {
                    seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    let off = u64::from(seed % (WORDS * 4 - 0x400)) & !3;
                    let m = &mut mem[at as usize..at as usize + 0x28];
                    m[..4].copy_from_slice(&fd.to_be_bytes());
                    m[8..16].copy_from_slice(&off.to_be_bytes());
                    m[16..20].copy_from_slice(&buf.to_be_bytes());
                    m[24..32].copy_from_slice(&0x400u64.to_be_bytes());
                    aio_read(&mut mk(&[at.into()]));
                    if !holds(mem, buf, off, 0x400) {
                        bad.fetch_add(1, SeqCst);
                    }
                }
            });
        }
    });
    assert_eq!(bad.load(SeqCst), 0);
    // An AIO write leaves the position too.
    aio(&mut f, 0x300, 8, 0x1000, 4);
    f.mem[0x1000..0x1004].copy_from_slice(b"WXYZ");
    let fd_w = f.open("/dev_hdd1/aio.bin", O_RDWR).unwrap();
    f.mem[0x300..0x304].copy_from_slice(&fd_w.to_be_bytes());
    assert_eq!(f.seek(fd_w, 0x20, 0), Ok(0x20));
    aio_write(&mut mk(&[0x300]));
    assert_eq!(f.seek(fd_w, 0, 1), Ok(0x20));
    assert_eq!(&std::fs::read(f.host("aio.bin")).unwrap()[8..12], b"WXYZ");
}

#[test]
fn imports_are_registered_by_their_nids() {
    let mut f = fixture("imports");
    stand_in::REGISTERED.lock().unwrap().clear();
    ffi::ppu_fs_register();
    let regs = stand_in::REGISTERED.lock().unwrap().clone();
    let find = |nid: u32| regs.iter().find(|r| r.0 == nid).map(|r| r.2);
    for (nid_, name) in [
        (0xAA3B_4BCDu32, "cellFsGetFreeSize"),
        (0x9940_6D0B, "cellFsChmod"),
        (0xBEF5_54A4, "cellFsUtime"),
        (0xF12E_ECC8, "cellFsRename"),
    ] {
        assert_eq!(nid(name), nid_, "{name}'s NID is the hash of its name");
        assert!(find(nid_).is_some(), "{name} registered");
    }
    // Every name the C registered, cellFsSdataOpen, and the literal NIDs.
    assert_eq!(regs.len(), 29);
    for n in [
        0xDB86_9F20,
        0x9F95_1810,
        0xC1C5_07E7,
        0x4CEF_342E,
        0x7F13_FC8C,
    ] {
        assert!(find(n).is_some(), "{n:#X}");
    }
    let call = |nid_: u32, c: &mut Ctx| {
        // SAFETY: a registered handler with a live context.
        unsafe { find(nid_).unwrap()(c) }
    };
    f.put(PATH, "/dev_hdd0");
    f.mem[0x200..0x210].fill(0xEE);
    let mut c = mk(&[PATH.into(), 0x200, 0x208]);
    call(0xAA3B_4BCD, &mut c);
    assert_eq!(
        (rc(&c), f.rd32(0x200), f.rd64(0x208)),
        (0, 4096, (32 << 30) / 4096)
    );
    for (n, want) in [(0x9940_6D0B, 0), (0xBEF5_54A4, 0)] {
        let mut c = mk(&[PATH.into()]);
        call(n, &mut c);
        assert_eq!(rc(&c), want);
    }
}

/// `test_ppu_directory.cpp`: the entry layout, batching, bounds, errors and a stable end.
#[test]
fn directory_entries() {
    let mut f = fixture("dirents");
    std::fs::write(f.host("payload"), "1234567").unwrap();
    std::fs::create_dir(f.host("folder")).unwrap();
    std::fs::write(f.host(".hidden"), "").unwrap();
    f.put(PATH, "/app_home");
    let mut c = mk(&[PATH.into(), FDP.into()]);
    opendir(&mut c);
    assert_eq!(rc(&c), 0, "a bare mount root opens as the root folder");
    let fd = f.rd32(FDP);
    let call = |fd: u32, size: u32, entries: u32, count: u32| {
        let mut c = mk(&[fd.into(), entries.into(), size.into(), count.into()]);
        get_directory_entries(&mut c);
        c.gpr[3]
    };
    assert_eq!(call(fd, 312, 0, 0x80), 0x8001_000D);
    assert_eq!(call(fd, 312, 0x100, 0), 0x8001_000D);
    assert_eq!(call(999, 312, 0x100, 0x80), 0x8001_002A);
    assert_eq!(call(fd, 311, 0x100, 0x80), 0);
    assert_eq!(f.rd32(0x80), 0);
    let mut names = std::collections::BTreeSet::new();
    loop {
        f.mem[0x100..0x100 + 625].fill(0xA5);
        assert_eq!(call(fd, 625, 0x100, 0x80), 0);
        let n = f.rd32(0x80);
        assert!(n <= 2);
        assert_eq!(
            f.mem[0x100 + 624],
            0xA5,
            "an incomplete trailing entry is untouched"
        );
        if n == 0 {
            break;
        }
        for i in 0..n {
            let ea = (0x100 + i * 312) as usize;
            let len = f.mem[ea + 53] as usize;
            let name = String::from_utf8(f.mem[ea + 54..ea + 54 + len].to_vec()).unwrap();
            assert_eq!(f.mem[ea + 54 + len], 0);
            match name.as_str() {
                "payload" => {
                    assert_eq!(f.mem[ea + 52], TYPE_REG);
                    assert_eq!(f.rd32(ea as u32) & 0xF000, 0x8000);
                    assert_eq!(f.rd64(ea as u32 + 0x24), 7);
                }
                "folder" => {
                    assert_eq!(f.mem[ea + 52], TYPE_DIR);
                    assert_eq!(f.rd32(ea as u32) & 0xF000, 0x4000);
                }
                _ => {}
            }
            assert!(names.insert(name), "each name once");
        }
    }
    assert!(
        ["payload", "folder", ".hidden", ".", ".."]
            .iter()
            .all(|n| names.contains(*n))
    );
    assert_eq!(call(fd, 312, 0x100, 0x80), 0, "a stable end");
    assert_eq!(f.rd32(0x80), 0);
    closedir(&mut mk(&[fd.into()]));
    assert_eq!(call(fd, 312, 0x100, 0x80), 0x8001_002A);
}

#[test]
fn open_flags_follow_posix() {
    let mut f = fixture("flags");
    std::fs::write(f.host("keep.bin"), "abcdef").unwrap();
    // O_WRONLY alone neither creates nor truncates.
    assert_eq!(f.open("/dev_hdd1/none.bin", O_WRONLY), Err(0x8001_0006));
    let fd = f.open("/dev_hdd1/keep.bin", O_WRONLY).unwrap();
    assert_eq!(f.write(fd, BUF, b"XY"), 2);
    f.close(fd);
    assert_eq!(std::fs::read(f.host("keep.bin")).unwrap(), b"XYcdef");
    // O_CREAT without O_TRUNC keeps the contents; with it, empties.
    let fd = f.open("/dev_hdd1/keep.bin", O_RDWR | O_CREAT).unwrap();
    assert_eq!(f.size(fd), 6);
    f.close(fd);
    let fd = f
        .open("/dev_hdd1/keep.bin", O_WRONLY | O_CREAT | O_TRUNC)
        .unwrap();
    assert_eq!(f.size(fd), 0);
    assert_eq!(f.write(fd, BUF, b"12"), 2);
    f.close(fd);
    // O_APPEND writes at the end wherever the position is.
    let fd = f.open("/dev_hdd1/keep.bin", O_RDWR | O_APPEND).unwrap();
    assert_eq!(f.seek(fd, 0, 0), Ok(0));
    assert_eq!(f.write(fd, BUF, b"34"), 2);
    f.close(fd);
    assert_eq!(std::fs::read(f.host("keep.bin")).unwrap(), b"1234");
    // A folder is EISDIR; the read-only open of a missing file is ENOENT.
    std::fs::create_dir(f.host("sub")).unwrap();
    assert_eq!(f.open("/dev_hdd1/sub", O_RDONLY), Err(0x8001_0012));
    assert_eq!(
        f.open("/dev_bdvd", O_RDONLY),
        Err(0x8001_0012),
        "a bare device root"
    );
    // A transfer the descriptor isn't open for is an error, not nothing done and OK: a title
    // that writes until it is done would never stop.
    let ro = f.open("/dev_hdd1/keep.bin", O_RDONLY).unwrap();
    let mut c = mk(&[ro.into(), BUF.into(), 2, NP.into()]);
    write(&mut c);
    assert_eq!((rc(&c), f.rd64(NP)), (0x8001_002A, 0));
    let wo = f.open("/dev_hdd1/keep.bin", O_WRONLY).unwrap();
    assert_eq!(f.read(wo, RBUF, 2), (0x8001_002A, 0));
    assert_eq!(f.read(wo, RBUF, 8192), (0x8001_002A, 0));
    // O_EXCL only makes new files.
    let excl = O_WRONLY | O_CREAT | O_EXCL;
    assert_eq!(
        f.open("/dev_hdd1/keep.bin", excl | O_TRUNC),
        Err(0x8001_0014)
    );
    assert_eq!(std::fs::read(f.host("keep.bin")).unwrap(), b"1234");
    assert!(f.open("/dev_hdd1/new.bin", excl).is_ok());
    // An append descriptor can be truncated, and goes on at the new end.
    std::fs::write(f.host("log.bin"), "abcdef").unwrap();
    let log = f.open("/dev_hdd1/log.bin", O_WRONLY | O_APPEND).unwrap();
    let mut c = mk(&[log.into(), 3]);
    ftruncate(&mut c);
    assert_eq!(rc(&c), 0);
    assert_eq!(f.write(log, BUF, b"XY"), 2);
    assert_eq!(std::fs::read(f.host("log.bin")).unwrap(), b"abcXY");
    // Truncate and mkdir.
    let fdw = f.open("/dev_hdd1/keep.bin", O_RDWR).unwrap();
    let mut c = mk(&[fdw.into(), 2]);
    ftruncate(&mut c);
    assert_eq!(rc(&c), 0);
    assert_eq!(f.size(fdw), 2);
    f.put(PATH2, "/dev_hdd1/a/b/c/");
    mkdir(&mut mk(&[PATH2.into()]));
    assert!(f.host("a/b/c").is_dir());
}

/// The size is the guest's own 64-bit number: every page of it was touched before it was cut to
/// what guest memory holds. And the log read four bytes of a buffer that may have none.
#[test]
fn a_transfer_ends_where_guest_memory_does() {
    let mut f = fixture("edge");
    let end = MEM as u32;
    let fd = f
        .open("/dev_hdd1/edge.bin", O_RDWR | O_CREAT | O_TRUNC)
        .unwrap();
    f.mem[MEM - 2..].copy_from_slice(b"hi");
    let mut c = mk(&[fd.into(), (end - 2).into(), u64::MAX, NP.into()]);
    write(&mut c);
    assert_eq!((rc(&c), f.rd64(NP)), (0, 2));
    assert_eq!(f.seek(fd, 0, 0), Ok(0));
    assert_eq!(f.read(fd, end - 1, 8), (0, 1));
    assert_eq!(f.mem[MEM - 1], b'h');
    assert_eq!(f.read(fd, u32::MAX, 0), (0, 0));
}

/// Nothing is ever outstanding: a title told that its cancel was accepted waits for the
/// cancelled request's callback.
#[test]
fn an_aio_cancel_finds_nothing() {
    let _f = fixture("cancel");
    register_all();
    let regs = stand_in::REGISTERED.lock().unwrap().clone();
    let cancel = regs.iter().rfind(|r| r.0 == 0x7F13_FC8C).unwrap().2;
    let mut c = mk(&[1]);
    // SAFETY: a registered handler with a live context.
    unsafe { cancel(&raw mut c) };
    assert_eq!(rc(&c), 0x8001_0006);
}

#[test]
fn firmware_comes_from_the_first_folder_that_has_it() {
    let f = fixture("flash");
    for name in ["a/both", "b/both", "b/only"] {
        let p = f.host(name);
        std::fs::create_dir_all(p.parent().unwrap()).unwrap();
        std::fs::write(p, b"x").unwrap();
    }
    let at = |n: &str| f.host(n).to_str().unwrap().to_owned();
    let split = if cfg!(windows) { ";" } else { ":" };
    // An empty entry is not the root of the file system.
    let roots = ["", &at("a"), "", &at("b")].join(split);
    let find = |file| path::dev_flash_path(&roots, file);
    assert_eq!(find("both"), at("a/both"));
    assert_eq!(find("only"), at("b/only"));
    assert_eq!(find("none"), at("a/none"));
}

#[test]
fn rename_moves_a_file_to_a_folder_not_there_yet() {
    let mut f = fixture("rename");
    std::fs::write(f.host("new.tmp"), b"data").unwrap();
    f.put(PATH, "/dev_hdd1/new.tmp");
    f.put(PATH2, "/dev_hdd1/game/USRDIR/file");
    let call = |a: u32, b: u32| {
        let mut c = mk(&[a.into(), b.into()]);
        rename(&mut c);
        rc(&c)
    };
    assert_eq!(call(PATH, PATH2), 0);
    assert_eq!(std::fs::read(f.host("game/USRDIR/file")).unwrap(), b"data");
    assert!(!f.host("new.tmp").exists());
    assert_eq!(call(PATH, PATH2), ENOENT.cast_unsigned());
    assert_eq!((call(0, PATH2), call(PATH, 0)), (EFAULT, EFAULT));
    assert_eq!(std::fs::read(f.host("game/USRDIR/file")).unwrap(), b"data");
}

#[test]
fn guest_paths_map_to_the_root() {
    let f = fixture("paths");
    // Host paths have forward slashes, on Windows too.
    let root = f.dir.to_str().unwrap().replace('\\', "/");
    for (g, want) in [
        (
            "/dev_bdvd/PS3_GAME/USRDIR/x.psarc",
            "PS3_GAME/USRDIR/x.psarc",
        ),
        ("/app_home/a", "a"),
        ("/dev_usb000/b", "b"),
        ("/dev_bdvd", ""),
        ("/host_root", ""),
        ("/other/c", "other/c"),
    ] {
        assert_eq!(host_path(g), format!("{root}/{want}"), "{g}");
    }
    assert_eq!(
        host_path("/dev_hdd0\\x\\y").replace('\\', "/"),
        format!("{root}/x/y")
    );
    assert!(
        path::cut("ab\u{e9}".into(), 4) == "ab",
        "cut on a character boundary"
    );
}

/// A synthetic archive: the manifest names a dialogue table and a stored dialogue stream; the
/// index finds the stream's span and reads the table, and a header read inside the span finds
/// its line.
#[test]
fn psarc_index_and_dialogue_lines() {
    let f = fixture("psarc");
    // The dialogue table: IGHW with names, map and lines sections.
    let mut t = vec![0u8; 0x400];
    t[..4].copy_from_slice(b"IGHW");
    t[8..12].copy_from_slice(&3u32.to_be_bytes());
    for (i, (id, off, size)) in [
        (0x21200u32, 0x100u32, 128u32),
        (0x21300, 0x200, 0),
        (0x21100, 0x300, 0),
    ]
    .into_iter()
    .enumerate()
    {
        let s = 0x20 + i * 16;
        t[s..s + 4].copy_from_slice(&id.to_be_bytes());
        t[s + 4..s + 8].copy_from_slice(&off.to_be_bytes());
        t[s + 12..s + 16].copy_from_slice(&size.to_be_bytes());
    }
    t[0x100..0x100 + 22].copy_from_slice(b"ss1_qwar_hello_r.us\0\0\0");
    t[0x140..0x140 + 17].copy_from_slice(b"gen_ratc_line1.us");
    t[0x200..0x204].copy_from_slice(&2u32.to_be_bytes());
    t[0x210..0x214].copy_from_slice(&0x0001_0000u32.to_be_bytes());
    t[0x214..0x218].copy_from_slice(&0x0001_0001u32.to_be_bytes());
    t[0x304..0x308].copy_from_slice(&2u32.to_be_bytes());
    t[0x380..0x384].copy_from_slice(&0x390u32.to_be_bytes());
    t[0x390..0x394].copy_from_slice(&0u32.to_be_bytes());
    t[0x394..0x398].copy_from_slice(&0x1000u32.to_be_bytes());
    let manifest = b"/built/levels/space_sector_1/resident_dialogue.us.dat\n/built/levels/space_sector_1/streaming_dialogue.us.dat";
    let stream_len = 0x2000u64;
    let block = 0x1_0000u32;
    let (ent, n) = (30u32, 3u32);
    let toc_len = 32 + n * ent + 3 * 2;
    let mut a = vec![0u8; toc_len as usize];
    a[..4].copy_from_slice(b"PSAR");
    a[12..16].copy_from_slice(&toc_len.to_be_bytes());
    a[16..20].copy_from_slice(&ent.to_be_bytes());
    a[20..24].copy_from_slice(&n.to_be_bytes());
    a[24..28].copy_from_slice(&block.to_be_bytes());
    let put_entry = |a: &mut Vec<u8>, i: usize, idx: u32, len: u64, off: u64| {
        let e = 32 + i * ent as usize;
        a[e + 16..e + 20].copy_from_slice(&idx.to_be_bytes());
        a[e + 20..e + 25].copy_from_slice(&len.to_be_bytes()[3..]);
        a[e + 25..e + 30].copy_from_slice(&off.to_be_bytes()[3..]);
    };
    // Entry 0 (manifest) and 1 (table) stored; their block sizes are their lengths.
    let zt = 32 + (n * ent) as usize;
    let man_off = a.len() as u64;
    put_entry(&mut a, 0, 0, manifest.len() as u64, man_off);
    a[zt..zt + 2].copy_from_slice(&(manifest.len() as u16).to_be_bytes());
    let mut body = manifest.to_vec();
    let table_off = man_off + body.len() as u64;
    put_entry(&mut a, 1, 1, t.len() as u64, table_off);
    a[zt + 2..zt + 4].copy_from_slice(&(t.len() as u16).to_be_bytes());
    body.extend_from_slice(&t);
    let stream_off = man_off + body.len() as u64;
    put_entry(&mut a, 2, 2, stream_len, stream_off);
    a[zt + 4..zt + 6].copy_from_slice(&(stream_len as u16).to_be_bytes());
    body.resize(body.len() + stream_len as usize, 0);
    a.extend_from_slice(&body);
    std::fs::write(f.host("level.psarc"), &a).unwrap();
    let s = Stream::new(std::fs::File::open(f.host("level.psarc")).unwrap(), false);
    let spans = dualsense::psarc_index("level.psarc", &s);
    assert_eq!(spans.len(), 1);
    let sp = &spans[0];
    assert_eq!(
        (sp.lo, sp.hi, sp.kind, sp.space, sp.raw),
        (stream_off, stream_off + stream_len, 2, 1, true)
    );
    assert_eq!(sp.key, "/built/levels/space_sector_1|us");
    // The same file is read once, a changed or rewritten one again.
    let path = f.host("level.psarc").to_str().unwrap().to_owned();
    let index = |path: &str| {
        let s = Stream::new(std::fs::File::open(path).unwrap(), false);
        dualsense::psarc_index_once("level.psarc", path, &s)
    };
    let first = index(&path);
    assert_eq!(first.len(), 1);
    assert!(Arc::ptr_eq(&first, &index(&path)));
    dualsense::psarc_forget(&path);
    let again = index(&path);
    assert!(!Arc::ptr_eq(&first, &again));
    std::fs::write(&path, &a[..a.len() - 1]).unwrap();
    assert!(!Arc::ptr_eq(&again, &index(&path)));
    // The first line starts at 0: a radio call ("_r") in space goes to the controller.
    let (cat, line, next) = dualsense::dlg_category(&sp.key, 0x10, 1);
    assert_eq!(
        (cat, line.as_str(), next),
        (2, "ss1_qwar_hello_r.us", 0x1000)
    );
    // Ratchet stays on the TV.
    let (cat, line, _) = dualsense::dlg_category(&sp.key, 0x1000, 1);
    assert_eq!((cat, line.as_str()), (0, "gen_ratc_line1.us"));
    assert_eq!(
        dualsense::dlg_key("/x/built/levels/a/streaming_dialogue.fr.dat"),
        "/built/levels/a|fr"
    );
    assert_eq!(dualsense::dlg_key("/x/built/levels/a/other.dat"), "");
}

/// The level is the one whose streams open, not the one whose archive is read ahead.
#[test]
fn the_level_hook_hears_the_level_being_played() {
    static HEARD: Mutex<Vec<String>> = Mutex::new(Vec::new());
    unsafe extern "C" fn hook(p: *const std::ffi::c_char) {
        // SAFETY: the hook's contract.
        let p = unsafe { std::ffi::CStr::from_ptr(p) };
        lock(&HEARD).push(p.to_str().unwrap().to_owned());
    }
    let mut f = fixture("level");
    ffi::ppu_fs_on_level_open(Some(hook));
    let at = |level: &str, file: &str| format!("/dev_hdd1/packed/levels/{level}/{file}.psarc");
    for (level, file) in [
        ("zolar_forest", "level_cached"),
        ("zolar_forest", "level_uncached"),
        ("space_sector_1", "level_cached"),
    ] {
        let p = f.host(&format!("packed/levels/{level}/{file}.psarc"));
        std::fs::create_dir_all(p.parent().unwrap()).unwrap();
        std::fs::write(p, b"x").unwrap();
        f.open(&at(level, file), O_RDONLY).unwrap();
    }
    assert_eq!(*lock(&HEARD), [at("zolar_forest", "level_uncached")]);
}

/// Reads smaller than the read-ahead and larger ones, interleaved with seeks, return the
/// file's bytes.
#[test]
fn small_and_large_reads_agree() {
    let mut f = fixture("readahead");
    let data: Vec<u8> = (0..100_000u32).map(|i| (i * 31 % 251) as u8).collect();
    std::fs::write(f.host("r.bin"), &data).unwrap();
    let fd = f.open("/dev_hdd1/r.bin", O_RDONLY).unwrap();
    let mut pos = 0usize;
    for (i, want) in [3usize, 100, 4096, 5000, 1, 70_000, 9, 50_000]
        .into_iter()
        .enumerate()
    {
        if i == 4 {
            pos = 99_990;
            assert_eq!(f.seek(fd, pos as i64, 0), Ok(pos as u64));
        }
        let (r, n) = f.read(fd, RBUF, want as u64);
        let n = n as usize;
        assert_eq!(r, 0);
        assert_eq!(n, want.min(data.len() - pos));
        assert_eq!(
            &f.mem[RBUF as usize..RBUF as usize + n],
            &data[pos..pos + n]
        );
        pos += n;
    }
}

/// Parity with the C: `PH_FS_PARITY=<root>|<script>|<out>` runs a command script over real
/// files under `<root>` and writes the transcript the C harness (round 6's `ppu_fs.cpp` with
/// the same driver) prints, for a diff.
#[test]
#[ignore = "needs PH_FS_PARITY and a game folder"]
#[allow(
    clippy::too_many_lines,
    reason = "one command per arm, as the C driver"
)]
fn parity() {
    const AIO: u32 = 0x900;
    const ENTS: u32 = 0x10000;
    const BIG: u32 = 0x10_0000;
    let spec = std::env::var("PH_FS_PARITY").expect("PH_FS_PARITY=<root>|<script>|<out>");
    let mut it = spec.split('|');
    let (root, script, out) = (it.next().unwrap(), it.next().unwrap(), it.next().unwrap());
    let mut f = fixture("parity");
    let root_c = std::ffi::CString::new(root).unwrap();
    // SAFETY: serial; leaked.
    unsafe { ffi::ppu_vfs_root = Box::leak(root_c.into_boxed_c_str()).as_ptr() };
    let fnv = |m: &[u8], a: u32, n: u64| {
        m[a as usize..a as usize + n as usize]
            .iter()
            .fold(0xcbf2_9ce4_8422_2325u64, |h, &b| {
                (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3)
            })
    };
    let mut t = String::new();
    use std::fmt::Write as _;
    for line in std::fs::read_to_string(script).unwrap().lines() {
        let w: Vec<&str> = line.split_whitespace().collect();
        let Some(&cmd) = w.first() else { continue };
        let num = |i: usize| w[i].parse::<i64>().unwrap();
        match cmd {
            "stat" => {
                f.put(PATH, w[1]);
                let mut c = mk(&[PATH.into(), STATB.into()]);
                stat(&mut c);
                if rc(&c) == 0 {
                    writeln!(
                        t,
                        "stat {} rc=0 mode={:08X} size={} mt={}",
                        w[1],
                        f.rd32(STATB),
                        f.rd64(STATB + 0x24),
                        f.rd64(STATB + 0x14)
                    )
                    .unwrap();
                } else {
                    writeln!(t, "stat {} rc={:08X}", w[1], rc(&c)).unwrap();
                }
            }
            "dir" | "ents" => {
                f.put(PATH, w[1]);
                let mut c = mk(&[PATH.into(), FDP.into()]);
                opendir(&mut c);
                writeln!(t, "{cmd} {} rc={:08X}", w[1], rc(&c)).unwrap();
                if rc(&c) != 0 {
                    continue;
                }
                let fd = f.rd32(FDP);
                let mut lines = Vec::new();
                let cstr = |m: &[u8], a: usize| {
                    String::from_utf8_lossy(&m[a..a + m[a..].iter().position(|&b| b == 0).unwrap()])
                        .into_owned()
                };
                loop {
                    if cmd == "dir" {
                        f.mem[DENT as usize..DENT as usize + 0x102].fill(0);
                        let mut c = mk(&[fd.into(), DENT.into(), NP.into()]);
                        readdir(&mut c);
                        if rc(&c) != 0 || f.rd64(NP) == 0 {
                            break;
                        }
                        lines.push(format!(
                            "  {} {}",
                            cstr(f.mem, DENT as usize + 2),
                            f.mem[DENT as usize]
                        ));
                    } else {
                        let mut c = mk(&[fd.into(), ENTS.into(), 312 * 8, NP.into()]);
                        get_directory_entries(&mut c);
                        let n = f.rd32(NP);
                        if rc(&c) != 0 {
                            lines.push(format!("  rc={:08X}", rc(&c)));
                        }
                        if n == 0 {
                            break;
                        }
                        for i in 0..n {
                            let e = ENTS + i * 312;
                            lines.push(format!(
                                "  {} {} mode={:08X} size={} mt={}",
                                cstr(f.mem, e as usize + 54),
                                f.mem[e as usize + 52],
                                f.rd32(e),
                                f.rd64(e + 0x24),
                                f.rd64(e + 0x14)
                            ));
                        }
                    }
                }
                lines.sort();
                for l in lines {
                    writeln!(t, "{l}").unwrap();
                }
                closedir(&mut mk(&[fd.into()]));
            }
            "open" => {
                f.put(PATH, w[1]);
                let mut c = mk(&[PATH.into(), num(2).cast_unsigned(), FDP.into()]);
                open(&mut c);
                let fd = if rc(&c) == 0 { f.rd32(FDP) } else { 0 };
                writeln!(t, "open {} {} rc={:08X} fd={fd}", w[1], num(2), rc(&c)).unwrap();
            }
            "fstat" => {
                let mut c = mk(&[num(1).cast_unsigned(), STATB.into()]);
                fstat(&mut c);
                writeln!(
                    t,
                    "fstat {} rc={:08X} size={} mt={}",
                    num(1),
                    rc(&c),
                    f.rd64(STATB + 0x24),
                    f.rd64(STATB + 0x14)
                )
                .unwrap();
            }
            "seek" => {
                host::write64(POSP, 0xDEAD);
                let mut c = mk(&[
                    num(1).cast_unsigned(),
                    num(2).cast_unsigned(),
                    num(3).cast_unsigned(),
                    POSP.into(),
                ]);
                lseek(&mut c);
                writeln!(
                    t,
                    "seek {} {} {} rc={:08X} pos={}",
                    num(1),
                    num(2),
                    num(3),
                    rc(&c),
                    f.rd64(POSP)
                )
                .unwrap();
            }
            "read" => {
                host::write64(NP, 0xDEAD);
                let mut c = mk(&[
                    num(1).cast_unsigned(),
                    BIG.into(),
                    num(2).cast_unsigned(),
                    NP.into(),
                ]);
                read(&mut c);
                let n = f.rd64(NP);
                let h = fnv(f.mem, BIG, if n == 0xDEAD { 0 } else { n });
                writeln!(
                    t,
                    "read {} {} rc={:08X} got={n} h={h:016X}",
                    num(1),
                    num(2),
                    rc(&c)
                )
                .unwrap();
            }
            "aio" => {
                let (fd, off, len) = (num(1), num(2).cast_unsigned(), num(3).cast_unsigned());
                host::write32(AIO, fd as u32);
                host::write64(AIO + 8, off);
                host::write32(AIO + 0x10, BIG);
                host::write64(AIO + 0x18, len);
                f.mem[BIG as usize..BIG as usize + len as usize].fill(0);
                let mut c = mk(&[AIO.into()]);
                aio_read(&mut c);
                writeln!(
                    t,
                    "aio {fd} {off} {len} rc={:08X} h={:016X}",
                    rc(&c),
                    fnv(f.mem, BIG, len)
                )
                .unwrap();
            }
            "close" => {
                let mut c = mk(&[num(1).cast_unsigned()]);
                close(&mut c);
                writeln!(t, "close {} rc={:08X}", num(1), rc(&c)).unwrap();
            }
            _ => {}
        }
    }
    std::fs::write(out, t).unwrap();
}

#[test]
fn encrypted_sdata_is_refused_and_plain_files_open() {
    let f = fixture("sdata");
    std::fs::create_dir_all(f.dir.join("dev_hdd1")).unwrap();
    for (name, data) in [("a.sdat", &b"NPD\0rest"[..]), ("b.sdat", b"plain")] {
        std::fs::write(host_path(&format!("/dev_hdd1/{name}")), data).unwrap();
    }
    for (name, want) in [("a", 0x8001_0029), ("b", 0), ("c", 0x8001_0006)] {
        f.mem[PATH as usize..][..32].fill(0);
        let path = format!("/dev_hdd1/{name}.sdat");
        f.mem[PATH as usize..][..path.len()].copy_from_slice(path.as_bytes());
        let mut c = mk(&[PATH.into(), 0, FDP.into(), 0, 0]);
        sdata_open(&mut c);
        assert_eq!(rc(&c), want, "{name}");
    }
}

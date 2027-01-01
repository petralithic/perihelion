//! lv2's file calls on real files in a scratch folder: what the C's own test checked
//! (`tests/syscalls/test_sys_fs.c`), each fault the port fixed, and what is left of a save when a
//! write is cut short.

use super::*;
use crate::ppu::fs::syscalls::call;
use std::fs;

const WCT: u32 = O_WRONLY | O_CREAT | O_TRUNC;

impl Fixture {
    /// Call `num` on `/dev_hdd1/<name>` with `more` after the path.
    fn on(&mut self, num: u32, name: &str, more: &[u64]) -> u32 {
        self.put(PATH, &format!("/dev_hdd1/{name}"));
        call(num, &mut mk(&[&[PATH.into()], more].concat()))
    }
    fn sys_open(&mut self, name: &str, flags: u32) -> Result<u32, i32> {
        match self.on(801, name, &[flags.into(), FDP.into()]) {
            0 => Ok(self.rd32(FDP)),
            e => Err(e.cast_signed()),
        }
    }
    /// 803: the answer and the count.
    fn sys_write(&mut self, fd: u32, data: &[u8]) -> (i32, u64) {
        self.mem[BUF as usize..BUF as usize + data.len()].copy_from_slice(data);
        self.mem[NP as usize..NP as usize + 8].fill(0xEE);
        let mut c = mk(&[fd.into(), BUF.into(), data.len() as u64, NP.into()]);
        (call(803, &mut c).cast_signed(), self.rd64(NP))
    }
    fn move_to(&mut self, from: &str, to: &str, num: u32) -> i32 {
        self.put(PATH2, &format!("/dev_hdd1/{to}"));
        self.on(num, from, &[PATH2.into()]).cast_signed()
    }
}

fn fd_call(num: u32, fd: u32, more: &[u64]) -> i32 {
    call(num, &mut mk(&[&[fd.into()], more].concat())).cast_signed()
}

/// The library's own two calls said it had worked.
#[test]
fn a_close_of_nothing_is_an_error() {
    let mut f = fixture("close-bad-fd");
    let fd = f.sys_open("a", WCT).unwrap();
    let said = |close: fn(&mut Ctx), fd: u32| {
        let mut c = mk(&[fd.into()]);
        close(&mut c);
        c.gpr[3] as i32
    };
    // Nor is a file closed as a folder.
    assert_eq!(said(closedir, fd), EBADF);
    assert_eq!((said(close, fd), said(close, fd)), (0, EBADF));
    for bad in [0, 2, 256, u32::MAX] {
        assert_eq!(
            (said(close, bad), said(closedir, bad)),
            (EBADF, EBADF),
            "{bad}"
        );
    }
}

#[test]
fn a_write_that_went_nowhere_is_an_error() {
    let mut f = fixture("sys-bad-fd");
    let fd = f.sys_open("a", WCT).unwrap();
    assert_eq!(fd_call(804, fd, &[]), 0);
    for bad in [fd, 0, 2, 200, 256, 5000, u32::MAX] {
        // Both were a success, the write one of its whole size.
        assert_eq!(f.sys_write(bad, b"save"), (EBADF, 0), "{bad}");
        assert_eq!(fd_call(818, bad, &[0, 0, POSP.into()]), EBADF, "{bad}");
        for num in [802, 804, 806, 807, 809, 817, 820, 832] {
            assert_eq!(fd_call(num, bad, &[0, 0, 0]), EBADF, "{num} {bad}");
        }
    }
    // A file open for reading doesn't take a write, nor one for writing a read.
    let fd = f.sys_open("a", O_RDONLY).unwrap();
    assert_eq!(f.sys_write(fd, b"save"), (EBADF, 0));
    let fd = f.sys_open("a", O_WRONLY).unwrap();
    assert_eq!(fd_call(802, fd, &[RBUF.into(), 4, NP.into()]), EBADF);
}

#[test]
fn opens_do_what_their_flags_say() {
    let mut f = fixture("sys-open");
    let fd = f.sys_open("a", O_WRONLY | O_CREAT).unwrap();
    assert_eq!(f.sys_write(fd, b"hello"), (0, 5));
    // O_CREAT keeps a file that is there, O_EXCL refuses it.
    f.sys_open("a", O_WRONLY | O_CREAT).unwrap();
    assert_eq!(f.sys_open("a", O_WRONLY | O_CREAT | O_EXCL), Err(EEXIST));
    let fd = f.sys_open("a", O_WRONLY | O_CREAT | O_APPEND).unwrap();
    assert_eq!(f.sys_write(fd, b"!!"), (0, 2));
    assert_eq!(fs::read(f.host("a")).unwrap(), b"hello!!");
    // None of these made a file before, or only the last two did not.
    for flags in [O_RDONLY, O_WRONLY, O_TRUNC | O_WRONLY, O_APPEND] {
        assert_eq!(f.sys_open("none", flags), Err(ENOENT), "{flags:#o}");
        assert!(!f.host("none").exists(), "{flags:#o}");
    }
    // A folder is one on every host; it opened as an empty file off Windows.
    fs::create_dir(f.host("d")).unwrap();
    assert_eq!(f.sys_open("d", O_RDONLY), Err(EISDIR));
    f.sys_open("a", O_WRONLY | O_TRUNC).unwrap();
    assert_eq!(fs::read(f.host("a")).unwrap(), b"");
}

/// With no descriptor left, the file had been emptied by the time the call failed.
#[test]
fn an_open_that_fails_leaves_the_file_alone() {
    let mut f = fixture("sys-full");
    fs::write(f.host("save"), b"precious").unwrap();
    let mut n = 0;
    let last = loop {
        match f.sys_open("save", O_RDONLY) {
            Ok(_) => n += 1,
            Err(e) => break e,
        }
    };
    assert_eq!((last, n), (EMFILE, FS_MAX - 3));
    assert_eq!(f.sys_open("save", WCT), Err(EMFILE));
    assert_eq!(f.sys_open("new", WCT), Err(EMFILE));
    assert_eq!(fs::read(f.host("save")).unwrap(), b"precious");
    assert!(!f.host("new").exists());
    // A failed open gives its descriptor back.
    assert_eq!(fd_call(804, 9, &[]), 0);
    assert_eq!(f.sys_open("none", O_RDONLY), Err(ENOENT));
    assert_eq!(f.sys_open("save", O_RDONLY), Ok(9));
}

#[test]
fn descriptors_are_the_same_as_cellfs() {
    let mut f = fixture("sys-shared");
    let fd = f.open("/dev_hdd1/a", WCT).unwrap();
    assert_eq!(f.sys_write(fd, b"abc"), (0, 3));
    assert_eq!(fd_call(820, fd, &[]), 0);
    assert_eq!((f.size(fd), fd_call(807, fd, &[])), (3, EBADF));
    assert_eq!(fd_call(804, fd, &[]), 0);
}

#[test]
fn folders_are_made_listed_and_removed() {
    let mut f = fixture("sys-dirs");
    let e = |c: i32| c.cast_unsigned();
    assert_eq!(f.on(811, "d", &[0o755]), 0);
    assert_eq!(f.on(811, "d", &[0o755]), e(EEXIST));
    assert_eq!(f.on(811, "no/d", &[0o755]), e(ENOENT));
    fs::write(f.host("d/a"), b"x").unwrap();
    assert_eq!(f.on(811, "d/a", &[0o755]), e(EEXIST));
    assert_eq!(f.on(813, "d", &[]), e(ENOTEMPTY));
    assert_eq!(f.on(813, "d/a", &[]), e(ENOTDIR));
    assert_eq!(f.on(814, "d", &[]), e(EISDIR));
    fs::create_dir(f.host("d/sub")).unwrap();
    #[cfg(unix)]
    std::os::unix::fs::symlink(f.host("d/sub"), f.host("d/link")).unwrap();
    assert_eq!(f.on(805, "d", &[FDP.into()]), 0);
    let fd = f.rd32(FDP);
    let mut seen = Vec::new();
    loop {
        assert_eq!(fd_call(806, fd, &[DENT.into(), NP.into()]), 0);
        if f.rd64(NP) == 0 {
            break;
        }
        assert_eq!(f.rd64(NP), 0x102);
        let d = &f.mem[DENT as usize..];
        let name = String::from_utf8(d[2..2 + usize::from(d[1])].to_vec()).unwrap();
        seen.push((name, d[0]));
    }
    seen.sort();
    // The launcher makes the game folder of links: one to a folder is a folder.
    let mut want = vec![(".", TYPE_DIR), ("..", TYPE_DIR), ("a", TYPE_REG)];
    if cfg!(unix) {
        want.push(("link", TYPE_DIR));
    }
    want.push(("sub", TYPE_DIR));
    let seen: Vec<_> = seen.iter().map(|(n, t)| (n.as_str(), *t)).collect();
    assert_eq!(seen, want);
    assert_eq!((fd_call(807, fd, &[]), fd_call(807, fd, &[])), (0, EBADF));
    assert_eq!(f.on(814, "d/a", &[]), 0);
    assert_eq!(f.on(814, "d/a", &[]), e(ENOENT));
    assert_eq!(f.on(813, "d/sub", &[]), 0);
    assert_eq!(f.on(813, "d/sub", &[]), e(ENOENT));
}

/// An empty cache or saves folder went with the title's clean-up, and every later write failed.
#[test]
fn a_mount_is_never_removed_or_moved() {
    let mut f = fixture("sys-mount");
    for name in ["", "x/..", "../dev_hdd0/home"] {
        assert_eq!(f.on(813, name, &[]).cast_signed(), EBUSY, "{name}");
        assert_eq!(f.move_to(name, "b", 812), EBUSY, "{name}");
    }
    assert!(f.dir.exists());
}

/// The five calls that had no handler: each answered a success that hadn't happened.
#[test]
fn the_calls_that_were_not_there() {
    let mut f = fixture("sys-new");
    let e = |c: i32| c.cast_unsigned();
    fs::write(f.host("a"), b"0123456789").unwrap();
    // 810: the file is still there once its first name is gone.
    assert_eq!(f.move_to("a", "b", 810), 0);
    assert_eq!(f.move_to("a", "b", 810), EEXIST);
    assert_eq!(f.move_to("none", "c", 810), ENOENT);
    assert_eq!(f.on(814, "a", &[]), 0);
    assert_eq!(fs::read(f.host("b")).unwrap(), b"0123456789");
    // 831
    assert_eq!(f.on(831, "b", &[4]), 0);
    assert_eq!(fs::read(f.host("b")).unwrap(), b"0123");
    assert_eq!(f.on(831, "b", &[6]), 0);
    assert_eq!(fs::read(f.host("b")).unwrap(), b"0123\0\0");
    assert_eq!(f.on(831, "b", &[u64::MAX]), e(EINVAL));
    assert_eq!(f.on(831, "none", &[4]), e(ENOENT));
    assert!(!f.host("none").exists());
    // 815, and what 808 says after it.
    f.mem[0x700..0x708].copy_from_slice(&1_000_000_000i64.to_be_bytes());
    f.mem[0x708..0x710].copy_from_slice(&1_100_000_000i64.to_be_bytes());
    assert_eq!(f.on(815, "b", &[0x700]), 0);
    assert_eq!(f.on(808, "b", &[STATB.into()]), 0);
    let times = (f.rd64(STATB + 0xC), f.rd64(STATB + 0x14));
    assert_eq!(times, (1_000_000_000, 1_100_000_000));
    assert_eq!(f.on(815, "b", &[0]), EFAULT);
    assert_eq!(f.on(815, "none", &[0x700]), e(ENOENT));
    // 834: the title may still write its file afterwards.
    assert_eq!(f.on(834, "b", &[0o400]), 0);
    assert!(f.sys_open("b", O_WRONLY).is_ok());
    assert_eq!(f.on(834, "none", &[0o400]), e(ENOENT));
    // 817
    let fd = f.sys_open("b", O_RDONLY).unwrap();
    assert_eq!(fd_call(817, fd, &[3, 0, 0]), ENOSYS);
}

/// 1,100 bytes of path were cut to 1,023 and so were another file's.
#[test]
fn a_path_too_long_is_refused_not_cut() {
    let mut f = fixture("sys-long");
    f.mem[0x8000..0x8800].fill(b'a');
    f.mem[0x8000] = b'/';
    f.mem[0x8000 + GUEST_MAX] = 0;
    let too_long = ENAMETOOLONG.cast_unsigned();
    for num in [801, 805, 808, 810, 811, 812, 813, 814, 815, 831, 834] {
        let mut c = mk(&[0x8000, 0x8000, FDP.into()]);
        assert_eq!(call(num, &mut c), too_long, "{num}");
    }
    // A long one that is allowed, with spaces and accents.
    let folder = "Jeux vidéo (été) ".repeat(6);
    let mut deep = String::new();
    for _ in 0..4 {
        deep += &folder;
        deep += "x/";
        assert_eq!(f.on(811, &deep, &[0]), 0);
    }
    let name = format!("{deep}save");
    let fd = f.sys_open(&name, WCT).unwrap();
    assert_eq!(f.sys_write(fd, b"s"), (0, 1));
    assert_eq!(fs::read(f.host(&name)).unwrap(), b"s");
}

#[test]
fn a_rename_puts_the_data_on_the_disk_before_the_name() {
    let mut f = fixture("sys-rename");
    fs::write(f.host("old"), b"old").unwrap();
    fs::write(f.host("new"), b"new").unwrap();
    crate::durable::steps();
    assert_eq!(f.move_to("new", "old", 812), 0);
    assert_eq!(crate::durable::steps()[..2], ["flush", "rename"]);
    assert_eq!(fs::read(f.host("old")).unwrap(), b"new");
    assert_eq!(f.move_to("new", "old", 812), ENOENT);
    assert_eq!(f.move_to("old", "no/such", 812), ENOENT);
    fs::create_dir_all(f.host("full/x")).unwrap();
    fs::create_dir(f.host("dir")).unwrap();
    assert_eq!(f.move_to("dir", "full", 812), ENOTEMPTY);
    assert_eq!(fs::read(f.host("old")).unwrap(), b"new");
}

/// The C's stream kept what it had read, and that it had met the end, whatever another descriptor
/// had written since.
#[test]
fn a_read_sees_what_another_descriptor_wrote() {
    let mut f = fixture("sys-two");
    let w = f.sys_open("a", WCT).unwrap();
    assert_eq!(f.sys_write(w, b"one two"), (0, 7));
    let r = f.sys_open("a", O_RDONLY).unwrap();
    let read = |f: &Fixture, n: u64| {
        assert_eq!(fd_call(802, r, &[RBUF.into(), n, NP.into()]), 0);
        f.mem[RBUF as usize..RBUF as usize + f.rd64(NP) as usize].to_vec()
    };
    assert_eq!(read(&f, 3), b"one");
    assert_eq!(fd_call(818, w, &[4, 0, 0]), 0);
    assert_eq!(f.sys_write(w, b"six"), (0, 3));
    assert_eq!(read(&f, 9), b" six");
    assert_eq!(read(&f, 9), b"");
    assert_eq!(f.sys_write(w, b"!"), (0, 1));
    assert_eq!(read(&f, 9), b"!");
    // Nothing to write moves nothing, in append mode too.
    let a = f.sys_open("a", O_WRONLY | O_APPEND).unwrap();
    assert_eq!(f.sys_write(a, b""), (0, 0));
    assert_eq!(fd_call(818, a, &[0, 1, POSP.into()]), 0);
    assert_eq!(f.rd64(POSP), 0);
}

/// Another thread reads a descriptor while this one closes it and opens the next. The C closed the
/// stream under the read.
#[test]
fn a_close_never_takes_the_file_from_a_read() {
    let mut f = fixture("sys-race");
    fs::write(f.host("a"), vec![7u8; 1 << 16]).unwrap();
    // The number open now, or just closed.
    let now = std::sync::atomic::AtomicU32::new(f.sys_open("a", O_RDONLY).unwrap());
    let stop = std::sync::atomic::AtomicBool::new(false);
    std::thread::scope(|s| {
        for t in 0..3u32 {
            let (stop, now) = (&stop, &now);
            s.spawn(move || {
                while !stop.load(SeqCst) {
                    let (buf, n) = (0x10_0000 + t * 0x2_0000, 0xA00 + t * 16);
                    let fd = now.load(SeqCst);
                    let rc = fd_call(802, fd, &[buf.into(), 1 << 16, n.into()]);
                    assert!(rc == 0 || rc == EBADF, "{rc:#X}");
                    fd_call(818, fd, &[0, 0, 0]);
                }
            });
        }
        for _ in 0..3000 {
            assert_eq!(fd_call(804, now.load(SeqCst), &[]), 0);
            now.store(f.sys_open("a", O_RDONLY).unwrap(), SeqCst);
        }
        stop.store(true, SeqCst);
    });
}

// ---- a save cut short ----

#[cfg(unix)]
const OLD: usize = 40_000;
#[cfg(unix)]
const STEPS: u32 = 12;

/// Saves as a careful title does: a new file, written in pieces, flushed, closed and moved over
/// the old one. Stops the whole process, as a kill or a crash would, after `stop` calls. True once
/// the title was told that all of it worked.
#[cfg(unix)]
fn save(f: &mut Fixture, stop: u32) -> bool {
    let mut left = stop;
    let mut step = || {
        if left == 0 {
            // SAFETY: ends this process, with nothing run on the way out.
            unsafe { libc::kill(libc::getpid(), libc::SIGKILL) };
            // Another thread can take the signal, so this one could still make the call.
            loop {
                std::thread::park();
            }
        }
        left -= 1;
    };
    step();
    let Ok(fd) = f.sys_open("save.new", WCT) else {
        return false;
    };
    for i in 0..8u8 {
        step();
        let data = [i + 1; 10_000];
        let mut at = 0;
        while at < data.len() {
            // A C library's loop: what is left, until an error.
            let (rc, n) = f.sys_write(fd, &data[at..]);
            if rc != 0 || n == 0 {
                fd_call(804, fd, &[]);
                return false;
            }
            at += n as usize;
        }
    }
    step();
    if fd_call(820, fd, &[]) != 0 {
        return false;
    }
    step();
    if fd_call(804, fd, &[]) != 0 {
        return false;
    }
    step();
    f.move_to("save.new", "save", 812) == 0
}

/// The process the two tests below start.
#[cfg(unix)]
#[test]
#[ignore = "started by the tests of a save cut short"]
fn child() {
    let spec = std::env::var("PH_FS_CHILD").expect("PH_FS_CHILD=<folder>|<stop>|<largest file>");
    let mut it = spec.split('|');
    let (dir, stop, most) = (it.next().unwrap(), it.next().unwrap(), it.next().unwrap());
    let mut f = fixture("sys-child");
    let root = std::ffi::CString::new(dir).unwrap();
    // SAFETY: one test in this process; leaked.
    unsafe { ffi::ppu_vfs_root = Box::leak(root.into_boxed_c_str()).as_ptr() };
    let most: u64 = most.parse().unwrap();
    if most != 0 {
        // SAFETY: this process's own limits. A write past it fails as one to a full disk does.
        unsafe {
            libc::signal(libc::SIGXFSZ, libc::SIG_IGN);
            let l = libc::rlimit {
                rlim_cur: most as libc::rlim_t,
                rlim_max: most as libc::rlim_t,
            };
            assert_eq!(libc::setrlimit(libc::RLIMIT_FSIZE, &raw const l), 0);
        }
    }
    let told = save(&mut f, stop.parse().unwrap());
    let _ = fs::remove_dir_all(&f.dir);
    std::process::exit(if told { 17 } else { 18 });
}

#[cfg(unix)]
fn run_child(dir: &std::path::Path, stop: u32, most: u64) -> Option<i32> {
    let mut child = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "ppu::fs::tests::syscalls::child", "--ignored"])
        .env("PH_FS_CHILD", format!("{}|{stop}|{most}", dir.display()))
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .spawn()
        .unwrap();
    let code = child.wait().unwrap().code();
    // Its fixture's own folder, which a killed process leaves.
    let own = format!("ph-fs-sys-child-{}", child.id());
    let _ = fs::remove_dir_all(std::env::temp_dir().join(own));
    code
}

#[cfg(unix)]
#[test]
fn a_save_cut_short_anywhere_leaves_the_old_one_or_the_new() {
    let f = fixture("sys-kill");
    let new: Vec<u8> = (1..=8u8).flat_map(|i| [i; 10_000]).collect();
    for stop in 0..=STEPS {
        let _ = fs::remove_file(f.host("save.new"));
        fs::write(f.host("save"), vec![0xAA; OLD]).unwrap();
        let code = run_child(&f.dir, stop, 0);
        // Killed before each of the twelve calls; the last run got through.
        assert_eq!(code, (stop == STEPS).then_some(17), "{stop}");
        let now = fs::read(f.host("save")).unwrap();
        if stop == STEPS {
            assert_eq!(now, new);
        } else {
            assert_eq!(now, vec![0xAA; OLD], "{stop}");
        }
    }
}

#[cfg(unix)]
#[test]
fn a_full_disk_is_an_error_and_the_old_save_stays() {
    let f = fixture("sys-nospace");
    // On a piece's edge, inside one (a short write), and before the first byte is in.
    for most in [1, 9_999, 20_000, 34_567, 79_999] {
        fs::write(f.host("save"), vec![0xAA; OLD]).unwrap();
        assert_eq!(run_child(&f.dir, 99, most), Some(18), "{most}");
        assert_eq!(fs::read(f.host("save")).unwrap(), vec![0xAA; OLD]);
        let part = fs::metadata(f.host("save.new")).unwrap().len();
        assert_eq!(part, most, "what fitted was written, and counted");
    }
    assert_eq!(run_child(&f.dir, 99, 80_000), Some(17));
}

/// `cellFsMkdir` said the folder was there whatever happened, and the title saved into nothing.
#[test]
fn a_folder_that_could_not_be_made_is_an_error() {
    let mut f = fixture("mkdir-fails");
    let mut mkdir = |name: &str| {
        f.put(PATH, &format!("/dev_hdd1/{name}"));
        let mut c = mk(&[PATH.into(), 0o755]);
        super::mkdir(&mut c);
        rc(&c).cast_signed()
    };
    assert_eq!(mkdir("a/b"), 0);
    assert_eq!(mkdir("a/b"), 0, "one that is there already is fine");
    fs::write(f.host("file"), b"x").unwrap();
    let mut mkdir = |name: &str| {
        f.put(PATH, &format!("/dev_hdd1/{name}"));
        let mut c = mk(&[PATH.into(), 0o755]);
        super::mkdir(&mut c);
        rc(&c).cast_signed()
    };
    assert_eq!(mkdir("file"), EEXIST);
    assert_ne!(mkdir("file/sub"), 0);
}

/// One entry that can't be looked at ended the listing, and hid the saves after it.
#[cfg(unix)]
#[test]
fn a_dangling_entry_does_not_end_a_listing() {
    let mut f = fixture("dangling");
    fs::create_dir(f.host("d")).unwrap();
    for n in ["a", "b", "c"] {
        std::os::unix::fs::symlink(f.host("gone"), f.host(&format!("d/link-{n}"))).unwrap();
        fs::write(f.host(&format!("d/save-{n}")), b"x").unwrap();
    }
    assert_eq!(f.on(805, "d", &[FDP.into()]), 0);
    let mut c = mk(&[f.rd32(FDP).into(), BUF.into(), 312 * 10, NP.into()]);
    super::get_directory_entries(&mut c);
    assert_eq!((rc(&c), f.rd32(NP)), (0, 5), "the three saves, . and ..");
}

/// A descriptor that was closed at once and promised to another open was taken back from it.
#[test]
fn a_filled_descriptor_is_no_longer_the_opens_to_free() {
    let _f = fixture("taken");
    let mine = super::Taken::new().unwrap();
    let i = mine.0;
    // What another thread's open finds after a stray close: the same slot, promised to it.
    assert_eq!(mine.fill(Slot::Taken) as usize, i);
    assert!(matches!(lock(&TABLE).slots[i], Slot::Taken));
}

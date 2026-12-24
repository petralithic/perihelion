//! PS3_TPROF end to end (macOS arm64): an SPU-kind thread spinning, a PPU-kind one sleeping and
//! an unregistered spinner. The profile holds samples of the SPU-kind thread only (no
//! PS3_TPROF_PPU), at least 100 of them. Its own process, since the profiler arms once.

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
#[test]
fn samples_registered_threads_only() {
    use perihelion_runtime::tprof::{finished, ps3_tprof_thread, ps3_tprof_thread_exit};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::time::{Duration, Instant};

    let dir = std::env::temp_dir().join(format!("tprof-test-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let (out, go) = (dir.join("prof.txt"), dir.join("go"));
    // SAFETY: set before any thread of this test process reads the environment.
    unsafe {
        std::env::set_var("PS3_TPROF", &out);
        std::env::set_var("PS3_TPROF_TRIGGER", &go);
        std::env::set_var("PS3_TPROF_SECONDS", "5");
        std::env::set_var("PS3_TPROF_CAP", "256");
        std::env::remove_var("PS3_TPROF_PPU");
    }
    let stop = Arc::new(AtomicBool::new(false));
    let ready = Arc::new(AtomicUsize::new(0));
    let spawn = |kind: Option<(u8, u32)>, spin: bool| {
        let (stop, ready) = (stop.clone(), ready.clone());
        std::thread::spawn(move || {
            if let Some((k, who)) = kind {
                ps3_tprof_thread(k as std::ffi::c_char, who);
            }
            ready.fetch_add(1, Ordering::Release);
            let mut x = 0u64;
            while !stop.load(Ordering::Acquire) {
                if spin {
                    x = std::hint::black_box(x + 1);
                } else {
                    std::thread::sleep(Duration::from_millis(1));
                }
            }
            if kind.is_some() {
                ps3_tprof_thread_exit();
            }
        })
    };
    let threads = [
        spawn(Some((b'S', 7)), true),
        spawn(Some((b'P', 3)), false),
        spawn(None, true),
    ];
    let deadline = Instant::now() + Duration::from_secs(10);
    while ready.load(Ordering::Acquire) != 3 {
        assert!(Instant::now() < deadline, "registration timeout");
        std::thread::sleep(Duration::from_millis(1));
    }
    std::fs::write(&go, b"").unwrap();
    while !finished() {
        assert!(Instant::now() < deadline, "sampler timeout");
        std::thread::sleep(Duration::from_millis(5));
    }
    stop.store(true, Ordering::Release);
    for t in threads {
        t.join().unwrap();
    }
    let text = std::fs::read_to_string(&out).unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    let (mut header, mut s7, mut other) = (0, 0, 0);
    for l in text.lines() {
        if l.starts_with('#') {
            header += 1;
        } else if l.starts_with("S 7 ") {
            s7 += 1;
        } else {
            other += 1;
        }
    }
    assert_eq!((header, other), (1, 0), "{text:.400}");
    assert!(s7 >= 100, "{s7} samples");
}

//! Against the runtime's own path, on the tests' in-memory host.

use super::super::tests::Fake;
use super::*;
use crate::spu::mfc::ctx::test_ctx::Owned;

const GET: u32 = 0x40;
const PUT: u32 = 0x20;

fn try_run(h: &Fake, c: &mut Owned, [lsa, ea, size, tag, raw]: [u32; 5]) -> bool {
    let spu = c.spu();
    // SAFETY: the test's own context, on its thread.
    unsafe { run(h, Diag::get(), spu, lsa, ea, size, tag, raw) }
}

#[test]
fn it_moves_what_the_channels_move() {
    let h = Fake::new();
    let mut c = Owned::new(1);
    let data: Vec<u8> = (0..0x4000u32).map(|i| ((i * 7) >> 3) as u8).collect();
    h.write(0x2_0000, &data);
    for (i, size) in [1, 2, 4, 8, 16, 48, 80, 128, 1040, 0x4000]
        .into_iter()
        .enumerate()
    {
        let at = 0x1000 + 128 * i as u32;
        assert!(try_run(
            &h,
            &mut c,
            [at, 0x2_0000, size, 3, GET + i as u32 % 3]
        ));
        assert_eq!(
            c.ls()[at as usize..][..size as usize],
            data[..size as usize]
        );
        assert!(try_run(
            &h,
            &mut c,
            [at, 0x4_0000, size, 3, PUT + i as u32 % 3]
        ));
        assert_eq!(h.mem(0x4_0000, size as usize), &data[..size as usize]);
    }
    assert_eq!((h.gets(), h.puts()), (10, 10));
}

#[test]
fn a_put_tells_who_holds_the_line() {
    let h = Fake::new();
    let mut c = Owned::new(1);
    c.ls_mut()[..512].fill(9);
    h.reserve(0x3_0080);
    assert!(try_run(&h, &mut c, [0, 0x3_0000, 512, 0, PUT]));
    assert_eq!(h.told(), [0x3_0080]);
    assert_eq!(h.mem(0x3_0000, 512), [9; 512]);
    // Reserved while the copy runs: the holder may have read half of it.
    h.reserve_in_copy(0x3_0100);
    assert!(try_run(&h, &mut c, [128, 0x3_0000, 256 + 128, 0, PUT]));
    assert_eq!(h.told(), [0x3_0080, 0x3_0100]);
}

#[test]
fn what_isnt_plain_is_left_to_the_channels() {
    let h = Fake::new();
    let mut c = Owned::new(1);
    let ok = [0x1000, 0x2_0000, 128, 5, GET];
    for (i, bad) in [
        (4, 0x44),        // a list
        (4, 0xD0),        // a lock line
        (4, 0x89),        // SDCRZ
        (4, 0xC0),        // a barrier
        (2, 0),           // empty
        (2, 0x4010),      // too large
        (2, 24),          // not whole quadwords
        (0, 0x1004),      // not aligned alike
        (0, 0x3_FFC0),    // past local store
        (1, 0xF000_0000), // another lane's local store
        (1, 0x10_0000),   // not committed
    ] {
        let mut a = ok;
        a[i] = bad;
        assert!(!try_run(&h, &mut c, a), "{a:X?}");
    }
    assert!(
        !try_run(&h, &mut c, [0, 0x100, 128, 5, PUT]),
        "the null page"
    );
    assert_eq!((h.gets(), h.puts()), (0, 0));
    // A tag group whose list is parked.
    c.ctx().mfc.busy = 1 << 5;
    assert!(!try_run(&h, &mut c, ok));
    c.ctx().mfc.busy = 0;
    // The same transfer again is the watchdog's to count.
    assert!(try_run(&h, &mut c, ok));
    assert!(!try_run(&h, &mut c, ok));
    c.ctx().mfc.repeat.rep = 5;
    assert!(try_run(&h, &mut c, [0x1080, 0x2_0000, 128, 5, GET]));
    assert_eq!(c.ctx().mfc.repeat, Repeat::new(0x2_0000, 0x1080));
}

#[test]
fn a_view_is_all_there_or_none() {
    let h = Fake::new();
    h.write(0x2_FFF0, &[1, 2, 3, 4]);
    let v = view_of(&h, 0x2_FFF0, 0x2_0010).unwrap();
    // SAFETY: inside the host's buffer.
    assert_eq!(unsafe { v.as_ptr().cast::<[u8; 4]>().read() }, [1, 2, 3, 4]);
    assert_eq!(
        (v.len(), v.from(0x10).len(), v.from(!0).len()),
        (0x2_0010, 0x2_0000, 0)
    );
    assert!(
        view_of(&h, 0xF_FF80, 0x100).is_none(),
        "past what is committed"
    );
    assert!(view_of(&h, 0x2_0000, 0).is_none());
    assert!(view_of(&h, !0 - 16, 128).is_none());
    assert!(view_of(&h, 0xF000_0000, 128).is_none());
}

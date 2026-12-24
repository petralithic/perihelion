use super::host::test::{Ev, MEM, PRX, take};
use super::*;

unsafe extern "C" fn gen_add(
    a: u64,
    b: u64,
    _: u64,
    _: u64,
    _: u64,
    _: u64,
    _: u64,
    h: u64,
) -> u64 {
    a + b + h
}
unsafe extern "C" fn gen_other(
    _: u64,
    _: u64,
    _: u64,
    _: u64,
    _: u64,
    _: u64,
    _: u64,
    _: u64,
) -> u64 {
    99
}
unsafe extern "C" fn ctx_neg(c: *mut PpuContext) {
    // SAFETY: the dispatcher passes the live context.
    unsafe { (*c).ret_s32(-5) };
}
fn rust_seven(c: &mut PpuContext) {
    c.ret_s32(7);
}

fn ctx() -> Box<PpuContext> {
    let mut c = Box::new(PpuContext::zeroed());
    c.gpr[1] = 0x1000_8000;
    c.gpr[2] = 0x0080_0000;
    c.thread_id = 3;
    c
}

fn dispatch(nid: u32, c: &mut PpuContext) {
    // SAFETY: a live context.
    unsafe { call(nid, c) };
}

#[test]
fn generic_gets_r3_to_r10_and_returns_r3() {
    ps3_hle_register_generic(0x1111_0001, c"gen_add", gen_add);
    let mut c = ctx();
    c.gpr[3] = 2;
    c.gpr[4] = 3;
    c.gpr[10] = 100;
    take();
    dispatch(0x1111_0001, &mut c);
    assert_eq!(c.gpr[3], 105);
    let ev = take();
    assert!(ev.contains(&Ev::Pump));
    // The ABI spill and the guard's restore both write the caller's TOC slot.
    assert_eq!(
        ev.iter()
            .filter(|e| **e == Ev::Write64(0x1000_8028, 0x0080_0000))
            .count(),
        2
    );
    assert_eq!(c.gpr[2], 0x0080_0000);
    assert!(g_hle_inflight[3].load(Ordering::Relaxed).is_null());
}

#[test]
fn first_registration_stays_and_ctx_wins() {
    ps3_hle_register_generic(0x1111_0002, c"first", gen_add);
    ps3_hle_register_generic(0x1111_0002, c"second", gen_other);
    let mut c = ctx();
    c.gpr[3] = 1;
    dispatch(0x1111_0002, &mut c);
    assert_eq!(c.gpr[3], 1);
    ffi::ps3_hle_register_ctx(0x1111_0002, c"ctx".as_ptr(), Some(ctx_neg));
    dispatch(0x1111_0002, &mut c);
    assert_eq!(c.gpr[3], (-5i64).cast_unsigned());
    register(0x1111_0002, c"rust", rust_seven);
    dispatch(0x1111_0002, &mut c);
    assert_eq!(c.gpr[3], 7);
    assert!(has(0x1111_0002));
    assert_eq!(ffi::ps3_hle_has(0x1111_0002), 1);
}

#[test]
fn unresolved_answers_zero() {
    let mut c = ctx();
    c.gpr[3] = 7;
    dispatch(0x2222_0001, &mut c);
    assert_eq!(c.gpr[3], 0);
    assert_eq!(ffi::ps3_hle_has(0x2222_0001), 0);
}

#[test]
fn prx_export_runs_on_an_isolated_stack_with_its_toc() {
    PRX.with(|p| p.borrow_mut().push((0x3333_0001, 0x4000)));
    MEM.with(|m| {
        m.borrow_mut()
            .extend([(0x4000, 0x3000_1000), (0x4004, 0x3003_9AB0)]);
    });
    ps3_hle_register_generic(0x3333_0001, c"shadowed", gen_other);
    // The ninth argument.
    MEM.with(|m| {
        m.borrow_mut()
            .extend([(0x1000_8070, 0xAAAA), (0x1000_8074, 0xBBBB)]);
    });
    let mut c = ctx();
    take();
    dispatch(0x3333_0001, &mut c);
    let ev = take();
    assert!(ev.contains(&Ev::Write64(0x1000_7000, 0x1000_8000)));
    assert!(ev.contains(&Ev::Write64(0x1000_7070, 0xAAAA_0000_BBBB)));
    assert!(ev.contains(&Ev::Indirect(0x3000_1000, 0x3003_9AB0, 0x1000_7000)));
    assert_eq!(c.gpr[3], 0x77);
    assert_eq!(c.gpr[1], 0x1000_8000);
    assert_eq!(c.gpr[2], 0x0080_0000);
}

#[test]
fn fast_form_skips_the_dispatch() {
    unsafe extern "C" fn fast(c: *mut c_void) -> std::ffi::c_int {
        // SAFETY: the dispatcher passes the live context.
        unsafe { (*c.cast::<PpuContext>()).gpr[3] = 42 };
        1
    }
    super::super::hle_fast::register(0x4444_0001, fast);
    let mut c = ctx();
    take();
    dispatch(0x4444_0001, &mut c);
    assert_eq!(c.gpr[3], 42);
    assert_eq!(take(), vec![Ev::Write64(0x1000_8028, 0x0080_0000)]);
}

#[test]
fn many_nids_resolve() {
    for i in 0..2000u32 {
        TABLE.set(
            Kind::Generic,
            0x5000_0000 + i * 7919,
            c"many".as_ptr(),
            gen_other as *mut c_void,
        );
    }
    for i in 0..2000u32 {
        assert!(has(0x5000_0000 + i * 7919));
    }
    assert!(!has(0x5000_0001));
}

#[test]
fn nid_matches_the_firmware_hash() {
    // cellSysutilCheckCallback's NID as the firmware tables list it.
    assert_eq!(crate::hle::nid(b"cellSysutilCheckCallback"), 0x189A_74DA);
}

fn ps3_hle_register_generic(nid: u32, name: &'static CStr, f: GenericFn) {
    ffi::ps3_hle_register(nid, name.as_ptr(), f as *mut c_void);
}

// ---- game overrides ----

unsafe extern "C" fn ctx_game(c: *mut PpuContext) {
    // SAFETY: the dispatcher passes the live context.
    unsafe { (*c).ret_s32(-42) };
}

fn resolve(o: &mut overrides::Overrides, imports: &[u32]) -> Result<(), Vec<String>> {
    let set = imports.iter().copied().collect();
    o.resolve(&TABLE, Some(&set))
}

fn ret(nid: u32) -> i32 {
    let mut c = ctx();
    dispatch(nid, &mut c);
    c.gpr[3] as u32 as i32
}

/// A C library's context handler (a `ppu_sysprx.cpp` shim) gives way to the library's Rust
/// port. This is why a game's `ps3_hle_register_ctx` was silently shadowed, and why games
/// override with `ps3_hle_override` instead.
#[test]
fn a_library_context_handler_gives_way_to_its_rust_port() {
    register(0x3333_0000, c"lib", rust_seven);
    ffi::ps3_hle_register_ctx(0x3333_0000, c"game".as_ptr(), Some(ctx_game));
    assert_eq!(ret(0x3333_0000), 7);
}

#[test]
fn a_game_override_beats_a_rust_library_handler() {
    let mut o = overrides::Overrides::new();
    register(0x3333_0001, c"lib", rust_seven);
    register(0x3333_0002, c"lib_other", rust_seven);
    o.add(&TABLE, 0x3333_0001, c"game".as_ptr(), ctx_game)
        .unwrap();
    resolve(&mut o, &[0x3333_0001, 0x3333_0002]).unwrap();
    assert_eq!(ret(0x3333_0001), -42);
    // A library registering late does not take it back.
    register(0x3333_0001, c"late", rust_seven);
    assert_eq!(ret(0x3333_0001), -42);
    // Other imports still reach the library.
    assert_eq!(ret(0x3333_0002), 7);
}

#[test]
fn a_game_override_beats_a_c_library_handler() {
    let mut o = overrides::Overrides::new();
    ffi::ps3_hle_register_ctx(0x3333_0003, c"lib_ctx".as_ptr(), Some(ctx_neg));
    ps3_hle_register_generic(0x3333_0004, c"lib_gen", gen_other);
    resolve(&mut o, &[0x3333_0003, 0x3333_0004]).unwrap();
    // Registered after resolving: applied at once.
    o.add(&TABLE, 0x3333_0003, c"game".as_ptr(), ctx_game)
        .unwrap();
    o.add(&TABLE, 0x3333_0004, c"game".as_ptr(), ctx_game)
        .unwrap();
    assert_eq!(ret(0x3333_0003), -42);
    assert_eq!(ret(0x3333_0004), -42);
}

#[test]
fn an_override_of_an_import_the_game_lacks_or_twice_is_an_error() {
    let mut o = overrides::Overrides::new();
    o.add(&TABLE, 0x3333_0005, c"twice".as_ptr(), ctx_game)
        .unwrap();
    o.add(&TABLE, 0x3333_0005, c"twice".as_ptr(), ctx_game)
        .unwrap();
    o.add(&TABLE, 0x3333_0006, c"absent".as_ptr(), ctx_game)
        .unwrap();
    let e = resolve(&mut o, &[0x3333_0005]).unwrap_err();
    assert_eq!(e.len(), 2, "{e:?}");
    assert!(
        e[0].contains("0x33330005") && e[0].contains("twice"),
        "{e:?}"
    );
    assert!(
        e[1].contains("0x33330006") && e[1].contains("does not import"),
        "{e:?}"
    );
    // Nothing pinned for the absent one.
    assert!(!has(0x3333_0006));
}

#[test]
fn unknown_imports_are_not_checked() {
    let mut o = overrides::Overrides::new();
    o.add(&TABLE, 0x3333_0007, c"game".as_ptr(), ctx_game)
        .unwrap();
    o.resolve(&TABLE, None).unwrap();
    assert_eq!(ret(0x3333_0007), -42);
}

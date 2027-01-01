//! Which code answers for what is in local store. The C tests (`test_spu_code_lookup.c`) drive
//! the same through contexts, with the regions, the task and the answers a thread keeps.

use super::source::{Exact, Held, Key, Region, Source, Sources, loaded as streamed};
use super::table::{Builder, Store};
use super::*;
use crate::spu::mfc::ctx::test_ctx::Owned;

unsafe extern "C-unwind" fn one(_: *mut SpuCtx) {}
unsafe extern "C-unwind" fn two(c: *mut SpuCtx) {
    unsafe { (*c).pc = 2 };
}

fn is(found: Option<SpuFn>, f: SpuFn) -> bool {
    found.is_some_and(|g| std::ptr::fn_addr_eq(g, f))
}

fn blank() -> Box<Store> {
    vec![0; LS_SIZE].into_boxed_slice().try_into().unwrap()
}

/// `n` bytes that aren't zero, told apart by `seed`.
fn code(seed: u8, n: usize) -> Vec<u8> {
    (0..n).map(|i| (i as u8 ^ seed) | 1).collect()
}

fn put(ls: &mut Store, at: usize, bytes: &[u8]) {
    ls[at..at + bytes.len()].copy_from_slice(bytes);
}

#[test]
fn overlays_that_share_a_place_answer_by_their_contents() {
    let (a, b) = (code(0x10, 0x100), code(0x20, 0x100));
    let mut t = Builder::new();
    for (image, f, bytes) in [(5, one as SpuFn, &a), (6, two, &b)] {
        t.function(0x4000, image, f);
        t.function(0x4080, image, f);
        t.overlay(image, 0x4000, bytes.clone(), 0);
    }
    let t = t.table();
    let mut ls = blank();
    let at = |ls: &Store, addr| t.checked(ls, false, addr, 1).map(|f| f.f);
    assert!(at(&ls, 0x4000).is_none());
    put(&mut ls, 0x4000, &a);
    assert!(is(at(&ls, 0x4080), one));
    put(&mut ls, 0x4000, &b);
    assert!(is(at(&ls, 0x4080), two));
    // Patched after it was loaded: only the function that was changed is left to interpret.
    ls[0x40C0] ^= 0xFF;
    assert!(at(&ls, 0x4080).is_none());
    assert!(is(at(&ls, 0x4000), two));
    // Asking by image never gives an overlay's function.
    assert!(t.lookup(0x4000, 5).is_none());
}

/// A difference in any one byte of a function is seen, whatever its length.
#[test]
fn every_byte_of_a_function_counts() {
    for len in (8..=100).step_by(4) {
        let a = code(0x10, len + 16);
        let mut t = Builder::new();
        t.function(0x4010, 5, one);
        t.overlay(5, 0x4000, a.clone(), 0);
        let t = t.table();
        let mut ls = blank();
        put(&mut ls, 0x4000, &a);
        assert!(t.checked(&ls, false, 0x4010, 1).is_some());
        for at in 0x4010..0x4010 + len {
            ls[at] ^= 0x80;
            assert!(t.checked(&ls, false, 0x4010, 1).is_none(), "{len}: {at:X}");
            ls[at] ^= 0x80;
        }
    }
}

#[test]
fn an_anchor_tells_a_module_whose_header_is_overwritten() {
    let a = code(0x10, 0x100);
    let mut t = Builder::new();
    t.function(0x4080, 5, one);
    t.overlay(5, 0x4000, a.clone(), 0x40);
    let t = t.table();
    let mut ls = blank();
    put(&mut ls, 0x4000, &a);
    ls[0x4000..0x4010].fill(0);
    assert!(is(t.checked(&ls, false, 0x4080, 1).map(|f| f.f), one));
}

#[test]
fn a_relocatable_overlay_runs_where_it_was_put() {
    let a = code(0x10, 0x100);
    let mut b = Builder::new();
    b.function(0x4000, 5, one);
    b.function(0x4080, 5, two);
    b.overlay(5, 0x4000, a.clone(), 0);
    let mut ls = blank();
    put(&mut ls, 0x9000, &a);
    assert!(b.table().checked(&ls, false, 0x9080, 1).is_none());
    b.relocatable(5);
    let found = b.table().checked(&ls, false, 0x9080, 1).unwrap();
    assert!(is(Some(found.f), two));
    assert_eq!(found.delta, 0x5000);
}

#[test]
fn a_sealed_module_answers_a_policy_run_only_while_it_is_there() {
    let mut b = Builder::new();
    b.function(0x4000, 5, one);
    let mut ls = blank();
    put(&mut ls, 0x4000, &code(0x10, 8));
    assert!(b.seal(5, &ls, 0x4000..0x5000));
    assert!(!b.seal(5, &ls, 0x4000..0x5000), "nothing new");
    let t = b.table();
    assert!(t.checked(&ls, true, 0x4000, 5).is_some());
    ls[0x4004] ^= 0xFF;
    assert!(t.checked(&ls, true, 0x4000, 5).is_none());
    assert!(
        t.checked(&ls, false, 0x4000, 5).is_some(),
        "not a policy run"
    );
    assert!(b.seal(5, &ls, 0x4000..0x5000), "another build of it");
}

#[test]
fn addresses_outside_local_store_are_not_registered() {
    let mut b = Builder::new();
    b.function(LS_SIZE as u32, 5, one);
    b.function(LS_SIZE as u32 - 4, 5, two);
    let t = b.table();
    assert!(t.lookup(LS_SIZE as u32, 5).is_none());
    assert!(is(t.lookup(LS_SIZE as u32 - 4, 5), two));
}

/// The streamed code of one context.
struct Streams {
    sources: Vec<Source>,
    ls: Box<Store>,
    regions: [Region; 4],
    overlay: c_int,
}

impl Streams {
    fn new(sources: Vec<Source>) -> Self {
        // SAFETY: a region is plain numbers; zero is a free slot.
        let regions = unsafe { std::mem::zeroed() };
        Self {
            sources,
            ls: blank(),
            regions,
            overlay: 0,
        }
    }

    fn get(&mut self, ea: u32, lsa: u32, size: u32) -> bool {
        let mut held = Held {
            ls: &self.ls,
            regions: &mut self.regions,
            overlay: &mut self.overlay,
        };
        streamed(&Sources::new(&self.sources), &mut held, ea, lsa, size)
    }

    fn images(&self) -> [c_int; 4] {
        self.regions.map(|r| r.image)
    }

    fn verify(&mut self) -> bool {
        self.regions[0].verify(&Sources::new(&self.sources), &self.ls)
    }
}

fn exact(ea: u32, image: c_int, lsa: u32, bytes: &[u8]) -> Source {
    let parts = vec![(lsa, bytes.into())];
    Source {
        exact: Some(Exact { lsa, parts }),
        ..Source::new(Key::Address(ea), image, 0x400)
    }
}

#[test]
fn an_address_is_known_at_every_size_and_the_first_registered_wins() {
    let mut s = Streams::new(vec![
        Source::new(Key::Address(0x7000_0000), 600, 0),
        Source::new(Key::Address(0), 650, 0),
        Source::new(Key::Address(0x7000_0000), 651, 0),
    ]);
    for size in [4, 16, 128, 511, 512, 1024, 16384] {
        s.overlay = 17;
        s.get(0x7800_0000, 0x2_0000, size);
        assert_eq!(s.overlay, 17, "an address nobody registered");
        s.get(0x7000_0000, 0x2_0000, size);
        assert_eq!(s.overlay, 600);
        s.get(0, 0x2_0000, size);
        assert_eq!(s.overlay, 650);
    }
}

#[test]
fn a_signature_is_looked_for_from_512_bytes_and_keeps_its_turn() {
    let sig: [u8; 16] = code(0x40, 16).try_into().unwrap();
    let mut s = Streams::new(vec![
        Source::new(Key::Address(0x7000_0000), 600, 0),
        Source::new(Key::Signature(sig), 777, 0),
        Source::new(Key::Address(0x7100_0000), 601, 0),
    ]);
    put(&mut s.ls, 0x2_0000, &sig);
    s.get(0x7700_0040, 0x2_0000, 511);
    assert_eq!(s.overlay, 0);
    s.get(0x7700_0040, 0x2_0000, 512);
    assert_eq!(s.overlay, 777);
    s.get(0x7000_0000, 0x2_0000, 512);
    assert_eq!(s.overlay, 600, "registered before the signature");
    s.get(0x7100_0000, 0x2_0000, 512);
    assert_eq!(s.overlay, 777, "registered after it");
}

#[test]
fn a_region_is_compared_again_after_more_of_it_arrives() {
    let (base, ea) = (0x1_0000, 0x7100_0000);
    let bytes = code(0x10, 8);
    let mut s = Streams::new(vec![exact(ea, 701, base, &bytes)]);
    put(&mut s.ls, base as usize, &bytes);
    assert!(s.get(ea, base, 512));
    assert!(s.verify());
    s.ls[base as usize + 4] ^= 0xFF;
    assert!(s.verify(), "compared once per load");
    // The rest of the code: its address is registered nowhere, and it still counts.
    assert!(s.get(ea + 4, base + 4, 512));
    assert!(!s.verify());
    assert!(!s.verify());
    put(&mut s.ls, base as usize, &bytes);
    assert!(s.get(ea, base, 512));
    assert!(s.verify());
    // Something else, from just below it.
    assert!(s.get(0x7900_0000, base - 16, 512));
    assert_eq!(s.images(), [0; 4]);
}

#[test]
fn a_source_for_another_place_leaves_the_turn_to_the_next() {
    let bytes = code(0x10, 4);
    let ea = 0x7200_0000;
    let mut s = Streams::new(vec![
        exact(ea, 710, 0x2_4000, &bytes),
        exact(ea, 711, 0x2_5000, &bytes),
    ]);
    assert!(s.get(ea, 0x2_5000, 512));
    assert_eq!(s.images(), [711, 0, 0, 0]);
}

#[test]
fn a_region_needs_room_and_a_free_slot() {
    let mut s = Streams::new(vec![Source::new(Key::Address(0x7300_0000), 712, 0x400)]);
    assert!(!s.get(0x7300_0000, LS_SIZE as u32 - 0x100, 16));
    assert_eq!(s.images(), [0; 4]);
    for (at, r) in (0_u32..).zip(&mut s.regions) {
        r.image = 800 + at.cast_signed();
        r.lsa = 0x3000 + at * 0x100;
        r.size = 16;
    }
    assert!(!s.get(0x7300_0000, 0x2_7000, 512));
    assert_eq!(s.images(), [800, 801, 802, 803]);
}

/// Instruction words at `at`.
fn assemble(ls: &mut Store, at: u32, words: &[u32]) {
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_be_bytes()).collect();
    put(ls, at as usize, &bytes);
}

/// An own context of an image nothing is registered for, and its local store.
fn context() -> Owned {
    let mut c = Owned::new(9900);
    c.ctx().pc = 0x2000;
    c
}

fn local(c: &mut SpuCtx) -> &mut Store {
    unsafe { &mut *c.ls.cast::<Store>() }
}

const fn bi(ra: u32) -> u32 {
    0x1A8 << 21 | ra << 7
}

/// A register save and restore stub, as a job manager writes for its interrupts.
#[test]
fn a_stub_that_saves_registers_keeps_each_in_its_own_place() {
    const N: u32 = 76;
    const SAVE: u32 = 0x3_F9C0;
    const RESTORE: u32 = 0x2000 + 4 * (N + 1);
    let absolute = |op: u32, r: u32| op << 23 | ((SAVE + 16 * r) >> 2) << 7 | r;
    let mut c = context();
    let c = c.ctx();
    local(c).fill(0x5A);
    let stub = |op| -> Vec<u32> { (0..N).map(|r| absolute(op, r)).chain([bi(0)]).collect() };
    assemble(local(c), 0x2000, &stub(0x041)); // stqa
    assemble(local(c), RESTORE, &stub(0x061)); // lqa
    for (r, g) in (0..).zip(&mut c.gpr) {
        *g = std::array::from_fn(|i| 0xA000_0000 | r << 8 | i as u32);
    }
    c.gpr[0][0] = RESTORE;
    let (gpr, mut want) = (c.gpr, local(c).to_vec());
    for (r, g) in gpr[..N as usize].iter().enumerate() {
        for (i, w) in g.iter().enumerate() {
            want[SAVE as usize + 16 * r + 4 * i..][..4].copy_from_slice(&w.to_be_bytes());
        }
    }
    assert!(unsafe { stub::run(c) });
    assert_eq!(c.pc, RESTORE);
    assert!(
        local(c)[..] == want[..],
        "each in its place, and nothing else changed"
    );
    c.gpr[1..N as usize].fill([0; 4]);
    assert!(unsafe { stub::run(c) });
    assert!(c.gpr == gpr);
}

/// `bisl` links past itself even when the target is the register it links in, and the D and E
/// bits switch interrupts.
#[test]
fn a_stub_links_and_switches_interrupts() {
    let mut c = context();
    let c = c.ctx();
    c.gpr[7][0] = 0x3000;
    c.int_enable = 1;
    let bisld = 0x1A9 << 21 | 1 << 19 | 7 << 7 | 7; // bisld $7, $7
    assemble(local(c), 0x2000, &[bisld]);
    assert!(unsafe { stub::run(c) });
    assert_eq!(
        (c.pc, c.gpr[7], c.int_enable),
        (0x3000, [0x2004, 0, 0, 0], 0)
    );
    c.pc = 0x2010;
    assemble(local(c), 0x2010, &[0x1A8 << 21 | 1 << 18 | 7 << 7]); // bie $7
    assert!(unsafe { stub::run(c) });
    assert_eq!((c.pc, c.int_enable), (0x2004, 1));
}

#[test]
fn a_call_into_empty_local_store_is_skipped() {
    let mut c = context();
    let c = c.ctx();
    c.gpr[5][0] = 0x8000;
    c.gpr[0][0] = 0x2004;
    assert!(
        !unsafe { stub::skip_empty_call(c, 0x8000) },
        "no call there"
    );
    assemble(local(c), 0x2000, &[0x1A9 << 21 | 5 << 7]); // bisl $0, $5
    local(c)[0x800F] = 1;
    assert!(!unsafe { stub::skip_empty_call(c, 0x8000) }, "not empty");
    local(c)[0x800F] = 0;
    assert!(unsafe { stub::skip_empty_call(c, 0x8000) });
    assert_eq!(c.pc, 0x2004);
}

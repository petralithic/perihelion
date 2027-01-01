use super::programs::{Programs, Record, Records};
use super::regen::{Regen, prepare};
use super::variants::{BYTES, MAX, Variant, Variants};
use super::*;
use crate::rsx::draw::programs::text::{Inputs, VERSION};
use crate::rsx::shader_cache::Id;
use std::path::PathBuf;

/// A folder of the test's own, gone with it.
struct Dir(PathBuf);
impl Dir {
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("vk-lists-{name}-{}", process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }
    fn file(&self) -> PathBuf {
        self.0.join("list.bin")
    }
}
impl Drop for Dir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn variant(n: u64) -> Variant {
    let mut v = Variant {
        vs_hash: n,
        fs_hash: !n,
        vs_words: 100,
        fs_words: 200,
        topology: 3,
        slots: 2,
        stride: 32,
        targets: 1,
        depth_compare: 3,
        blend_factors: [1, 0, 0, 1, 0, 0],
        write_mask: 15,
        ..Variant::default()
    };
    v.seal();
    v
}

fn record(vertex: &[u8], fragment: &[u8]) -> Record {
    let inputs = Inputs {
        version: VERSION,
        vp_bytes: vertex.len() as u32,
        fp_bytes: fragment.len() as u32,
        ..Inputs::default()
    };
    let mut r = Record::new(inputs, vertex, fragment).unwrap();
    r.spirv = [Id::new(7, 70), Id::new(8, 80)];
    r
}

/// The built-in pair, which takes no program bytes and generates in any test.
fn fixed(rt: u32) -> Record {
    let inputs = Inputs {
        version: VERSION,
        fixed: 1,
        srgb_out: rt,
        ..Inputs::default()
    };
    Record::new(inputs, &[], &[]).unwrap()
}

/// The hashes as the C had them, which the players' files hold.
#[test]
fn hashes_are_those_of_the_files_players_have() {
    assert_eq!(check(&[b""]), 0x811c_9dc5);
    assert_eq!(check(&[b"foo", b"bar"]), 0xbf9c_f968);
    assert_eq!(key(&[b""]), 1_469_598_103_934_665_603);
    let by_hand = |b: &[u8]| {
        b.iter().fold(1_469_598_103_934_665_603_u64, |h, &b| {
            (h ^ u64::from(b)).wrapping_mul(1_099_511_628_211)
        })
    };
    assert_eq!(key(&[b"foo", b"bar"]), by_hand(b"foobar"));
}

#[test]
fn variants_are_kept_once_each_for_the_next_run() {
    let dir = Dir::new("kept");
    let mut o = Variants::open(&dir.file(), true).unwrap();
    assert!(o.records.is_empty() && o.list.is_writable());
    for n in [1, 2, 1, 3, 2] {
        o.list.add(&variant(n));
    }
    drop(o);
    let bytes = std::fs::read(dir.file()).unwrap();
    assert_eq!(bytes[..8], *b"RSXPLS01");
    assert_eq!(bytes[8..16], [160, 0, 0, 0, 1, 0, 0, 0]);
    assert_eq!(bytes.len(), 16 + 3 * BYTES);
    let mut o = Variants::open(&dir.file(), true).unwrap();
    assert_eq!(o.records, [1, 2, 3].map(variant));
    assert_eq!(o.upgraded, 0);
    o.list.add(&variant(3));
    assert_eq!(std::fs::read(dir.file()).unwrap(), bytes);
}

#[test]
fn a_torn_damaged_or_repeated_variant_is_dropped_alone() {
    let dir = Dir::new("torn");
    let mut o = Variants::open(&dir.file(), true).unwrap();
    (1..5).for_each(|n| o.list.add(&variant(n)));
    let mut bytes = std::fs::read(dir.file()).unwrap();
    bytes[16 + BYTES + 40] ^= 1;
    bytes.extend(variant(4).bytes());
    bytes.extend([9; 50]);
    std::fs::write(dir.file(), &bytes).unwrap();
    let o = Variants::open(&dir.file(), true).unwrap();
    assert_eq!(o.records, [1, 3, 4].map(variant));
    assert_eq!(std::fs::read(dir.file()).unwrap().len(), 16 + 3 * BYTES);
}

#[test]
fn a_file_that_is_no_list_is_begun_anew() {
    let dir = Dir::new("other");
    for old in [
        &b""[..],
        b"RSXPLS01",
        b"RSXPLS01\x90\0\0\0\x01\0\0\0",
        &[7; 400],
    ] {
        std::fs::write(dir.file(), old).unwrap();
        let o = Variants::open(&dir.file(), true).unwrap();
        assert!(o.records.is_empty() && o.list.is_writable());
        assert_eq!(std::fs::read(dir.file()).unwrap().len(), 16);
    }
    assert!(Variants::open(&dir.0.join("none/list.bin"), true).is_err());
}

#[test]
fn an_old_list_takes_the_blend_constant_once() {
    let dir = Dir::new("old");
    let mut old = variant(1);
    old.blend = 1;
    old.blend_factors = [1, 0, 0, 1, 0, 0];
    old.seal();
    let mut bytes = b"RSXPLS01\xa0\0\0\0\0\0\0\0".to_vec();
    bytes.extend(old.bytes());
    bytes.extend(variant(2).bytes());
    std::fs::write(dir.file(), bytes).unwrap();
    let o = Variants::open(&dir.file(), true).unwrap();
    assert_eq!((o.upgraded, o.records.len()), (1, 2));
    assert_eq!(o.records[0].blend_factors, [1, 0, 0, 12, 0, 0]);
    assert!(o.records[0].is_valid(true));
    let again = Variants::open(&dir.file(), true).unwrap();
    assert_eq!((again.upgraded, again.records), (0, o.records));
}

#[test]
fn a_full_list_keeps_its_newest_half() {
    let dir = Dir::new("full");
    let all: Vec<_> = (0..=MAX as u64).map(variant).collect();
    let mut list = Variants::default();
    list.rewrite(&dir.file(), &all).unwrap();
    let o = Variants::open(&dir.file(), true).unwrap();
    assert_eq!(o.records, all[all.len() - MAX / 2..]);
    // A dropped one is recorded again when it's drawn.
    let mut list = o.list;
    list.add(&all[0]);
    let o = Variants::open(&dir.file(), true).unwrap();
    assert_eq!(o.records.last(), all.first());
}

#[test]
fn a_variant_the_backend_never_makes_is_refused() {
    assert!(variant(1).is_valid(false));
    let refused = |f: fn(&mut Variant)| {
        let mut v = variant(1);
        f(&mut v);
        assert!(!v.is_valid(true), "the check");
        v.seal();
        !v.is_valid(true)
    };
    for f in [
        (|v| v.vs_words = 0) as fn(&mut Variant),
        |v| v.fs_words = 256 * 1024 + 1,
        |v| v.topology = 5,
        |v| v.slots = 17,
        |v| v.stride = 0,
        |v| v.targets = 0,
        |v| v.targets = 5,
        |v| v.target_format = 2,
        |v| v.cull = 4,
        |v| v.front_face = 2,
        |v| v.depth_bias = 2,
        |v| v.depth_clamp = 2,
        |v| v.depth_test = 2,
        |v| v.depth_write = 2,
        |v| v.depth_compare = 8,
        |v| v.stencil_test = 2,
        |v| v.stencil[1][3] = 8,
        |v| v.stencil[0][4] = 256,
        |v| v.blend = 2,
        |v| v.write_mask = 16,
        |v| v.blend_factors[4] = 15,
        |v| v.blend_factors[2] = 5,
    ] {
        assert!(refused(f));
    }
    let mut v = variant(1);
    v.depth_clamp = 1;
    v.seal();
    assert!(v.is_valid(true) && !v.is_valid(false));
}

#[test]
fn programs_are_kept_once_each_for_the_next_run() {
    let dir = Dir::new("programs");
    let mut list = Programs::open(&dir.file());
    let (a, b) = (record(b"vertex", b"frag"), record(b"vertexf", b"rag"));
    assert_ne!(a.key, b.key);
    for r in [&a, &b] {
        let claimed = list.claim(r.clone()).unwrap();
        assert!(list.claim(r.clone()).is_none(), "claimed once");
        list.add(&claimed);
    }
    let bytes = std::fs::read(dir.file()).unwrap();
    assert_eq!(bytes[..8], *b"RSXPRG02");
    // The length counts the header, the programs and the check.
    assert_eq!(bytes[8..12], (32u32 + 304 + 10 + 4).to_le_bytes());
    assert_eq!(bytes[12..20], a.key.to_le_bytes());
    assert_eq!(bytes[20..28], 7u64.to_le_bytes());
    assert_eq!(bytes[36..40], 70u32.to_le_bytes());
    let read: Vec<_> = Records::new(&bytes).unwrap().collect();
    assert_eq!(read, [a.clone(), b]);
    assert_eq!(read[0].programs(), (&b"vertex"[..], &b"frag"[..]));
    let mut list = Programs::open(&dir.file());
    assert_eq!(list.len(), 2);
    assert!(list.claim(a).is_none());
    assert_eq!(std::fs::read(dir.file()).unwrap(), bytes);
}

#[test]
fn a_program_record_cut_off_anywhere_loses_only_itself() {
    let dir = Dir::new("cut");
    let (a, b) = (record(b"one", b"1"), record(b"two", b"22"));
    let mut list = Programs::default();
    list.rewrite(&dir.file(), [a.clone(), b.clone()].into_iter())
        .unwrap();
    let whole = std::fs::read(dir.file()).unwrap();
    let first = whole.len() - (4 + 32 + 304 + 5 + 4);
    for cut in first..whole.len() {
        std::fs::write(dir.file(), &whole[..cut]).unwrap();
        let mut list = Programs::open(&dir.file());
        assert_eq!(list.len(), 1, "cut at {cut}");
        let again = list.claim(b.clone()).unwrap();
        list.add(&again);
        drop(list);
        assert_eq!(std::fs::read(dir.file()).unwrap(), whole, "cut at {cut}");
    }
    let mut damaged = whole;
    damaged[first + 100] ^= 4;
    std::fs::write(dir.file(), damaged).unwrap();
    assert_eq!(Programs::open(&dir.file()).len(), 1);
}

#[test]
fn a_program_this_build_cannot_read_is_not_recorded() {
    let dir = Dir::new("version");
    let mut list = Programs::open(&dir.file());
    let mut old = record(b"a", b"b");
    old.inputs.version = VERSION - 1;
    assert!(list.claim(old).is_none());
    assert!(Record::new(Inputs::default(), b"longer", b"").is_none());
    assert!(Programs::default().claim(record(b"a", b"b")).is_none());
}

const DECLARED: &str = "cbuffer VPConst : register(b0) {\n    float4 vp_c[512];\n    float4 vp_posscale;\n    float4 vp_posoffset;\n};\n";

#[test]
fn the_transform_goes_first_and_the_constants_read_are_counted() {
    let run = |code: &str| {
        let was = format!("{DECLARED}{code}");
        let mut vs = was.clone().into_bytes();
        let read = transform_first(&mut vs);
        let now = String::from_utf8(vs).unwrap();
        assert_eq!(now.len(), was.len());
        assert!(now.ends_with(code));
        assert!(now.contains(
            "{\n    float4 vp_posscale;\n    float4 vp_posoffset;\n    float4 vp_c[512];\n}"
        ));
        read
    };
    assert_eq!(run(""), Some(32));
    assert_eq!(run("x = vp_c[0] + vp_c[17] + vp_c[4];"), Some(20 * 16));
    assert_eq!(run("x = vp_c[511];"), Some(514 * 16));
    assert_eq!(run("x = vp_c[3] + vp_c[a0.x + 2];"), Some(514 * 16));
    assert_eq!(run("x = vp_c[512];"), Some(514 * 16));
    for other in ["float4 c;".to_owned(), DECLARED.repeat(2)] {
        let mut vs = other.clone().into_bytes();
        assert_eq!(transform_first(&mut vs), None);
        assert_eq!(vs, other.as_bytes());
    }
}

#[test]
fn renamed_programs_rename_the_variants() {
    let (old, new) = (
        [Id::new(1, 10), Id::new(2, 20)],
        [Id::new(3, 30), Id::new(4, 40)],
    );
    let mut regen = Regen::default();
    regen.rename(old[0], new[0]);
    regen.rename(old[1], old[1]);
    regen.rename(old[1], new[1]);
    assert_eq!(regen.changed, 2);
    let (was, now) = (variant(5).with_programs(old), variant(5).with_programs(new));
    let half = variant(5).with_programs([old[0], new[1]]);
    let other = variant(6);

    let mut added = vec![was, half, other];
    regen.extend(&mut added);
    assert_eq!(added, [was, half, other, now]);
    assert_eq!(regen.added, 1);
    regen.extend(&mut added);
    assert_eq!(added.len(), 4, "added once");

    let mut replaced = vec![was, half, other, now];
    assert_eq!(regen.replace(&mut replaced), 2);
    assert_eq!(replaced, [now, other]);
}

/// Without glslang nothing translates: every program fails and the lists stay as they are.
#[test]
fn programs_generate_again_and_wait_for_their_translation() {
    let dir = Dir::new("regen");
    let mut old = fixed(0);
    old.inputs.version = VERSION - 1;
    Programs::default()
        .rewrite(&dir.file(), [fixed(0), old, fixed(1)].into_iter())
        .unwrap();
    let file = std::fs::read(dir.file()).unwrap();
    let mut regen = Regen::scan(&file);
    assert_eq!(regen.programs, 2, "not the older recorder's");
    let all = regen.waiting();
    assert_eq!(all + regen.changed, 4);
    assert_eq!(regen.translate(|| true), 0);
    assert_eq!(Regen::scan(b"no list").programs, 0);

    let mut seen = Vec::new();
    let mut records = vec![variant(1)];
    let (did, _) = prepare(&file, &mut records, |n, of| seen.push((n, of)));
    assert_eq!(seen, [(0, 3), (1, 3), (2, 3), (3, 3)]);
    assert_eq!((did.programs, did.skipped), (3, 1));
    assert_eq!(records, [variant(1)]);
}

/// `VK_LISTS=<folder>`: a player's two lists read whole, so opening them leaves every byte.
#[test]
#[ignore = "needs lists recorded by a game"]
fn real_lists_open_unchanged() {
    let from = PathBuf::from(std::env::var_os("VK_LISTS").expect("VK_LISTS"));
    let dir = Dir::new("real");
    let copy = |name: &str| {
        std::fs::copy(from.join(name), dir.file()).unwrap();
        std::fs::read(dir.file()).unwrap()
    };
    let was = copy("pipeline-list.bin");
    let mut variants = Variants::open(&dir.file(), true).unwrap().records;
    assert_eq!(std::fs::read(dir.file()).unwrap(), was);
    let was = copy("program-list.bin");
    let programs = Programs::open(&dir.file()).len();
    assert_eq!(std::fs::read(dir.file()).unwrap(), was);
    let records: Vec<_> = Records::new(&was).unwrap().collect();
    for r in &records {
        let (vertex, fragment) = r.programs();
        assert_eq!(Record::new(r.inputs, vertex, fragment).unwrap().key, r.key);
    }
    let mut again = Programs::default();
    again.rewrite(&dir.file(), records.into_iter()).unwrap();
    assert_eq!(std::fs::read(dir.file()).unwrap(), was);
    let n = variants.len();
    let mut regen = Regen::scan(&was);
    regen.extend(&mut variants);
    println!(
        "{n} variants, {programs} programs; {} generated, {} to translate, {} renamed, {} added",
        regen.programs,
        regen.waiting(),
        regen.changed,
        regen.added
    );
}

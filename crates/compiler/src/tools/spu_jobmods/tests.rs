//! Synthetic modules only. The programs are `test_lift_jobmods_verified.py`'s and
//! `test_lift_jobmods_base.py`'s, removed with the Python in 392115ad.

use super::*;

// SPU encodings.
const BI_R0: u32 = 0x3500_0000;
const LNOP: u32 = 0x0020_0000;
const STOP: u32 = 0;
const fn ila(rt: u32, imm: u32) -> u32 {
    0x21 << 25 | (imm & 0x3_FFFF) << 7 | rt
}
const fn il(rt: u32, imm: u32) -> u32 {
    0x081 << 23 | (imm & 0xFFFF) << 7 | rt
}
/// `ai $r3, $r3, imm`.
const fn ai(imm: u32) -> u32 {
    0x1C << 24 | (imm & 0x3FF) << 14 | 3 << 7 | 3
}
/// `a $r0, $r0, $r126`.
const ADD_BASE: u32 = 0x0C0 << 21 | 126 << 14;
const fn br(pc: u32, to: u32) -> u32 {
    0x064 << 23 | (to.wrapping_sub(pc) >> 2 & 0xFFFF) << 7
}
const fn brsl(pc: u32, to: u32) -> u32 {
    0x066 << 23 | (to.wrapping_sub(pc) >> 2 & 0xFFFF) << 7
}

fn bytes(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_be_bytes()).collect()
}

/// A module of `body`, whose header names `base` and `bss` bytes more than the image and the
/// usual tail.
fn module(body: &[u32], tag: u32, entry: u32, base: u32, bss: u32) -> Vec<u8> {
    let size = HEADER + 4 * body.len() as u32 + BSS_TAIL + bss;
    let mut words: Vec<u32> = (0..4).map(|i| ila(3, tag + i)).collect();
    words.extend([entry, size, 0, 0, 0xC0DE_C0DE, 0, base, 0]);
    words.extend(body);
    bytes(&words)
}

/// The entry calls a function and stops. The data after the code decodes as a branch.
fn a() -> Vec<u8> {
    let body = [
        BI_R0,    // 0x30: a stub reached only through a pointer
        il(3, 1), // 0x34: the entry
        brsl(0x38, 0x40),
        STOP,
        ai(1), // 0x40: the function
        BI_R0,
        br(0x48, 0x4C), // 0x48: data
        0x1234_5678,
        0xDEAD_BEEF,
        0,
        0x0102_0304,
        0,
        0,
        0,
    ];
    module(&body, 0x10, 0x34, 0x4000, 0)
}
const A_END: u32 = 0x4048;

/// The entry makes its return address by hand, so only `bi $r0` reaches 0x50. The data repeats
/// the pattern and must not count as code.
fn b() -> Vec<u8> {
    let body = [
        BI_R0,
        ila(0, 0x50), // 0x34: the entry
        ADD_BASE,
        br(0x3C, 0x44),
        LNOP,
        il(3, 7), // 0x44: the body
        BI_R0,
        LNOP,
        il(4, 2), // 0x50: where the body returns
        BI_R0,
        ila(0, 0x70), // 0x58: data
        ADD_BASE,
        0xCAFE_F00D,
        0,
        0,
        0,
        0,
        0,
        il(5, 9),
        BI_R0,
    ];
    module(&body, 0x20, 0x34, 0x4000, 0)
}
const B_END: u32 = 0x4058;

const VA: u32 = 0x0080_0000;

/// A big-endian ELF64 with one segment of `len` bytes holding `parts` at their offsets.
fn program(len: usize, parts: &[(usize, &[u8])]) -> Vec<u8> {
    const DATA: usize = 0x100;
    let mut seg = vec![0u8; len];
    for (at, p) in parts {
        seg[*at..at + p.len()].copy_from_slice(p);
    }
    let mut e = b"\x7fELF\x02\x02\x01".to_vec();
    e.resize(16, 0);
    e.extend([0, 2, 0, 21, 0, 0, 0, 1]);
    for x in [0u64, 0x40, 0] {
        e.extend(x.to_be_bytes());
    }
    e.extend([0; 4]);
    for x in [0x40u16, 0x38, 1, 0x40, 0, 0] {
        e.extend(x.to_be_bytes());
    }
    e.extend([0, 0, 0, 1, 0, 0, 0, 5]);
    for x in [
        DATA as u64,
        VA.into(),
        VA.into(),
        len as u64,
        len as u64,
        16,
    ] {
        e.extend(x.to_be_bytes());
    }
    e.resize(DATA, 0);
    e.extend(seg);
    e
}

fn modules(len: usize, parts: &[(usize, &[u8])]) -> Vec<Module> {
    find(&Elf::parse(program(len, parts)).unwrap())
}

fn one(image: &[u8]) -> Module {
    let found = modules(image.len(), &[(0, image)]);
    assert_eq!(found.len(), 1);
    found.into_iter().next().unwrap()
}

/// A scratch directory of the test's own, gone at its end.
struct Scratch(PathBuf);
impl Scratch {
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("ph-jobmods-{name}-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }
}
impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn finds_modules_and_nothing_else() {
    let (a, b) = (a(), b());
    // The marker alone, in a header of zeros, is no module.
    let found = modules(
        0x800,
        &[(0x100, &a), (0x400, &b), (0x620, &MAGIC), (0x700, &a)],
    );
    let at: Vec<_> = found.iter().map(|m| (m.offset, m.ea, m.entry)).collect();
    assert_eq!(
        at,
        [
            (0x200, VA + 0x100, 0x34),
            (0x500, VA + 0x400, 0x34),
            (0x800, VA + 0x700, 0x34)
        ]
    );
    assert!(found[0].image == a && found[1].image == b && found[2].image == a);
    let once = distinct(&found);
    assert_eq!(once.len(), 2);
    assert_eq!(once[0].1, [VA + 0x100, VA + 0x700]);
}

/// The size in the header counts bss, so it can reach past the next module.
#[test]
fn a_module_ends_at_its_neighbour_or_its_segment() {
    let body = [BI_R0, il(3, 1), BI_R0, 0];
    let big = module(&body, 0x30, 0x34, 0x4000, 0x1000);
    let found = modules(0x100, &[(0, &big), (0x80, &big)]);
    let sizes: Vec<_> = found.iter().map(|m| (m.image.len(), m.ls_size)).collect();
    assert_eq!(sizes, [(0x80, 0x1060), (0x80, 0x1060)]);
    // An entry that would lie past the module's end is no module.
    let far = module(&body, 0x30, 0x90, 0x4000, 0x1000);
    assert!(modules(0x100, &[(0, &far), (0x80, &a())]).len() == 1);
}

#[test]
fn the_header_names_the_link_address() {
    let body = [brsl(0x30, 0x40), BI_R0, LNOP, LNOP, LNOP, BI_R0, 0, 0];
    for (named, base) in [
        (0x7000, 0x7000),
        (0x4000, 0x4000),
        (0, 0x4000),        // none
        (0x7004, 0x4000),   // unaligned
        (0x3_FFF0, 0x4000), // would run past local store
    ] {
        let m = one(&module(&body, 1, 0x30, named, 0));
        assert_eq!(m.base, base, "{named:#x}");
    }
    // Without a usable address, only the four leading `ila`s make it a module.
    let mut plain = module(&body, 1, 0x30, 0, 0);
    plain[..4].copy_from_slice(&LNOP.to_be_bytes());
    assert!(modules(plain.len(), &[(0, &plain)]).is_empty());
}

#[test]
fn code_ends_before_the_data() {
    let end = |image: &[u8]| code(&one(image), &[]).unwrap();
    assert_eq!(end(&a()).end, A_END);
    let b = end(&b());
    assert_eq!(b.end, B_END);
    assert_eq!(b.seeds, [0x4030, 0x4050]);
}

/// `bi $r2` through a table whose entries are relative to the table.
#[test]
fn switch_cases_are_entries() {
    let table = 0x3C;
    let body = [
        BI_R0,
        ila(2, table),        // 0x34: the entry
        0x1A8 << 21 | 2 << 7, // 0x38: bi $r2
        0x48 - table,         // 0x3C: the table
        0x50 - table,
        1,        // ends it
        il(3, 1), // 0x48
        BI_R0,
        il(3, 2), // 0x50
        BI_R0,
        0,
        0,
        0,
        0,
    ];
    let c = code(&one(&module(&body, 0x40, 0x34, 0x4000, 0)), &[]).unwrap();
    assert_eq!((c.end, c.seeds), (0x4058, vec![0x4030, 0x4048, 0x4050]));
}

/// Lifts the program of [`finds_modules_and_nothing_else`] and returns the output directory.
fn lifted(name: &str, register: Register) -> Scratch {
    let dir = Scratch::new(name);
    let input = dir.0.join("game.elf");
    fs::write(
        &input,
        program(0x800, &[(0x100, &a()), (0x400, &b()), (0x700, &a())]),
    )
    .unwrap();
    let args = Args {
        input,
        out: dir.0.join("out"),
        register,
        symbol_prefix: "synth".into(),
        ..Args::default()
    };
    assert_eq!(run(&args), Ok(3));
    dir
}

#[test]
fn registers_each_address_with_exactly_the_code() {
    let dir = lifted("address", Register::Address);
    let out = dir.0.join("out");
    let read = |p: &str| fs::read_to_string(out.join(p)).unwrap();
    let (na, nb) = (one(&a()).name(), one(&b()).name());
    let source = read("jobmods_register.c");
    let calls: Vec<&str> = source
        .lines()
        .filter_map(|l| {
            l.trim()
                .strip_prefix("if (!spu_overlay_register_verified_region(")
        })
        .collect();
    assert_eq!(
        calls,
        [
            "0x00800100u, 0x4000u, 0x48u, 200, &seg, 1))",
            "0x00800700u, 0x4000u, 0x48u, 200, &seg, 1))",
            "0x00800400u, 0x4000u, 0x58u, 201, &seg, 1))",
        ]
    );
    for (image, module, end) in [(200, a(), A_END), (201, b(), B_END)] {
        let start = source
            .find(&format!("code_{image}[{}]", end - 0x4030))
            .unwrap();
        let body = source[start..].split(['{', '}']).nth(1).unwrap();
        let got: Vec<u8> = body
            .split(',')
            .filter_map(|x| u8::from_str_radix(x.trim().strip_prefix("0x")?, 16).ok())
            .collect();
        assert_eq!(got, module[0x30..(end - 0x4000) as usize]);
    }
    assert!(!source.contains("register_sig"));
    for (name, entries) in [
        (&na, &[0x4030, 0x4034, 0x4040][..]),
        (&nb, &[0x4030, 0x4034, 0x4050]),
    ] {
        let c = read(&format!("{name}/spu_recomp.c"));
        assert!(c.contains("#include \"spu_helpers.h\""));
        assert!(c.contains(&format!("void {name}_spu_recomp_register(void)")));
        for e in entries {
            assert!(
                c.contains(&format!("{name}_spu_func_{e:08X}(spu_context")),
                "{e:#x}"
            );
        }
    }
    let manifest: serde_json::Value = serde_json::from_str(&read("jobmods_manifest.json")).unwrap();
    assert_eq!(manifest[0]["name"], *na);
    assert_eq!(
        manifest[0]["eas"],
        serde_json::json!([VA + 0x100, VA + 0x700])
    );
    assert_eq!(manifest[1]["code_end"], B_END);
    assert!(!out.join(format!("{na}.elf")).exists());
}

#[test]
fn registers_each_content_by_its_first_bytes() {
    let dir = lifted("signature", Register::Signature);
    let source = fs::read_to_string(dir.0.join("out/jobmods_register.c")).unwrap();
    assert_eq!(source.matches("spu_overlay_register_sig(sig, ").count(), 2);
    assert!(!source.contains("verified_region"));
}

#[test]
fn one_signature_for_two_modules_is_an_error() {
    let dir = Scratch::new("clash");
    let input = dir.0.join("game.elf");
    let (a, mut twin) = (a(), a());
    let last = twin.len() - 1;
    twin[last] = 1;
    fs::write(&input, program(0x800, &[(0x100, &a), (0x400, &twin)])).unwrap();
    let args = Args {
        input,
        out: dir.0.join("out"),
        register: Register::Signature,
        ..Args::default()
    };
    assert!(run(&args).unwrap_err().contains("same 16 bytes"));
}

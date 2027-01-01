//! The decompiler's text checks from ps3recomp's `test_shader_msl.c` (the MSL translation of
//! the same programs stays there), and the behaviour changes of the port.

use super::*;

const IDENT: u32 = (3 << 8) | (2 << 10) | (1 << 12);

/// `rsx_test_vp_vec_out_tex`: `op o[out], v[input]` on all lanes.
fn vec_out(op: u32, input: u32, unit: u32, out: u32, end: bool) -> [u32; 4] {
    let src0 = 2 | IDENT;
    let src1 = 1 | IDENT;
    [
        (0x3F << 15) | (1 << 30),
        (src0 >> 9) | ((input & 0xF) << 8) | ((op & 0x1F) << 22),
        (src1 >> 11) | ((src1 & 0x1_FFFF) << 6) | ((unit & 3) << 8) | ((src0 & 0x1FF) << 23),
        u32::from(end) | ((out & 0x1F) << 2) | (0x3F << 7) | (0xF << 13) | ((src1 & 0x7FF) << 21),
    ]
}

fn mov(input: u32, out: u32, end: bool) -> [u32; 4] {
    vec_out(1, input, 0, out, end)
}

/// A branch (`sca_op`) to `target`, always taken, testing branch bit `bit` against `if_set`.
fn branch(sca_op: u32, target: u32, bit: u32, if_set: u32) -> [u32; 4] {
    [
        (0x3F << 15) | (7 << 10) | (((target >> 9) & 1) << 23),
        sca_op << 27,
        (target >> 3) & 0x3F,
        (0x3F << 7) | (bit << 23) | (if_set << 28) | ((target & 7) << 29),
    ]
}

fn prog(ins: &[[u32; 4]]) -> Vec<u8> {
    ins.iter().flatten().flat_map(|w| w.to_le_bytes()).collect()
}

fn hlsl(ins: &[[u32; 4]], o: &Options) -> (String, i32) {
    decompile(&prog(ins), o)
}

#[test]
fn moves_to_outputs() {
    let (t, n) = hlsl(&[mov(0, 0, false), mov(3, 1, true)], &Options::default());
    assert_eq!(n, 2);
    for s in [
        "(v[0]).xyzw",
        "o[0].xyzw = _v.xyzw;",
        "(v[3]).xyzw",
        "o[1].xyzw = _v.xyzw;",
    ] {
        assert!(t.contains(s), "{s}");
    }
    let (t, _) = hlsl(&[mov(0, 15, true)], &Options::default());
    assert!(t.contains("Out.t8=o[15]; Out.t9=o[6];"));
}

/// Leaders past slot 511 open their blocks (the transform memory has 544 slots).
#[test]
fn branches_past_slot_512() {
    let mut ins: Vec<_> = (0..513).map(|_| mov(0, 0, false)).collect();
    ins.extend([
        branch(0x09, 515, 0, 0),
        mov(3, 1, false),
        mov(1, 1, false),
        branch(0x09, 518, 0, 0),
        mov(3, 2, false),
        mov(2, 2, true),
    ]);
    let (t, n) = hlsl(&ins, &Options::default());
    assert!(n > 0);
    for s in [
        "if (_pc == 514) {",
        "if (_pc == 515) {",
        "if (_pc == 518) {",
    ] {
        assert!(t.contains(s), "{s}");
    }
}

/// BRB and CLB branch on SET_TRANSFORM_BRANCH_BITS, baked in.
#[test]
fn boolean_branches() {
    let ins = [
        mov(0, 0, false),
        branch(0x11, 3, 3, 0),
        mov(1, 1, false),
        branch(0x12, 6, 12, 1),
        mov(2, 2, false),
        branch(0x09, 8, 0, 0),
        mov(3, 3, false),
        branch(0x0C, 0, 0, 0),
        mov(4, 4, true),
    ];
    assert!(uses_branch_bits(&prog(&ins)));
    assert!(!uses_branch_bits(&prog(&[
        mov(0, 0, false),
        branch(0x09, 0, 0, 0),
        mov(0, 1, true)
    ])));
    let cases = [
        (
            0x0000,
            "BRB @1 -> 3 cond=7 test=0 swz=xxxx */\n        _pc = 3;",
            "CLB @3 -> 6 cond=7 test=0 swz=xxxx */\n        _pc = 4;",
        ),
        (
            0x1008,
            "BRB @1 -> 3 cond=7 test=0 swz=xxxx */\n        _pc = 2;",
            "CLB @3 -> 6 cond=7 test=0 swz=xxxx */\n        if (_csp < 8) _cs[_csp++] = 4; _pc = 6;",
        ),
    ];
    for (bits, brb, clb) in cases {
        let (t, n) = hlsl(
            &ins,
            &Options {
                branch_bits: bits,
                ..Options::default()
            },
        );
        assert!(
            n > 0 && t.contains(brb) && t.contains(clb),
            "bits {bits:#x}\n{t}"
        );
    }
}

#[test]
fn user_clip_planes() {
    let (t, _) = hlsl(&[mov(0, 0, false), mov(3, 5, true)], &Options::default());
    assert_eq!(apply_user_clip(&t, 0).as_deref(), Some(t.as_str()));
    let two = apply_user_clip(&t, 2 | (1 << 2)).unwrap();
    assert!(two.contains(
        "    float4 t8:TEXCOORD8; float4 t9:TEXCOORD9;\n    float4 clipd0:SV_ClipDistance0;\n"
    ));
    assert!(
        two.contains("    Out.clipd0 = float4(o[5].y, -(o[5].z), 0.5, 0.5);\n    return Out;\n")
    );
    assert!(!two.contains("SV_ClipDistance1"));
    let six = apply_user_clip(&t, 2 << 10).unwrap();
    assert!(six.contains("float2 clipd1:SV_ClipDistance1;"));
    assert!(six.contains("Out.clipd1 = float2(0.5, o[6].w);"));
    assert_eq!(apply_user_clip("not a shader", 2), None);
}

/// Without `SV_ClipDistance` the pair cuts by the same distances, and the outputs and inputs sit in one
/// order, by which the locations are given: with the velocity twin's too.
#[test]
fn clip_planes_without_clip_distances() {
    use crate::rsx::{fp_decompile::discard_clipped, velocity};
    let (t, _) = hlsl(&[mov(0, 0, false), mov(3, 5, true)], &Options::default());
    let vs = user_clip_as_varyings(&t, 2 | (1 << 2) | (2 << 10)).unwrap();
    assert!(!vs.contains("SV_ClipDistance"));
    assert!(vs.contains("Out.rsx_clip0 = float4(o[5].y, -(o[5].z), 0.5, 0.5);"));
    assert!(vs.contains("Out.rsx_clip1 = float2(0.5, o[6].w);"));
    let ps = "struct PSInput {\n    float4 tc7:TEXCOORD7;\n    bool _rsx_front : SV_IsFrontFace;\n};\n\
              float4 main(PSInput input) : SV_TARGET\n{\n    float4 c = 1;\n    return c;\n}\n";
    let cut = discard_clipped(ps, 2 | (2 << 10)).unwrap().unwrap();
    assert!(cut.contains("{\n    if (any(input.rsx_clip0 < 0.0)) discard;\n    if (any(input.rsx_clip1 < 0.0)) discard;\n"));
    assert_eq!(discard_clipped(ps, 0), Ok(None));
    assert!(discard_clipped(&cut, 2).is_err() && discard_clipped("x", 2).is_err());
    // One vertex output less where four planes do.
    assert!(
        !discard_clipped(ps, 2)
            .unwrap()
            .unwrap()
            .contains("rsx_clip1")
    );
    let order = |s: &str| {
        [
            "TEXCOORD8",
            "TEXCOORD9",
            "TEXCOORD10",
            "TEXCOORD11",
            "TEXCOORD12",
            "TEXCOORD13",
        ]
        .map(|n| s.find(n).unwrap())
    };
    let vs = vs.replace(
        "    float4 vp_c[512];\n    float4 vp_posscale;\n    float4 vp_posoffset;\n",
        "    float4 vp_posscale;\n    float4 vp_posoffset;\n    float4 vp_c[512];\n",
    );
    let twin = velocity::patch_ps(&cut).unwrap();
    assert!(order(&velocity::patch_vs(&vs).unwrap()).is_sorted());
    assert!(order(&twin).is_sorted());
    assert!(!twin.contains("earlydepthstencil"), "it discards");
}

#[test]
fn vertex_texture() {
    let ins = [mov(0, 0, false), vec_out(0x19, 8, 0, 1, true)];
    let (t, n) = hlsl(
        &ins,
        &Options {
            vtex_mask: 1,
            ..Options::default()
        },
    );
    assert_eq!(n, 2);
    assert!(t.contains("Texture2D rsx_vtex0 : register(t16);"));
    assert!(t.contains("rsx_vtex0.SampleLevel(rsx_vsamp0,"));
    let (t, _) = hlsl(&ins, &Options::default());
    assert!(!t.contains("rsx_vtex0") && t.contains("float4(0,0,0,0)"));
}

#[test]
fn compact_inputs_declare_what_is_read() {
    let ins = [mov(0, 0, false), mov(3, 1, true)];
    assert_eq!(analyze_inputs(&prog(&ins)), Some((0b1001, true, 2)));
    let (t, _) = hlsl(
        &ins,
        &Options {
            inputs: Some(0xFFFF),
            ..Options::default()
        },
    );
    assert!(t.contains("    float4 a0:ATTR0;\n    float4 a3:ATTR3;\n};\n"));
    assert!(t.contains("    v[0]=input.a0;\n    v[3]=input.a3;\n"));
    // A mask missing a read input falls back to all 16.
    let (t, _) = hlsl(
        &ins,
        &Options {
            inputs: Some(1),
            ..Options::default()
        },
    );
    assert!(t.contains("float4 a15:ATTR15;") && t.contains("v[15]=input.a15;"));
    assert_eq!(analyze_inputs(&prog(&[mov(0, 0, false)])), None);
}

#[test]
fn sizes_and_names() {
    let p = prog(&[mov(0, 0, false), mov(0, 1, true), mov(0, 2, false)]);
    assert_eq!(program_size(&p), 2);
    assert_eq!(program_size(&p[..16]), 0);
    assert_eq!(
        (vec_name(25), vec_name(23), vec_name(40)),
        ("TXL", "?", "?")
    );
    assert_eq!((sca_name(20), sca_name(21)), ("POP", "?"));
}

/// Behaviour change: a program past the 192 KiB the C's static body buffer held decompiles
/// when the caller's buffer takes it (the C returned -1 whatever the output size).
#[test]
fn a_body_past_192_kib_decompiles() {
    // Predicated writes (CC test, condition GT) to an output and a temp: about 400 bytes an
    // instruction.
    let mut i = mov(0, 1, false);
    i[0] = (i[0] & !(0x3F << 15)) | (1 << 13) | (4 << 10) | (5 << 15);
    let mut ins = vec![i; 600];
    ins.push(mov(0, 0, true));
    let (t, n) = hlsl(&ins, &Options::default());
    assert_eq!(n, 601);
    assert!(t.len() > 192 * 1024, "{}", t.len());
}

/// Behaviour change: a program longer than 1024 instructions decompiles every instruction
/// with an exact dot (the C read past its 1025-entry table there).
#[test]
fn programs_past_1024_instructions() {
    let mut dp4 = vec_out(7, 0, 0, 0, false);
    dp4[3] |= 0; // DP4 o0, v0, r0
    let mut ins = vec![dp4; 1100];
    ins.push(mov(0, 1, true));
    let (t, n) = hlsl(&ins, &Options::default());
    assert_eq!(n, 1101);
    assert_eq!(t.matches("vp_dot4((").count(), 1100);
}

/// A LIT on a relative, absolute, negated constant: its expression is longer than the 256-byte
/// buffer the C built it in, which cut it off (`... : );`, HLSL that does not compile).
/// The program is the fifth of the paired run's random ones (same generator).
#[test]
fn long_lit_statements_are_whole() {
    let mut rng = 0x9E37_79B9_7F4A_7C15u64;
    let mut rnd = || {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng as u32
    };
    let mut ins = Vec::new();
    for _ in 0..5 {
        let len = 1 + rnd() % 300;
        ins.clear();
        for i in 0..len {
            let mut w = [rnd(), rnd(), rnd(), rnd()];
            if rnd() % 3 != 0 {
                let op = if rnd() % 4 == 0 {
                    rnd() % 21
                } else {
                    rnd() % 8
                };
                w[1] = (w[1] & !(0x1F << 27)) | (op << 27);
            }
            if rnd() % 2 != 0 {
                w[0] &= !(3 << 13);
            }
            w[3] &= !1;
            if i == len - 1 && rnd() % 8 != 0 {
                w[3] |= 1;
            }
            ins.push(w);
        }
    }
    let (t, n) = hlsl(&ins, &Options::default());
    assert_eq!(n, 40);
    let lits: Vec<&str> = t.lines().filter(|l| l.contains("exp2(clamp(")).collect();
    assert!(
        lits.iter().any(|l| l.len() > 280),
        "a LIT past the old buffer"
    );
    for l in lits {
        assert!(l.contains(" : 0.0, 1.0));"), "{l}");
    }
}

/// One instruction with a vector and a scalar half. `src`: a 17-bit source, `x` on every lane.
struct Pair {
    d0: u32,
    vec: (u32, u32),
    sca: (u32, u32),
    vm: u32,
    sm: u32,
    vt: u32,
    st: u32,
}

const X: u32 = 0;
const NO_TEMP: u32 = 0x3F;
const fn temp(i: u32, swz: u32) -> u32 {
    1 | (i << 2) | swz
}

fn pair(p: &Pair, end: bool) -> [u32; 4] {
    let ((vop, s0), (sop, s2)) = (p.vec, p.sca);
    [
        p.d0 | (p.vt << 15),
        (s0 >> 9) | (vop << 22) | (sop << 27),
        ((s0 & 0x1FF) << 23) | (s2 >> 11),
        u32::from(end)
            | (0x1F << 2)
            | (p.st << 7)
            | (p.vm << 13)
            | (p.sm << 17)
            | ((s2 & 0x7FF) << 21),
    ]
}

const VEC_MOV_R0: Pair = Pair {
    d0: 0,
    vec: (1, 2 | IDENT),
    sca: (0, 0),
    vm: 0xF,
    sm: 0,
    vt: 0,
    st: NO_TEMP,
};

/// Both halves of an instruction read before either writes.
#[test]
fn a_scalar_op_reads_the_temp_the_vector_op_is_writing() {
    let p = |src| Pair {
        sca: (2, src),
        sm: 8,
        st: 1,
        ..VEC_MOV_R0
    };
    let (t, _) = hlsl(&[pair(&p(temp(0, X)), true)], &Options::default());
    let copy = t.find("_s0 = (float4)((r[0]).xxxx);").expect("a copy");
    assert!(copy < t.find("r[0].xyzw = _v.xyzw;").unwrap());
    assert!(t.contains("(1.0/(_s0).x)"));
    // Another temp needs none.
    let (t, _) = hlsl(&[pair(&p(temp(2, X)), true)], &Options::default());
    assert!(!t.contains("_s0") && t.contains("(1.0/((r[2]).xxxx).x)"));
}

const TEST_AND_UPDATE: u32 = (1 << 13) | (1 << 14) | (1 << 29);
const LT: u32 = 1 << 10;

#[test]
fn a_cc_update_tests_the_cc_it_replaces() {
    // cc.xxxx < 0 for x and y: y must not see the new x.
    let p = Pair {
        d0: TEST_AND_UPDATE | LT,
        vm: 0b1100,
        vt: NO_TEMP,
        ..VEC_MOV_R0
    };
    let (t, _) = hlsl(&[pair(&p, true)], &Options::default());
    assert!(t.contains("float4 _c = cc[0];"));
    assert!(t.contains("if (_c.x < 0.0) cc[0].y = _v.y;"));
    // One component overwrites nothing it tests later.
    let p = Pair { vm: 0b1000, ..p };
    let (t, _) = hlsl(&[pair(&p, true)], &Options::default());
    assert!(!t.contains("_c =") && t.contains("if (cc[0].x < 0.0) cc[0].x = _v.x;"));
}

#[test]
fn a_scalar_op_alone_updates_the_cc() {
    let p = |vm| Pair {
        d0: (1 << 14) | (1 << 29),
        sca: (1, temp(3, X)),
        vm,
        sm: 8,
        st: 1,
        ..VEC_MOV_R0
    };
    let (t, _) = hlsl(&[pair(&p(0), true)], &Options::default());
    assert!(t.contains("cc[0].x = _v.x;"));
    // With a vector op the CC takes that one's result, once.
    let (t, _) = hlsl(&[pair(&p(0xF), true)], &Options::default());
    assert_eq!(t.matches("cc[0].").count(), 1);
}

#[test]
fn arl_obeys_its_condition() {
    let p = |d0| Pair {
        d0,
        vec: (0x0D, 2 | IDENT),
        vm: 8,
        vt: NO_TEMP,
        ..VEC_MOV_R0
    };
    let (t, _) = hlsl(&[pair(&p((1 << 13) | LT), true)], &Options::default());
    assert!(t.contains("if (cc[0].x < 0.0) a0.x = _v.x;"));
    // Condition "never": no write.
    let (t, _) = hlsl(&[pair(&p(1 << 13), true)], &Options::default());
    assert!(!t.contains("a0.x ="));
    let (t, _) = hlsl(&[pair(&p(0), true)], &Options::default());
    assert!(t.contains("a0.x = _a.x;"));
}

#[test]
fn rcc_keeps_the_sign() {
    let p = Pair {
        sca: (3, temp(2, X)),
        vm: 0,
        sm: 8,
        st: 1,
        ..VEC_MOV_R0
    };
    let (t, _) = hlsl(&[pair(&p, true)], &Options::default());
    assert!(t.contains("< 0.0) ? clamp(") && t.contains("-1.884467e19, -5.42101e-20)"));
}

#[test]
fn temps_past_31_are_their_own() {
    let write = |vt| Pair { vt, ..VEC_MOV_R0 };
    let (t, _) = hlsl(&[pair(&write(32), true)], &Options::default());
    assert!(t.contains("r[64]") && t.contains("r[32].xyzw = _v.xyzw;"));
    let (t, _) = hlsl(&[pair(&write(31), true)], &Options::default());
    assert!(t.contains("float4 r[32];") && t.contains("r[31].xyzw = _v.xyzw;"));
    // A read counts too; an idle field does not (`mov` leaves src2 zero, `vt` 0x3F is none).
    let read = Pair {
        vec: (1, temp(40, IDENT)),
        ..VEC_MOV_R0
    };
    let (t, _) = hlsl(&[pair(&read, true)], &Options::default());
    assert!(t.contains("(r[40]).xyzw"));
}

//! Hand-assembled programs through the decompiler and its passes (from the C
//! `tests/test_fp_decompiler.c`, which these replace), plus the behaviour changes of the port.

use super::*;

/// `RSX_FP_HLSL_BUFFER_SIZE`, the callers' buffer.
const HLSL_BUFFER_SIZE: usize = 256 * 1024;

const END: u32 = 1;
const ALL: u32 = 0xF << 9;
const XY: u32 = 3 << 9;
const HALF: u32 = 1 << 7;
const SWZ: u32 = (1 << 11) | (2 << 13) | (3 << 15);
const ALWAYS: u32 = (7 << 18) | (1 << 23) | (2 << 25) | (3 << 27);
const INPUT: u32 = 1;
const CONST: u32 = 2;
const C32: u32 = 0x40;
const C16: u32 = 0;

const fn opc(x: u32) -> u32 {
    x << 24
}
const fn outreg(i: u32) -> u32 {
    i << 1
}
const fn insrc(x: u32) -> u32 {
    x << 13
}
const fn texu(x: u32) -> u32 {
    x << 17
}
const fn reg(i: u32) -> u32 {
    i << 2
}

/// Host words as guest bytes, so that [`read_word`] gives them back.
fn prog(words: &[u32]) -> Vec<u8> {
    words
        .iter()
        .flat_map(|h| h.rotate_left(16).to_be_bytes())
        .collect()
}

fn f(v: f32) -> u32 {
    v.to_bits()
}

fn run(p: &[u8], o: &Options) -> String {
    decompile(p, o).expect("decompiles").hlsl
}

fn plain(p: &[u8], ctrl: u32) -> String {
    run(
        p,
        &Options {
            ctrl,
            ..Options::default()
        },
    )
}

fn buffered(p: &[u8], ctrl: u32) -> Shader {
    decompile(
        p,
        &Options {
            ctrl,
            buffered: true,
            ..Options::default()
        },
    )
    .expect("decompiles")
}

#[track_caller]
fn has(h: &str, needle: &str) {
    assert!(h.contains(needle), "missing {needle:?} in\n{h}");
}

#[track_caller]
fn lacks(h: &str, needle: &str) {
    assert!(!h.contains(needle), "unexpected {needle:?} in\n{h}");
}

fn balanced(s: &str) -> bool {
    let mut d = 0i32;
    for c in s.chars() {
        d += i32::from(c == '(') - i32::from(c == ')');
        if d < 0 {
            return false;
        }
    }
    d == 0
}

/// MAD r0, WPOS, WPOS, -|WPOS|: the scale comes from `fp_alpha.yw`, never the text.
#[test]
fn wpos_scale_from_constants() {
    let p = prog(&[
        opc(0x04) | ALL | insrc(0) | END,
        INPUT | SWZ | ALWAYS,
        INPUT | SWZ,
        INPUT | SWZ | (1 << 17) | (1 << 18),
    ]);
    let h = buffered(&p, C32).hlsl;
    has(&h, "(input.position * float4(fp_alpha.yw, 1.0, 1.0))).xyzw");
    lacks(&h, "float2(");
    assert!(balanced(&h));
    has(&plain(&p, C32), "(input.position).xyzw");
}

#[test]
fn mov_mul_mad_and_constants() {
    let mov = prog(&[opc(0x01) | ALL | insrc(1) | END, INPUT | SWZ | ALWAYS, 0, 0]);
    let h = plain(&mov, C32);
    has(&h, "r0.xyzw =");
    has(&h, "input.col0");
    has(&h, "float4 main(PSInput input) : SV_TARGET {");
    has(
        &h,
        "    float4 _o = r0;\n    return (_o == _o) ? _o : (float4)0;\n}\n",
    );
    lacks(&h, "rsx_nan0");

    let mul = prog(&[
        opc(0x02) | XY | outreg(1) | END,
        reg(0) | SWZ | ALWAYS,
        reg(0) | SWZ,
        0,
    ]);
    let h = plain(&mul, C32);
    has(&h, "r1.xy =");
    has(&h, "(r0).xyzw) * ((r0).xyzw)");

    let mad = prog(&[
        opc(0x04) | ALL | (1 << 31) | END,
        reg(0) | SWZ | ALWAYS,
        CONST | SWZ,
        reg(0) | SWZ,
        f(0.5),
        f(0.25),
        f(0.0),
        f(1.0),
    ]);
    let h = plain(&mad, C32);
    has(&h, "saturate(");
    has(&h, "float4(0.5,0.25,0,1)");
    let s = buffered(&mad, C32);
    assert_eq!(s.constants, 1);
    has(&s.hlsl, "fp_constants[0]");
}

#[test]
fn texture_and_shadow_fetch() {
    let p = prog(&[
        opc(0x17) | ALL | insrc(4) | texu(3) | END,
        INPUT | SWZ | ALWAYS,
        0,
        0,
    ]);
    let h = plain(&p, C32);
    has(&h, "rsx_tex[3].Sample(rsx_samp[3]");
    has(&h, "input.tc0");
    let tex = TexState {
        shadow_mask: 1 << 3,
        ..TexState::default()
    };
    let h = run(
        &p,
        &Options {
            ctrl: C32,
            tex,
            ..Options::default()
        },
    );
    has(&h, "rsx_shadow_3(((input.tc0).xyzw).xyz, 0)");
    has(
        &h,
        "#define RSX_SH_FN rsx_shadow_3\n#define RSX_SH_T rsx_tex[3]\n#define RSX_SH_S rsx_samp[3]\n",
    );
    has(&h, "RSX_SH_T.GatherRed(RSX_SH_S,");
    lacks(&h, "Texture2D t,");
    lacks(&h, "SamplerState s,");
}

#[test]
fn negate_abs_and_export_file() {
    let p = prog(&[
        opc(0x01) | ALL | END,
        reg(1) | SWZ | (1 << 17) | (1 << 29) | ALWAYS,
        0,
        0,
    ]);
    has(&plain(&p, C32), "-(abs((r1).xyzw))");
    let p = prog(&[
        opc(0x01) | ALL | insrc(1) | HALF | END,
        INPUT | SWZ | ALWAYS,
        0,
        0,
    ]);
    has(&plain(&p, C16), "float4 _o = h0;");
    has(&plain(&p, C32), "float4 _o = r0;");
}

#[test]
fn multiple_render_targets() {
    let p = prog(&[
        opc(0x01) | ALL | insrc(1),
        INPUT | SWZ | ALWAYS,
        0,
        0,
        opc(0x01) | ALL | insrc(2) | outreg(2) | END,
        INPUT | SWZ | ALWAYS,
        0,
        0,
    ]);
    let h = plain(&p, C32);
    has(
        &h,
        "struct PSOutput {\n    float4 t0 : SV_TARGET0;\n    float4 t1 : SV_TARGET1;\n};\n",
    );
    has(&h, "PSOutput main(PSInput input) {");
    has(
        &h,
        "    float4 _o0 = r0;\n    _out.t0 = (_o0 == _o0) ? _o0 : (float4)0;",
    );
    has(
        &h,
        "    float4 _o1 = r2;\n    _out.t1 = (_o1 == _o1) ? _o1 : (float4)0;",
    );
    has(&h, "    return _out;\n}\n");
    lacks(&h, "SV_TARGET2");
    let a = alpha_test(&h, 0x204, 0.5).unwrap().unwrap();
    has(&a, "PSOutput _rsx_out = _out;");
    has(&a, "if (!(_rsx_out.t0.a > _rsx_alpha_ref)) discard;");
    let h = plain(&p, C16);
    lacks(&h, "PSOutput");
    has(&h, "float4 _o = h0;");

    let p = prog(&[
        opc(0x01) | ALL | insrc(1) | outreg(3) | END,
        INPUT | SWZ | ALWAYS,
        0,
        0,
    ]);
    let h = plain(&p, C32);
    has(&h, "float4 t0 : SV_TARGET0;");
    has(&h, "float4 t2 : SV_TARGET2;");
    has(&h, "float4 _o2 = r3;");
    lacks(&h, "SV_TARGET3");
}

#[test]
fn structural_hash_separates_export_registers() {
    let single = prog(&[opc(0x01) | ALL | insrc(1) | END, INPUT | SWZ | ALWAYS, 0, 0]);
    let mrt = prog(&[
        opc(0x01) | ALL | insrc(1) | outreg(2) | END,
        INPUT | SWZ | ALWAYS,
        0,
        0,
    ]);
    let seed = 1_469_598_103_934_665_603;
    let (hs, hm) = (structural_hash(&single, seed), structural_hash(&mrt, seed));
    assert!(hs != 0 && hm != 0 && hs != hm);
    assert_eq!(hs, structural_hash(&single, seed));
}

/// IFE with an else: each side in its own block, in order.
#[test]
fn if_else_blocks() {
    let p = prog(&[
        opc(0x02),
        1 << 20,
        (1 << 31) | (32 >> 2),
        48 >> 2,
        opc(0x01) | ALL | insrc(1),
        INPUT | SWZ | ALWAYS,
        0,
        0,
        opc(0x01) | ALL | insrc(2),
        INPUT | SWZ | ALWAYS,
        0,
        0,
        opc(0x3C) | ALL | outreg(1) | END,
        reg(0) | SWZ | ALWAYS,
        0,
        0,
    ]);
    let h = plain(&p, C32);
    let at = |n: &str| h.find(n).unwrap_or_else(|| panic!("missing {n:?} in\n{h}"));
    let order = [
        at("    if (cc0.x > 0.0) {\n"),
        at("input.col0"),
        at("    } else {\n"),
        at("input.col1"),
        at("float4(1.0, "),
    ];
    assert!(order.is_sorted(), "{h}");
    lacks(&h, "flow-control op skipped");
    lacks(&h, "unhandled FP opcode");
}

#[test]
fn volume_units() {
    let tex = |op| {
        prog(&[
            opc(op) | ALL | insrc(4) | texu(0) | END,
            INPUT | SWZ | ALWAYS,
            0,
            0,
        ])
    };
    let o = Options {
        ctrl: C32,
        buffered: true,
        vol_mask: 1,
        ..Options::default()
    };
    let h = run(&tex(0x17), &o);
    has(&h, "Texture3D   rsx_tex0 : register(t0);");
    has(&h, "rsx_tex0.Sample(rsx_samp[0], ((input.tc0).xyzw).xyz)");
    has(
        &run(&tex(0x18), &o),
        "rsx_tex0.Sample(rsx_samp[0], ((input.tc0).xyzw).xyz / ((input.tc0).xyzw).w)",
    );
    has(
        &run(&tex(0x17), &Options { vol_mask: 0, ..o }),
        "rsx_tex[0].Sample(rsx_samp[0], ((input.tc0).xyzw).xy)",
    );
}

/// 256 predicated CC-writing instructions: past 32 KiB of text, all decoded.
#[test]
fn large_program() {
    let mut w = Vec::new();
    for i in 0..256 {
        let end = if i == 255 { END } else { 0 };
        let op = if i == 0 { opc(0x01) } else { opc(0x04) };
        let cond = if i == 0 { ALWAYS } else { 1 << 20 };
        w.extend([
            op | ALL | insrc(1) | (1 << 8) | end,
            INPUT | SWZ | cond,
            reg(0) | SWZ,
            reg(1) | SWZ,
        ]);
    }
    let s = decompile(
        &prog(&w),
        &Options {
            cap: HLSL_BUFFER_SIZE,
            ..Options::default()
        },
    )
    .unwrap();
    assert_eq!(s.instrs, 256);
    assert!(s.hlsl.len() > 32768);
    has(&s.hlsl, "return (_o == _o) ? _o");
}

#[test]
fn predicated_write_selects() {
    let p = prog(&[
        opc(0x01) | ALL | insrc(1) | END,
        INPUT | SWZ | (1 << 20) | (1 << 23) | (2 << 25) | (3 << 27),
        0,
        0,
    ]);
    let h = plain(&p, C32);
    has(&h, "r0.xyzw = (_p.xyzw != 0.0) ? _v.xyzw : r0.xyzw;");
    lacks(&h, "lerp(");
}

#[test]
fn depth_export() {
    let p = prog(&[
        opc(0x01) | ALL | outreg(1) | insrc(4),
        INPUT | SWZ | ALWAYS,
        0,
        0,
        opc(0x01) | ALL | insrc(1) | END,
        INPUT | SWZ | ALWAYS,
        0,
        0,
    ]);
    let h = plain(&p, C32 | 0xE);
    has(&h, "    float d : SV_Depth;\n");
    has(&h, "PSOutput main(PSInput input) {");
    has(&h, "_out.t0 = (_o0 == _o0) ? _o0 : (float4)0;");
    has(
        &h,
        "    _out.d = min((round(saturate(r1.z) * 16777215.0) + 1.0) / 16777215.0, 1.0);\n",
    );
    let h = plain(&p, C32);
    lacks(&h, "SV_Depth");
    has(&h, "float4 main(PSInput input) : SV_TARGET {");
}

#[test]
fn sign_expansion_and_gamma() {
    let tex = |bx2: bool| {
        prog(&[
            opc(0x17) | ALL | insrc(4) | texu(0) | if bx2 { 1 << 21 } else { 0 } | END,
            INPUT | SWZ | ALWAYS,
            0,
            0,
        ])
    };
    let with = |p: &[u8], gamma: Option<&[u8; 16]>, expand: &[u8; 16]| {
        run(
            p,
            &Options {
                ctrl: C32,
                buffered: true,
                gamma,
                expand: Some(expand),
                ..Options::default()
            },
        )
    };
    let mut ex = [0u8; 16];
    ex[0] = 7;
    let p = tex(true);
    assert_eq!(expand_units(&p, &ex), 1);
    let h = with(&p, None, &ex);
    has(
        &h,
        "_rsx_expand_input(rsx_tex[0].Sample(rsx_samp[0], ((input.tc0).xyzw).xy), 15u, true)",
    );
    has(
        &h,
        "float4 _rsx_expand_input(float4 v, uint mask, bool bx2)",
    );
    has(&h, "v * 2.0 - 1.0");
    ex[0] = 0;
    assert_eq!(expand_units(&p, &ex), 0);
    assert_eq!(bx2_units(&p), 1);
    let h = with(&p, None, &ex);
    has(
        &h,
        "_rsx_expand_input(rsx_tex[0].Sample(rsx_samp[0], ((input.tc0).xyzw).xy), 15u, true)",
    );
    assert_eq!(
        h,
        run(
            &p,
            &Options {
                ctrl: C32,
                buffered: true,
                ..Options::default()
            }
        )
    );

    ex[0] = 7;
    let p = tex(false);
    assert_eq!(expand_units(&p, &ex), 1);
    let h = with(&p, None, &ex);
    has(
        &h,
        "_rsx_expand_input(rsx_tex[0].Sample(rsx_samp[0], ((input.tc0).xyzw).xy), 7u, false)",
    );
    has(&h, "(floor(v * 255.0 + 0.5) - 128.0) / 127.0");
    let mut g = [0u8; 16];
    g[0] = 7;
    ex[0] = 0xF;
    has(
        &with(&p, Some(&g), &ex),
        "_rsx_expand_input(_rsx_gamma_input(rsx_tex[0].Sample(rsx_samp[0], ((input.tc0).xyzw).xy), 7u), 8u, false)",
    );
    g[0] = 0xF;
    lacks(&with(&p, Some(&g), &ex), "_rsx_expand_input(rsx_tex");
    let h = with(&tex(true), Some(&g), &ex);
    has(
        &h,
        "_rsx_expand_input(rsx_tex[0].Sample(rsx_samp[0], ((input.tc0).xyzw).xy), 15u, true)",
    );
    lacks(&h, "_rsx_gamma_input(");
    ex[0] = 0x13;
    has(
        &with(&p, None, &ex),
        "_rsx_expand_input(rsx_tex[0].Sample(rsx_samp[0], ((input.tc0).xyzw).xy), 19u, false)",
    );
}

#[test]
fn perspective_corrected_texcoord() {
    let mut w = [
        opc(0x17) | ALL | insrc(6) | texu(0) | END,
        INPUT | SWZ | ALWAYS,
        0,
        1 << 31,
    ];
    let h = plain(&prog(&w), C32);
    has(&h, "(input.tc2 * _rsx_inv_w(input.position))");
    has(&h, "#define _rsx_inv_w(p)");
    w[3] = 0;
    let h = plain(&prog(&w), C32);
    has(&h, "((input.tc2).xyzw).xy");
    lacks(&h, "_rsx_inv_w");
}

/// The sample-grid pass on text with the `_rsx_wpos` read it looks for. The decompiler no
/// longer writes that form (WPOS is scaled by `fp_alpha.yw`), so on its own output the pass
/// changes nothing, as in C.
#[test]
fn wpos_grid_pass() {
    let h = "float4 main(PSInput input) : SV_TARGET {\n    r0 = _rsx_wpos(input.position) * _rsx_inv_w(input.position);\n}\n";
    assert_eq!(wpos_grid(h, 1, 1), Ok(None));
    assert_eq!(wpos_grid(h, 0, 1), Err(Unpatchable));
    let g = wpos_grid(h, 2, 1).unwrap().unwrap();
    has(
        &g,
        "float4 main(PSInput input) : SV_TARGET {\n    input.position.xy = floor(input.position.xy / float2(2, 1)) + 0.5;\n",
    );
    has(&g, "_rsx_inv_w(input.position)");
    assert_eq!(wpos_grid(&g, 2, 1), Err(Unpatchable));
    let m = h.replace(
        "float4 main(PSInput input) : SV_TARGET {",
        "PSOutput main(PSInput input) {",
    );
    has(
        &wpos_grid(&m, 2, 2).unwrap().unwrap(),
        "PSOutput main(PSInput input) {\n    input.position.xy = floor(input.position.xy / float2(2, 2)) + 0.5;\n",
    );
    let wpos = prog(&[opc(0x01) | ALL | insrc(0) | END, INPUT | SWZ | ALWAYS, 0, 0]);
    let d = buffered(&wpos, C32).hlsl;
    lacks(&d, "_rsx_wpos");
    assert_eq!(wpos_grid(&d, 2, 2), Ok(None));
}

#[test]
fn input_precision_modifiers() {
    let range = [
        None,
        Some("-65504.0, 65504.0"),
        Some("-2.0, 2.0"),
        Some("-1.0, 1.0"),
        Some("0.0, 1.0"),
        None,
        None,
        None,
    ];
    for slot in 0..3 {
        for (v, r) in (0u32..).zip(range) {
            let p = prog(&[
                opc(0x04) | ALL | outreg(1) | END,
                reg(0) | SWZ | ALWAYS,
                reg(0) | SWZ | (v << (19 + 3 * slot)),
                reg(0) | SWZ,
            ]);
            let h = plain(&p, C32);
            match r {
                Some(r) => has(&h, &format!("clamp((r0).xyzw, {r})")),
                None => lacks(&h, "clamp("),
            }
        }
    }
    let p = prog(&[
        opc(0x02) | ALL | outreg(1) | END,
        reg(0) | SWZ | ALWAYS | (1 << 29) | (1 << 17),
        reg(0) | SWZ | (3 << 19),
        0,
    ]);
    has(&plain(&p, C32), "-(clamp(abs((r0).xyzw), -1.0, 1.0))");
}

#[test]
fn soft_particle_fade() {
    let k = f(0.25);
    let mut w = [
        opc(0x17) | ALL | outreg(1) | insrc(4) | texu(0),
        INPUT | SWZ | ALWAYS,
        0,
        0,
        opc(0x17) | ALL | outreg(5) | insrc(5) | texu(1),
        INPUT | SWZ | ALWAYS,
        0,
        0,
        opc(0x03) | ALL | outreg(5),
        reg(5) | SWZ | ALWAYS,
        CONST | SWZ | (1 << 17),
        0,
        k,
        k,
        k,
        k,
        opc(0x02) | ALL | END,
        reg(1) | SWZ | ALWAYS,
        reg(5) | SWZ | (1 << 18) | (3 << 22),
        0,
    ];
    let s = decompile(
        &prog(&w),
        &Options {
            ctrl: C32,
            ..Options::default()
        },
    )
    .unwrap();
    assert_eq!(s.instrs, 4);
    has(
        &s.hlsl,
        "    { float4 _v = (float4)(rsx_tex[0].Sample(rsx_samp[0], ((input.tc0).xyzw).xy)); r1.xyzw = _v.xyzw; }\n    { float4 _v = (float4)(rsx_tex[1].Sample(rsx_samp[1], ((input.tc1).xyzw).xy)); r5.xyzw = _v.xyzw; }\n    { float4 _v = (float4)(((r5).xyzw) + (-((float4(0.25,0.25,0.25,0.25)).xyzw))); r5.xyzw = _v.xyzw; }\n    { float4 _v = (float4)(((r1).xyzw) * (clamp(abs((r5).xyzw), -1.0, 1.0))); r0.xyzw = _v.xyzw; }\n",
    );
    has(&s.hlsl, "    float4 _o = r0;\n");
    w[18] = reg(5) | SWZ | (1 << 18);
    let h = plain(&prog(&w), C32);
    has(&h, "(((r1).xyzw) * (abs((r5).xyzw)))");
    lacks(&h, "clamp(");
}

/// The C entry points: a result that does not fit leaves the text as it was, and a
/// buffer too small for the program fails cleanly.
#[test]
fn c_entry_points_respect_capacity() {
    use std::ffi::{CStr, c_char};
    let p = prog(&[opc(0x01) | ALL | insrc(0) | END, INPUT | SWZ | ALWAYS, 0, 0]);
    let mut buf = vec![0 as c_char; HLSL_BUFFER_SIZE];
    let text =
        "float4 main(PSInput input) : SV_TARGET {\n    return _rsx_wpos(input.position);\n}\n";
    for (d, s) in buf.iter_mut().zip(text.bytes()) {
        *d = s as c_char;
    }
    let before = std::ffi::CString::new(text).unwrap();
    let short = text.len() as u32 + 8;
    // SAFETY: `p` and `buf` are live for their lengths; `short` is within `buf`.
    unsafe {
        assert_eq!(
            ffi::rsx_fp_apply_wpos_grid(buf.as_mut_ptr(), short, 2, 1),
            -1
        );
        assert_eq!(CStr::from_ptr(buf.as_ptr()), before.as_c_str());
        assert_eq!(
            ffi::rsx_fp_apply_wpos_grid(buf.as_mut_ptr(), buf.len() as u32, 1, 1),
            0
        );
        assert_eq!(
            ffi::rsx_fp_apply_alpha_test(buf.as_mut_ptr(), buf.len() as u32, 0x207, 0.5),
            0
        );
        let mut n = 0u32;
        let r = ffi::rsx_fp_decompile_buffered_ex(
            p.as_ptr(),
            p.len() as u32,
            C32,
            0,
            buf.as_mut_ptr(),
            buf.len() as u32,
            &raw mut n,
        );
        assert_eq!(r, 1);
        assert_eq!(
            ffi::rsx_fp_apply_alpha_test(buf.as_mut_ptr(), buf.len() as u32, 0x204, 0.5),
            1
        );
        assert_eq!(
            ffi::rsx_fp_decompile(p.as_ptr(), p.len() as u32, C32, buf.as_mut_ptr(), 64),
            -1
        );
        assert_eq!(buf[0], 0);
    }
}

/// Behaviour change: the unnormalised-coordinate pass that runs out of room leaves the text
/// as it was. The C returned -1 with some sites scaled and the rest renamed `rsx_TEX`, a
/// shader that no longer compiled.
#[test]
fn unnorm_scale_out_of_room_leaves_text() {
    use std::ffi::{CStr, c_char};
    let text = "a = rsx_tex[2].Sample(rsx_samp[2], uv);\nb = rsx_tex[2].Sample(rsx_samp[2], uv);\n";
    let (s, n) = unnorm_scale(text, 1 << 2, None, 0, 0);
    assert_eq!(n, 2);
    assert_eq!(s.matches("uv * fp_texp[2].xy)").count(), 2);
    let mut buf: Vec<c_char> = text.bytes().map(|b| b as c_char).collect();
    buf.push(0);
    let cap = buf.len() + " * fp_texp[2].xy".len();
    buf.resize(cap, 0);
    // SAFETY: `buf` holds `cap` bytes with the text NUL-terminated.
    unsafe {
        assert_eq!(
            ffi::rsx_fp_apply_unnorm_scale(
                buf.as_mut_ptr(),
                cap as u32,
                1 << 2,
                std::ptr::null(),
                0,
                0
            ),
            -1
        );
        assert_eq!(CStr::from_ptr(buf.as_ptr()).to_str().unwrap(), text);
    }
}

#[test]
fn srgb_output_wraps_every_target() {
    let p = prog(&[
        opc(0x01) | ALL | insrc(1),
        INPUT | SWZ | ALWAYS,
        0,
        0,
        opc(0x01) | ALL | insrc(2) | outreg(2) | END,
        INPUT | SWZ | ALWAYS,
        0,
        0,
    ]);
    let s = srgb_output(&plain(&p, C32)).unwrap();
    has(
        &s,
        "_rsx_color_out.t0 = _rsx_srgb_output(_rsx_color_out.t0);",
    );
    has(
        &s,
        "_rsx_color_out.t1 = _rsx_srgb_output(_rsx_color_out.t1);",
    );
    assert_eq!(srgb_output(&s), Err(Unpatchable));
}

#[test]
fn nonfinite_constants_are_zeroed_and_counted() {
    let before = ffi::g_rsx_fp_nonfinite_constants.load(std::sync::atomic::Ordering::Relaxed);
    assert_eq!(sanitize(f32::NAN.to_bits()), 0);
    assert_eq!(sanitize(f32::INFINITY.to_bits()), 0);
    assert_eq!(sanitize(1.5f32.to_bits()), 1.5f32.to_bits());
    assert!(
        ffi::g_rsx_fp_nonfinite_constants.load(std::sync::atomic::Ordering::Relaxed) >= before + 2
    );
}

/// Zolar Forest's shrubs: output alpha `fade - texture alpha`, tested EQUAL 0 on an RGBA8
/// target. The RSX tests the stored alpha, so a negative alpha passes; the raw float test
/// discarded every shrub fragment.
#[test]
fn buffered_alpha_test_compares_the_stored_alpha() {
    let p = prog(&[
        opc(0x01) | ALL | insrc(1) | outreg(0) | END,
        INPUT | SWZ | ALWAYS,
        0,
        0,
    ]);
    let h = plain(&p, C32);
    let a = alpha_test_buffered(&h, 0x202).unwrap().unwrap();
    has(&a, "const float _rsx_q = fp_alpha.z;");
    has(&a, "round(saturate(_rsx_out.a) * _rsx_q)");
    has(&a, "round(fp_alpha.x * _rsx_q)");
    has(&a, "if (!(_rsx_a.a == _rsx_alpha_ref)) discard;");
    lacks(&a, "_rsx_out.a == _rsx_alpha_ref");
    assert!(balanced(&a));
    // UNORM8 targets quantize; W16Z16Y16X16, X32 and W32Z32Y32X32 compare as stored.
    assert!((alpha_scale(8) - 255.0).abs() < f32::EPSILON);
    assert!((alpha_scale(5) - 255.0).abs() < f32::EPSILON);
    for f in [11, 12, 13] {
        assert!(alpha_scale(f).abs() < f32::EPSILON);
    }
    // X8B8G8R8 and A8B8G8R8 are as 8-bit as A8R8G8B8.
    for f in [8, 14, 15, 16] {
        assert!((alpha_scale(f) - 255.0).abs() < f32::EPSILON);
        assert!((alpha_ref(0x1234_5680, f) - 128.0 / 255.0).abs() < f32::EPSILON);
    }
    assert!((alpha_ref(0x3C00, 11) - 1.0).abs() < f32::EPSILON);
    for f in [12, 13] {
        assert!((alpha_ref(1.5f32.to_bits(), f) - 1.5).abs() < f32::EPSILON);
    }
    // The constant-reference form (no fp_alpha) stays a float test.
    let c = alpha_test(&h, 0x202, 0.0).unwrap().unwrap();
    lacks(&c, "fp_alpha");
}

const SIZES: [[u32; 3]; 16] = [[640, 320, 4]; 16];

/// A texel-space unit's coordinate is scaled in every kind of fetch, never the bias, level or
/// shadow reference beside it.
#[test]
fn every_fetch_of_a_texel_space_unit_is_scaled() {
    let xy = " * float2(0.0015625, 0.003125)";
    let one = |call: &str| {
        let text = format!(
            "float d(float2 uv) {{ return rsx_tex[2].SampleLevel(rsx_samp[2], uv, 0.0).r; }}\nfloat4 main(PSInput i) {{\n    a = {call};\n}}\n"
        );
        let (s, n) = unnorm_scale(&text, 1 << 2, Some(&SIZES), 0, 0);
        assert_eq!(n, 1, "{call}");
        assert!(s.contains("rsx_samp[2], uv, 0.0)"), "the helper stays: {s}");
        s
    };
    let s = one("rsx_tex[2].SampleBias(rsx_samp[2], (f(a, b)).xy, (c).x)");
    assert!(s.contains(&format!("(f(a, b)).xy{xy}, (c).x)")), "{s}");
    let s = one("rsx_tex[2].SampleLevel(rsx_samp[2], (a).xy, (c).x)");
    assert!(s.contains(&format!("(a).xy{xy}, (c).x)")), "{s}");
    let s = one("rsx_tex[2].SampleGrad(rsx_samp[2], (a).xy, (b).xy, (c).xy)");
    assert!(
        s.contains(&format!("(a).xy{xy}, (b).xy{xy}, (c).xy{xy})")),
        "{s}"
    );
    let s = one("rsx_shadow_2((a).xyz / (a).w, 3)");
    assert!(
        s.contains("(a).xyz / (a).w * float3(0.0015625, 0.003125, 1.0), 3)"),
        "{s}"
    );
    // The dynamic mode's scale holds more than the size: those fetches stay as they were.
    let text = "float4 main(PSInput i) { a = rsx_shadow_2((a).xyz, 3); }";
    assert_eq!(unnorm_scale(text, 1 << 2, None, 0, 0), (text.to_owned(), 0));
}

#[test]
fn a_volume_without_sizes_keeps_three_coordinates() {
    let text = "float4 main(PSInput i) { a = rsx_tex2.Sample(rsx_samp[2], (a).xyz); }";
    let (s, _) = unnorm_scale(text, 1 << 2, None, 0, 1 << 2);
    assert!(s.contains("(a).xyz * float3(fp_texp[2].xy, 1.0))"), "{s}");
}

/// `_bx2` on a BIASED, gamma unit: x*2-1 once, of the stored value.
#[test]
fn bx2_expands_once() {
    let tex = |flags: u32| {
        prog(&[
            opc(op::TEX) | texu(2) | insrc(4) | ALL | END | flags,
            INPUT | SWZ | ALWAYS,
            0,
            0,
        ])
    };
    let mut o = Options::default();
    o.tex.biased_mask = 1 << 2;
    o.tex.gamma_mask = 0xF << 8;
    let s = run(&tex(EXP_TEX), &o);
    let call = s
        .lines()
        .find(|l| l.contains(", 15u, true)"))
        .expect("expanded");
    assert!(
        !call.contains("* 2.0 - 1.0") && !call.contains("rsx_gamma("),
        "{call}"
    );
    let s = run(&tex(0), &o);
    assert!(s.contains("* 2.0 - 1.0)") && s.contains("rsx_gamma("));
}

/// The compare helper names the texture the preamble declares, in every declaration style.
#[test]
fn a_shadow_helper_uses_the_declared_texture() {
    let mut sh = [ShadowDesc::default(); 16];
    sh[3].enabled = 1;
    sh[3].func = 3;
    let p = prog(&[
        opc(op::TEX) | texu(3) | insrc(4) | ALL | END,
        INPUT | SWZ | ALWAYS,
        0,
        0,
    ]);
    for (array, name) in [(true, "rsx_tex[3]."), (false, "rsx_tex3.")] {
        let mut o = Options {
            cube_mask: 1,
            shadow: Some(&sh),
            ..Options::default()
        };
        o.tex.cube_array = array;
        let s = run(&p, &o);
        assert!(s.contains(&format!("float depth = {name}")), "{s}");
    }
}

/// A walk over a program that arrives in pieces finds what the passes find one by one.
#[test]
fn one_walk_finds_what_each_pass_does() {
    let seed = 1_469_598_103_934_665_603;
    let mut r = 0x2545_F491_4F6C_DD1D_u64;
    let mut next = || {
        r ^= r << 13;
        r ^= r >> 7;
        r ^= r << 17;
        (r >> 16) as u32
    };
    let (mut ended, mut with_constants) = (0, 0);
    for round in 0..2000 {
        let instrs = if round % 100 == 0 {
            2100
        } else {
            1 + next() % 12
        };
        let mut p = Vec::new();
        for i in 0..instrs {
            // Constants in each of the sources, fetches, branches, and at times no END.
            let last = u32::from(i + 1 == instrs && next() % 8 != 0);
            p.push(next() & !END | last);
            let constant = round % 100 == 0 || next() % 3 == 0;
            for _ in 0..3 {
                p.push(next() & !3 | if constant { CONST } else { INPUT });
            }
            if constant {
                p.extend([next(), next(), 0x7FC0_0000, 1.5f32.to_bits()]);
            }
        }
        let code = prog(&p);
        let (mut walk, mut constants) = (Walk::new(seed), vec![]);
        let step = 16 * (1 + next() as usize % 20);
        let mut have = 0;
        let end = loop {
            have = (have + step).min(code.len());
            let end = walk.on(&code[..have], |c| constants.push(c.map(sanitize)));
            if end.is_some() || have == code.len() {
                break end;
            }
        };
        assert_eq!(end.unwrap_or(0) as u32, program_size(&code));
        let Some(end) = end else { continue };
        ended += 1;
        let code = &code[..end];
        assert_eq!(walk.sampled, texture_mask(code));
        assert_eq!(walk.structure(), structural_hash(code, seed));
        with_constants += u32::from(!constants.is_empty());
        // None for one with too many, which the walk keeps as many of as there may be.
        let all = super::constants(code).unwrap_or_else(|| constants.clone());
        assert_eq!(constants, all);
    }
    assert!(ended > 1000 && with_constants > 500);
}

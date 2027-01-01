//! The layouts and numbers that Rust has its own copies of (`crates/runtime/src/rsx`, `crates/mesh` and
//! `crates/gpu-replay`, which wrap the draw backend's slots by index), held to the C headers by the C
//! compiler.
#![cfg(unix)]

use perihelion_ctests::{Build, Scratch};
use std::fmt::Write as _;

/// C constants: `texreplace.rs`'s `FMT_*` and `draw::render_state::surface_format`, `engine::backend`'s
/// `clear_depth`, and a draw's units.
const NUMBERS: &str = "
    RSX_BE_FMT_R8G8B8A8 3, RSX_BE_FMT_BC1 4, RSX_BE_FMT_BC2 5, RSX_BE_FMT_BC3 6, RSX_BE_FMT_R16G16B16A16F 10,
    RSX_BE_FMT_R32F 11, RSX_BE_FMT_R32G32B32A32F 12, RSX_BE_FMT_BC5 13, RSX_BE_FMT_BC7 14,
    RSX_BE_FMT_ASTC_4X4 15, RSX_BE_FMT_BC4 16,
    RSX_BE_CLEAR_DEPTH 1, RSX_BE_CLEAR_STENCIL 2,
    RSX_MAX_TEXTURES 16, RSX_BE_MAX_TEXTURES 16";

/// C structs: the bytes each number counts, the size, and where fields are.
const LAYOUTS: [(&str, u32, u32, &str); 4] = [
    // The table's slots, by which geometry.rs and hook.rs wrap them.
    (
        "rsx_draw_backend",
        8,
        59,
        "shutdown 2, pipeline_create 16, bind_targets 18, bind_pipeline 19, draw 29, geom_upload 36,
        geom_release 37, draw_cached 38, draw_cached_vi 40, draw_cached_vi16 51, geom_failed 54, geom_reset 55,
        draw_cached_kept16 57, put_scene 58",
    ),
    // draw::RenderState.
    (
        "rsx_be_render_state",
        1,
        152,
        "blend_enable 16, depth_test 44, color_mask 68, depth_clamp 96, s_func 100, bs_func 124,
        poly_offset_fill 140, poly_bias 148",
    ),
    // be_proxy::backend::SamplerDesc.
    (
        "rsx_be_sampler_desc",
        1,
        20,
        "wrap_s 4, min_lod 8, border 16",
    ),
    // rsx::dispatch::Rsx.
    (
        "rsx_dispatch",
        1,
        148_176,
        "const_dirty_lo 82436, tex_gen 82444, vtex_gen 82512, state_gen 82516, sink 82520, in_begin_end 82592,
        imm_attr_mask 82616, seen 82620, inline_data 148160, inline_cap 148168",
    ),
];

/// The names and numbers of a list.
fn pairs(list: &str) -> impl Iterator<Item = (&str, u32)> {
    list.split(',').map(|p| {
        let (name, n) = p.trim().split_once(' ').expect("a name and a number");
        (name, n.parse().expect("a number"))
    })
}

/// The draw backend's table, its states and the register file are laid out in C as Rust has them.
#[test]
fn rsx_layouts() {
    let mut c = String::from(
        "#include \"libs/video/rsx_dispatch.h\"\n#include \"libs/video/rsx_draw_engine.h\"\n#include <stddef.h>\n",
    );
    let mut claim = |what: &str, is: u32| {
        writeln!(c, "_Static_assert({what} == {is}, \"{what}\");").expect("a string");
    };
    pairs(NUMBERS).for_each(|(name, is)| claim(name, is));
    for (name, unit, size, fields) in LAYOUTS {
        claim(&format!("sizeof({name})"), size * unit);
        pairs(fields).for_each(|(f, at)| claim(&format!("offsetof({name}, {f})"), at * unit));
    }
    let s = Scratch::new(env!("CARGO_TARGET_TMPDIR"), "rsx_layouts");
    let holds = |c: &str| {
        let file = s.write("layouts.c", c);
        Build::c().path(file).inc(&["."]).syntax_only()
    };
    assert_eq!(holds(&c), Ok(()));
    // The compiler does look.
    c.push_str("_Static_assert(sizeof(rsx_draw_backend) == 1, \"wrong\");\n");
    assert!(holds(&c).is_err());
}

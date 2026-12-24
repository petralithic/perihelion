//! Fragment-program division: what the decompiler emits for RCP, DIV and the `1/w` of a
//! window-position read.
//!
//! Ported from ps3recomp's `libs/video/rsx_fp_decompiler.c`, MIT, see CREDITS.md, with
//! upstream #601's opt-in guard. `RSX_FP_SAFE_DIV=1` makes each division by zero give 0
//! instead of an infinity or NaN that then spreads through a whole post-process pass. Off (the
//! default), the shader text is the same as before, byte for byte, so every shader key and
//! cached pipeline stays the same.

use std::ffi::CStr;
use std::fmt::Write as _;
use std::sync::OnceLock;

/// Whether `RSX_FP_SAFE_DIV=1` guards the divisions. Read once.
#[must_use]
pub fn safe() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("RSX_FP_SAFE_DIV")
            .is_some_and(|v| v.as_encoded_bytes().first() == Some(&b'1'))
    })
}

/// `RCP a`: the reciprocal of `a.x`.
pub fn rcp(out: &mut String, a: &str, safe: bool) {
    let _ = if safe {
        write!(out, "(({a}).x != 0.0 ? 1.0 / ({a}).x : 0.0)")
    } else {
        write!(out, "(1.0 / ({a}).x)")
    };
}

/// `DIV a, b`: every component of `a` over `b.x`.
pub fn div(out: &mut String, a: &str, b: &str, safe: bool) {
    let _ = if safe {
        write!(out, "(({b}).x != 0.0 ? ({a}) / ({b}).x : (float4)0.0)")
    } else {
        write!(out, "({a}) / ({b}).x")
    };
}

/// The `_rsx_inv_w` macro a window-position read uses. Vulkan and Metal give `1/w` already
/// (`RSX_FRAGCOORD_W_IS_RCP`); D3D gives `w`.
#[must_use]
pub const fn inv_w_define(safe: bool) -> &'static CStr {
    if safe {
        c"#ifdef RSX_FRAGCOORD_W_IS_RCP
#define _rsx_inv_w(p) ((p).w)
#else
#define _rsx_inv_w(p) ((p).w != 0.0 ? (1.0 / (p).w) : 0.0)
#endif
"
    } else {
        c"#ifdef RSX_FRAGCOORD_W_IS_RCP
#define _rsx_inv_w(p) ((p).w)
#else
#define _rsx_inv_w(p) (1.0 / (p).w)
#endif
"
    }
}

#[cfg(test)]
mod tests {
    use super::{div, inv_w_define, rcp};

    /// Off, the text is what the C decompiler emitted, byte for byte (shader keys unchanged).
    #[test]
    fn off_matches_the_old_c() {
        let mut s = String::new();
        rcp(&mut s, "r0", false);
        assert_eq!(s, "(1.0 / (r0).x)");
        s.clear();
        div(&mut s, "r0", "r1.yyyy", false);
        assert_eq!(s, "(r0) / (r1.yyyy).x");
        assert_eq!(
            inv_w_define(false).to_str().unwrap(),
            "#ifdef RSX_FRAGCOORD_W_IS_RCP\n#define _rsx_inv_w(p) ((p).w)\n#else\n#define _rsx_inv_w(p) (1.0 / (p).w)\n#endif\n"
        );
    }

    #[test]
    fn on_guards_each_division() {
        let mut s = String::new();
        rcp(&mut s, "r0", true);
        assert_eq!(s, "((r0).x != 0.0 ? 1.0 / (r0).x : 0.0)");
        s.clear();
        div(&mut s, "r0", "r1", true);
        assert_eq!(s, "((r1).x != 0.0 ? (r0) / (r1).x : (float4)0.0)");
        assert!(
            inv_w_define(true)
                .to_str()
                .unwrap()
                .contains("(p).w != 0.0")
        );
    }
}

//! The fragment program decompiler's register files as plain variables.
//!
//! `rsx_fp_decompiler.c` writes a program's body against two arrays, `float4 r[48]` and
//! `float4 h[48]`, zeroed by a loop. The SPIR-V it becomes is not optimised (this build of
//! glslang has no SPIRV-Tools), so the arrays, the loop and every access chain into them reach
//! the driver as written. [`scalarize`] rewrites the body so each register the program names is
//! its own `float4` (`r[3]` becomes `r3`), declared and zeroed once, and the ones it never names
//! are not declared at all. The arithmetic is unchanged: only where the values live.

/// The first two lines of every body the decompiler writes (`rsx_fp_decompiler.c`).
const HEADER: &str = "    float4 r[48]; float4 h[48];\n    [unroll] for (int _i = 0; _i < 48; _i++) { r[_i] = (float4)0; h[_i] = (float4)0; }\n";

const FILES: usize = 48;

/// The body with each register `r[N]`/`h[N]` (N a literal below 48) as the variable `rN`/`hN`,
/// declared once at the top. `None` when the body doesn't start with the decompiler's header or
/// indexes a register file any other way, so the caller keeps it as it is.
pub fn scalarize(body: &str) -> Option<String> {
    let rest = body.strip_prefix(HEADER)?;
    let b = rest.as_bytes();
    let mut used = [[false; FILES]; 2];
    let mut out = String::with_capacity(rest.len());
    let (mut copied, mut i) = (0, 0);
    while i + 1 < b.len() {
        let Some(file) = "rh".bytes().position(|c| c == b[i]) else {
            i += 1;
            continue;
        };
        if b[i + 1] != b'[' || (i > 0 && (b[i - 1].is_ascii_alphanumeric() || b[i - 1] == b'_')) {
            i += 1;
            continue;
        }
        let end = i + 2 + b[i + 2..].iter().take_while(|c| c.is_ascii_digit()).count();
        if !(i + 3..=i + 4).contains(&end) || b.get(end) != Some(&b']') {
            return None;
        }
        let n: usize = rest[i + 2..end].parse().ok().filter(|&n| n < FILES)?;
        used[file][n] = true;
        out.push_str(&rest[copied..=i]);
        out.push_str(&n.to_string()); // `r[05]` is r5, as declared
        copied = end + 1;
        i = end + 1;
    }
    out.push_str(&rest[copied..]);
    let mut decl = String::new();
    for (file, name) in [(0, 'r'), (1, 'h')] {
        let vars: Vec<_> = (0..FILES)
            .filter(|&n| used[file][n])
            .map(|n| format!("{name}{n} = (float4)0"))
            .collect();
        if !vars.is_empty() {
            decl += &format!("    float4 {};\n", vars.join(", "));
        }
    }
    Some(decl + &out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A body after the decompiler's header, scalarized.
    fn s(body: &str) -> Option<String> {
        scalarize(&format!("{HEADER}{body}"))
    }

    #[test]
    fn names_only_the_registers_used() {
        let body = "    float4 cc0 = (float4)0;\n    \
                    { float4 _v = (float4)((h[2]).xyzw) * (r[10]).x; h[0].xyz = _v.xyz; }\n";
        let want = "    float4 r10 = (float4)0;\n    float4 h0 = (float4)0, h2 = (float4)0;\n    \
                    float4 cc0 = (float4)0;\n    \
                    { float4 _v = (float4)((h2).xyzw) * (r10).x; h0.xyz = _v.xyz; }\n";
        assert_eq!(s(body).unwrap(), want);
        // Other arrays keep their indexing; no registers, no declarations.
        let tex = "    r[1] = rsx_tex[3].Sample(rsx_samp[3], fp_constants[0].xy);\n";
        let want = "    float4 r1 = (float4)0;\n    r1 = rsx_tex[3].Sample(rsx_samp[3], fp_constants[0].xy);\n";
        assert_eq!(s(tex).unwrap(), want);
        assert_eq!(
            s("    return (float4)0;\n").unwrap(),
            "    return (float4)0;\n"
        );
    }

    #[test]
    fn refuses_what_it_does_not_know() {
        assert!(scalarize("    float4 r[4];\n").is_none());
        assert!(s("    r[_i] = 0;\n").is_none());
        assert!(s("    r[48] = 0;\n").is_none());
    }
}

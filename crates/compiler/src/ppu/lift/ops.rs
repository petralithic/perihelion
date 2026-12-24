//! Operand-text helpers the translation reads, as `ppu_lifter.py` wrote them.

use regex::Regex;
use std::sync::LazyLock;

/// `_parse_operands`: comma-split, stripped, empty parts dropped.
#[must_use]
pub fn parse_operands(s: &str) -> Vec<&str> {
    s.split(',')
        .map(str::trim)
        .filter(|o| !o.is_empty())
        .collect()
}

/// `_reg_idx`: `r3` → `3`, `f5` → `5`, `v2` → `2`; anything else unchanged.
#[must_use]
pub fn reg_idx(t: &str) -> &str {
    let b = t.as_bytes();
    if b.len() > 1 && matches!(b[0], b'r' | b'f' | b'v') && b[1].is_ascii_digit() {
        let n = b[1..].iter().take_while(|c| c.is_ascii_digit()).count();
        &t[1..=n]
    } else {
        t
    }
}

/// Python's `int(s)` (base 10): surrounding space, a sign, digits with single `_`s between.
#[must_use]
pub fn py_int(s: &str) -> Option<i128> {
    let t = s.trim();
    let (neg, d) = match t.as_bytes().first() {
        Some(b'-') => (true, &t[1..]),
        Some(b'+') => (false, &t[1..]),
        _ => (false, t),
    };
    if d.is_empty()
        || d.starts_with('_')
        || d.ends_with('_')
        || d.contains("__")
        || !d.bytes().all(|c| c.is_ascii_digit() || c == b'_')
    {
        return None;
    }
    let v: i128 = d.replace('_', "").parse().ok()?;
    Some(if neg { -v } else { v })
}

/// Python's `int(s, 16)`.
#[must_use]
pub fn py_hex(s: &str) -> Option<i128> {
    let t = s.trim();
    let (neg, d) = match t.as_bytes().first() {
        Some(b'-') => (true, &t[1..]),
        Some(b'+') => (false, &t[1..]),
        _ => (false, t),
    };
    let d = d
        .strip_prefix("0x")
        .or_else(|| d.strip_prefix("0X"))
        .map_or(d, |r| r.strip_prefix('_').unwrap_or(r));
    if d.is_empty()
        || d.starts_with('_')
        || d.ends_with('_')
        || d.contains("__")
        || !d.bytes().all(|c| c.is_ascii_hexdigit() || c == b'_')
    {
        return None;
    }
    let v = i128::from_str_radix(&d.replace('_', ""), 16).ok()?;
    Some(if neg { -v } else { v })
}

/// Python's `int(s, 0)`: a `0x`/`0o`/`0b` prefix or plain decimal (no leading zeros).
#[must_use]
pub fn py_int0(s: &str) -> Option<i128> {
    let t = s.trim();
    let (neg, d) = match t.as_bytes().first() {
        Some(b'-') => (true, &t[1..]),
        Some(b'+') => (false, &t[1..]),
        _ => (false, t),
    };
    let lower = d.to_ascii_lowercase();
    let (radix, body) = if let Some(r) = lower.strip_prefix("0x") {
        (16, r)
    } else if let Some(r) = lower.strip_prefix("0o") {
        (8, r)
    } else if let Some(r) = lower.strip_prefix("0b") {
        (2, r)
    } else {
        if lower.len() > 1
            && lower.starts_with('0')
            && !lower.bytes().all(|c| c == b'0' || c == b'_')
        {
            return None;
        }
        (10, lower.as_str())
    };
    let body = if radix == 10 {
        body
    } else {
        body.strip_prefix('_').unwrap_or(body)
    };
    if body.is_empty() || body.starts_with('_') || body.ends_with('_') || body.contains("__") {
        return None;
    }
    let v = i128::from_str_radix(&body.replace('_', ""), radix).ok()?;
    Some(if neg { -v } else { v })
}

/// `_imm`: a C literal for an immediate token.
#[must_use]
pub fn imm(t: &str) -> String {
    let t = t.trim();
    if t.starts_with("0x") || t.starts_with("-0x") {
        return t.to_string();
    }
    match py_int(t) {
        Some(v) if v < 0 => v.to_string(),
        Some(v) if v > 9 => format!("0x{v:X}"),
        Some(v) => v.to_string(),
        None => t.to_string(),
    }
}

static DISP_BASE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^(-?0x[0-9A-Fa-f]+|[0-9-]+)\(r(\d+)\)").expect("regex"));

/// `_disp_base`: `disp(rN)` → `(disp, N)`.
#[must_use]
pub fn disp_base(t: &str) -> Option<(&str, &str)> {
    let c = DISP_BASE.captures(t)?;
    Some((c.get(1)?.as_str(), c.get(2)?.as_str()))
}

/// `_mem_base`: `0` for rA = 0 (literal zero), else the register.
#[must_use]
pub fn mem_base(base: &str) -> String {
    if base == "0" {
        "0".into()
    } else {
        format!("ctx->gpr[{base}]")
    }
}

/// `_xea`: the indexed effective address, `rA = 0` meaning literal zero.
#[must_use]
pub fn xea(ra: &str, rb: &str) -> String {
    if ra == "0" {
        format!("ctx->gpr[{rb}]")
    } else {
        format!("(ctx->gpr[{ra}] + ctx->gpr[{rb}])")
    }
}

/// `int(s)` that the lifter assumed would parse (a register field it printed itself).
#[must_use]
pub fn int(s: &str) -> i128 {
    py_int(s).unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn helpers_match_python() {
        assert_eq!(parse_operands("r3, 0x10(r1)"), ["r3", "0x10(r1)"]);
        assert_eq!(reg_idx("r31"), "31");
        assert_eq!(reg_idx("cr7"), "cr7");
        assert_eq!(imm("12"), "0xC");
        assert_eq!(imm("9"), "9");
        assert_eq!(imm("-4"), "-4");
        assert_eq!(imm("-0x10"), "-0x10");
        assert_eq!(disp_base("-0x70(r1)"), Some(("-0x70", "1")));
        assert_eq!(py_int0("-0x70"), Some(-0x70));
        assert_eq!(py_hex("0x1F"), Some(31));
    }
}

//! Optional rewrites of a lifted function's body lines, applied at emission:
//! `--reg-cache` ([`reg_cache`]), `--st-fuse` ([`st_fuse`]) and `--fx-blocks`
//! ([`fx_blocks`]). Each works on the C text exactly as the Python's regular expressions
//! did, so the output is the same.

use regex::{Captures, Regex};
use std::collections::BTreeSet;
use std::fmt::Write as _;
use std::sync::LazyLock;

fn re(p: &str) -> Regex {
    Regex::new(p).unwrap_or_else(|e| unreachable!("bad pattern {p}: {e}"))
}

/// Calls that take `ctx` but never touch its register file.
static RC_PURE: LazyLock<Regex> = LazyLock::new(|| {
    re(r"^(spu_ls_\w+|spu_wrch|spu_rdch|spu_rchcnt|spu_img_restore|__builtin_expect)$")
});
static RC_REF: LazyLock<Regex> = LazyLock::new(|| re(r"ctx->gpr\[(\d+)\]"));
/// A register write; the Python's `(?!=)` (not `==`) is checked by hand.
static RC_WRITE: LazyLock<Regex> = LazyLock::new(|| re(r"ctx->gpr\[(\d+)\](?:\._\w+\[\d+\])?\s*="));
static RC_CALL: LazyLock<Regex> = LazyLock::new(|| re(r"\b([A-Za-z_]\w*)\(ctx[,)]"));
static GOTO: LazyLock<Regex> = LazyLock::new(|| re(r"goto (loc_[0-9A-F]{8});"));
static FX_STMT: LazyLock<Regex> = LazyLock::new(|| re(r"^ctx->gpr\[(\d+)\] = (spu_\w+)\((.*)\);$"));
static FX_NOTE: LazyLock<Regex> = LazyLock::new(|| re(r"^/\*[^*]*\*/;$"));
static ST_READ: LazyLock<Regex> =
    LazyLock::new(|| re(r"^ctx->gpr\[(\d+)\] = spu_ls_read128\(ctx, (.*)\);$"));
static ST_SHUF: LazyLock<Regex> = LazyLock::new(|| {
    re(
        r"^ctx->gpr\[(\d+)\] = spu_shufb\(ctx->gpr\[(\d+)\], ctx->gpr\[(\d+)\], ctx->gpr\[(\d+)\]\);$",
    )
});
static ST_WRITE: LazyLock<Regex> =
    LazyLock::new(|| re(r"^spu_ls_write128\(ctx, (.*), ctx->gpr\[(\d+)\]\);$"));

const FX_OPS: [&str; 8] = [
    "spu_fa", "spu_fs", "spu_fm", "spu_fma", "spu_fms", "spu_fnms", "spu_fceq", "spu_fcgt",
];
const FX_MIN_OPS: usize = 2;

fn num(c: &Captures<'_>, i: usize) -> u32 {
    c[i].parse().unwrap_or(u32::MAX)
}

fn regs_in(s: &str) -> impl Iterator<Item = u32> + '_ {
    RC_REF
        .captures_iter(s)
        .map(|c| c[1].parse().unwrap_or(u32::MAX))
}

fn calls(b: &str) -> Vec<&str> {
    RC_CALL
        .captures_iter(b)
        .map(|c| c.get(1).map_or("", |m| m.as_str()))
        .filter(|m| !RC_PURE.is_match(m))
        .collect()
}

/// `--reg-cache`: the registers a function uses live in locals, written back to `ctx` before
/// anything that can see them (calls into lifted code, returns, trampoline exits) and
/// reloaded after such a call. Not done when a call sits inside a loop. Returns the new
/// body and the locals' declaration.
pub fn reg_cache(body: &[String]) -> (Vec<String>, Vec<String>) {
    let refs: BTreeSet<u32> = body.iter().flat_map(|b| regs_in(b)).collect();
    if refs.is_empty() {
        return (body.to_vec(), Vec::new());
    }
    let mut label_at = std::collections::HashMap::new();
    for (i, b) in body.iter().enumerate() {
        if let Some(l) = b.strip_suffix(':') {
            label_at.insert(l.trim().to_string(), i);
        }
    }
    let is_call = |b: &str| {
        !b.ends_with(':')
            && !b.contains("return;")
            && (b.contains("SPU_RET") || !calls(b).is_empty())
    };
    let call_at: Vec<usize> = (0..body.len()).filter(|&i| is_call(&body[i])).collect();
    if !call_at.is_empty() {
        for (i, b) in body.iter().enumerate() {
            for c in GOTO.captures_iter(b) {
                if let Some(&j) = label_at.get(&c[1])
                    && j <= i
                    && call_at.iter().any(|&k| j <= k && k <= i)
                {
                    return (body.to_vec(), Vec::new());
                }
            }
        }
    }
    let mut written = BTreeSet::new();
    for b in body {
        for m in RC_WRITE.captures_iter(b) {
            let end = m.get(0).map_or(0, |m| m.end());
            if b.as_bytes().get(end) != Some(&b'=') {
                written.insert(num(&m, 1));
            }
        }
    }
    let flush: Vec<String> = written
        .iter()
        .map(|n| format!("ctx->gpr[{n}] = _r{n};"))
        .collect();
    let flush = flush.join(" ");
    let reload: Vec<String> = refs
        .iter()
        .map(|n| format!("_r{n} = ctx->gpr[{n}];"))
        .collect();
    let reload = reload.join(" ");
    let decl: Vec<String> = refs
        .iter()
        .map(|n| format!("_r{n} = ctx->gpr[{n}]"))
        .collect();
    let prologue = vec![format!("    u128 {};", decl.join(", "))];
    let mut out = Vec::with_capacity(body.len());
    for b in body {
        if b.ends_with(':') {
            out.push(b.clone());
            continue;
        }
        if !calls(b).is_empty() || b.contains("SPU_RET") {
            if !flush.is_empty() {
                out.push(format!("{{ {flush} }}"));
            }
            out.push(b.clone());
            if !b.trim_end().ends_with("return;") && !b.contains("SPU_RET") {
                out.push(format!("{{ {reload} }}"));
            }
            continue;
        }
        let mut s = RC_REF.replace_all(b, "_r$1").into_owned();
        if s.contains("return;") && !flush.is_empty() {
            s = s.replace("return;", &format!("{{ {flush} return; }}"));
        }
        out.push(s);
    }
    (out, prologue)
}

/// A statement computing one register from registers and local-store reads only (no
/// store, channel, call into lifted code or exit): `(dest, helper, args)`.
fn fx_pure(s: &str) -> Option<(u32, String, String)> {
    let m = FX_STMT.captures(s)?;
    let args = &m[3];
    if s.contains('{') || args.contains(';') {
        return None;
    }
    let mut rest = args;
    if &m[2] == "spu_ls_read128"
        && let Some(r) = rest.strip_prefix("ctx, ")
    {
        rest = r;
    }
    let rest = rest.replace("spu_ls_read128(ctx,", "");
    if RC_REF.replace_all(&rest, "").contains("ctx") {
        return None;
    }
    Some((num(&m, 1), m[2].to_string(), args.to_string()))
}

type Run = Vec<(String, Option<(u32, String, String)>)>;

fn flush_fx(out: &mut Vec<String>, run: &Run) {
    let idx: Vec<usize> = run
        .iter()
        .enumerate()
        .filter(|(_, (_, m))| m.as_ref().is_some_and(|m| FX_OPS.contains(&m.1.as_str())))
        .map(|(i, _)| i)
        .collect();
    if idx.len() < FX_MIN_OPS {
        out.extend(run.iter().map(|(b, _)| b.clone()));
        return;
    }
    let (lo, hi) = (idx[0], idx[idx.len() - 1]);
    out.extend(run[..lo].iter().map(|(b, _)| b.clone()));
    let seg = &run[lo..=hi];
    let mut written = std::collections::HashSet::new();
    let mut live_in: Vec<u32> = Vec::new();
    for (_, m) in seg {
        let Some((dst, _, args)) = m else { continue };
        for n in regs_in(args) {
            if !written.contains(&n) && !live_in.contains(&n) {
                live_in.push(n);
            }
        }
        written.insert(*dst);
    }
    let saved: Vec<u32> = live_in
        .into_iter()
        .filter(|n| written.contains(n))
        .collect();
    out.push("#if SPU_FX_BLOCKS".into());
    let mut open = String::from("{ spu_fx_acc _fx = spu_fx_init();");
    for n in &saved {
        let _ = write!(
            open,
            " const spu_fx_reg _fs{n} = spu_fx_save(ctx->gpr[{n}]);"
        );
    }
    out.push(open);
    for (b, m) in seg {
        match m {
            Some((_, op, _)) if FX_OPS.contains(&op.as_str()) => {
                out.push(b.replacen(&format!("= {op}("), &format!("= {op}_fx(&_fx, "), 1));
            }
            _ => out.push(b.clone()),
        }
    }
    let mut bad = String::from("  if (__builtin_expect(spu_fx_bad(_fx), 0)) {");
    for n in &saved {
        let _ = write!(bad, " ctx->gpr[{n}] = spu_fx_load(_fs{n});");
    }
    out.push(bad);
    out.push("#endif".into());
    out.extend(seg.iter().map(|(b, _)| b.clone()));
    out.push("#if SPU_FX_BLOCKS".into());
    out.push("} }".into());
    out.push("#endif".into());
    out.extend(run[hi + 1..].iter().map(|(b, _)| b.clone()));
}

/// `--fx-blocks`: within a run of pure lines with at least two float ops, the ops fold
/// their range checks into one accumulator tested once at the end of the run; when it
/// fires, the run's live-in registers are restored and the run is redone exactly as
/// lifted (guarded by `SPU_FX_BLOCKS` in `spu_helpers.h`).
pub fn fx_blocks(body: &[String]) -> Vec<String> {
    let mut out = Vec::with_capacity(body.len());
    let mut run: Run = Vec::new();
    for b in body {
        let s = b.trim();
        let m = if b.ends_with(':') { None } else { fx_pure(s) };
        if m.is_some() || (!b.ends_with(':') && FX_NOTE.is_match(s)) {
            run.push((b.clone(), m));
            continue;
        }
        if !run.is_empty() {
            flush_fx(&mut out, &run);
            run.clear();
        }
        out.push(b.clone());
    }
    if !run.is_empty() {
        flush_fx(&mut out, &run);
    }
    out
}

/// `--st-fuse`: `X = lqd ADDR; Y = shufb A, X, C; stqd Y, ADDR` in one straight run of
/// pure lines, with ADDR's registers, A and C unchanged, stores through
/// `spu_ls_write128_shufb(ctx, ADDR, A, C)`.
pub fn st_fuse(body: &[String]) -> Vec<String> {
    let mut out = body.to_vec();
    for (k, b) in body.iter().enumerate() {
        let Some(m) = ST_WRITE.captures(b.trim()) else {
            continue;
        };
        let (addr, y) = (m[1].to_string(), num(&m, 2));
        let addr_regs: BTreeSet<u32> = regs_in(&addr).collect();
        let mut written = BTreeSet::new();
        let mut shuf: Option<(u32, u32, u32)> = None;
        let mut ok = false;
        for t in (0..k).rev() {
            if body[t].ends_with(':') {
                break;
            }
            let st = body[t].trim();
            if FX_NOTE.is_match(st) {
                continue;
            }
            let Some((dst, _, _)) = fx_pure(st) else {
                break;
            };
            match shuf {
                None => {
                    if dst == y {
                        let Some(sm) = ST_SHUF.captures(st) else {
                            break;
                        };
                        let (a, x, c) = (num(&sm, 2), num(&sm, 3), num(&sm, 4));
                        if y == a || y == c || written.contains(&a) || written.contains(&c) {
                            break;
                        }
                        shuf = Some((a, x, c));
                    }
                    written.insert(dst);
                }
                Some((_, x, _)) => {
                    if dst == x {
                        ok = ST_READ.captures(st).is_some_and(|rm| {
                            rm[2] == *addr
                                && !addr_regs.contains(&x)
                                && written.is_disjoint(&addr_regs)
                        });
                        break;
                    }
                    written.insert(dst);
                }
            }
        }
        if ok && let Some((a, _, c)) = shuf {
            let ind = &b[..b.len() - b.trim_start().len()];
            out[k] =
                format!("{ind}spu_ls_write128_shufb(ctx, {addr}, ctx->gpr[{a}], ctx->gpr[{c}]);");
        }
    }
    out
}

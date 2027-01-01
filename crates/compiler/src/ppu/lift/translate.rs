//! One instruction to C (`PPULifter._translate_op` and its wrappers), from the
//! disassembler's mnemonic and operand text.
//!
//! The translation keys on text, not a decoded enum, because the Python did and its output
//! is the contract: the VMX aliasing pass rewrites an operand to `v99` and re-translates,
//! and record/overflow variants re-enter with an edited mnemonic. The handlers run in the
//! Python's order (several match by prefix, so order decides), split into groups that each
//! return `None` to pass the instruction on.

#![allow(
    clippy::many_single_char_names,
    clippy::unused_self,
    reason = "handlers name operands as the Python did, and share one method shape"
)]

use super::Settings;
use super::ops::{disp_base, imm, int, mem_base, parse_operands, py_hex, py_int0, reg_idx, xea};
use std::fmt::Write as _;

/// One instruction as the handlers see it.
pub struct In<'a> {
    pub addr: u32,
    pub raw: u32,
    pub mn: &'a str,
    pub opstr: &'a str,
    pub ops: Vec<&'a str>,
}

impl<'a> In<'a> {
    #[must_use]
    pub fn new(addr: u32, raw: u32, mn: &'a str, opstr: &'a str) -> Self {
        Self {
            addr,
            raw,
            mn,
            opstr,
            ops: parse_operands(opstr),
        }
    }

    fn op(&self, i: usize) -> &'a str {
        self.ops.get(i).copied().unwrap_or("")
    }

    fn r(&self, i: usize) -> &'a str {
        reg_idx(self.op(i))
    }
}

/// The function being lifted and what its translation records.
pub struct Tr<'s> {
    pub s: &'s Settings,
    pub start: u32,
    pub end: u32,
    pub calls: Vec<u32>,
    pub call_targets: Vec<u32>,
    pub branch_targets: Vec<u32>,
}

/// `(bf, rest...)`: an optional leading `crN` field operand.
fn cr_and(i: &In<'_>) -> (i128, usize) {
    i.op(0).strip_prefix("cr").map_or((0, 0), |n| (int(n), 1))
}

impl Tr<'_> {
    fn func(&self, t: u32) -> String {
        format!("{}func_{t:08X}", self.s.prefix)
    }

    fn in_range(&self, t: i128) -> bool {
        i128::from(self.start) <= t && t < i128::from(self.end)
    }

    /// `_translate_op`.
    pub fn op(&mut self, i: &In<'_>) -> String {
        if i.raw >> 26 == 4
            && let Some(v) = vmx_helper(i.raw)
        {
            return v;
        }
        self.arith(i)
            .or_else(|| self.mem(i))
            .or_else(|| self.branch(i))
            .or_else(|| self.special(i))
            .or_else(|| self.fp(i))
            .or_else(|| self.misc(i))
            .or_else(|| self.vector(i))
            .unwrap_or_else(|| self.fallback(i))
    }

    #[allow(clippy::too_many_lines, reason = "the Python's handlers in order")]
    fn arith(&self, i: &In<'_>) -> Option<String> {
        let mn = i.mn;
        let (a, b, c) = (i.r(0), i.r(1), i.r(2));
        let s = match mn {
            "li" => format!("ctx->gpr[{a}] = (int64_t)(int32_t)({});", imm(i.op(1))),
            "lis" => format!(
                "ctx->gpr[{a}] = (int64_t)(int32_t)((uint32_t){} << 16);",
                imm(i.op(1))
            ),
            "addi" => format!(
                "ctx->gpr[{a}] = ctx->gpr[{b}] + (int64_t)({});",
                imm(i.op(2))
            ),
            "addis" => format!(
                "ctx->gpr[{a}] = ctx->gpr[{b}] + (int64_t)(int32_t)((uint32_t){} << 16);",
                imm(i.op(2))
            ),
            "addic" | "addic." => format!(
                "{{ uint64_t _a = ctx->gpr[{b}]; uint64_t _r = _a + (uint64_t)(int64_t)({}); ctx->gpr[{a}] = _r; ctx->xer = (ctx->xer & ~(1u << 29)) | ((_r < _a) ? (1u << 29) : 0u); }}",
                imm(i.op(2))
            ),
            "add" | "add." | "addo" | "addo." => {
                format!("ctx->gpr[{a}] = ctx->gpr[{b}] + ctx->gpr[{c}];")
            }
            "subf" | "subf." | "subfo" | "subfo." => {
                format!("ctx->gpr[{a}] = ctx->gpr[{c}] - ctx->gpr[{b}];")
            }
            "subfic" => format!(
                "{{ uint64_t _a = ctx->gpr[{b}]; uint64_t _b = (uint64_t)(int64_t)({}); ctx->gpr[{a}] = _b - _a; ctx->xer = (ctx->xer & ~(1u << 29)) | ((_b >= _a) ? (1u << 29) : 0u); }}",
                imm(i.op(2))
            ),
            "neg" | "neg." => format!("ctx->gpr[{a}] = (uint64_t)0 - ctx->gpr[{b}];"),
            "mulli" => format!(
                "ctx->gpr[{a}] = ctx->gpr[{b}] * (uint64_t)(int64_t)({});",
                imm(i.op(2))
            ),
            "mullw" | "mullw." => format!(
                "ctx->gpr[{a}] = (uint64_t)((int64_t)(int32_t)ctx->gpr[{b}] * (int64_t)(int32_t)ctx->gpr[{c}]);"
            ),
            _ if mn.starts_with("mulhw") && !mn.starts_with("mulhwu") => format!(
                "ctx->gpr[{a}] = (int64_t)(int32_t)((int32_t)((int64_t)(int32_t)ctx->gpr[{b}] * (int64_t)(int32_t)ctx->gpr[{c}] >> 32));"
            ),
            _ if mn.starts_with("mulhwu") => format!(
                "ctx->gpr[{a}] = (uint32_t)(((uint64_t)(uint32_t)ctx->gpr[{b}] * (uint64_t)(uint32_t)ctx->gpr[{c}]) >> 32);"
            ),
            "divw" | "divw." => format!(
                "{{ int32_t _a=(int32_t)ctx->gpr[{b}], _b=(int32_t)ctx->gpr[{c}]; ctx->gpr[{a}] = (uint32_t)((_b==0||(_a==(int32_t)0x80000000&&_b==-1))?0:_a/_b); }}"
            ),
            "divwu" | "divwu." => format!(
                "{{ uint32_t _b=(uint32_t)ctx->gpr[{c}]; ctx->gpr[{a}] = (uint32_t)(_b==0?0:(uint32_t)ctx->gpr[{b}]/_b); }}"
            ),
            "ori" => format!("ctx->gpr[{a}] = ctx->gpr[{b}] | {};", imm(i.op(2))),
            "oris" => format!(
                "ctx->gpr[{a}] = ctx->gpr[{b}] | ((uint64_t){} << 16);",
                imm(i.op(2))
            ),
            "xori" => format!("ctx->gpr[{a}] = ctx->gpr[{b}] ^ {};", imm(i.op(2))),
            "xoris" => format!(
                "ctx->gpr[{a}] = ctx->gpr[{b}] ^ ((uint64_t){} << 16);",
                imm(i.op(2))
            ),
            "andi." | "andis." => format!(
                "ctx->gpr[{a}] = ctx->gpr[{b}] & ((uint64_t){}{});",
                imm(i.op(2)),
                if mn == "andis." { " << 16" } else { "" }
            ),
            "nop" => "/* nop */;".into(),
            "and" | "and." => format!("ctx->gpr[{a}] = ctx->gpr[{b}] & ctx->gpr[{c}];"),
            "or" | "or." => format!("ctx->gpr[{a}] = ctx->gpr[{b}] | ctx->gpr[{c}];"),
            "xor" | "xor." => format!("ctx->gpr[{a}] = ctx->gpr[{b}] ^ ctx->gpr[{c}];"),
            "nand" | "nand." => format!("ctx->gpr[{a}] = ~(ctx->gpr[{b}] & ctx->gpr[{c}]);"),
            "nor" | "nor." => format!("ctx->gpr[{a}] = ~(ctx->gpr[{b}] | ctx->gpr[{c}]);"),
            "eqv" | "eqv." => format!("ctx->gpr[{a}] = ~(ctx->gpr[{b}] ^ ctx->gpr[{c}]);"),
            "andc" | "andc." => format!("ctx->gpr[{a}] = ctx->gpr[{b}] & ~ctx->gpr[{c}];"),
            "orc" | "orc." => format!("ctx->gpr[{a}] = ctx->gpr[{b}] | ~ctx->gpr[{c}];"),
            "extsb" | "extsb." => format!("ctx->gpr[{a}] = (int64_t)(int8_t)ctx->gpr[{b}];"),
            "extsh" | "extsh." => format!("ctx->gpr[{a}] = (int64_t)(int16_t)ctx->gpr[{b}];"),
            "extsw" | "extsw." => format!("ctx->gpr[{a}] = (int64_t)(int32_t)ctx->gpr[{b}];"),
            "cntlzw" | "cntlzw." => format!(
                "ctx->gpr[{a}] = (uint32_t)ctx->gpr[{b}] ? __builtin_clz((uint32_t)ctx->gpr[{b}]) : 32;"
            ),
            "cntlzd" | "cntlzd." => {
                format!("ctx->gpr[{a}] = ctx->gpr[{b}] ? __builtin_clzll(ctx->gpr[{b}]) : 64;")
            }
            _ if mn.starts_with("rlwinm") => format!(
                "ctx->gpr[{a}] = ppc_rlw64(ctx->gpr[{b}], {}, {}, {}, 0, 0);",
                i.op(2),
                i.op(3),
                i.op(4)
            ),
            _ if mn.starts_with("rlwimi") => format!(
                "ctx->gpr[{a}] = ppc_rlw64(ctx->gpr[{b}], {}, {}, {}, ctx->gpr[{a}], 1);",
                i.op(2),
                i.op(3),
                i.op(4)
            ),
            "slw" | "slw." => format!(
                "ctx->gpr[{a}] = (uint64_t)((ctx->gpr[{c}] & 0x20) ? 0u : ((uint32_t)ctx->gpr[{b}] << (ctx->gpr[{c}] & 0x1F)));"
            ),
            "srw" | "srw." => format!(
                "ctx->gpr[{a}] = (uint64_t)((ctx->gpr[{c}] & 0x20) ? 0u : ((uint32_t)ctx->gpr[{b}] >> (ctx->gpr[{c}] & 0x1F)));"
            ),
            "sraw" | "sraw." => format!(
                "ctx->gpr[{a}] = ppc_sraw(&ctx->xer, (int32_t)ctx->gpr[{b}], (int)(ctx->gpr[{c}] & 0x3F));"
            ),
            "srawi" | "srawi." => format!(
                "ctx->gpr[{a}] = ppc_sraw(&ctx->xer, (int32_t)ctx->gpr[{b}], {});",
                imm(i.op(2))
            ),
            _ if mn.starts_with("rldicl") => format!(
                "ctx->gpr[{a}] = ppc_rldicl(ctx->gpr[{b}], {}, {});",
                int(i.op(2)),
                int(i.op(3))
            ),
            _ if mn.starts_with("rldicr") => format!(
                "ctx->gpr[{a}] = ppc_rldicr(ctx->gpr[{b}], {}, {});",
                int(i.op(2)),
                int(i.op(3))
            ),
            _ if mn.starts_with("rldic") => format!(
                "ctx->gpr[{a}] = ppc_rldic(ctx->gpr[{b}], {}, {});",
                int(i.op(2)),
                int(i.op(3))
            ),
            _ if mn.starts_with("rldcl") => format!(
                "ctx->gpr[{a}] = ppc_rldicl(ctx->gpr[{b}], (int)(ctx->gpr[{c}] & 63), {});",
                int(i.op(3))
            ),
            _ if mn.starts_with("rldcr") => format!(
                "ctx->gpr[{a}] = ppc_rldicr(ctx->gpr[{b}], (int)(ctx->gpr[{c}] & 63), {});",
                int(i.op(3))
            ),
            _ if mn.starts_with("rldimi") => format!(
                "ctx->gpr[{a}] = ppc_rldimi(ctx->gpr[{a}], ctx->gpr[{b}], {}, {});",
                int(i.op(2)),
                int(i.op(3))
            ),
            "sld" | "sld." => format!(
                "ctx->gpr[{a}] = (ctx->gpr[{c}] & 64) ? 0 : (ctx->gpr[{b}] << (ctx->gpr[{c}] & 63));"
            ),
            "srd" | "srd." => format!(
                "ctx->gpr[{a}] = (ctx->gpr[{c}] & 64) ? 0 : (ctx->gpr[{b}] >> (ctx->gpr[{c}] & 63));"
            ),
            "srad" | "srad." => format!(
                "ctx->gpr[{a}] = (uint64_t)ppc_srad(&ctx->xer, (int64_t)ctx->gpr[{b}], (int)(ctx->gpr[{c}] & 0x7F));"
            ),
            "sradi" | "sradi." => format!(
                "ctx->gpr[{a}] = (uint64_t)ppc_srad(&ctx->xer, (int64_t)ctx->gpr[{b}], {});",
                imm(i.op(2))
            ),
            _ => return None,
        };
        Some(s)
    }

    #[allow(clippy::too_many_lines, reason = "the Python's handlers in order")]
    fn mem(&self, i: &In<'_>) -> Option<String> {
        let mn = i.mn;
        let unhandled = || format!("/* {mn} unhandled operands: {} */;", i.opstr);
        let load = match mn {
            "lbz" | "lbzu" => Some(("vm_read8", false)),
            "lhz" | "lhzu" => Some(("vm_read16", false)),
            "lha" | "lhau" => Some(("vm_read16", true)),
            "lwz" | "lwzu" => Some(("vm_read32", false)),
            "ld" | "ldu" => Some(("vm_read64", false)),
            _ => None,
        };
        if let Some((helper, signed)) = load {
            let rd = i.r(0);
            let db = disp_base(i.op(1));
            if mn == "ld" && rd == "2" && db.is_some_and(|(_, b)| b == "1") && self.s.toc_base != 0
            {
                return Some(format!(
                    "ctx->gpr[2] = 0x{:08X}ULL; /*TOCFIX ld r2,N(r1)*/",
                    self.s.toc_base
                ));
            }
            let Some((disp, base)) = db else {
                return Some(unhandled());
            };
            let mut expr = format!("{helper}({} + {disp})", mem_base(base));
            if signed && helper.contains("16") {
                expr = format!("(int64_t)(int16_t){expr}");
            }
            let mut line = format!("ctx->gpr[{rd}] = {expr};");
            if mn.ends_with('u') {
                let _ = write!(line, " ctx->gpr[{base}] += {disp};");
            }
            return Some(line);
        }
        if mn == "lmw" || mn == "stmw" {
            let r0 = i.r(0);
            return Some(match disp_base(i.op(1)) {
                Some((disp, base)) if !r0.is_empty() && r0.bytes().all(|c| c.is_ascii_digit()) => {
                    let first = int(r0);
                    let body: Vec<String> = (first..32)
                        .map(|r| {
                            if mn == "lmw" {
                                format!("ctx->gpr[{r}] = vm_read32(_ea + {});", 4 * (r - first))
                            } else {
                                format!(
                                    "vm_write32(_ea + {}, (uint32_t)ctx->gpr[{r}]);",
                                    4 * (r - first)
                                )
                            }
                        })
                        .collect();
                    format!(
                        "{{ uint64_t _ea = {} + {disp}; {} }}",
                        mem_base(base),
                        body.join(" ")
                    )
                }
                _ => unhandled(),
            });
        }
        let store = match mn {
            "stb" | "stbu" => Some("vm_write8"),
            "sth" | "sthu" => Some("vm_write16"),
            "stw" | "stwu" => Some("vm_write32"),
            "std" | "stdu" => Some("vm_write64"),
            _ => None,
        };
        if let Some(helper) = store {
            let rs = i.r(0);
            let Some((disp, base)) = disp_base(i.op(1)) else {
                return Some(unhandled());
            };
            let mut line = format!("{helper}({} + {disp}, ctx->gpr[{rs}]);", mem_base(base));
            if mn.ends_with('u') {
                let _ = write!(line, " ctx->gpr[{base}] += {disp};");
            }
            return Some(line);
        }
        let (a, b, c) = (i.r(0), i.r(1), i.r(2));
        let idx_load = match mn {
            "lbzx" | "lbzux" => Some("vm_read8"),
            "lhzx" | "lhax" | "lhzux" => Some("vm_read16"),
            "lwzx" | "lwax" | "lwzux" => Some("vm_read32"),
            "ldx" | "ldux" => Some("vm_read64"),
            _ => None,
        };
        if let Some(helper) = idx_load {
            if mn.ends_with("ux") && b != "0" {
                return Some(format!(
                    "{{ uint64_t ea = ctx->gpr[{b}] + ctx->gpr[{c}]; ctx->gpr[{a}] = {helper}(ea); ctx->gpr[{b}] = ea; }}"
                ));
            }
            let mut expr = format!("{helper}({})", xea(b, c));
            if mn == "lhax" || mn == "lwax" {
                let cast = if mn.contains('h') {
                    "(int16_t)"
                } else {
                    "(int32_t)"
                };
                expr = format!("(int64_t){cast}{expr}");
            }
            return Some(format!("ctx->gpr[{a}] = {expr};"));
        }
        if mn == "lwa"
            && let Some((disp, base)) = disp_base(i.op(1))
        {
            return Some(format!(
                "ctx->gpr[{a}] = (int64_t)(int32_t)vm_read32({} + {disp});",
                mem_base(base)
            ));
        }
        let idx_store = match mn {
            "stbx" | "stbux" => Some("vm_write8"),
            "sthx" | "sthux" => Some("vm_write16"),
            "stwx" | "stwux" => Some("vm_write32"),
            "stdx" | "stdux" => Some("vm_write64"),
            _ => None,
        };
        if let Some(helper) = idx_store {
            if mn.ends_with("ux") && b != "0" {
                return Some(format!(
                    "{{ uint64_t ea = ctx->gpr[{b}] + ctx->gpr[{c}]; {helper}(ea, ctx->gpr[{a}]); ctx->gpr[{b}] = ea; }}"
                ));
            }
            return Some(format!("{helper}({}, ctx->gpr[{a}]);", xea(b, c)));
        }
        if matches!(mn, "lfsx" | "lfdx" | "lfsux" | "lfdux") {
            let single = mn == "lfsx" || mn == "lfsux";
            if mn.ends_with("ux") && b != "0" {
                let body = if single {
                    format!(
                        "uint32_t tmp = vm_read32(ea); float ftmp; memcpy(&ftmp, &tmp, 4); ctx->fpr[{a}] = ftmp;"
                    )
                } else {
                    format!("uint64_t tmp = vm_read64(ea); memcpy(&ctx->fpr[{a}], &tmp, 8);")
                };
                return Some(format!(
                    "{{ uint64_t ea = ctx->gpr[{b}] + ctx->gpr[{c}]; {body} ctx->gpr[{b}] = ea; }}"
                ));
            }
            let ea = xea(b, c);
            return Some(if single {
                format!(
                    "{{ uint32_t tmp = vm_read32({ea}); float ftmp; memcpy(&ftmp, &tmp, 4); ctx->fpr[{a}] = ftmp; }}"
                )
            } else {
                format!("{{ uint64_t tmp = vm_read64({ea}); memcpy(&ctx->fpr[{a}], &tmp, 8); }}")
            });
        }
        if matches!(mn, "stfsx" | "stfdx" | "stfsux" | "stfdux") {
            let single = mn == "stfsx" || mn == "stfsux";
            if mn.ends_with("ux") && b != "0" {
                let body = if single {
                    format!(
                        "float ftmp = (float)ctx->fpr[{a}]; uint32_t tmp; memcpy(&tmp, &ftmp, 4); vm_write32(ea, tmp);"
                    )
                } else {
                    format!("uint64_t tmp; memcpy(&tmp, &ctx->fpr[{a}], 8); vm_write64(ea, tmp);")
                };
                return Some(format!(
                    "{{ uint64_t ea = ctx->gpr[{b}] + ctx->gpr[{c}]; {body} ctx->gpr[{b}] = ea; }}"
                ));
            }
            let ea = xea(b, c);
            return Some(if single {
                format!(
                    "{{ float ftmp = (float)ctx->fpr[{a}]; uint32_t tmp; memcpy(&tmp, &ftmp, 4); vm_write32({ea}, tmp); }}"
                )
            } else {
                format!(
                    "{{ uint64_t tmp; memcpy(&tmp, &ctx->fpr[{a}], 8); vm_write64({ea}, tmp); }}"
                )
            });
        }
        if mn == "stfiwx" {
            return Some(format!(
                "{{ uint64_t tmp; memcpy(&tmp, &ctx->fpr[{a}], 8); vm_write32({}, (uint32_t)tmp); }}",
                xea(b, c)
            ));
        }
        let cmp = |signed: bool, cast: &str, reg: bool| {
            let (bf, k) = cr_and(i);
            let ra = i.r(k);
            let shift = (7 - bf) * 4;
            let ty = if signed { "int64_t" } else { "uint64_t" };
            let rhs = if reg {
                format!("{cast}ctx->gpr[{}]", i.r(k + 1))
            } else {
                format!("({ty}){}", imm(i.op(k + 1)))
            };
            format!(
                "{{ {ty} a = {cast}ctx->gpr[{ra}]; {ty} b = {rhs}; uint32_t cr_val = ((a < b) ? 8 : (a > b) ? 4 : 2) | PPU_SO(ctx); ctx->cr = (ctx->cr & ~(0xFu << {shift})) | (cr_val << {shift}); }}"
            )
        };
        match mn {
            "cmpwi" => Some(cmp(true, "(int32_t)", false)),
            "cmpdi" => Some(cmp(true, "(int64_t)", false)),
            "cmplwi" => Some(cmp(false, "(uint32_t)", false)),
            "cmpldi" => Some(cmp(false, "(uint64_t)", false)),
            "cmpw" => Some(cmp(true, "(int32_t)", true)),
            "cmpd" => Some(cmp(true, "(int64_t)", true)),
            "cmplw" => Some(cmp(false, "(uint32_t)", true)),
            "cmpld" => Some(cmp(false, "(uint64_t)", true)),
            _ => None,
        }
    }

    /// `_outside_code`: outside the `[code_lo, code_hi)` window and not an import stub.
    #[must_use]
    pub fn outside_code(&self, t: i128) -> bool {
        self.s.outside_code(t)
    }

    /// `_branch_condition`.
    fn cond(i: &In<'_>) -> String {
        let raw = i.raw;
        if matches!(raw >> 26, 16 | 19) {
            let (bo, bi) = ((raw >> 21) & 31, (raw >> 16) & 31);
            let mut parts = Vec::new();
            if bo & 0x04 == 0 {
                parts.push(if bo & 0x02 != 0 {
                    "(--ctx->ctr == 0)".to_string()
                } else {
                    "(--ctx->ctr != 0)".to_string()
                });
            }
            if bo & 0x10 == 0 {
                let bit = format!("((ctx->cr >> {}) & 1)", 31 - bi);
                parts.push(if bo & 0x08 != 0 {
                    bit
                } else {
                    format!("(!{bit})")
                });
            }
            return if parts.is_empty() {
                "1".into()
            } else {
                parts.join(" && ")
            };
        }
        let mut m = i.mn.trim_end_matches(['l', 'a']);
        if let Some(r) = m.strip_prefix('b') {
            m = r;
        }
        let m = m.replace("lr", "").replace("ctr", "");
        let cr = i
            .ops
            .first()
            .and_then(|o| o.strip_prefix("cr"))
            .and_then(super::ops::py_int)
            .unwrap_or(0);
        let sh = (7 - cr) * 4;
        match m.as_str() {
            "eq" => format!("((ctx->cr >> {sh}) & 2)"),
            "ne" => format!("(!((ctx->cr >> {sh}) & 2))"),
            "lt" => format!("((ctx->cr >> {sh}) & 8)"),
            "ge" => format!("(!((ctx->cr >> {sh}) & 8))"),
            "gt" => format!("((ctx->cr >> {sh}) & 4)"),
            "le" => format!("(!((ctx->cr >> {sh}) & 4))"),
            "so" => format!("((ctx->cr >> {sh}) & 1)"),
            "ns" => format!("(!((ctx->cr >> {sh}) & 1))"),
            "dnz" => "(--ctx->ctr != 0)".into(),
            "dz" => "(--ctx->ctr == 0)".into(),
            _ => format!("/* cond: {} */ 1", i.mn),
        }
    }

    fn tramp(&self, t: u32) -> String {
        format!(
            "{{ g_trampoline_fn = (void(*)(void*)){}; return; }}",
            self.func(t)
        )
    }

    #[allow(clippy::too_many_lines, reason = "the Python's handlers in order")]
    fn branch(&mut self, i: &In<'_>) -> Option<String> {
        let mn = i.mn;
        let next = i.addr.wrapping_add(4);
        if mn == "blr" {
            return Some("return;".into());
        }
        if mn == "blrl" {
            return Some(
                "ctx->ctr = (uint32_t)ctx->lr; ps3_indirect_call(ctx); DRAIN_TRAMPOLINE(ctx);"
                    .into(),
            );
        }
        if mn == "b" {
            let target = i.op(0);
            let Some(t) = py_hex(target) else {
                return Some(format!("goto {target}; /* branch */"));
            };
            #[allow(
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                reason = "a 32-bit address"
            )]
            let tu = t as u32;
            if self.in_range(t)
                && t != i128::from(self.start)
                && self.s.function_entries.contains(&tu)
            {
                self.branch_targets.push(tu);
                return Some(self.tramp(tu));
            }
            if self.in_range(t) {
                return Some(format!("goto loc_{t:08X};"));
            }
            if self.outside_code(t) {
                return Some(format!("return; /* b -> non-code 0x{t:08X} */"));
            }
            self.branch_targets.push(tu);
            return Some(self.tramp(tu));
        }
        let raw = i.raw;
        if raw & 1 != 0
            && ((raw >> 26 == 18 && raw & 0x3FF_FFFE == 4)
                || (raw >> 26 == 16 && raw & 0xFFFE == 4 && (raw >> 21) & 0x14 == 0x14))
        {
            return Some(format!("ctx->lr = 0x{next:08X};  /* get-PC: bl $+4 */"));
        }
        if mn == "bl" {
            let target = i.op(0);
            let Some(t) = py_hex(target) else {
                return Some(format!("/* bl {target} */;"));
            };
            if self.outside_code(t) {
                return Some(format!("/* bl -> non-code 0x{t:08X} */;"));
            }
            #[allow(
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                reason = "a 32-bit address"
            )]
            let tu = t as u32;
            self.calls.push(tu);
            self.call_targets.push(tu);
            return Some(format!(
                "ctx->lr = 0x{next:08X}; {}(ctx); DRAIN_TRAMPOLINE(ctx);",
                self.func(tu)
            ));
        }
        if mn.ends_with("lr") && mn.starts_with('b') && !mn.starts_with("blr") && mn != "bl" {
            return Some(format!("if ({}) return;", Self::cond(i)));
        }
        if mn.ends_with("lrl") && mn != "blrl" && mn.starts_with('b') {
            return Some(format!(
                "{{ const uint32_t _t = (uint32_t)ctx->lr; ctx->lr = 0x{next:08X}; if ({}) {{ ps3_indirect_call_to(ctx, _t); DRAIN_TRAMPOLINE(ctx); }} }}",
                Self::cond(i)
            ));
        }
        if mn.starts_with('b')
            && mn != "bctr"
            && mn != "bctrl"
            && (mn.ends_with("ctr") || mn.ends_with("ctrl"))
        {
            let cond = Self::cond(i);
            return Some(if mn.ends_with("ctrl") {
                format!(
                    "ctx->lr = 0x{next:08X}; if ({cond}) {{ ps3_indirect_call(ctx); DRAIN_TRAMPOLINE(ctx); }}"
                )
            } else {
                format!("if ({cond}) {{ ps3_indirect_call(ctx); DRAIN_TRAMPOLINE(ctx); return; }}")
            });
        }
        if mn.starts_with('b') && !matches!(mn, "bl" | "b" | "blr" | "bctr" | "bctrl") {
            let target = i.ops.last().copied().unwrap_or("");
            let Some(t) = py_hex(target) else {
                return Some(format!("/* {mn} {} */;", i.opstr));
            };
            #[allow(
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                reason = "a 32-bit address"
            )]
            let tu = t as u32;
            let cond = Self::cond(i);
            if self.in_range(t)
                && t != i128::from(self.start)
                && self.s.function_entries.contains(&tu)
            {
                self.branch_targets.push(tu);
                return Some(format!("if ({cond}) {}", self.tramp(tu)));
            }
            if self.in_range(t) {
                return Some(format!("if ({cond}) goto loc_{t:08X};"));
            }
            if self.outside_code(t) {
                return Some(format!(
                    "if ({cond}) return; /* bc -> non-code 0x{t:08X} */"
                ));
            }
            self.branch_targets.push(tu);
            return Some(format!("if ({cond}) {}", self.tramp(tu)));
        }
        if mn == "bctr" {
            if let Some(cases) = self.s.jump_tables.get(&i.addr)
                && !cases.is_empty()
            {
                let mut arms = String::new();
                for &c in cases {
                    if self.in_range(i128::from(c)) {
                        let _ = write!(arms, "case 0x{c:08X}u: goto loc_{c:08X};");
                    } else {
                        self.branch_targets.push(c);
                        let _ = write!(arms, "case 0x{c:08X}u: {}", self.tramp(c));
                    }
                }
                if !arms.is_empty() {
                    return Some(format!(
                        "switch ((uint32_t)ctx->ctr) {{ {arms} default: ps3_indirect_call(ctx); return; }} return;"
                    ));
                }
            }
            return Some("ps3_indirect_call(ctx); return;".into());
        }
        if mn == "bctrl" {
            return Some(format!(
                "ctx->lr = 0x{next:08X}; ps3_indirect_call(ctx); DRAIN_TRAMPOLINE(ctx);"
            ));
        }
        None
    }

    fn special(&self, i: &In<'_>) -> Option<String> {
        let mn = i.mn;
        let a = i.r(0);
        let fxm_mask = |fxm: u32| {
            (0..8u32)
                .filter(|f| fxm & (0x80 >> f) != 0)
                .fold(0u32, |m, f| m | (0xF << (28 - 4 * f)))
        };
        Some(match mn {
            "mflr" => format!("ctx->gpr[{a}] = ctx->lr;"),
            "mtlr" => format!("ctx->lr = ctx->gpr[{a}];"),
            "mfctr" => format!("ctx->gpr[{a}] = ctx->ctr;"),
            "mtctr" => format!("ctx->ctr = ctx->gpr[{a}];"),
            "mfcr" | "mfocrf" => {
                if (i.raw >> 20) & 1 != 0 {
                    let mask = fxm_mask((i.raw >> 12) & 0xFF);
                    format!("ctx->gpr[{a}] = ctx->cr & 0x{mask:08X}u;")
                } else {
                    format!("ctx->gpr[{a}] = ctx->cr;")
                }
            }
            "mfspr" | "mtspr" => {
                let (spr_op, gpr_op) = if mn == "mfspr" {
                    (i.op(1), i.op(0))
                } else {
                    (i.op(0), i.op(1))
                };
                let s = spr_op.trim().to_uppercase();
                let field = match s.as_str() {
                    "XER" | "1" => Some("xer"),
                    "LR" | "8" => Some("lr"),
                    "CTR" | "9" => Some("ctr"),
                    _ => None,
                };
                let g = reg_idx(gpr_op);
                if s == "VRSAVE" || s == "256" {
                    return Some(if mn == "mfspr" {
                        format!("ctx->gpr[{g}] = ctx->vrsave;")
                    } else {
                        format!("ctx->vrsave = (uint32_t)ctx->gpr[{g}];")
                    });
                }
                match (field, mn) {
                    (None, _) => format!("/* {mn} {}: unsupported SPR -- no-op */;", i.opstr),
                    (Some(f), "mfspr") => format!("ctx->gpr[{g}] = ctx->{f};"),
                    (Some("xer"), _) => format!(
                        "ctx->xer = (uint32_t)ctx->gpr[{g}] & 0xE000007Fu; PPU_SO_WRITTEN(ctx->xer >> 31, 0x{:08X}u);",
                        i.addr
                    ),
                    (Some(f), _) => format!("ctx->{f} = ctx->gpr[{g}];"),
                }
            }
            "mtvscr" => format!(
                "{{ const uint8_t* _b = (const uint8_t*)&ctx->vr[{}]; ctx->vscr = ((uint32_t)_b[12] << 24 | (uint32_t)_b[13] << 16 | (uint32_t)_b[14] << 8 | _b[15]) & 0x00010001u; }}",
                int(i.op(0).get(1..).unwrap_or(""))
            ),
            "mfvscr" => format!(
                "{{ uint8_t* _d = (uint8_t*)&ctx->vr[{}]; memset(_d, 0, 12); _d[12] = 0; _d[13] = (uint8_t)(ctx->vscr >> 16); _d[14] = 0; _d[15] = (uint8_t)ctx->vscr; }}",
                int(i.op(0).get(1..).unwrap_or(""))
            ),
            "mtcr" => format!(
                "ctx->cr = (uint32_t)ctx->gpr[{}];",
                reg_idx(i.ops.last().copied().unwrap_or(""))
            ),
            "mtcrf" => {
                let crm = if i.ops.len() > 1 {
                    py_int0(i.op(0)).unwrap_or(0)
                } else {
                    0xFF
                };
                #[allow(
                    clippy::cast_possible_truncation,
                    clippy::cast_sign_loss,
                    reason = "an 8-bit field"
                )]
                let mask = fxm_mask(crm as u32);
                let rs = reg_idx(i.ops.last().copied().unwrap_or(""));
                if mask == 0xFFFF_FFFF {
                    format!("ctx->cr = (uint32_t)ctx->gpr[{rs}];")
                } else {
                    format!(
                        "ctx->cr = (ctx->cr & 0x{:08X}u) | ((uint32_t)ctx->gpr[{rs}] & 0x{mask:08X}u);",
                        !mask
                    )
                }
            }
            "sc" => "lv2_syscall(ctx);".into(),
            _ => return None,
        })
    }

    #[allow(clippy::too_many_lines, reason = "the Python's handlers in order")]
    fn fp(&self, i: &In<'_>) -> Option<String> {
        let mn = i.mn;
        let (a, b, c) = (i.r(0), i.r(1), i.r(2));
        if matches!(mn, "lfs" | "lfsu" | "lfd" | "lfdu")
            && let Some((disp, base)) = disp_base(i.op(1))
        {
            let from = mem_base(base);
            let mut line = if mn == "lfs" || mn == "lfsu" {
                format!(
                    "{{ uint32_t tmp = vm_read32({from} + {disp}); float ftmp; memcpy(&ftmp, &tmp, 4); ctx->fpr[{a}] = ftmp; }}"
                )
            } else {
                format!(
                    "{{ uint64_t tmp = vm_read64({from} + {disp}); memcpy(&ctx->fpr[{a}], &tmp, 8); }}"
                )
            };
            if mn.ends_with('u') {
                let _ = write!(line, " ctx->gpr[{base}] += {disp};");
            }
            return Some(line);
        }
        if matches!(mn, "stfs" | "stfsu" | "stfd" | "stfdu")
            && let Some((disp, base)) = disp_base(i.op(1))
        {
            let to = mem_base(base);
            let mut line = if mn == "stfs" || mn == "stfsu" {
                format!(
                    "{{ float ftmp = (float)ctx->fpr[{a}]; uint32_t tmp; memcpy(&tmp, &ftmp, 4); vm_write32({to} + {disp}, tmp); }}"
                )
            } else {
                format!(
                    "{{ uint64_t tmp; memcpy(&tmp, &ctx->fpr[{a}], 8); vm_write64({to} + {disp}, tmp); }}"
                )
            };
            if mn.ends_with('u') {
                let _ = write!(line, " ctx->gpr[{base}] += {disp};");
            }
            return Some(line);
        }
        let base_mn = mn.trim_end_matches('.');
        let single = |e: String| {
            if base_mn.ends_with('s') {
                format!("ppu_fp_single({e})")
            } else {
                e
            }
        };
        let bin = match base_mn {
            "fadd" | "fadds" => Some("ppu_fadd"),
            "fsub" | "fsubs" => Some("ppu_fsub"),
            "fmul" | "fmuls" => Some("ppu_fmul"),
            "fdiv" | "fdivs" => Some("ppu_fdiv"),
            _ => None,
        };
        if let Some(h) = bin {
            return Some(format!(
                "ctx->fpr[{a}] = {};",
                single(format!("{h}(ctx->fpr[{b}], ctx->fpr[{c}])"))
            ));
        }
        let fma = match base_mn {
            "fmadd" | "fmadds" => Some((0, 0)),
            "fmsub" | "fmsubs" => Some((1, 0)),
            "fnmadd" | "fnmadds" => Some((0, 1)),
            "fnmsub" | "fnmsubs" => Some((1, 1)),
            _ => None,
        };
        let d = i.r(3);
        Some(match base_mn {
            "fmr" => format!("ctx->fpr[{a}] = ctx->fpr[{b}];"),
            "fneg" => format!("ctx->fpr[{a}] = -ctx->fpr[{b}];"),
            "fabs" => format!("ctx->fpr[{a}] = fabs(ctx->fpr[{b}]);"),
            "fnabs" => format!("ctx->fpr[{a}] = -fabs(ctx->fpr[{b}]);"),
            _ if fma.is_some() => {
                let (nb, nr) = fma.unwrap_or_default();
                format!(
                    "ctx->fpr[{a}] = {};",
                    single(format!(
                        "ppu_fmadd_core(ctx->fpr[{b}], ctx->fpr[{c}], ctx->fpr[{d}], {nb}, {nr})"
                    ))
                )
            }
            "frsp" => format!("ctx->fpr[{a}] = ppu_frsp(ctx->fpr[{b}]);"),
            "fctiw" | "fctiwz" => format!(
                "{{ int64_t iv = (int32_t)ppu_f2i32(ctx->fpr[{b}], {}); memcpy(&ctx->fpr[{a}], &iv, 8); }}",
                u8::from(!base_mn.ends_with('z'))
            ),
            "fctid" | "fctidz" => format!(
                "{{ uint64_t iv = ppu_f2i64(ctx->fpr[{b}], {}); memcpy(&ctx->fpr[{a}], &iv, 8); }}",
                u8::from(!base_mn.ends_with('z'))
            ),
            "fcfid" => format!(
                "{{ int64_t iv; memcpy(&iv, &ctx->fpr[{b}], 8); ctx->fpr[{a}] = (double)iv; }}"
            ),
            "fsqrt" => format!("ctx->fpr[{a}] = sqrt(ctx->fpr[{b}]);"),
            "fsqrts" => format!("ctx->fpr[{a}] = (double)(float)sqrt(ctx->fpr[{b}]);"),
            "frsqrte" => format!("ctx->fpr[{a}] = 1.0 / sqrt(ctx->fpr[{b}]);"),
            "frsqrtes" => format!("ctx->fpr[{a}] = (double)(float)(1.0 / sqrt(ctx->fpr[{b}]));"),
            "fre" => format!("ctx->fpr[{a}] = 1.0 / ctx->fpr[{b}];"),
            "fres" => format!("ctx->fpr[{a}] = (double)(float)(1.0 / ctx->fpr[{b}]);"),
            "fsel" => {
                format!("ctx->fpr[{a}] = (ctx->fpr[{b}] >= 0.0) ? ctx->fpr[{c}] : ctx->fpr[{d}];")
            }
            "fcmpu" | "fcmpo" => {
                let (bf, k) = cr_and(i);
                let (fa, fb) = (i.r(k), i.r(k + 1));
                let shift = (7 - bf) * 4;
                format!(
                    "{{ double a = ctx->fpr[{fa}]; double b = ctx->fpr[{fb}]; uint32_t cr_val = (a != a || b != b) ? 1 : (a < b) ? 8 : (a > b) ? 4 : 2; ctx->cr = (ctx->cr & ~(0xFu << {shift})) | (cr_val << {shift}); }}"
                )
            }
            _ => return None,
        })
    }

    #[allow(clippy::too_many_lines, reason = "the Python's handlers in order")]
    fn misc(&self, i: &In<'_>) -> Option<String> {
        let mn = i.mn;
        let (a, b, c) = (i.r(0), i.r(1), i.r(2));
        let carry = |x: &str| {
            format!(
                "{{ uint64_t ca = (ctx->xer >> 29) & 1; uint64_t a = {x}, b = ~0ULL; uint64_t s1 = a + b; uint64_t co = (s1 < a); uint64_t result = s1 + ca; co |= (result < s1); ctx->xer = (ctx->xer & ~(1u << 29)) | ((uint32_t)co << 29); ctx->gpr[{a}] = result; }}"
            )
        };
        let crop = |expr: &str| {
            let (bt, ba, bb) = (int(i.op(0)), int(i.op(1)), int(i.op(2)));
            format!(
                "{{ uint32_t a = (ctx->cr >> (31 - {ba})) & 1; uint32_t b = (ctx->cr >> (31 - {bb})) & 1; ctx->cr = (ctx->cr & ~(1u << (31 - {bt}))) | ({expr} << (31 - {bt})); }}"
            )
        };
        let raw = i.raw;
        let base_mn = mn.trim_end_matches('.');
        let ea_plain = |ra: &str, rb: &str| {
            if ra == "0" {
                format!("ctx->gpr[{rb}]")
            } else {
                format!("ctx->gpr[{ra}] + ctx->gpr[{rb}]")
            }
        };
        let upd = |body: &str| {
            format!("{{ uint64_t ea = ctx->gpr[{b}] + ctx->gpr[{c}]; {body} ctx->gpr[{b}] = ea; }}")
        };
        Some(match mn {
            "mulld" => format!("ctx->gpr[{a}] = ctx->gpr[{b}] * ctx->gpr[{c}];"),
            "mullw" => format!(
                "ctx->gpr[{a}] = (int64_t)(int32_t)((int32_t)ctx->gpr[{b}] * (int32_t)ctx->gpr[{c}]);"
            ),
            "divd" => format!(
                "{{ int64_t _a=(int64_t)ctx->gpr[{b}], _b=(int64_t)ctx->gpr[{c}]; ctx->gpr[{a}] = (_b==0||(_a==(int64_t)0x8000000000000000LL&&_b==-1))?0:_a/_b; }}"
            ),
            "divdu" => {
                format!("ctx->gpr[{a}] = (ctx->gpr[{c}] != 0) ? ctx->gpr[{b}] / ctx->gpr[{c}] : 0;")
            }
            _ if mn.starts_with("adde") => format!(
                "{{ uint64_t ca = (ctx->xer >> 29) & 1; uint64_t result = ctx->gpr[{b}] + ctx->gpr[{c}] + ca; ctx->xer = (ctx->xer & ~(1u << 29)) | ((result < ctx->gpr[{b}] || (ca && result == ctx->gpr[{b}])) ? (1u << 29) : 0); ctx->gpr[{a}] = result; }}"
            ),
            "addze" | "addze." => format!(
                "{{ uint64_t ca = (ctx->xer >> 29) & 1; uint64_t result = ctx->gpr[{b}] + ca; ctx->xer = (ctx->xer & ~(1u << 29)) | ((result < ctx->gpr[{b}]) ? (1u << 29) : 0); ctx->gpr[{a}] = result; }}"
            ),
            _ if mn.starts_with("subfe") => format!(
                "{{ uint64_t ca = (ctx->xer >> 29) & 1; uint64_t a = ~ctx->gpr[{b}], b = ctx->gpr[{c}]; uint64_t s1 = a + b; uint64_t co = (s1 < a); uint64_t result = s1 + ca; co |= (result < s1); ctx->xer = (ctx->xer & ~(1u << 29)) | ((uint32_t)co << 29); ctx->gpr[{a}] = result; }}"
            ),
            _ if mn.starts_with("addc") => format!(
                "{{ uint64_t result = ctx->gpr[{b}] + ctx->gpr[{c}]; ctx->xer = (ctx->xer & ~(1u << 29)) | ((result < ctx->gpr[{b}]) ? (1u << 29) : 0); ctx->gpr[{a}] = result; }}"
            ),
            _ if mn.starts_with("subfc") => format!(
                "{{ uint64_t result = ~ctx->gpr[{b}] + ctx->gpr[{c}] + 1; ctx->xer = (ctx->xer & ~(1u << 29)) | ((ctx->gpr[{c}] >= ctx->gpr[{b}]) ? (1u << 29) : 0); ctx->gpr[{a}] = result; }}"
            ),
            "cror" => crop("(a | b)"),
            "crand" => crop("(a & b)"),
            "crnand" => crop("(~(a & b) & 1)"),
            "crxor" => crop("(a ^ b)"),
            "crnor" => crop("(~(a | b) & 1)"),
            "creqv" => crop("(~(a ^ b) & 1)"),
            "crorc" => crop("(a | (~b & 1))"),
            "crandc" => crop("(a & (~b & 1))"),
            "mcrf" => {
                let f = |o: &str| o.strip_prefix("cr").map_or_else(|| int(o), int);
                let (dst, src) = ((7 - f(i.op(0))) * 4, (7 - f(i.op(1))) * 4);
                format!(
                    "{{ uint32_t field = (ctx->cr >> {src}) & 0xF; ctx->cr = (ctx->cr & ~(0xFu << {dst})) | (field << {dst}); }}"
                )
            }
            _ if mn.starts_with("rlwnm") => format!(
                "ctx->gpr[{a}] = ppc_rlw64(ctx->gpr[{b}], (int)(ctx->gpr[{c}] & 31), {}, {}, 0, 0);",
                int(i.op(3)),
                int(i.op(4))
            ),
            _ if base_mn == "mffs" => {
                format!("{{ uint64_t fpscr64 = ctx->fpscr; memcpy(&ctx->fpr[{a}], &fpscr64, 8); }}")
            }
            _ if base_mn == "mtfsb0" || base_mn == "mtfsb1" => format!(
                "ppu_mtfsb(ctx, {}, {});",
                (raw >> 21) & 31,
                u8::from(mn.starts_with("mtfsb1"))
            ),
            _ if base_mn == "mtfsfi" => {
                let (bf, u) = ((raw >> 23) & 7, (raw >> 12) & 0xF);
                format!(
                    "ppu_mtfsf(ctx, 0x{:02X}u, 0x{:08X}u);",
                    0x80 >> bf,
                    (u64::from(u) << (28 - 4 * bf)) & 0xFFFF_FFFF
                )
            }
            _ if base_mn == "mtfsf" => format!(
                "{{ uint64_t _v; memcpy(&_v, &ctx->fpr[{}], 8); ppu_mtfsf(ctx, 0x{:02X}u, (uint32_t)_v); }}",
                (raw >> 11) & 31,
                (raw >> 17) & 0xFF
            ),
            "mcrfs" => {
                let (bf, bfa) = ((raw >> 23) & 7, (raw >> 18) & 7);
                let sh = 28 - 4 * bf;
                format!(
                    "{{ uint32_t _f = ppu_mcrfs(ctx, {bfa}); ctx->cr = (ctx->cr & ~(0xFu << {sh})) | (_f << {sh}); }}"
                )
            }
            "stdux" => upd(&format!("vm_write64(ea, ctx->gpr[{a}]);")),
            "stwux" => upd(&format!("vm_write32(ea, (uint32_t)ctx->gpr[{a}]);")),
            "ldux" => upd(&format!("ctx->gpr[{a}] = vm_read64(ea);")),
            "lwzux" => upd(&format!("ctx->gpr[{a}] = vm_read32(ea);")),
            "lwarx" | "ldarx" => format!(
                "{{ uint64_t ea = {}; ppu_resv_publish(ctx, (uint32_t)ea); ctx->gpr[{a}] = {}(ea); ctx->reserve_value = ctx->gpr[{a}]; }}",
                ea_plain(b, c),
                if mn == "lwarx" {
                    "vm_read32"
                } else {
                    "vm_read64"
                }
            ),
            "stwcx" | "stwcx." => format!(
                "{{ uint64_t ea = {}; int _sc = (ctx->reserve_addr == (uint32_t)ea) && ppu_stwcx32(ea, (uint32_t)ctx->reserve_value, (uint32_t)ctx->gpr[{a}]); ctx->cr = (ctx->cr & ~(0xFu << 28)) | (_sc ? (2u << 28) : 0u) | (PPU_SO(ctx) << 28); ctx->reserve_addr = 0; }}",
                ea_plain(b, c)
            ),
            "stdcx" | "stdcx." => format!(
                "{{ uint64_t ea = {}; int _sc = (ctx->reserve_addr == (uint32_t)ea) && ppu_stdcx64(ea, ctx->reserve_value, ctx->gpr[{a}]); ctx->cr = (ctx->cr & ~(0xFu << 28)) | (_sc ? (2u << 28) : 0u) | (PPU_SO(ctx) << 28); ctx->reserve_addr = 0; }}",
                ea_plain(b, c)
            ),
            "dst" | "dstst" | "dss" => format!("/* {mn}: data-stream hint */;"),
            "stvlx" | "stvlxl" | "stvrx" | "stvrxl" => {
                let lp = if mn.starts_with("stvl") {
                    "for (uint32_t i = 0; i < 16u - sh; i++) m[sh + i] = s[i];"
                } else {
                    "for (uint32_t i = 16u - sh; i < 16u; i++) m[i - (16u - sh)] = s[i];"
                };
                format!(
                    "{{ uint64_t ea = {}; uint32_t sh = (uint32_t)(ea & 0xF); uint8_t* m = vm_base + (uint32_t)(ea & ~0xFULL); const uint8_t* s = (const uint8_t*)&ctx->vr[{}]; {lp} }}",
                    xea(b, c),
                    vreg(i.op(0))
                )
            }
            "lwaux" => upd(&format!("ctx->gpr[{a}] = (int64_t)(int32_t)vm_read32(ea);")),
            "stdbrx" => format!(
                "{{ uint64_t ea = {}; uint64_t raw = ctx->gpr[{a}]; ppu_vst((uint32_t)ea, &raw, 8); }}",
                xea(b, c)
            ),
            "lswi" | "lswx" | "stswi" | "stswx" => {
                let (ea, n) = if mn.ends_with('i') {
                    let nb = int(i.op(2));
                    let nb = if nb == 0 { 32 } else { nb };
                    (mem_base(b), nb.to_string())
                } else {
                    (xea(b, c), "(ctx->xer & 0x7Fu)".to_string())
                };
                let body = if mn.starts_with('l') {
                    "for (uint32_t i = 0; i < n; i++) { uint32_t r = (rt + i / 4) & 31, k = i & 3; if (!k) ctx->gpr[r] = 0; ctx->gpr[r] |= (uint64_t)vm_read8(ea + i) << (24 - 8 * k); }"
                } else {
                    "for (uint32_t i = 0; i < n; i++) { uint32_t r = (rt + i / 4) & 31, k = i & 3; vm_write8(ea + i, (uint8_t)(ctx->gpr[r] >> (24 - 8 * k))); }"
                };
                format!("{{ uint64_t ea = {ea}; uint32_t n = {n}, rt = {a}; {body} }}")
            }
            "tw" | "twi" | "td" | "tdi" => format!("/* trap: {mn} {} — ignored */;", i.opstr),
            "lwbrx" | "lhbrx" | "ldbrx" => {
                let (ty, n) = match mn {
                    "lwbrx" => ("uint32_t", 4),
                    "lhbrx" => ("uint16_t", 2),
                    _ => ("uint64_t", 8),
                };
                format!(
                    "{{ uint64_t ea = {}; {ty} raw; ppu_vld(&raw, (uint32_t)ea, {n}); ctx->gpr[{a}] = raw; }}",
                    xea(b, c)
                )
            }
            "stwbrx" | "sthbrx" => {
                let (ty, n) = if mn == "stwbrx" {
                    ("uint32_t", 4)
                } else {
                    ("uint16_t", 2)
                };
                format!(
                    "{{ uint64_t ea = {}; {ty} raw = ({ty})ctx->gpr[{a}]; ppu_vst((uint32_t)ea, &raw, {n}); }}",
                    xea(b, c)
                )
            }
            "lwax" => format!(
                "{{ uint64_t ea = {}; ctx->gpr[{a}] = (int64_t)(int32_t)vm_read32(ea); }}",
                xea(b, c)
            ),
            "lhaux" => upd(&format!("ctx->gpr[{a}] = (int64_t)(int16_t)vm_read16(ea);")),
            "mftb" => format!("ctx->gpr[{a}] = ppu_timebase_now();"),
            "mftbu" => format!("ctx->gpr[{a}] = (ppu_timebase_now() >> 32);"),
            "dcbz" => format!(
                "{{ uint64_t ea = ({}) & ~0x7FULL; ppu_vzero((uint32_t)ea, 128); }}",
                xea(a, b)
            ),
            "dcbt" | "dcbtst" | "dcbf" | "dcbst" | "dcba" | "icbi" => {
                format!("/* {mn}: cache hint, no-op */;")
            }
            "sync" | "ptesync" => {
                format!("PPU_FENCE(seq_cst);   /* {mn}: full barrier, StoreLoad included */")
            }
            "lwsync" => "PPU_FENCE(acq_rel);   /* lwsync: everything but StoreLoad */".into(),
            "eieio" => "PPU_FENCE(release);   /* eieio: orders stores ahead of it */".into(),
            "isync" => "PPU_FENCE(acquire);   /* isync: discards speculation past it */".into(),
            _ if mn.starts_with("addme") => carry(&format!("ctx->gpr[{b}]")),
            _ if mn.starts_with("subfme") => carry(&format!("~ctx->gpr[{b}]")),
            _ if mn.starts_with("subfze") => format!(
                "{{ uint64_t ca = (ctx->xer >> 29) & 1; uint64_t result = ~ctx->gpr[{b}] + ca; ctx->xer = (ctx->xer & ~(1u << 29)) | ((ca && result == 0) ? (1u << 29) : 0); ctx->gpr[{a}] = result; }}"
            ),
            _ if mn.starts_with("mulhd") && !mn.starts_with("mulhdu") => format!(
                "ctx->gpr[{a}] = (uint64_t)ppc_mulhd((int64_t)ctx->gpr[{b}], (int64_t)ctx->gpr[{c}]);"
            ),
            _ if mn.starts_with("mulhdu") => {
                format!("ctx->gpr[{a}] = (uint64_t)ppc_mulhdu(ctx->gpr[{b}], ctx->gpr[{c}]);")
            }
            _ => return None,
        })
    }

    /// The vector handlers a lifted instruction can still reach: opcode-4 ops with a
    /// runtime helper return from [`vmx_helper`] first, so only these are live.
    #[allow(clippy::too_many_lines, reason = "the Python's handlers in order")]
    fn vector(&self, i: &In<'_>) -> Option<String> {
        let mn = i.mn;
        let (b, c) = (i.r(1), i.r(2));
        let v = |k: usize| vnum(i.op(k));
        let vr = |k: usize| vreg(i.op(k));
        match mn {
            "lvx" | "lvxl" => {
                return Some(format!(
                    "{{ uint64_t ea = ({}) & ~0xFULL; ppu_vld(&ctx->vr[{}], (uint32_t)ea, 16); }}",
                    xea(b, c),
                    vr(0)
                ));
            }
            "stvx" | "stvxl" => {
                return Some(format!(
                    "{{ uint64_t ea = ({}) & ~0xFULL; ppu_vst((uint32_t)ea, &ctx->vr[{}], 16); }}",
                    xea(b, c),
                    vr(0)
                ));
            }
            "lvlx" | "lvlxl" => {
                return Some(format!(
                    "{{ uint64_t ea = {}; uint32_t sh = (uint32_t)(ea & 0xF); uint8_t* m = vm_base + (uint32_t)(ea & ~0xFULL); uint8_t* d = (uint8_t*)&ctx->vr[{}]; for (int i = 0; i < 16; i++) d[i] = (sh + (uint32_t)i < 16) ? m[sh + i] : 0; }}",
                    xea(b, c),
                    vr(0)
                ));
            }
            "lvrx" | "lvrxl" => {
                return Some(format!(
                    "{{ uint64_t ea = {}; uint32_t sh = (uint32_t)(ea & 0xF); uint8_t* m = vm_base + (uint32_t)(ea & ~0xFULL); uint8_t* d = (uint8_t*)&ctx->vr[{}]; for (int i = 0; i < 16; i++) d[i] = ((uint32_t)i >= 16u - sh) ? m[i - (int)(16u - sh)] : 0; }}",
                    xea(b, c),
                    vr(0)
                ));
            }
            "lvebx" | "lvehx" | "lvewx" => {
                let size = match mn {
                    "lvebx" => 1,
                    "lvehx" => 2,
                    _ => 4,
                };
                let vd = vr(0);
                return Some(format!(
                    "{{ uint64_t ea = {}; ea &= ~{}ULL; memset(&ctx->vr[{vd}], 0, 16); ppu_vld((uint8_t*)&ctx->vr[{vd}] + (ea & 15), (uint32_t)ea, {size}); }}",
                    xea(b, c),
                    size - 1
                ));
            }
            "stvebx" | "stvehx" | "stvewx" => {
                let size = match mn {
                    "stvebx" => 1,
                    "stvehx" => 2,
                    _ => 4,
                };
                return Some(format!(
                    "{{ uint64_t ea = {}; ea &= ~{}ULL; ppu_vst((uint32_t)ea, (const uint8_t*)&ctx->vr[{}] + (ea & 15), {size}); }}",
                    xea(b, c),
                    size - 1,
                    vr(0)
                ));
            }
            "lvsl" => {
                return Some(format!(
                    "{{ uint8_t b = (uint8_t)(({}) & 0xF); for (int i = 0; i < 16; i++) ((uint8_t*)&ctx->vr[{}])[i] = b + i; }}",
                    xea(b, c),
                    vr(0)
                ));
            }
            "lvsr" => {
                return Some(format!(
                    "{{ uint8_t b = (uint8_t)(16 - (({}) & 0xF)); for (int i = 0; i < 16; i++) ((uint8_t*)&ctx->vr[{}])[i] = b + i; }}",
                    xea(b, c),
                    vr(0)
                ));
            }
            _ => {}
        }
        let u64x2 = |expr: &str| {
            format!(
                "{{ uint64_t* d = (uint64_t*)&ctx->vr[{}]; uint64_t* a = (uint64_t*)&ctx->vr[{}]; uint64_t* b = (uint64_t*)&ctx->vr[{}]; {expr} }}",
                v(0),
                v(1),
                v(2)
            )
        };
        let u64x2_tight = |expr: &str| {
            format!(
                "{{ uint64_t* d=(uint64_t*)&ctx->vr[{}]; uint64_t* a=(uint64_t*)&ctx->vr[{}]; uint64_t* b=(uint64_t*)&ctx->vr[{}]; {expr} }}",
                v(0),
                v(1),
                v(2)
            )
        };
        Some(match mn {
            "vperm" => format!(
                "ppu_vperm_bytes(&ctx->vr[{}], &ctx->vr[{}], &ctx->vr[{}], &ctx->vr[{}]);",
                v(0),
                v(1),
                v(2),
                v(3)
            ),
            "vspltw" => format!(
                "{{ uint32_t* d = (uint32_t*)&ctx->vr[{}]; uint32_t val = ((uint32_t*)&ctx->vr[{}])[{}]; d[0] = d[1] = d[2] = d[3] = val; }}",
                v(0),
                v(1),
                int(i.op(2)) & 3
            ),
            "vxor" => u64x2("d[0] = a[0] ^ b[0]; d[1] = a[1] ^ b[1];"),
            "vor" => u64x2("d[0] = a[0] | b[0]; d[1] = a[1] | b[1];"),
            "vmrghb" | "vmrghh" | "vmrghw" | "vmrglb" | "vmrglh" | "vmrglw" => {
                let (ty, n) = match &mn[5..6] {
                    "b" => ("uint8_t", 16),
                    "h" => ("uint16_t", 8),
                    _ => ("uint32_t", 4),
                };
                let half = n / 2;
                let start = if &mn[4..5] == "h" { 0 } else { half };
                let asg: Vec<String> = (0..half)
                    .map(|k| {
                        format!(
                            "t[{}]=a[{}]; t[{}]=b[{}];",
                            2 * k,
                            start + k,
                            2 * k + 1,
                            start + k
                        )
                    })
                    .collect();
                format!(
                    "{{ {ty}* d=({ty}*)&ctx->vr[{}]; {ty}* a=({ty}*)&ctx->vr[{}]; {ty}* b=({ty}*)&ctx->vr[{}]; {ty} t[{n}]; {} memcpy(d, t, 16); }}",
                    v(0),
                    v(1),
                    v(2),
                    asg.join(" ")
                )
            }
            "vsel" => format!(
                "{{ uint64_t* d=(uint64_t*)&ctx->vr[{}]; uint64_t* a=(uint64_t*)&ctx->vr[{}]; uint64_t* b=(uint64_t*)&ctx->vr[{}]; uint64_t* c=(uint64_t*)&ctx->vr[{}]; d[0]=(a[0]&~c[0])|(b[0]&c[0]); d[1]=(a[1]&~c[1])|(b[1]&c[1]); }}",
                v(0),
                v(1),
                v(2),
                v(3)
            ),
            "vsldoi" => format!(
                "{{ uint8_t tmp[32]; memcpy(tmp, &ctx->vr[{}], 16); memcpy(tmp+16, &ctx->vr[{}], 16); memcpy(&ctx->vr[{}], tmp + {}, 16); }}",
                v(1),
                v(2),
                v(0),
                int(i.op(3))
            ),
            "vand" => format!(
                "{{ uint64_t* d=(uint64_t*)&ctx->vr[{}]; uint64_t* a=(uint64_t*)&ctx->vr[{}]; uint64_t* b=(uint64_t*)&ctx->vr[{}]; for(int i=0;i<2;i++) d[i]=a[i]&b[i]; }}",
                v(0),
                v(1),
                v(2)
            ),
            "vaddubm" | "vadduhm" | "vadduwm" | "vsububm" | "vsubuhm" | "vsubuwm" => {
                let (ty, n, w) = match &mn[5..6] {
                    "b" => ("uint8_t", 16, 1),
                    "h" => ("uint16_t", 8, 2),
                    _ => ("uint32_t", 4, 4),
                };
                let op = if mn.starts_with("vadd") { "+" } else { "-" };
                format!(
                    "{{ const uint8_t* a=(const uint8_t*)&ctx->vr[{}]; const uint8_t* b=(const uint8_t*)&ctx->vr[{}]; uint8_t d[16]; for(int i=0;i<{n};i++){{ {ty} x=0,y=0; for(int k=0;k<{w};k++){{ x=({ty})((x<<8)|a[i*{w}+k]); y=({ty})((y<<8)|b[i*{w}+k]); }} {ty} r=({ty})(x{op}y); for(int k=0;k<{w};k++) d[i*{w}+k]=(uint8_t)(r>>(8*({w}-1-k))); }} memcpy(&ctx->vr[{}], d, 16); }}",
                    v(1),
                    v(2),
                    v(0)
                )
            }
            "vandc" => u64x2_tight("d[0]=a[0]&~b[0]; d[1]=a[1]&~b[1];"),
            "vnor" => u64x2_tight("d[0]=~(a[0]|b[0]); d[1]=~(a[1]|b[1]);"),
            _ if mn.len() == 6
                && (mn.starts_with("vmax") || mn.starts_with("vmin"))
                && matches!(&mn[4..], "ub" | "uh" | "uw" | "sb" | "sh" | "sw") =>
            {
                let (ty, n) = match &mn[4..] {
                    "ub" => ("uint8_t", 16),
                    "uh" => ("uint16_t", 8),
                    "uw" => ("uint32_t", 4),
                    "sb" => ("int8_t", 16),
                    "sh" => ("int16_t", 8),
                    _ => ("int32_t", 4),
                };
                let cmp = if mn.starts_with("vmax") { ">" } else { "<" };
                let w = 16 / n;
                let (vd, va, vb) = (v(0), v(1), v(2));
                if w == 1 {
                    format!(
                        "{{ {ty}* d=({ty}*)&ctx->vr[{vd}]; {ty}* a=({ty}*)&ctx->vr[{va}]; {ty}* b=({ty}*)&ctx->vr[{vb}]; for(int i=0;i<{n};i++) d[i]=a[i]{cmp}b[i]?a[i]:b[i]; }}"
                    )
                } else {
                    format!(
                        "{{ const uint8_t* a=(const uint8_t*)&ctx->vr[{va}]; const uint8_t* b=(const uint8_t*)&ctx->vr[{vb}]; uint8_t o[16]; for(int i=0;i<{n};i++){{ uint32_t ux=0,uy=0; for(int k=0;k<{w};k++){{ ux=(ux<<8)|a[i*{w}+k]; uy=(uy<<8)|b[i*{w}+k]; }} {ty} x=({ty})ux, y=({ty})uy; {ty} r=(x{cmp}y)?x:y; for(int k=0;k<{w};k++) o[i*{w}+k]=(uint8_t)((({ty})r)>>(8*({w}-1-k))); }} memcpy(&ctx->vr[{vd}], o, 16); }}"
                    )
                }
            }
            "vspltisb" | "vspltish" | "vspltisw" => {
                let vd = v(0);
                let o = i.op(1);
                let mut simm = if o.starts_with('v') { vnum(o) } else { int(o) };
                if simm > 15 {
                    simm -= 32;
                }
                match mn {
                    "vspltisb" => format!("{{ memset(&ctx->vr[{vd}], (uint8_t){simm}, 16); }}"),
                    "vspltish" => format!(
                        "{{ uint8_t* p=(uint8_t*)&ctx->vr[{vd}]; uint16_t hv=(uint16_t)((int16_t){simm}); for(int i=0;i<8;i++){{ p[i*2]=(uint8_t)(hv>>8); p[i*2+1]=(uint8_t)hv; }} }}"
                    ),
                    _ => format!(
                        "{{ uint32_t v[4]; for(int i=0;i<4;i++) v[i]=(uint32_t)(int32_t){simm}; ppu_vstu4(&ctx->vr[{vd}],v); }}"
                    ),
                }
            }
            "vspltb" => format!(
                "{{ uint8_t* d=(uint8_t*)&ctx->vr[{}]; uint8_t* b=(uint8_t*)&ctx->vr[{}]; uint8_t v=b[{}]; for(int i=0;i<16;i++) d[i]=v; }}",
                v(0),
                v(1),
                int(i.op(2)) & 15
            ),
            "vsplth" => format!(
                "{{ uint16_t* d=(uint16_t*)&ctx->vr[{}]; uint16_t* b=(uint16_t*)&ctx->vr[{}]; uint16_t v=b[{}]; for(int i=0;i<8;i++) d[i]=v; }}",
                v(0),
                v(1),
                int(i.op(2)) & 7
            ),
            _ => return None,
        })
    }

    fn fallback(&self, i: &In<'_>) -> String {
        let _ = self;
        format!("/* TODO: {} {} */;", i.mn, i.opstr)
    }
}

/// `int(op[1:])` of a vector register operand.
fn vnum(op: &str) -> i128 {
    int(op.get(1..).unwrap_or(""))
}

/// `int(op[1:])` for a `vN` operand, else `_reg_idx(op)`.
fn vreg(op: &str) -> String {
    if op.starts_with('v') {
        vnum(op).to_string()
    } else {
        reg_idx(op).to_string()
    }
}

/// `_VMX_VX_NAMES`: opcode-4 names by 11-bit XO.
#[allow(clippy::too_many_lines, reason = "one table")]
const fn vx_name(xo: u32) -> Option<&'static str> {
    Some(match xo {
        0 => "vaddubm",
        2 => "vmaxub",
        4 => "vrlb",
        6 => "vcmpequb",
        8 => "vmuloub",
        10 => "vaddfp",
        12 => "vmrghb",
        14 => "vpkuhum",
        64 => "vadduhm",
        66 => "vmaxuh",
        68 => "vrlh",
        70 => "vcmpequh",
        72 => "vmulouh",
        74 => "vsubfp",
        76 => "vmrghh",
        78 => "vpkuwum",
        128 => "vadduwm",
        130 => "vmaxuw",
        132 => "vrlw",
        134 => "vcmpequw",
        140 => "vmrghw",
        142 => "vpkuhus",
        198 => "vcmpeqfp",
        206 => "vpkuwus",
        258 => "vmaxsb",
        260 => "vslb",
        264 => "vmulosb",
        266 => "vrefp",
        268 => "vmrglb",
        270 => "vpkshus",
        322 => "vmaxsh",
        324 => "vslh",
        328 => "vmulosh",
        330 => "vrsqrtefp",
        332 => "vmrglh",
        334 => "vpkswus",
        384 => "vaddcuw",
        386 => "vmaxsw",
        388 => "vslw",
        394 => "vexptefp",
        396 => "vmrglw",
        398 => "vpkshss",
        452 => "vsl",
        454 => "vcmpgefp",
        458 => "vlogefp",
        462 => "vpkswss",
        512 => "vaddubs",
        514 => "vminub",
        516 => "vsrb",
        518 => "vcmpgtub",
        520 => "vmuleub",
        522 => "vrfin",
        524 => "vspltb",
        526 => "vupkhsb",
        576 => "vadduhs",
        578 => "vminuh",
        580 => "vsrh",
        582 => "vcmpgtuh",
        584 => "vmuleuh",
        586 => "vrfiz",
        588 => "vsplth",
        590 => "vupkhsh",
        640 => "vadduws",
        642 => "vminuw",
        644 => "vsrw",
        646 => "vcmpgtuw",
        650 => "vrfip",
        652 => "vspltw",
        654 => "vupklsb",
        708 => "vsr",
        710 => "vcmpgtfp",
        714 => "vrfim",
        718 => "vupklsh",
        768 => "vaddsbs",
        770 => "vminsb",
        772 => "vsrab",
        774 => "vcmpgtsb",
        776 => "vmulesb",
        778 => "vcfux",
        782 => "vpkpx",
        832 => "vaddshs",
        834 => "vminsh",
        836 => "vsrah",
        838 => "vcmpgtsh",
        840 => "vmulesh",
        842 => "vcfsx",
        846 => "vupkhpx",
        896 => "vaddsws",
        898 => "vminsw",
        900 => "vsraw",
        902 => "vcmpgtsw",
        906 => "vctuxs",
        966 => "vcmpbfp",
        970 => "vctsxs",
        974 => "vupklpx",
        1024 => "vsububm",
        1026 => "vavgub",
        1028 => "vand",
        1030 => "vcmpequb.",
        1034 => "vmaxfp",
        1036 => "vslo",
        1088 => "vsubuhm",
        1090 => "vavguh",
        1092 => "vandc",
        1094 => "vcmpequh.",
        1098 => "vminfp",
        1100 => "vsro",
        1152 => "vsubuwm",
        1154 => "vavguw",
        1156 => "vor",
        1158 => "vcmpequw.",
        1220 => "vxor",
        1222 => "vcmpeqfp.",
        1282 => "vavgsb",
        1284 => "vnor",
        1346 => "vavgsh",
        1408 => "vsubcuw",
        1410 => "vavgsw",
        1478 => "vcmpgefp.",
        1536 => "vsububs",
        1542 => "vcmpgtub.",
        1544 => "vsum4ubs",
        1600 => "vsubuhs",
        1606 => "vcmpgtuh.",
        1608 => "vsum4shs",
        1664 => "vsubuws",
        1670 => "vcmpgtuw.",
        1672 => "vsum2sws",
        1734 => "vcmpgtfp.",
        1792 => "vsubsbs",
        1798 => "vcmpgtsb.",
        1800 => "vsum4sbs",
        1856 => "vsubshs",
        1862 => "vcmpgtsh.",
        1920 => "vsubsws",
        1926 => "vcmpgtsw.",
        1928 => "vsumsws",
        1990 => "vcmpbfp.",
        _ => return None,
    })
}

/// `_VMX_VA_NAMES`.
const fn va_name(xo: u32) -> Option<&'static str> {
    Some(match xo {
        0x20 => "vmhaddshs",
        0x21 => "vmhraddshs",
        0x22 => "vmladduhm",
        0x24 => "vmsumubm",
        0x25 => "vmsummbm",
        0x26 => "vmsumuhm",
        0x27 => "vmsumuhs",
        0x28 => "vmsumshm",
        0x29 => "vmsumshs",
        0x2A => "vsel",
        0x2B => "vperm",
        0x2E => "vmaddfp",
        0x2F => "vnmsubfp",
        _ => return None,
    })
}

/// A `_VMX_HELPERS` form.
enum Form {
    Ab,
    AbS,
    AbF,
    Abc,
    AbcS,
    AbcF,
    BF,
    U,
    US,
    Unpack(&'static str, u8),
    Cmp,
}

fn helper_form(mn: &str) -> Option<Form> {
    Some(match mn {
        "vrlb" | "vrlh" | "vrlw" | "vslb" | "vslh" | "vslw" | "vsrb" | "vsrh" | "vsrw"
        | "vsrab" | "vsrah" | "vsraw" | "vavgub" | "vavguh" | "vavguw" | "vavgsb" | "vavgsh"
        | "vavgsw" | "vaddcuw" | "vsubcuw" | "vmuleub" | "vmuloub" | "vmulesb" | "vmulosb"
        | "vmuleuh" | "vmulouh" | "vmulesh" | "vmulosh" | "vsl" | "vsr" | "vslo" | "vsro" => {
            Form::Ab
        }
        "vaddubs" | "vadduhs" | "vadduws" | "vaddsbs" | "vaddshs" | "vaddsws" | "vsububs"
        | "vsubuhs" | "vsubuws" | "vsubsbs" | "vsubshs" | "vsubsws" | "vsum4ubs" | "vsum4sbs"
        | "vsum4shs" | "vsum2sws" | "vsumsws" | "vpkuhum" | "vpkuwum" | "vpkuhus" | "vpkuwus"
        | "vpkshus" | "vpkswus" | "vpkshss" | "vpkswss" | "vpkpx" => Form::AbS,
        "vaddfp" | "vsubfp" | "vmaxfp" | "vminfp" => Form::AbF,
        "vmladduhm" | "vmsumubm" | "vmsummbm" | "vmsumuhm" | "vmsumshm" => Form::Abc,
        "vmhaddshs" | "vmhraddshs" | "vmsumuhs" | "vmsumshs" => Form::AbcS,
        "vmaddfp" | "vnmsubfp" => Form::AbcF,
        "vrefp" | "vrsqrtefp" | "vexptefp" | "vlogefp" | "vrfin" | "vrfiz" | "vrfip" | "vrfim" => {
            Form::BF
        }
        "vcfux" | "vcfsx" => Form::U,
        "vctuxs" | "vctsxs" => Form::US,
        "vupkhpx" => Form::Unpack("vmx_vupkpx", 0),
        "vupklpx" => Form::Unpack("vmx_vupkpx", 1),
        "vupkhsb" => Form::Unpack("vmx_vupksb", 0),
        "vupklsb" => Form::Unpack("vmx_vupksb", 1),
        "vupkhsh" => Form::Unpack("vmx_vupksh", 0),
        "vupklsh" => Form::Unpack("vmx_vupksh", 1),
        "vcmpequb" | "vcmpequh" | "vcmpequw" | "vcmpgtub" | "vcmpgtuh" | "vcmpgtuw"
        | "vcmpgtsb" | "vcmpgtsh" | "vcmpgtsw" | "vcmpeqfp" | "vcmpgefp" | "vcmpgtfp"
        | "vcmpbfp" => Form::Cmp,
        _ => return None,
    })
}

/// `_vmx_helper`: an opcode-4 op the runtime's `ppu_vmx.h` implements, keyed on the word.
fn vmx_helper(raw: u32) -> Option<String> {
    let va6 = raw & 0x3F;
    let mn = if (0x20..0x30).contains(&va6) {
        va_name(va6)
    } else {
        vx_name(raw & 0x7FF)
    }?;
    let mn = mn.trim_end_matches('.');
    let form = helper_form(mn)?;
    let (vd, va, vb, vc) = (
        (raw >> 21) & 31,
        (raw >> 16) & 31,
        (raw >> 11) & 31,
        (raw >> 6) & 31,
    );
    let (d, a, b, c) = (
        format!("&ctx->vr[{vd}]"),
        format!("&ctx->vr[{va}]"),
        format!("&ctx->vr[{vb}]"),
        format!("&ctx->vr[{vc}]"),
    );
    let f = format!("vmx_{mn}");
    Some(match form {
        Form::Unpack(func, lo) => format!("{func}({d}, {b}, {lo});"),
        Form::Ab => format!("{f}({d}, {a}, {b});"),
        Form::AbS => format!("{f}({d}, {a}, {b}, &ctx->vscr);"),
        Form::AbF => format!("{f}({d}, {a}, {b}, ctx->vscr);"),
        Form::Abc => format!("{f}({d}, {a}, {b}, {c});"),
        Form::AbcS => format!("{f}({d}, {a}, {b}, {c}, &ctx->vscr);"),
        Form::AbcF => format!("{f}({d}, {a}, {b}, {c}, ctx->vscr);"),
        Form::BF => format!("{f}({d}, {b}, ctx->vscr);"),
        Form::U => format!("{f}({d}, {b}, {va});"),
        Form::US => format!("{f}({d}, {b}, {va}, &ctx->vscr);"),
        Form::Cmp if (raw >> 10) & 1 != 0 => format!(
            "{{ uint32_t _c6 = {f}({d}, {a}, {b}); ctx->cr = (ctx->cr & ~0xF0u) | (_c6 << 4); }}"
        ),
        Form::Cmp => format!("(void){f}({d}, {a}, {b});"),
    })
}

/// `_OE_OV`: the XER[OV] expression of an XO-form op with OE set, by 9-bit XO.
const fn oe_ov(xo: u32) -> Option<&'static str> {
    Some(match xo {
        266 | 10 | 138 => "(((_a ^ _r) & (_b ^ _r)) >> 63)",
        40 | 8 | 136 => "(((~_a ^ _r) & (_b ^ _r)) >> 63)",
        234 => "(((_a ^ _r) & ~_r) >> 63)",
        202 => "(((_a ^ _r) & _r) >> 63)",
        232 => "(((~_a ^ _r) & ~_r) >> 63)",
        200 => "(((~_a ^ _r) & _r) >> 63)",
        104 => "(_a == 0x8000000000000000ull)",
        235 => {
            "({ int64_t _p = (int64_t)(int32_t)_a * (int64_t)(int32_t)_b; _p != (int64_t)(int32_t)_p; })"
        }
        233 => "({ int64_t _p; __builtin_mul_overflow((int64_t)_a, (int64_t)_b, &_p); })",
        491 => {
            "((uint32_t)_b == 0 || ((uint32_t)_a == 0x80000000u && (uint32_t)_b == 0xFFFFFFFFu))"
        }
        459 => "((uint32_t)_b == 0)",
        489 => "(_b == 0 || (_a == 0x8000000000000000ull && _b == ~0ull))",
        457 => "(_b == 0)",
        _ => return None,
    })
}

/// The register `_translate_vmx_aliased` renames an aliased source to.
const VMX_SNAPSHOT_REG: u32 = 99;

impl Tr<'_> {
    fn oe_wrap(i: &In<'_>, code: String) -> String {
        let raw = i.raw;
        if raw >> 26 != 31 || (raw >> 10) & 1 == 0 {
            return code;
        }
        let Some(ov) = oe_ov((raw >> 1) & 0x1FF) else {
            return code;
        };
        if code.is_empty() || code.starts_with("/*") {
            return code;
        }
        let (rt, ra, rb) = ((raw >> 21) & 31, (raw >> 16) & 31, (raw >> 11) & 31);
        format!(
            "{{ const uint64_t _a = ctx->gpr[{ra}], _b = ctx->gpr[{rb}]; (void)_b; {code} {{ const uint64_t _r = ctx->gpr[{rt}]; (void)_r; const uint32_t _ov = (uint32_t)({ov}); ctx->xer = (ctx->xer & ~0x40000000u) | (_ov << 30) | (_ov << 31); PPU_SO_WRITTEN(_ov, 0x{:08X}u); }} }}",
            i.addr
        )
    }

    /// `_translate_xo_base`: an OE/record variant with no handler lifts through its base op.
    fn xo_base(&mut self, i: &In<'_>) -> String {
        let code = self.op(i);
        let raw = i.raw;
        if raw >> 26 != 31 || oe_ov((raw >> 1) & 0x1FF).is_none() || !code.starts_with("/* TODO") {
            return code;
        }
        let mut base = i.mn.trim_end_matches('.');
        if (raw >> 10) & 1 != 0
            && let Some(b) = base.strip_suffix('o')
        {
            base = b;
        }
        let alt = In::new(i.addr, raw, base, i.opstr);
        let code2 = self.op(&alt);
        if code2.starts_with("/* TODO") {
            code
        } else {
            code2
        }
    }

    /// `_translate_vmx_aliased`.
    fn vmx_aliased(&mut self, i: &In<'_>) -> Option<String> {
        if !i.mn.starts_with('v') || i.ops.len() < 2 {
            return None;
        }
        let vd = i.ops[0];
        let is_vreg =
            vd.len() > 1 && vd.starts_with('v') && vd[1..].bytes().all(|b| b.is_ascii_digit());
        if !is_vreg || !i.ops[1..].contains(&vd) {
            return None;
        }
        let snap = format!("v{VMX_SNAPSHOT_REG}");
        let renamed: Vec<&str> = std::iter::once(vd)
            .chain(
                i.ops[1..]
                    .iter()
                    .map(|o| if *o == vd { snap.as_str() } else { o }),
            )
            .collect();
        let opstr = renamed.join(", ");
        let alias = In::new(i.addr, i.raw, i.mn, &opstr);
        let code = self.op(&alias);
        let tag = format!("ctx->vr[{VMX_SNAPSHOT_REG}]");
        if code.is_empty() || !code.contains(&tag) || code.starts_with("/*") {
            return None;
        }
        Some(format!(
            "{{ alignas(16) uint8_t _vsnap[16]; memcpy(_vsnap, &ctx->vr[{}], 16); {} }}",
            int(&vd[1..]),
            code.replace(&tag, "_vsnap")
        ))
    }

    /// `_translate`: the op, its overflow and record-form updates.
    pub fn translate(&mut self, i: &In<'_>) -> String {
        let mut code = self.vmx_aliased(i).unwrap_or_else(|| {
            let c = self.xo_base(i);
            Self::oe_wrap(i, c)
        });
        let mn = i.mn;
        if mn.ends_with('.')
            && !code.is_empty()
            && !code.starts_with("/*")
            && mn != "stwcx."
            && mn != "stdcx."
            && !["f", "v", "mt", "mf"].iter().any(|p| mn.starts_with(p))
            && let Some(first) = i.ops.first()
            && let Some(n) = first.strip_prefix('r')
            && !n.is_empty()
            && n.bytes().all(|b| b.is_ascii_digit())
        {
            let _ = write!(
                code,
                " {{ int64_t _r = (int64_t)ctx->gpr[{n}]; uint32_t _c = (_r < 0) ? 8u : (_r > 0) ? 4u : 2u; _c |= (uint32_t)PPU_SO(ctx); ctx->cr = (ctx->cr & 0x0FFFFFFFu) | (_c << 28); }}"
            );
        }
        if matches!(i.raw >> 26, 59 | 63)
            && i.raw & 1 != 0
            && !code.is_empty()
            && !code.starts_with("/*")
        {
            code.push_str(
                " ctx->cr = (ctx->cr & ~0x0F000000u) | ((ctx->fpscr >> 4) & 0x0F000000u);",
            );
        }
        code
    }

    /// `_patched_translate`: both forms of a run-time-switchable instruction patch.
    ///
    /// # Errors
    /// When the input word is not the one the patch expects, or the replacement branches.
    pub fn patched(
        &mut self,
        i: &In<'_>,
        orig: u32,
        new: u32,
        guard: &str,
    ) -> Result<String, String> {
        if i.raw != orig {
            return Err(format!(
                "insn patch at 0x{:08X}: the input has 0x{:08X}, the patch expects 0x{orig:08X} (wrong binary for this patch set?)",
                i.addr, i.raw
            ));
        }
        if matches!(new >> 26, 16..=19) {
            return Err(format!(
                "insn patch at 0x{:08X}: the replacement 0x{new:08X} is a branch/sc/CR op; not supported",
                i.addr
            ));
        }
        let alt = crate::ppu::disasm::decode(new, i.addr);
        let alt_in = In::new(i.addr, new, &alt.mnem, &alt.ops);
        let mut alt_c = self.translate(&alt_in);
        if alt_c.is_empty() {
            alt_c = "/* nop */;".into();
        }
        let mut orig_c = self.translate(i);
        if orig_c.is_empty() {
            orig_c = ";".into();
        }
        Ok(format!(
            "if ({guard}) {{ {alt_c} }} else {{ {orig_c} }}  /* insn patch 0x{:08X}: {orig:08X} -> {new:08X} */",
            i.addr
        ))
    }
}

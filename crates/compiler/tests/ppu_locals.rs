//! Registers in locals leave the machine as the lifter's own code does.
//!
//! Random programs of lifted statements (arithmetic, loads and stores, compares and
//! branches, bounded loops, calls, callee-saved snapshots, stack frames and tail transfers)
//! are compiled as written and after [`locals::run`], each run on the same random contexts
//! and memory. The whole context but the volatile CR fields has to match, and all of memory,
//! the stack included.

mod common;

use common::ps3recomp;
use perihelion_compiler::ppu::locals::{self, Options};
use std::fmt::Write as _;

struct Rng(u64);

impl Rng {
    const fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
    fn chance(&mut self, percent: u64) -> bool {
        self.below(100) < percent
    }
}

/// A volatile or callee-saved GPR a random statement may use (never r1, r2 or r13).
fn gpr(r: &mut Rng, saved: &[u32]) -> u32 {
    if !saved.is_empty() && r.chance(40) {
        #[allow(clippy::cast_possible_truncation, reason = "a small index")]
        return saved[r.below(saved.len() as u64) as usize];
    }
    [0, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12][usize::try_from(r.below(11)).unwrap()]
}

/// One plain statement as the lifter writes it.
#[allow(clippy::too_many_lines, reason = "one arm per statement form")]
fn statement(r: &mut Rng, saved: &[u32]) -> String {
    let (d, a, b) = (gpr(r, saved), gpr(r, saved), gpr(r, saved));
    let (fd, fa, fb) = (r.below(14), r.below(14), r.below(14));
    let (vd, va, vb) = (r.below(20), r.below(20), r.below(20));
    let field = [0, 1, 5, 6, 7, 2, 3, 4][usize::try_from(r.below(8)).unwrap()];
    let sh = 28 - 4 * field;
    let off = 8 * r.below(64);
    match r.below(20) {
        0 => format!("ctx->gpr[{d}] = ctx->gpr[{a}] + ctx->gpr[{b}];"),
        1 => format!("ctx->gpr[{d}] = ctx->gpr[{a}] ^ ctx->gpr[{b}];"),
        2 => format!("ctx->gpr[{d}] = (int64_t)(int32_t)({off});"),
        3 => format!("ctx->gpr[{d}] = vm_read32((ctx->gpr[{a}] & 0xFF8) + 0x{off:X});"),
        4 => format!("vm_write32((ctx->gpr[{a}] & 0xFF8) + 0x{off:X}, ctx->gpr[{b}]);"),
        5 => format!(
            "{{ int64_t a = (int32_t)ctx->gpr[{a}]; int64_t b = (int32_t)ctx->gpr[{b}]; uint32_t cr_val = ((a < b) ? 8 : (a > b) ? 4 : 2) | PPU_SO(ctx); ctx->cr = (ctx->cr & ~(0xFu << {sh})) | (cr_val << {sh}); }}"
        ),
        6 => format!(
            "ctx->gpr[{d}] = ctx->gpr[{a}] & ctx->gpr[{b}]; {{ int64_t _r = (int64_t)ctx->gpr[{d}]; uint32_t _c = (_r < 0) ? 8u : (_r > 0) ? 4u : 2u; _c |= (uint32_t)PPU_SO(ctx); ctx->cr = (ctx->cr & 0x0FFFFFFFu) | (_c << 28); }}"
        ),
        7 => format!(
            "{{ uint64_t _a = ctx->gpr[{a}]; uint64_t _r = _a + (uint64_t)(int64_t)(-{off}); ctx->gpr[{d}] = _r; ctx->xer = (ctx->xer & ~(1u << 29)) | ((_r < _a) ? (1u << 29) : 0u); }}"
        ),
        8 => format!(
            "{{ uint64_t ca = (ctx->xer >> 29) & 1; uint64_t result = ~ctx->gpr[{a}] + ca; ctx->xer = (ctx->xer & ~(1u << 29)) | ((ca && result == 0) ? (1u << 29) : 0); ctx->gpr[{d}] = result; }}"
        ),
        9 => format!("ctx->fpr[{fd}] = ctx->fpr[{fa}] + ctx->fpr[{fb}];"),
        10 => format!(
            "{{ uint32_t tmp = vm_read32((ctx->gpr[{a}] & 0xFF8) + 0x{off:X}); float ftmp; memcpy(&ftmp, &tmp, 4); ctx->fpr[{fd}] = ftmp; }}"
        ),
        11 => format!(
            "{{ uint64_t tmp; memcpy(&tmp, &ctx->fpr[{fa}], 8); vm_write64((ctx->gpr[{a}] & 0xFF8) + 0x{off:X}, tmp); }}"
        ),
        12 => format!(
            "{{ uint64_t* d = (uint64_t*)&ctx->vr[{vd}]; uint64_t* a = (uint64_t*)&ctx->vr[{va}]; uint64_t* b = (uint64_t*)&ctx->vr[{vb}]; d[0] = a[0] ^ b[0]; d[1] = a[1] ^ b[1]; }}"
        ),
        13 => format!(
            "{{ uint8_t b = (uint8_t)((ctx->gpr[{a}]) & 0xF); for (int i = 0; i < 16; i++) ((uint8_t*)&ctx->vr[{vd}])[i] = b + i; }}"
        ),
        14 => {
            let (x, y, z) = (r.below(32), r.below(32), r.below(32));
            format!(
                "{{ uint32_t a = (ctx->cr >> (31 - {x})) & 1; uint32_t b = (ctx->cr >> (31 - {y})) & 1; ctx->cr = (ctx->cr & ~(1u << (31 - {z}))) | ((a ^ b) << (31 - {z})); }}"
            )
        }
        15 => format!("ctx->gpr[{d}] = ctx->cr & 0x{:X}u;", 0xF << sh),
        16 => format!("ctx->xer = (uint32_t)ctx->gpr[{a}];"),
        17 => format!("ctx->gpr[{d}] = ctx->xer;"),
        18 => format!(
            "if (ctx->gpr[{a}] & 1) {{ {{ uint32_t* d = (uint32_t*)&ctx->vr[{vd}]; for (int i = 0; i < 4; i++) d[i] = 7; }} {{ uint32_t* d = (uint32_t*)&ctx->vr[{va}]; d[1] = 9; }} }}"
        ),
        _ => format!("ctx->gpr[{d}] = ppc_sraw(&ctx->xer, (int32_t)ctx->gpr[{a}], 0x3);"),
    }
}

/// Function N of COUNT: it may call only later ones, so the program ends.
fn function(r: &mut Rng, n: u64, count: u64) -> String {
    let addr = |k: u64| 0x0001_0000 + 0x1000 * k;
    let mut t = format!(
        "void func_{:08X}(ppu_context* PPU_NOALIAS ctx) {{\n    PPU_MM_SNAP\n",
        addr(n)
    );
    if n == WATCHED {
        // Named to the pass as observed; the probe looks like a guest access to it.
        t.push_str("        vm_probe_all();\n");
    }
    let mut saved: Vec<u32> = (14..32).filter(|_| r.chance(20)).collect();
    // Some write a callee-saved register without the snapshot, as fragments do.
    let honest = r.chance(85);
    let frame = 0x180;
    // Callee-saved FPRs, saved to the frame and loaded back; now and then the slot is reused.
    let fprs: Vec<u32> = (14..32).filter(|_| r.chance(15)).collect();
    let reused = r.chance(20);
    if honest {
        for s in &saved {
            let _ = writeln!(t, "        uint64_t _cs_{s} = ctx->gpr[{s}];");
        }
    }
    let _ = writeln!(
        t,
        "        vm_write64(ctx->gpr[1] + -0x{frame:X}, ctx->gpr[1]); ctx->gpr[1] += -0x{frame:X};"
    );
    if honest {
        for s in &saved {
            let _ = writeln!(
                t,
                "        vm_write64(ctx->gpr[1] + 0x{:X}, ctx->gpr[{s}]);",
                8 * s - 0x40
            );
            // The register's new value, kept in the frame among the saves (A Crack in Time's
            // 0051B85C does): the pass must not take it for another save.
            if r.chance(30) {
                let _ = writeln!(
                    t,
                    "        ctx->gpr[{s}] = ctx->gpr[3] + {s};\n        vm_write64(ctx->gpr[1] + 0x{:X}, ctx->gpr[{s}]);",
                    0x140 + 8 * (s % 8)
                );
            }
        }
    } else {
        saved.truncate(2);
    }
    for f in &fprs {
        let _ = writeln!(
            t,
            "        {{ uint64_t tmp; memcpy(&tmp, &ctx->fpr[{f}], 8); vm_write64(ctx->gpr[1] + 0x{:X}, tmp); }}",
            8 * f + 0x40
        );
    }
    for f in &fprs {
        let _ = writeln!(
            t,
            "        ctx->fpr[{f}] = ctx->fpr[{}] + ctx->fpr[{f}];",
            f % 14
        );
        if reused {
            let _ = writeln!(
                t,
                "        vm_write64(ctx->gpr[1] + 0x{:X}, ctx->gpr[3]);",
                8 * f + 0x40
            );
        }
    }
    let body = |t: &mut String, r: &mut Rng, len: u64| {
        for _ in 0..len {
            let callee = n + 1 + r.below(count);
            if r.chance(14) && callee < count {
                let (pre, post) = if r.chance(25) {
                    ("(void)0; ", "")
                } else {
                    ("", " DRAIN_TRAMPOLINE(ctx);")
                };
                if post.is_empty() {
                    let _ = writeln!(
                        t,
                        "        {pre}if (((ctx->cr >> {}) & 1)) {{ func_{:08X}(ctx); DRAIN_TRAMPOLINE(ctx); }}",
                        r.below(32),
                        addr(callee)
                    );
                } else {
                    let _ = writeln!(
                        t,
                        "        ctx->lr = 0x{:08X}; func_{:08X}(ctx);{post}",
                        r.next() & 0xFFFF,
                        addr(callee)
                    );
                }
            } else if r.chance(3) {
                let _ = writeln!(
                    t,
                    "        ctx->ctr = 0x{:08X}; ps3_indirect_call(ctx); DRAIN_TRAMPOLINE(ctx);",
                    addr(count + r.below(2))
                );
            } else if r.chance(4) {
                // The runtime looks at the thread's context from inside a guest access: only r1
                // has to be right there.
                t.push_str("        vm_probe_sp();\n");
            } else if r.chance(8) {
                // A hook that isn't handed the context finds it through the thread.
                let (d, a) = (gpr(r, &saved), gpr(r, &saved));
                let _ = match r.below(3) {
                    0 => writeln!(t, "        hook_look((uint32_t)ctx->gpr[{a}]);"),
                    1 => writeln!(
                        t,
                        "        ctx->gpr[{d}] = hook_change((uint32_t)ctx->gpr[{a}]);"
                    ),
                    _ => writeln!(
                        t,
                        "        if (hook_change((uint32_t)ctx->gpr[{a}])) ctx->gpr[{d}] = 1;"
                    ),
                };
            } else {
                let _ = writeln!(t, "        {}", statement(r, &saved));
            }
        }
    };
    let restore = |t: &mut String| {
        for f in &fprs {
            let _ = writeln!(
                t,
                "        {{ uint64_t tmp = vm_read64(ctx->gpr[1] + 0x{:X}); memcpy(&ctx->fpr[{f}], &tmp, 8); }}",
                8 * f + 0x40
            );
        }
        if honest {
            for s in &saved {
                let _ = writeln!(t, "        ctx->gpr[{s}] = _cs_{s};");
            }
        }
        let _ = writeln!(
            t,
            "        ctx->gpr[1] = ctx->gpr[1] + (int64_t)(0x{frame:X});"
        );
    };
    for block in 0..=r.below(5) {
        let here = addr(n) + 16 * block;
        let len = 2 + r.below(8);
        match r.below(4) {
            0 => {
                // A forward skip.
                let _ = writeln!(
                    t,
                    "        if ((!((ctx->cr >> {}) & 1))) goto loc_{here:08X};",
                    r.below(32)
                );
                body(&mut t, r, len);
                let _ = writeln!(t, "loc_{here:08X}:");
            }
            1 => {
                // A counted loop: nothing in it calls, so CTR is its own.
                let _ = writeln!(t, "        ctx->ctr = {};\nloc_{here:08X}:", 1 + r.below(4));
                for _ in 0..len {
                    let _ = writeln!(t, "        {}", statement(r, &saved));
                }
                let _ = writeln!(t, "        if ((--ctx->ctr != 0)) goto loc_{here:08X};");
            }
            2 => {
                // An early return.
                let _ = writeln!(
                    t,
                    "        if (((ctx->cr >> {}) & 1)) goto loc_{here:08X};",
                    r.below(32)
                );
                restore(&mut t);
                t.push_str("        return;\n");
                let _ = writeln!(t, "loc_{here:08X}:");
                body(&mut t, r, len);
            }
            _ => body(&mut t, r, len),
        }
    }
    restore(&mut t);
    if r.chance(20) && n + 1 < count {
        let k = n + 1 + r.below(count - n - 1);
        let _ = writeln!(
            t,
            "        {{ g_trampoline_fn = (void(*)(void*))func_{:08X}; return; }}",
            addr(k)
        );
    } else {
        t.push_str("        return;\n");
    }
    t.push_str("}\n\n");
    t
}

/// The two functions indirect calls reach: ABI-abiding, saving r31 and using the arguments.
fn targets(count: u64) -> String {
    (count..count + 2)
        .map(|k| {
            format!(
                "void func_{:08X}(ppu_context* PPU_NOALIAS ctx) {{\n    PPU_MM_SNAP\n        uint64_t _cs_31 = ctx->gpr[31];\n        vm_write64(ctx->gpr[1] + -0x80, ctx->gpr[1]); ctx->gpr[1] += -0x80;\n        vm_write64(ctx->gpr[1] + 0x78, ctx->gpr[31]);\n        ctx->gpr[31] = ctx->gpr[3] + ctx->gpr[4];\n        ctx->gpr[3] = ctx->gpr[31] ^ 0x{k:X};\n        ctx->fpr[1] = ctx->fpr[1] + ctx->fpr[2];\n        ctx->gpr[31] = _cs_31;\n        ctx->gpr[1] = ctx->gpr[1] + (int64_t)(0x80);\n        return;\n}}\n\n",
                0x0001_0000 + 0x1000 * k
            )
        })
        .collect()
}

const HEADER: &str = r#"
#include <stdint.h>
#include <stdio.h>
#include <string.h>
/* Not restrict, as in a build: the hooks here change registers through `active`, and the
 * compiler could keep a register across one in the lifter's own code. */
#define PPU_NOALIAS
#define PPU_MM_SNAP
#define PPU_SO(ctx) (((ctx)->xer >> 31) & 1u)
struct ppu_context;
static ppu_context* active;   /* the runtime's g_active_ctx */
typedef union { uint8_t b[16]; uint32_t w[4]; uint64_t d[2]; } ppu_vr;
struct ppu_context {
  uint64_t gpr[32]; double fpr[32]; alignas(16) ppu_vr vr[32];
  uint32_t cr; uint64_t lr, ctr; uint32_t xer; void (*tramp)(void*);
};
#define g_trampoline_fn (ctx->tramp)
#define DRAIN_TRAMPOLINE(ctx) do { while (g_trampoline_fn) { void (*_tf)(void*) = g_trampoline_fn; g_trampoline_fn = 0; ((void (*)(void* PPU_NOALIAS))_tf)((void*)(ctx)); } } while (0)
static uint8_t mem[1 << 18];
static inline uint32_t vm_read32(uint64_t a) { uint32_t v; memcpy(&v, mem + (uint32_t)a, 4); return v; }
static inline uint64_t vm_read64(uint64_t a) { uint64_t v; memcpy(&v, mem + (uint32_t)a, 8); return v; }
static inline uint64_t ppu_fpr_bits(double v) { uint64_t u; memcpy(&u, &v, 8); return u; }
static inline void vm_write32(uint64_t a, uint32_t v) { memcpy(mem + (uint32_t)a, &v, 4); }
static inline void vm_write64(uint64_t a, uint64_t v) { memcpy(mem + (uint32_t)a, &v, 8); }
static void mix(uint64_t v) { uint64_t h; memcpy(&h, mem + 0x1F00, 8); h = (h ^ v) * 0x100000001B3ull; h ^= h >> 29; memcpy(mem + 0x1F00, &h, 8); }
__attribute__((noinline)) static void vm_probe_sp() { mix(active->gpr[1]); }
__attribute__((noinline)) static void vm_probe_all() {
  for (int i = 0; i < 32; i++) { mix(active->gpr[i]); uint64_t v; memcpy(&v, &active->fpr[i], 8); mix(v); mix(active->vr[i].d[0]); mix(active->vr[i].d[1]); }
  mix(active->cr & 0x00FFF000u); mix(active->lr); mix(active->ctr); mix(active->xer); }
__attribute__((noinline)) static void hook_look(uint32_t) { vm_probe_all(); }
__attribute__((noinline)) static uint64_t hook_change(uint32_t v) { vm_probe_all(); active->gpr[5] += v; active->fpr[3] = (double)v; active->gpr[30] ^= 1; active->lr = v; return v & 3; }
static inline int64_t ppc_sraw(uint32_t* xer, int32_t rs, int n) {
  int64_t r = rs >> n; uint32_t lost = (uint32_t)rs & ((1u << n) - 1);
  *xer = (*xer & ~(1u << 29)) | ((rs < 0 && lost) ? (1u << 29) : 0); return r; }
"#;

const FUNCS: u64 = 7;
/// The function a hook watches from its entry.
const WATCHED: u64 = 3;
const PROGRAMS: u64 = 24;

/// Each program compiled both ways, in namespaces, into one driver; the mismatches it prints.
fn mismatches(name: &str) -> String {
    let tmp = std::path::PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("{name}-lift"));
    let mut src = String::from(HEADER);
    src.push_str("static uint8_t gate[(1 << 18) >> 7]; static int fast, slow;\n#define PPU_FRAME_OK(lo, hi) (!(gate[(uint32_t)(lo) >> 7] | gate[(uint32_t)((lo) + ((hi) - (lo)) / 2) >> 7] | gate[(uint32_t)(hi) >> 7]) ? (fast++, 1) : (slow++, 0))\n#define PPU_FRAME_AT(fp) (mem + (uint32_t)(fp))\n#define PPU_FRAME_ST(fb, off, v) do { uint64_t _s = (v); memcpy((fb) + (off), &_s, 8); } while (0)\n#define vm_read32_at(b, d) vm_read32((b) + (d))\n#define vm_read64_at(b, d) vm_read64((b) + (d))\n#ifndef PPU_SO_OF\n#define PPU_SO_OF(x) (((x) >> 31) & 1u)\n#endif\n");
    let mut seen = 0;
    for p in 0..PROGRAMS {
        let mut r = Rng(0x9E37_79B9_7F4A_7C15 ^ (p + 1).wrapping_mul(0xD134_2543_DE82_EF95));
        let mut lift: String = (0..FUNCS).map(|n| function(&mut r, n, FUNCS)).collect();
        lift.push_str(&targets(FUNCS));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        std::fs::write(tmp.join("ppu_recomp.h"), "").unwrap();
        std::fs::write(tmp.join("ppu_recomp_000.cpp"), &lift).unwrap();
        let s = locals::run(
            &tmp,
            Options {
                frames: p % 2 == 0,
                direct: p % 3 == 0,
            },
            &locals::Observed::from([0x0001_0000 + 0x1000 * WATCHED as u32]),
        )
        .unwrap();
        assert_eq!(
            (s.functions, s.unparsed),
            (usize::try_from(FUNCS).unwrap() + 2, 0),
            "{lift}"
        );
        let new = std::fs::read_to_string(tmp.join("ppu_recomp_000.cpp")).unwrap();
        seen += s.stores;
        for (tag, text) in [("a", &lift), ("b", &new)] {
            let _ = writeln!(src, "namespace {tag}{p} {{");
            for k in 0..FUNCS + 2 {
                let _ = writeln!(
                    src,
                    "void func_{:08X}(ppu_context* PPU_NOALIAS ctx);",
                    0x10000 + 0x1000 * k
                );
            }
            // Indirect calls stay inside the namespace.
            let _ = writeln!(
                src,
                "static void ps3_indirect_call(ppu_context* PPU_NOALIAS ctx) {{ if (ctx->ctr == 0x{:X}) func_{:08X}(ctx); else func_{:08X}(ctx); }}",
                0x10000 + 0x1000 * FUNCS,
                0x10000 + 0x1000 * FUNCS,
                0x10000 + 0x1000 * (FUNCS + 1),
            );
            src.push_str(text);
            src.push_str("}\n");
        }
    }
    assert!(seen > 100, "{seen}");
    // Both FPR cases came up: a snapshot, and a reused slot that keeps its reload.
    assert!(src.contains("_ = _cf_"), "no FPR snapshots");
    assert!(src.contains("vm_read64(g1_") || src.contains("vm_read64_at(g1_"));
    let _ = write!(
        src,
        r#"
typedef void (*fn)(ppu_context* PPU_NOALIAS);
static uint64_t seed = 88172645463325252ull;
static uint64_t rnd() {{ seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; return seed; }}
static uint8_t start[sizeof mem], after[sizeof mem];
static int check(int p, fn a, fn b) {{
  int bad = 0;
  for (int t = 0; t < 200; t++) {{
    ppu_context x; memset(&x, 0, sizeof x);
    for (int i = 0; i < 32; i++) {{ x.gpr[i] = (rnd() & 1) ? rnd() : (rnd() & 7); x.fpr[i] = (double)(int32_t)rnd(); x.vr[i].d[0] = rnd(); x.vr[i].d[1] = rnd(); }}
    x.gpr[1] = 0x3F000; x.cr = (uint32_t)rnd(); x.xer = (uint32_t)rnd() & 0xE0000000u; x.lr = rnd(); x.ctr = rnd();
    for (size_t i = 0; i < 0x2000; i += 8) {{ uint64_t v = rnd(); memcpy(start + i, &v, 8); }}
    active = &x;
    ppu_context y = x;
    for (size_t i = 0; i < sizeof gate; i++) gate[i] = (rnd() & 7) == 0;
    memcpy(mem, start, sizeof mem); a(&x); while (x.tramp) {{ void (*f)(void*) = x.tramp; x.tramp = 0; f(&x); }} memcpy(after, mem, sizeof mem);
    active = &y; memcpy(mem, start, sizeof mem); b(&y); while (y.tramp) {{ void (*f)(void*) = y.tramp; y.tramp = 0; f(&y); }}
    const char* why = 0; int at = 0;
    for (int i = 0; i < 32; i++) {{
      if (x.gpr[i] != y.gpr[i]) {{ why = "gpr"; at = i; }}
      if (memcmp(&x.fpr[i], &y.fpr[i], 8)) {{ why = "fpr"; at = i; }}
      if (memcmp(&x.vr[i], &y.vr[i], 16)) {{ why = "vr"; at = i; }}
    }}
    if ((x.cr ^ y.cr) & 0x00FFF000u) why = "cr";
    if (x.lr != y.lr || x.ctr != y.ctr || x.xer != y.xer) why = "lr, ctr or xer";
    if (memcmp(after, mem, sizeof mem)) why = "memory";
    if (why && bad++ < 2) printf("program %d run %d: %s %d\n", p, t, why, at);
  }}
  return bad;
}}
int main() {{ int bad = 0;
"#
    );
    for p in 0..PROGRAMS {
        let _ = writeln!(
            src,
            "  bad += check({p}, a{p}::func_00010000, b{p}::func_00010000);"
        );
    }
    src.push_str("  if (!fast || !slow) { printf(\"frame paths: %d fast, %d slow\\n\", fast, slow); bad++; }\n  return bad != 0; }\n");
    let _ = std::fs::remove_dir_all(&tmp);
    let run = common::compile_run(
        name,
        true,
        &src,
        &[
            "-std=c++17",
            "-O1",
            "-w",
            "-fno-strict-aliasing",
            "-ffp-contract=off",
        ],
    );
    if run.code == Some(0) {
        String::new()
    } else {
        format!("{:?}\n{}{}", run.code, run.stdout, run.stderr)
    }
}

#[test]
fn exact_locals_match_the_lifters_code() {
    assert!(ps3recomp().exists());
    assert_eq!(mismatches("ppu_locals_exact"), "");
}

/// A function whose code runs off its end, as one does with a hook after its last return, writes
/// its registers back inside its braces.
#[test]
fn running_off_the_end_stores_the_registers() {
    let tmp = std::path::PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("ppu_locals_end");
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();
    let head = "void func_00010000(ppu_context* PPU_NOALIAS ctx) {\n    PPU_MM_SNAP\n";
    let next =
        "void func_00011000(ppu_context* PPU_NOALIAS ctx) {\n    PPU_MM_SNAP\n    return;\n}\n";
    for before in ["", "    if (ctx->gpr[4]) return;\n", "    return;\n"] {
        // A load, for the locals to be worth it.
        let set = "    ctx->gpr[29] = vm_read32(ctx->gpr[3] + 0x10);\n";
        std::fs::write(tmp.join("ppu_recomp.h"), "").unwrap();
        let file = tmp.join("ppu_recomp_000.cpp");
        std::fs::write(&file, format!("{head}{before}{set}}}\n{next}")).unwrap();
        let o = Options {
            frames: true,
            direct: true,
        };
        let s = locals::run(&tmp, o, &locals::Observed::new()).unwrap();
        assert_eq!((s.functions, s.unparsed), (2, 0));
        let new = std::fs::read_to_string(&file).unwrap();
        assert!(
            new.contains(";\n    { ctx->gpr[29] = g29_; }\n}\nvoid func_00011000("),
            "{new}"
        );
    }
}

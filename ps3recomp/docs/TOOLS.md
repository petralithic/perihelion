# Recompiler Tools Reference

The recompilation pipeline is one Rust program, `ps3-tools` (`crates/compiler`), with a
command per tool. From the root of the repository:

```bash
cargo build --release -p perihelion-compiler --bin ps3-tools
target/release/ps3-tools COMMAND ...
```

The examples below assume `ps3-tools` is on `PATH`. Addresses take `0x` hex or decimal. The
header of `crates/compiler/src/bin/ps3-tools.rs` lists every command with its arguments.

---

## Table of Contents

1. [Pipeline Overview](#pipeline-overview)
2. [ppu-loader — image, OPD functions, imports](#ppu-loader)
3. [ppu-disasm — PowerPC Disassembler](#ppu-disasm)
4. [ppu-lifter — PPU → C++ Code Generator](#ppu-lifter)
5. [spu-disasm — SPU Disassembler](#spu-disasm)
6. [SPU programs — extract, lift, register](#spu-programs)
7. [find-functions — Function Boundary Detection](#find-functions)
8. [gen-hle-nids — firmware imports](#gen-hle-nids)
9. [Other commands](#other-commands)

---

## Pipeline Overview

The recompiler pipeline transforms a PS3 executable into native C++ source in four stages:

```
  EBOOT.BIN (SELF)  ------ RPCS3 dump ------->  EBOOT.ELF
       │
       ▼
  ┌──────────────────┐
  │ ppu-loader       │ ← Stage 1: image, OPD function table, TOC, imports
  └──────┬───────────┘
         │  EBOOT.functions.json, EBOOT.imports.json, .image.json, .loader.json
         ▼
  ┌──────────────────┐
  │ ppu-lifter       │ ← Stage 2: lift to C++ (--functions, --hle-stubs)
  └──────┬───────────┘
         │  ppu_recomp_NNN.cpp + ppu_recomp.h
         ▼
  ┌──────────────────┐
  │ gen-hle-nids     │ ← Stage 3: NID → HLE handler table for this runtime
  └──────┬───────────┘
         │  ppu_hle_nids.cpp
         ▼
  ┌──────────────────┐
  │ CMake + compiler │ ← Stage 4: compile against ps3recomp_runtime
  └──────┬───────────┘
         ▼
       🎮 Run!
```

`ppu-disasm` and `find-functions` are analysis tools around that spine, not steps in it:
you reach for them when the loader's output does not explain what a title is doing.

Each stage can be run independently, allowing incremental development and debugging.

---

## ppu-loader

Stage 1. Turns a decrypted PPU ELF (ET_EXEC EBOOT or ET_DYN PRX) into the data
the lifter and the runtime need, all from the binary's own tables rather than
from heuristics.

### What It Does

1. **Segment manifest** — which PT_LOAD segments go where, including zero-filled
   BSS (`memsz > filesz`)
2. **OPD function table** — PS3 function pointers are addresses of 8-byte
   `{code, toc}` descriptors, so the `.opd` section is an authoritative list of
   every address-taken function, and of the module TOC (`r2`)
3. **Entry point** — `e_entry` is itself an OPD address; resolved to (code, TOC)
4. **Firmware imports** — walks `sys_proc_prx_param` (an ET_EXEC EBOOT has no
   dynamic section) for every `.lib.stub`
   trampoline address and its NID

### Usage

```bash
ps3-tools ppu-loader game/EBOOT.ELF -o out/
```

### Output Files

| File | Contents |
|------|----------|
| `<name>.functions.json` | `[{start,end,toc,opd}]` — feeds `ppu-lifter --functions` |
| `<name>.imports.json` | `[{library,nid,stub}]` — feeds `ppu-lifter --hle-stubs` |
| `<name>.image.json` | `[{vaddr,filesz,memsz,flags,file_offset}]` |
| `<name>.loader.json` | entry OPD → (code, TOC), module TOC, OPD extent, counts |

It also prints a summary — entry, TOC, OPD extent, function count, imports per
library — which is the first check on whether the input is what you think.

---


## ppu-disasm

**Purpose:** Disassemble PowerPC 64-bit machine code with PS3-specific extensions

### Instruction Set Coverage

| Category | Instructions | Notes |
|----------|-------------|-------|
| **Integer arithmetic** | `add`, `addi`, `addis`, `sub`, `subf`, `mullw`, `divw`, `neg` | With carry/overflow variants (`addc`, `addo`, etc.) |
| **Logical** | `and`, `or`, `xor`, `nand`, `nor`, `andc`, `orc` | With immediate variants (`andi.`, `ori`, `xori`) |
| **Shift/rotate** | `slw`, `srw`, `sraw`, `rlwinm`, `rlwimi`, `rlwnm` | 64-bit: `sld`, `srd`, `srad`, `rldimi`, etc. |
| **Compare** | `cmp`, `cmpi`, `cmpl`, `cmpli` | Word and doubleword, signed and unsigned |
| **Branch** | `b`, `bl`, `bc`, `bcl`, `blr`, `bctr`, `bctrl` | Conditional: `beq`, `bne`, `blt`, `bgt`, `ble`, `bge` |
| **Load** | `lbz`, `lhz`, `lha`, `lwz`, `lwa`, `ld` | Indexed: `lbzx`, `lhzx`, `lwzx`, `ldx` |
| **Store** | `stb`, `sth`, `stw`, `std` | Indexed: `stbx`, `sthx`, `stwx`, `stdx` |
| **Load/store update** | `lbzu`, `lhzu`, `lwzu`, `ldu`, `stbu`, `sthu`, `stwu`, `stdu` | Pre-increment addressing |
| **Load/store multiple** | `lmw`, `stmw` | Load/store r(n) through r31 |
| **String** | `lswi`, `lswx`, `stswi`, `stswx` | Byte string operations |
| **Floating-point** | `lfs`, `lfd`, `stfs`, `stfd`, `fadd`, `fsub`, `fmul`, `fdiv`, `fmadd`, `fmsub`, `fabs`, `fneg`, `fcmp` | Single and double precision |
| **VMX/AltiVec** | `lvx`, `stvx`, `vaddfp`, `vsubfp`, `vmaddfp`, `vcmpgtfp`, `vperm`, `vsel`, `vsldoi`, `vmrghw`, `vmrglw` | 128-bit SIMD vectors |
| **System** | `sc`, `mflr`, `mtlr`, `mfcr`, `mtcrf`, `mfspr`, `mtspr`, `eieio`, `isync`, `sync` | Privileged and supervisor |
| **Atomic** | `lwarx`, `stwcx.`, `ldarx`, `stdcx.` | Load-linked / store-conditional |
| **CR manipulation** | `crand`, `cror`, `crxor`, `crnand`, `crnor`, `creqv`, `crandc`, `mcrf` | Condition register logic |

### Usage

```bash
# Disassemble an ELF's executable segments (to stdout)
ps3-tools ppu-disasm path/to/EBOOT.ELF > disasm.txt

# 0x400 bytes from one virtual address
ps3-tools ppu-disasm path/to/EBOOT.ELF --va 0x10000 --length 0x400

# As JSON, for machine processing
ps3-tools ppu-disasm path/to/EBOOT.ELF --json > disasm.json

# Raw code bytes loaded at an address
ps3-tools ppu-disasm code.bin --raw --base 0x10000
```

### Output Format

```
0x00010000: 7C0802A6   mflr    r0              ; save link register
0x00010004: F8010010   std     r0, 0x10(r1)    ; store to stack
0x00010008: FBE1FFF8   std     r31, -8(r1)     ; save r31
0x0001000C: F821FF71   stdu    r1, -0x90(r1)   ; allocate stack frame
0x00010010: 7C3F0B78   mr      r31, r1         ; frame pointer
0x00010014: 4BFFFFE5   bl      0x0000FFF8      ; call sub_FFF8
```

### Control Flow Analysis

The disassembler performs basic block analysis:
- Identifies function boundaries from `blr` returns and call graph
- Detects branch targets and labels
- Classifies branches as direct, conditional, or indirect
- Recognizes jump table patterns (`mtctr` + `bctr` with `r12` load)

---

## ppu-lifter

**Purpose:** Translate disassembled PowerPC instructions into C source code

### Translation Strategy

Each PowerPC instruction maps to one or more C statements. The lifter operates directly on the `ppu_context` struct — registers are accessed via `ctx->gpr[N]`, `ctx->lr`, `ctx->cr`, etc.:

```c
void func_00010000(ppu_context* ctx) {
    // mflr r0
    ctx->gpr[0] = ctx->lr;

    // std r0, 0x10(r1)
    vm_write64(ctx->gpr[1] + 0x10, ctx->gpr[0]);

    // stdu r1, -0x90(r1)
    vm_write64(ctx->gpr[1] + -0x90, ctx->gpr[1]);
    ctx->gpr[1] += -0x90;

    // bl func_00010200
    func_00010200(ctx);

    // blr
    return;
}
```

Functions are named `func_XXXXXXXX` where `XXXXXXXX` is the guest address in hex. Internal branches become `goto` labels; external branches become function calls.

### Important Lifter Behaviors

**Split-function trampoline:** When a function ends without `blr`/`b`, or when a branch targets a different split fragment, the lifter emits a trampoline pattern instead of a direct call:
```c
{ g_trampoline_fn = (void(*)(void*))func_NEXT; return; }
```
The preamble declares `g_trampoline_fn` as `extern "C" __declspec(thread)` to match the TLS definition in the game project's `indirect_dispatch.cpp`. The game project must define `g_trampoline_fn` as `__declspec(thread)` and add `DRAIN_TRAMPOLINE(ctx)` after every `bl` (function call) in the generated code. This converts recursive split-function chains into iterative loops, preventing both native and guest stack overflow from backward branches across fragment boundaries.

**Indirect calls (bctrl):** Emitted as `ps3_indirect_call(ctx)` which dispatches through a hash table mapping guest addresses to host function pointers. The game project must provide this function. It also handles OPD (Official Procedure Descriptor) resolution.

**TOC save:** The lifter does NOT emit `std r2, 40(r1)` before import stub calls (the PS3 linker normally inserts this). Game projects must save the TOC in their `nid_dispatch()` function.

**VMX/AltiVec:** Vector instructions operate on `ctx->vr[N]` (128-bit registers). Vector loads/stores access guest memory via `vm_base + addr` with 16-byte alignment. Float operations treat each register as 4×float32.

### Key Translations

| PowerPC | C Output | Notes |
|---------|----------|-------|
| `add r3, r4, r5` | `ctx->gpr[3] = ctx->gpr[4] + ctx->gpr[5];` | — |
| `addi r3, r4, 100` | `ctx->gpr[3] = (int64_t)(int32_t)(ctx->gpr[4] + 100);` | Sign-extended |
| `lwz r3, 0x10(r4)` | `ctx->gpr[3] = vm_read32(ctx->gpr[4] + 0x10);` | Big-endian load |
| `stw r3, 0x10(r4)` | `vm_write32(ctx->gpr[4] + 0x10, (uint32_t)ctx->gpr[3]);` | Big-endian store |
| `bl 0x10200` | `func_00010200(ctx);` | Direct function call |
| `bctrl` | `ps3_indirect_call(ctx);` | Indirect call via hash table |
| `blr` | `return;` | Function return |
| `cmpwi cr0, r3, 0` | `{ int64_t a = ...; int64_t b = ...; cr_val = ...; }` | Inline CR update |
| `beq target` | `if (((ctx->cr >> shift) & 2)) goto loc_XXXX;` | CR EQ bit check |
| `sc` | `lv2_syscall(ctx);` | System call dispatch |
| `lwarx r3, 0, r4` | `ctx->gpr[3] = vm_read32(ea); ctx->reserve_addr = ea;` | Atomic reservation |
| `stwcx. r3, 0, r4` | `if (reserve_addr == ea) { store; CR0=EQ; } else { CR0=0; }` | Conditional store |
| `lvx v3, r4, r5` | `memcpy(&ctx->vr[3], vm_base + (ea & ~0xF), 16);` | VMX vector load |
| `vmaddfp v3, v4, v5, v6` | `d[i] = a[i] * c[i] + b[i]; (4× float)` | VMX multiply-add |
| `vperm v3, v4, v5, v6` | Byte permutation across two source vectors | VMX shuffle |

### Instruction Coverage

The lifter handles **100+ instruction mnemonics** across these categories:

| Category | Instructions | Count |
|----------|------------|-------|
| Integer arithmetic | add, addi, addis, subf, neg, mulld, divd, adde, addze, ... | ~25 |
| Integer logical | and, or, xor, nand, nor, andc, orc, extsb, extsh, ... | ~15 |
| Loads/stores | lwz, lbz, lhz, ld, stw, stb, sth, std, lwa, lwbrx, ... | ~30 |
| Branches | b, bl, blr, bctrl, bctr, beq, bne, blt, bgt, ... | ~20 |
| Rotate/shift | rlwinm, rlwimi, rldicl, rldicr, rldic, rldimi, rldcl, rlwnm, ... | ~10 |
| Compare | cmpw, cmpd, cmplw, cmpld, cmpwi, cmplwi, ... | ~8 |
| CR logical | cror, crand, crnand, crxor, crnor, creqv, mcrf | 7 |
| FP arithmetic | fadd, fsub, fmul, fdiv, fmadd, fmsub, fneg, fabs, ... | ~20 |
| FP convert | fcfid, fctid, fctiw, frsp, fsel, fsqrt, fres, ... | ~10 |
| VMX load/store | lvx, stvx, lvebx, stvebx, lvsl, lvsr, ... | ~12 |
| VMX float | vmaddfp, vnmsubfp, vaddfp, vsubfp, vmaxfp, vrefp, vrsqrtefp | 7 |
| VMX integer | vaddubm-uwm, vsububm-uwm, vmax/vmin (all types), ... | ~30 |
| VMX logical | vand, vandc, vor, vxor, vnor, vsel, vperm, vsldoi | 8 |
| VMX compare | vcmpeqfp, vcmpgefp, vcmpgtfp, vcmpbfp, vcmpequb-w, ... | ~12 |
| VMX convert | vcfsx, vcfux, vctsxs, vctuxs | 4 |
| VMX misc | vspltw, vspltisb/h/w, vmrghb-w, vmrglb-w, vmsumshm | ~10 |
| Atomics | lwarx, stwcx., ldarx, stdcx. | 4 |
| System | sc, tw, mflr, mtlr, mfcr, mtcrf, mfctr, mtctr, mftb | ~10 |
| Cache/sync | dcbt, dcbf, sync, eieio, isync (all no-ops) | ~10 |

### Memory Access Macros

```c
vm_read8(addr)      // Load unsigned byte
vm_read16(addr)     // Load unsigned halfword (big-endian)
vm_read32(addr)     // Load unsigned word (big-endian)
vm_read64(addr)     // Load unsigned doubleword (big-endian)
vm_write8(addr, v)  // Store byte
vm_write16(addr, v) // Store halfword (big-endian)
vm_write32(addr, v) // Store word (big-endian)
vm_write64(addr, v) // Store doubleword (big-endian)
```

### VMX/AltiVec Translation

Vector instructions map to operations on `u128` union members:

```c
// vaddfp vr3, vr4, vr5  (vector add float, 4 lanes)
for (int i = 0; i < 4; i++)
    vr3._f32[i] = vr4._f32[i] + vr5._f32[i];

// vperm vr3, vr4, vr5, vr6  (vector permute)
// Uses the low 5 bits of each byte in vr6 to select bytes from vr4:vr5
```

### Branch and Control Flow

The lifter handles several control flow patterns:

1. **Direct branches** → `goto label;` within the function
2. **Direct calls** (`bl`) → `recomp_func_ADDR(ctx);`
3. **Conditional branches** → `if (cr_field & condition) goto label;`
4. **Indirect calls** (`bctrl`) → `recomp_dispatch(ctx, ctr);` (runtime dispatch)
5. **Switch tables** → `switch (index) { case 0: goto label0; ... }`
6. **Return** (`blr`) → `return;` with register writeback

### Usage

```bash
# Lift an ELF, with the loader's function table and import list
ps3-tools ppu-lifter game/EBOOT.ELF \
    --functions out/EBOOT.functions.json \
    --hle-stubs out/EBOOT.imports.json \
    --output src/recomp/

# One translation unit instead of chunks (small titles and tests only)
ps3-tools ppu-lifter game/EBOOT.ELF --functions out/EBOOT.functions.json \
    --single-file --output src/recomp/
```

### Output Files

| File | Contents |
|------|----------|
| `ppu_recomp_NNN.cpp` | Recompiled functions, batched across translation units |
| `ppu_recomp.h` | Declarations, VM access helpers, and `ppu_recomp_register()` |

### Run-time instruction patches (`--insn-patches`)

A patch that changes an instruction word in `.text` (an unlocked frame
limiter, a skipped check) does nothing to a lifted title: the guest's code
words are never executed. `--insn-patches FILE` lifts both forms of each
patched instruction and picks one at run time, so one build serves both:

```json
{"patches": [
  {"addr": "0x00123454", "orig": "0x419D0010", "new": "0x60000000",
   "guard": "g_port_skip_wait", "note": "bgt cr7 -> nop: do not wait for the next vblank"}
]}
```

```c
/* emitted in place of the instruction at 0x00123454 */
if (g_port_skip_wait) { /* nop */; } else { if (...) goto loc_00123464; }  /* insn patch 0x00123454: 419D0010 -> 60000000 */
```

- `guard` is an `int` the port defines (and sets before the guest runs, e.g.
  from its settings); each function that uses one declares it `extern "C"`.
- The input must hold `orig` at `addr`, or the lift stops: a patch set made
  for one build of a title never lands on another.
- An address that no lifted function covers also stops the lift.
- `new` may not be a branch, `sc` or CR operation (it would need labels and
  call targets the function was not lifted with); a nop, an immediate or a
  compare is the usual shape.
- `note` is free text and ignored.

---

## spu-disasm

**Purpose:** Disassemble SPU (Synergistic Processing Unit) machine code

### SPU ISA

The SPU has its own instruction set, completely different from PowerPC:

| Category | Example Instructions |
|----------|---------------------|
| **Integer arithmetic** | `a` (add word), `ah` (add halfword), `ai` (add immediate), `sf` (subtract), `mpya`, `mpyh` |
| **Logical** | `and`, `or`, `xor`, `nand`, `nor`, `andc`, `orc` |
| **Shift/rotate** | `shl`, `shlh`, `shlhi`, `rot`, `roth`, `rothi`, `rotqbi`, `shlqbi` |
| **Compare** | `ceq`, `ceqh`, `ceqb`, `cgt`, `cgth`, `cgtb`, `clgt`, `clgth` |
| **Branch** | `br`, `bra`, `brsl`, `brasl`, `bi`, `bisl`, `brnz`, `brz`, `brhz`, `brhnz` |
| **Load/store** | `lqd`, `lqx`, `lqa`, `lqr`, `stqd`, `stqx`, `stqa`, `stqr` (all 128-bit quadword) |
| **Select/shuffle** | `selb`, `shufb`, `cbd`, `chd`, `cwd`, `cdd` |
| **Floating-point** | `fa`, `fs`, `fm`, `fma`, `fms`, `fnms`, `fcgt`, `fceq` |
| **Channel** | `rdch`, `wrch`, `rchcnt` |
| **Hint** | `hbr`, `hbrr`, `hbra` (branch hint for instruction prefetch) |
| **Control** | `stop`, `stopd`, `nop`, `lnop`, `iret` |

### Key Differences from PPU

- **All registers are 128-bit** — there are no scalar registers
- **All loads/stores are 128-bit aligned** — no byte/halfword/word memory access (use shuffle to extract)
- **No condition register** — comparisons produce vector masks, branches read the preferred slot
- **Even/odd pipeline** — instructions are dual-issued in pairs
- **No cache** — local store is directly addressed, no cache misses

### Usage

```bash
# Raw SPU code, or part of a file, to stdout (--json for machine processing)
ps3-tools spu-disasm spu_code.bin --base 0x0 --offset 0x80 --length 0x400
```

---

## SPU programs

```bash
# Find the SPU ELFs embedded in a PPU binary
ps3-tools extract-spu-images game/EBOOT.ELF --output spu/images

# Lift one image, with function discovery
ps3-tools spu-lifter --auto-functions spu/images/IMAGE.elf --output spu/IMAGE

# Or lift them all and write the registration table
ps3-tools build-spu-workloads --images spu/images --lifted spu --out spu/spu_workloads.c --constructor

# Wrap raw SPU code (a job module) as an ELF the lifter takes
ps3-tools wrap-spu-elf job.bin --base 0x4000 --entry 0x4000 --out job.elf
```

`find-spu-functions` prints the function boundaries the lifter would use. See
[SPU_LIFTER.md](SPU_LIFTER.md).

---

## find-functions

**Purpose:** Detect function boundaries in PowerPC code

### Detection Methods

1. **Symbol table** — if the ELF has symbols, each `STT_FUNC` entry defines a function
2. **`blr` return instructions** — mark function endings
3. **`bl` call targets** — the target of a branch-and-link is a function entry
4. **Prologue patterns** — detect common function prologues:
   ```
   mflr    r0          ; Save link register
   stw     r0, N(r1)   ; Store to stack
   stwu    r1, -M(r1)  ; Allocate stack frame
   ```
5. **Call graph analysis** — walk all `bl` targets transitively to find complete function set
6. **Alignment gaps** — functions are often aligned to 4 or 16 bytes; padding with `nop` between them

### Usage

```bash
ps3-tools find-functions path/to/EBOOT.ELF --output functions.json
```

### Output Format

```json
[
    {
        "address": "0x00010000",
        "end": "0x00010120",
        "size": 288,
        "name": "main",
        "source": "symbol_table",
        "calls": ["0x00010200", "0x00010400"],
        "called_by": []
    },
    ...
]
```

---

## gen-hle-nids

Firmware imports have two halves. Omit either and the port builds, starts, and
dies on its first firmware call with `[ppu] unresolved indirect call ->
0x39800000` — which is not an address but the instruction `li r12,0`, the first
word of an import trampoline.

The first half is the lift: `ppu-lifter --hle-stubs` with the loader's
`<name>.imports.json` makes each import stub its own function whose body is
`ps3_hle_call(<nid>, ctx)`, instead of the trampoline's literal instructions.

**`ps3-tools gen-hle-nids`** generates the other side: the table that maps those NIDs
to this runtime's HLE implementations.

```bash
ps3-tools gen-hle-nids --all --out src/gen/ppu_hle_nids.cpp   # every module
ps3-tools gen-hle-nids sysPrxForUser --out src/gen/ppu_hle_nids.cpp
```

It defines `ppu_hle_register_all()`, which `ppu_hle_init()` calls at startup.
`runtime/ppu/ppu_hle.cpp` carries a **weak** empty version, so a port that never
compiles this file still links — regenerate it after every toolkit update, since
the table names handlers from the revision it was generated against.

---

## Other commands

| Command | Purpose |
|---------|---------|
| `lift-prx PRX --base ADDR --output DIR` | Relocates a decrypted firmware module for lifting ([FIRMWARE_LLE.md](FIRMWARE_LLE.md)) |
| `ghidra-names DIR -o names.json` | Function names from a Ghidra export (`tools/ghidra/ExportAnalysisJson.java`), for `ppu-lifter --names` |

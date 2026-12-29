//! Whole SPU programs through the lifter: each is assembled here, wrapped in an SPU ELF, lifted
//! by the Rust SPU lifter with its own function discovery, compiled with a C harness
//! (`harness/spu_programs/`) and run.
//!
//! The harness plays the PPU side: it defines the channel functions the lifted code calls, so it
//! serves the mailboxes itself and hands MFC commands to the Rust DMA engine. The rest of the SPU
//! layer (trampoline drain, halts, workload dispatch) is the runtime's.
#![cfg(unix)]

use perihelion_compiler::tools::{
    spu_image::{Symbol, wrap},
    spu_lifter::cli,
    spu_workloads::fnv1a64,
};
use perihelion_ctests::{Build, Run, Scratch, harness};
use std::collections::HashMap;
use std::fmt::Write as _;

const TMP: &str = env!("CARGO_TARGET_TMPDIR");

// Channels.
const MFC_LSA: u32 = 16;
const MFC_EAH: u32 = 17;
const MFC_EAL: u32 = 18;
const MFC_SIZE: u32 = 19;
const MFC_TAG_ID: u32 = 20;
const MFC_CMD: u32 = 21;
const WR_OUT_MBOX: u32 = 28;
const RD_IN_MBOX: u32 = 29;
const WR_OUT_INTR_MBOX: u32 = 30;

// MFC commands.
const PUT: i32 = 0x20;
const GET: i32 = 0x40;

/// A conditional or plain relative branch, by its 9-bit opcode.
#[derive(Clone, Copy)]
enum Br {
    Brz = 0x40,
    Brnz = 0x42,
    Brhz = 0x44,
    Brhnz = 0x46,
    Always = 0x64,
    Brsl = 0x66,
}

/// Where a label's address goes once it is known.
enum Fixup {
    /// The I16 word offset of a branch.
    Relative,
    /// The I18 address of `ila`.
    Address,
}

/// An SPU assembler for the instructions these programs use, with labels.
#[derive(Default)]
struct Asm {
    code: Vec<u32>,
    labels: HashMap<&'static str, u32>,
    fixups: Vec<(usize, &'static str, Fixup)>,
}

/// Where the programs' buffers in main memory start (`harness/spu_programs/main_memory.h`): the MFC
/// engine rejects a PUT into the low 64 KiB, which lv2 reserves.
const MAIN: u32 = 0x1_0000;

/// The low `bits` of a signed immediate.
const fn field(v: i32, bits: u32) -> u32 {
    v.cast_unsigned() & ((1 << bits) - 1)
}

impl Asm {
    fn here(&self) -> u32 {
        u32::try_from(self.code.len() * 4).expect("program size")
    }

    fn label(&mut self, name: &'static str) {
        let at = self.here();
        assert!(self.labels.insert(name, at).is_none(), "label {name} twice");
    }

    fn ri16(&mut self, op9: u32, imm: i32, rt: u32) {
        self.code.push((op9 << 23) | (field(imm, 16) << 7) | rt);
    }

    fn ri10(&mut self, op8: u32, imm: i32, ra: u32, rt: u32) {
        self.code
            .push((op8 << 24) | (field(imm, 10) << 14) | (ra << 7) | rt);
    }

    fn rr(&mut self, op11: u32, rb: u32, ra: u32, rt: u32) {
        self.code.push((op11 << 21) | (rb << 14) | (ra << 7) | rt);
    }

    fn il(&mut self, rt: u32, imm: i32) {
        self.ri16(0x81, imm, rt);
    }

    fn ilh(&mut self, rt: u32, imm: i32) {
        self.ri16(0x83, imm, rt);
    }

    fn ilhu(&mut self, rt: u32, imm: i32) {
        self.ri16(0x82, imm, rt);
    }

    /// `ilhu` + `iohl`: any 32-bit word.
    fn word(&mut self, rt: u32, v: u32) {
        self.ilhu(rt, (v >> 16).cast_signed());
        self.ri16(0xC1, (v & 0xFFFF).cast_signed(), rt);
    }

    fn ai(&mut self, rt: u32, ra: u32, imm: i32) {
        self.ri10(0x1C, imm, ra, rt);
    }

    fn ceqbi(&mut self, rt: u32, ra: u32, imm: i32) {
        self.ri10(0x7E, imm, ra, rt);
    }

    fn xsbh(&mut self, rt: u32, ra: u32) {
        self.rr(0x2B6, 0, ra, rt);
    }

    fn a(&mut self, rt: u32, ra: u32, rb: u32) {
        self.rr(0x0C0, rb, ra, rt);
    }

    /// `lqd rt, bytes(ra)`; `bytes` is a multiple of 16.
    fn lqd(&mut self, rt: u32, ra: u32, bytes: i32) {
        self.ri10(0x34, bytes / 16, ra, rt);
    }

    fn stqd(&mut self, rt: u32, ra: u32, bytes: i32) {
        self.ri10(0x24, bytes / 16, ra, rt);
    }

    /// RRR form: RT sits above RB, RA and RC.
    fn shufb(&mut self, rt: u32, ra: u32, rb: u32, rc: u32) {
        self.code
            .push((0xB << 28) | (rt << 21) | (rb << 14) | (ra << 7) | rc);
    }

    fn rdch(&mut self, rt: u32, channel: u32) {
        self.rr(0x00D, 0, channel, rt);
    }

    fn wrch(&mut self, channel: u32, rt: u32) {
        self.rr(0x10D, 0, channel, rt);
    }

    fn bi(&mut self, ra: u32) {
        self.rr(0x1A8, 0, ra, 0);
    }

    fn stop(&mut self) {
        self.code.push(0);
    }

    fn branch(&mut self, op: Br, rt: u32, to: &'static str) {
        self.fixups.push((self.code.len(), to, Fixup::Relative));
        self.ri16(op as u32, 0, rt);
    }

    fn br(&mut self, to: &'static str) {
        self.branch(Br::Always, 0, to);
    }

    /// `ila rt, addr`.
    fn ila(&mut self, rt: u32, addr: u32) {
        assert!(addr < 1 << 18, "{addr:#x}");
        self.code.push((0x21 << 25) | (addr << 7) | rt);
    }

    /// `ila rt, label`.
    fn ila_label(&mut self, rt: u32, to: &'static str) {
        self.fixups.push((self.code.len(), to, Fixup::Address));
        self.code.push((0x21 << 25) | rt);
    }

    /// The MFC parameters in r3 to r8: local-store address, EA high and low, size, tag, command.
    fn mfc_params(&mut self, lsa: i32, eal: u32, size: i32, cmd: i32) {
        self.il(3, lsa);
        self.il(4, 0);
        self.ila(5, eal);
        self.il(6, size);
        self.il(7, 0);
        self.il(8, cmd);
    }

    /// Writes r3 to r8 to the MFC channels; the last write issues the command.
    fn mfc_issue(&mut self) {
        for (rt, channel) in (3..).zip([MFC_LSA, MFC_EAH, MFC_EAL, MFC_SIZE, MFC_TAG_ID, MFC_CMD]) {
            self.wrch(channel, rt);
        }
    }

    /// The program's bytes, labels resolved.
    fn finish(mut self) -> Vec<u8> {
        for (at, name, kind) in &self.fixups {
            let target = self.labels[name].cast_signed();
            let pc = i32::try_from(at * 4).expect("program size");
            self.code[*at] |= match kind {
                Fixup::Relative => field((target - pc) / 4, 16) << 7,
                Fixup::Address => field(target, 18) << 7,
            };
        }
        self.code.iter().flat_map(|w| w.to_be_bytes()).collect()
    }
}

/// `code` at address 0 as an SPU ELF with one function symbol per `(name, addr, size)`.
fn elf(code: &[u8], symbols: &[(&str, u32, u32)]) -> Vec<u8> {
    let symbols: Vec<Symbol> = symbols
        .iter()
        .map(|&(name, addr, size)| Symbol {
            name: name.into(),
            addr,
            size,
        })
        .collect();
    wrap(code, 0, 0, &symbols)
}

/// `code` as an SPU ELF with the one symbol `main` over all of it.
fn elf_main(code: &[u8]) -> Vec<u8> {
    let size = u32::try_from(code.len()).expect("program size");
    elf(code, &[("main", 0, size)])
}

/// The channel functions a harness defines in place of `spu_channels.c`'s. That file is built
/// with its own renamed, so both link: the lifted code and the harness see the harness's.
const HARNESS_OWNED: [&str; 8] = [
    "spu_rdch",
    "spu_rchcnt",
    "spu_wrch",
    "spu_stop",
    "spu_halt",
    "spu_indirect_branch",
    "spu_register_function",
    "g_spu_chhist_wr",
];

/// Lifts `elf`, builds it with `harness/spu_programs/<name>.c` and runs it. `header` is a
/// generated file the harness includes.
fn run(name: &str, elf: &[u8], header: Option<(&str, String)>) {
    let s = Scratch::new(TMP, &format!("spu_program_{name}"));
    let args = cli::Args {
        auto_functions: Some(s.write("program.elf", elf)),
        output: s.path().into(),
        ..cli::Args::default()
    };
    let lifted = cli::run(&args).expect("lift");
    assert_eq!(lifted.unsupported, 0, "{}", lifted.stderr);
    if let Some((file, text)) = header {
        s.write(file, text);
    }

    let includes = ["runtime/spu", "runtime/platform"];
    let renames: Vec<String> = HARNESS_OWNED
        .iter()
        .map(|f| format!("-D{f}=runtime_{f}"))
        .collect();
    let channels = Build::c()
        .opt("-O2")
        .inc(&includes)
        .arg(&renames.iter().map(String::as_str).collect::<Vec<_>>())
        .src(&["runtime/spu/spu_channels.c"])
        .object(&s.join("channels.o"));
    let exe = Build::c()
        .opt("-O2")
        .inc(&includes)
        .inc_path(s.path())
        .path(s.join("spu_recomp.c"))
        .path(harness(&format!("spu_programs/{name}.c")))
        .path(harness("spu_programs/ppu_side.c"))
        .path(channels)
        .src(&[
            "runtime/spu/spu_drain.c",
            "runtime/spu/spu_coherency.c",
            "runtime/spu/spu_workload.c",
            "runtime/spu/spurs_policy.c",
            "runtime/spu/spu_tsp_weak.c",
            "runtime/spu/spurs_policy_blob_weak.c",
            "runtime/spu/spu_interp.c",
        ])
        .fixture()
        .rust()
        .build(&s.join("test"));
    Run::new(&exe).cwd(s.path()).timeout(30).ok();
}

/// A loop: sums four values from the inbound mailbox and sends the total.
#[test]
fn sum() {
    let mut p = Asm::default();
    p.il(3, 0);
    p.il(4, 4);
    p.label("loop");
    p.rdch(6, RD_IN_MBOX);
    p.a(3, 3, 6);
    p.ai(4, 4, -1);
    p.branch(Br::Brnz, 4, "loop");
    p.wrch(WR_OUT_MBOX, 3);
    p.stop();
    run("sum", &elf_main(&p.finish()), None);
}

/// `shufb` with the selector bytes that make constants: 0xC0 gives 0xFF, 0xE0 gives 0x80.
#[test]
fn shufb() {
    let mut p = Asm::default();
    p.il(3, 0x7FFF);
    p.il(4, 0x7FFE);
    p.ilh(5, 0xC0E0);
    p.shufb(6, 3, 4, 5);
    p.wrch(WR_OUT_MBOX, 6);
    p.stop();
    run("shufb", &elf_main(&p.finish()), None);
}

/// A call and its return through the link register.
#[test]
fn brsl_return() {
    let mut p = Asm::default();
    p.il(3, 42);
    p.branch(Br::Brsl, 0, "add100");
    p.wrch(WR_OUT_MBOX, 3);
    p.stop();
    p.label("add100");
    p.il(4, 100);
    p.a(3, 3, 4);
    p.bi(0);
    let image = elf(&p.finish(), &[("main", 0x00, 0x10), ("add100", 0x10, 0x0C)]);
    run("brsl_return", &image, None);
}

/// A DMA GET from main memory, read back with `lqd`.
#[test]
fn dma() {
    let mut p = Asm::default();
    p.mfc_params(0x100, MAIN, 16, GET);
    p.mfc_issue();
    p.il(9, 0);
    p.lqd(10, 9, 0x100);
    p.wrch(WR_OUT_MBOX, 10);
    p.stop();
    run("dma", &elf_main(&p.finish()), None);
}

/// A result stored to the local store, DMA PUT to main memory, and announced on `channel`.
fn put_and_signal(channel: u32) -> Vec<u8> {
    let mut p = Asm::default();
    p.il(11, 0x1234);
    p.il(9, 0);
    p.stqd(11, 9, 0x100);
    p.mfc_params(0x100, MAIN, 16, PUT);
    p.mfc_issue();
    p.wrch(channel, 11);
    p.stop();
    elf_main(&p.finish())
}

/// A job's output reaches main memory and the outbound mailbox signals completion.
#[test]
fn bringup() {
    run("bringup", &put_and_signal(WR_OUT_MBOX), None);
}

/// The same job completing through the interrupt mailbox, as an SPU group event.
#[test]
fn event() {
    run("event", &put_and_signal(WR_OUT_INTR_MBOX), None);
}

/// A task body run once per work item: GET the item, PUT the result, raise the event.
#[test]
fn taskset() {
    let mut p = Asm::default();
    p.mfc_params(0x200, MAIN + 0x180, 16, GET);
    p.mfc_issue();
    p.ila(5, MAIN + 0x1C0);
    p.il(8, PUT);
    p.mfc_issue();
    p.il(11, 0x7A5C);
    p.wrch(WR_OUT_INTR_MBOX, 11);
    p.stop();
    run("taskset", &elf_main(&p.finish()), None);
}

/// `spu_run_lifted_job`: the job finds its argument's address in r3, copies the 16 bytes there
/// to 0x40 past it and raises the event.
#[test]
fn adapter() {
    let mut p = Asm::default();
    p.ai(10, 3, 0);
    p.il(3, 0x200);
    p.il(4, 0);
    p.ai(5, 10, 0);
    p.il(6, 16);
    p.il(7, 0);
    p.il(8, GET);
    p.mfc_issue();
    p.ai(5, 10, 0x40);
    p.il(8, PUT);
    p.mfc_issue();
    p.il(11, 0x0ADA);
    p.wrch(WR_OUT_INTR_MBOX, 11);
    p.stop();
    run("adapter", &elf_main(&p.finish()), None);
}

/// `spu_workload.c`: an image is found by its fingerprint, loaded into the local store and run
/// with its argument in r3. The job PUTs r3 and a marker word that is only in the image.
#[test]
fn workload() {
    const MARKER: u32 = 0xCAFE_F00D;
    let mut p = Asm::default();
    p.il(0, 0);
    p.lqd(11, 0, 0x80);
    p.stqd(3, 0, 0x100);
    p.stqd(11, 0, 0x110);
    p.mfc_params(0x100, MAIN, 32, PUT);
    p.mfc_issue();
    p.stop();
    let mut code = p.finish();
    assert!(code.len() <= 0x80, "the marker goes at 0x80");
    code.resize(0x80, 0);
    code.extend_from_slice(&MARKER.to_be_bytes());
    code.resize(0x90, 0);
    let image = elf_main(&code);

    let mut h = format!(
        "#define kWorkloadElfSize {}u\n#define kWorkloadFP 0x{:016X}ULL\n\
         #define kWorkloadMarker 0x{MARKER:08X}u\n\
         static const unsigned char kWorkloadElf[kWorkloadElfSize] = {{\n",
        image.len(),
        fnv1a64(&image)
    );
    for b in &image {
        let _ = write!(h, "{b},");
    }
    h.push_str("\n};\n");
    run("workload", &image, Some(("workload_image.h", h)));
}

/// Sends the marker word `v` through r4.
fn mark(p: &mut Asm, v: u32) {
    p.word(4, v);
    p.wrch(WR_OUT_MBOX, 4);
}

/// Known-answer checks for lifter bugs met in real games. Each sends a marker word, a different
/// one when it goes wrong; the harness compares the sequence.
///
/// - k1 to k3: `brhz` and `brhnz` test the preferred halfword (the low half of word 0), not the
///   high half and not the whole word.
/// - k4: `ceqbi` + `xsbh` + `brhz` on a 0/1 flag, a video decoder's gate.
/// - k5: a continuation address loaded with `ila` and reached only by the callee's `bi`: function
///   discovery has to find it.
/// - k6: 100,000 turns of a loop whose back edge is a computed branch, which must not grow the
///   host stack.
#[test]
fn torture() {
    let mut p = Asm::default();

    p.il(3, 1);
    p.branch(Br::Brhz, 3, "k1_bad");
    mark(&mut p, 0x0AA1_0001);
    p.br("k2");
    p.label("k1_bad");
    mark(&mut p, 0x0DEA_D001);

    p.label("k2");
    p.ilhu(3, 1);
    p.branch(Br::Brhz, 3, "k2_good");
    mark(&mut p, 0x0DEA_D002);
    p.br("k3");
    p.label("k2_good");
    mark(&mut p, 0x0AA1_0002);

    p.label("k3");
    p.il(3, 1);
    p.branch(Br::Brhnz, 3, "k3_good");
    mark(&mut p, 0x0DEA_D003);
    p.br("k3b");
    p.label("k3_good");
    mark(&mut p, 0x0AA1_0003);
    p.label("k3b");
    p.ilhu(3, 1);
    p.branch(Br::Brhnz, 3, "k3_bad");
    mark(&mut p, 0x0AA1_0004);
    p.br("k4");
    p.label("k3_bad");
    mark(&mut p, 0x0DEA_D004);

    p.label("k4");
    p.il(87, 1);
    p.ceqbi(85, 87, 0);
    p.xsbh(83, 85);
    p.branch(Br::Brhz, 83, "k4_decode");
    mark(&mut p, 0x0DEA_D005);
    p.br("k4b");
    p.label("k4_decode");
    mark(&mut p, 0x0AA1_0005);
    p.label("k4b");
    p.il(87, 0);
    p.ceqbi(85, 87, 0);
    p.xsbh(83, 85);
    p.branch(Br::Brhz, 83, "k4_bad2");
    mark(&mut p, 0x0AA1_0006);
    p.br("k5");
    p.label("k4_bad2");
    mark(&mut p, 0x0DEA_D006);

    p.label("k5");
    p.ila_label(29, "k5_cont");
    p.br("k5_sub");
    p.label("k5_cont");
    mark(&mut p, 0x0AA1_0007);
    p.br("k6");
    p.label("k5_sub");
    p.ai(30, 30, 1);
    p.bi(29);

    p.label("k6");
    p.word(20, 100_000);
    p.ila_label(21, "k6_loop");
    p.label("k6_loop");
    p.ai(20, 20, -1);
    p.branch(Br::Brz, 20, "k6_done");
    p.bi(21);
    p.label("k6_done");
    mark(&mut p, 0x0AA1_0008);
    p.stop();

    let expected: Vec<String> = (0x0AA1_0001..=0x0AA1_0008u32)
        .map(|v| format!("0x{v:08X}u"))
        .collect();
    let h = format!(
        "static const unsigned TORTURE_EXPECTED[] = {{ {} }};\nenum {{ TORTURE_EXPECTED_N = {} }};\n",
        expected.join(", "),
        expected.len()
    );
    run(
        "torture",
        &elf(&p.finish(), &[("main", 0, 0)]),
        Some(("torture_expected.h", h)),
    );
}

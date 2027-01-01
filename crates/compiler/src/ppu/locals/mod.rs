//! Guest registers as C locals, over a finished lift.
//!
//! The lifter writes every guest register access as a load or store of the context in memory.
//! The C compiler keeps the loads in host registers, but it has to perform the last store of
//! each register before every call, since the callee takes the context. This pass gives each
//! function a local per register it uses and writes one back to the context only where
//! something may read it there: before a call whose callee (or anything that calls) reads the
//! register, and before a return. After a call it reloads only what the callee may have
//! written and this function goes on to use.
//!
//! It runs on the lifted files after every other text pass, so a port's hooks are already in
//! place and their recipes see the lifter's own text.
//!
//! What a callee reads and writes comes from a data-flow over the whole program
//! ([`parse`] turns each body into a graph of register events):
//! - `writes`: what a function may leave changed, callee-saved registers it restores from its
//!   entry snapshot excepted;
//! - `reads`: what is live on entry;
//! - `returns`: what must be right in the context when it returns.
//!
//! `returns` is every register but the CR fields the ABI calls volatile, and indirect calls,
//! the runtime and hooks may read everything, so a function leaves the context and the guest
//! stack as the lifter's own code does. Trusting the ABI at those calls instead would save a
//! little more and is wrong: A Crack in Time has indirect targets that take other registers.

pub mod parse;

use parse::{
    Body, CR0, CRS, CTR, Callee, FPR, GPRS, Kind, LR, Node, Place, SlotKind, VR, XCA, XERS, XLO,
    XSO, bit,
};
use rayon::prelude::*;
use std::collections::HashMap;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

/// A set of registers: 32 GPRs, 32 FPRs, 32 VRs, 8 CR fields, LR, CTR, and XER's CA, SO and OV,
/// and the rest.
pub type Mask = u128;

const ALL: Mask = (1 << 109) - 1;
/// cr0, cr1, cr5, cr6 and cr7.
const VOLATILE_CR: Mask = 0b1110_0011 << CR0;

const fn span(from: u32, to: u32) -> Mask {
    (1 << (to + 1)) - (1 << from)
}

/// What the runtime may change, as the ABI has it.
const VOLATILE: Mask = bit(0)
    | span(2, 12)
    | span(FPR, FPR + 13)
    | span(VR, VR + 19)
    | VOLATILE_CR
    | bit(LR)
    | bit(CTR)
    | XERS;
/// What the program knows of one function.
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub struct Summary {
    pub writes: Mask,
    pub reads: Mask,
    pub returns: Mask,
    /// GPRs and FPRs back at their entry value at every return: from the snapshot, or r1 with
    /// every frame it opened closed.
    pub kept: u64,
}

/// One function: its address, its graph (straight runs of events merged), the registers it
/// names and the lifted functions it calls.
struct Func {
    addr: u32,
    blocks: Blocks,
    touched: Mask,
    promoted: bool,
    /// Data decoded as code. It names real functions as often as not, and its calls to them
    /// must not keep alive the CR fields no caller may read, or every compare in them would
    /// be written out.
    data: bool,
}

/// What the pass does besides the locals.
#[derive(Clone, Copy, Debug)]
pub struct Options {
    /// Store a frame's callee-saved registers behind one gate test per line.
    pub frames: bool,
    /// Address `base + displacement` loads as a host pointer plus a constant.
    pub direct: bool,
}

/// Lifted functions something outside the lift watches (a port's hooks at their entry): they
/// may read and change any register.
pub type Observed = std::collections::HashSet<u32>;

#[derive(Default, Debug)]
pub struct Stats {
    pub functions: usize,
    /// Left as lifted: a construct the parser does not know.
    pub unparsed: usize,
    /// Left as lifted: locals would copy more than they save.
    pub unpaid: usize,
    pub stores: usize,
    pub loads: usize,
}

/// `void func_XXXXXXXX(... ctx) {` and its address.
fn head(line: &str) -> Option<u32> {
    let at = line.strip_prefix("void ")?;
    let at = at.strip_prefix("__attribute__((weak)) ").unwrap_or(at);
    let hex = at.strip_prefix("func_")?;
    let rest = hex.get(8..)?;
    (rest.starts_with('(') && rest.trim_end().ends_with(") {"))
        .then(|| u32::from_str_radix(&hex[..8], 16).ok())?
}

/// The lifted functions in SRC: address and the byte range between the braces.
fn bodies(src: &str) -> Vec<(u32, usize, usize)> {
    let mut out = Vec::new();
    let mut at = 0;
    while let Some(p) = src[at..].find("void ") {
        let s = at + p;
        let Some(nl) = src[s..].find('\n') else {
            break;
        };
        let line_end = s + nl;
        at = line_end;
        if s > 0 && src.as_bytes()[s - 1] != b'\n' {
            continue;
        }
        if let Some(a) = head(&src[s..line_end]) {
            let Some(e) = src[line_end..].find("\n}") else {
                break;
            };
            out.push((a, line_end + 1, (line_end + e + 1).max(line_end + 1)));
            at = line_end + e;
        }
    }
    out
}

/// What a call reads and may write, as its caller sees it.
fn callee(c: Callee, sums: &HashMap<u32, Summary>) -> (Mask, Mask) {
    match c {
        Callee::Direct(f) => sums.get(&f).map_or((ALL, ALL), |s| (s.reads, s.writes)),
        // Nothing is assumed of an indirect target: A Crack in Time has some that read registers
        // outside the ABI, so one might also change a callee-saved register.
        Callee::Indirect => (ALL, ALL),
        Callee::Abi => (ALL, VOLATILE),
        Callee::Opaque => (ALL, ALL),
        Callee::AnyGpr(w) => (GPRS, if w { GPRS } else { 0 }),
    }
}

/// A function's merged events, packed: a program has millions, and only the one being
/// analysed has to be [`Node`]s.
struct Blocks {
    packed: Box<[Block]>,
    /// The targets of blocks with more than two (jump tables), by block.
    more: Vec<(u32, Vec<u32>)>,
}

struct Block {
    uses: [u32; 4],
    def: [u32; 4],
    may: [u32; 4],
    soft: [u32; 2],
    res: [u32; 2],
    /// The change to r1, or [`NO_FRAME`].
    frame: i32,
    kind: Kind,
    falls: bool,
    /// Up to two targets, `u32::MAX` where there are fewer.
    targets: [u32; 2],
}

const NO_FRAME: i32 = i32::MIN;

#[allow(clippy::cast_possible_truncation, reason = "splitting into halves")]
impl Blocks {
    fn new(nodes: &[Node]) -> Self {
        let halves = |v: u64| [v as u32, (v >> 32) as u32];
        let quarters = |m: Mask| {
            let ([a, b], [c, d]) = (halves(m as u64), halves((m >> 64) as u64));
            [a, b, c, d]
        };
        let mut more = Vec::new();
        let packed = nodes
            .iter()
            .enumerate()
            .map(|(i, n)| {
                let targets = if let [a, b, _, ..] = n.targets[..] {
                    more.push((i as u32, n.targets.clone()));
                    [a, b]
                } else {
                    let at = |k: usize| n.targets.get(k).copied().unwrap_or(u32::MAX);
                    [at(0), at(1)]
                };
                Block {
                    uses: quarters(n.uses),
                    def: quarters(n.def),
                    may: quarters(n.may),
                    soft: halves(n.soft),
                    res: halves(n.res),
                    frame: n
                        .frame
                        .and_then(|f| i32::try_from(f).ok())
                        .unwrap_or(NO_FRAME),
                    kind: n.kind,
                    falls: n.falls,
                    targets,
                }
            })
            .collect();
        Self { packed, more }
    }

    fn nodes(&self) -> Vec<Node> {
        let whole = |h: [u32; 2]| u64::from(h[0]) | u64::from(h[1]) << 32;
        let mask =
            |q: [u32; 4]| Mask::from(whole([q[0], q[1]])) | Mask::from(whole([q[2], q[3]])) << 64;
        let mut out: Vec<Node> = self
            .packed
            .iter()
            .map(|b| Node {
                uses: mask(b.uses),
                def: mask(b.def),
                may: mask(b.may),
                soft: whole(b.soft),
                res: whole(b.res),
                frame: (b.frame != NO_FRAME).then_some(i64::from(b.frame)),
                kind: b.kind,
                falls: b.falls,
                targets: b
                    .targets
                    .iter()
                    .copied()
                    .filter(|&t| t != u32::MAX)
                    .collect(),
                at: 0,
                end: 0,
                place: Place::Block,
            })
            .collect();
        for (i, t) in &self.more {
            out[*i as usize].targets.clone_from(t);
        }
        out
    }

    fn kinds(&self) -> impl Iterator<Item = Kind> + '_ {
        self.packed.iter().map(|b| b.kind)
    }
}

/// Merges straight runs of plain events, for the whole-program data-flow.
#[allow(clippy::cast_possible_truncation, reason = "a function's node count")]
fn compact(b: &Body) -> Vec<Node> {
    let n = b.nodes.len();
    let mut leader = vec![false; n + 1];
    for x in &b.nodes {
        for &t in &x.targets {
            leader[t as usize] = true;
        }
    }
    let mut map = vec![0u32; n + 1];
    let mut out: Vec<Node> = Vec::with_capacity(n / 4);
    let mut open = false;
    for (i, x) in b.nodes.iter().enumerate() {
        if open
            && !leader[i]
            && x.kind == Kind::Plain
            && let Some(last) = out.last_mut()
        {
            last.uses |= x.uses & !last.def;
            last.soft |= x.soft & !(last.def as u64);
            last.may |= x.may;
            last.res = (last.res & !((x.def | x.may) as u64)) | x.res;
            last.def |= x.def;
            last.frame = last.frame.zip(x.frame).map(|(a, b)| a + b);
            last.falls = x.falls;
            last.targets.clone_from(&x.targets);
            map[i] = out.len() as u32 - 1;
        } else {
            map[i] = out.len() as u32;
            out.push(x.clone());
        }
        open = x.kind == Kind::Plain && x.falls && x.targets.is_empty();
    }
    for x in &mut out {
        for t in &mut x.targets {
            *t = map[*t as usize];
        }
        x.targets.shrink_to_fit();
    }
    out.shrink_to_fit();
    out
}

fn touched(b: &Body) -> Mask {
    b.nodes
        .iter()
        .fold(0, |m, n| m | n.uses | n.def | n.may | Mask::from(n.soft))
}

/// Runs a forward data-flow to its fixed point and returns the state on entry to each node.
fn forward<T: Copy + PartialEq>(
    nodes: &[Node],
    entry: T,
    top: T,
    meet: impl Fn(T, T) -> T,
    step: impl Fn(&Node, T) -> T,
) -> Vec<T> {
    let mut state = vec![top; nodes.len()];
    if let Some(s) = state.first_mut() {
        *s = meet(top, entry);
    }
    let mut changed = true;
    while changed {
        changed = false;
        for (i, n) in nodes.iter().enumerate() {
            let out = step(n, state[i]);
            let next = n.falls.then_some(i + 1);
            for t in n.targets.iter().map(|&t| t as usize).chain(next) {
                if t < state.len() {
                    let m = meet(state[t], out);
                    if m != state[t] {
                        state[t] = m;
                        changed |= t <= i;
                    }
                }
            }
        }
    }
    state
}

/// Runs a backward liveness to its fixed point: `(live before, live after)` each node.
fn backward(nodes: &[Node], step: impl Fn(&Node, Mask) -> Mask) -> (Vec<Mask>, Vec<Mask>) {
    let mut before = vec![0; nodes.len()];
    let mut after = vec![0; nodes.len()];
    let mut changed = true;
    while changed {
        changed = false;
        for (i, n) in nodes.iter().enumerate().rev() {
            let mut out = 0;
            if n.falls && i + 1 < nodes.len() {
                out |= before[i + 1];
            }
            for &t in &n.targets {
                out |= before[t as usize];
            }
            after[i] = out;
            let b = step(n, out);
            if b != before[i] {
                before[i] = b;
                changed = true;
            }
        }
    }
    (before, after)
}

/// The frame offset of a node no path reaches.
const UNSEEN: Option<i64> = Some(i64::MIN);

/// How far r1 is from its entry value before each node, `None` where that isn't known.
fn frame_at(nodes: &[Node], writes_sp: impl Fn(Kind) -> bool) -> Vec<Option<i64>> {
    forward(
        nodes,
        Some(0),
        UNSEEN,
        |a, b| match (a, b) {
            (UNSEEN, x) | (x, UNSEEN) => x,
            (a, b) if a == b => a,
            _ => None,
        },
        |n, s| {
            if s == UNSEEN {
                s
            } else if writes_sp(n.kind) {
                None
            } else {
                s.zip(n.frame).map(|(a, b)| a + b)
            }
        },
    )
}

struct Program<'a> {
    observed: &'a Observed,
    funcs: Vec<Func>,
    sums: HashMap<u32, Summary>,
}

impl Program<'_> {
    #[allow(clippy::cast_possible_truncation, reason = "the GPR bits")]
    fn writes_of(&self, f: &Func) -> (Mask, u64) {
        let nodes = f.blocks.nodes();
        let mut w = 0;
        for n in &nodes {
            w |= n.def | n.may;
            w |= match n.kind {
                Kind::Call(c) => callee(c, &self.sums).1,
                Kind::Tail(t) => self.sums.get(&t).map_or(ALL, |s| s.writes),
                _ => 0,
            };
        }
        if !f.promoted {
            return (w, 0);
        }
        let sp = if w & bit(1) != 0 && self.frame_closes(&nodes) {
            0b10
        } else {
            0
        };
        let restored = nodes.iter().fold(0, |m, n| m | n.res);
        if restored == 0 {
            return (w & !Mask::from(sp), sp);
        }
        // Registers equal to their entry snapshot, on every path to every way out.
        let at = forward(
            &nodes,
            restored,
            u64::MAX,
            |a, b| a & b,
            |n, s| {
                let lost = (n.def | n.may) as u64
                    | match n.kind {
                        Kind::Call(c) => callee(c, &self.sums).1 as u64,
                        _ => 0,
                    };
                (s & !lost) | n.res
            },
        );
        let mut kept = restored;
        for (n, s) in nodes.iter().zip(at) {
            match n.kind {
                Kind::Exit => kept &= s,
                Kind::Tail(t) => {
                    kept &= s & !(self.sums.get(&t).map_or(ALL, |s| s.writes) as u64);
                }
                _ => {}
            }
        }
        let kept = kept | sp;
        (w & !Mask::from(kept), kept)
    }

    /// Whether r1 is back where it was at every way out of F.
    fn frame_closes(&self, nodes: &[Node]) -> bool {
        let writes_sp = |k: Kind| {
            let w = match k {
                Kind::Call(c) => callee(c, &self.sums).1,
                Kind::Tail(t) => self.sums.get(&t).map_or(ALL, |s| s.writes),
                _ => 0,
            };
            w & bit(1) != 0
        };
        let at = frame_at(nodes, writes_sp);
        nodes.iter().zip(at).all(|(n, s)| match n.kind {
            Kind::Exit | Kind::Tail(_) => s == UNSEEN || (s == Some(0) && !writes_sp(n.kind)),
            _ => true,
        })
    }

    /// `reads` of F, and what each lifted function it calls has to return right.
    fn reads_of(&self, f: &Func) -> (Mask, Vec<(u32, Mask)>) {
        let nodes = f.blocks.nodes();
        let me = self.sums[&f.addr];
        let mut needs = Vec::new();
        if !f.promoted {
            // Its body works on the context itself: everything it names and everything its
            // callees read has to be there, and nothing says what it reads after a call.
            let mut r = f.touched;
            for n in &nodes {
                if let Kind::Call(c) = n.kind {
                    r |= callee(c, &self.sums).0;
                    if let Callee::Direct(t) = c {
                        needs.push((t, if f.data { ALL & !VOLATILE_CR } else { ALL }));
                    }
                }
            }
            return (r, needs);
        }
        let exit = me.returns & me.writes;
        let (before, after) = backward(&nodes, |n, out| {
            n.uses
                | Mask::from(n.soft)
                | match n.kind {
                    Kind::Plain => out & !n.def,
                    Kind::Call(c) => {
                        let (r, w) = callee(c, &self.sums);
                        r | (out & !w)
                    }
                    Kind::Exit => exit,
                    Kind::Tail(t) => exit | self.sums.get(&t).map_or(ALL, |s| s.reads),
                }
        });
        for (n, out) in nodes.iter().zip(&after) {
            match n.kind {
                Kind::Call(Callee::Direct(t)) => needs.push((t, *out)),
                Kind::Tail(t) => needs.push((t, me.returns)),
                _ => {}
            }
        }
        (before.first().copied().unwrap_or(0), needs)
    }

    fn solve(&mut self) {
        let index: HashMap<u32, usize> = self
            .funcs
            .iter()
            .enumerate()
            .map(|(i, f)| (f.addr, i))
            .collect();
        let mut callers: Vec<Vec<u32>> = vec![Vec::new(); self.funcs.len()];
        for (i, f) in self.funcs.iter().enumerate() {
            for kind in f.blocks.kinds() {
                if let Kind::Call(Callee::Direct(t)) | Kind::Tail(t) = kind
                    && let Some(&k) = index.get(&t)
                {
                    #[allow(clippy::cast_possible_truncation, reason = "a function count")]
                    callers[k].push(i as u32);
                }
            }
        }
        for c in &mut callers {
            c.sort_unstable();
            c.dedup();
        }
        let base = ALL & !VOLATILE_CR;
        self.sums = self
            .funcs
            .iter()
            .map(|f| {
                (
                    f.addr,
                    if self.observed.contains(&f.addr) {
                        Summary {
                            writes: ALL,
                            reads: ALL,
                            returns: ALL,
                            kept: 0,
                        }
                    } else {
                        Summary {
                            returns: base,
                            ..Summary::default()
                        }
                    },
                )
            })
            .collect();
        // `writes` grows from nothing as callees are found to write more.
        let mut work: Vec<usize> = (0..self.funcs.len()).collect();
        while !work.is_empty() {
            let got: Vec<_> = work
                .par_iter()
                .map(|&i| (i, self.writes_of(&self.funcs[i])))
                .collect();
            let mut next = Vec::new();
            for (i, (w, kept)) in got {
                if let Some(s) = self.sums.get_mut(&self.funcs[i].addr) {
                    let grown = s.writes | w;
                    s.kept = if self.observed.contains(&self.funcs[i].addr) {
                        0
                    } else {
                        kept
                    };
                    if grown != s.writes {
                        s.writes = grown;
                        next.extend(callers[i].iter().map(|&c| c as usize));
                    }
                }
            }
            next.sort_unstable();
            next.dedup();
            work = next;
        }
        // `reads` and `returns` grow together: a caller that reads r5 after a call makes the
        // callee return it, which can make the callee read it on entry.
        let mut work: Vec<usize> = (0..self.funcs.len()).collect();
        while !work.is_empty() {
            let got: Vec<_> = work
                .par_iter()
                .map(|&i| (i, self.reads_of(&self.funcs[i])))
                .collect();
            let mut next = Vec::new();
            for (i, (r, needs)) in got {
                if let Some(s) = self.sums.get_mut(&self.funcs[i].addr)
                    && s.reads | r != s.reads
                {
                    s.reads |= r;
                    next.extend(callers[i].iter().map(|&c| c as usize));
                }
                for (t, m) in needs {
                    if let Some(s) = self.sums.get_mut(&t) {
                        let m = m & s.writes & !s.returns;
                        if m != 0 {
                            s.returns |= m;
                            next.push(index[&t]);
                        }
                    }
                }
            }
            next.sort_unstable();
            next.dedup();
            work = next;
        }
    }
}

/// What to write back and reload around each node, and what to load on entry.
struct Plan {
    entry: Mask,
    stores: Vec<Mask>,
    loads: Vec<Mask>,
}

#[allow(clippy::cast_possible_truncation, reason = "the GPR and FPR bits")]
fn plan(b: &Body, me: Summary, sums: &HashMap<u32, Summary>) -> Plan {
    let sync = |n: &Node| match n.kind {
        Kind::Plain => (0, 0),
        Kind::Call(c) => callee(c, sums),
        Kind::Exit => (me.returns, 0),
        Kind::Tail(t) => (me.returns | sums.get(&t).map_or(ALL, |s| s.reads), 0),
    };
    // Snapshot restores that leave the context alone: it still holds the entry value unless
    // something here wrote it.
    let mut clean = b.snapped & me.kept;
    loop {
        // r1 is written through where it changes, so it is never dirty.
        let dirtied = |n: &Node| (n.def | n.may) & !Mask::from(n.res & clean) & !bit(1);
        let cleaned = |n: &Node| Mask::from(n.res & clean);
        // Maybe dirty anywhere, before any write-back: what a sync might have to store.
        let ever = forward(
            &b.nodes,
            0,
            0,
            |a, b| a | b,
            |n, d: Mask| ((d & !sync(n).1) | dirtied(n)) & !cleaned(n),
        );
        let mut before = vec![0; b.nodes.len()];
        let mut after = vec![0; b.nodes.len()];
        let mut changed = true;
        while changed {
            changed = false;
            for (i, n) in b.nodes.iter().enumerate().rev() {
                let mut out: Mask = 0;
                if n.falls && i + 1 < b.nodes.len() {
                    out |= before[i + 1];
                }
                for &t in &n.targets {
                    out |= before[t as usize];
                }
                after[i] = out;
                let (reads, writes) = sync(n);
                let v = n.uses
                    | Mask::from(n.soft)
                    | (out & !n.def & !writes)
                    | if n.kind == Kind::Plain {
                        0
                    } else {
                        ever[i] & reads
                    };
                if v != before[i] {
                    before[i] = v;
                    changed = true;
                }
            }
        }
        let dirty = forward(
            &b.nodes,
            0,
            0,
            |a, b| a | b,
            |n, d: Mask| {
                let (reads, writes) = sync(n);
                let kept = if n.kind == Kind::Plain {
                    d
                } else {
                    d & !reads & !writes
                };
                (kept | dirtied(n)) & !cleaned(n)
            },
        );
        let stores: Vec<Mask> = b
            .nodes
            .iter()
            .zip(&dirty)
            .map(|(n, d)| {
                if n.kind == Kind::Plain {
                    0
                } else {
                    d & sync(n).0
                }
            })
            .collect();
        let written = b.nodes.iter().zip(&stores).fold(0, |m, (n, s)| {
            m | s
                | if matches!(n.kind, Kind::Call(_)) {
                    sync(n).1
                } else {
                    0
                }
        }) as u64;
        if clean & written != 0 {
            clean &= !written;
            continue;
        }
        let loads = b
            .nodes
            .iter()
            .zip(&after)
            .map(|(n, a)| {
                if matches!(n.kind, Kind::Call(_)) {
                    a & sync(n).1
                } else {
                    0
                }
            })
            .collect();
        return Plan {
            entry: before.first().copied().unwrap_or(0),
            stores,
            loads,
        };
    }
}

/// Whether the locals save context traffic, by counting copies against register writes, each
/// of which stores to the context as the lifter wrote it. Data decoded as code
/// (thousands of conditional returns, each with everything to write back) does not, and stays
/// as it is. That is always sound: such a function keeps every register in the context, so it
/// reads and leaves there no less than its summary says.
///
/// Nor does a function with a jump table: a call runs one short case of many, and would load
/// and write back the registers of all of them (A Crack in Time's 004DE150 took twice as long).
fn pays(b: &Body, plan: &Plan) -> bool {
    if b.nodes.iter().any(|n| n.targets.len() > 2) {
        return false;
    }
    let count = |m: Mask| m.count_ones() as usize;
    let copies: usize = plan
        .stores
        .iter()
        .chain(&plan.loads)
        .map(|&m| count(m))
        .sum();
    let writes: usize = b.nodes.iter().map(|n| count(n.def | n.may)).sum();
    // Up to twice: a copy at a call replaces several stores in the straight code between.
    copies <= 2 * writes
}

/// A function with no calls that nothing here helps. The C compiler already keeps a leaf's
/// registers in host registers, so what it can gain is a block of frame saves to group, or
/// loads that share a base; one that mostly works on vectors has neither and only gets slower.
fn idle_leaf(text: &str, b: &Body, opt: Options) -> bool {
    if b.nodes.iter().any(|n| matches!(n.kind, Kind::Call(_))) {
        return false;
    }
    let loads = text
        .match_indices("vm_read")
        .filter(|(at, _)| {
            text[*at..].split_once("(ctx->gpr[").is_some_and(|(n, r)| {
                n.len() <= 9 && r.split_once("] + ").is_some_and(|x| x.0.len() <= 2)
            })
        })
        .count();
    !(opt.direct && loads * 16 >= b.nodes.len() || opt.frames && !frame_saves(text, b).is_empty())
}

/// The local's name and its context field.
fn names(r: u32) -> (String, String) {
    match r {
        0..32 => (format!("g{r}_"), format!("ctx->gpr[{r}]")),
        FPR..64 => (format!("f{}_", r - FPR), format!("ctx->fpr[{}]", r - FPR)),
        VR..96 => (format!("v{}_", r - VR), format!("ctx->vr[{}]", r - VR)),
        CR0 => ("cr_".into(), "ctx->cr".into()),
        LR => ("lr_".into(), "ctx->lr".into()),
        CTR => ("ctr_".into(), "ctx->ctr".into()),
        _ => ("xer_".into(), "ctx->xer".into()),
    }
}

/// The word bits of the CR fields, and of the XER parts, in M.
fn cr_word(m: Mask) -> u32 {
    (0..8)
        .filter(|f| m & bit(CR0 + f) != 0)
        .fold(0, |w, f| w | (0xF000_0000 >> (4 * f)))
}

const fn xer_word(m: Mask) -> u32 {
    (if m & bit(XCA) != 0 { 0x2000_0000 } else { 0 })
        | (if m & bit(XSO) != 0 { 0xC000_0000 } else { 0 })
        | (if m & bit(XLO) != 0 { 0x1FFF_FFFF } else { 0 })
}

/// Copies the registers M: to the context, or from it.
fn copies(m: Mask, store: bool) -> String {
    let mut t = String::new();
    for r in (0..CR0).chain([LR, CTR]) {
        if m & bit(r) != 0 {
            let (l, c) = names(r);
            let _ = if store {
                write!(t, "{c} = {l}; ")
            } else {
                write!(t, "{l} = {c}; ")
            };
        }
    }
    for (bits, all, r) in [(cr_word(m), u32::MAX, CR0), (xer_word(m), u32::MAX, XCA)] {
        let (l, c) = names(r);
        let (to, from) = if store { (c, l) } else { (l, c) };
        if bits == all {
            let _ = write!(t, "{to} = {from}; ");
        } else if bits != 0 {
            let _ = write!(
                t,
                "{to} = ({to} & 0x{:08X}u) | ({from} & 0x{bits:08X}u); ",
                !bits
            );
        }
    }
    t
}

/// The declarations of the locals in TOUCHED, from the context where ENTRY needs them.
fn declare(touched: Mask, entry: Mask) -> String {
    let mut t = String::from("    ");
    for r in (0..CR0).chain([LR, CTR]) {
        if touched & bit(r) != 0 {
            let (l, c) = names(r);
            let ty = match r {
                FPR..64 => "double",
                VR..96 => "alignas(16) ppu_vr",
                _ => "uint64_t",
            };
            let init = match (entry & bit(r) != 0, r) {
                (true, _) => c,
                (false, VR..96) => "{}".into(),
                _ => "0".into(),
            };
            let _ = write!(t, "{ty} {l} = {init}; ");
        }
    }
    for (part, r) in [(CRS, CR0), (XERS, XCA)] {
        if touched & part != 0 {
            let (l, c) = names(r);
            let init = if entry & part != 0 { c } else { "0".into() };
            let _ = write!(t, "uint32_t {l} = {init}; ");
        }
    }
    t.push('\n');
    t
}

/// The callee-saved registers the function's first straight run saves to its new frame:
/// `(register, slot offset, statement start, end)` each, in text order.
///
/// They can move to the first one's place and be stored together. Their values are the entry
/// snapshots, so a store of a register the run has already changed is not one of them. Nothing
/// else writes the slots (the lifter snapshots a register only when its slot is stored once) and
/// nothing in the run changes r1 after the first of them.
fn frame_saves(text: &str, b: &Body) -> Vec<(u32, i64, u32, u32)> {
    let mut labelled = vec![false; b.nodes.len()];
    for n in &b.nodes {
        for &t in &n.targets {
            labelled[t as usize] = true;
        }
    }
    let mut out = Vec::new();
    let mut changed: Mask = 0;
    for (i, n) in b.nodes.iter().enumerate() {
        if n.kind != Kind::Plain || !n.targets.is_empty() || !n.falls || labelled[i] {
            break;
        }
        if n.def & bit(1) != 0 {
            out.clear();
        }
        changed |= n.def | n.may;
        let r = n.soft.trailing_zeros();
        if n.soft.count_ones() != 1 || b.snapped & (1 << r) == 0 || changed & bit(r) != 0 {
            continue;
        }
        if r >= FPR {
            let slot = b.slots.iter().find(|s| s.kind == SlotKind::Save(r));
            if let Some(s) = slot
                && s.off % 8 == 0
            {
                out.push((r, s.off, s.at, s.end));
            }
            continue;
        }
        let line = &text[n.at as usize..n.end as usize];
        let slot = parse::is_save(line, r)
            .then(|| {
                line.strip_prefix("vm_write64(ctx->gpr[1] + ")?
                    .split_once(',')
            })
            .flatten()
            .and_then(|(o, _)| parse::offset(o));
        if let Some(o) = slot
            && o % 8 == 0
        {
            out.push((r, o, n.at, n.end));
        }
    }
    let lo = out.iter().map(|s| s.1).min().unwrap_or(0);
    let hi = out.iter().map(|s| s.1).max().unwrap_or(0);
    // The gate is tested for the first, middle and last byte, which covers three lines.
    if out.len() < 3 || hi + 8 - lo > 256 {
        out.clear();
    }
    out
}

/// The body with its registers in locals.
fn rewrite(text: &str, b: &Body, touched: Mask, plan: &Plan, opt: Options) -> String {
    // Insertions and replacements by position: `(at, order, bytes to drop, text)`.
    let mut cuts: Vec<(usize, u8, usize, String)> = Vec::new();
    let saves = if opt.frames {
        frame_saves(text, b)
    } else {
        Vec::new()
    };
    if let Some(&(_, _, first, _)) = saves.first() {
        let lo = saves.iter().map(|s| s.1).min().unwrap_or(0);
        let hi = saves.iter().map(|s| s.1).max().unwrap_or(0) + 7;
        let mut sorted = saves.clone();
        sorted.sort_by_key(|s| s.1);
        let (mut fast, mut slow) = (String::new(), String::new());
        for &(r, o, ..) in &sorted {
            let v = if r >= FPR {
                format!("ppu_fpr_bits(_cf_{})", r - FPR)
            } else {
                format!("_cs_{r}")
            };
            let _ = write!(fast, "PPU_FRAME_ST(_fb, {o}, {v}); ");
            let _ = write!(slow, "vm_write64(g1_ + ({o}), {v}); ");
        }
        cuts.push((
            first as usize,
            2,
            0,
            format!(
                "{{ const uint32_t _fp = (uint32_t)g1_; if (PPU_FRAME_OK(_fp + ({lo}), _fp + ({hi}))) {{ uint8_t* const _fb = PPU_FRAME_AT(_fp); {fast}}} else {{ {slow}}} }}"
            ),
        ));
        for &(_, _, at, end) in &saves {
            cuts.push((at as usize, 5, (end - at) as usize, String::new()));
        }
    }
    for (at, end, new) in &b.swaps {
        cuts.push((*at as usize, 5, (end - at) as usize, new.clone()));
    }
    let moved = |at: u32| saves.iter().any(|s| s.2 <= at && at < s.3);
    for &(at, len, r) in &b.edits {
        if moved(at) {
            continue;
        }
        let new = if r == XSO {
            "PPU_SO_OF(xer_)".to_string()
        } else {
            names(r).0
        };
        cuts.push((at as usize, 5, len as usize, new));
    }
    // A callback the runtime starts from a guest store, and anything that walks the guest
    // stack, find the frame through the context's r1.
    for n in &b.nodes {
        if n.kind == Kind::Plain && n.def & bit(1) != 0 {
            cuts.push((n.end as usize, 0, 0, " ctx->gpr[1] = g1_;".into()));
        }
    }
    for (i, n) in b.nodes.iter().enumerate() {
        let (s, l) = (plan.stores[i], plan.loads[i]);
        if s | l == 0 {
            continue;
        }
        let (at, end) = (n.at as usize, n.end as usize);
        let (st, ld) = (copies(s, true), copies(l, false));
        match (n.kind, n.place) {
            (Kind::Call(_), Place::Cond(stop)) => {
                let open = at + 2;
                cuts.push((at, 1, 2, format!("{{ {st}const bool _cc = (bool)")));
                debug_assert!(text[at..open] == *"if");
                cuts.push((end, 1, 0, format!("; {ld}if (_cc)")));
                cuts.push((stop as usize, 0, 0, " }".into()));
            }
            (Kind::Call(_), Place::Block) => {
                cuts.push((at, 1, 0, st));
                cuts.push((end, 0, 0, format!(" {ld}")));
            }
            // Running off the end: a statement of its own, after the last one.
            _ if at == end => cuts.push((at, 1, 0, format!("    {{ {st}{ld}}}\n"))),
            _ => {
                cuts.push((at, 1, 0, format!("{{ {st}")));
                cuts.push((end, 0, 0, format!(" {ld}}}")));
            }
        }
    }
    cuts.sort_by_key(|c| (c.0, c.1));
    let mut out = String::with_capacity(text.len() + 256);
    out.push_str(&declare(touched, plan.entry));
    for n in (0..32).filter(|n| b.snapped & (1 << (FPR + n)) != 0) {
        let _ = writeln!(out, "    const double _cf_{n} = f{n}_;");
    }
    let mut from = 0;
    for (at, _, drop, new) in cuts {
        out.push_str(&text[from..at]);
        out.push_str(&new);
        from = at + drop;
    }
    out.push_str(&text[from..]);
    if opt.direct { direct_loads(&out) } else { out }
}

/// `vm_readN(gR_ + D)` as `vm_readN_at(gR_, D)`: the header adds D to a host pointer, so
/// loads off one base share it and D folds into the instruction.
fn direct_loads(t: &str) -> String {
    let mut out = String::with_capacity(t.len() + t.len() / 64);
    let mut from = 0;
    while let Some(p) = t[from..].find("vm_read") {
        let name = from + p + 7;
        out.push_str(&t[from..name]);
        from = name;
        let digits = |s: &str| s.bytes().take_while(u8::is_ascii_digit).count();
        let n = digits(&t[name..]);
        let Some(reg) = t[name + n..].strip_prefix("(g") else {
            continue;
        };
        let r = digits(reg);
        let Some(rest) = reg[r..].strip_prefix("_ + ") else {
            continue;
        };
        let Some(d) = rest.find(')').map(|e| &rest[..e]) else {
            continue;
        };
        // A D-form displacement: 16 bits, inside the guards around the view.
        if n == 0 || r == 0 || parse::offset(d).is_none_or(|v| i16::try_from(v).is_err()) {
            continue;
        }
        let _ = write!(out, "{}_at(g{}_, {d})", &t[name..name + n], &reg[..r]);
        from = t.len() - rest.len() + d.len() + 1;
    }
    out.push_str(&t[from..]);
    out
}

/// The header's test for a line an SPU has reserved, which vector stores make: the bitmap's
/// pointer, a null test and a bit. Scalar stores test the line's byte in `ppu_st_slow_g`, set
/// with the bit; vector stores can too. That byte is also set from 0xE0000000 up, where the
/// slow path performs the same store under the lock.
const LINE_TEST: &str = "static inline int ppu_line_reserved(uint32_t ea)\n{\n";
const LINE_BYTE: &str = "static inline int ppu_line_reserved(uint32_t ea)\n{\n\
#if defined(PPU_FASTMEM) && defined(PPU_RECOMP_INLINE_VM)\n    return ppu_st_slow_g[ea >> 7];\n#endif\n";

const SO_BLOCK: &str = "\
/* PPU_SO of a local copy of XER (the lifter's register locals). */
#ifndef PPU_SO_OF
#  if defined(PPU_SO_ALWAYS_ZERO)
#    define PPU_SO_OF(xer) 0u
#  else
#    define PPU_SO_OF(xer) (((xer) >> 31) & 1u)
#  endif
static inline uint64_t ppu_fpr_bits(double v) { uint64_t u; memcpy(&u, &v, 8); return u; }
#endif
/* A function's callee-saved registers, stored to its new stack frame together (the lifter's
 * register locals). One test of the store gate covers each line the block touches: the byte
 * for a line is set once, when an SPU first reserves it, and never cleared. */
#ifndef PPU_FRAME_OK
#  if defined(PPU_RECOMP_INLINE_VM) && defined(PPU_FASTMEM)
#    define PPU_FRAME_OK(lo, hi) __builtin_expect(!(ppu_st_slow_g[(uint32_t)(lo) >> 7] | \
         ppu_st_slow_g[(uint32_t)((lo) + ((hi) - (lo)) / 2) >> 7] | ppu_st_slow_g[(uint32_t)(hi) >> 7]), 1)
     /* One host pointer: the gate is set from 0xE0000000 up, so a block it passes ends below
      * that and its addresses don't wrap. */
#    define PPU_FRAME_AT(fp) (PPU_INL_BASE + (uint32_t)(fp))
#    define PPU_FRAME_ST(fb, off, v) do { const uint64_t _s = __builtin_bswap64(v); \
         memcpy((fb) + (off), &_s, 8); } while (0)
#  else
#    define PPU_FRAME_OK(lo, hi) 0
#    define PPU_FRAME_AT(fp) ((uint8_t*)0)
#    define PPU_FRAME_ST(fb, off, v) ((void)(fb))
#  endif
#endif
/* A load of base + displacement (the lifter's register locals). Where loads go to the fastmem
 * view untested, the 32-bit wrap of the sum is left to the view's guards: a sum past either
 * end faults there and the handler performs it at the wrapped address. */
#ifndef vm_read32_at
#  if defined(PPU_LD_P)
#    define PPU_LD_AT(T, b, d) (*(volatile T*)(PPU_INL_BASE + (uint32_t)(b) + (d)))
#    define vm_read8_at(b, d) PPU_LD_AT(uint8_t, b, d)
#    define vm_read16_at(b, d) __builtin_bswap16(PPU_LD_AT(ppu_vu16, b, d))
#    define vm_read32_at(b, d) __builtin_bswap32(PPU_LD_AT(ppu_vu32, b, d))
#    define vm_read64_at(b, d) __builtin_bswap64(PPU_LD_AT(ppu_vu64, b, d))
#  else
#    define vm_read8_at(b, d) vm_read8((b) + (d))
#    define vm_read16_at(b, d) vm_read16((b) + (d))
#    define vm_read32_at(b, d) vm_read32((b) + (d))
#    define vm_read64_at(b, d) vm_read64((b) + (d))
#  endif
#endif
";

/// Puts the registers of every function of the lift in DIR in locals.
///
/// # Errors
/// An unreadable or unwritable file, or a header this has already changed.
pub fn run(dir: &Path, opt: Options, observed: &Observed) -> Result<Stats, String> {
    let err = |p: &Path, e: std::io::Error| format!("{}: {e}", p.display());
    let header = dir.join("ppu_recomp.h");
    let h = std::fs::read_to_string(&header).map_err(|e| err(&header, e))?;
    if h.contains("PPU_SO_OF") {
        return Err(format!("{}: already in locals", dir.display()));
    }
    let mut files: Vec<PathBuf> = std::fs::read_dir(dir)
        .map_err(|e| err(dir, e))?
        .filter_map(|e| Some(e.ok()?.path()))
        .filter(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.starts_with("ppu_recomp") && n.ends_with(".cpp"))
        })
        .collect();
    files.sort();
    let read = |p: &Path| std::fs::read_to_string(p).map_err(|e| err(p, e));
    let funcs: Vec<Vec<Func>> = files
        .par_iter()
        .with_max_len(1)
        .map(|p| {
            let src = read(p)?;
            Ok(bodies(&src)
                .into_iter()
                .map(|(addr, s, e)| func(addr, &src[s..e]))
                .collect())
        })
        .collect::<Result<_, String>>()?;
    let mut program = Program {
        observed,
        funcs: funcs.into_iter().flatten().collect(),
        sums: HashMap::new(),
    };
    program.solve();
    let sums = std::mem::take(&mut program.sums);
    drop(program);
    let parts: Vec<Stats> = files
        .par_iter()
        .with_max_len(1)
        .map(|p| {
            let src = read(p)?;
            let mut st = Stats::default();
            let mut out = String::with_capacity(src.len());
            let mut from = 0;
            for (addr, s, e) in bodies(&src) {
                st.functions += 1;
                let Some(b) = promotable(&src[s..e]) else {
                    st.unparsed += 1;
                    continue;
                };
                let t = touched(&b);
                let plan = plan(&b, sums[&addr], &sums);
                let idle = idle_leaf(&src[s..e], &b, opt);
                if idle || !pays(&b, &plan) {
                    st.unpaid += 1;
                    continue;
                }
                st.stores += plan
                    .stores
                    .iter()
                    .map(|m| m.count_ones() as usize)
                    .sum::<usize>();
                st.loads += plan
                    .loads
                    .iter()
                    .map(|m| m.count_ones() as usize)
                    .sum::<usize>();
                out.push_str(&src[from..s]);
                out.push_str(&rewrite(&src[s..e], &b, t, &plan, opt));
                from = e;
            }
            out.push_str(&src[from..]);
            std::fs::write(p, out).map_err(|e| err(p, e))?;
            Ok(st)
        })
        .collect::<Result<_, String>>()?;
    let h = if opt.frames {
        h.replacen(LINE_TEST, LINE_BYTE, 1)
    } else {
        h
    };
    std::fs::write(&header, format!("{h}\n{SO_BLOCK}")).map_err(|e| err(&header, e))?;
    Ok(parts.into_iter().fold(Stats::default(), |a, b| Stats {
        functions: a.functions + b.functions,
        unparsed: a.unparsed + b.unparsed,
        unpaid: a.unpaid + b.unpaid,
        stores: a.stores + b.stores,
        loads: a.loads + b.loads,
    }))
}

/// The parsed body, when every register it needs can live in a local.
fn promotable(text: &str) -> Option<Body> {
    if text.contains("setjmp(") || text.contains("ppu_straight_run") || decoded_data(text) {
        return None;
    }
    parse::parse(text)
}

/// Data decoded as code: a return every few lines. Each would write back everything the
/// function changed, so locals never pay there, and those bodies are most of a lift's events.
/// Told from the text, they are never parsed.
fn decoded_data(text: &str) -> bool {
    let returns = text.matches("return;").count();
    returns > 32 && returns * 12 > text.bytes().filter(|&b| b == b'\n').count()
}

fn func(addr: u32, text: &str) -> Func {
    if let Some(b) = promotable(text) {
        return Func {
            addr,
            blocks: Blocks::new(&compact(&b)),
            touched: touched(&b),
            promoted: true,
            data: false,
        };
    }
    // One opaque event: it may read and write anything.
    let mut nodes = vec![Node {
        uses: ALL,
        def: 0,
        may: ALL,
        soft: 0,
        res: 0,
        frame: None,
        kind: Kind::Exit,
        falls: false,
        targets: Vec::new(),
        at: 0,
        end: 0,
        place: Place::Block,
    }];
    let mut at = 0;
    while let Some(p) = text[at..].find("func_") {
        at += p + 5;
        if let Some(t) = text
            .get(at..at + 8)
            .and_then(|h| u32::from_str_radix(h, 16).ok())
        {
            nodes.push(Node {
                uses: 0,
                may: 0,
                kind: Kind::Call(Callee::Direct(t)),
                ..nodes[0].clone()
            });
        }
    }
    Func {
        addr,
        blocks: Blocks::new(&nodes),
        touched: ALL,
        promoted: false,
        data: decoded_data(text),
    }
}

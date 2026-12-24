//! A lifted body as a control-flow graph of register events, with the text positions a
//! rewrite needs.
//!
//! The grammar is what the lifter writes plus one-statement hooks. Anything else (an `else`, a
//! preprocessor line, a `setjmp`) makes [`parse`] return `None`, and the function keeps its
//! registers in the context.

use super::Mask;
use std::collections::HashMap;

pub const FPR: u32 = 32;
pub const VR: u32 = 64;
/// CR field 0 (bits 28 to 31 of the word); field `n` is `CR0 + n`.
pub const CR0: u32 = 96;
pub const LR: u32 = 104;
pub const CTR: u32 = 105;
/// XER's carry, and its overflow and summary-overflow bits.
pub const XCA: u32 = 106;
pub const XSO: u32 = 107;
/// The rest of XER, which only whole-word moves (`mtxer`, `mfxer`) touch.
pub const XLO: u32 = 108;
pub const XERS: Mask = bit(XCA) | bit(XSO) | bit(XLO);
pub const GPRS: Mask = 0xFFFF_FFFF;
pub const CRS: Mask = 0xFF << CR0;

pub const fn bit(r: u32) -> Mask {
    1 << r
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Callee {
    /// A lifted function.
    Direct(u32),
    /// An indirect call that comes back here.
    Indirect,
    /// The runtime: a system call, a firmware import, a native port. Takes and returns
    /// registers by the ABI.
    Abi,
    /// A hook, or an indirect jump that may land in this same function: sees everything this
    /// function has.
    Opaque,
    /// A loop over `ctx->gpr[i]` with a variable index; true when it writes them.
    AnyGpr(bool),
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Kind {
    Plain,
    Call(Callee),
    Exit,
    /// `g_trampoline_fn = func_X; return;`
    Tail(u32),
}

/// One event: what it reads, always writes and may write, and where control goes next.
#[derive(Clone, Debug)]
pub struct Node {
    pub uses: Mask,
    pub def: Mask,
    pub may: Mask,
    /// Callee-saved GPRs and FPRs read only to snapshot them or save them to the stack frame,
    /// a bit each as in [`Mask`].
    pub soft: u64,
    /// Callee-saved GPRs and FPRs set back to their entry snapshot.
    pub res: u64,
    /// What it adds to r1; `None` when it sets r1 some other way.
    pub frame: Option<i64>,
    pub kind: Kind,
    pub falls: bool,
    pub targets: Vec<u32>,
    /// Text range of a call statement or `return;`.
    pub at: u32,
    pub end: u32,
    pub place: Place,
}

/// How a call sits in the text.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Place {
    /// A statement of a block.
    Block,
    /// The unbraced statement of an `if`.
    Arm,
    /// In an `if` condition: `at` is the `if`, `end` the byte after the condition, and this
    /// is the end of the statement it guards.
    Cond(u32),
}

impl Node {
    const fn new(kind: Kind, at: usize, end: usize) -> Self {
        #[allow(clippy::cast_possible_truncation, reason = "a function's text")]
        Self {
            uses: 0,
            def: 0,
            may: 0,
            soft: 0,
            res: 0,
            frame: Some(0),
            kind,
            falls: true,
            targets: Vec::new(),
            at: at as u32,
            end: end as u32,
            place: Place::Block,
        }
    }
}

/// A `ctx->...` to spell as the local: position, length, register.
pub type Edit = (u32, u32, u32);

#[derive(Default, Debug)]
pub struct Body {
    pub nodes: Vec<Node>,
    pub edits: Vec<Edit>,
    /// GPRs with a `_cs_N = ctx->gpr[N]` snapshot, and FPRs with one this pass adds.
    pub snapped: u64,
    /// Stores to and loads from the stack frame.
    pub slots: Vec<Slot>,
    /// Statements to replace: text range and the new text.
    pub swaps: Vec<(u32, u32, String)>,
}

/// A load or store at `r1 + off`.
#[derive(Clone, Copy, Debug)]
pub struct Slot {
    pub off: i64,
    pub size: u8,
    pub kind: SlotKind,
    /// The first event of the statement.
    pub node: u32,
    pub at: u32,
    pub end: u32,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum SlotKind {
    /// A callee-saved FPR stored whole.
    Save(u32),
    /// The same, loaded back.
    Load(u32),
    /// Any other store.
    Store,
    /// Its address in a register.
    Address,
}

struct P<'a> {
    s: &'a [u8],
    out: Body,
    labels: HashMap<&'a [u8], u32>,
    /// `(node, target slot, label)` to resolve at the end.
    fixups: Vec<(usize, &'a [u8])>,
    pending_tail: Option<Kind>,
    /// Vector registers a `d` pointer of the current block writes.
    dst: Vec<u32>,
    depth: usize,
}

/// The CFG of BODY (the text between a function's braces), or `None` for a body with a
/// construct this does not know.
#[must_use]
pub fn parse(body: &str) -> Option<Body> {
    let mut p = P {
        s: body.as_bytes(),
        out: Body::default(),
        labels: HashMap::new(),
        fixups: Vec::new(),
        pending_tail: None,
        dst: Vec::new(),
        depth: 0,
    };
    let mut at = 0;
    loop {
        at = p.skip(at)?;
        if at >= p.s.len() {
            break;
        }
        at = p.stmt(at, false)?;
    }
    if p.pending_tail.is_some() {
        return None;
    }
    // Running off the end returns.
    let n = p.s.len();
    p.out.nodes.push(Node {
        falls: false,
        ..Node::new(Kind::Exit, n, n)
    });
    for (node, label) in std::mem::take(&mut p.fixups) {
        let t = *p.labels.get(label)?;
        p.out.nodes[node].targets.push(t);
    }
    snapshot_fprs(&mut p.out);
    Some(p.out)
}

/// Whether what follows a register updates it in place.
fn assigns_op(rest: &[u8]) -> bool {
    let r = rest.trim_ascii_start();
    r.starts_with(b"++")
        || r.starts_with(b"--")
        || r.starts_with(b"<<=")
        || r.starts_with(b">>=")
        || (r.get(1) == Some(&b'=') && b"+-*/%&|^".contains(&r[0]))
}

fn ident(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

/// `N` in a `ctx->REG[N]` whose text after the bracket starts at S.
fn index(s: &[u8]) -> Option<(u32, usize)> {
    let n = s.iter().take_while(|b| b.is_ascii_digit()).count();
    if n == 0 || n > 2 || s.get(n) != Some(&b']') {
        return None;
    }
    let v = std::str::from_utf8(&s[..n]).ok()?.parse().ok()?;
    (v < 32).then_some((v, n + 1))
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Tok {
    /// A register, or a whole CR or XER word (`CR0`, `XCA`).
    Reg(u32),
    /// `ctx->gpr[expr]`.
    AnyGpr,
    /// A whole register file (`ctx->gpr`).
    Whole,
    /// Another field, left in the context.
    Other,
    Bare,
}

impl<'a> P<'a> {
    fn at(&self, i: usize, t: &[u8]) -> bool {
        self.s[i.min(self.s.len())..].starts_with(t)
    }

    /// Past white space and comments.
    fn skip(&self, mut i: usize) -> Option<usize> {
        loop {
            while self.s.get(i).is_some_and(u8::is_ascii_whitespace) {
                i += 1;
            }
            if self.at(i, b"/*") {
                i += 2 + self.s[i + 2..].windows(2).position(|w| w == b"*/")? + 2;
            } else if self.at(i, b"//") {
                i += self.s[i..].iter().position(|&b| b == b'\n')?;
            } else {
                return Some(i);
            }
        }
    }

    /// The byte after the `)` that closes the `(` at I.
    fn close(&self, i: usize) -> Option<usize> {
        let mut d = 0usize;
        for (k, &b) in self.s[i..].iter().enumerate() {
            match b {
                b'(' => d += 1,
                b')' => {
                    d -= 1;
                    if d == 0 {
                        return Some(i + k + 1);
                    }
                }
                b'"' => return None,
                _ => {}
            }
        }
        None
    }

    /// The byte after the `;` that ends the statement at I.
    fn semi(&self, i: usize) -> Option<usize> {
        let (mut d, mut quoted) = (0i32, false);
        for (k, &b) in self.s[i..].iter().enumerate() {
            match b {
                b'"' => quoted = !quoted,
                _ if quoted => {}
                b'(' | b'{' | b'[' => d += 1,
                b')' | b'}' | b']' => {
                    d -= 1;
                    if d < 0 {
                        return None;
                    }
                }
                b';' if d == 0 => return Some(i + k + 1),
                b'\n' if d == 0 => return None,
                _ => {}
            }
        }
        None
    }

    fn label_at(&self, i: usize) -> Option<(&'a [u8], usize)> {
        let n = self.s[i..].iter().take_while(|b| ident(**b)).count();
        (n > 0).then(|| (&self.s[i..i + n], i + n))
    }

    #[allow(clippy::cast_possible_truncation, reason = "a function's node count")]
    const fn next(&self) -> u32 {
        self.out.nodes.len() as u32
    }

    /// Parses the statement at I and returns the byte after it.
    fn stmt(&mut self, i: usize, arm: bool) -> Option<usize> {
        let i = self.skip(i)?;
        match *self.s.get(i)? {
            b'{' => {
                if self.depth == 0 {
                    self.fpr_slot(i);
                }
                self.depth += 1;
                let outer = std::mem::take(&mut self.dst);
                let mut k = i + 1;
                loop {
                    k = self.skip(k)?;
                    if self.at(k, b"}") {
                        break;
                    }
                    k = self.stmt(k, false)?;
                }
                self.depth -= 1;
                let mine = std::mem::replace(&mut self.dst, outer);
                if !mine.is_empty() {
                    let mut n = Node::new(Kind::Plain, i, k);
                    for r in mine {
                        if writes_all_of_d(&self.s[i..k]) {
                            n.def |= bit(r);
                        } else {
                            n.uses |= bit(r);
                            n.may |= bit(r);
                        }
                    }
                    self.out.nodes.push(n);
                }
                return Some(k + 1);
            }
            b';' => return Some(i + 1),
            b'#' | b'}' => return None,
            _ => {}
        }
        if self.at(i, b"PPU_MM_SNAP") {
            return Some(i + 11);
        }
        if self.at(i, b"loc_") {
            let (l, e) = self.label_at(i)?;
            if self.at(e, b":") {
                let here = self.next();
                self.labels.insert(l, here);
                return Some(e + 1);
            }
        }
        let (word, after) = self.label_at(i).unwrap_or((b"", i));
        match word {
            b"else" | b"while" | b"do" | b"setjmp" | b"extern" | b"static" | b"case"
            | b"default" | b"struct" => None,
            b"return" => {
                if !self.at(after, b";") {
                    return None;
                }
                let kind = self.pending_tail.take().unwrap_or(Kind::Exit);
                self.out.nodes.push(Node {
                    falls: false,
                    place: if arm { Place::Arm } else { Place::Block },
                    ..Node::new(kind, i, after + 1)
                });
                Some(after + 1)
            }
            b"goto" => {
                let (l, e) = self.label_at(self.skip(after)?)?;
                if !self.at(e, b";") {
                    return None;
                }
                self.fixups.push((self.out.nodes.len(), l));
                self.out.nodes.push(Node {
                    falls: false,
                    ..Node::new(Kind::Plain, i, e + 1)
                });
                Some(e + 1)
            }
            b"if" => {
                let open = self.skip(after)?;
                let close = self.close(open)?;
                let first = self.out.nodes.len();
                self.expr(open, close, i, close, Place::Cond(0))?;
                // The condition is at least one node, to branch from.
                let last = self.out.nodes.len();
                self.out.nodes.push(Node::new(Kind::Plain, i, close));
                let e = self.stmt(close, true)?;
                let next = self.next();
                self.out.nodes[last].targets.push(next);
                #[allow(clippy::cast_possible_truncation, reason = "a function's text")]
                for n in &mut self.out.nodes[first..last] {
                    if n.place == Place::Cond(0) {
                        n.place = Place::Cond(e as u32);
                    }
                }
                let after_if = self.skip(e)?;
                (!self.at(after_if, b"else")).then_some(e)
            }
            b"switch" => {
                let open = self.skip(after)?;
                let close = self.close(open)?;
                self.expr(open, close, i, close, Place::Block)?;
                let sw = self.out.nodes.len();
                self.out.nodes.push(Node::new(Kind::Plain, i, close));
                let mut k = self.skip(close)?;
                if !self.at(k, b"{") {
                    return None;
                }
                k += 1;
                let mut default = false;
                loop {
                    k = self.skip(k)?;
                    if self.at(k, b"}") {
                        break;
                    }
                    if self.at(k, b"case ") {
                        k += self.s[k..].iter().position(|&b| b == b':')? + 1;
                        k = self.skip(k)?;
                        if !self.at(k, b"goto ") || default {
                            return None;
                        }
                        let (l, e) = self.label_at(k + 5)?;
                        self.fixups.push((sw, l));
                        k = e + 1;
                    } else if self.at(k, b"default:") {
                        default = true;
                        k += 8;
                    } else {
                        k = self.stmt(k, false)?;
                    }
                }
                default.then_some(k + 1)
            }
            b"for" => {
                let head = self.close(self.skip(after)?)?;
                let k = self.skip(head)?;
                let e = if self.at(k, b"{") {
                    let mut d = 0i32;
                    let n = self.s[k..].iter().position(|&b| {
                        d += i32::from(b == b'{') - i32::from(b == b'}');
                        d == 0
                    })?;
                    k + n + 1
                } else {
                    self.semi(k)?
                };
                self.for_loop(i, e)?;
                Some(e)
            }
            _ => {
                let e = self.semi(i)?;
                self.simple(i, e, arm)
            }
        }
    }

    /// The `ctx` tokens in `[i, e)`: position, the byte after, and what they name.
    fn tokens(&self, i: usize, e: usize) -> Vec<(usize, usize, Tok)> {
        let mut out = Vec::new();
        let mut k = i;
        while k + 3 <= e {
            let Some(p) = self.s[k..e].windows(3).position(|w| w == b"ctx") else {
                break;
            };
            let at = k + p;
            k = at + 3;
            if at > 0 && ident(self.s[at - 1]) || self.s.get(k).is_some_and(|b| ident(*b)) {
                continue;
            }
            if !self.at(k, b"->") {
                out.push((at, k, Tok::Bare));
                continue;
            }
            let f = k + 2;
            let mut found = (f, Tok::Other);
            for name in [&b"gpr"[..], b"fpr", b"vr"] {
                let after = f + name.len();
                if self.at(f, name) && !self.s.get(after).is_some_and(|b| ident(*b) || *b == b'[') {
                    found = (after, Tok::Whole);
                }
            }
            for (name, base) in [(&b"gpr["[..], 0), (b"fpr[", FPR), (b"vr[", VR)] {
                if self.at(f, name) {
                    let n = f + name.len();
                    found = match index(&self.s[n..]) {
                        Some((v, len)) => (n + len, Tok::Reg(base + v)),
                        None if base == 0 => (n, Tok::AnyGpr),
                        None => (n, Tok::Bare),
                    };
                }
            }
            for (name, r) in [(&b"cr"[..], CR0), (b"lr", LR), (b"ctr", CTR), (b"xer", XCA)] {
                if self.at(f, name) && !self.s.get(f + name.len()).is_some_and(|b| ident(*b)) {
                    found = (f + name.len(), Tok::Reg(r));
                }
            }
            k = found.0;
            out.push((at, found.0, found.1));
        }
        out
    }

    #[allow(clippy::cast_possible_truncation, reason = "a function's text")]
    fn edit(&mut self, at: usize, end: usize, r: u32) {
        self.out.edits.push((at as u32, (end - at) as u32, r));
    }

    /// The name of the call whose argument list holds the byte at I, casts skipped.
    fn callee_of(&self, i: usize, from: usize) -> &'a [u8] {
        let (mut d, mut k) = (0i32, i);
        while k > from {
            k -= 1;
            match self.s[k] {
                b')' => d += 1,
                b'(' if d > 0 => d -= 1,
                b'(' => {
                    let b = self.s[from..k].iter().rposition(|b| !ident(*b));
                    let start = b.map_or(from, |b| from + b + 1);
                    if start < k {
                        return &self.s[start..k];
                    }
                }
                _ => {}
            }
        }
        b""
    }

    /// Reads and calls in the expression `[i, e)`, as nodes covering `[at, end)`.
    fn expr(&mut self, i: usize, e: usize, at: usize, end: usize, place: Place) -> Option<()> {
        let mut n = Node::new(Kind::Plain, at, end);
        let mut call = None;
        for (a, b, tok) in self.tokens(i, e) {
            match tok {
                Tok::Reg(CR0) => {
                    n.uses |= cr_mask(super::super::crfuse::cr_uses(self.text(i, e)?).0);
                    self.edit(a, b, CR0);
                }
                Tok::Reg(XCA) => {
                    n.uses |= XERS;
                    self.edit(a, b, XCA);
                }
                Tok::Reg(r) => {
                    n.uses |= bit(r);
                    if a >= 2 && (&self.s[a - 2..a] == b"--" || &self.s[a - 2..a] == b"++") {
                        n.def |= bit(r);
                    }
                    self.edit(a, b, r);
                }
                Tok::AnyGpr | Tok::Whole => return None,
                Tok::Other => {}
                Tok::Bare => match self.classify(a, i)? {
                    None => n.uses |= self.so(a, b),
                    c if call.is_some() && call != c => return None,
                    c => call = c,
                },
            }
        }
        // What the condition reads after the call would come from the locals, not from what
        // the call left in the context.
        if !self.reads_first(i, e, false) || (n.def != 0 && self.first_call(i, e).is_some()) {
            return None;
        }
        self.out.nodes.push(n);
        if call.is_none() && self.calls_out(i, e) {
            call = Some(Callee::Opaque);
        }
        if let Some(c) = call {
            self.out.nodes.push(Node {
                place,
                ..Node::new(Kind::Call(c), at, end)
            });
        }
        Some(())
    }

    /// Whether `[i, e)` calls anything but the lifter's own helpers. Such a function may look
    /// at the context through the thread's `g_active_ctx`, change it, or not come back (a
    /// hook's host `longjmp` after the guest's has restored its registers).
    fn calls_out(&self, i: usize, e: usize) -> bool {
        self.first_call(i, e).is_some()
    }

    /// Whether every register in `[i, e)` is read before the call there returns: ahead of it
    /// or in its arguments, or (`assigned`) is what the statement assigns.
    fn reads_first(&self, i: usize, e: usize, assigned: bool) -> bool {
        let Some(open) = self.first_call(i, e) else {
            return true;
        };
        let Some(close) = self.close(open).filter(|c| *c <= e) else {
            return false;
        };
        self.first_call(close, e).is_none()
            && self
                .tokens(i, e)
                .iter()
                .all(|&(a, _, t)| !matches!(t, Tok::Reg(_)) || a < close || (assigned && a == i))
    }

    /// The `(` of the first such call in `[i, e)`.
    fn first_call(&self, i: usize, e: usize) -> Option<usize> {
        const HELPERS: [&[u8]; 8] = [
            b"vm_",
            b"ppu_",
            b"ppc_",
            b"vmx_",
            b"PPU_",
            b"VM_RAW",
            b"__builtin_",
            b"mem",
        ];
        const NAMES: [&[u8]; 14] = [
            b"sizeof",
            b"alignas",
            b"void",
            b"sqrt",
            b"sqrtf",
            b"fabs",
            b"fabsf",
            b"floor",
            b"ceil",
            b"trunc",
            b"if",
            b"for",
            b"return",
            b"DRAIN_TRAMPOLINE",
        ];
        (i..e).filter(|&k| self.s[k] == b'(').find(|&k| {
            let from = self.s[i..k]
                .iter()
                .rposition(|b| !ident(*b))
                .map_or(i, |p| i + p + 1);
            let name = &self.s[from..k];
            !name.is_empty()
                && !name[0].is_ascii_digit()
                && !NAMES.contains(&name)
                && !HELPERS.iter().any(|h| name.starts_with(h))
        })
    }

    /// `PPU_SO(ctx)` reads the summary-overflow bit from the local.
    fn so(&mut self, a: usize, b: usize) -> Mask {
        if a >= 7 && &self.s[a - 7..a] == b"PPU_SO(" {
            self.edit(a - 7, b + 1, XSO);
            bit(XSO)
        } else {
            0
        }
    }

    fn text(&self, i: usize, e: usize) -> Option<&'a str> {
        std::str::from_utf8(&self.s[i..e]).ok()
    }

    /// What a bare `ctx` argument at A is passed to: `Some(None)` for a helper that touches no
    /// promoted register.
    #[allow(
        clippy::option_option,
        reason = "unknown construct, no call, or a call"
    )]
    fn classify(&self, a: usize, from: usize) -> Option<Option<Callee>> {
        let name = self.callee_of(a, from);
        Some(match name {
            b"PPU_SO" | b"sizeof" | b"ppu_resv_publish" | b"ppu_mtfsf" | b"ppu_mtfsb"
            | b"ppu_mcrfs" | b"DRAIN_TRAMPOLINE" => None,
            b"ps3_indirect_call" | b"ps3_indirect_call_to" => Some(Callee::Indirect),
            b"lv2_syscall" | b"ps3_hle_call" => Some(Callee::Abi),
            b"PPU_CTX_CHANGED" | b"setjmp" | b"" => return None,
            _ if name.starts_with(b"aph_ppu_") => Some(Callee::Abi),
            _ => {
                if let Some(h) = name.strip_prefix(b"func_") {
                    let h = std::str::from_utf8(h).ok()?;
                    Some(Callee::Direct(u32::from_str_radix(h, 16).ok()?))
                } else {
                    Some(Callee::Opaque)
                }
            }
        })
    }

    /// An expression statement or declaration `[i, e)`.
    #[allow(clippy::too_many_lines, reason = "one statement's cases, in order")]
    fn simple(&mut self, i: usize, e: usize, arm: bool) -> Option<usize> {
        let toks = self.tokens(i, e);
        if self.at(i, b"g_trampoline_fn = ") {
            let t = self.text(i, e)?;
            let h = t.split_once(")func_")?.1.strip_suffix(';')?;
            self.pending_tail = Some(Kind::Tail(u32::from_str_radix(h, 16).ok()?));
            return Some(e);
        }
        if self.at(i, b"DRAIN_TRAMPOLINE") {
            // Not after a call this parser took it with.
            return None;
        }
        let out = self.calls_out(i, e);
        if toks.is_empty() && !out {
            return Some(e);
        }
        let mut n = Node::new(Kind::Plain, i, e);
        let mut post = Node::new(Kind::Plain, i, e);
        let mut call = None;
        let mut compound = false;
        let line = self.text(i, e)?;
        if toks.iter().any(|t| t.2 == Tok::Reg(1)) {
            self.stack_use(line, i, e);
        }
        for (k, &(a, b, tok)) in toks.iter().enumerate() {
            let rest = &self.s[b..e];
            let r = match tok {
                Tok::Reg(r) => r,
                Tok::AnyGpr | Tok::Whole => return None,
                Tok::Other => continue,
                Tok::Bare => {
                    match self.classify(a, i)? {
                        None => n.uses |= self.so(a, b),
                        c if call.is_some() && call != c => return None,
                        c => call = c,
                    }
                    continue;
                }
            };
            self.edit(a, b, r);
            let assigns = a == i && rest.starts_with(b" = ");
            if r == CR0 {
                if k > 0 && toks[..k].iter().any(|t| t.2 == Tok::Reg(CR0)) {
                    continue; // the statement's CR text is classified once, at its first use
                }
                let (reads, _) = super::super::crfuse::cr_uses(line);
                n.uses |= cr_mask(reads);
                if assigns {
                    let (def, part) = cr_write(&line[b - i + 3..]);
                    post.def |= def;
                    post.may |= part;
                    n.uses |= part;
                } else if line.contains("ctx->cr = ") || assigns_op(rest) {
                    return None;
                }
                continue;
            }
            if r == XCA {
                if assigns_op(rest) {
                    return None;
                }
                if assigns {
                    match xer_write(&rest[3..]) {
                        Some(m) => post.def |= m,
                        None => {
                            // The whole word, or a part this doesn't know: then what the
                            // right side keeps of it is read.
                            post.def |= XERS;
                            if line[b - i..].contains("ctx->xer") {
                                n.uses |= XERS;
                            }
                        }
                    }
                } else if a > 0 && self.s[a - 1] == b'&' && line.contains("ppc_sra") {
                    post.def |= bit(XCA);
                } else if a >= 7 && &self.s[a - 7..a] == b"xer = (" && rest.starts_with(b" & ~") {
                    // The read half of a read-modify-write keeps the other bits.
                } else if rest.starts_with(b" >> 29) & 1") {
                    n.uses |= bit(XCA);
                } else {
                    n.uses |= XERS;
                }
                continue;
            }
            let m = bit(r);
            if r == 1 && a == i {
                post.frame = frame_step(line);
            }
            if assigns {
                post.def |= m;
                if r < 32 && line[b - i + 3..] == format!("_cs_{r};") {
                    post.res |= 1 << r;
                }
                continue;
            }
            if a == i
                && [" += ", " -= ", " |= ", " &= ", " ^= "]
                    .iter()
                    .any(|o| rest.starts_with(o.as_bytes()))
            {
                n.uses |= m;
                post.def |= m;
                compound = true;
                continue;
            }
            if a >= 2 && (&self.s[a - 2..a] == b"--" || &self.s[a - 2..a] == b"++") {
                n.uses |= m;
                post.def |= m;
                continue;
            }
            if a == 0 || self.s[a - 1] != b'&' {
                // A plain read; `ctx->vr[N].x[i] = ...` would be a partial write.
                n.uses |= m;
                if a == i {
                    post.may |= m;
                }
                if (14..32).contains(&r) && toks.len() <= 2 && is_save(line, r) {
                    n.uses &= !m;
                    n.soft |= 1 << r;
                    if line.starts_with("uint64_t _cs_") {
                        self.out.snapped |= 1 << r;
                    }
                }
                continue;
            }
            match self.address(i, a, b, e, r) {
                Taken::Reads => n.uses |= m,
                Taken::Writes => post.def |= m,
                Taken::Pointer => self.dst.push(r),
                Taken::Both => {
                    n.uses |= m;
                    post.may |= m;
                }
            }
        }
        // A register both saved and otherwise read is read.
        #[allow(clippy::cast_possible_truncation, reason = "the GPR bits")]
        {
            n.soft &= !(n.uses as u64);
        }
        self.out.nodes.push(n);
        // One statement that calls and also reads a register afterwards, or updates one in
        // place, needs an order the nodes don't have.
        if self.first_call(i, e).is_some()
            && (!self.reads_first(i, e, true) || post.may != 0 || compound)
        {
            return None;
        }
        // A stack pointer change is written through right after the statement.
        if arm && post.def & bit(1) != 0 {
            return None;
        }
        if call.is_none() && out {
            call = Some(Callee::Opaque);
        }
        let mut end = e;
        if let Some(c) = call {
            // The call's drain is part of it; so is a `return;` right after an indirect one,
            // which makes it a jump that may land back in this function.
            let k = self.skip(end)?;
            if self.at(k, b"DRAIN_TRAMPOLINE(ctx);") {
                end = k + 22;
            }
            let k = self.skip(end)?;
            let c = if c == Callee::Indirect && self.at(k, b"return;") {
                Callee::Opaque
            } else {
                c
            };
            if arm && end != e {
                return None;
            }
            self.out.nodes.push(Node {
                place: if arm { Place::Arm } else { Place::Block },
                ..Node::new(Kind::Call(c), i, end)
            });
        }
        // What the statement assigns comes after the call it makes, reloads included.
        if post.def | post.may != 0 || post.res != 0 {
            self.out.nodes.push(post);
        }
        Some(end)
    }

    #[allow(clippy::cast_possible_truncation, reason = "a function's text")]
    fn slot(&mut self, off: i64, size: u8, kind: SlotKind, at: usize, end: usize) {
        let node = self.next();
        self.out.slots.push(Slot {
            off,
            size,
            kind,
            node,
            at: at as u32,
            end: end as u32,
        });
    }

    /// Records a callee-saved FPR's save or restore, `{ ... }` at I on one line.
    fn fpr_slot(&mut self, i: usize) {
        let e = self.s[i..]
            .iter()
            .position(|&b| b == b'\n')
            .map_or(self.s.len(), |n| i + n);
        let Some(line) = self.text(i, e) else { return };
        let parsed = line
            .strip_prefix("{ uint64_t tmp; memcpy(&tmp, &ctx->fpr[")
            .and_then(|l| {
                let (r, l) = l.split_once("], 8); vm_write64(ctx->gpr[1] + ")?;
                let (o, l) = l.split_once(", tmp); }")?;
                Some((r, o, l, true))
            })
            .or_else(|| {
                let l = line.strip_prefix("{ uint64_t tmp = vm_read64(ctx->gpr[1] + ")?;
                let (o, l) = l.split_once("); memcpy(&ctx->fpr[")?;
                let (r, l) = l.split_once("], &tmp, 8); }")?;
                Some((r, o, l, false))
            });
        let Some((r, o, rest, save)) = parsed else {
            return;
        };
        if let (Ok(r @ 14..32), Some(o)) = (r.parse::<u32>(), offset(o)) {
            let kind = if save {
                SlotKind::Save(FPR + r)
            } else {
                SlotKind::Load(FPR + r)
            };
            self.slot(o, 8, kind, i, i + line.len() - rest.len());
        }
    }

    /// Records a scalar store at `r1 + off`, or an address into the frame put in a register.
    fn stack_use(&mut self, line: &str, i: usize, e: usize) {
        if let Some((n, l)) = line
            .strip_prefix("vm_write")
            .and_then(|l| l.split_once("(ctx->gpr[1] + "))
            && let (Ok(bits), Some(o)) = (
                n.parse::<u8>(),
                l.split_once(',').and_then(|(o, _)| offset(o)),
            )
        {
            self.slot(o, bits / 8, SlotKind::Store, i, e);
        } else if let Some((d, l)) = line.split_once(" = ctx->gpr[1] + (int64_t)(")
            && d != "ctx->gpr[1]"
            && let Some(o) = l.split_once(')').and_then(|(o, _)| offset(o))
        {
            self.slot(o, 8, SlotKind::Address, i, e);
        }
    }

    /// What `&ctx->REG` at A is for, in the statement at I.
    fn address(&self, i: usize, a: usize, b: usize, e: usize, r: u32) -> Taken {
        let before = &self.s[i..a - 1];
        let rest = &self.s[b..e];
        let full: &[u8] = if r >= VR { b", 16)" } else { b", 8)" };
        let sized = || {
            let stop = rest.iter().position(|&c| c == b';').unwrap_or(rest.len());
            rest[..stop].ends_with(full) || rest[..stop].windows(full.len()).any(|w| w == full)
        };
        if before.ends_with(b"memcpy(") || before.ends_with(b"memset(") {
            return if sized() { Taken::Writes } else { Taken::Both };
        }
        if before.ends_with(b"ppu_vld(") {
            return if sized() { Taken::Writes } else { Taken::Both };
        }
        if before.ends_with(b"ppu_vperm_bytes(")
            || before.ends_with(b"ppu_vstu4(")
            || before.ends_with(b"ppu_vstf4(")
        {
            return Taken::Writes;
        }
        if before.last() == Some(&b'(') {
            let name = before[..before.len() - 1]
                .iter()
                .rposition(|c| !ident(*c))
                .map_or(0, |p| p + 1);
            if before[name..].starts_with(b"vmx_") {
                return Taken::Writes;
            }
        }
        let name = self.callee_of(a - 1, i);
        if name.starts_with(b"vmx_")
            || name == b"memcpy"
            || name == b"ppu_vst"
            || name == b"ppu_vperm_bytes"
        {
            return Taken::Reads;
        }
        // `T* d = (T*)&ctx->vr[N];` is the destination, every other pointer a source.
        let Ok(before) = std::str::from_utf8(before) else {
            return Taken::Both;
        };
        if before.starts_with("const ") || before.contains(" val") || before.contains(" v=") {
            return Taken::Reads;
        }
        if let Some((decl, _)) = before.split_once('=') {
            return match decl.trim_end().rsplit(['*', ' ']).next() {
                Some("d") => Taken::Pointer,
                Some("a" | "b" | "c" | "s") => Taken::Reads,
                _ => Taken::Both,
            };
        }
        Taken::Both
    }

    /// A `for` loop `[i, e)`, as one event.
    fn for_loop(&mut self, i: usize, e: usize) -> Option<()> {
        let line = self.text(i, e)?;
        if self.calls_out(i, e) {
            return None;
        }
        let mut n = Node::new(Kind::Plain, i, e);
        let mut any = None;
        for (a, b, tok) in self.tokens(i, e) {
            match tok {
                Tok::AnyGpr => {
                    let close = b + self.s[b..e].iter().position(|&c| c == b']')? + 1;
                    let w = [&b" = "[..], b" |= ", b" &= "]
                        .iter()
                        .any(|o| self.s[close..].starts_with(o));
                    any = Some(any.unwrap_or(false) | w);
                }
                Tok::Reg(r) if (VR..CR0).contains(&r) => {
                    self.edit(a, b, r);
                    if self.s[b..].starts_with(b")[i] = ") && line.contains("i = 0; i < 16; i++") {
                        n.def |= bit(r);
                    } else {
                        n.uses |= bit(r);
                        n.may |= bit(r);
                    }
                }
                Tok::Reg(r)
                    if r < VR && !self.s[b..].starts_with(b" = ") && !assigns_op(&self.s[b..]) =>
                {
                    self.edit(a, b, r);
                    n.uses |= bit(r);
                }
                Tok::Other => {}
                _ => return None,
            }
        }
        if n.uses & n.def != 0 {
            n.def &= !n.uses;
        }
        if let Some(w) = any {
            // Its named GPRs would be read from the locals, its indexed ones from the context.
            if (n.uses | n.def | n.may) & GPRS != 0 {
                return None;
            }
            self.out.nodes.push(n);
            n = Node::new(Kind::Call(Callee::AnyGpr(w)), i, e);
        }
        self.out.nodes.push(n);
        Some(())
    }
}

enum Taken {
    Reads,
    Writes,
    Pointer,
    Both,
}

/// `uint64_t _cs_N = ctx->gpr[N];` or `vm_write64(ctx->gpr[1] + OFF, ctx->gpr[N]);`.
pub fn is_save(line: &str, r: u32) -> bool {
    if line == format!("uint64_t _cs_{r} = ctx->gpr[{r}];") {
        return true;
    }
    line.strip_prefix("vm_write64(ctx->gpr[1] + ")
        .and_then(|l| l.strip_suffix(&format!(", ctx->gpr[{r}]);")))
        .is_some_and(|o| o.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-'))
}

/// Gives the callee-saved FPRs what the lifter gives the GPRs: an entry snapshot in place of
/// the reload from the stack. A register qualifies when its slot is stored once, before the
/// register changes, nothing else touches the slot, and r1 is known at the save and at every
/// reload.
fn snapshot_fprs(b: &mut Body) {
    if !b.slots.iter().any(|s| matches!(s.kind, SlotKind::Load(_))) {
        return;
    }
    let sp = super::frame_at(&b.nodes, |_| false);
    let place = |s: &Slot| {
        sp[s.node as usize]
            .filter(|d| *d != i64::MIN)
            .map(|d| d + s.off)
    };
    for r in FPR + 14..FPR + 32 {
        let of = |k: SlotKind| b.slots.iter().filter(move |s| s.kind == k).copied();
        let mut saves = of(SlotKind::Save(r));
        let (Some(save), None) = (saves.next(), saves.next()) else {
            continue;
        };
        let Some(at) = place(&save) else { continue };
        let loads: Vec<Slot> = of(SlotKind::Load(r)).collect();
        let first = save.node as usize;
        // The save reads the entry value: nothing before it in the text, or that can jump
        // back above it, writes the register.
        let straight = b.nodes[..first].iter().all(|n| {
            n.kind == Kind::Plain
                && n.falls
                && n.targets.is_empty()
                && (n.def | n.may) & bit(r) == 0
        }) && b
            .nodes
            .iter()
            .all(|n| n.targets.iter().all(|&t| t > save.node));
        let clash = b.slots.iter().any(|s| {
            let other = s.at != save.at
                && !matches!(s.kind, SlotKind::Load(_))
                && !(save.at..save.end).contains(&s.at);
            other && place(s).is_none_or(|p| p < at + 8 && at < p + i64::from(s.size))
        });
        if loads.is_empty() || !straight || clash || loads.iter().any(|l| place(l) != Some(at)) {
            continue;
        }
        let n = r - FPR;
        b.snapped |= 1 << r;
        for x in &mut b.nodes[first..] {
            if x.at >= save.end {
                break;
            }
            if x.uses & bit(r) != 0 {
                x.uses &= !bit(r);
                x.soft |= 1 << r;
            }
        }
        for l in loads {
            for x in &mut b.nodes[l.node as usize..] {
                if x.at >= l.end {
                    break;
                }
                if x.def & bit(r) != 0 {
                    x.res |= 1 << r;
                }
            }
            b.edits.retain(|e| !(l.at..l.end).contains(&e.0));
            b.swaps.push((l.at, l.end, format!("f{n}_ = _cf_{n};")));
        }
    }
}

/// N in `ctx->gpr[1] += N;` or `ctx->gpr[1] = ctx->gpr[1] + (int64_t)(N);`.
fn frame_step(line: &str) -> Option<i64> {
    let n = line
        .strip_prefix("ctx->gpr[1] += ")
        .and_then(|l| l.strip_suffix(';'))
        .or_else(|| {
            line.strip_prefix("ctx->gpr[1] = ctx->gpr[1] + (int64_t)(")
                .and_then(|l| l.strip_suffix(");"))
        })?;
    offset(n)
}

/// A decimal or `0x` integer with an optional sign.
pub fn offset(n: &str) -> Option<i64> {
    let (neg, n) = n.strip_prefix('-').map_or((false, n), |n| (true, n));
    let v = n.strip_prefix("0x").map_or_else(
        || n.parse::<i64>().ok(),
        |h| i64::from_str_radix(h, 16).ok(),
    )?;
    Some(if neg { -v } else { v })
}

/// Whether a block writes all 16 bytes through its `d` pointer.
fn writes_all_of_d(block: &[u8]) -> bool {
    let has = |t: &str| block.windows(t.len()).any(|w| w == t.as_bytes());
    let loops = |n: u32| {
        has(&format!("for (int i = 0; i < {n}; i++) d[i] ="))
            || has(&format!("for(int i=0;i<{n};i++) d[i]="))
    };
    let elements = |n: u32| (0..n).all(|k| has(&format!("d[{k}]=")) || has(&format!("d[{k}] =")));
    if has("memcpy(d, t, 16)") {
        return true;
    }
    if has("uint64_t* d") {
        return loops(2) || elements(2);
    }
    if has("uint32_t* d") {
        return loops(4) || elements(4);
    }
    if has("uint16_t* d") {
        return loops(8) || elements(8);
    }
    has("uint8_t* d") && (loops(16) || elements(16))
}

/// The CR pseudo-registers a word mask touches.
pub fn cr_mask(bits: u32) -> Mask {
    (0..8)
        .filter(|f| bits & (0xF000_0000 >> (4 * f)) != 0)
        .fold(0, |m, f| m | bit(CR0 + f))
}

/// The CR fields `ctx->cr = RHS` writes whole, and those it writes in part.
fn cr_write(rhs: &str) -> (Mask, Mask) {
    let hex = |t: &str| {
        let t = t.strip_prefix("0x")?;
        let n = t.bytes().take_while(u8::is_ascii_hexdigit).count();
        u32::from_str_radix(&t[..n], 16).ok()
    };
    let num = |t: &str| {
        let n = t.bytes().take_while(u8::is_ascii_digit).count();
        t[..n].parse::<u32>().ok()
    };
    let Some(r) = rhs.strip_prefix("(ctx->cr & ") else {
        return (0, CRS);
    };
    let keep = if let Some(t) = r.strip_prefix("~(0xFu << ") {
        num(t).filter(|n| *n < 32).map(|n| !(0xFu32 << n))
    } else if let Some(t) = r.strip_prefix("~(1u << (31 - ") {
        num(t).filter(|n| *n < 32).map(|n| !(1u32 << (31 - n)))
    } else if let Some(t) = r.strip_prefix('~') {
        hex(t).map(|m| !m)
    } else {
        hex(r)
    };
    let Some(keep) = keep else {
        return (0, CRS);
    };
    let (mut whole, mut part) = (0, 0);
    for f in 0..8 {
        match (!keep) & (0xF000_0000 >> (4 * f)) {
            0 => {}
            m if m == 0xF000_0000 >> (4 * f) => whole |= bit(CR0 + f),
            _ => part |= bit(CR0 + f),
        }
    }
    (whole, part)
}

/// The XER part `ctx->xer = (ctx->xer & ~MASK) | ...` replaces.
fn xer_write(rhs: &[u8]) -> Option<Mask> {
    let r = rhs.strip_prefix(b"(ctx->xer & ~")?;
    if r.starts_with(b"(1u << 29))") {
        Some(bit(XCA))
    } else if r.starts_with(b"0xC0000000u)") {
        Some(bit(XSO))
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Statements whose order or effect the events can't express leave the function as lifted.
    #[test]
    fn refuses_what_it_cannot_model() {
        for line in [
            "memcpy(&ctx->gpr[3], hook(ctx), 4);",
            "ctx->cr = host_cr();",
            "if (hook(ctx) && ctx->gpr[3] == 0) ctx->gpr[4] = 5;",
            "if (--ctx->ctr != 0 && hook(ctx)) return;",
            "ctx->gpr[3] += hook(ctx);",
            "ctx->gpr[3] = hook(ctx) + ctx->gpr[4];",
            "ctx->gpr[3] = hook(ctx) + other(ctx);",
            "ctx->cr |= 0x00200000u;",
            "ctx->xer |= 0x20000000u;",
            "for (int i = 0; i < 4; i++) ctx->gpr[3] += (uint64_t)i;",
            "memcpy(saved, ctx->gpr, sizeof(ctx->gpr));",
            "{ else_like(); } else { }",
        ] {
            assert!(
                parse(&format!("        {line}\n        return;\n")).is_none(),
                "{line}"
            );
        }
    }

    #[test]
    fn takes_the_hook_shapes_ports_write() {
        for line in [
            "ctx->gpr[3] = hook((uint32_t)ctx->gpr[3]);",
            "if (hook(ctx)) return;",
            "if ((!((ctx->cr >> 2) & 1)) || !hook()) return;",
            "hook(ctx, 3);",
            "hook(buffer);",
        ] {
            assert!(
                parse(&format!("        {line}\n        return;\n")).is_some(),
                "{line}"
            );
        }
    }

    #[test]
    fn an_xer_write_of_an_unknown_part_reads_the_rest() {
        let b = parse("        ctx->xer = (ctx->xer & ~0x20000000u) | 0x20000000u;\n").unwrap();
        assert_eq!(b.nodes[0].uses, XERS);
        let b = parse("        ctx->xer = (uint32_t)ctx->gpr[4];\n").unwrap();
        assert_eq!((b.nodes[0].uses, b.nodes[1].def), (bit(4), XERS));
    }
}

//! `printf` for guest code: the format and its strings are in guest memory, the values in the
//! caller's registers and then on its stack.

use crate::hle::{Ctx, guest};

/// Longest format or string read from the guest.
const TEXT_MAX: u32 = 0x1_0000;

/// A call's arguments as 64-bit words: r3 to r10, then the parameter save area, which has a
/// doubleword for each argument from 48 bytes above the stack pointer.
pub struct Args {
    registers: [u64; 8],
    stack: u32,
    next: u32,
}

impl Args {
    /// The arguments from number `first` on, r3 being 0.
    pub fn from(ctx: &Ctx, first: u32) -> Self {
        Self {
            registers: std::array::from_fn(|i| ctx.gpr[3 + i]),
            stack: ctx.gpr[1] as u32,
            next: first,
        }
    }

    fn take(&mut self) -> u64 {
        let i = self.next;
        self.next += 1;
        self.registers
            .get(i as usize)
            .copied()
            .unwrap_or_else(|| guest::r64(self.stack.wrapping_add(48 + i * 8)))
    }
}

/// Flags, width and precision of one conversion.
#[derive(Default)]
struct Spec {
    left: bool,
    plus: bool,
    space: bool,
    alternate: bool,
    zero: bool,
    width: usize,
    precision: Option<usize>,
    /// The bits of the value the conversion takes: 8 (`hh`), 16 (`h`), 32, or 64 (`ll`).
    bits: u32,
}

/// More padding than any message has: a damaged format must not fill memory.
const FIELD_MAX: usize = 1024;

impl Spec {
    /// Pads `body`, whose sign or `0x` is `prefix`, to the width.
    fn pad(&self, out: &mut Vec<u8>, prefix: &str, body: &[u8], zeros: bool) {
        let fill = self.width.saturating_sub(prefix.len() + body.len());
        let zeros = zeros && self.zero && !self.left;
        let spaces = |out: &mut Vec<u8>, n| out.resize(out.len() + n, b' ');
        if !self.left && !zeros {
            spaces(out, fill);
        }
        out.extend(prefix.bytes());
        if zeros {
            out.resize(out.len() + fill, b'0');
        }
        out.extend(body);
        if self.left {
            spaces(out, fill);
        }
    }

    const fn sign(&self, negative: bool) -> &'static str {
        match (negative, self.plus, self.space) {
            (true, ..) => "-",
            (_, true, _) => "+",
            (.., true) => " ",
            _ => "",
        }
    }

    fn integer(&self, out: &mut Vec<u8>, conversion: u8, word: u64) {
        let (prefix, digits) = match conversion {
            b'd' | b'i' => {
                let unused = u64::BITS - self.bits;
                let v = (word << unused).cast_signed() >> unused;
                (self.sign(v < 0), v.unsigned_abs().to_string())
            }
            _ => {
                let v = word & (u64::MAX >> (u64::BITS - self.bits));
                let mark = |m| if self.alternate && v != 0 { m } else { "" };
                match conversion {
                    b'x' => (mark("0x"), format!("{v:x}")),
                    b'X' => (mark("0X"), format!("{v:X}")),
                    b'o' => (mark("0"), format!("{v:o}")),
                    _ => ("", v.to_string()),
                }
            }
        };
        let digits = match self.precision {
            Some(0) if digits == "0" => String::new(),
            Some(p) => format!("{digits:0>p$}"),
            None => digits,
        };
        self.pad(out, prefix, digits.as_bytes(), self.precision.is_none());
    }

    fn float(&self, out: &mut Vec<u8>, conversion: u8, v: f64) {
        let p = self.precision.unwrap_or(6);
        let a = v.abs();
        let mut body = if a.is_nan() {
            "nan".to_owned()
        } else if a.is_infinite() {
            "inf".to_owned()
        } else {
            match conversion.to_ascii_lowercase() {
                b'f' => format!("{a:.p$}"),
                b'e' => exponent(a, p),
                _ => shortest(a, p.max(1), self.alternate),
            }
        };
        if conversion.is_ascii_uppercase() {
            body.make_ascii_uppercase();
        }
        let sign = self.sign(v.is_sign_negative());
        self.pad(out, sign, body.as_bytes(), a.is_finite());
    }
}

/// `%e`: at least two digits of exponent, with its sign.
fn exponent(a: f64, precision: usize) -> String {
    let s = format!("{a:.precision$e}");
    let (digits, e) = s.split_once('e').unwrap_or((&s, "0"));
    let e: i32 = e.parse().unwrap_or(0);
    let sign = if e < 0 { '-' } else { '+' };
    format!("{digits}e{sign}{:02}", e.unsigned_abs())
}

/// `%g`: `precision` significant digits, whichever of `%e` and `%f` is the shorter.
fn shortest(a: f64, precision: usize, keep_zeros: bool) -> String {
    let e = exponent(a, precision - 1);
    let (digits, power) = e.split_once('e').unwrap_or((&e, "0"));
    let power: i32 = power.parse().unwrap_or(0);
    let trim = |s: &str| {
        if keep_zeros || !s.contains('.') {
            s.to_owned()
        } else {
            s.trim_end_matches('0').trim_end_matches('.').to_owned()
        }
    };
    let places = i32::try_from(precision).unwrap_or(i32::MAX) - 1 - power;
    if power < -4 || places < 0 {
        format!("{}{}", trim(digits), &e[digits.len()..])
    } else {
        let places = places.unsigned_abs() as usize;
        trim(&format!("{a:.places$}"))
    }
}

/// The digits at the front of `format`, taken off it.
fn number(format: &mut &[u8]) -> Option<usize> {
    let n = format.iter().take_while(|b| b.is_ascii_digit()).count();
    let (digits, rest) = format.split_at(n);
    *format = rest;
    let value = digits.iter().fold(0usize, |v, d| {
        v.saturating_mul(10).saturating_add(usize::from(d - b'0'))
    });
    (n > 0).then_some(value.min(FIELD_MAX))
}

/// A width or precision: digits, or `*` for the next argument.
fn count(format: &mut &[u8], args: &mut Args) -> Option<i32> {
    if let Some(rest) = format.strip_prefix(b"*") {
        *format = rest;
        let v = (args.take() as u32).cast_signed();
        return Some(v.clamp(-(FIELD_MAX as i32), FIELD_MAX as i32));
    }
    number(format).and_then(|n| i32::try_from(n).ok())
}

fn spec(format: &mut &[u8], args: &mut Args) -> Spec {
    let mut s = Spec::default();
    while let Some((flag, rest)) = format.split_first() {
        match flag {
            b'-' => s.left = true,
            b'+' => s.plus = true,
            b' ' => s.space = true,
            b'#' => s.alternate = true,
            b'0' => s.zero = true,
            _ => break,
        }
        *format = rest;
    }
    if let Some(width) = count(format, args) {
        s.left |= width < 0;
        s.width = width.unsigned_abs() as usize;
    }
    if let Some(rest) = format.strip_prefix(b".") {
        *format = rest;
        // None given is 0; a negative one is as good as none.
        s.precision = usize::try_from(count(format, args).unwrap_or(0)).ok();
    }
    let n = format.iter().take_while(|b| b"hlLqjzt".contains(b)).count();
    let (size, rest) = format.split_at(n);
    s.bits = if size.starts_with(b"ll") || size.iter().any(|b| b"qj".contains(b)) {
        64
    } else if size.starts_with(b"hh") {
        8
    } else if size.starts_with(b"h") {
        16
    } else {
        32
    };
    *format = rest;
    s
}

/// The text of the guest's `format` with `args`.
pub fn format(format: u32, args: &mut Args) -> Vec<u8> {
    let text = guest::cstr(format, TEXT_MAX);
    let mut rest = &text[..];
    let mut out = Vec::with_capacity(text.len());
    while let Some((&b, after)) = rest.split_first() {
        rest = after;
        if b != b'%' {
            out.push(b);
            continue;
        }
        let s = spec(&mut rest, args);
        let Some((&conversion, after)) = rest.split_first() else {
            break;
        };
        rest = after;
        match conversion {
            b'%' => out.push(b'%'),
            b'd' | b'i' | b'u' | b'x' | b'X' | b'o' => s.integer(&mut out, conversion, args.take()),
            b'c' => s.pad(&mut out, "", &[args.take() as u8], false),
            b'p' => s.pad(
                &mut out,
                "0x",
                format!("{:08X}", args.take() as u32).as_bytes(),
                false,
            ),
            b's' => {
                let at = args.take() as u32;
                let max = s.precision.map_or(TEXT_MAX, |p| p as u32);
                let text = if at == 0 {
                    b"(null)".to_vec()
                } else {
                    guest::cstr(at, max)
                };
                s.pad(&mut out, "", &text, false);
            }
            b'f' | b'F' | b'e' | b'E' | b'g' | b'G' => {
                // A variable argument's double is in the general register too.
                s.float(&mut out, conversion, f64::from_bits(args.take()));
            }
            // Not one we know: shown as it is, its argument left alone.
            c => out.extend([b'%', c]),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `format` with `values` as a guest call passes them: r5 on, then the stack.
    fn run(text: &str, values: &[u64]) -> String {
        const SP: u32 = 0x8000;
        guest::reset();
        guest::write(0x100, text.as_bytes());
        guest::write(0x1000, b"handler.c");
        // SAFETY: a register file is plain numbers.
        let mut ctx: Box<Ctx> = Box::new(unsafe { std::mem::zeroed() });
        ctx.gpr[1] = SP.into();
        for (i, v) in values.iter().enumerate() {
            let i = i + 2;
            if i < 8 {
                ctx.gpr[3 + i] = *v;
            } else {
                guest::write(SP + 48 + 8 * i as u32, &v.to_be_bytes());
            }
        }
        String::from_utf8(format(0x100, &mut Args::from(&ctx, 2))).unwrap()
    }

    #[test]
    fn values_come_from_the_registers_and_then_the_stack() {
        let v: Vec<u64> = (1..=9).collect();
        assert_eq!(run("%d %d %d %d %d %d %d %d %d", &v), "1 2 3 4 5 6 7 8 9");
        assert_eq!(run("%s:%d", &[0x1000, 42]), "handler.c:42");
        assert_eq!(run("%s", &[0]), "(null)");
    }

    #[test]
    fn conversions_read_as_c_prints_them() {
        let neg = (-5i64).cast_unsigned();
        for (text, value, want) in [
            ("%5d|", 42, "   42|"),
            ("%-5d|", 42, "42   |"),
            ("%hhx", neg, "fb"),
            ("%hx", neg, "fffb"),
            ("%hhd", 0x1FF, "-1"),
            ("%hd", 0x1_8000, "-32768"),
            ("%hu", neg, "65531"),
            ("%05d", neg, "-0005"),
            ("%+d", 7, "+7"),
            ("% d", 7, " 7"),
            ("%.3d", 7, "007"),
            ("%.0d", 0, ""),
            ("%d", 0xFFFF_FFFF, "-1"),
            ("%u", neg, "4294967291"),
            ("%lld", neg, "-5"),
            ("%llx", neg, "fffffffffffffffb"),
            ("%08X", 0xBEEF, "0000BEEF"),
            ("%#x", 0xBEEF, "0xbeef"),
            ("%#o", 8, "010"),
            ("%c%%", 65, "A%"),
            ("%p", 0x1234, "0x00001234"),
            ("%.4s|", 0x1000, "hand|"),
            ("%12s|", 0x1000, "   handler.c|"),
            ("%k", 1, "%k"),
            ("%", 1, ""),
        ] {
            assert_eq!(run(text, &[value]), want, "{text}");
        }
        assert_eq!(
            run("%*d|%-*d|%.*s", &[4, 7, 3, 8, 2, 0x1000]),
            "   7|8  |ha"
        );
        assert_eq!(run("%99999999999d", &[1]).len(), FIELD_MAX);
    }

    #[test]
    fn floats_read_as_c_prints_them() {
        for (text, value, want) in [
            ("%f", 1.5, "1.500000"),
            ("%.2f", -2.345, "-2.35"),
            ("%08.3f", -1.5, "-001.500"),
            ("%e", 12345.678, "1.234568e+04"),
            ("%.0e", 0.0005, "5e-04"),
            ("%g", 0.0001, "0.0001"),
            ("%g", 0.00001, "1e-05"),
            ("%g", 1_234_567.0, "1.23457e+06"),
            ("%g", 100.0, "100"),
            ("%G", 1e-10, "1E-10"),
            ("%f", f64::INFINITY, "inf"),
            ("%5f|", f64::NAN, "  nan|"),
        ] {
            assert_eq!(run(text, &[f64::to_bits(value)]), want, "{text}");
        }
    }
}

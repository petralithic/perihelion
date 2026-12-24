//! JSON written exactly as Python's `json.dump(obj, f, indent=1)` writes it (ps3recomp's tools
//! did), so the ported tools' files match theirs byte for byte: keys in insertion order, one
//! space of indent per level, `", "`-free separators with `": "` after keys, non-ASCII escaped.

use std::fmt::Write;

/// A JSON value in the order it was built.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Json {
    Null,
    Bool(bool),
    Int(i128),
    Str(String),
    List(Vec<Self>),
    Obj(Obj),
}

/// An object keeping insertion order; setting an existing key replaces its value in place,
/// as a Python dict does.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Obj(Vec<(String, Json)>);

impl Obj {
    pub const fn new() -> Self {
        Self(Vec::new())
    }

    pub fn set(&mut self, key: impl Into<String>, value: Json) {
        let key = key.into();
        if let Some(slot) = self.0.iter_mut().find(|(k, _)| *k == key) {
            slot.1 = value;
        } else {
            self.0.push((key, value));
        }
    }

    pub fn with(mut self, key: impl Into<String>, value: Json) -> Self {
        self.set(key, value);
        self
    }

    /// `dict.pop(key)`: removes it, keeping the others in order.
    pub fn remove(&mut self, key: &str) -> Option<Json> {
        let i = self.0.iter().position(|(k, _)| k == key)?;
        Some(self.0.remove(i).1)
    }

    pub fn get(&self, key: &str) -> Option<&Json> {
        self.0.iter().find(|(k, _)| k == key).map(|(_, v)| v)
    }

    pub fn iter(&self) -> impl Iterator<Item = (&str, &Json)> {
        self.0.iter().map(|(k, v)| (k.as_str(), v))
    }

    pub const fn len(&self) -> usize {
        self.0.len()
    }

    pub const fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

impl From<&str> for Json {
    fn from(s: &str) -> Self {
        Self::Str(s.to_string())
    }
}

impl From<String> for Json {
    fn from(s: String) -> Self {
        Self::Str(s)
    }
}

impl From<Obj> for Json {
    fn from(o: Obj) -> Self {
        Self::Obj(o)
    }
}

/// Python's `hex(x)`: lowercase, `0x` prefix, `-0x` for negatives.
pub fn hex(x: i128) -> String {
    if x < 0 {
        format!("-{:#x}", -x)
    } else {
        format!("{x:#x}")
    }
}

/// `s` as Python's json module writes a string (`ensure_ascii=True`).
fn string(out: &mut String, s: &str) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 || (c as u32) > 0x7e => {
                let mut buf = [0u16; 2];
                for unit in c.encode_utf16(&mut buf) {
                    let _ = write!(out, "\\u{unit:04x}");
                }
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

/// One value at nesting `depth`; `indent` spaces per level, or `None` for one line with
/// `", "` between items (Python's default).
fn value(out: &mut String, v: &Json, depth: usize, indent: Option<usize>) {
    let sep = |out: &mut String, d: usize, first: bool| match indent {
        Some(n) => {
            if !first {
                out.push(',');
            }
            out.push('\n');
            out.extend(std::iter::repeat_n(' ', d * n));
        }
        None if !first => out.push_str(", "),
        None => {}
    };
    let close = |out: &mut String| {
        if let Some(n) = indent {
            out.push('\n');
            out.extend(std::iter::repeat_n(' ', depth * n));
        }
    };
    match v {
        Json::Null => out.push_str("null"),
        Json::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Json::Int(i) => {
            let _ = write!(out, "{i}");
        }
        Json::Str(s) => string(out, s),
        Json::List(items) if items.is_empty() => out.push_str("[]"),
        Json::List(items) => {
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                sep(out, depth + 1, i == 0);
                value(out, item, depth + 1, indent);
            }
            close(out);
            out.push(']');
        }
        Json::Obj(o) if o.is_empty() => out.push_str("{}"),
        Json::Obj(o) => {
            out.push('{');
            for (i, (k, item)) in o.iter().enumerate() {
                sep(out, depth + 1, i == 0);
                string(out, k);
                out.push_str(": ");
                value(out, item, depth + 1, indent);
            }
            close(out);
            out.push('}');
        }
    }
}

/// `json.dumps(v, indent=1)`.
pub fn dumps(v: &Json) -> String {
    dumps_indent(v, Some(1))
}

/// `json.dumps(v, indent=n)`, or `json.dumps(v)` for `None`.
pub fn dumps_indent(v: &Json, indent: Option<usize>) -> String {
    let mut out = String::new();
    value(&mut out, v, 0, indent);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_python_indent_1() {
        let v = Json::List(vec![
            Obj::new()
                .with("start", "0x10200".into())
                .with("n", Json::Int(3))
                .with("e", Json::List(vec![]))
                .into(),
            Json::Obj(Obj::new()),
            Json::Null,
        ]);
        assert_eq!(
            dumps(&v),
            "[\n {\n  \"start\": \"0x10200\",\n  \"n\": 3,\n  \"e\": []\n },\n {},\n null\n]"
        );
        assert_eq!(dumps(&"a\u{e9}\u{1}\"".into()), "\"a\\u00e9\\u0001\\\"\"");
        assert_eq!(dumps(&"\u{1F600}".into()), "\"\\ud83d\\ude00\"");
        assert_eq!(hex(-255), "-0xff");
        assert_eq!(hex(0), "0x0");
    }

    #[test]
    fn set_keeps_position() {
        let mut o = Obj::new().with("a", Json::Int(1)).with("b", Json::Int(2));
        o.set("a", Json::Int(3));
        assert_eq!(dumps(&o.into()), "{\n \"a\": 3,\n \"b\": 2\n}");
    }
}

//! Function names from a Ghidra export (`ghidra_names.py`), written as its `names.json`.
//!
//! The export's `functions.json`, `symbols.json` and `strings.json` give each function a
//! label: a real symbol, else Ghidra's own name when it is not a placeholder, else a
//! distinctive string the function references. The lifter prints labels as comments above
//! `func_ADDR`, so naming never changes dispatch.

use crate::tools::pyjson::{Json, Obj, dumps};
use regex::Regex;
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fmt::Write as _;
use std::path::Path;
use std::sync::LazyLock;

macro_rules! re {
    ($name:ident, $pat:expr) => {
        static $name: LazyLock<Regex> = LazyLock::new(|| Regex::new($pat).expect("regex"));
    };
}
re!(
    GENERIC,
    r"(?i)^(FUN_|LAB_|SUB_|DAT_|thunk_FUN_|caseD_|switchD_|s_|u_)"
);
re!(HEX_NAME, r"^(func_)?[0-9A-Fa-f]{6,8}$");
re!(
    AUTO_NAME,
    r"(FUN_[0-9A-Fa-f]{6,}|LAB_[0-9A-Fa-f]{6,}|SUB_[0-9A-Fa-f]{6,})"
);
re!(HINTY, r"(::|\.cpp|\.c\b|\.h\b|/|\\|[A-Z][a-z]+[A-Z])");
re!(PAREN_TAIL, r"\(.*$");
re!(NON_IDENT, r"[^A-Za-z0-9_]");
re!(UNDERSCORES, r"_+");
re!(QUALIFIED, r"([A-Za-z_]\w*(?:::[A-Za-z_]\w*)+)");
re!(SLASH, r"[/\\]");
re!(SOURCE_EXT, r"(?i)\.(cpp|cxx|cc|c|h|hpp)$");
re!(IDENT, r"^[A-Za-z_]\w*$");

const STOPWORDS: &[&str] = &[
    "float",
    "int",
    "char",
    "bool",
    "void",
    "double",
    "short",
    "long",
    "uint",
    "string",
    "xml",
    "data",
    "name",
    "type",
    "value",
    "size",
    "count",
    "index",
    "output",
    "input",
    "error",
    "warning",
    "true",
    "false",
    "null",
    "none",
    "library",
    "binarydata",
    "animation",
    "scale",
    "weights",
    "buffer",
    "object",
    "node",
    "list",
    "array",
    "matrix",
    "vector",
    "color",
    "texture",
    "shader",
];

/// `norm_addr`: `0x%08X` of an address given as a number or a hex string.
fn norm_addr(a: &Value) -> Option<String> {
    let v = match a {
        Value::Number(n) => i128::from(n.as_i64()?),
        Value::String(s) => {
            let t = s.trim().replace('_', "");
            let t = t
                .strip_prefix("0x")
                .or_else(|| t.strip_prefix("0X"))
                .unwrap_or(&t);
            i128::from_str_radix(t, 16).ok()?
        }
        _ => return None,
    };
    Some(format!("0x{:08X}", v & 0xFFFF_FFFF))
}

/// `sanitize_ident`: a C identifier fragment of at most `maxlen` characters.
#[must_use]
pub fn sanitize_ident(s: &str, maxlen: usize) -> String {
    let s = PAREN_TAIL.replace(s.trim(), "");
    let s = s.replace("::", "__");
    let s = NON_IDENT.replace_all(&s, "_");
    let s = UNDERSCORES.replace_all(&s, "_");
    let s = s.trim_matches('_');
    if s.is_empty() {
        return String::new();
    }
    let s = if s.as_bytes()[0].is_ascii_digit() {
        format!("_{s}")
    } else {
        s.to_string()
    };
    s.chars().take(maxlen).collect()
}

/// `is_meaningful_name`: not a placeholder Ghidra made up.
#[must_use]
pub fn is_meaningful_name(name: &str) -> bool {
    if name.is_empty() {
        return false;
    }
    let base = if name.starts_with('.') {
        name.rsplit('.').next().unwrap_or(name)
    } else {
        name
    };
    !(GENERIC.is_match(base) || HEX_NAME.is_match(base) || AUTO_NAME.is_match(name))
}

/// Python's `str.isupper`: a cased character, and none lowercase.
fn is_upper(s: &str) -> bool {
    s.chars().any(char::is_uppercase) && !s.chars().any(char::is_lowercase)
}

/// `string_hint`: `(confidence, name)` from a referenced string; 3 for a qualified C++ name,
/// 2 for a source file or a multi-word identifier, 0 to reject.
#[must_use]
pub fn string_hint(val: &str) -> (u8, String) {
    let v = val.trim();
    let n = v.chars().count();
    if !(5..=200).contains(&n) {
        return (0, String::new());
    }
    if let Some(m) = QUALIFIED.captures(v) {
        return (3, sanitize_ident(&m[1], 48));
    }
    if HINTY.is_match(v) && SLASH.is_match(v) {
        let base = SLASH.split(v).last().unwrap_or("");
        let base = SOURCE_EXT.replace(base, "");
        let frag = sanitize_ident(&base, 48);
        if frag.chars().count() >= 4 && !STOPWORDS.contains(&frag.to_lowercase().as_str()) {
            return (2, frag);
        }
    }
    if IDENT.is_match(v)
        && v.contains('_')
        && !is_upper(v)
        && !STOPWORDS.contains(&v.to_lowercase().as_str())
        && n >= 5
    {
        return (2, sanitize_ident(v, 48));
    }
    (0, String::new())
}

/// `load`: a JSON file read as UTF-8 with replacement.
fn load(path: &Path) -> Result<Option<Value>, String> {
    match std::fs::read(path) {
        Ok(b) => serde_json::from_str(&String::from_utf8_lossy(&b))
            .map(Some)
            .map_err(|e| format!("{}: {e}", path.display())),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(format!("{}: {e}", path.display())),
    }
}

fn text<'a>(v: &'a Value, key: &str) -> &'a str {
    v.get(key).and_then(Value::as_str).unwrap_or("")
}

/// `ghidra_names.py`'s `main`: writes the names file and returns what it printed.
///
/// # Errors
/// A missing or malformed `functions.json`, or an unwritable output.
#[allow(clippy::too_many_lines, reason = "the Python's one main")]
pub fn main(ghidra_dir: &Path, output: Option<&Path>) -> Result<String, String> {
    let funcs = load(&ghidra_dir.join("functions.json"))?
        .ok_or_else(|| format!("{}: not found", ghidra_dir.join("functions.json").display()))?;
    let funcs = funcs.as_array().cloned().unwrap_or_default();
    let func_addrs: BTreeSet<String> = funcs.iter().filter_map(|f| norm_addr(&f["addr"])).collect();
    let list = |name: &str| -> Result<Vec<Value>, String> {
        Ok(load(&ghidra_dir.join(name))?
            .and_then(|v| v.as_array().cloned())
            .unwrap_or_default())
    };
    let syms = list("symbols.json")?;
    let strings = list("strings.json")?;

    let mut sym_name: HashMap<String, String> = HashMap::new();
    let mut sym_rank: HashMap<String, i64> = HashMap::new();
    for s in &syms {
        let Some(a) = norm_addr(&s["addr"]) else {
            continue;
        };
        if !func_addrs.contains(&a) {
            continue;
        }
        let nm = text(s, "name");
        if !is_meaningful_name(nm) {
            continue;
        }
        let base = match text(s, "source") {
            "IMPORTED" | "USER_DEFINED" => 3,
            "ANALYSIS" => 2,
            "DEFAULT" => 0,
            _ => 1,
        };
        let primary = match s.get("primary") {
            Some(Value::Bool(b)) => *b,
            Some(Value::Null) | None => false,
            Some(Value::Number(n)) => n.as_f64() != Some(0.0),
            Some(Value::String(t)) => !t.is_empty(),
            Some(Value::Array(x)) => !x.is_empty(),
            Some(Value::Object(x)) => !x.is_empty(),
        };
        let rank = base + i64::from(primary);
        let cur = sym_rank.entry(a.clone()).or_insert(0);
        if rank > *cur {
            *cur = rank;
            sym_name.insert(a, nm.to_string());
        }
    }

    let mut str_hint: HashMap<String, Vec<(u8, String)>> = HashMap::new();
    for st in &strings {
        let (conf, hint) = string_hint(text(st, "val"));
        if conf < 2 || hint.is_empty() {
            continue;
        }
        let refs = st
            .get("refs")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
        if refs.len() > if conf >= 3 { 8 } else { 3 } {
            continue;
        }
        for r in &refs {
            if let Some(ra) = norm_addr(r)
                && func_addrs.contains(&ra)
            {
                str_hint.entry(ra).or_default().push((conf, hint.clone()));
            }
        }
    }
    let mut ghidra_name: HashMap<String, String> = HashMap::new();
    for f in &funcs {
        if let Some(a) = norm_addr(&f["addr"]) {
            ghidra_name.insert(a, text(f, "name").to_string());
        }
    }

    let mut names: BTreeMap<String, (String, String, &str)> = BTreeMap::new();
    let mut used: BTreeSet<String> = BTreeSet::new();
    let mut counts: HashMap<&str, usize> = HashMap::new();
    for addr in &func_addrs {
        let (label, src) = if let Some(n) = sym_name.get(addr) {
            (n.clone(), "symbol")
        } else if let Some(n) = ghidra_name.get(addr).filter(|n| is_meaningful_name(n)) {
            (n.clone(), "ghidra")
        } else if let Some(h) = str_hint.get(addr) {
            let mut h = h.clone();
            h.sort_by_key(|(c, s)| (std::cmp::Reverse(*c), s.chars().count()));
            (h[0].1.clone(), "string")
        } else {
            continue;
        };
        if label.is_empty() {
            continue;
        }
        let cident = sanitize_ident(&label, 48);
        if cident.is_empty() {
            continue;
        }
        let cident = if used.contains(&cident) {
            format!("{cident}_{}", &addr[2..])
        } else {
            cident
        };
        used.insert(cident.clone());
        names.insert(addr.clone(), (label, cident, src));
        *counts.entry(src).or_default() += 1;
    }

    let mut obj = Obj::new();
    for (addr, (label, cident, src)) in &names {
        obj.set(
            addr.clone(),
            Obj::new()
                .with("cident", cident.as_str().into())
                .with("label", label.as_str().into())
                .with("src", (*src).into())
                .into(),
        );
    }
    let out = output.map_or_else(|| ghidra_dir.join("names.json"), Path::to_path_buf);
    std::fs::write(&out, dumps(&Json::Obj(obj))).map_err(|e| format!("{}: {e}", out.display()))?;
    let total = func_addrs.len();
    let n_named = names.len();
    let mut msg = format!(
        "Functions: {total}\nNamed:     {n_named} ({}%)\n",
        100 * n_named / total.max(1)
    );
    for k in ["symbol", "ghidra", "string"] {
        let _ = writeln!(msg, "  via {k}: {}", counts.get(k).copied().unwrap_or(0));
    }
    let _ = writeln!(msg, "Wrote {}", out.display());
    Ok(msg)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hints_and_identifiers_match_python() {
        assert_eq!(
            sanitize_ident("  ns::Klass::method(int, float) ", 48),
            "ns_Klass_method"
        );
        assert_eq!(sanitize_ident("3d-thing", 48), "_3d_thing");
        assert_eq!(sanitize_ident("___", 48), "");
        assert_eq!(
            string_hint("Engine::Render::draw"),
            (3, "Engine_Render_draw".into())
        );
        assert_eq!(
            string_hint("c:/src/game/PlayerCtrl.cpp"),
            (2, "PlayerCtrl".into())
        );
        assert_eq!(
            string_hint("load_texture_cache"),
            (2, "load_texture_cache".into())
        );
        assert_eq!(string_hint("MAX_VALUE"), (0, String::new()));
        assert_eq!(string_hint("data"), (0, String::new()));
        assert!(!is_meaningful_name("FUN_00012345"));
        assert!(!is_meaningful_name("func_0001ABCD"));
        assert!(!is_meaningful_name("thunk_FUN_00012345"));
        assert!(is_meaningful_name("cellGcmInit"));
    }

    #[test]
    fn names_file_ranks_sources_and_keeps_idents_unique() {
        let dir = std::env::temp_dir().join(format!("ghidra-names-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("functions.json"),
            r#"[{"addr": "0x10000", "name": "FUN_00010000"}, {"addr": 65792, "name": "Real_Name"},
                {"addr": "0x10200", "name": "FUN_00010200"}, {"addr": "0x10300", "name": "FUN_00010300"}]"#,
        )
        .unwrap();
        std::fs::write(
            dir.join("symbols.json"),
            r#"[{"addr": "0x10000", "name": "low_rank", "source": "DEFAULT"},
                {"addr": "0x10000", "name": "picked", "source": "ANALYSIS", "primary": true}]"#,
        )
        .unwrap();
        std::fs::write(
            dir.join("strings.json"),
            r#"[{"val": "Game::picked", "refs": ["0x10200"]}, {"val": "picked_up_item", "refs": ["0x10300"]}]"#,
        )
        .unwrap();
        let msg = main(&dir, None).unwrap();
        let out = std::fs::read_to_string(dir.join("names.json")).unwrap();
        std::fs::remove_dir_all(&dir).unwrap();
        assert_eq!(
            out,
            "{\n \"0x00010000\": {\n  \"cident\": \"picked\",\n  \"label\": \"picked\",\n  \"src\": \"symbol\"\n },\n \"0x00010100\": {\n  \"cident\": \"Real_Name\",\n  \"label\": \"Real_Name\",\n  \"src\": \"ghidra\"\n },\n \"0x00010200\": {\n  \"cident\": \"Game_picked\",\n  \"label\": \"Game_picked\",\n  \"src\": \"string\"\n },\n \"0x00010300\": {\n  \"cident\": \"picked_up_item\",\n  \"label\": \"picked_up_item\",\n  \"src\": \"string\"\n }\n}"
        );
        assert!(msg.starts_with(
            "Functions: 4\nNamed:     4 (100%)\n  via symbol: 1\n  via ghidra: 1\n  via string: 2\n"
        ));
    }
}

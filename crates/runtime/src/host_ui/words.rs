//! The menu's words in the player's language. The menu is written in English; a game that has it
//! in another language gives a lookup from the English ([`translate_with`]), and what the lookup
//! doesn't know stays English. Sentences with something filled in are looked up with their `{}`.

use std::sync::OnceLock;

/// The words for an English text, `{}` and all.
pub type Lookup = fn(&str) -> Option<&'static str>;

static LOOKUP: OnceLock<Lookup> = OnceLock::new();

/// The menu speaks through `f` from now on. Once, before the menu first shows.
pub fn translate_with(f: Lookup) {
    let _ = LOOKUP.set(f);
}

fn found(s: &str) -> Option<&'static str> {
    LOOKUP.get().and_then(|f| f(s))
}

/// `s` in the player's language.
#[must_use]
pub fn tr(s: &'static str) -> &'static str {
    found(s).unwrap_or(s)
}

/// [`tr`] for a text put together elsewhere.
#[must_use]
pub fn tr_text(s: &str) -> String {
    found(s).unwrap_or(s).to_owned()
}

/// `s` in the player's language, each `{}` with the next of `with`.
#[must_use]
pub fn fill(s: &'static str, with: &[&str]) -> String {
    filled(tr(s), with)
}

fn filled(s: &str, with: &[&str]) -> String {
    let mut out = String::with_capacity(s.len());
    let mut with = with.iter();
    for (i, part) in s.split("{}").enumerate() {
        if i > 0 {
            out.push_str(with.next().unwrap_or(&""));
        }
        out.push_str(part);
    }
    out
}

/// `all` as "a, b and c", by the two-place `pair` ("{} and {}").
#[must_use]
pub fn joined(all: &[&str], pair: &'static str) -> String {
    let mut it = all.iter();
    let first = it.next().map_or_else(String::new, |s| (*s).to_owned());
    it.fold(first, |a, b| fill(pair, &[&a, b]))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn places_are_filled_in_order_and_what_has_no_words_stays_english() {
        assert_eq!(
            fill("{} change is waiting. {}", &["1", "So."]),
            "1 change is waiting. So."
        );
        assert_eq!(filled("Il y a {} min", &["3"]), "Il y a 3 min");
        assert_eq!(
            filled("{}", &["{}"]),
            "{}",
            "what is filled in isn't read again"
        );
        assert_eq!(tr("Sound"), "Sound");
        assert_eq!(joined(&["A", "B", "C"], "{} or {}"), "A or B or C");
        assert_eq!(joined(&[], "{} or {}"), "");
    }
}

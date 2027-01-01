//! Settings to try, from the environment.

/// `PH_XESS_TRY`, words with a `=` between spaces. What isn't said is as always.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Try {
    /// `quality=101`: Intel's setting instead of the one for the sizes.
    pub quality: Option<i32>,
    /// `flags=0`: all of `xess_init_flags_t`, 64 is ours, 256 works the brightness out.
    pub flags: Option<u32>,
    pub exposure: f32,
    /// `jitter=-1`: times this.
    pub jitter: f32,
    /// `reset=1`: every frame is the first.
    pub reset: bool,
    /// `mask=1`: the brighter a pixel, the less of its past is used.
    pub mask: bool,
}

impl Try {
    const OURS: Self = Self {
        quality: None,
        flags: None,
        exposure: 1.0,
        jitter: 1.0,
        reset: false,
        mask: false,
    };

    pub fn asked() -> Self {
        let text = std::env::var("PH_XESS_TRY").unwrap_or_default();
        let it = Self::of(&text).unwrap_or_else(|word| {
            eprintln!("[xess] PH_XESS_TRY: {word:?} isn't known, none of it is used");
            Self::OURS
        });
        if it != Self::OURS {
            eprintln!("[xess] {it:?}");
        }
        it
    }

    /// What `text` says, or the first word it doesn't know.
    fn of(text: &str) -> Result<Self, &str> {
        let mut it = Self::OURS;
        for word in text.split_whitespace() {
            let (key, v) = word.split_once('=').ok_or(word)?;
            let good = match key {
                "quality" => v.parse().map(|v| it.quality = Some(v)).is_ok(),
                "flags" => v.parse().map(|v| it.flags = Some(v)).is_ok(),
                "exposure" => v.parse().map(|v| it.exposure = v).is_ok(),
                "jitter" => v.parse().map(|v| it.jitter = v).is_ok(),
                "reset" => v.parse().map(|v: u8| it.reset = v != 0).is_ok(),
                "mask" => v.parse().map(|v: u8| it.mask = v != 0).is_ok(),
                _ => false,
            };
            if !good {
                return Err(word);
            }
        }
        Ok(it)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_misspelt_word_is_told_instead_of_a_run_that_tried_nothing() {
        assert_eq!(Try::of(""), Ok(Try::OURS));
        let it = Try::of("mask=1 exposure=2 flags=256").unwrap();
        assert_eq!((it.mask, it.exposure, it.flags), (true, 2.0, Some(256)));
        assert_eq!(Try::of("mask=1 reset"), Err("reset"));
        assert_eq!(Try::of("jiter=0"), Err("jiter=0"));
    }
}

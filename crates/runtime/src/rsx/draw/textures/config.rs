//! What the cache may hold, and how carefully it looks.

use super::upload::Quality;

/// `RSX_DRAW_ENGINE_TEXTURE_CACHE`.
pub const MAX_ENTRIES: u32 = if cfg!(target_os = "android") {
    16_384
} else {
    32_768
};

/// How much is kept. Bytes are those a texture has in guest memory: what its image takes, larger
/// for a pack's and smaller at a lower quality, does not count.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Limits {
    /// Entries there is room for.
    pub entries: usize,
    /// Entries above which a frame's end lets some go.
    pub most: usize,
    /// Bytes above which it does.
    pub bytes: u64,
    /// Bytes above which even what the frame drew with goes, between two of its draws.
    ///
    /// Half as much again as `bytes` on a phone: its memory is the whole system's, which ends a game
    /// that takes too much without telling it first. Twice on a desktop: at most half of a card of
    /// 4 GB or more, and a card that runs out says so ([`super::Textures::trim`]).
    pub ceiling: u64,
}

/// What the budget is a share of.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Device {
    /// The card's memory in MB, 0 when it is not known.
    Desktop(u32),
    /// The phone's memory in MB, 0 when it is not known, and how many bytes an image takes for
    /// each of the guest's: more than one where blocks are decoded on the CPU.
    Phone { memory: u32, expand: u32 },
}

impl Device {
    fn megabytes(self) -> u64 {
        match self {
            Self::Desktop(0) => 1280,
            Self::Desktop(card) => u64::from(card / 4).clamp(1024, 2048),
            Self::Phone { memory, .. } => match memory {
                0 | 9001.. => 640,
                7001.. => 512,
                5001.. => 384,
                3501.. => 256,
                _ => 160,
            },
        }
    }
}

/// The number at the start of `s`.
pub(in crate::rsx::draw) fn digits(s: &str) -> Option<u64> {
    let s = s.trim_start();
    let digits = s.len() - s.trim_start_matches(|c: char| c.is_ascii_digit()).len();
    s[..digits].parse().ok()
}

impl Limits {
    /// `RSX_ENG_TEX_MB`, `RSX_ENG_TEX_MAX` and `RSX_ENG_TEX_CAP` override the device's.
    #[must_use]
    pub fn new(var: impl Fn(&str) -> Option<String>, device: Device) -> Self {
        let set = |name| var(name).as_deref().and_then(digits).filter(|&n| n > 0);
        let all = u64::from(MAX_ENTRIES);
        let count = |name| set(name).filter(|&n| n <= all);
        let expand = match device {
            Device::Desktop(_) => 1,
            Device::Phone { expand, .. } => expand.max(1),
        };
        let megabytes = set("RSX_ENG_TEX_MB").unwrap_or_else(|| device.megabytes());
        let bytes = megabytes.saturating_mul(1 << 20) / u64::from(expand);
        Self {
            entries: count("RSX_ENG_TEX_CAP").unwrap_or(all) as usize,
            most: count("RSX_ENG_TEX_MAX").unwrap_or(all / 8 * 7) as usize,
            bytes,
            ceiling: match device {
                Device::Desktop(_) => bytes.saturating_mul(2),
                Device::Phone { .. } => bytes.saturating_add(bytes / 2),
            },
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Config {
    pub limits: Limits,
    pub quality: Quality,
    /// `PS3RECOMP_ENG_TEXHASH_FULL=1`: without a write watch all bytes are hashed in every frame.
    pub hash_all: bool,
}

impl Config {
    #[must_use]
    pub fn new(var: impl Fn(&str) -> Option<String>, device: Device, quality: Quality) -> Self {
        let hash_all = var("PS3RECOMP_ENG_TEXHASH_FULL").is_some_and(|v| !v.is_empty() && v != "0");
        Self {
            limits: Limits::new(var, device),
            quality,
            hash_all,
        }
    }
}

//! When the Vulkan backend hands a frame's recorded work to the GPU before the present.
//!
//! The backend records a frame's draws into one batch and used to submit it only at the
//! present: the GPU idled while the CPU recorded the frame, then the present waited while the GPU
//! drew it, and the two added up. With an early submit the batch goes to the GPU at the first
//! render-pass switch after it holds [`submit_draws`] draws (1,024 by default), so the GPU starts
//! on the frame's first passes while the CPU records the rest. A switch is where a submit costs
//! nothing extra: the open pass ends there anyway. This was Android's alone (about 30 ms a frame
//! on a phone, where the two halves were longest); it now runs on every platform.

use std::sync::OnceLock;

/// Draws a batch holds before the next render-pass switch submits it, when nothing sets it.
pub const DEFAULT_DRAWS: u32 = 1024;

/// The batch size that triggers an early submit: `RSX_GPU_SUBMIT_DRAWS=<n>` (the Android
/// launcher's older name, `APH_GPU_SUBMIT_DRAWS`, when the first is unset or empty), `0` for only at the present,
/// [`DEFAULT_DRAWS`] when neither is set (see [`parse`]). Read once.
pub fn submit_draws() -> u32 {
    static N: OnceLock<u32> = OnceLock::new();
    *N.get_or_init(|| {
        ["RSX_GPU_SUBMIT_DRAWS", "APH_GPU_SUBMIT_DRAWS"]
            .iter()
            .find_map(|k| std::env::var(k).ok().filter(|v| !v.is_empty()))
            .map_or(DEFAULT_DRAWS, |v| parse(&v))
    })
}

/// The setting's text as the C code read it (`*e ? atoi(e) : 1024`): [`DEFAULT_DRAWS`] when empty,
/// else its leading decimal number, 0 (off) when it has none or it is negative.
fn parse(v: &str) -> u32 {
    if v.is_empty() {
        return DEFAULT_DRAWS;
    }
    let t = v.trim_start_matches(|c: char| c.is_ascii_whitespace());
    let (neg, digits) = match t.as_bytes().first() {
        Some(b'-') => (true, &t[1..]),
        Some(b'+') => (false, &t[1..]),
        _ => (false, t),
    };
    let end = digits.bytes().take_while(u8::is_ascii_digit).count();
    if neg || end == 0 {
        return 0;
    }
    digits[..end].parse().unwrap_or(u32::MAX)
}

/// Whether the draw about to be recorded should first submit the open batch: early submits are
/// on (`every > 0`), a batch is recording, it already holds `every` draws, and this draw does not
/// continue the open render pass.
pub fn early_submit(draws: u32, every: u32, recording: bool, pass_switch: bool) -> bool {
    every > 0 && recording && draws >= every && pass_switch
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn submits_only_at_a_pass_switch_once_full() {
        assert!(early_submit(1024, 1024, true, true));
        assert!(early_submit(5000, 1024, true, true));
        assert!(!early_submit(1023, 1024, true, true), "not full yet");
        assert!(
            !early_submit(1024, 1024, true, false),
            "the same pass goes on"
        );
        assert!(!early_submit(1024, 1024, false, true), "nothing recording");
        assert!(!early_submit(u32::MAX, 0, true, true), "off");
    }

    #[test]
    fn parses_like_atoi() {
        assert_eq!(parse("512"), 512);
        assert_eq!(parse(" 64x"), 64);
        assert_eq!(parse("0"), 0);
        assert_eq!(parse("-3"), 0);
        assert_eq!(parse(""), DEFAULT_DRAWS);
        assert_eq!(parse("on"), 0, "atoi: no number is 0, off");
        assert_eq!(parse("+8"), 8);
    }
}

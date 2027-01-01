//! The in-game menu's options: read from the environment at start (the launcher puts
//! settings.txt there) and written back to the settings file, one `KEY=value` line each.
//! Ported from `libs/video/rsx_host_ui.c` (`rsx_host_ui_load_options`, `settings_lines`);
//! the menu's store, its side effects at load and the menu itself are still C.

use std::ffi::{CStr, c_int};

use crate::rsx::{hdr, present, present_mode};

/// `rsx_host_options` (libs/video/rsx_host_ui.h), field for field.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[allow(clippy::struct_excessive_bools)]
pub struct HostOptions {
    pub display_mode: c_int,
    pub win_w: c_int,
    pub win_h: c_int,
    pub vsync: c_int,
    pub aspect: c_int,
    pub upscale: c_int,
    pub sharpness: c_int,
    pub brightness: c_int,
    pub hdr: c_int,
    pub hdr_paper: c_int,
    pub hdr_peak: c_int,
    pub res_scale: f32,
    pub aniso: c_int,
    pub trilinear: c_int,
    pub fps: c_int,
    pub discord: c_int,
    pub skip_clank: c_int,
    pub skip_intro: c_int,
    pub skip_press_start: c_int,
    pub auto_continue: c_int,
    pub armor_look: c_int,
    pub ds_speaker: c_int,
    pub ds_volume: c_int,
    pub ds_haptics: c_int,
    pub ds_haptic_vol: c_int,
    pub ds_rumble: c_int,
    pub ds_triggers: c_int,
    pub ds_trig_str: c_int,
    pub ds_swap: c_int,
    pub ds_lightbar: c_int,
    pub ds_motion: c_int,
    pub shoulder_swap: c_int,
    pub ds_plus: c_int,
    pub tex_quality: c_int,
    pub bloom: c_int,
    pub msaa: c_int,
    pub cpu_mode: c_int,
    pub present_pace: c_int,
    pub kbm: c_int,
    pub mouse_sens: c_int,
    pub mouse_invert: c_int,
    pub aim_toggle: c_int,
    pub l1_toggle: c_int,
    pub r1_toggle: c_int,
    pub r2_toggle: c_int,
    pub fov: c_int,
    pub cam_dist: c_int,
    pub language: c_int,
    pub fps_cap: c_int,
    pub start_skips_movies: c_int,
    pub all_cutscenes: c_int,
    pub free_landing: c_int,
    pub tod_discount: c_int,
    pub compile_shaders: c_int,
    pub power_pack: c_int,
    pub cheats: c_int,
    pub save_ui: c_int,
    /// On-screen controls: 0 off, 1 auto (hidden with a controller), 2 always (Android).
    pub touch: c_int,
    pub gen_: u32,
    pub swap_gen: u32,
    pub sampler_gen: u32,
}

/// The C side checks the same size (`_Static_assert` in rsx_host_ui.h).
pub const SIZE: usize = 244;
const _: () = assert!(size_of::<HostOptions>() == SIZE);

/// The most `APH_RES_SCALE` and `APH_OUT_SCALE` give: ten times the game's own size each way.
pub const MOST_SCALE: f32 = 10.0;

/// `RSX_UI_DISPLAY_*`.
pub const DISPLAY_WINDOWED: c_int = 0;
pub const DISPLAY_BORDERLESS: c_int = 1;
pub const DISPLAY_EXCLUSIVE: c_int = 2;
/// `RSX_UI_UPSCALE_*`.
pub const UPSCALE_BILINEAR: c_int = 0;
pub const UPSCALE_SHARP: c_int = 1;
pub const UPSCALE_NEAREST: c_int = 2;

/// The disc's languages: 0 English (no `APH_LANGUAGE`), then the translations.
pub const LANG_CODES: [&str; 6] = ["", "fr", "es", "de", "it", "nl"];

/// What the load takes from outside the environment: the process's own defaults and the
/// game's frame-rate cap parser.
#[derive(Clone, Copy, Debug)]
pub struct Startup {
    /// `ps3_present_pace_default()`.
    pub present_pace: bool,
    /// The game's `aph_fps_cap_parse(APH_FPS_CAP)`.
    pub fps_cap: c_int,
}

/// C's `atoi`: leading blanks, a sign, then digits; anything else ends it (0 for none).
fn atoi(s: &str) -> c_int {
    let t = s.trim_start_matches([' ', '\t', '\n', '\r', '\x0b', '\x0c']);
    let (neg, digits) = match t.as_bytes().first() {
        Some(b'-') => (true, &t[1..]),
        Some(b'+') => (false, &t[1..]),
        _ => (false, t),
    };
    let n = digits
        .bytes()
        .take_while(u8::is_ascii_digit)
        .fold(0i64, |n, d| (n * 10 + i64::from(d - b'0')).min(1 << 40));
    let n = if neg { -n } else { n };
    c_int::try_from(n).unwrap_or(if neg { c_int::MIN } else { c_int::MAX })
}

/// C's `atof`: the longest leading decimal number (0 for none).
fn atof(s: &str) -> f64 {
    let t = s.trim_start();
    let b = t.as_bytes();
    let mut end = 0;
    let mut seen_digit = false;
    let mut i = usize::from(matches!(b.first(), Some(b'+' | b'-')));
    while i < b.len() && (b[i].is_ascii_digit() || b[i] == b'.') {
        seen_digit |= b[i].is_ascii_digit();
        i += 1;
        if seen_digit {
            end = i;
        }
    }
    if seen_digit && i < b.len() && matches!(b[i], b'e' | b'E') {
        let mut j = i + 1 + usize::from(matches!(b.get(i + 1), Some(b'+' | b'-')));
        let start = j;
        while j < b.len() && b[j].is_ascii_digit() {
            j += 1;
        }
        if j > start {
            end = j;
        }
    }
    // A run like "1.2.3" parses as far as it is a number.
    (1..=end)
        .rev()
        .find_map(|e| t[..e].parse().ok())
        .unwrap_or(0.0)
}

/// The options the environment `get` describes (as `rsx_host_ui_load_options` read them).
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn from_env(get: impl Fn(&str) -> Option<String>, start: Startup) -> HostOptions {
    // What the release hides reads as unset: its default (crate::release).
    let get = |k: &str| get(k).filter(|_| !crate::release::hidden(k));
    let int = |k: &str, def: c_int| get(k).filter(|v| !v.is_empty()).map_or(def, |v| atoi(&v));
    let flag = |k: &str, def: c_int| c_int::from(int(k, def) != 0);
    let is = |k: &str, s: &str| get(k).is_some_and(|v| v.eq_ignore_ascii_case(s));
    let off_by_zero = |k: &str| c_int::from(!get(k).is_some_and(|v| v.starts_with('0')));
    let mut o = HostOptions {
        display_mode: DISPLAY_WINDOWED,
        ..HostOptions::default()
    };
    if get("PS3RECOMP_VK_FULLSCREEN").is_some_and(|v| !v.is_empty() && !v.starts_with('0')) {
        o.display_mode = DISPLAY_BORDERLESS;
    }
    for (name, mode) in [
        ("windowed", DISPLAY_WINDOWED),
        ("borderless", DISPLAY_BORDERLESS),
        ("fullscreen", DISPLAY_EXCLUSIVE),
    ] {
        if is("APH_DISPLAY_MODE", name) {
            o.display_mode = mode;
        }
    }
    if let Some((w, h)) = get("APH_WINDOW_SIZE").and_then(|v| {
        let (w, h) = v.split_once('x')?;
        Some((atoi_strict(w)?, atoi_strict(h)?))
    }) && (320..=16384).contains(&w)
        && (200..=16384).contains(&h)
    {
        o.win_w = w;
        o.win_h = h;
    }
    o.vsync = present_mode::parse(get("APH_PRESENT_MODE").as_deref());
    o.aspect = c_int::try_from(present::parse(get("APH_ASPECT").as_deref())).unwrap_or(0);
    o.upscale = if is("APH_UPSCALE", "sharp") {
        UPSCALE_SHARP
    } else if is("APH_UPSCALE", "nearest") {
        UPSCALE_NEAREST
    } else {
        UPSCALE_BILINEAR
    };
    o.sharpness = int("APH_SHARPNESS", 5).clamp(0, 10);
    o.brightness = int("APH_BRIGHTNESS", 0).clamp(-5, 5);
    o.hdr = hdr::parse(get("APH_HDR").as_deref());
    o.hdr_paper = hdr::parse_nits(
        get("APH_HDR_PAPER_WHITE").as_deref(),
        hdr::PAPER_MIN,
        hdr::PAPER_MAX,
        hdr::PAPER_DEFAULT,
    );
    o.hdr_peak = hdr::parse_nits(
        get("APH_HDR_PEAK").as_deref(),
        hdr::PEAK_MIN,
        hdr::PEAK_MAX,
        hdr::PEAK_DEFAULT,
    );
    #[allow(clippy::cast_possible_truncation)]
    let r = get("APH_RES_SCALE").map_or(1.0, |v| atof(&v) as f32);
    o.res_scale = if r >= 0.25 { r.min(MOST_SCALE) } else { 1.0 };
    let a = int("APH_ANISO", 0);
    o.aniso = [16, 8, 4, 2].into_iter().find(|&s| a >= s).unwrap_or(0);
    o.trilinear =
        c_int::from(get("APH_TRILINEAR").is_some_and(|v| !v.is_empty() && !v.starts_with('0')));
    o.fps = get("APH_FPS").map_or(0, |v| crate::fps_hud::Mode::parse(&v).setting());
    o.discord = off_by_zero("APH_DISCORD");
    o.skip_clank = flag("APH_SKIP_CLANK", 0);
    o.skip_intro = flag("APH_SKIP_INTRO", 0);
    o.skip_press_start = flag("APH_SKIP_PRESS_START", 0);
    o.auto_continue = flag("APH_AUTO_CONTINUE", 0);
    o.armor_look = int("APH_ARMOR_LOOK", 0).clamp(0, 4);
    o.ds_speaker = off_by_zero("APH_DS_SPEAKER");
    o.ds_volume = int("APH_DS_SPK_VOL", 49).clamp(0, 100);
    o.ds_haptics = flag("APH_DS_HAPTICS", 1);
    o.ds_haptic_vol = int("APH_DS_HAPTIC_VOL", 50).clamp(0, 100);
    o.ds_rumble = int("APH_DS_RUMBLE", 100).clamp(0, 100);
    o.ds_triggers = flag("APH_DS_TRIGGERS", 1);
    o.ds_trig_str = int("APH_DS_TRIG_STR", 100).clamp(10, 100);
    // A key of its own: older menus wrote APH_DS_SWAP=1 for everyone, while it did nothing.
    o.ds_swap = c_int::from(is("APH_FIRE_BUTTON", "r2"));
    o.ds_lightbar = flag("APH_DS_LIGHT", 1);
    o.ds_motion = flag("APH_DS_MOTION", 1);
    o.shoulder_swap = flag("APH_SWAP_SHOULDERS", 0);
    o.ds_plus = flag("APH_DUALSENSE_PLUS", 0);
    o.tex_quality = if is("APH_TEX_QUALITY", "low") || is("APH_TEX_QUALITY", "2") {
        2
    } else {
        c_int::from(is("APH_TEX_QUALITY", "medium") || is("APH_TEX_QUALITY", "1"))
    };
    o.bloom = c_int::from(!is("APH_BLOOM", "off"));
    o.msaa = c_int::from(is("APH_MSAA", "2x"));
    o.cpu_mode = c_int::from(is("APH_CPU_MODE", "max") || is("APH_CPU_MODE", "maximum"));
    o.present_pace = flag("APH_PRESENT_PACE", c_int::from(start.present_pace));
    o.kbm = flag("APH_KBM", 1);
    let m = get("APH_MOUSE_SENS")
        .filter(|v| !v.is_empty())
        .map_or(1.0, |v| atof(&v));
    #[allow(clippy::cast_possible_truncation)]
    {
        o.mouse_sens = ((m * 100.0 + 0.5) as c_int).clamp(10, 500);
    }
    o.mouse_invert = flag("APH_MOUSE_INVERT_Y", 0);
    o.aim_toggle = c_int::from(is("APH_AIM_MODE", "toggle"));
    o.l1_toggle = c_int::from(is("APH_L1_MODE", "toggle"));
    o.r1_toggle = c_int::from(is("APH_R1_MODE", "toggle"));
    o.r2_toggle = c_int::from(is("APH_R2_MODE", "toggle"));
    o.compile_shaders = c_int::from(
        get(crate::prewarm::ENV).map_or_else(crate::prewarm::Setting::default, |v| {
            crate::prewarm::Setting::parse(&v)
        }) == crate::prewarm::Setting::AtStartup,
    );
    o.fov = int("APH_FOV", 100).clamp(75, 150);
    o.cam_dist = int("APH_CAM_DIST", 100).clamp(50, 200);
    let lang = get("APH_LANGUAGE");
    o.language = LANG_CODES
        .iter()
        .skip(1)
        .rposition(|c| lang.as_deref() == Some(*c))
        .and_then(|i| c_int::try_from(i + 1).ok())
        .unwrap_or(0);
    o.fps_cap = start.fps_cap;
    o.start_skips_movies = flag("APH_START_SKIPS_MOVIES", 1);
    o.all_cutscenes = flag("APH_ALL_CUTSCENES_SKIPPABLE", 1);
    o.free_landing = flag("APH_SPACE_FREE_LANDING", 1);
    o.tod_discount = flag("APH_TOD_DISCOUNT", 1);
    o.power_pack = flag("APH_POWER_PACK", 1);
    o.cheats = c_int::from(is("APH_CHEATS", "1"));
    o.save_ui = flag("APH_SAVE_UI", 1);
    if cfg!(target_os = "android") {
        o.touch = int("APH_TOUCH", 1).clamp(0, 2);
    }
    o.gen_ = 1;
    o
}

/// `sscanf("%d")` for one side of `WxH`: blanks, then a signed number, nothing else needed
/// after it.
fn atoi_strict(s: &str) -> Option<c_int> {
    let t = s.trim_start();
    let digits = t.trim_start_matches(['+', '-']);
    digits
        .bytes()
        .next()
        .filter(u8::is_ascii_digit)
        .map(|_| atoi(t))
}

/// What the lines take from outside the options.
#[derive(Clone, Copy, Debug)]
pub struct Extra<'a> {
    /// The menu changed DualSense Plus (only then is it written).
    pub ds_plus_set: bool,
    /// `aph_remaster_look()`.
    pub remastered: bool,
    /// The game's `aph_fps_cap_setting(fps_cap)`.
    pub fps_cap: &'a str,
    /// A display refresh rate picked when 60 fps can't divide it (0: none).
    pub hint_hz: c_int,
}

/// C's `%g`: six significant digits, trailing zeros dropped.
pub(crate) fn fmt_g(v: f64) -> String {
    if v == 0.0 {
        return "0".into();
    }
    #[allow(clippy::cast_possible_truncation)]
    let exp = v.abs().log10().floor() as i32;
    if (-4..6).contains(&exp) {
        let decimals = usize::try_from(5 - exp).unwrap_or(0);
        let s = format!("{v:.decimals$}");
        if s.contains('.') {
            s.trim_end_matches('0').trim_end_matches('.').into()
        } else {
            s
        }
    } else {
        let s = format!("{v:.5e}");
        let (m, e) = s.split_once('e').unwrap_or((&s, "0"));
        let m = if m.contains('.') {
            m.trim_end_matches('0').trim_end_matches('.')
        } else {
            m
        };
        let e: i32 = e.parse().unwrap_or(0);
        format!("{m}e{}{:02}", if e < 0 { '-' } else { '+' }, e.abs())
    }
}

fn token(s: &CStr) -> &str {
    s.to_str().unwrap_or("")
}

/// One `KEY=value` per option, in settings.txt's own wording (`settings_lines`).
#[must_use]
pub fn lines(o: &HostOptions, x: Extra<'_>) -> Vec<String> {
    let mut v = Vec::with_capacity(64);
    let display = match o.display_mode {
        DISPLAY_EXCLUSIVE => "fullscreen",
        DISPLAY_BORDERLESS => "borderless",
        _ => "windowed",
    };
    v.push(format!("APH_DISPLAY_MODE={display}"));
    if o.win_w != 0 && o.win_h != 0 {
        v.push(format!("APH_WINDOW_SIZE={}x{}", o.win_w, o.win_h));
    }
    v.push(format!(
        "APH_PRESENT_MODE={}",
        token(present_mode::choice(o.vsync).0)
    ));
    let aspect = usize::try_from(o.aspect)
        .ok()
        .and_then(|i| present::CHOICES.get(i))
        .unwrap_or(&present::CHOICES[0]);
    v.push(format!("APH_ASPECT={}", token(aspect.0)));
    let upscale = match o.upscale {
        UPSCALE_SHARP => "sharp",
        UPSCALE_NEAREST => "nearest",
        _ => "bilinear",
    };
    v.push(format!("APH_UPSCALE={upscale}"));
    v.push(format!("APH_SHARPNESS={}", o.sharpness));
    v.push(format!("APH_BRIGHTNESS={}", o.brightness));
    v.push(format!("APH_HDR={}", token(hdr::choice(o.hdr).0)));
    v.push(format!("APH_HDR_PAPER_WHITE={}", o.hdr_paper));
    v.push(format!("APH_HDR_PEAK={}", o.hdr_peak));
    v.push(format!("APH_RES_SCALE={}", fmt_g(f64::from(o.res_scale))));
    for (k, n) in [
        ("APH_ANISO", o.aniso),
        ("APH_TRILINEAR", o.trilinear),
        ("APH_FPS", o.fps),
        ("APH_DISCORD", o.discord),
        ("APH_SKIP_CLANK", o.skip_clank),
        ("APH_SKIP_INTRO", o.skip_intro),
        ("APH_SKIP_PRESS_START", o.skip_press_start),
        ("APH_AUTO_CONTINUE", o.auto_continue),
        ("APH_ARMOR_LOOK", o.armor_look),
        ("APH_DS_SPEAKER", o.ds_speaker),
        ("APH_DS_SPK_VOL", o.ds_volume),
        ("APH_DS_HAPTICS", o.ds_haptics),
        ("APH_DS_HAPTIC_VOL", o.ds_haptic_vol),
        ("APH_DS_RUMBLE", o.ds_rumble),
        ("APH_DS_TRIGGERS", o.ds_triggers),
        ("APH_DS_TRIG_STR", o.ds_trig_str),
        ("APH_DS_LIGHT", o.ds_lightbar),
        ("APH_DS_MOTION", o.ds_motion),
    ] {
        v.push(format!("{k}={n}"));
    }
    let fire = if o.ds_swap != 0 { "r2" } else { "r1" };
    v.push(format!("APH_FIRE_BUTTON={fire}"));
    if x.ds_plus_set {
        v.push(format!("APH_DUALSENSE_PLUS={}", o.ds_plus));
    }
    v.push(format!("APH_SWAP_SHOULDERS={}", o.shoulder_swap));
    v.push(format!(
        "APH_BLOOM={}",
        if o.bloom != 0 { "on" } else { "off" }
    ));
    v.push(format!(
        "APH_MSAA={}",
        if o.msaa != 0 { "2x" } else { "off" }
    ));
    v.push(format!(
        "APH_LOOK={}",
        if x.remastered {
            "remastered"
        } else {
            "classic"
        }
    ));
    let prewarm = if o.compile_shaders != 0 {
        crate::prewarm::Setting::AtStartup
    } else {
        crate::prewarm::Setting::Background
    };
    v.push(format!("APH_COMPILE_SHADERS={}", prewarm.value()));
    let texq = match o.tex_quality {
        2 => "low",
        1 => "medium",
        _ => "high",
    };
    v.push(format!("APH_TEX_QUALITY={texq}"));
    v.push(format!(
        "APH_CPU_MODE={}",
        if o.cpu_mode != 0 { "max" } else { "efficient" }
    ));
    v.push(format!("APH_PRESENT_PACE={}", o.present_pace));
    v.push(format!("APH_KBM={}", o.kbm));
    v.push(format!(
        "APH_MOUSE_SENS={:.2}",
        f64::from(o.mouse_sens) / 100.0
    ));
    v.push(format!("APH_MOUSE_INVERT_Y={}", o.mouse_invert));
    let mode = |t: c_int| if t != 0 { "toggle" } else { "hold" };
    v.push(format!("APH_AIM_MODE={}", mode(o.aim_toggle)));
    v.push(format!("APH_L1_MODE={}", mode(o.l1_toggle)));
    v.push(format!("APH_R1_MODE={}", mode(o.r1_toggle)));
    v.push(format!("APH_R2_MODE={}", mode(o.r2_toggle)));
    v.push(format!("APH_FOV={}", o.fov));
    v.push(format!("APH_CAM_DIST={}", o.cam_dist));
    let lang = usize::try_from(o.language)
        .ok()
        .and_then(|i| LANG_CODES.get(i))
        .unwrap_or(&"");
    v.push(format!("APH_LANGUAGE={lang}"));
    v.push(format!("APH_FPS_CAP={}", x.fps_cap));
    for (k, n) in [
        ("APH_START_SKIPS_MOVIES", o.start_skips_movies),
        ("APH_ALL_CUTSCENES_SKIPPABLE", o.all_cutscenes),
        ("APH_SPACE_FREE_LANDING", o.free_landing),
        ("APH_TOD_DISCOUNT", o.tod_discount),
        ("APH_POWER_PACK", o.power_pack),
        ("APH_CHEATS", o.cheats),
        ("APH_SAVE_UI", o.save_ui),
    ] {
        v.push(format!("{k}={n}"));
    }
    if cfg!(target_os = "android") {
        v.push(format!("APH_TOUCH={}", o.touch));
    }
    if x.hint_hz != 0 {
        v.push(format!("APH_REFRESH_HINT_HZ={}", x.hint_hz));
    }
    v
}

/// `void ph_host_options_env(rsx_host_options* out, int fps_cap)`: the options this
/// process's environment gives (`fps_cap` is the game's parse of `APH_FPS_CAP`).
///
/// # Safety
/// `out` points at a writable `rsx_host_options`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ph_host_options_env(out: *mut HostOptions, fps_cap: c_int) {
    let start = Startup {
        present_pace: crate::host_defaults::present_pace(),
        fps_cap,
    };
    let o = from_env(|k| std::env::var(k).ok(), start);
    if !out.is_null() {
        // SAFETY: as the caller promises.
        unsafe { out.write(o) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    fn env(pairs: &[(&str, &str)]) -> impl Fn(&str) -> Option<String> {
        let m: HashMap<String, String> = pairs
            .iter()
            .map(|(k, v)| ((*k).into(), (*v).into()))
            .collect();
        move |k| m.get(k).cloned()
    }

    const START: Startup = Startup {
        present_pace: true,
        fps_cap: 0,
    };

    #[test]
    fn c_number_parsing() {
        assert_eq!(atoi(" 42x"), 42);
        assert_eq!(atoi("-7"), -7);
        assert_eq!(atoi("abc"), 0);
        assert!((atof("1.5x") - 1.5).abs() < 1e-12);
        assert!((atof(".75") - 0.75).abs() < 1e-12);
        assert!((atof("2e1") - 20.0).abs() < 1e-12);
        assert!(atof("x").abs() < f64::EPSILON);
        assert_eq!(fmt_g(1.0), "1");
        assert_eq!(fmt_g(0.75), "0.75");
        assert_eq!(fmt_g(f64::from(0.3f32)), "0.3");
        assert_eq!(fmt_g(1.5), "1.5");
    }

    #[test]
    fn defaults_match_the_c_load() {
        let o = from_env(env(&[]), START);
        assert_eq!(o.display_mode, DISPLAY_WINDOWED);
        assert_eq!((o.win_w, o.win_h), (0, 0));
        assert_eq!((o.sharpness, o.brightness), (5, 0));
        assert!((o.res_scale - 1.0).abs() < f32::EPSILON);
        assert_eq!((o.discord, o.ds_speaker, o.ds_volume), (1, 1, 49));
        assert_eq!(
            (o.ds_haptic_vol, o.ds_rumble, o.ds_trig_str),
            (50, 100, 100)
        );
        assert_eq!((o.ds_plus, o.bloom, o.present_pace, o.kbm), (0, 1, 1, 1));
        assert_eq!(o.msaa, 0, "the scene's second sample is opt-in");
        assert_eq!((o.mouse_sens, o.fov, o.cam_dist), (100, 100, 100));
        assert_eq!((o.start_skips_movies, o.power_pack, o.save_ui), (1, 1, 1));
        assert_eq!((o.cheats, o.language, o.gen_), (0, 0, 1));
        assert_eq!(o.compile_shaders, 1, "prewarm defaults to at startup");
    }

    #[test]
    fn values_parse_and_clamp_like_the_c_load() {
        let o = from_env(
            env(&[
                ("PS3RECOMP_VK_FULLSCREEN", "1"),
                ("APH_WINDOW_SIZE", "2560x1440"),
                ("APH_UPSCALE", "SHARP"),
                ("APH_SHARPNESS", "99"),
                ("APH_RES_SCALE", "12"),
                ("APH_ANISO", "5"),
                ("APH_TRILINEAR", "1"),
                ("APH_DISCORD", "0"),
                ("APH_DS_SPK_VOL", "-3"),
                ("APH_TEX_QUALITY", "medium"),
                ("APH_BLOOM", "Off"),
                ("APH_CPU_MODE", "maximum"),
                ("APH_MOUSE_SENS", "0.333"),
                ("APH_AIM_MODE", "toggle"),
                ("APH_LANGUAGE", "de"),
                ("APH_CHEATS", "1"),
                ("APH_COMPILE_SHADERS", "background"),
            ]),
            Startup {
                present_pace: false,
                fps_cap: -2,
            },
        );
        assert_eq!(o.display_mode, DISPLAY_BORDERLESS);
        assert_eq!((o.win_w, o.win_h), (2560, 1440));
        assert_eq!((o.upscale, o.sharpness), (UPSCALE_SHARP, 10));
        assert!((o.res_scale - MOST_SCALE).abs() < f32::EPSILON);
        assert_eq!((o.aniso, o.trilinear, o.discord), (4, 1, 0));
        assert_eq!(
            (o.ds_volume, o.tex_quality, o.bloom, o.cpu_mode),
            (0, 1, 0, 1)
        );
        if crate::release::HIDE_UNFINISHED {
            let h = from_env(
                env(&[
                    ("APH_HDR", "on"),
                    ("APH_DUALSENSE_PLUS", "1"),
                    ("APH_DS_TRIGGERS", "0"),
                    ("APH_SKIP_CLANK", "1"),
                    ("APH_DS_SWAP", "0"),
                    ("APH_DS_RUMBLE", "30"),
                ]),
                START,
            );
            let d = from_env(env(&[]), START);
            assert_eq!(
                (h.hdr, h.skip_clank, h.ds_plus, h.ds_triggers),
                (d.hdr, 0, 1, 0),
                "the DualSense extras are the player's"
            );
            assert_eq!(
                (h.ds_swap, h.ds_rumble),
                (0, 30),
                "Fire button and Rumble stay the player's"
            );
        }
        assert_eq!((o.mouse_sens, o.aim_toggle, o.language), (33, 1, 3));
        assert_eq!((o.cheats, o.present_pace, o.fps_cap), (1, 0, -2));
        assert_eq!(o.compile_shaders, 0);
        let small = from_env(env(&[("APH_WINDOW_SIZE", "100x100")]), START);
        assert_eq!((small.win_w, small.win_h), (0, 0));
    }

    #[test]
    fn lines_round_trip_through_the_load() {
        let o = from_env(
            env(&[
                ("APH_DISPLAY_MODE", "fullscreen"),
                ("APH_WINDOW_SIZE", "1600x900"),
                ("APH_RES_SCALE", "0.75"),
                ("APH_MOUSE_SENS", "1.25"),
                ("APH_LANGUAGE", "fr"),
                ("APH_ARMOR_LOOK", "3"),
                ("APH_MSAA", "2x"),
            ]),
            START,
        );
        let x = Extra {
            ds_plus_set: false,
            remastered: true,
            fps_cap: "60",
            hint_hz: 0,
        };
        let l = lines(&o, x);
        let has = |s: &str| l.iter().any(|v| v == s);
        assert!(has("APH_DISPLAY_MODE=fullscreen"));
        assert!(has("APH_WINDOW_SIZE=1600x900"));
        assert!(has("APH_RES_SCALE=0.75"));
        assert!(has("APH_MOUSE_SENS=1.25"));
        assert!(has("APH_LANGUAGE=fr"));
        // MSAA, which the game hasn't offered: a saved value does nothing. `settings_save` leaves
        // hidden settings' lines as they are.
        assert_eq!(o.msaa, 0);
        assert!(has("APH_LOOK=remastered"));
        assert!(has("APH_FPS_CAP=60"));
        assert!(!l.iter().any(|v| v.starts_with("APH_DUALSENSE_PLUS=")));
        assert!(!l.iter().any(|v| v.starts_with("APH_REFRESH_HINT_HZ=")));
        // What the file says reads back as the same options.
        let back: HashMap<String, String> = l
            .iter()
            .filter_map(|s| s.split_once('='))
            .map(|(k, v)| (k.into(), v.into()))
            .collect();
        let again = from_env(move |k| back.get(k).cloned(), START);
        assert_eq!(again, o);
        let x = Extra {
            ds_plus_set: true,
            hint_hz: 50,
            ..x
        };
        let l = lines(&o, x);
        assert!(l.iter().any(|v| v == "APH_DUALSENSE_PLUS=0"));
        assert!(l.iter().any(|v| v == "APH_REFRESH_HINT_HZ=50"));
    }
}

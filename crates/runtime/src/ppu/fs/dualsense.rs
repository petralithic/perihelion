//! Aphelion's DualSense speaker routing, fed by cellFs reads.
//!
//! A Crack in Time streams its level dialogue and streamed sound effects out of PSARC archives
//! (`level_uncached.psarc`: `streaming_dialogue.us.dat`, `streaming_sound.dat`). When a .psarc
//! opens, its index is read and the file spans of those entries kept: kind 2 = dialogue,
//! 4 = streamed sounds. Each level's `resident_dialogue.<lang>.dat` (in `level_cached.psarc`;
//! the global one, /sound/global/, in `global_cached.psarc`) lists its lines and where each
//! starts in the matching `streaming_dialogue.<lang>.dat`. IGHW sections: 0x21200 = 64-byte
//! names (`ss1_qwar_tap_water_r.us`: level, speaker, ...), 0x21300 = name to line (u32 per name
//! from +0x10, low half), 0x21100 = line count at +4 and at +0x80 a pointer to the lines'
//! sorted u32 offsets.
//!
//! A dialogue read is then a known line, and its speaker decides: in the space sectors
//! everyone but Ratchet ("ratc", "ratchet") talks through the controller, the radio. Mr. Zurkon
//! ("zurk") talks through it anywhere: he is a weapon. Not speech: "aph_*" (the Aphelion's
//! boarding sounds) and "mus_*" stored with the lines, except `mus_ryno_1812` (global table), the
//! RYNO V's 1812 Overture: the game plays it as a line while the gun fires, so it goes to the
//! controller anywhere, above the RYNO's rockets, and stays on the TV too (owner, 0.9.7: "the
//! most iconic part of the weapon"). `APH_DS_DIALOGUE`: space (default), all (on foot too),
//! off.
//!
//! A line the controller plays starts with a read of its 48-byte VAG header ("VAGp", data size
//! at +12, sample rate at +16) right before its data; the controller's own player
//! ([`crate::audio::ds_player`]) plays it from the file, and the game's reads of its data are
//! zeroed, so the TV plays silence where the controller plays the line: moved, not doubled
//! (owner, v59; `APH_DS_LINES_ON_TV=1` keeps both). The game also reads whole files in 256 KB
//! staging chunks; no header read precedes those, so they are left alone. Streamed sounds
//! (kind 4) go the same way right after a routed `_stream` or Groovitron track starts
//! ([`stream_expect`], from the game's `stubs.cpp`).

use super::stream::Stream;
use super::{Open, env, host};
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::sync::atomic::{AtomicI32, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::SystemTime;

/// A dialogue or streamed-sound entry's span in an open archive.
#[derive(Clone, Default)]
pub struct Span {
    pub lo: u64,
    pub hi: u64,
    pub kind: i32,
    /// 1 for the space sectors' files (`levels/space_sector_N`), 0 other levels, -1 global.
    pub space: i32,
    /// Stored uncompressed, so a file position maps to an entry offset.
    pub raw: bool,
    /// The entry's dialogue line table ([`dlg_key`]).
    pub key: String,
}

/// The controller line a descriptor is reading (a file range): its reads are zeroed in guest
/// memory, unless `keep` (followed, not muted).
#[derive(Default)]
pub struct Mute {
    lo: u64,
    hi: u64,
    token: u32,
    keep: bool,
}

/// 2 for a dialogue stream, 4 for streamed sounds, 0 otherwise.
#[must_use]
pub fn psarc_kind(name: &str) -> i32 {
    if name.contains("streaming_dialogue") {
        2
    } else if name.contains("streaming_sound") {
        4
    } else {
        0
    }
}

/// "<dir>|<lang>" for .../<dir>/{resident,streaming}_dialogue.<lang>.dat, <dir> from "/built/"
/// or "/sound/" on, so an installed copy's path matches the PSARC entry's. Empty if the name
/// is neither.
#[must_use]
pub fn dlg_key(path: &str) -> String {
    let Some(d) = path.find("/built/").or_else(|| path.find("/sound/")) else {
        return String::new();
    };
    let Some(f) = path.rfind('/') else {
        return String::new();
    };
    if f < d {
        return String::new();
    }
    let file = &path[f..];
    let Some(b) = file.find("_dialogue.") else {
        return String::new();
    };
    if !file[1..].starts_with("resident_") && !file[1..].starts_with("streaming_") {
        return String::new();
    }
    let lang = &file[b + 10..];
    let Some(e) = lang.find('.') else {
        return String::new();
    };
    format!("{}|{}", &path[d..f], &lang[..e])
}

struct Table {
    key: String,
    off: Vec<u32>,
    name: Vec<String>,
}

static TABLES: Mutex<Vec<Table>> = Mutex::new(Vec::new());
/// Whether the level whose streams were read last is a space sector.
static IN_SPACE: AtomicI32 = AtomicI32::new(0);

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}

fn be32_at(d: &[u8], o: usize) -> u32 {
    d.get(o..o + 4)
        .map_or(0, |b| u32::from_be_bytes([b[0], b[1], b[2], b[3]]))
}

/// Reads a dialogue line table (`resident_dialogue.<lang>.dat`) and keeps it under `key`.
pub fn dlg_parse(key: &str, d: &[u8]) {
    let u32_ = |o: u64| usize::try_from(o).map_or(0, |o| be32_at(d, o));
    if d.len() < 0x40 || !d.starts_with(b"IGHW") {
        return;
    }
    let (mut names, mut nsize, mut map, mut lines) = (0u64, 0u64, 0u64, 0u64);
    for i in 0..u32_(8).min(16) {
        let s = 0x20 + u64::from(i) * 16;
        let (id, off, size) = (u32_(s), u64::from(u32_(s + 4)), u64::from(u32_(s + 12)));
        match id {
            0x21200 => (names, nsize) = (off, size),
            0x21300 => map = off,
            0x21100 => lines = off,
            _ => {}
        }
    }
    if names == 0 || map == 0 || lines == 0 {
        return;
    }
    let (cnt, p, nn) = (u32_(lines + 4), u64::from(u32_(lines + 0x80)), nsize / 64);
    let len = d.len() as u64;
    if cnt == 0
        || cnt > 100_000
        || p + 4 * u64::from(cnt) > len
        || u64::from(u32_(map)) != nn
        || names + nsize > len
    {
        return;
    }
    let off: Vec<u32> = (0..u64::from(cnt)).map(|k| u32_(p + 4 * k)).collect();
    let mut name = vec![String::new(); off.len()];
    for i in 0..nn {
        let m = u32_(map + 0x10 + 4 * i);
        let line = (m & 0xFFFF) as usize;
        if m >> 16 != 1 || line >= off.len() {
            continue;
        }
        let start = usize::try_from(names + i * 64).unwrap_or(usize::MAX);
        let raw = d.get(start..start + 64).unwrap_or_default();
        let end = raw.iter().position(|&b| b == 0).unwrap_or(raw.len());
        name[line] = String::from_utf8_lossy(&raw[..end]).into_owned();
    }
    {
        let mut t = lock(&TABLES);
        let table = Table {
            key: key.to_owned(),
            off,
            name,
        };
        match t.iter_mut().find(|t| t.key == key) {
            Some(old) => *old = table,
            None => t.push(table),
        }
    }
    eprintln!("[fs] dialogue lines {key}: {cnt}");
}

/// A comma list from the environment (or `default`), read once into `cell`.
fn list(cell: &'static OnceLock<Vec<String>>, name: &str, default: &str) -> &'static [String] {
    cell.get_or_init(|| {
        let v = env(name).filter(|v| !v.is_empty()).unwrap_or(default);
        v.split(',')
            .filter(|s| !s.is_empty())
            .map(str::to_owned)
            .collect()
    })
}

/// The dialogue line at file offset `at` of the table `key`: whether the controller plays it
/// (2) or not (0), the line's name (cut to 39 bytes, as the C kept it), and where the next
/// line starts (`u64::MAX` if unknown). `space`: the file's own level (-1 = global: the level
/// read last decides). Logs each line once, when a read reaches its start.
pub fn dlg_category(key: &str, at: u64, space: i32) -> (i32, String, u64) {
    static MODE: OnceLock<i32> = OnceLock::new();
    let mode = *MODE.get_or_init(
        || match env("APH_DS_DIALOGUE").and_then(|e| e.bytes().next()) {
            None | Some(b's' | b'S') => 1,
            Some(b'a' | b'A') => 2,
            Some(_) => 0,
        },
    );
    let in_space = if space >= 0 {
        space
    } else {
        IN_SPACE.load(Ordering::Relaxed)
    };
    let mut name = String::new();
    let mut start = false;
    let mut next = u64::MAX;
    if let Some(t) = lock(&TABLES).iter().find(|t| t.key == key) {
        // The last line starting at or before `at`.
        let (mut lo, mut hi) = (0usize, t.off.len());
        while hi - lo > 1 {
            let m = usize::midpoint(lo, hi);
            if u64::from(t.off[m]) <= at {
                lo = m;
            } else {
                hi = m;
            }
        }
        if let Some(&o) = t.off.get(lo) {
            if u64::from(o) <= at {
                name.clone_from(&t.name[lo]);
                start = at - u64::from(o) <= 0x30;
                if let Some(&n) = t.off.get(lo + 1) {
                    next = u64::from(n);
                }
            } else {
                next = u64::from(t.off[0]);
            }
        }
    }
    let (mut who, mut why) = (1, "unknown line");
    if !name.is_empty() {
        let t0 = name.split('_').next().unwrap_or("");
        // The second token only when a second '_' ends it.
        let t1 = name
            .split('_')
            .nth(1)
            .filter(|_| name.matches('_').count() >= 2)
            .unwrap_or("");
        if name.starts_with("mus_ryno_") {
            (who, why) = (2, "the RYNO V's music, a weapon");
        } else if t0 == "aph" || t0 == "mus" {
            (who, why) = (0, "not speech");
        } else if t1 == "ratc" || t1 == "ratchet" {
            (who, why) = (0, "Ratchet");
        } else if t1 == "zurk" {
            // Deployed, he talks like a gun: anywhere.
            (who, why) = (2, "Mr. Zurkon, a weapon");
        } else if t1 == "zoni" {
            // Their calls when caught (gen_zoni_*): anywhere (owner, v54).
            (who, why) = (2, "a Zoni");
        } else if t1 == "aphl" {
            // The ship's radio: at landings too (tom_aphl_plat_intro_*, owner, v69).
            (who, why) = (2, "the Aphelion");
        } else if t1 == "wgrum" || t1 == "agrum" {
            // GrummelNet (gen_wgrum_* weapons, gen_agrum_* armor), the vendors' and the weapon
            // level-up announcer. Recorded through the radio filter ("_r"), but he is the
            // HUD's voice, not a call: in space the TV lost him (RACiT 334785a, MIT).
            (who, why) = (0, "GrummelNet (vendor and level-up announcer)");
        } else {
            // Only those who call Ratchet over the radio, and the radio itself (APH_DS_RADIO,
            // speaker codes = the second token of a line name): the story's contacts and the
            // Aphelion, Kip's news, the stations' hosts and shows. v49-v53 sent everyone but
            // Ratchet, and the depot and station NPCs talked through the controller (owner,
            // v53). The game's own radio marks (v59): the ship radio's stations play "spc_*"
            // lines (space_radio_data.lua), and a line recorded through the radio filter ends
            // in "_r" (ss2_azi_family_r, the Valkyries' valk1_*_r, the smuggler's, the junk
            // dealers' and Terachnoids' calls, ...).
            static RADIO: OnceLock<Vec<String>> = OnceLock::new();
            let radio = list(
                &RADIO,
                "APH_DS_RADIO",
                "qwar,mqwar,azi,vors,nef,aphl,clnk,sig,kip,slag,maxz,dbot,mguy,pete,key,cari,libr",
            );
            let ok = radio.iter().any(|r| r == t1);
            let stem = name.split('.').next().unwrap_or("");
            if !ok && t0 == "spc" {
                why = "radio station";
            } else if !ok && stem.len() > 2 && stem.ends_with("_r") {
                why = "radio call (_r)";
            } else if ok {
                why = "radio";
            } else {
                (who, why) = (0, "not a radio contact");
            }
        }
    }
    // APH_DS_LINE_SKIP: lines kept on the TV whatever the rules above say (comma list of name
    // prefixes; default none). gen_zoni_misc001 was kept here from v67 ("a very very loud
    // zoniii ... very jarring" at every spawn, owner v66); v77 brings it back, quieter
    // (line_level): the owner missed it on the controller (v76).
    if who != 0 && !name.is_empty() {
        static SKIP: OnceLock<Vec<String>> = OnceLock::new();
        if list(&SKIP, "APH_DS_LINE_SKIP", "")
            .iter()
            .any(|s| name.starts_with(s.as_str()))
        {
            (who, why) = (0, "kept on the TV (APH_DS_LINE_SKIP)");
        }
    }
    let cat =
        if (who == 2 && mode != 0) || ((mode == 2 || (mode == 1 && in_space != 0)) && who != 0) {
            2
        } else {
            0
        };
    if start && !name.is_empty() {
        static SAID: Mutex<Vec<String>> = Mutex::new(Vec::new());
        let new = {
            let mut said = lock(&SAID);
            let seen = said.contains(&name);
            if !seen && said.len() < 400 {
                said.push(name.clone());
            }
            !seen && said.len() < 400
        };
        if new {
            #[allow(clippy::cast_precision_loss, reason = "a time for the log")]
            let cap = host::wav8_blocks() as f64 * 256.0 / 48000.0;
            eprintln!(
                "[ds-line] {name} ({}, {why}) -> {} (cap {cap:.2} s)",
                if in_space != 0 { "space" } else { "on foot" },
                if cat != 0 { "controller speaker" } else { "TV" }
            );
        }
    }
    (cat, super::path::cut(name, 40), next)
}

fn be(b: &[u8]) -> u64 {
    b.iter().fold(0, |v, &x| (v << 8) | u64::from(x))
}

/// Each archive's spans by host path, with the file's length and time when they were read.
type Indexes = BTreeMap<String, (u64, SystemTime, Arc<[Span]>)>;
static INDEXES: Mutex<Indexes> = Mutex::new(BTreeMap::new());

/// [`psarc_index`] for a read-only open of `hpath`, read once for as long as the file is the same.
///
/// A title may open an archive for every part of it: Tools of Destruction copies its levels to the
/// hard disk so, a megabyte an open, and each read the index and unpacked the line tables again.
pub fn psarc_index_once(who: &str, hpath: &str, f: &Stream) -> Arc<[Span]> {
    let stamp = f.stamp();
    if let Some((len, time)) = stamp
        && let Some((l, t, spans)) = lock(&INDEXES).get(hpath)
        && (*l, *t) == (len, time)
    {
        return spans.clone();
    }
    let spans: Arc<[Span]> = psarc_index(who, f).into();
    if let Some((len, time)) = stamp {
        lock(&INDEXES).insert(hpath.to_owned(), (len, time, spans.clone()));
    }
    spans
}

/// Forgets the index of `hpath`, which is about to be written: a host may be late to change the
/// file's time.
pub fn psarc_forget(hpath: &str) {
    lock(&INDEXES).remove(hpath);
}

/// Reads an archive's index at open: the spans of its dialogue and streamed-sound entries, and
/// the dialogue line tables it holds. Nothing for a file that is not a PSARC. `who` names the
/// descriptor's guest path in the log.
pub fn psarc_index(who: &str, f: &Stream) -> Vec<Span> {
    let mut h = [0u8; 32];
    if f.read_at(&mut h, 0).ok() != Some(32) || !h.starts_with(b"PSAR") {
        return Vec::new();
    }
    let (toc_len, ent, n, block) = (
        be(&h[12..16]),
        be(&h[16..20]),
        be(&h[20..24]),
        be(&h[24..28]),
    );
    if !(32..=(64 << 20)).contains(&toc_len)
        || ent < 30
        || n == 0
        // The block sizes below size buffers; real archives use 64 KB.
        || !(1..=16 << 20).contains(&block)
        || n * ent > toc_len - 32
    {
        return Vec::new();
    }
    let mut toc = vec![0u8; usize::try_from(toc_len - 32).unwrap_or(0)];
    if f.read_at(&mut toc, 32).ok() != Some(toc.len()) {
        return Vec::new();
    }
    let nb = if block <= 0x1_0000 {
        2
    } else if block <= 0x100_0000 {
        3
    } else {
        4
    };
    let zt_at = usize::try_from(n * ent).unwrap_or(usize::MAX);
    let zt = &toc[zt_at..];
    let nz = (zt.len() / nb) as u64;
    let zsz = |i: u64| -> u64 {
        if i >= nz {
            return block;
        }
        let at = usize::try_from(i).unwrap_or(0) * nb;
        match be(&zt[at..at + nb]) {
            0 => block,
            v => v,
        }
    };
    let entry = |i: u64| &toc[usize::try_from(i * ent).unwrap_or(0)..];
    let e_idx = |i: u64| be(&entry(i)[16..20]);
    let e_len = |i: u64| be(&entry(i)[20..25]);
    let e_off = |i: u64| be(&entry(i)[25..30]);
    // An entry's bytes, block by block: a block of the size it would have uncompressed is
    // stored, any other is zlib.
    let read_entry = |i: u64, len: u64| -> Vec<u8> {
        let mut out = Vec::new();
        let mut at = e_off(i);
        let mut raw = Vec::new();
        let mut b = 0;
        while (out.len() as u64) < len {
            let c = zsz(e_idx(i) + b);
            let want = (len - out.len() as u64).min(block);
            raw.resize(usize::try_from(c).unwrap_or(0), 0);
            if f.read_at(&mut raw, at).ok() != Some(raw.len()) {
                break;
            }
            at += c;
            b += 1;
            if c == want {
                out.extend_from_slice(&raw);
            } else {
                let mut z = flate2::Decompress::new(true);
                let mut dec = vec![0u8; usize::try_from(block).unwrap_or(0)];
                match z.decompress(&raw, &mut dec, flate2::FlushDecompress::Finish) {
                    Ok(flate2::Status::StreamEnd) => {
                        out.extend_from_slice(&dec[..usize::try_from(z.total_out()).unwrap_or(0)]);
                    }
                    _ => break,
                }
            }
        }
        out
    };
    // The manifest (entry 0): the names of entries 1.., one per line.
    let mlen = e_len(0);
    let man = if mlen != 0 && mlen < (8 << 20) {
        read_entry(0, mlen)
    } else {
        Vec::new()
    };
    let man = String::from_utf8_lossy(&man);
    let mut spans = Vec::new();
    let mut names = man.split('\n');
    for i in 1..n {
        let Some(name) = names.next() else { break };
        let (len, off) = (e_len(i), e_off(i));
        if name.contains("/resident_dialogue.") && len != 0 && len < (4 << 20) {
            // A dialogue line table.
            let key = dlg_key(name);
            let data = read_entry(i, len);
            if !key.is_empty() && data.len() as u64 == len {
                dlg_parse(&key, &data);
            }
            continue;
        }
        let kind = psarc_kind(name);
        if kind == 0 {
            continue;
        }
        let ext: u64 = (0..len.div_ceil(block)).map(|b| zsz(e_idx(i) + b)).sum();
        let space = if name.contains("/levels/space_sector_") {
            1
        } else if name.contains("/levels/") {
            0
        } else {
            -1
        };
        spans.push(Span {
            lo: off,
            hi: off + ext,
            kind,
            space,
            raw: ext == len,
            key: super::path::cut(dlg_key(name), 64),
        });
        eprintln!("[fs] {who}: {name} at {off:#X} ({ext} bytes) -> DualSense routing kind {kind}");
    }
    spans
}

/// What a read at `pos` serves: the descriptor's own file's kind, else its archive span's.
fn read_kind(o: &Open, pos: u64) -> i32 {
    match psarc_kind(&o.path) {
        0 => o
            .spans
            .iter()
            .find(|s| (s.lo..s.hi).contains(&pos))
            .map_or(0, |s| s.kind),
        k => k,
    }
}

struct Expect {
    owner: u32,
    level: f32,
    t: u64,
    name: String,
}
static EXPECT: Mutex<Expect> = Mutex::new(Expect {
    owner: 0,
    level: 0.0,
    t: 0,
    name: String::new(),
});

/// `aph_ds_stream_expect`: the DualSense level for a sound the game starts; the next streamed
/// sound header read within 2 s plays on the controller.
pub fn stream_expect(owner: u32, level: f32, name: &str) {
    let mut e = lock(&EXPECT);
    *e = Expect {
        owner,
        level,
        t: host::qpc_us(),
        name: super::path::cut(name.to_owned(), 48),
    };
}

#[derive(Default)]
struct Recent {
    name: String,
    t: u64,
    token: u32,
}
static RECENT: Mutex<(Vec<Recent>, usize)> = Mutex::new((Vec::new(), 0));

/// The copy of the line `name` that started within a second of `now`: its token, else what
/// `start` answers, which is remembered. `None` when `start` couldn't: nothing is remembered,
/// so the game's next try plays it. `recent` stays locked across `start`: another reader of the
/// same line waits for the token instead of following line 0.
fn once(
    recent: &Mutex<(Vec<Recent>, usize)>,
    name: &str,
    now: u64,
    start: impl FnOnce() -> Option<u32>,
) -> Option<u32> {
    let mut r = lock(recent);
    let (recent, next) = &mut *r;
    recent.resize_with(8, Recent::default); // none before the first line
    let short = super::path::cut(name.to_owned(), 48);
    if let Some(d) = recent
        .iter()
        .find(|d| d.t != 0 && now.wrapping_sub(d.t) < 1_000_000 && d.name == short)
    {
        return Some(d.token);
    }
    let token = start()?;
    recent[*next] = Recent {
        name: short,
        t: now,
        token,
    };
    *next = (*next + 1) % 8;
    Some(token)
}

/// A VAG header `h` just read at file position `pos`: plays the ADPCM that follows it, read
/// from the file here. A line (`token` given) gets the player's copy that follows the game's
/// reads of it. True if it played (or the same line just did).
fn play(
    o: &Open,
    pos: u64,
    h: &[u8],
    level: f32,
    owner: u32,
    name: &str,
    token: Option<&mut u32>,
) -> bool {
    let bytes = u32::try_from(be(&h[12..16])).unwrap_or(0);
    let rate = u32::try_from(be(&h[16..20])).unwrap_or(0);
    if !(16..=16 << 20).contains(&bytes) || !(4000..=96000).contains(&rate) {
        return false;
    }
    static DBG: OnceLock<bool> = OnceLock::new();
    if *DBG.get_or_init(|| env("APH_DS_DEBUG").is_some_and(|e| e.starts_with('1'))) {
        static NL: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        if NL.fetch_add(1, Ordering::Relaxed) < 60 {
            let hx = h[..48].iter().fold(String::new(), |mut s, b| {
                let _ = write!(s, "{b:02X}");
                s
            });
            eprintln!("[ds-dbg] VAG header of {name}: {}", &hx[..hx.len().min(99)]);
        }
    }
    // The same line again within a second (the game reads a line's header once per emitter or
    // retry: three reads for gen_zoni_misc001 at a spawn): one copy on the controller, not
    // three stacked at full level. Its TV reads are still muted.
    let line = token.is_some();
    let played = once(&RECENT, name, host::qpc_us(), || {
        let mut d = vec![0u8; bytes as usize];
        if lock(&o.stream).read_at(&mut d, pos + 48).ok() != Some(d.len()) {
            return None;
        }
        // The game starts the line ~70 ms after it reads it (its stream buffers first; a capture
        // matched our copy to the TV's at +69..75 ms): APH_DS_LINE_DELAY_MS, default 70.
        static DELAY: OnceLock<u32> = OnceLock::new();
        let delay = *DELAY.get_or_init(|| {
            env("APH_DS_LINE_DELAY_MS").map_or(70, |e| u32::try_from(super::atoll(e)).unwrap_or(0))
        });
        if line {
            // Not played (the player is full): the TV keeps it.
            host::ds_line(&d, rate, level, delay, name)
        } else {
            host::ds_adpcm(&d, rate, level, owner, delay, name).then_some(0)
        }
    });
    if let (Some(t), Some(played)) = (token, played) {
        *t = played;
    }
    played.is_some()
}

/// The controller lines' level: `APH_DS_LINE_LEVEL` (default 0.63, the game's own dialogue gain
/// on the TV centre), the ship radio's stations ("spc_*": DJs, ads, news) `APH_DS_RADIO_LEVEL`
/// of that (default 0.35: "just too loud ... maybe 30-40 percent", owner, v59). Mr. Zurkon's
/// lines ("_zurk_") 1.15x since v69: the one weapon above the others' baseline (owner, v68).
fn line_level(line: &str) -> f32 {
    static LV: OnceLock<(f32, f32)> = OnceLock::new();
    let (lv, radio) = *LV.get_or_init(|| {
        (
            env("APH_DS_LINE_LEVEL").map_or(0.63, super::atof),
            env("APH_DS_RADIO_LEVEL").map_or(0.35, super::atof),
        )
    });
    if line.contains("_zurk_") {
        lv * 1.15
    } else if line.starts_with("mus_ryno_") {
        // The RYNO V's overture: over its rockets (0.30).
        lv * 1.45
    } else if line.starts_with("gen_zoni_misc001") {
        // The spawn and collect "weee" (v77): present, not jarring.
        lv * 0.55
    } else if line.starts_with("spc_") {
        lv * radio
    } else {
        lv
    }
}

/// After a cellFsRead of `got` (the bytes now in guest memory) at file position `pos`: routes
/// a dialogue line or streamed sound to the controller and mutes the TV's copy.
pub fn after_read(o: &Open, pos: u64, got: &mut [u8]) {
    if got.is_empty() || !host::ds_enabled() {
        return;
    }
    let kind = read_kind(o, pos);
    let sp = o.spans.iter().find(|s| (s.lo..s.hi).contains(&pos));
    let space = sp.map_or_else(
        || {
            if o.path.contains("/levels/space_sector_") {
                1
            } else if o.path.contains("/levels/") {
                0
            } else {
                -1
            }
        },
        |s| s.space,
    );
    if kind != 0 && space >= 0 {
        IN_SPACE.store(space, Ordering::Relaxed);
    }
    let header = got.len() == 48 && got.starts_with(b"VAGp");
    if kind == 2 && header {
        let key = sp.map_or_else(|| dlg_key(&o.path), |s| s.key.clone());
        let known = sp.is_none_or(|s| s.raw);
        let at = sp.map_or(pos, |s| pos - s.lo);
        let (cat, line, _) = dlg_category(if known { &key } else { "" }, at, space);
        *lock(&o.mute) = Mute::default();
        let mut token = 0;
        if cat != 0
            && !line.is_empty()
            && play(o, pos, got, line_level(&line), 0, &line, Some(&mut token))
        {
            static KEEP: OnceLock<bool> = OnceLock::new();
            let keep =
                *KEEP.get_or_init(|| env("APH_DS_LINES_ON_TV").is_some_and(|e| e.starts_with('1')));
            // Music (the RYNO V's overture) plays on both: its reads are followed for the
            // controller's copy, not zeroed.
            let music = line.starts_with("mus_");
            if !keep || music {
                let lo = pos + 48;
                *lock(&o.mute) = Mute {
                    lo,
                    hi: lo + be(&got[12..16]),
                    token,
                    keep: music,
                };
            }
        }
    } else {
        let m = lock(&o.mute);
        if m.hi > m.lo {
            let (a, b) = (pos, pos + got.len() as u64);
            let (lo, hi) = (a.max(m.lo), b.min(m.hi));
            if lo < hi {
                if !m.keep {
                    let (s, e) = (
                        usize::try_from(lo - a).unwrap_or(0),
                        usize::try_from(hi - a).unwrap_or(0),
                    );
                    got[s..e].fill(0);
                }
                host::ds_line_read(m.token, u32::try_from(hi - m.lo).unwrap_or(u32::MAX));
            }
        }
    }
    if kind == 4 && header {
        let e = {
            let mut e = lock(&EXPECT);
            if e.t == 0 {
                return;
            }
            let fresh = host::qpc_us().wrapping_sub(e.t) < 2_000_000;
            e.t = 0;
            fresh.then(|| (e.owner, e.level, e.name.clone()))
        };
        if let Some((owner, level, name)) = e {
            play(o, pos, got, level, owner, &name, None);
        }
    }
}

#[cfg(test)]
mod line_tests {
    use super::{Mutex, once};

    #[test]
    fn a_line_that_could_not_be_read_is_tried_again() {
        let recent = Mutex::new((Vec::new(), 0));
        assert_eq!(once(&recent, "line", 1_000, || None), None);
        // The game's retry plays it; the copies right after it follow the same one.
        assert_eq!(once(&recent, "line", 2_000, || Some(7)), Some(7));
        assert_eq!(
            once(&recent, "line", 3_000, || panic!("played twice")),
            Some(7)
        );
        assert_eq!(once(&recent, "line", 2_000_000, || Some(8)), Some(8));
    }

    #[test]
    fn a_second_reader_gets_the_first_ones_token() {
        let recent = Mutex::new((Vec::new(), 0));
        let (started, wait) = std::sync::mpsc::channel();
        std::thread::scope(|s| {
            s.spawn(|| {
                once(&recent, "line", 1_000, || {
                    started.send(()).unwrap();
                    std::thread::sleep(std::time::Duration::from_millis(50));
                    Some(7)
                })
            });
            wait.recv().unwrap();
            assert_eq!(once(&recent, "line", 1_001, || Some(9)), Some(7));
        });
    }
}

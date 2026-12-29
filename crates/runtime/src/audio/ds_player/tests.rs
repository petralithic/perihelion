use super::*;

/// Guest memory from 0x10000 on, with one bank.
struct Mem(Vec<u8>);

const BANK: u32 = 0x1_0000;
const SOUNDS: u32 = 0x1_0100;
const TONES: u32 = 0x1_1000;
const GRAINS_AT: u32 = 0x1_2000;
const SAMPLES_AT: u32 = 0x2_0000;

impl Guest for Mem {
    fn copy(&self, ea: u32, out: &mut [u8]) {
        out.copy_from_slice(&self.0[(ea - BANK) as usize..][..out.len()]);
    }
}

const fn op(kind: u8, arg: u32) -> u32 {
    (kind as u32) << 24 | arg
}

/// Loud frames, ending with `end`'s flags.
fn adpcm(frames: usize, end: u8) -> Vec<u8> {
    let mut d: Vec<u8> = (0..frames)
        .flat_map(|_| {
            let mut f = [0x77u8; FRAME];
            (f[0], f[1]) = (2, 0);
            f[9..].fill(0x99);
            f
        })
        .collect();
    d[(frames - 1) * FRAME + 1] = end;
    d
}

impl Mem {
    /// A bank of `sounds`, each its grains (operation, delay), and tones 0 to 5 at 48 kHz with
    /// samples of 100, 200, ... frames.
    fn new(sounds: &[&[(u32, u32)]]) -> Self {
        let mut m = Self(vec![0; 0x5_0000]);
        m.put(BANK, b"klBS");
        m.word(BANK + 0x14, sounds.len() as u32);
        m.word(BANK + 0x1C, SOUNDS);
        m.word(BANK + 0x34, TONES);
        let mut at = GRAINS_AT;
        for (i, grains) in (0..).zip(sounds) {
            m.put(SOUNDS + i * 12, &[127, 0, 0, 0, grains.len() as u8]);
            m.word(SOUNDS + i * 12 + 8, at);
            for &(op, delay) in *grains {
                m.word(at, op);
                m.word(at + 4, delay);
                at += 8;
            }
        }
        let mut at = SAMPLES_AT;
        for i in 0..6 {
            let d = adpcm((i as usize + 1) * 100, END);
            // Volume 127, note 60 of a 48 kHz base, an octave of bend each way.
            m.put(TONES + i * 24, &[0, 127, 196, 0, 0, 0, 0, 0, 12, 12]);
            m.word(TONES + i * 24 + 16, at);
            m.word(TONES + i * 24 + 20, d.len() as u32);
            m.put(at, &d);
            at += d.len() as u32;
        }
        m
    }
    fn put(&mut self, ea: u32, b: &[u8]) {
        self.0[(ea - BANK) as usize..][..b.len()].copy_from_slice(b);
    }
    fn word(&mut self, ea: u32, v: u32) {
        self.put(ea, &v.to_be_bytes());
    }
}

const fn tone(i: u32) -> u32 {
    op(kind::TONE, i * 24)
}

fn player() -> Player {
    Player::new(Levels {
        short: 0.0,
        ..Levels::default()
    })
}

fn request(sound: u32, owner: u32) -> Request {
    Request {
        bank: BANK,
        sound,
        volume: 1.0,
        speaker: 1.0,
        felt: 0.0,
        owner,
        handle: None,
        name: "a sound".into(),
        depth: 0,
    }
}

/// Renders `ms`; the peak.
fn run(p: &mut Player, m: &Mem, ms: usize) -> f32 {
    let mut peak = 0.0f32;
    for _ in 0..ms {
        let (mut s, mut f) = ([0.0; 48], [0.0; 48]);
        p.render(m, &mut s, &mut f);
        peak = s.iter().fold(peak, |p, x| p.max(x.abs()));
    }
    peak
}

/// The frames of the samples playing, which name the tones here.
fn playing(p: &Player) -> Vec<usize> {
    p.voices.iter().flatten().map(|v| v.position().1).collect()
}

/// Groups of one tone: the C counted the picking grain as the group's first, so it always ended
/// on the last group, whichever it had picked.
#[test]
fn a_picked_group_is_the_one_that_plays() {
    let groups = [
        (op(kind::RAND_PLAY, 0x04_01_00), 0),
        (tone(0), 0),
        (tone(1), 0),
        (tone(2), 0),
        (tone(3), 0),
        (tone(5), 0),
    ];
    let m = Mem::new(&[&groups]);
    let mut p = player();
    let mut seen = HashSet::new();
    for _ in 0..40 {
        p.voices.fill_with(|| None);
        assert!(p.start(&m, request(0, 0)));
        let now = playing(&p);
        // One of the four, then what follows them.
        assert_eq!((now.len(), now[1]), (2, 600));
        seen.insert(now[0]);
    }
    assert_eq!(seen, HashSet::from([100, 200, 300, 400]));
}

#[test]
fn a_cycle_takes_whole_groups_in_turn() {
    let groups = [
        (op(kind::PLAY_CYCLE, 0x02_02_00), 0),
        (tone(0), 0),
        (tone(1), 0),
        (tone(2), 0),
        (tone(3), 0),
    ];
    let m = Mem::new(&[&groups]);
    let mut p = player();
    for want in [[100, 200], [300, 400], [100, 200]] {
        p.voices.fill_with(|| None);
        p.start(&m, request(0, 0));
        assert_eq!(playing(&p), want);
    }
}

#[test]
fn a_record_does_not_repeat_its_last_picks() {
    let groups = [
        (op(kind::RAND_PLAY_RECORD, 0x800), 0),
        (tone(0), 0),
        (tone(1), 0),
        (tone(2), 0),
    ];
    let mut m = Mem::new(&[&groups]);
    m.put(TONES + 0x800, &[3, 1, 0, 2]);
    let mut p = player();
    let mut last = [0; 2];
    for _ in 0..30 {
        p.voices.fill_with(|| None);
        p.start(&m, request(0, 0));
        let now = playing(&p);
        assert_eq!(now.len(), 1);
        assert!(!last.contains(&now[0]));
        last = [now[0], last[0]];
    }
}

/// The C added the random ticks to a counter that the next grain ran past, or set again.
#[test]
fn a_random_delay_delays() {
    let m = Mem::new(&[&[(op(kind::RAND_DELAY, 200), 24), (tone(0), 0)]]);
    let mut p = player();
    let mut waits = HashSet::new();
    for _ in 0..8 {
        p.voices.fill_with(|| None);
        p.start(&m, request(0, 0));
        let mut ms = 0;
        while playing(&p).is_empty() {
            run(&mut p, &m, 1);
            ms += 1;
            assert!(ms < 1000);
        }
        // 24 ticks are 100 ms, 200 more 833.
        assert!((99..=935).contains(&ms), "{ms}");
        waits.insert(ms);
    }
    assert!(waits.len() > 4);
}

/// The C's depth was lost at each start: a sound that names itself took all 32 scripts.
#[test]
fn a_sound_that_starts_itself_leaves_room() {
    let mut m = Mem::new(&[&[(op(kind::START_CHILD, 0x900), 0), (tone(0), 240)]]);
    m.word(TONES + 0x900, 127);
    m.word(TONES + 0x90C, 0);
    let mut p = player();
    p.start(&m, request(0, 0));
    assert_eq!(
        p.scripts.iter().flatten().count(),
        1 + usize::from(MAX_DEPTH)
    );
}

/// A stopped sound's voices fade for 30 ms after its script is gone. The C left them tied to the
/// slot, and the next sound there bent them and waited for them.
#[test]
fn a_new_sound_leaves_the_stopped_ones_voices_alone() {
    let m = Mem::new(&[
        &[(tone(5), 0), (op(kind::NULL, 0), 1000)],
        &[(op(kind::BEND, 0x7F_00_00), 0), (op(kind::NULL, 0), 1000)],
    ]);
    let mut p = player();
    p.start(&m, request(0, 1));
    p.stop(1);
    p.start(&m, request(1, 2));
    let v = p.voices[0].as_ref().unwrap();
    assert!(v.fading() && v.step == 1.0, "{}", v.step);
}

#[test]
fn a_release_part_plays_when_the_sound_is_stopped() {
    let m = Mem::new(&[&[(tone(5), 0), (op(kind::ON_STOP, 0), 0), (tone(0), 0)]]);
    let mut p = player();
    p.start(&m, request(0, 1));
    run(&mut p, &m, 20);
    assert_eq!(playing(&p), [600]);
    p.stop(1);
    run(&mut p, &m, 40);
    assert_eq!(playing(&p), [100]);
}

fn voice(name: &str, delay_ms: u32) -> Voice {
    sampled(&adpcm(4000, END), 24_000, 1.0, 7, delay_ms, name).unwrap()
}

/// The C played the first 30 ms of a sound stopped during its delay.
#[test]
fn a_sound_stopped_before_it_starts_is_not_heard() {
    let m = Mem::new(&[]);
    let mut p = player();
    p.sample(voice("late", 70));
    p.stop(7);
    assert_eq!(run(&mut p, &m, 200), 0.0);
}

/// The C answered with a token all the same, and the TV's copy was silenced too.
#[test]
fn a_line_with_no_room_is_left_to_the_tv() {
    let mut p = player();
    for _ in 0..VOICES {
        assert!(p.line(voice("a line", 0), 24_000).is_some());
    }
    assert_eq!(p.line(voice("one more", 0), 24_000), None);
}

#[test]
fn a_full_player_drops_the_oldest_effect_and_no_line() {
    let m = Mem::new(&[]);
    let mut p = player();
    p.line(voice("the line", 0), 24_000);
    for i in 1..VOICES {
        p.sample(voice(&format!("effect {i}"), 0));
        run(&mut p, &m, 1);
    }
    assert!(p.sample(voice("new", 0)));
    let names: Vec<_> = p
        .voices
        .iter()
        .flatten()
        .map(|v| v.name.to_string())
        .collect();
    assert!(names.contains(&"the line".into()) && !names.contains(&"effect 1".into()));
}

/// The C looked for a weapon's mark in the first 31 characters only.
#[test]
fn the_end_of_speech_spares_weapons_lines() {
    let mut p = player();
    p.line(
        voice("gen_a_rather_long_level_name_here_zurk_taunt", 0),
        24_000,
    );
    p.line(voice("gen_a_story_line", 0), 24_000);
    p.stop_lines(false);
    let fading: Vec<_> = p.voices.iter().flatten().map(Voice::fading).collect();
    assert_eq!(fading, [false, true]);
}

#[test]
fn a_line_holds_while_the_game_pauses_and_past_what_it_read() {
    let m = Mem::new(&[]);
    let mut p = player();
    let token = p.line(voice("a line", 0), 24_000).unwrap();
    run(&mut p, &m, 500);
    let at = |p: &Player| p.voices[0].as_ref().unwrap().position().0;
    // A pause of a moment, as at every stream's start, is none.
    let now = p.clock;
    p.pause.set(3, true, now);
    run(&mut p, &m, 100);
    p.pause.set(3, false, now);
    let before = at(&p);
    run(&mut p, &m, 100);
    assert!(at(&p) > before + 70);
    let now = p.clock;
    p.pause.set(3, true, now);
    run(&mut p, &m, 300);
    let held = at(&p);
    assert_eq!(run(&mut p, &m, 500), 0.0);
    assert_eq!(at(&p), held);
    p.pause.set(3, false, now);
    run(&mut p, &m, 100);
    assert!(at(&p) > held);
    // Read as far as it has got, it runs 2 s (1714 frames) on, then waits.
    p.line_read(token, (at(&p) * FRAME) as u32);
    let read = at(&p);
    run(&mut p, &m, 2600);
    assert!((1714..1760).contains(&(at(&p) - read)), "{}", at(&p) - read);
}

#[test]
fn a_sound_gone_from_the_game_ends_after_two_looks() {
    let mut m = Mem::new(&[&[(tone(5), 0), (op(kind::NULL, 0), 10_000)]]);
    // SCREAM's globals at 0x40000: type 1's table of handlers, 4 of 0x20 bytes.
    let (globals, types, table, handlers) = (0x4_0000, 0x4_1000, 0x4_2000, 0x4_3000);
    m.word(globals - 0x7FFC, types);
    m.word(types + 4, table);
    m.word(table + 8, 4);
    m.word(table + 0xC, 0x20);
    m.word(table + 0x10, handlers);
    let handle = 0x0102_0033;
    m.word(handlers + 2 * 0x20, handle);
    let mut p = player();
    p.start(&m, request(0, 1));
    p.bind(1, handle, globals);
    run(&mut p, &m, 100);
    assert!(p.scripts[0].is_some());
    m.word(handlers + 2 * 0x20, handle + 1);
    run(&mut p, &m, 45);
    assert!(p.scripts[0].is_none() && p.voices[0].as_ref().is_none_or(Voice::fading));
}

#[test]
fn a_loud_sample_is_held_to_the_ceiling_and_a_quiet_one_lifted() {
    let l = Levels::default();
    let loud = Loudness {
        short: 0.4,
        long: 0.25,
    };
    assert!((l.ceiling(loud) - 0.4).abs() < 1e-6, "by its 400 ms");
    let mut m = Mem::new(&[&[(tone(5), 0)]]);
    m.put(TONES + 5 * 24 + 1, &[4]);
    let mut p = Player::new(l);
    for (name, lifted) in [("pistol_fire", true), ("ambient_hum", false)] {
        let mut r = request(0, 0);
        r.name = name.into();
        p.scripts.fill_with(|| None);
        p.start(&m, r);
        // The script is over at once, so look at a held one.
        let sc = Script {
            name: name.into(),
            ..script_of(&m)
        };
        assert_eq!(p.lift(&m, &sc) > 1.5, lifted, "{name}");
    }
}

/// Sound 0 of `m`, before it runs.
fn script_of(m: &Mem) -> Script {
    let mut grains = [Grain::default(); GRAINS];
    grains[0].op = r32(m, GRAINS_AT).unwrap();
    Script {
        name: "".into(),
        bank: BANK,
        tones: TONES,
        grains,
        len: 1,
        pc: 0,
        state: State::Counting(0),
        pick: None,
        loop_pc: None,
        stopping: false,
        ticks: 0,
        bend: 0.0,
        reg: [0; 4],
        volume: 1.0,
        speaker: 1.0,
        felt: 0.0,
        lift: 1.0,
        owner: 0,
        handle: None,
        missing: false,
        depth: 0,
    }
}

/// Sounds left in a closed player played when the controller was next opened.
#[test]
fn a_closed_player_keeps_and_takes_nothing() {
    let sound = [[
        0, 0, 0x77, 0x77, 0x77, 0x77, 0x77, 0x77, 0, 0, 0, 0, 0, 0, 0, 0,
    ]; 64];
    let data = sound.as_flattened();
    let playing = || super::lock().voices.iter().flatten().count();
    super::enable(true);
    assert!(super::adpcm(data, 48_000, 1.0, 1, 0, "left over"));
    assert_eq!(playing(), 1);
    super::enable(false);
    assert_eq!(playing(), 0);
    assert!(super::line(data, 48_000, 1.0, 0, "late").is_none());
    assert_eq!(playing(), 0);
}

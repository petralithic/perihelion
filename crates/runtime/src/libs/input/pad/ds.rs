//! DualSense and DualShock 4 extras on SDL's HID driver: the player LED and light bar, the
//! motion sensors as the PS3 Sixaxis reports them, the DualSense's adaptive triggers and
//! speaker, and the trigger "kick" while the game rumbles.
//!
//! "Fire button = R2" (Settings, or `APH_FIRE_ON_R2`): R2 fires and the game's R2 moves to
//! R1 ([`super::remap`]). With it the DualSense's R2 is a weapon trigger (resistance that gives
//! way with a click) and L2 an even resistance; without it both are light. Without DualSense
//! Plus (Settings) a DualSense gets no DualSense output at all and reads as any controller.

use super::host::{Host, kind};
use super::{Pad, ports};
use crate::ds_trigger::{Effect, feedback, vibration, weapon};
use crate::host_options::HostOptions;

/// The DualSense output state.
#[derive(Default)]
pub struct Ds {
    /// The R2 vibration amplitude now, per port (0: the weapon resistance).
    pub kick: [i32; ports::HOST],
    pub kick_ms: [u64; ports::HOST],
    /// The effect last sent per port and trigger (R2, L2); `[0] == 0` none yet.
    want: [[Effect; 2]; ports::HOST],
    applied: [(bool, bool, bool); ports::HOST],
    readback: Readback,
    exit_hook: bool,
}

#[derive(Default)]
struct Readback {
    /// 0 not open yet, 1 open, -1 unavailable.
    state: i32,
    next: u64,
    miss: [u32; 2],
    confirmed: [bool; 2],
    resent: u32,
}

/// SDL's 47-byte effect report with one or both trigger blocks.
fn report(r2: Option<Effect>, l2: Option<Effect>) -> [u8; 47] {
    let mut st = [0u8; 47];
    if let Some(e) = r2 {
        st[0] |= 0x04;
        st[10..21].copy_from_slice(&e);
    }
    if let Some(e) = l2 {
        st[0] |= 0x08;
        st[21..32].copy_from_slice(&e);
    }
    st
}

/// "Fire button = R2" on controller `port`: the setting (or `APH_FIRE_ON_R2`) and a pad there.
pub fn swap(h: &dyn Host, o: &HostOptions, port: usize) -> bool {
    match super::config().fire_on_r2 {
        Some(f) => f,
        None => o.ds_swap != 0 && h.snapshot(port).is_some(),
    }
}

/// R2 fires: Fire on R2 and the shoulder swap don't cancel out.
pub fn fire_r2(h: &dyn Host, o: &HostOptions, port: usize) -> bool {
    swap(h, o, port) != (o.shoulder_swap != 0)
}

impl Ds {
    /// Sends an effect report, remembering its trigger blocks for the readback.
    fn send(&mut self, h: &dyn Host, port: usize, st: &[u8; 47]) {
        if st[0] & 0x04 != 0 {
            self.want[port][0].copy_from_slice(&st[10..21]);
        }
        if st[0] & 0x08 != 0 {
            self.want[port][1].copy_from_slice(&st[21..32]);
        }
        if !h.send_effect(port, st) {
            static FAILS: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            if FAILS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 10 {
                eprintln!("[ds-trigger] effect not sent: {}", h.error());
            }
        }
    }

    /// The triggers for the layout in use (`clear`: off).
    fn send_triggers(&mut self, h: &dyn Host, o: &HostOptions, port: usize, clear: bool) {
        let st = if clear {
            let mut off = [0u8; 11];
            off[0] = 0x05;
            report(Some(off), Some(off))
        } else if fire_r2(h, o, port) {
            // A weapon trigger that holds to a little past half and snaps, a solid aim trigger.
            report(Some(weapon(3, 6, 8)), Some(feedback(2, 5)))
        } else {
            report(Some(feedback(2, 5)), Some(feedback(3, 4)))
        };
        self.send(h, port, &st);
    }

    /// The controller reports the effect it runs in its input report (byte 47 after the report
    /// id, one more for Bluetooth's 0x31; R2 the low nibble, L2 the high one). A second HID
    /// handle reads it four times a second, and an effect we set that is not running (another
    /// program or a reset cleared it) is sent again.
    fn readback(&mut self, h: &dyn Host, port: usize) {
        let now = h.now_ms();
        let r = &mut self.readback;
        if now < r.next {
            return;
        }
        r.next = now + 250;
        if r.state < 0 {
            return;
        }
        let mut last = [0u8; 80];
        let got = h.hid_read(&mut last);
        if r.state == 0 {
            r.state = if got == Err(true) { -1 } else { 1 };
            eprintln!(
                "[ds-trigger] readback {}",
                if r.state > 0 {
                    "on (second HID handle)"
                } else {
                    "unavailable: no DualSense HID device opened"
                }
            );
            if r.state < 0 {
                return;
            }
        }
        let n = match got {
            Err(false) => {
                // Unplugged: open again later.
                r.state = 0;
                r.next = now + 2000;
                return;
            }
            Err(true) => return,
            Ok(n) => n,
        };
        let o = match last[0] {
            0x31 if n > 0 => 2,
            0x01 if n > 0 => 1,
            _ => return,
        };
        if n < o + 48 {
            return;
        }
        let fx = last[o + 47];
        for t in 0..2 {
            let running = (if t == 1 { fx >> 4 } else { fx & 15 }) != 0;
            let effect = self.want[port][t];
            let want = effect[0] != 0 && effect[0] != 0x05;
            let r = &mut self.readback;
            if !want || running {
                if want && !r.confirmed[t] {
                    r.confirmed[t] = true;
                    eprintln!(
                        "[ds-trigger] the controller runs the {} effect (0x{:02X})",
                        if t == 1 { "L2" } else { "R2" },
                        effect[0]
                    );
                }
                r.miss[t] = 0;
                continue;
            }
            // Two looks in a row: not just a send in flight.
            r.miss[t] += 1;
            if r.miss[t] < 2 {
                continue;
            }
            r.miss[t] = 0;
            r.resent += 1;
            let resent = r.resent;
            let st = if t == 1 {
                report(None, Some(effect))
            } else {
                report(Some(effect), None)
            };
            self.send(h, port, &st);
            if resent <= 20 || resent.is_multiple_of(100) {
                eprintln!(
                    "[ds-trigger] {} effect 0x{:02X} was not running on the controller (reported 0x{fx:02X}): sent again ({resent} so far)",
                    if t == 1 { "L2" } else { "R2" },
                    effect[0]
                );
            }
        }
    }

    /// The game's weapon events drive port 0's triggers.
    fn weapon_poll(&mut self, h: &dyn Host, o: &HostOptions, port: usize) {
        if o.ds_triggers == 0 || port != 0 {
            return;
        }
        if let Some(st) = h.weapon_poll(h.now_ms(), o.ds_trig_str) {
            self.send(h, port, &st);
        }
    }

    /// The speaker plays the controller's audio device (cellAudio), path 3, at the Linux
    /// driver's volume byte (the usable range is only about 0x3D-0x64) and preamp gain 2.
    /// `APH_DS_SPEAKER=0` or `APH_DS_DEVICE=0` leave the audio path alone; `APH_DS_SPK_HW` and
    /// `APH_DS_SPK_GAIN` override the volume byte and the gain (0-7).
    fn speaker_route(h: &dyn Host, port: usize) {
        let c = super::config();
        if !c.ds_speaker {
            return;
        }
        let mut st = [0u8; 47];
        st[0] = 0x80 | 0x20;
        st[1] = 0x80;
        st[5] = c.ds_spk_hw;
        st[7] = 3 << 4;
        st[37] = c.ds_spk_gain;
        h.send_effect(port, &st);
    }

    /// The light bar: orange, or dark with Settings > Controller > Light bar off. A plain pad
    /// (no DualSense Plus) keeps SDL's player colour.
    fn lightbar(h: &dyn Host, o: &HostOptions, port: usize) {
        if !h.has_led(port) || o.ds_plus == 0 {
            return;
        }
        let rgb = if o.ds_lightbar != 0 {
            super::config().lightbar
        } else {
            [0; 3]
        };
        h.set_led(port, rgb);
    }

    /// Settings > Controller, live: the triggers for the layout (or none) and the light bar,
    /// sent again when one changed (or `force`, at connect).
    pub fn apply(&mut self, h: &dyn Host, o: &HostOptions, port: usize, force: bool) {
        if port >= ports::HOST || h.snapshot(port).is_none() {
            return;
        }
        let fire = fire_r2(h, o, port);
        let (trig, light) = (o.ds_triggers != 0, o.ds_lightbar != 0);
        let (a_trig, a_swap, a_light) = self.applied[port];
        if force || trig != a_trig || fire != a_swap {
            self.send_triggers(h, o, port, !trig);
            self.kick[port] = 0;
            if port == 0 {
                h.weapon_reapply();
                super::DS_PAD.store(
                    i32::from(trig && fire),
                    std::sync::atomic::Ordering::Relaxed,
                );
            }
        }
        if force || light != a_light {
            Self::lightbar(h, o, port);
        }
        self.applied[port] = (trig, fire, light);
    }

    /// A controller came onto `port`: player number, light bar, motion, and a DualSense's
    /// triggers and speaker.
    pub fn setup(&mut self, h: &dyn Host, o: &HostOptions, pad: &mut super::Port, port: usize) {
        let Some(s) = h.snapshot(port) else { return };
        h.ds_plus_seen(port, o.ds_plus != 0);
        h.set_player(port, port);
        Self::lightbar(h, o, port);
        pad.has_motion = h.enable_motion(port);
        if s.kind == kind::PS5 && o.ds_plus != 0 {
            if !self.exit_hook {
                // Don't leave the triggers stiff.
                self.exit_hook = true;
                unsafe extern "C" {
                    fn atexit(f: extern "C" fn()) -> std::ffi::c_int;
                }
                // SAFETY: registering a plain `extern "C" fn()` with the C runtime (every
                // target's libc has atexit).
                unsafe { atexit(clear_all) };
            }
            self.apply(h, o, port, true);
            Self::speaker_route(h, port);
        }
        let drv = match h.driver(port) {
            b'x' => "XInput",
            b'h' => "HIDAPI",
            b'r' => "Raw Input",
            b'w' => "Windows.Gaming.Input",
            b'v' => "virtual",
            _ => "DirectInput",
        };
        let name = h.name(port);
        eprintln!(
            "[cellPad] controller {port}: {} ({drv}){}{}",
            if name.is_empty() { "?" } else { &name },
            if pad.has_motion { ", motion" } else { "" },
            if s.kind == kind::PS5 {
                ", adaptive triggers"
            } else {
                ""
            }
        );
    }

    /// One port's DualSense work at a poll, after its buttons.
    pub fn poll(
        &mut self,
        h: &dyn Host,
        o: &HostOptions,
        pad: &mut super::Port,
        port: usize,
        kind: i32,
    ) {
        if kind == kind::PS5 {
            // DualSense Plus switched in the menu: as at connect, or a plain pad.
            match h.ds_plus_change(port, o.ds_plus != 0) {
                1 => self.setup(h, o, pad, port),
                2 => {
                    h.ds_plus_plain(port);
                    self.kick[port] = 0;
                    if port == 0 {
                        super::DS_PAD.store(0, std::sync::atomic::Ordering::Relaxed);
                    }
                }
                _ => {}
            }
        }
        let plus = kind == kind::PS5 && o.ds_plus != 0;
        if plus {
            self.apply(h, o, port, false);
        }
        // As `apply` chose the triggers: a weapon's when R2 fires.
        if plus && fire_r2(h, o, port) {
            self.weapon_poll(h, o, port);
            if port == 0 && super::DS_PAD.load(std::sync::atomic::Ordering::Relaxed) != 0 {
                self.readback(h, port);
            }
        }
        // The game stopped rumbling: the weapon trigger back.
        if !h.weapon_events() && self.kick[port] != 0 && h.now_ms() - self.kick_ms[port] > 150 {
            self.kick[port] = 0;
            self.send(h, port, &report(Some(weapon(3, 6, 8)), None));
        }
    }

    /// The DualSense kick: while the fire trigger is held and the game rumbles, R2 vibrates
    /// with the rumble, and goes back to the weapon resistance when it stops.
    pub fn kick(
        &mut self,
        h: &dyn Host,
        o: &HostOptions,
        port: usize,
        firing: bool,
        large: u8,
        small: bool,
    ) {
        self.kick_ms[port] = h.now_ms();
        let m = i32::from(large.max(if small { 255 } else { 0 }));
        let want = if o.ds_triggers != 0 && firing && m != 0 {
            1 + m * 7 / 255
        } else {
            0
        };
        if !h.weapon_events() && want != self.kick[port] {
            self.kick[port] = want;
            let e = if want != 0 {
                vibration(2, want, 35)
            } else {
                weapon(3, 6, 8)
            };
            self.send(h, port, &report(Some(e), None));
        }
    }
}

/// The sensors as a Sixaxis reports them: 10 bits, 512 level.
fn sensor10(v: f32) -> u16 {
    #[allow(clippy::cast_possible_truncation, reason = "clamped to 0..1023 below")]
    let x = (v + 512.5) as i32;
    u16::try_from(x.clamp(0, 1023)).unwrap_or(0)
}

/// The Sixaxis at rest: X, Y (gravity), Z, gyro.
pub const AT_REST: [u16; 4] = [512, 399, 512, 512];

/// Port `port`'s motion sensors, when it has them and "Motion sensors" is on.
pub fn motion(h: &dyn Host, o: &HostOptions, pad: &mut super::Port, port: usize) {
    pad.sensor = AT_REST;
    if !pad.has_motion || o.ds_motion == 0 {
        return;
    }
    let Some((a, w)) = h.motion(port) else { return };
    // About 113 counts per g (at rest Y reads 512 - 113) and 123 per 90°/s about the vertical
    // axis; SDL gives m/s² and rad/s.
    const G: f32 = 9.80665;
    pad.sensor = [
        sensor10(-a[0] / G * 113.0),
        sensor10(-a[1] / G * 113.0),
        sensor10(-a[2] / G * 113.0),
        sensor10(-w[1] * 57.2958 * 123.0 / 90.0),
    ];
}

/// At exit: every DualSense's triggers off and its audio back to the headset jack.
extern "C" fn clear_all() {
    // Not under the pad lock: the thread that exits may be the one holding it.
    let h = super::host::get();
    let o = h.options();
    let mut ds = Ds::default();
    for port in 0..ports::HOST {
        if h.snapshot(port).is_some_and(|s| s.kind == kind::PS5) {
            ds.send_triggers(h, &o, port, true);
            if super::config().ds_speaker {
                let mut st = [0u8; 47];
                st[0] = 0x80;
                h.send_effect(port, &st);
            }
        }
    }
}

impl Pad {
    /// A controller came onto a port (`attached`), or `port`'s went away and the ones after
    /// it moved up.
    pub fn hotplug(&mut self, h: &dyn Host, o: &HostOptions, attached: bool, port: usize) {
        if port >= ports::HOST {
            return;
        }
        self.rumble[port] = super::Rumble::default();
        if attached {
            self.ds.setup(h, o, &mut self.ports[port], port);
            return;
        }
        self.ports[port] = super::Port::RELEASED;
        // Nothing of the one that left is sent to whatever is on these ports now; `setup` below
        // says it again for a DualSense.
        self.ds.kick[port..].fill(0);
        self.ds.want[port..].fill([[0; 11]; 2]);
        if port == 0 {
            super::DS_PAD.store(0, std::sync::atomic::Ordering::Relaxed);
        }
        for k in port..ports::HOST - 1 {
            self.rumble[k] = self.rumble[k + 1];
            if h.snapshot(k).is_some() {
                self.ds.setup(h, o, &mut self.ports[k], k);
            }
        }
        self.rumble[ports::HOST - 1] = super::Rumble::default();
    }
}

#[cfg(test)]
mod tests {
    use super::super::Port;
    use super::super::host::Snapshot;
    use super::super::tests::SERIAL;
    use super::*;
    use std::sync::{Mutex, PoisonError};

    /// DualSenses that run no effect, whatever they are sent.
    #[derive(Default)]
    struct Pads {
        here: Mutex<[bool; ports::HOST]>,
        now: Mutex<u64>,
        sent: Mutex<Vec<(usize, [u8; 47])>>,
        weapon_polls: Mutex<u32>,
    }

    fn at<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
        m.lock().unwrap_or_else(PoisonError::into_inner)
    }

    impl Host for Pads {
        fn snapshot(&self, port: usize) -> Option<Snapshot> {
            at(&self.here)[port].then_some(Snapshot {
                buttons: 0,
                axes: [0; 6],
                kind: kind::PS5,
                attached: true,
            })
        }
        fn now_ms(&self) -> u64 {
            *at(&self.now)
        }
        fn send_effect(&self, port: usize, e: &[u8; 47]) -> bool {
            at(&self.sent).push((port, *e));
            true
        }
        fn hid_read(&self, buf: &mut [u8]) -> Result<usize, bool> {
            buf.fill(0);
            buf[0] = 1;
            Ok(64)
        }
        fn weapon_poll(&self, _: u64, _: i32) -> Option<[u8; 47]> {
            *at(&self.weapon_polls) += 1;
            None
        }
    }

    fn options(ds_swap: bool, shoulder_swap: bool) -> HostOptions {
        HostOptions {
            ds_plus: 1,
            ds_triggers: 1,
            ds_swap: ds_swap.into(),
            shoulder_swap: shoulder_swap.into(),
            ..HostOptions::default()
        }
    }

    fn polls(h: &Pads, o: &HostOptions, ds: &mut Ds, n: usize) {
        let mut pad = Port::RELEASED;
        for _ in 0..n {
            *at(&h.now) += 250;
            ds.poll(h, o, &mut pad, 0, kind::PS5);
        }
    }

    /// The two swaps cancel out: R2 fires with either one, not with both.
    #[test]
    fn weapon_triggers_follow_the_button_that_fires() {
        let _turn = at(&SERIAL);
        for (ds_swap, shoulders, fires) in [
            (true, false, true),
            (false, true, true),
            (true, true, false),
            (false, false, false),
        ] {
            let h = Pads::default();
            at(&h.here)[0] = true;
            polls(&h, &options(ds_swap, shoulders), &mut Ds::default(), 2);
            assert_eq!(*at(&h.weapon_polls) != 0, fires, "{ds_swap} {shoulders}");
        }
    }

    /// Port 0's readback sent it whatever effect any controller had last been given.
    #[test]
    fn one_controllers_kick_never_reaches_another() {
        let _turn = at(&SERIAL);
        let h = Pads::default();
        *at(&h.here) = std::array::from_fn(|i| i < 2);
        let o = options(true, false);
        let mut ds = Ds::default();
        polls(&h, &o, &mut ds, 1);
        ds.kick(&h, &o, 1, true, 255, false);
        at(&h.sent).clear();
        polls(&h, &o, &mut ds, 6);
        let sent = at(&h.sent).clone();
        let again: Vec<_> = sent
            .iter()
            .filter(|(p, e)| *p == 0 && e[0] == 0x04)
            .collect();
        assert!(
            !again.is_empty(),
            "the effect isn't running, so it is sent again"
        );
        assert!(again.iter().all(|(_, e)| e[10..21] == weapon(3, 6, 8)));
    }

    #[test]
    fn an_unplugged_controller_leaves_nothing_behind() {
        let _turn = at(&SERIAL);
        let h = Pads::default();
        at(&h.here)[0] = true;
        let o = options(true, false);
        let mut pad = Pad::new();
        pad.ds.kick(&h, &o, 0, true, 255, false);
        assert_ne!(pad.ds.kick[0], 0);
        at(&h.here)[0] = false;
        pad.hotplug(&h, &o, false, 0);
        assert_eq!((pad.ds.kick[0], pad.ds.want[0]), (0, [[0; 11]; 2]));
    }
}

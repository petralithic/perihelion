//! A free camera for photo mode, flown from the pad, keyboard or mouse.
//!
//! The game's hook gives [`FreeCamera::new`] its camera's frame when photo mode opens and takes
//! [`FreeCamera::basis`] each frame to build its view. Frames are left-handed with Y up, as
//! Insomniac's engine keeps them: right = up x forward. On a small round world the ground's up
//! isn't Y; the game's level view tells ([`up_axis`]) and the camera turns about that instead.
//! The camera stays within its leash of where it started, so the game keeps the scene around it
//! loaded.

/// One frame's input, sticks and keys mixed by the caller.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Move {
    /// Forward (+) and back, -1 to 1.
    pub forward: f32,
    /// Right (+) and left, -1 to 1.
    pub right: f32,
    /// Up (+) and down, -1 to 1.
    pub up: f32,
    /// Turning right (+), -1 to 1 of the full rate.
    pub yaw: f32,
    /// Looking up (+), -1 to 1 of the full rate.
    pub pitch: f32,
    /// Turned right and up since the last frame, in radians (the mouse, a finger).
    pub look: [f32; 2],
    /// Held for faster flying.
    pub fast: bool,
    /// Held for slower flying.
    pub slow: bool,
}

/// A camera's frame: unit vectors and position, world space.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Basis {
    pub right: [f32; 3],
    pub up: [f32; 3],
    pub forward: [f32; 3],
    pub pos: [f32; 3],
}

impl Basis {
    /// Whether it is a frame at all: finite, with unit vectors.
    #[must_use]
    pub fn is_sane(&self) -> bool {
        self.pos.iter().all(|v| v.is_finite())
            && [self.right, self.up, self.forward]
                .iter()
                .all(|v| (dot(*v, *v) - 1.0).abs() < 0.05)
    }
}

/// The free camera.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FreeCamera {
    /// What yaw turns about, and the level directions yaw 0 looks along and to the right of.
    axis: [f32; 3],
    ahead: [f32; 3],
    side: [f32; 3],
    origin: [f32; 3],
    pos: [f32; 3],
    /// Radians about `axis`, right positive.
    yaw: f32,
    /// Radians above level, within 87.7 degrees.
    pitch: f32,
    start_pitch: f32,
    leash: f32,
}

/// World units (about metres) a second at speed 1.
const BASE_SPEED: f32 = 4.0;
/// Radians a second at full stick.
const TURN_RATE: f32 = 2.0;
/// Short of straight up, where yaw would lose its meaning.
const PITCH_LIMIT: f32 = 1.53;

/// The ground's up as a level view shows it: Y when the view is level about Y, else (a round
/// world) the view's own up.
#[must_use]
pub fn up_axis(b: &Basis) -> [f32; 3] {
    if b.right[1].abs() < 0.05 && b.up[1] > 0.2 {
        [0.0, 1.0, 0.0]
    } else {
        b.up
    }
}

impl FreeCamera {
    /// A camera where `from` is, looking where it looks, kept within `leash` of it.
    #[must_use]
    pub fn new(from: &Basis, leash: f32) -> Self {
        let axis = up_axis(from);
        let rise = dot(from.forward, axis).clamp(-1.0, 1.0);
        let ahead = unit(sub(from.forward, scale(axis, rise)))
            .or_else(|| unit(sub(from.up, scale(axis, dot(from.up, axis)))))
            .unwrap_or(from.forward);
        let pitch = rise.asin().clamp(-PITCH_LIMIT, PITCH_LIMIT);
        Self {
            axis,
            ahead,
            side: cross(axis, ahead),
            origin: from.pos,
            pos: from.pos,
            yaw: 0.0,
            pitch,
            start_pitch: pitch,
            leash,
        }
    }

    /// Back to where it started.
    pub const fn reset(&mut self) {
        self.pos = self.origin;
        self.yaw = 0.0;
        self.pitch = self.start_pitch;
    }

    /// Advances `dt` seconds at `speed` (the panel's camera speed).
    pub fn update(&mut self, m: &Move, speed: f32, dt: f32) {
        let dt = if dt.is_finite() {
            dt.clamp(0.0, 0.1)
        } else {
            0.0
        };
        self.yaw = (self.yaw + TURN_RATE.mul_add(m.yaw.clamp(-1.0, 1.0) * dt, m.look[0]))
            % std::f32::consts::TAU;
        self.pitch = (self.pitch + TURN_RATE.mul_add(m.pitch.clamp(-1.0, 1.0) * dt, m.look[1]))
            .clamp(-PITCH_LIMIT, PITCH_LIMIT);
        let boost = if m.fast {
            3.0
        } else if m.slow {
            0.25
        } else {
            1.0
        };
        let step = BASE_SPEED * speed * boost * dt;
        let b = self.basis();
        let go = add(
            add(
                scale(b.forward, m.forward.clamp(-1.0, 1.0)),
                scale(b.right, m.right.clamp(-1.0, 1.0)),
            ),
            scale(self.axis, m.up.clamp(-1.0, 1.0)),
        );
        self.pos = add(self.pos, scale(go, step));
        let away = sub(self.pos, self.origin);
        let len = dot(away, away).sqrt();
        if len > self.leash {
            self.pos = add(self.origin, scale(away, self.leash / len));
        }
    }

    /// The camera's frame, its horizon level; [`roll`] tilts it.
    #[must_use]
    pub fn basis(&self) -> Basis {
        let (sy, cy) = self.yaw.sin_cos();
        let (sp, cp) = self.pitch.sin_cos();
        let level = add(scale(self.ahead, cy), scale(self.side, sy));
        let right = add(scale(self.side, cy), scale(self.ahead, -sy));
        let forward = add(scale(self.axis, sp), scale(level, cp));
        Basis {
            right,
            up: cross(forward, right),
            forward,
            pos: self.pos,
        }
    }
}

/// `b` turned `degrees` about its forward axis (clockwise as seen through the camera).
#[must_use]
pub fn roll(b: &Basis, degrees: f32) -> Basis {
    let (s, c) = degrees.to_radians().sin_cos();
    Basis {
        right: add(scale(b.right, c), scale(b.up, -s)),
        up: add(scale(b.up, c), scale(b.right, s)),
        ..*b
    }
}

fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[2].mul_add(b[2], a[1].mul_add(b[1], a[0] * b[0]))
}

fn add(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    std::array::from_fn(|i| a[i] + b[i])
}

fn sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    std::array::from_fn(|i| a[i] - b[i])
}

fn scale(a: [f32; 3], k: f32) -> [f32; 3] {
    a.map(|v| v * k)
}

fn unit(a: [f32; 3]) -> Option<[f32; 3]> {
    let l = dot(a, a).sqrt();
    (l > 1e-3).then(|| scale(a, 1.0 / l))
}

fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[2].mul_add(-b[1], a[1] * b[2]),
        a[0].mul_add(-b[2], a[2] * b[0]),
        a[1].mul_add(-b[0], a[0] * b[1]),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    const LEVEL: Basis = Basis {
        right: [1.0, 0.0, 0.0],
        up: [0.0, 1.0, 0.0],
        forward: [0.0, 0.0, 1.0],
        pos: [1.0, 2.0, 3.0],
    };

    fn near(a: [f32; 3], b: [f32; 3]) -> bool {
        a.iter().zip(b).all(|(x, y)| (x - y).abs() < 1e-3)
    }

    fn same(a: &Basis, b: &Basis) -> bool {
        near(a.right, b.right)
            && near(a.up, b.up)
            && near(a.forward, b.forward)
            && near(a.pos, b.pos)
    }

    #[test]
    fn opens_on_the_games_own_view_at_any_angle() {
        for i in 0..40u8 {
            let t = f32::from(i) * 0.41;
            let mut c = FreeCamera::new(&LEVEL, 40.0);
            c.update(
                &Move {
                    look: [t, (t * 1.7).sin() * 1.4],
                    ..Move::default()
                },
                1.0,
                0.0,
            );
            let game = c.basis();
            assert!(game.is_sane());
            assert!(same(&FreeCamera::new(&game, 40.0).basis(), &game), "{i}");
        }
    }

    #[test]
    fn a_round_world_keeps_its_own_up() {
        // Standing on a moon's side: up is +X, looking along +Y.
        let side = Basis {
            right: [0.0, 0.0, 1.0],
            up: [1.0, 0.0, 0.0],
            forward: [0.0, 1.0, 0.0],
            pos: [0.0; 3],
        };
        // Level about X, but its right has no Y either, so Y needs up to lean its way.
        assert_eq!(up_axis(&side), [1.0, 0.0, 0.0]);
        let mut c = FreeCamera::new(&side, 40.0);
        assert!(near(c.basis().up, side.up));
        c.update(
            &Move {
                up: 1.0,
                ..Move::default()
            },
            1.0,
            0.1,
        );
        assert!(near(c.basis().pos, [0.4, 0.0, 0.0]));
    }

    #[test]
    fn stick_right_turns_and_moves_right() {
        let mut c = FreeCamera::new(&LEVEL, 40.0);
        c.update(
            &Move {
                yaw: 1.0,
                ..Move::default()
            },
            1.0,
            0.1,
        );
        assert!(c.basis().forward[0] > 0.1, "turned toward +X, the right");
        let mut c = FreeCamera::new(&LEVEL, 40.0);
        c.update(
            &Move {
                right: 1.0,
                pitch: 1.0,
                ..Move::default()
            },
            1.0,
            0.1,
        );
        assert!(c.basis().pos[0] > LEVEL.pos[0]);
        assert!(c.basis().forward[1] > 0.1, "looks up");
    }

    #[test]
    fn frames_stay_square_with_roll() {
        let mut c = FreeCamera::new(&LEVEL, 40.0);
        for i in 0..50u8 {
            c.update(
                &Move {
                    look: [0.37, (f32::from(i) * 0.3).sin()],
                    ..Move::default()
                },
                1.0,
                0.01,
            );
            let b = roll(&c.basis(), f32::from(i) * 7.0);
            assert!(b.is_sane());
            assert!(dot(b.right, b.up).abs() < 1e-3 && dot(b.up, b.forward).abs() < 1e-3);
            assert!(near(cross(b.up, b.forward), b.right), "still left-handed");
        }
    }

    #[test]
    fn stays_on_the_leash_and_comes_back() {
        let mut c = FreeCamera::new(&LEVEL, 10.0);
        for _ in 0..1000 {
            c.update(
                &Move {
                    forward: 1.0,
                    fast: true,
                    ..Move::default()
                },
                4.0,
                0.1,
            );
        }
        assert!(near(c.basis().pos, [1.0, 2.0, 13.0]));
        c.reset();
        assert!(same(&c.basis(), &LEVEL));
    }

    #[test]
    fn a_long_or_broken_frame_time_never_jumps() {
        let mut c = FreeCamera::new(&LEVEL, 100.0);
        let m = Move {
            forward: 1.0,
            ..Move::default()
        };
        c.update(&m, 1.0, 5.0);
        assert!(near(c.basis().pos, [1.0, 2.0, 3.4]));
        c.update(&m, 1.0, f32::NAN);
        assert!(near(c.basis().pos, [1.0, 2.0, 3.4]));
    }
}

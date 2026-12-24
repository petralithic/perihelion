//! Denser foliage's distance fade and density: how many of each plant's scattered copies
//! ([`crate::scatter`]) a draw shows.
//!
//! A scattered replacement keeps the game's own indices first and each plant's copies after
//! them, one plant at a time ([`Clump`]). Each draw shows the originals and, per plant, its
//! first `k` copies: one index range each, drawn from the resident block with
//! `draw_cached_ranges`. A plant's copy `j` (of `n`) shows while the plant is nearer than
//! `near + (far - near) * (1 - (j + u) / n)` in clip w, `u` a fixed per-copy jitter in 0..1,
//! so copies thin out one by one between [`Foliage::near`] and [`Foliage::far`], plants at
//! the same distance don't all drop the same copy at once, and the order of the copies never
//! changes (a prefix is always a range).
//!
//! The view is the draw's: the vertex constants' view-projection and model matrix
//! ([`Foliage::view_projection`], [`Foliage::model`]). A view with no depth in w (an
//! orthographic shadow map) can't tell distance, so it takes the counts the same mesh got
//! from the last perspective view, which keeps a plant's shadow with the plant; a mesh never
//! seen through one shows every copy.

use crate::scatter::Clump;

/// The setting: off unless set ([`crate::hook::set_foliage`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Foliage {
    /// The game's view-projection: its first vertex-constant register (four rows).
    pub view_projection: u32,
    /// The draw's model matrix: its first register (three rows), when the game has one.
    pub model: Option<u32>,
    /// Clip w within which every copy shows.
    pub near: f32,
    /// Clip w past which none does.
    pub far: f32,
    /// Copies per plant, as a share of `scatter.txt`'s (0: none, 1: as listed, at most 16 a
    /// plant).
    pub density: f32,
}

/// `listed` copies at `density`.
#[must_use]
pub fn copies(listed: u8, density: f32) -> u8 {
    let c = (f32::from(listed) * density).round();
    if c.is_nan() || c <= 0.0 {
        0
    } else {
        c.min(16.0) as u8
    }
}

/// The fixed jitter of copy `j` of plant `i`, in 0..1.
fn jitter(i: usize, j: u8) -> f32 {
    let mut z = (i as u64) << 8 | u64::from(j);
    z = (z ^ (z >> 33)).wrapping_mul(0xff51_afd7_ed55_8ccd);
    z = (z ^ (z >> 33)).wrapping_mul(0xc4ce_b9fe_1a85_ec53);
    z ^= z >> 33;
    (z >> 40) as f32 / (1u64 << 24) as f32
}

/// How many of plant `i`'s `n` copies show at clip w `w`.
#[must_use]
pub fn shown(i: usize, n: u8, w: f32, near: f32, far: f32) -> u8 {
    if !w.is_finite() || n == 0 {
        return n;
    }
    let span = (far - near).max(0.0);
    let mut k = 0;
    while k < n {
        let edge = span.mul_add(1.0 - (f32::from(k) + jitter(i, k)) / f32::from(n), near);
        if w >= edge {
            break;
        }
        k += 1;
    }
    k
}

/// Each clump's count at the view whose clip w row is `w_row` (`None`: orthographic or not
/// known; then `last`, or every copy).
pub fn counts(
    clumps: &[Clump],
    w_row: Option<[f32; 4]>,
    near: f32,
    far: f32,
    last: Option<&[u8]>,
    out: &mut Vec<u8>,
) {
    out.clear();
    match w_row {
        Some(r) => out.extend(clumps.iter().enumerate().map(|(i, c)| {
            let p = c.centre;
            let w = r[0].mul_add(p[0], r[1].mul_add(p[1], r[2].mul_add(p[2], r[3])));
            shown(i, c.copies, w, near, far)
        })),
        None => match last {
            Some(l) if l.len() == clumps.len() => out.extend_from_slice(l),
            _ => out.extend(clumps.iter().map(|c| c.copies)),
        },
    }
}

/// Index ranges (`[first, count]` pairs) for the originals' `base` indices and each clump's
/// first `counts[i]` copies, touching ranges joined.
pub fn ranges(base: u32, clumps: &[Clump], counts: &[u8], out: &mut Vec<u32>) {
    out.clear();
    if base > 0 {
        out.extend([0, base]);
    }
    for (c, &k) in clumps.iter().zip(counts) {
        let n = 3 * c.tris * u32::from(k.min(c.copies));
        if n == 0 {
            continue;
        }
        match out.as_mut_slice() {
            [.., first, count] if *first + *count == c.first => *count += n,
            _ => out.extend([c.first, n]),
        }
    }
}

/// The clip w row of a view, or `None` for one with no depth in w.
#[must_use]
pub fn w_row(m: &[[f32; 4]; 4]) -> Option<[f32; 4]> {
    let w = m[3];
    (w[0].abs() + w[1].abs() + w[2].abs() >= 1e-6 && w.iter().all(|x| x.is_finite())).then_some(w)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn clump(first: u32, copies: u8, z: f32) -> Clump {
        Clump {
            centre: [0.0, 0.0, z],
            first,
            tris: 2,
            copies,
        }
    }

    #[test]
    fn copies_thin_out_one_by_one_between_near_and_far() {
        let (near, far) = (20.0, 60.0);
        assert_eq!(shown(0, 4, 5.0, near, far), 4);
        assert_eq!(shown(0, 4, 60.0, near, far), 0);
        assert_eq!(shown(0, 4, 1e9, near, far), 0);
        // Never more copies further out, for any plant.
        for i in 0..50 {
            let mut prev = 4;
            for d in 0..80 {
                let k = shown(i, 4, d as f32, near, far);
                assert!(k <= prev, "plant {i} at {d}");
                prev = k;
            }
        }
        // Halfway, about half of many plants' copies show.
        let total: u32 = (0..400)
            .map(|i| u32::from(shown(i, 4, 40.0, near, far)))
            .sum();
        assert!((700..=900).contains(&total), "{total}");
    }

    #[test]
    fn density_scales_the_listed_copies() {
        assert_eq!(copies(3, 1.0), 3);
        assert_eq!(copies(3, 2.0), 6);
        assert_eq!(copies(3, 0.0), 0);
        assert_eq!(copies(12, 4.0), 16);
        assert_eq!(copies(3, f32::NAN), 0);
    }

    #[test]
    fn ranges_take_the_originals_and_each_plants_first_copies() {
        // Originals 30 indices; plant 0's 3 copies from 30 (6 indices each), plant 1's 2 from 48.
        let cl = [clump(30, 3, 0.0), clump(48, 2, 100.0)];
        let mut r = Vec::new();
        ranges(30, &cl, &[3, 2], &mut r);
        assert_eq!(r, [0, 60], "everything: one range");
        ranges(30, &cl, &[1, 2], &mut r);
        assert_eq!(r, [0, 36, 48, 12]);
        ranges(30, &cl, &[0, 0], &mut r);
        assert_eq!(r, [0, 30]);
        // Near plant all, far plant none, through a view looking down z (w = z).
        let mut k = Vec::new();
        counts(&cl, Some([0.0, 0.0, 1.0, 0.0]), 20.0, 60.0, None, &mut k);
        assert_eq!(k, [3, 0]);
        // Orthographic: the last perspective counts, else every copy.
        counts(&cl, None, 20.0, 60.0, Some(&[1, 0]), &mut k);
        assert_eq!(k, [1, 0]);
        counts(&cl, None, 20.0, 60.0, None, &mut k);
        assert_eq!(k, [3, 2]);
        assert!(
            w_row(&[
                [1.0, 0.0, 0.0, 0.0],
                [0.0; 4],
                [0.0; 4],
                [0.0, 0.0, 0.0, 1.0]
            ])
            .is_none()
        );
    }
}

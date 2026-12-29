//! Everything that becomes triangles is drawn as one triangle list. A host strip cannot end at
//! a restart index, and no host has quads or polygons.
//!
//! A draw is a run of references with cuts, the positions where a restart index stood. Each
//! segment between two cuts starts its primitives afresh and drops what is left over at its
//! end, so no triangle spans a cut.

const TRIANGLES: u32 = 5;
const TRIANGLE_STRIP: u32 = 6;
const TRIANGLE_FAN: u32 = 7;
const QUADS: u32 = 8;
const QUAD_STRIP: u32 = 9;
const POLYGON: u32 = 10;

/// How to draw a run of references.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Plan {
    /// The first so many references, in order: they are a triangle list already.
    InOrder(u32),
    /// Through so many indices ([`write`]).
    Indexed(u32),
}

/// The indices a segment of `n` references becomes.
const fn segment_indices(primitive: u32, n: u32) -> u32 {
    match primitive {
        TRIANGLES => n - n % 3,
        TRIANGLE_STRIP | TRIANGLE_FAN | POLYGON => n.saturating_sub(2) * 3,
        QUADS => n / 4 * 6,
        // Two vertices a quad after the first pair.
        QUAD_STRIP => n.saturating_sub(2) / 2 * 6,
        _ => 0,
    }
}

/// The segments of `refs` references, as `(first, count)`.
fn segments(refs: u32, cuts: &[u32]) -> impl Iterator<Item = (u32, u32)> {
    let ends = cuts.iter().copied().chain([refs]);
    ends.scan(0, |first, end| {
        let begin = std::mem::replace(first, end);
        Some((begin, end.saturating_sub(begin)))
    })
}

/// The indices [`write`] makes.
#[must_use]
pub fn index_count(primitive: u32, refs: u32, cuts: &[u32]) -> u32 {
    segments(refs, cuts)
        .map(|(_, n)| segment_indices(primitive, n))
        .sum()
}

/// None for a primitive that is not drawn as triangles. `remapped`: a repeated vertex was
/// uploaded once, so the vertices are no longer in the order of the references.
#[must_use]
pub fn plan(primitive: u32, remapped: bool, refs: u32, cuts: &[u32]) -> Option<Plan> {
    if !(TRIANGLES..=POLYGON).contains(&primitive) {
        return None;
    }
    // A cut between two triangles changes nothing.
    if primitive == TRIANGLES && !remapped && cuts.iter().all(|c| c % 3 == 0) {
        return Some(Plan::InOrder(refs - refs % 3));
    }
    Some(Plan::Indexed(index_count(primitive, refs, cuts)))
}

/// Writes the triangle list of `refs` references to `out`, [`index_count`] long. `vertex` gives
/// the vertex of a reference.
pub fn write(
    primitive: u32,
    refs: u32,
    cuts: &[u32],
    vertex: impl Fn(u32) -> u32,
    out: &mut [u32],
) {
    let mut out = out;
    for (first, n) in segments(refs, cuts) {
        let (dst, rest) =
            std::mem::take(&mut out).split_at_mut(segment_indices(primitive, n) as usize);
        out = rest;
        let v = |i: u32| vertex(first + i);
        match primitive {
            TRIANGLES => {
                for (d, i) in dst.iter_mut().zip(0..) {
                    *d = v(i);
                }
            }
            TRIANGLE_STRIP if n >= 3 => {
                let (mut a, mut b) = (v(0), v(1));
                for (t, i) in dst.as_chunks_mut::<3>().0.iter_mut().zip(2..) {
                    let c = v(i);
                    // Every other triangle swaps its first two, so all wind one way.
                    *t = if i & 1 == 0 { [a, b, c] } else { [b, a, c] };
                    (a, b) = (b, c);
                }
            }
            // A polygon is convex: a fan around its first vertex.
            TRIANGLE_FAN | POLYGON => {
                for (t, i) in dst.as_chunks_mut::<3>().0.iter_mut().zip(1..) {
                    *t = [v(0), v(i), v(i + 1)];
                }
            }
            QUADS => {
                for (q, i) in dst.as_chunks_mut::<6>().0.iter_mut().zip((0..).step_by(4)) {
                    *q = [v(i), v(i + 1), v(i + 2), v(i + 2), v(i + 3), v(i)];
                }
            }
            // Split between the two pairs, so each quad winds as the strip does.
            QUAD_STRIP => {
                for (q, i) in dst.as_chunks_mut::<6>().0.iter_mut().zip((0..).step_by(2)) {
                    *q = [v(i), v(i + 1), v(i + 2), v(i + 1), v(i + 3), v(i + 2)];
                }
            }
            _ => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn list(primitive: u32, refs: u32, cuts: &[u32]) -> Vec<u32> {
        let mut out = vec![u32::MAX; index_count(primitive, refs, cuts) as usize];
        write(primitive, refs, cuts, |i| i, &mut out);
        out
    }

    #[test]
    fn strips_fans_and_polygons_start_again_at_a_cut() {
        assert_eq!(list(TRIANGLE_STRIP, 5, &[]), [0, 1, 2, 2, 1, 3, 2, 3, 4]);
        assert_eq!(
            list(TRIANGLE_STRIP, 8, &[4]),
            [0, 1, 2, 2, 1, 3, 4, 5, 6, 6, 5, 7]
        );
        for p in [TRIANGLE_FAN, POLYGON] {
            assert_eq!(list(p, 8, &[5]), [0, 1, 2, 0, 2, 3, 0, 3, 4, 5, 6, 7]);
        }
        // Empty segments, and ones too short for a triangle.
        assert_eq!(list(TRIANGLE_STRIP, 7, &[0, 2, 2, 4]), [4, 5, 6]);
    }

    #[test]
    fn quads() {
        assert_eq!(list(QUADS, 7, &[]), [0, 1, 2, 2, 3, 0]);
        assert_eq!(
            list(QUAD_STRIP, 7, &[]),
            [0, 1, 2, 1, 3, 2, 2, 3, 4, 3, 5, 4]
        );
        assert_eq!(
            list(QUAD_STRIP, 9, &[5]),
            [0, 1, 2, 1, 3, 2, 5, 6, 7, 6, 8, 7]
        );
    }

    /// The old engine paired what was left before the cut with what came after it, and every
    /// primitive from there on was made of the wrong vertices.
    #[test]
    fn a_cut_inside_a_triangle_or_quad_drops_it() {
        assert_eq!(list(TRIANGLES, 8, &[4]), [0, 1, 2, 4, 5, 6]);
        assert_eq!(plan(TRIANGLES, false, 8, &[4]), Some(Plan::Indexed(6)));
        assert_eq!(list(QUADS, 10, &[5]), [0, 1, 2, 2, 3, 0, 5, 6, 7, 7, 8, 5]);
        // Between two of them it changes nothing.
        assert_eq!(plan(TRIANGLES, false, 8, &[3, 6]), Some(Plan::InOrder(6)));
        assert_eq!(list(TRIANGLES, 8, &[3, 6]), [0, 1, 2, 3, 4, 5]);
    }

    #[test]
    fn plans() {
        assert_eq!(plan(TRIANGLES, false, 7, &[]), Some(Plan::InOrder(6)));
        assert_eq!(plan(TRIANGLES, true, 7, &[]), Some(Plan::Indexed(6)));
        for p in TRIANGLE_STRIP..=POLYGON {
            assert_eq!(plan(p, false, 4, &[]), Some(Plan::Indexed(6)), "{p}");
            assert_eq!(plan(p, false, 2, &[]), Some(Plan::Indexed(0)), "{p}");
        }
        for p in [0, 1, 2, 3, 4, 11] {
            assert_eq!(plan(p, false, 6, &[]), None);
        }
    }

    #[test]
    fn repeated_vertices_are_looked_up() {
        let unique = [9, 8, 7, 8];
        let mut out = [0; 6];
        write(TRIANGLE_STRIP, 4, &[], |i| unique[i as usize], &mut out);
        assert_eq!(out, [9, 8, 7, 7, 8, 8]);
    }
}

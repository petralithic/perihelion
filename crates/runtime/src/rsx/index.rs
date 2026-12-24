//! Index buffers as the RSX reads them: big-endian 16- or 32-bit elements, a base index added
//! and the sum cut to the RSX's 20-bit vertex index.
//!
//! The draw engine's vertex blocks (`eng_vb_scan` in ps3recomp's `libs/video/rsx_draw_engine.c`)
//! read every index of every block draw this way, a few hundred thousand a frame in A Crack in
//! Time, on the RSX walker thread. The C loop had SSE4.1 and AVX2 forms and went one index at a
//! time everywhere else (Apple and Android arm64), about 4% of the walker there.

/// The RSX's vertex index: 20 bits (the hardware masks what the base addition carries out).
const INDEX_MASK: u32 = 0x000F_FFFF;
/// Indices converted per step: a whole step is checked for the restart index first, then
/// converted with no branch, which the compiler turns into vector code (NEON, SSE).
const STEP: usize = 16;

#[inline(always)]
fn read<const E: usize>(b: &[u8; E]) -> u32 {
    if E == 4 {
        u32::from_be_bytes([b[0], b[1], b[2], b[3]])
    } else {
        u32::from(u16::from_be_bytes([b[0], b[1]]))
    }
}

/// Converts the big-endian indices in `src` (`E` bytes each, 2 or 4) into vertex elements in
/// `out`: `(index + base) & 0xFFFFF`, folding the smallest and largest into `lo` and `hi`.
///
/// Stops before the first index equal to `restart` (a primitive restart: the caller records the
/// cut and goes on after it) and returns how many indices it converted, `src.len() / E` when
/// there is none. `out` must hold that many.
#[inline(always)]
pub fn scan<const E: usize>(
    src: &[u8],
    base: u32,
    restart: Option<u32>,
    out: &mut [u32],
    lo: &mut u32,
    hi: &mut u32,
) -> usize {
    let (elems, _) = src.as_chunks::<E>();
    let n = elems.len().min(out.len());
    let (elems, out) = (&elems[..n], &mut out[..n]);
    // A restart value that no element of this width can hold never matches.
    let restart = restart.filter(|&r| E == 4 || r <= 0xFFFF);
    let (mut vlo, mut vhi) = ([u32::MAX; STEP], [0u32; STEP]);
    let mut done = 0;
    let (steps, _) = elems.as_chunks::<STEP>();
    let (osteps, _) = out.as_chunks_mut::<STEP>();
    for (s, o) in steps.iter().zip(osteps.iter_mut()) {
        let mut v = [0u32; STEP];
        for k in 0..STEP {
            v[k] = read::<E>(&s[k]);
        }
        if let Some(r) = restart
            && v.iter().fold(false, |any, &x| any | (x == r))
        {
            break;
        }
        for k in 0..STEP {
            let e = v[k].wrapping_add(base) & INDEX_MASK;
            o[k] = e;
            vlo[k] = vlo[k].min(e);
            vhi[k] = vhi[k].max(e);
        }
        done += STEP;
    }
    let mut l = vlo.into_iter().fold(*lo, u32::min);
    let mut h = vhi.into_iter().fold(*hi, u32::max);
    while done < n {
        let x = read::<E>(&elems[done]);
        if restart == Some(x) {
            break;
        }
        let e = x.wrapping_add(base) & INDEX_MASK;
        out[done] = e;
        l = l.min(e);
        h = h.max(e);
        done += 1;
    }
    (*lo, *hi) = (l, h);
    done
}

/// Indices read per step by [`bounds16`]: one 64-byte line of 16-bit indices.
const STEP16: usize = 32;

/// The smallest and largest of the big-endian 16-bit indices in `src` (`src.len() / 2` of
/// them), or `None` when there is none or one of them is `restart`.
///
/// This is the whole index pass of a 16-bit triangle-list draw the GPU can read as the guest
/// wrote it: the draw engine needs only the span the draw's vertices cover (its vertex block),
/// and the backend byte-swaps the indices as it copies them ([`swap16`]), with the vertex data
/// base index as the draw's base vertex. Nothing is written, and a restart index (which cuts
/// the list, so the draw takes the [`scan`] path) is looked for in the same pass rather than
/// branched on per step.
#[inline(always)]
pub fn bounds16(src: &[u8], restart: Option<u32>) -> Option<(u16, u16)> {
    let (elems, _) = src.as_chunks::<2>();
    if elems.is_empty() {
        return None;
    }
    // A restart value no 16-bit index can hold never matches.
    let r = restart.and_then(|r| u16::try_from(r).ok());
    let (rv, check) = (r.unwrap_or(0), r.is_some());
    let (mut vlo, mut vhi, mut hit) = ([u16::MAX; STEP16], [0u16; STEP16], [0u16; STEP16]);
    let (steps, tail) = elems.as_chunks::<STEP16>();
    for s in steps {
        for k in 0..STEP16 {
            let x = u16::from_be_bytes(s[k]);
            vlo[k] = vlo[k].min(x);
            vhi[k] = vhi[k].max(x);
            hit[k] |= u16::from(x == rv);
        }
    }
    let mut lo = vlo.into_iter().fold(u16::MAX, u16::min);
    let mut hi = vhi.into_iter().fold(0, u16::max);
    let mut found = hit.into_iter().fold(0, |a, b| a | b) != 0;
    for e in tail {
        let x = u16::from_be_bytes(*e);
        lo = lo.min(x);
        hi = hi.max(x);
        found |= x == rv;
    }
    (!(check && found)).then_some((lo, hi))
}

/// Entries in a [`BoundsMemo`] (a power of two).
const MEMO_SETS: usize = 256;

/// A kept answer: the buffer (address, length, restart value), the write epoch it was read at
/// and its bounds.
type BoundsEntry = ((usize, usize, Option<u32>), u32, (u16, u16));

/// [`bounds16`]'s answers by index buffer (address, length and restart value), kept while no
/// write reaches the indices: a mesh's index buffer is drawn every frame, mostly unchanged, so
/// most draws read the span from here instead of every index again. Direct-mapped; an answer
/// of `None` is not kept.
pub struct BoundsMemo {
    e: [Option<BoundsEntry>; MEMO_SETS],
}

impl Default for BoundsMemo {
    fn default() -> Self {
        Self::new()
    }
}

impl BoundsMemo {
    /// An empty memo.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            e: [None; MEMO_SETS],
        }
    }

    /// [`bounds16`] of `src`, from the memo when the entry for this buffer is there and
    /// `unwritten(epoch)` says nothing wrote `src` since the write epoch it was read at; `now`
    /// is the current epoch, which a fresh answer is kept under (taken before the read, so a
    /// write during it is seen next time).
    pub fn get(
        &mut self,
        src: &[u8],
        restart: Option<u32>,
        now: u32,
        unwritten: impl FnOnce(u32) -> bool,
    ) -> Option<(u16, u16)> {
        let key = (src.as_ptr() as usize, src.len(), restart);
        let set = ((key.0 >> 1) ^ (key.1.wrapping_mul(0x9E37_79B1))) & (MEMO_SETS - 1);
        if let Some((k, epoch, r)) = self.e[set]
            && k == key
            && unwritten(epoch)
        {
            return Some(r);
        }
        let r = bounds16(src, restart);
        self.e[set] = r.map(|r| (key, now, r));
        r
    }
}

/// Copies the big-endian 16-bit indices in `src` into `dst` in the host's order (little-endian
/// on every host this runs on): `min(src.len(), dst.len()) / 2` of them.
#[inline(always)]
pub fn swap16(dst: &mut [u8], src: &[u8]) {
    let (s, _) = src.as_chunks::<2>();
    let (d, _) = dst.as_chunks_mut::<2>();
    for (d, s) in d.iter_mut().zip(s) {
        *d = u16::from_be_bytes(*s).to_ne_bytes();
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn bounds_memo() {
        let mut m = super::BoundsMemo::new();
        let mut b = [0u8, 5, 0, 2, 0, 9, 0, 7];
        assert_eq!(m.get(&b, None, 1, |_| panic!("no entry yet")), Some((2, 9)));
        // Kept: answered without reading, at the epoch it was read at.
        assert_eq!(m.get(&b, None, 2, |e| e == 1), Some((2, 9)));
        // Another restart value or length is another buffer.
        assert_eq!(m.get(&b, Some(9), 2, |_| true), None);
        assert_eq!(m.get(&b[..4], None, 2, |_| true), Some((2, 5)));
        // Written since: read again.
        b[1] = 1;
        assert_eq!(m.get(&b, None, 3, |_| false), Some((1, 9)));
        assert_eq!(m.get(&b, None, 3, |e| e == 3), Some((1, 9)));
    }

    use super::*;

    /// A xorshift stream from `seed`.
    fn rng(mut seed: u32) -> impl FnMut() -> u32 {
        move || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed
        }
    }

    fn bytes(xs: &[u32], esz: usize) -> Vec<u8> {
        xs.iter()
            .flat_map(|x| x.to_be_bytes()[4 - esz..].to_vec())
            .collect()
    }

    /// [`scan`] against the C loop's answer, one index at a time; returns how many it took.
    fn check(xs: &[u32], esz: usize, base: u32, restart: Option<u32>) -> usize {
        let src = bytes(xs, esz);
        let mut out = vec![0; xs.len()];
        // Bounds a run already has are kept.
        let (mut lo, mut hi) = (5, 50);
        let n = if esz == 4 {
            scan::<4>(&src, base, restart, &mut out, &mut lo, &mut hi)
        } else {
            scan::<2>(&src, base, restart, &mut out, &mut lo, &mut hi)
        };
        let want: Vec<u32> = src
            .chunks_exact(esz)
            .map(|c| c.iter().fold(0, |a, &b| (a << 8) | u32::from(b)))
            .take_while(|&x| restart != Some(x))
            .map(|x| x.wrapping_add(base) & INDEX_MASK)
            .collect();
        assert_eq!(out[..n], want, "{esz} {base:#x} {restart:?}");
        let fold = |init, f: fn(u32, u32) -> u32| want.iter().copied().fold(init, f);
        assert_eq!((lo, hi), (fold(5, u32::min), fold(50, u32::max)));
        n
    }

    #[test]
    fn matches_one_at_a_time() {
        let mut rnd = rng(0x1234_5678);
        for len in [0usize, 1, 7, 15, 16, 17, 31, 32, 33, 100, 1000] {
            let xs: Vec<u32> = (0..len).map(|_| rnd() & 0xFFFF).collect();
            for esz in [2, 4] {
                for base in [0, 5, 0xFFFF0, u32::MAX] {
                    check(&xs, esz, base, None);
                    check(&xs, esz, base, Some(0xFFFF));
                }
            }
        }
    }

    #[test]
    fn stops_at_the_restart_index() {
        for at in [0usize, 3, 15, 16, 17, 40] {
            let mut xs: Vec<u32> = (0..64).map(|i| i * 3 + 1).collect();
            xs[at] = 0xFFFF;
            assert_eq!(check(&xs, 2, 7, Some(0xFFFF)), at);
            assert_eq!(check(&xs, 4, 7, Some(0xFFFF)), at);
        }
        // A 32-bit restart value never matches a 16-bit index.
        check(&[1, 2, 0xFFFF, 3], 2, 0, Some(0x1_FFFF));
    }

    #[test]
    fn bounds16_and_swap16_match_one_at_a_time() {
        let mut rnd = rng(0x9E37_79B9);
        for len in [0usize, 1, 2, 31, 32, 33, 64, 95, 1000] {
            let xs: Vec<u32> = (0..len).map(|_| rnd() % 0xFFFF).collect();
            let src = bytes(&xs, 2);
            let (mn, mx) = (xs.iter().min(), xs.iter().max());
            let want = mn.zip(mx).map(|(&l, &h)| (l as u16, h as u16));
            assert_eq!(bounds16(&src, None), want, "{len}");
            assert_eq!(bounds16(&src, Some(0xFFFF)), want, "{len}");
            assert_eq!(bounds16(&src, Some(0x1_0000 + 7)), want, "{len}");
            let mut dst = vec![0u8; src.len()];
            swap16(&mut dst, &src);
            let got: Vec<u32> = dst
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| u32::from(u16::from_ne_bytes(*c)))
                .collect();
            assert_eq!(got, xs);
            // A restart index anywhere, in a whole step or the tail: no bounds.
            let ats = [0, len / 2, len.saturating_sub(1)];
            for at in ats.into_iter().filter(|&a| a < len) {
                let mut ys = xs.clone();
                ys[at] = 0xFFFF;
                assert_eq!(bounds16(&bytes(&ys, 2), Some(0xFFFF)), None, "{len} {at}");
            }
        }
    }
}

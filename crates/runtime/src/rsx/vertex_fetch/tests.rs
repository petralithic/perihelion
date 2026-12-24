//! Ported from ps3recomp's `test_vertex_fetch_plan.c` and `test_vertex_current_color.c`,
//! plus the remap and decode cases.
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::manual_is_multiple_of,
    clippy::unnecessary_box_returns,
    clippy::needless_range_loop
)]

use std::ffi::c_void;

use super::remap::Remap;
use super::*;
use crate::rsx::dispatch::tests::file;

const GUEST: usize = 1 << 16;

/// Two locations of guest memory, each mapped up to `end`.
struct Guest {
    mem: [Vec<u8>; 2],
    end: [u32; 2],
}

unsafe extern "C" fn guest_ptr(user: *mut c_void, loc: u32, off: u32, min: u32) -> *const u8 {
    // SAFETY: the tests pass a live Guest.
    let g = unsafe { &*user.cast::<Guest>() };
    let l = (loc & 1) as usize;
    if u64::from(off) + u64::from(min) > u64::from(g.end[l]) {
        return std::ptr::null();
    }
    g.mem[l].as_ptr().wrapping_add(off as usize)
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0 as u32
    }
}

/// The walk `prepare` replaced: every reference, once per attribute.
fn ref_prepare(p: &mut Plan, refs: &[Ref]) {
    for slot in 0..usize::from(p.layout.count) {
        let attr = usize::from(p.layout.attrs[slot]);
        let (inline, bytes, istride, ioff) = (
            p.inline_data,
            p.inline_bytes,
            p.inline_stride,
            p.inline_off[attr],
        );
        let (gp, user, base, divider) = (p.guest_ptr, p.guest_user, p.base_offset, p.divider_mask);
        let f = &mut p.attr[attr];
        (f.stable_base, f.stable_first, f.stable_last) = (std::ptr::null(), 0, 0);
        if refs.is_empty() || f.desc.ty == 0 || f.desc.size == 0 || f.elem_size == 0 {
            continue;
        }
        if !inline.is_null() {
            let stride = if istride != 0 { istride } else { f.stride };
            if stride == 0 || ioff + f.elem_size > stride || bytes / stride == 0 {
                continue;
            }
            f.stride = stride;
            f.stable_base = inline.wrapping_add(ioff as usize);
            f.stable_last = bytes / stride - 1;
            continue;
        }
        let Some(gp) = gp else { continue };
        let els = refs
            .iter()
            .map(|&r| element(r, f.desc.frequency, (divider >> attr) & 1));
        let (first, last) = (els.clone().min().unwrap(), els.max().unwrap());
        let prefix = u64::from((base.wrapping_add(f.desc.offset)) & 0x0FFF_FFFF);
        let start = prefix + u64::from(first) * u64::from(f.stride);
        let end = prefix + u64::from(last) * u64::from(f.stride) + u64::from(f.elem_size);
        if start > u64::from(u32::MAX) || end > 1 << 32 || end <= start {
            continue;
        }
        let b = unsafe { gp(user, f.desc.location, start as u32, (end - start) as u32) };
        if !b.is_null() {
            (f.stable_base, f.stable_first, f.stable_last) = (b, first, last);
        }
    }
}

fn random_plan(rng: &mut Rng, g: &mut Guest, inline: Option<&[u8]>) -> Plan {
    let mut p = Plan {
        layout: Layout::new(rng.next() & 0xFFFF),
        guest_ptr: Some(guest_ptr),
        guest_user: (&raw mut *g).cast(),
        ..Plan::default()
    };
    p.base_offset = if rng.next() % 4 == 0 {
        rng.next() % 256
    } else {
        0
    };
    if rng.next() % 8 == 0 {
        p.base_offset += (1 + rng.next() % 15) << 28;
    }
    p.divider_mask = rng.next() & 0xFFFF;
    for f in &mut p.attr {
        let r = rng.next() % 16;
        f.desc.ty = if r < 6 {
            FLOAT
        } else if r < 7 {
            0
        } else {
            1 + rng.next() % 7
        };
        f.desc.size = if rng.next() % 8 == 0 {
            rng.next() % 6
        } else {
            1 + rng.next() % 4
        };
        f.elem_size = attrib_size(f.desc.ty, f.desc.size);
        f.desc.stride = if rng.next() % 4 == 0 {
            0
        } else {
            f.elem_size + (rng.next() % 3) * 4
        };
        f.stride = if f.desc.stride != 0 {
            f.desc.stride
        } else {
            f.elem_size
        };
        f.desc.frequency = if rng.next() % 4 == 0 {
            rng.next() % 4
        } else {
            0
        };
        f.desc.offset = rng.next() % 4096;
        f.desc.location = rng.next() & 1;
    }
    if let Some(inl) = inline {
        let mut packed = 0;
        for (o, f) in p.inline_off.iter_mut().zip(&p.attr) {
            *o = packed;
            if f.desc.ty != 0 && f.desc.size != 0 {
                packed += f.elem_size;
            }
        }
        p.inline_stride = if packed != 0 { packed } else { 16 };
        p.inline_data = inl.as_ptr();
        p.inline_bytes = inl.len() as u32;
    }
    p
}

fn one_attr_plan(g: &mut Guest, attr: usize, desc: Desc) -> Plan {
    let mut p = Plan {
        layout: Layout::new(1 << attr),
        guest_ptr: Some(guest_ptr),
        guest_user: (&raw mut *g).cast(),
        ..Plan::default()
    };
    let f = &mut p.attr[attr];
    f.desc = desc;
    f.elem_size = attrib_size(desc.ty, desc.size);
    f.stride = desc.stride;
    p
}

fn fetch(p: &Plan, r: Ref) -> Option<[f32; 4]> {
    let mut out = [0u8; 16];
    unsafe { p.fetch_one(r, &mut out) }.then(|| {
        std::array::from_fn(|i| f32::from_ne_bytes(out[i * 4..i * 4 + 4].try_into().unwrap()))
    })
}

fn guest() -> Box<Guest> {
    Box::new(Guest {
        mem: [vec![0; GUEST], vec![0; GUEST]],
        end: [GUEST as u32; 2],
    })
}

/// Base + array offset wraps at 28 bits (Resistance: Fall of Man's lighting stream), for the
/// mapped span and the per-element fetch.
#[test]
fn offset_wraps_at_28_bits() {
    let mut g = guest();
    let local = 0x100;
    for v in 0..4 {
        for c in 0..4 {
            g.mem[0][local + v * 4 + c] = (10 * v + c + 1) as u8;
        }
    }
    for stable in [false, true] {
        let base = 0x0D92_72C0u32;
        let mut p = one_attr_plan(
            &mut g,
            4,
            Desc {
                ty: UINT8,
                size: 4,
                stride: 4,
                offset: (0x1000_0000 + local as u32).wrapping_sub(base),
                ..Desc::default()
            },
        );
        p.base_offset = base;
        let refs: Vec<Ref> = (0..4)
            .map(|v| Ref {
                vertex_id: v,
                base_index: 0,
            })
            .collect();
        if stable {
            p.prepare(&refs);
            assert_eq!(p.attr[4].stable_base, g.mem[0].as_ptr().wrapping_add(local));
        }
        for (v, &r) in refs.iter().enumerate() {
            let out = fetch(&p, r).unwrap();
            assert_eq!((out[0], out[3]), ((10 * v + 1) as f32, (10 * v + 4) as f32));
        }
    }
}

/// Frequency 1 under modulo reads element 0 for every vertex; under division, per vertex.
#[test]
fn modulo_frequency_one() {
    let mut g = guest();
    for e in 0..4 {
        for c in 0..3 {
            let at = 256 + e * 12 + c * 4;
            g.mem[0][at..at + 4].copy_from_slice(&((10 * (e + 1) + c) as f32).to_be_bytes());
        }
    }
    let refs: Vec<Ref> = (0..4)
        .map(|v| Ref {
            vertex_id: v,
            base_index: 0,
        })
        .collect();
    for modulo in 0..2u32 {
        let desc = Desc {
            ty: FLOAT,
            size: 3,
            stride: 12,
            frequency: 1,
            offset: 256,
            location: 0,
        };
        let mut p = one_attr_plan(&mut g, 0, desc);
        p.divider_mask = modulo;
        p.prepare(&refs);
        let f = &p.attr[0];
        assert!(!f.stable_base.is_null());
        assert_eq!(
            (f.stable_first, f.stable_last),
            (0, if modulo != 0 { 0 } else { 3 })
        );
        for (i, &r) in refs.iter().enumerate() {
            let want = if modulo != 0 {
                10.0
            } else {
                (10 * (i + 1)) as f32
            };
            let out = fetch(&p, r).unwrap();
            assert_eq!((out[0], out[2]), (want, want + 2.0));
        }
    }
}

/// Random plans (every type, strides, offsets, dividers, partly unmapped memory, inline
/// streams, references across the 20-bit wrap): `prepare` maps what the per-attribute walk
/// did, and `fetch_many` gives `fetch_one`'s bytes and result.
#[test]
fn random_plans_match_the_walk_and_one_vertex_fetch() {
    const PLANS: usize = 6000;
    const MAXV: u32 = 200;
    let mut rng = Rng(0x243F_6A88_85A3_08D3);
    let mut g = guest();
    for i in 0..GUEST {
        g.mem[0][i] = rng.next() as u8;
        g.mem[1][i] = rng.next() as u8;
    }
    let inl: Vec<u8> = (0..8192).map(|_| rng.next() as u8).collect();
    let (mut stable, mut divided, mut fetched) = (0, 0, 0);
    for n in 0..PLANS {
        for l in 0..2 {
            g.end[l] = if rng.next() % 3 == 0 {
                rng.next() % GUEST as u32
            } else {
                GUEST as u32
            };
        }
        let use_inline = rng.next() % 5 == 0;
        let len = rng.next() as usize % inl.len();
        let mut p = random_plan(&mut rng, &mut g, use_inline.then_some(&inl[..len]));
        let count = 1 + rng.next() % MAXV;
        let base = if rng.next() % 4 == 0 {
            rng.next() % 64
        } else {
            0
        };
        let start = if rng.next() % 4 == 0 {
            0x000F_FFFF - rng.next() % 400
        } else {
            0
        };
        let refs: Vec<Ref> = (0..count)
            .map(|_| {
                let id = if rng.next() % 8 == 0 {
                    rng.next()
                } else {
                    rng.next() % 300
                };
                Ref {
                    vertex_id: start.wrapping_add(id),
                    base_index: base,
                }
            })
            .collect();
        let mut walk = p;
        p.prepare(&refs);
        ref_prepare(&mut walk, &refs);

        let stride = p.layout.stride as usize;
        let mut one = vec![0xCDu8; refs.len() * stride];
        let mut ok_one = true;
        for (i, &r) in refs.iter().enumerate() {
            ok_one = unsafe { p.fetch_one(r, &mut one[i * stride..]) };
            if !ok_one {
                break;
            }
        }
        let mut many = vec![0xCDu8; refs.len() * stride];
        let ok_many = unsafe { fetch_many(&p, &refs, many.as_mut_ptr()) };
        assert_eq!(ok_one, ok_many, "plan {n}");
        if ok_one {
            assert!(one == many, "plan {n}: fetch_many differs from fetch_one");
            fetched += 1;
        }
        for (a, (x, y)) in p.attr.iter().zip(&walk.attr).enumerate() {
            assert_eq!(
                (x.stable_base, x.stable_first, x.stable_last, x.stride),
                (y.stable_base, y.stable_first, y.stable_last, y.stride),
                "plan {n} attr {a}"
            );
            if !y.stable_base.is_null() {
                stable += 1;
                divided += usize::from(x.desc.frequency > 1);
            }
        }
    }
    assert!(stable >= PLANS && divided >= 100 && fetched >= PLANS / 2);
}

fn set4f(f: &mut crate::rsx::dispatch::tests::File, attr: u32, v: [f32; 4], seen: bool) {
    for (i, x) in v.iter().enumerate() {
        let idx = ((M_VTX_ATTR_4F + attr * 0x10) >> 2) as usize + i;
        f.head.regs[idx] = x.to_bits();
        if seen {
            // SAFETY: `seen` lies inside File.
            unsafe {
                (&raw mut *f)
                    .byte_add(OFFSET_SEEN + idx * 4)
                    .cast::<u32>()
                    .write(1);
            }
        }
    }
}

/// An unwritten colour is white; an explicit one (even (0, 0, 0, 1), or one component
/// written) stays, through the default, `fetch_one` and `fetch_many`.
#[test]
fn current_color() {
    let check = |f: &crate::rsx::dispatch::tests::File, attr: u32, want: [f32; 4]| {
        let r = unsafe { Regs::of((&raw const *f).cast()) };
        assert_eq!(r.default_value(attr), want);
        let p = Plan::new(&r, &Layout::new(1 << attr), None, std::ptr::null_mut());
        let refs = [
            Ref {
                vertex_id: 1,
                base_index: 0,
            },
            Ref {
                vertex_id: 5,
                base_index: 0,
            },
        ];
        assert_eq!(fetch(&p, refs[0]), Some(want));
        let mut many = [0f32; 8];
        assert!(unsafe { fetch_many(&p, &refs, many.as_mut_ptr().cast()) });
        assert_eq!((&many[..4], &many[4..]), (&want[..], &want[..]));
    };
    let black = [0.0, 0.0, 0.0, 1.0];
    let color = [0.25, 0.5, 0.75, 1.0];
    let f = file();
    check(&f, 3, [1.0; 4]);
    check(&f, 4, black);
    let mut f = file();
    set4f(&mut f, 3, black, true);
    check(&f, 3, black);
    for lane in 0..4 {
        let mut f = file();
        let idx = ((M_VTX_ATTR_4F + 3 * 0x10) >> 2) as usize + lane;
        unsafe {
            (&raw mut *f)
                .byte_add(OFFSET_SEEN + idx * 4)
                .cast::<u32>()
                .write(1);
        }
        check(&f, 3, black);
    }
    let mut f = file();
    set4f(&mut f, 3, color, true);
    check(&f, 3, color);
}

/// The inline layout packs enabled attributes in register order; the largest declared stride
/// wins.
#[test]
fn inline_layout() {
    let mut f = file();
    // attr 0: FLOAT x3 (12 bytes), attr 2: UNORM8 x4 (4 bytes), stride 0.
    f.head.regs[(M_VTXFMT >> 2) as usize] = FLOAT | (3 << 4);
    f.head.regs[(M_VTXFMT >> 2) as usize + 2] = UNORM8 | (4 << 4);
    let r = unsafe { Regs::of((&raw const *f).cast()) };
    let (off, stride) = r.inline_layout();
    assert_eq!(
        (off[0], off[1], off[2], off[3], stride),
        (0, 12, 12, 16, 16)
    );
    f.head.regs[(M_VTXFMT >> 2) as usize + 2] |= 20 << 8;
    let r = unsafe { Regs::of((&raw const *f).cast()) };
    assert_eq!(r.inline_layout().1, 20);
}

/// The remap keeps first-use order and maps every occurrence, on the id table and the hash,
/// across builds of different sizes.
#[test]
fn remap_matches_first_use_order() {
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    let mut remap = Remap::default();
    for n in 0..3000 {
        let count = 1 + rng.next() as usize % 700;
        let spread = [8, 300, 100_000, u32::MAX][n % 4];
        let bases = if n % 3 == 0 { 3 } else { 1 };
        let orig: Vec<Ref> = (0..count)
            .map(|_| Ref {
                vertex_id: rng.next() % spread,
                base_index: rng.next() % bases,
            })
            .collect();
        let mut want = Vec::new();
        let occ: Vec<u32> = orig
            .iter()
            .map(|r| {
                want.iter().position(|w| w == r).unwrap_or_else(|| {
                    want.push(*r);
                    want.len() - 1
                }) as u32
            })
            .collect();
        let mut refs = orig;
        let unique = remap.build(&mut refs).unwrap() as usize;
        assert_eq!(&refs[..unique], &want[..], "build {n}");
        assert_eq!(&remap.occurrences()[..count], &occ[..], "build {n}");
        assert_eq!(remap.index(count as u32 - 1), occ[count - 1]);
    }
    assert_eq!(remap.index(1 << 20), 1 << 20);
    assert_eq!(remap.build(&mut []), Some(0));
}

#[test]
fn topology() {
    assert_eq!(topology_indexed(5, false), Some(false));
    assert_eq!(topology_indexed(5, true), Some(true));
    assert_eq!(topology_indexed(8, false), Some(true));
    assert_eq!(topology_indexed(1, true), None);
}

#[test]
fn half_and_packed_normals_decode_as_the_c_did() {
    assert_eq!(be_f16([0x3C, 0x00]), 1.0);
    assert_eq!(be_f16([0xC0, 0x00]), -2.0);
    assert_eq!(be_f16([0x00, 0x01]).to_bits(), 0, "subnormal flushed");
    assert_eq!(be_f16([0x80, 0x01]).to_bits(), 0x8000_0000, "signed zero");
    assert!(be_f16([0x7C, 0x00]).is_infinite());
    // x = -1 (0x7FF), y = 1023 (0x3FF), z = -512 (0x200)
    let w: u32 = 0x7FF | (0x3FF << 11) | (0x200 << 22);
    let v = unsafe { cmp32(w.to_be_bytes().as_ptr()) };
    assert_eq!(v, [-1.0 / 1023.0, 1.0, -512.0 / 511.0, 1.0]);
    let b = [0x80u8, 0x00, 0x7F, 0xFF];
    assert_eq!(
        unsafe { decode_element(SINT16, 2, b.as_ptr()) },
        Some([-32768.0, 32767.0, 0.0, 1.0])
    );
    assert_eq!(
        unsafe { decode_element(SNORM16, 1, b[2..].as_ptr()) },
        Some([1.0, 0.0, 0.0, 1.0])
    );
    assert_eq!(unsafe { decode_element(0, 2, b.as_ptr()) }, None);
    assert_eq!(unsafe { decode_element(0, 0, b.as_ptr()) }, Some(DEFAULT));
}

/// Behaviour change: a divided element whose offset passes 4 GiB has no data (the attribute's
/// default). The C wrapped the offset and read whatever sat at the low address.
#[test]
fn element_past_4_gib_reads_the_default() {
    let mut g = guest();
    g.mem[0][0x80..0x90].fill(0x3F);
    let desc = Desc {
        ty: FLOAT,
        size: 4,
        stride: 16,
        frequency: 2,
        offset: 0x100,
        location: 0,
    };
    let mut p = one_attr_plan(&mut g, 1, desc);
    p.attr[1].default_value = [7.0; 4];
    // element 0x7FFF_FFF8 * 16 + 0x100 = 0x8_0000_0080: the C read offset 0x80.
    let r = Ref {
        vertex_id: 0xFFFF_FFF0,
        base_index: 0,
    };
    assert_eq!(fetch(&p, r), Some([7.0; 4]));
    let mut p0 = one_attr_plan(&mut g, 0, desc);
    p0.attr[0].default_value = [7.0; 4];
    assert_eq!(
        fetch(&p0, r),
        None,
        "attribute 0 without data drops the vertex"
    );
}

/// Behaviour change: an occurrence past the last build maps to itself. The C returned an
/// earlier, longer draw's entry there.
#[test]
fn remap_index_past_the_last_build_is_identity() {
    let mut remap = Remap::default();
    let r = |v| Ref {
        vertex_id: v,
        base_index: 0,
    };
    remap.build(&mut [r(9), r(9), r(9), r(9)]).unwrap();
    remap.build(&mut [r(1), r(2)]).unwrap();
    assert_eq!((remap.index(1), remap.index(3)), (1, 3));
    assert_eq!(remap.occurrences(), &[0, 1]);
}

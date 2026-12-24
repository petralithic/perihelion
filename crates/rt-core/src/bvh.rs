//! The bounding volume hierarchy every backend that doesn't own its structures traverses: a
//! binned-SAH binary build collapsed to a 4-wide tree in the GPU's own layout ([`Node4`]),
//! plus refit for meshes whose triangles move but keep their topology.
//!
//! The same builder serves both levels: over triangles for a mesh (bottom level) and over
//! instance boxes for a frame (top level). Nodes are written parents first (every child index
//! is larger than its parent's), so a refit is one reverse pass.

use crate::math::Aabb;

/// Children per node.
pub const WIDTH: usize = 4;
/// Set in a child word that is a leaf.
pub const LEAF: u32 = 1 << 31;
/// An unused child slot.
pub const INVALID: u32 = u32::MAX;
/// The most primitives a leaf holds (three bits of count).
pub const MAX_LEAF: u32 = 8;
/// The first primitive of a leaf is below this (28 bits).
pub const MAX_FIRST: u32 = 1 << 28;

/// The child word for a leaf of `count` primitives (1 to [`MAX_LEAF`]) from slot `first`.
#[inline]
#[must_use]
pub const fn leaf(first: u32, count: u32) -> u32 {
    LEAF | ((count - 1) << 28) | first
}

/// `(first, count)` of a leaf child word.
#[inline]
#[must_use]
pub const fn leaf_range(word: u32) -> (u32, u32) {
    (word & (MAX_FIRST - 1), ((word >> 28) & 7) + 1)
}

/// One 4-wide node, 112 bytes: the four children's boxes as structure-of-arrays (so a shader
/// tests all four with float4 maths) and the four child words. A child word is the index of
/// another node, [`leaf`] for a leaf, or [`INVALID`] (whose box is empty, so it never hits).
/// On the GPU it is seven `float4`s: min x, max x, min y, max y, min z, max z, children.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Node4 {
    pub min_x: [f32; 4],
    pub max_x: [f32; 4],
    pub min_y: [f32; 4],
    pub max_y: [f32; 4],
    pub min_z: [f32; 4],
    pub max_z: [f32; 4],
    pub child: [u32; 4],
}

const _: () = assert!(size_of::<Node4>() == 112);

impl Default for Node4 {
    fn default() -> Self {
        Self {
            min_x: [f32::INFINITY; 4],
            max_x: [f32::NEG_INFINITY; 4],
            min_y: [f32::INFINITY; 4],
            max_y: [f32::NEG_INFINITY; 4],
            min_z: [f32::INFINITY; 4],
            max_z: [f32::NEG_INFINITY; 4],
            child: [INVALID; 4],
        }
    }
}

impl Node4 {
    #[inline]
    pub const fn set_box(&mut self, i: usize, b: &Aabb) {
        self.min_x[i] = b.min[0];
        self.max_x[i] = b.max[0];
        self.min_y[i] = b.min[1];
        self.max_y[i] = b.max[1];
        self.min_z[i] = b.min[2];
        self.max_z[i] = b.max[2];
    }

    #[inline]
    #[must_use]
    pub const fn child_box(&self, i: usize) -> Aabb {
        Aabb {
            min: [self.min_x[i], self.min_y[i], self.min_z[i]],
            max: [self.max_x[i], self.max_y[i], self.max_z[i]],
        }
    }

    /// The union of the four children's boxes.
    #[must_use]
    pub fn bounds(&self) -> Aabb {
        let mut b = Aabb::EMPTY;
        for i in 0..WIDTH {
            if self.child[i] != INVALID {
                b.merge(&self.child_box(i));
            }
        }
        b
    }
}

/// Build settings.
#[derive(Clone, Copy, Debug)]
pub struct BuildParams {
    /// Largest leaf (1 to [`MAX_LEAF`]).
    pub max_leaf: u32,
    /// SAH bins per axis.
    pub bins: usize,
    /// The cost of visiting a node against intersecting one primitive.
    pub traversal_cost: f32,
}

impl BuildParams {
    /// Triangles: leaves of up to four, as most GPU traversals like.
    pub const TRIANGLES: Self = Self {
        max_leaf: 4,
        bins: 16,
        traversal_cost: 1.0,
    };
    /// Instances: leaves of one, since entering an instance costs a transform.
    pub const INSTANCES: Self = Self {
        max_leaf: 1,
        bins: 16,
        traversal_cost: 1.0,
    };
}

/// A built tree.
#[derive(Clone, Debug, Default)]
pub struct Bvh4 {
    /// Root first; every child index is larger than its parent's.
    pub nodes: Vec<Node4>,
    /// For each leaf slot, the primitive it holds (leaves index this, not the primitives).
    pub order: Vec<u32>,
    /// Everything.
    pub bounds: Aabb,
}

struct BNode {
    bounds: Aabb,
    first: u32,
    count: u32,
    /// The left child (right is `left + 1`), or `u32::MAX` for a leaf.
    left: u32,
}

#[derive(Clone, Copy)]
struct Bin {
    b: Aabb,
    n: u32,
}

/// Builds a tree over `boxes`. Primitives with an empty box (degenerate or NaN input) are left
/// out of every leaf; [`Bvh4::order`] then holds only the rest.
#[must_use]
pub fn build(boxes: &[Aabb], p: BuildParams) -> Bvh4 {
    assert!(
        boxes.len() < MAX_FIRST as usize,
        "too many primitives for one tree"
    );
    let max_leaf = p.max_leaf.clamp(1, MAX_LEAF);
    let bins = p.bins.clamp(2, 64);
    let mut order: Vec<u32> = (0..boxes.len() as u32)
        .filter(|&i| !boxes[i as usize].is_empty())
        .collect();
    let centers: Vec<[f32; 3]> = boxes.iter().map(Aabb::center).collect();
    if order.is_empty() {
        return Bvh4 {
            nodes: vec![Node4::default()],
            order,
            bounds: Aabb::EMPTY,
        };
    }

    let mut bnodes: Vec<BNode> = Vec::with_capacity(order.len() / max_leaf as usize * 2 + 1);
    let mut root_bounds = Aabb::EMPTY;
    for &i in &order {
        root_bounds.merge(&boxes[i as usize]);
    }
    bnodes.push(BNode {
        bounds: root_bounds,
        first: 0,
        count: order.len() as u32,
        left: u32::MAX,
    });
    let mut stack = vec![0u32];
    let mut bin = vec![
        Bin {
            b: Aabb::EMPTY,
            n: 0
        };
        bins
    ];
    let mut right_area = vec![0.0f32; bins];
    let mut right_n = vec![0u32; bins];
    while let Some(ni) = stack.pop() {
        let (first, count, area) = {
            let n = &bnodes[ni as usize];
            (n.first as usize, n.count as usize, n.bounds.half_area())
        };
        if count <= 1 {
            continue;
        }
        let range = first..first + count;
        let mut cb = Aabb::EMPTY;
        for &i in &order[range.clone()] {
            cb.grow(centers[i as usize]);
        }
        // Best split over the three axes: (cost, axis, split bin).
        let mut best = (f32::INFINITY, usize::MAX, 0usize);
        for axis in 0..3 {
            let lo = cb.min[axis];
            let extent = cb.max[axis] - lo;
            if extent <= 0.0 || !extent.is_finite() {
                continue;
            }
            let k = bins as f32 / extent;
            bin.fill(Bin {
                b: Aabb::EMPTY,
                n: 0,
            });
            for &i in &order[range.clone()] {
                let b = (((centers[i as usize][axis] - lo) * k) as usize).min(bins - 1);
                bin[b].n += 1;
                bin[b].b.merge(&boxes[i as usize]);
            }
            let mut acc = Aabb::EMPTY;
            let mut n = 0;
            for s in (1..bins).rev() {
                acc.merge(&bin[s].b);
                n += bin[s].n;
                right_area[s] = acc.half_area();
                right_n[s] = n;
            }
            let mut acc = Aabb::EMPTY;
            let mut n = 0;
            for s in 1..bins {
                acc.merge(&bin[s - 1].b);
                n += bin[s - 1].n;
                if n == 0 || right_n[s] == 0 {
                    continue;
                }
                let c = acc
                    .half_area()
                    .mul_add(n as f32, right_area[s] * right_n[s] as f32);
                if c < best.0 {
                    best = (c, axis, s);
                }
            }
        }
        let leaf_cost = count as f32;
        let split_cost = if area > 0.0 {
            p.traversal_cost + best.0 / area
        } else {
            f32::INFINITY
        };
        if count <= max_leaf as usize && (best.1 == usize::MAX || leaf_cost <= split_cost) {
            continue;
        }
        let mid = if best.1 == usize::MAX {
            // Every centroid in one place: split the range in half.
            count / 2
        } else {
            let axis = best.1;
            let lo = cb.min[axis];
            let k = bins as f32 / (cb.max[axis] - lo);
            let slice = &mut order[range];
            let mut l = 0;
            for j in 0..slice.len() {
                let b = (((centers[slice[j] as usize][axis] - lo) * k) as usize).min(bins - 1);
                if b < best.2 {
                    slice.swap(l, j);
                    l += 1;
                }
            }
            if l == 0 || l == count { count / 2 } else { l }
        };
        let mut lb = Aabb::EMPTY;
        for &i in &order[first..first + mid] {
            lb.merge(&boxes[i as usize]);
        }
        let mut rb = Aabb::EMPTY;
        for &i in &order[first + mid..first + count] {
            rb.merge(&boxes[i as usize]);
        }
        let left = bnodes.len() as u32;
        bnodes.push(BNode {
            bounds: lb,
            first: first as u32,
            count: mid as u32,
            left: u32::MAX,
        });
        bnodes.push(BNode {
            bounds: rb,
            first: (first + mid) as u32,
            count: (count - mid) as u32,
            left: u32::MAX,
        });
        bnodes[ni as usize].left = left;
        stack.push(left);
        stack.push(left + 1);
    }

    // Collapse: each 4-wide node takes up to four binary descendants, opening the largest
    // interior one first.
    let mut nodes = vec![Node4::default()];
    let mut work = vec![(0u32, 0u32)];
    let mut kids: Vec<u32> = Vec::with_capacity(WIDTH);
    while let Some((bi, out)) = work.pop() {
        kids.clear();
        if bnodes[bi as usize].left == u32::MAX {
            kids.push(bi);
        } else {
            let l = bnodes[bi as usize].left;
            kids.extend([l, l + 1]);
            while kids.len() < WIDTH {
                let mut pick = usize::MAX;
                let mut pick_area = -1.0f32;
                for (j, &k) in kids.iter().enumerate() {
                    let n = &bnodes[k as usize];
                    if n.left != u32::MAX && n.bounds.half_area() > pick_area {
                        pick_area = n.bounds.half_area();
                        pick = j;
                    }
                }
                if pick == usize::MAX {
                    break;
                }
                let l = bnodes[kids[pick] as usize].left;
                kids[pick] = l;
                kids.push(l + 1);
            }
        }
        for (j, &k) in kids.iter().enumerate() {
            let n = &bnodes[k as usize];
            nodes[out as usize].set_box(j, &n.bounds);
            if n.left == u32::MAX {
                nodes[out as usize].child[j] = leaf(n.first, n.count);
            } else {
                let idx = nodes.len() as u32;
                nodes.push(Node4::default());
                nodes[out as usize].child[j] = idx;
                work.push((k, idx));
            }
        }
    }
    Bvh4 {
        nodes,
        order,
        bounds: root_bounds,
    }
}

impl Bvh4 {
    /// Recomputes every box from new primitive boxes, keeping the tree's shape. `boxes` is
    /// indexed like the build's input.
    pub fn refit(&mut self, boxes: &[Aabb]) {
        for n in (0..self.nodes.len()).rev() {
            for j in 0..WIDTH {
                let c = self.nodes[n].child[j];
                if c == INVALID {
                    continue;
                }
                let b = if c & LEAF != 0 {
                    let (first, count) = leaf_range(c);
                    let mut b = Aabb::EMPTY;
                    for &i in &self.order[first as usize..(first + count) as usize] {
                        b.merge(&boxes[i as usize]);
                    }
                    b
                } else {
                    self.nodes[c as usize].bounds()
                };
                self.nodes[n].set_box(j, &b);
            }
        }
        self.bounds = self.nodes[0].bounds();
    }

    /// The tree's SAH cost relative to its root box (node visits plus primitive tests per
    /// random ray that hits the root). A refit whose cost has grown well past the build's
    /// says the tree should be rebuilt.
    #[must_use]
    pub fn sah_cost(&self) -> f32 {
        let root = self.bounds.half_area();
        if root <= 0.0 {
            return 0.0;
        }
        let mut c = 1.0f32;
        for n in &self.nodes {
            for j in 0..WIDTH {
                let w = n.child[j];
                if w == INVALID {
                    continue;
                }
                let a = n.child_box(j).half_area() / root;
                c += if w & LEAF != 0 {
                    a * leaf_range(w).1 as f32
                } else {
                    a
                };
            }
        }
        c
    }

    /// The deepest path from the root, in nodes (traversal stacks must hold
    /// `3 * depth + 1` entries for a 4-wide tree).
    #[must_use]
    pub fn depth(&self) -> u32 {
        let mut d = vec![0u32; self.nodes.len()];
        d[0] = 1;
        let mut max = 1;
        for n in 0..self.nodes.len() {
            for &c in &self.nodes[n].child {
                if c != INVALID && c & LEAF == 0 {
                    d[c as usize] = d[n] + 1;
                    max = max.max(d[c as usize]);
                }
            }
        }
        max
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn grid(n: usize) -> Vec<Aabb> {
        let mut v = Vec::new();
        for i in 0..n {
            let x = (i % 37) as f32;
            let y = ((i / 37) % 23) as f32;
            let z = (i / (37 * 23)) as f32;
            v.push(Aabb {
                min: [x, y, z],
                max: [x + 0.5, y + 0.5, z + 0.5],
            });
        }
        v
    }

    fn check(bvh: &Bvh4, boxes: &[Aabb], max_leaf: u32) {
        let mut seen = vec![0u32; boxes.len()];
        for (n, node) in bvh.nodes.iter().enumerate() {
            for j in 0..WIDTH {
                let c = node.child[j];
                if c == INVALID {
                    continue;
                }
                let cb = node.child_box(j);
                if c & LEAF != 0 {
                    let (f, k) = leaf_range(c);
                    assert!(k <= max_leaf);
                    for &i in &bvh.order[f as usize..(f + k) as usize] {
                        seen[i as usize] += 1;
                        let b = &boxes[i as usize];
                        for a in 0..3 {
                            assert!(b.min[a] >= cb.min[a] && b.max[a] <= cb.max[a]);
                        }
                    }
                } else {
                    assert!(c as usize > n, "children after parents");
                    let inner = bvh.nodes[c as usize].bounds();
                    for a in 0..3 {
                        assert!(inner.min[a] >= cb.min[a] && inner.max[a] <= cb.max[a]);
                    }
                }
            }
        }
        assert!(
            seen.iter().all(|&s| s == 1),
            "every primitive in exactly one leaf"
        );
    }

    #[test]
    fn every_primitive_lands_in_one_leaf_inside_its_boxes() {
        for n in [1, 2, 3, 4, 5, 17, 1000, 20_000] {
            let boxes = grid(n);
            let bvh = build(&boxes, BuildParams::TRIANGLES);
            check(&bvh, &boxes, 4);
            let bvh = build(&boxes, BuildParams::INSTANCES);
            check(&bvh, &boxes, 1);
        }
    }

    #[test]
    fn identical_boxes_still_split_to_small_leaves() {
        let boxes = vec![
            Aabb {
                min: [0.0; 3],
                max: [1.0; 3]
            };
            1000
        ];
        let bvh = build(&boxes, BuildParams::TRIANGLES);
        check(&bvh, &boxes, 4);
        assert!(bvh.depth() < 16);
    }

    #[test]
    fn empty_boxes_are_left_out() {
        let mut boxes = grid(10);
        boxes[3] = Aabb::EMPTY;
        let bvh = build(&boxes, BuildParams::TRIANGLES);
        assert_eq!(bvh.order.len(), 9);
        assert!(!bvh.order.contains(&3));
        assert_eq!(build(&[], BuildParams::TRIANGLES).order.len(), 0);
    }

    #[test]
    fn refit_follows_moved_boxes_and_costs_more_when_scrambled() {
        let boxes = grid(5000);
        let mut bvh = build(&boxes, BuildParams::TRIANGLES);
        let cost = bvh.sah_cost();
        let moved: Vec<Aabb> = boxes
            .iter()
            .map(|b| Aabb {
                min: [b.min[0] + 3.0, b.min[1], b.min[2]],
                max: [b.max[0] + 3.0, b.max[1], b.max[2]],
            })
            .collect();
        bvh.refit(&moved);
        check(&bvh, &moved, 4);
        assert!(
            (bvh.sah_cost() - cost).abs() < cost * 0.01,
            "a translation keeps the cost"
        );
        let scrambled: Vec<Aabb> = (0..boxes.len())
            .map(|i| boxes[(i * 7919) % boxes.len()])
            .collect();
        bvh.refit(&scrambled);
        check(&bvh, &scrambled, 4);
        assert!(bvh.sah_cost() > cost * 2.0);
    }
}

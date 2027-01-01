use super::cache::beside;
use super::prewarm::{Kept, Take};
use super::*;
use ash::vk::Handle;
use std::path::Path;

fn variant(n: u64) -> Variant {
    let mut v = Variant {
        vs_hash: n,
        targets: 1,
        ..Variant::default()
    };
    v.seal();
    v
}

fn records(n: std::ops::Range<u64>) -> Vec<Variant> {
    n.map(variant).collect()
}

fn kept(most: usize) -> Kept {
    let mut k = Kept::default();
    k.most = most;
    k
}

#[test]
fn a_draw_takes_what_a_worker_built_once() {
    let (mut k, key) = (kept(8), variant(1).key());
    k.list(&records(0..3));
    assert_eq!(k.begin(key), Some(true));
    assert_eq!(k.take(key), Take::Building);
    let pipeline = vk::Pipeline::from_raw(5);
    k.finish(key, Some(pipeline));
    assert_eq!(k.count(), 1);
    assert_eq!(k.take(key), Take::Ready(pipeline));
    assert_eq!(k.take(key), Take::None);
    assert_eq!(k.count(), 1);
}

#[test]
fn a_variant_a_draw_needed_first_is_left_to_it() {
    let (mut k, key) = (kept(8), variant(1).key());
    k.list(&records(0..3));
    assert_eq!(k.take(key), Take::None);
    assert_eq!(k.begin(key), Some(false));
}

#[test]
fn one_that_failed_is_the_draws_to_build() {
    let (mut k, key) = (kept(8), variant(1).key());
    k.list(&records(0..3));
    assert_eq!(k.begin(key), Some(true));
    k.finish(key, None);
    assert_eq!((k.take(key), k.count()), (Take::None, 0));
}

#[test]
fn only_the_newest_are_kept() {
    let mut k = kept(4);
    k.list(&records(0..3));
    k.list(&records(3..6)); // room for one more
    let has = |k: &mut Kept, n| k.begin(variant(n).key()).is_some();
    let all: Vec<_> = (0..6).filter(|&n| has(&mut k, n)).collect();
    assert_eq!(all, [0, 1, 2, 5]);
    let mut k = kept(2);
    k.list(&records(0..3));
    assert!(!has(&mut k, 0) && has(&mut k, 1) && has(&mut k, 2));
}

#[test]
fn files_go_beside_the_cache_only_in_a_folder() {
    assert_eq!(
        beside(Path::new("run/pipelines.bin"), "shaders.state"),
        Some("run/shaders.state".into())
    );
    assert_eq!(beside(Path::new("pipelines.bin"), "shaders.state"), None);
}

#[test]
fn only_constant_factors_need_the_blend_constant() {
    let constants = (0..=18).filter(|&f| constant(f)).collect::<Vec<_>>();
    assert_eq!(constants, [10, 11, 12, 13]);
}

//! A static library of Perihelion's C-callable runtime functions, for builds that have no Rust
//! static library of their own: ps3recomp's runtime built alone, and its tests.
//!
//! The functions live in `perihelion-runtime` (its `ffi` modules, under their C names). A game
//! that links its own Rust static library makes that library depend on `perihelion-runtime`
//! and passes it to ps3recomp's CMake as `PS3RECOMP_RUST_LIB`, so the game carries one copy of
//! Rust's std; this crate is then not built.

pub use perihelion_runtime;

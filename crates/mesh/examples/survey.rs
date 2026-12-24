//! What smoothing would make of a dump, without writing a pack ([`perihelion_mesh::pack::survey`]):
//! per mesh its triangles split fully and split adaptively, and whether a skinned mesh's new
//! points can blend their bones' weights. No game run.
//!
//! `cargo run --release -p perihelion-mesh --example survey -- DUMP [ADAPTIVE_DEG] [--skinned|--only-skinned]`
//!
//! `ADAPTIVE_DEG` (default 10) is the bend in degrees above which an edge splits. The report goes
//! to stdout, one line a mesh and a totals line last.

use std::path::Path;

use perihelion_mesh::pack::{Filter, survey};
use perihelion_mesh::subdiv::Options;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let Some(dump) = args.first() else {
        eprintln!("usage: survey DUMP [ADAPTIVE_DEG] [--skinned|--only-skinned]");
        std::process::exit(2);
    };
    let deg: f32 = args
        .iter()
        .skip(1)
        .find_map(|a| a.parse().ok())
        .unwrap_or(10.0);
    let f = Filter {
        skinned: args.iter().any(|a| a == "--skinned"),
        only_skinned: args.iter().any(|a| a == "--only-skinned"),
        ..Filter::default()
    };
    match survey(
        Path::new(dump),
        &Options::default(),
        deg.to_radians().cos(),
        &f,
    ) {
        Ok(r) => print!("{r}"),
        Err(e) => {
            eprintln!("survey: {e}");
            std::process::exit(1);
        }
    }
}

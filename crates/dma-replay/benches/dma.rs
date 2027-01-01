//! The SPU DMA and lock-line replay benchmark: recorded MFC command windows
//! (`PERIHELION_DMA_REC`) replayed through the runtime's own `spu_wrch`/`spu_rdch`, checked and
//! timed.
//!
//! `DMA_REPLAY_DIR` (default `perihelion-dma-rec` in the temporary folder) holds the
//! window files; `DMA_REPLAY_FILES` (default 24, 0 for all) of them are used, spread evenly;
//! `DMA_REPLAY_ROUNDS` (default 15) timed rounds. Arguments name groups to run (`all`, `plain`,
//! `list`, `atomic`; default every group). Each group checks every window first (every
//! command's output against its recorded hash, every status read against its recorded value)
//! and fails on any difference (status reads only in `all`: a subset leaves out commands they\n//! count on), prints a digest of every replayed output for comparing two builds, then reports the median over rounds of the time per command:
//! a pass's time minus the time of its setup alone.

use std::path::PathBuf;
use std::time::Instant;

use perihelion_dma_replay::{Filter, Guest, Replay};

#[allow(clippy::too_many_lines)]
fn main() {
    let dir = std::env::var_os("DMA_REPLAY_DIR").map_or_else(
        || std::env::temp_dir().join("perihelion-dma-rec"),
        PathBuf::from,
    );
    let num = |k, d| {
        std::env::var(k)
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(d)
    };
    let (want, rounds): (usize, usize) = (
        num("DMA_REPLAY_FILES", 24),
        num("DMA_REPLAY_ROUNDS", 15).max(1),
    );
    let mut files: Vec<PathBuf> = std::fs::read_dir(&dir).map_or_else(
        |_| Vec::new(),
        |d| {
            d.filter_map(|e| e.ok().map(|e| e.path()))
                .filter(|p| p.extension().is_some_and(|x| x == "bin"))
                .collect()
        },
    );
    files.sort();
    if files.is_empty() {
        println!("dma replay: no recordings in {}, skipped", dir.display());
        return;
    }
    if want != 0 && files.len() > want {
        let n = files.len();
        files = (0..want).map(|i| files[i * n / want].clone()).collect();
    }
    let args: Vec<String> = std::env::args()
        .skip(1)
        .filter(|a| !a.starts_with('-'))
        .collect();
    let guest = Guest::map();
    let bytes: Vec<Vec<u8>> = files
        .iter()
        .map(|f| std::fs::read(f).expect("read a recording"))
        .collect();
    println!("dma replay: {} windows from {}", files.len(), dir.display());
    println!(
        "| group | windows | commands/pass | MB/pass | ns/command | setup ns/command | checked | differ | reads differ (tag/stall/atomic/other) | digest |"
    );
    println!("|---|---|---|---|---|---|---|---|---|---|");
    let mut failed = false;
    for (name, filter) in [
        ("all", Filter::All),
        ("plain", Filter::Plain),
        ("direct", Filter::Direct),
        ("list", Filter::List),
        ("atomic", Filter::Atomic),
    ] {
        if !args.is_empty() && !args.iter().any(|a| a == name) {
            continue;
        }
        let reps: Vec<Replay> = bytes
            .iter()
            .filter_map(|b| Replay::new(&guest, b, filter))
            .collect();
        let commands: usize = reps.iter().map(|r| r.commands).sum();
        if commands == 0 {
            println!("| {name} | {} | 0 | | | | | | |", reps.len());
            continue;
        }
        let c = reps
            .iter()
            .fold(perihelion_dma_replay::Checked::default(), |c, r| {
                c.and(r.check(&guest))
            });
        // A subset leaves out commands its status reads count on, so only the whole stream
        // checks reads, and the direct path, whose wait is one with its read.
        let reads = matches!(filter, Filter::All | Filter::Direct);
        failed |= c.differ != 0 || (reads && c.reads_differ != 0);
        let mut net = Vec::with_capacity(rounds);
        let mut setup = Vec::with_capacity(rounds);
        for _ in 0..rounds {
            let (mut t_all, mut t_set) = (0f64, 0f64);
            for r in &reps {
                let cx = r.contexts();
                let t = Instant::now();
                r.pass(&guest, &cx, true);
                t_all += t.elapsed().as_secs_f64();
                drop(cx);
                let cx = r.contexts();
                let t = Instant::now();
                r.pass(&guest, &cx, false);
                t_set += t.elapsed().as_secs_f64();
            }
            net.push((t_all - t_set) * 1e9 / commands as f64);
            setup.push(t_set * 1e9 / commands as f64);
        }
        net.sort_by(f64::total_cmp);
        setup.sort_by(f64::total_cmp);
        let mb: u64 = reps.iter().map(|r| r.bytes).sum();
        println!(
            "| {name} | {} | {commands} | {:.2} | {:.1} | {:.1} | {} | {} | {} ({}) | {:016x} |",
            reps.len(),
            mb as f64 / 1e6,
            net[rounds / 2],
            setup[rounds / 2],
            c.checked,
            c.differ,
            if reads {
                c.reads_differ.to_string()
            } else {
                "-".into()
            },
            if reads {
                c.reads_differ_by.map(|v| v.to_string()).join("/")
            } else {
                "-".into()
            },
            c.digest
        );
    }
    if failed {
        eprintln!("dma replay: replayed results differ from the recording");
        std::process::exit(1);
    }
}

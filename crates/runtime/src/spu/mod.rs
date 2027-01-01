//! The Cell SPU: its single-precision arithmetic, its 128-bit registers and its local store.
//!
//! Native replacements for SPU code (a game's own job kernels, say) use these to compute
//! exactly what the SPU would, so their output can be checked bit for bit against the
//! lifted code they replace.

pub mod channel;
pub mod code;
pub mod coherency;
pub mod dispatch;
pub mod dma_rec;
pub mod escape;
pub mod float;
pub mod float_mode;
pub mod hooks;
pub mod idle;
pub mod images;
pub mod interp;
pub mod io;
pub mod lane_prio;
pub mod lifted_thread;
pub mod lockline;
pub mod lockstep;
pub mod lost;
pub mod ls;
pub mod mfc;
pub mod pagemap;
pub mod ppu_fallback;
pub mod private;
pub mod quad;
pub mod raw;
pub mod run;
pub mod spurs_admit;
pub mod spurs_sched;
pub mod steps;
pub mod trace;
pub mod wait;
pub mod watch;

pub use quad::Q;

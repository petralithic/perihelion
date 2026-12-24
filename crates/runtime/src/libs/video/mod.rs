//! `ps3recomp/libs/video`'s HLE library: cellVideoOut. cellResc is gone, not ported: neither
//! version of A Crack in Time (nor libsre) imports it.

pub mod video_out;

#[allow(
    clippy::wildcard_imports,
    reason = "the export table names every handler"
)]
use video_out::*;

/// The firmware names this directory serves.
pub static EXPORTS: &[crate::hle::Export] = crate::hle_exports![
    cellVideoOutGetState,
    cellVideoOutGetResolution,
    cellVideoOutConfigure,
    cellVideoOutGetConfiguration,
    cellVideoOutGetDeviceInfo,
    cellVideoOutGetNumberOfDevice,
    cellVideoOutGetResolutionAvailability,
];

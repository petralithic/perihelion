//! `ps3recomp/libs/video`'s HLE library: cellVideoOut. cellResc is gone, not ported: neither
//! version of A Crack in Time (nor libsre) imports it.

pub mod gcm_func15;
pub mod video_out;

#[allow(
    clippy::wildcard_imports,
    reason = "the export table names every handler"
)]
use {gcm_func15::_cellGcmFunc15, video_out::*};

/// The firmware names this directory serves.
pub static EXPORTS: &[crate::hle::Export] = crate::hle_exports![
    _cellGcmFunc15,
    cellVideoOutGetState,
    cellVideoOutGetResolution,
    cellVideoOutConfigure,
    cellVideoOutGetConfiguration,
    cellVideoOutGetDeviceInfo,
    cellVideoOutGetNumberOfDevice,
    cellVideoOutGetResolutionAvailability,
];

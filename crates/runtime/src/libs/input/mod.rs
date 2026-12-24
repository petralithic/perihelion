//! `ps3recomp/libs/input`: cellKb, cellMouse and cellPad. A game brings its own touch
//! controls ([`crate::touch`]).

pub mod kb;
pub mod mouse;
pub mod pad;

#[allow(
    clippy::wildcard_imports,
    reason = "the export table names every handler"
)]
use {kb::*, mouse::*, pad::*};

/// The firmware names this directory serves.
pub static EXPORTS: &[crate::hle::Export] = crate::hle_exports![
    cellKbInit,
    cellKbEnd,
    cellKbGetData,
    cellKbGetInfo,
    cellKbSetReadMode,
    cellKbSetCodeType,
    cellKbClearBuf,
    cellMouseInit,
    cellMouseEnd,
    cellMouseGetData,
    cellMouseGetDataList,
    cellMouseGetInfo,
    cellMouseSetTabletMode,
    cellMouseClearBuf,
    cellPadInit,
    cellPadEnd,
    cellPadGetData,
    cellPadGetInfo,
    cellPadGetInfo2,
    cellPadPeriphGetInfo,
    cellPadSetPortSetting,
    cellPadInfoPressMode,
    cellPadSetPressMode,
    cellPadInfoSensorMode,
    cellPadSetSensorMode,
    cellPadGetCapabilityInfo,
    cellPadSetActDirect,
    cellPadClearBuf,
];

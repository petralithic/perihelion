//! `libs/audio`: the microphone and voice chat libraries. Neither captures or plays anything.
//! cellAudio, the mixer and output path, is still C.

pub mod mic;
pub mod voice;

use crate::hle::Export;
#[allow(
    clippy::wildcard_imports,
    reason = "the export table names every handler"
)]
use {mic::*, voice::*};

pub static EXPORTS: &[Export] = crate::hle_exports![
    cellMicInit,
    cellMicEnd,
    cellMicOpen,
    cellMicClose,
    cellMicStart,
    cellMicStop,
    cellMicRead,
    cellMicGetDeviceAttr,
    cellMicIsAttached,
    cellMicIsOpen,
    cellMicGetType,
    cellMicSetNotifyCallback,
    cellMicGetSignalState,
    cellMicSetSignalAttr,
    cellMicGetDeviceGUID,
    cellVoiceInit,
    cellVoiceEnd,
    cellVoiceCreatePort,
    cellVoiceDeletePort,
    cellVoiceConnectIPortToOPort,
    cellVoiceDisconnectIPortFromOPort,
    cellVoiceStart,
    cellVoiceStop,
    cellVoiceSetNotifyEventType,
    cellVoiceSetMuteFlag,
    cellVoiceSetVolume,
    cellVoiceGetPortInfo,
    cellVoiceWriteToIPort,
    cellVoiceReadFromOPort,
    cellVoiceSetCallback,
    cellVoiceResetPort,
    cellVoiceUpdatePort,
    cellVoiceGetSignalState,
];

//! `libs/audio`: cellAudio ([`cell`]; its mixer and output are [`crate::audio`]), and the
//! microphone and voice chat libraries, neither of which captures or plays anything.

pub mod cell;
pub mod mic;
pub mod voice;

use crate::hle::Export;
#[allow(
    clippy::wildcard_imports,
    reason = "the export table names every handler"
)]
use {cell::*, mic::*, voice::*};

pub static EXPORTS: &[Export] = crate::hle_exports![
    cellAudioInit,
    cellAudioQuit,
    cellAudioPortOpen,
    cellAudioPortClose,
    cellAudioPortStart,
    cellAudioPortStop,
    cellAudioCreateNotifyEventQueue,
    cellAudioSetNotifyEventQueue,
    cellAudioRemoveNotifyEventQueue,
    cellAudioGetPortConfig,
    cellAudioPortGetStatus,
    cellAudioGetPortBlockTag,
    cellAudioGetPortTimestamp,
    cellAudioSetPersonalDevice,
    cellAudioUnsetPersonalDevice,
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

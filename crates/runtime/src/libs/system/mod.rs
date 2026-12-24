//! `ps3recomp/libs/system`: system callbacks and settings, message dialogs, the title and
//! its data, saves, the clock and the user.
//!
//! Only what A Crack in Time imports; docs/ARCHITECTURE.md, "Removed libraries", lists the rest.

pub mod format;
pub mod game;
pub mod msg_dialog;
pub mod param;
pub mod psf;
pub mod rtc;
pub mod savedata;
pub mod sys_prx;
pub mod sysmodule;
pub mod sysutil;
pub mod user_info;

use {
    game::{cellGameDataCheckCreate2, cellHddGameCheck},
    msg_dialog::{cellMsgDialogAbort, cellMsgDialogOpen2},
    param::cellSysutilGetSystemParamInt,
    rtc::{cellRtcConvertUtcToLocalTime, cellRtcGetCurrentTick},
    savedata::{cellSaveDataDelete2, cellSaveDataListLoad2, cellSaveDataListSave2},
    sys_prx::{
        _sys_memcmp, _sys_memcpy, _sys_memset, _sys_strcat, _sys_strcpy, _sys_strlen, _sys_strncmp,
        _sys_strncpy, _sys_trap_process, sys_process_exit, sys_process_get_paramsfo,
        sys_prx_exitspawn_with_level, sys_prx_get_module_id_by_name,
    },
    sysmodule::{
        cellSysmoduleFinalize, cellSysmoduleInitialize, cellSysmoduleLoadModule,
        cellSysmoduleUnloadModule,
    },
    sysutil::{
        cellDiscGameGetBootDiscInfo, cellSysCacheClear, cellSysCacheMount,
        cellSysutilCheckCallback, cellSysutilRegisterCallback, cellSysutilUnregisterCallback,
    },
    user_info::cellUserInfoGetStat,
};

/// The firmware names this directory serves.
pub static EXPORTS: &[crate::hle::Export] = crate::hle_exports![
    _sys_memcmp,
    _sys_memcpy,
    _sys_memset,
    _sys_strcat,
    _sys_strcpy,
    _sys_strlen,
    _sys_strncmp,
    _sys_strncpy,
    _sys_trap_process,
    sys_process_exit,
    sys_process_get_paramsfo,
    sys_prx_exitspawn_with_level,
    sys_prx_get_module_id_by_name,
    cellDiscGameGetBootDiscInfo,
    cellGameDataCheckCreate2,
    cellHddGameCheck,
    cellMsgDialogAbort,
    cellMsgDialogOpen2,
    cellRtcGetCurrentTick,
    cellRtcConvertUtcToLocalTime,
    cellSaveDataDelete2,
    cellSaveDataListLoad2,
    cellSaveDataListSave2,
    cellSysCacheClear,
    cellSysCacheMount,
    cellSysmoduleFinalize,
    cellSysmoduleInitialize,
    cellSysmoduleLoadModule,
    cellSysmoduleUnloadModule,
    cellSysutilCheckCallback,
    cellSysutilGetSystemParamInt,
    cellSysutilRegisterCallback,
    cellSysutilUnregisterCallback,
    cellUserInfoGetStat,
];
